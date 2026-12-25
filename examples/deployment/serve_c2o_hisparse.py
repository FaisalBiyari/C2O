# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fail-closed preflight and native API launcher for the gfx90a Flash Next candidate.

Starts nothing unless --launch is passed. The full C32 profile is experimental.
"""

import argparse
import json
import math
import os
import resource
import shutil
from collections import Counter
from pathlib import Path

GIB = 2**30
TP = 8
PLE_GIB = 95.37
RESERVE_GIB = 128


def read_memory_field(path: Path, field: str) -> int:
    for line in path.read_text().splitlines():
        if f"{field}:" in line:
            return int(line.split(f"{field}:", 1)[1].split()[0]) * 1024
    raise ValueError(f"{field} is absent from {path}")


def available_ram() -> int:
    """Use MemAvailable and any effective cgroup-v2 memory ceiling."""
    available = read_memory_field(Path("/proc/meminfo"), "MemAvailable")
    cgroup_root = Path("/sys/fs/cgroup")
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        if line.startswith("0::"):
            cgroup = cgroup_root / line[3:].lstrip("/")
            if not cgroup.exists():
                cgroup = cgroup_root
            for node in (cgroup, *cgroup.parents):
                if not node.is_relative_to(cgroup_root):
                    break
                limit = node / "memory.max"
                used = node / "memory.current"
                if limit.is_file() and used.is_file():
                    cap = limit.read_text().strip()
                    if cap != "max":
                        available = min(available, int(cap) - int(used.read_text()))
    return max(0, available)


def prewarm_model_cache(model: Path, workers: int = 16) -> None:
    """Fill the page cache for every file under `model` (H4 planning).

    The H4 pinned host pool is allocated AFTER weight loading. If the
    model pages are not cached when the plan snapshot is taken, cold
    weight loading adds ~model_size/8 of file cache per NUMA node
    between plan and allocation, consuming the MemFree the free-basis
    planner budgeted (observed 12-23: NUMA-policy OOM, nodemask=7, on
    the 13-layer MTP draft pool). Pre-warming makes the plan snapshot
    match the allocation-time state; warm re-runs take seconds.
    """
    import concurrent.futures
    import time

    files = [p for p in model.rglob("*") if p.is_file()]
    total = sum(p.stat().st_size for p in files)
    print(f"MODEL_CACHE_PREWARM files={len(files)} bytes={total / GIB:.1f} GiB", flush=True)
    t0 = time.monotonic()

    def _read(path: Path) -> int:
        with open(path, "rb") as fh:
            while fh.read(1 << 24):
                pass
        return path.stat().st_size

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        read = sum(ex.map(_read, files))
    print(f"MODEL_CACHE_PREWARM_DONE read={read / GIB:.1f} GiB in {time.monotonic() - t0:.0f}s",
          flush=True)

def memory_plan(config: dict, context: int, concurrency: int,
             mtp_layers: int = 0) -> dict:
    if config.get("architectures") != ["Qwen4ExpForConditionalGeneration"]:
        raise ValueError("Expected the local Flash Next target checkpoint")
    text = config["text_config"]
    if (
        sum(1 for lt in text.get("layer_types", [])
            if lt in ("indexed_attention", "full_attention")) != 12
        or text.get("indexer_budget") != 2048
        or text.get("indexer_compress_ratio") != 4
        or text.get("head_dim") != 256
        or text.get("num_attention_heads") != 24
    ):
        raise ValueError("Expected the 12-layer, 2048/4, D=256 QSA geometry")
    heads = int(text["num_key_value_heads"])
    if heads <= 0 or (TP % heads and heads % TP):
        raise ValueError("The checkpoint's KV heads do not match TP8")
    rank_heads = max(1, heads // TP)
    if rank_heads != 1:
        raise ValueError("Expected exactly one KV head per TP rank")
    row_bytes = 2 * 2 * 256 * rank_heads
    # MTP draft: Qwen4ExpMTP adds one QSA layer (layer_type =
    # qwen_sparse_attention) with its own host KV group -> plan one
    # more layer of pool when speculative MTP is active.
    qsa_layers = 12 + mtp_layers
    payload = context * concurrency * qsa_layers * TP * row_bytes
    # One historical 1.5625% pool margin, including spare/COW pages.
    physical = math.ceil(payload * 65 / 64 / GIB)
    # Upstream sizes GQA by unique heads, not physically replicated heads.
    logical = physical * heads / (TP * rank_heads)
    return {
        "context": context,
        "concurrency": concurrency,
        "rank_heads": rank_heads,
        "physical_payload_gib": payload / GIB,
        "physical_main_pool_gib": physical,
        "logical_host_pool_gib": logical,
        "ple_planning_gib": PLE_GIB,
        "reserve_gib": RESERVE_GIB,
        "minimum_available_gib": physical + PLE_GIB + RESERVE_GIB,
    }


def verify_host(plan: dict, nodes: list[int]) -> None:
    if len(nodes) != TP or any(node < 0 for node in nodes):
        raise ValueError("Need one NUMA node per visible gfx90a device")
    if shutil.which("numactl") is None:
        raise ValueError("numactl is required for strict worker placement")
    available = available_ram()
    if available < plan["minimum_available_gib"] * GIB:
        raise ValueError(
            f"RAM gate: {available / GIB:.2f} GiB available; "
            f"need {plan['minimum_available_gib']:.2f} GiB"
        )
    # Private pools: do not count one host copy shared across ranks. Include
    # PLE and a per-worker planning reserve in the node gate.
    per_rank = plan["minimum_available_gib"] / TP * GIB
    h4_error = None
    for node, ranks in Counter(nodes).items():
        free = read_memory_field(
            Path(f"/sys/devices/system/node/node{node}/meminfo"), "MemFree"
        )
        if free < per_rank * ranks:
            h4_error = (
                f"NUMA node {node}: {free / GIB:.2f} GiB free; "
                f"need {per_rank * ranks / GIB:.2f} GiB for {ranks} workers. "
                "Do not launch until the placement plan fits."
            )
            break
    if h4_error is None:
        return  # single-node placement fits (small profiles) — legacy path
    if os.environ.get("C2O_H4_ENABLE") != "1":
        raise ValueError(h4_error + " (set C2O_H4_ENABLE=1 for paired-NUMA H4 placement)")
    # H4 paired-NUMA: the strict planner is the capacity authority for
    # large profiles. One immutable global plan, written once before any
    # worker starts; workers consume it via C2O_H4_PLAN/C2O_H4_HOMES.
    import math
    import time

    from vllm.v1.hisparse.numa_plan import SEGMENT_BYTES, live_nodes, plan as h4_plan

    live, dist = live_nodes()
    seg_gib = SEGMENT_BYTES / GIB
    per_rank_gib = plan["physical_main_pool_gib"] / TP
    # Segment-exact in BYTES: the old GiB round-trip
    # (int(ceil(count) * seg_gib) * GIB) truncated sub-GiB per-rank
    # budgets. The 13-layer MTP draft pool is 211.25 GiB/rank = 845
    # segments; int() dropped 0.25 GiB (1 segment/rank) and
    # load_rank_plan correctly failed closed (need 845 segs > plan
    # 844). The 12-layer budget lands on whole GiB, so MTP-off never
    # exposed this.
    pool_bytes = math.ceil(per_rank_gib / seg_gib) * SEGMENT_BYTES
    # Node-local buffer sizing (C2O_POOL_EXTRA_SEGMENTS, default 0):
    # extra pool segments per rank beyond the KV budget. The 524K x C32
    # MTP:2 plan (845 segs/rank) left ~66 GiB of unallocated node-local
    # free RAM; the C32 64K step hung inside that slack (amdgpu SVM
    # page-restore storm + 7.7 GiB swapped, 12-23). 17 extra segments
    # absorb the slack on the one-worker-home nodes, leaving a total
    # buffer of ~32 GiB (directive 12-23: keep 512K, buffer 64 -> 32).
    extra_segs = int(os.environ.get("C2O_POOL_EXTRA_SEGMENTS", "0"))
    if extra_segs < 0:
        raise ValueError("C2O_POOL_EXTRA_SEGMENTS must be >= 0")
    if extra_segs:
        pool_bytes += extra_segs * SEGMENT_BYTES
        plan["physical_main_pool_gib"] = round(pool_bytes / GIB, 2)
    # Per-node MemFree floor for the allocation window
    # (C2O_POOL_NODE_FLOOR_GIB, default 0 = legacy budget). 12-24:
    # without it, the 30 GiB-buffer MTP:2 plan left nodes at 0 GiB
    # free in the window and OOM-panicked the machine.
    node_floor_gib = float(os.environ.get("C2O_POOL_NODE_FLOOR_GIB", "0"))
    if node_floor_gib < 0:
        raise ValueError("C2O_POOL_NODE_FLOOR_GIB must be >= 0")
    # Per-worker floor increment (C2O_POOL_WORKER_FLOOR_GIB, 0 =
    # off): each homed worker adds ~11 GiB of non-POOL non-PLE
    # overhead (boot-12 sampler); pool-only nodes get only the
    # node base.
    worker_floor_gib = float(os.environ.get("C2O_POOL_WORKER_FLOOR_GIB", "0"))
    if worker_floor_gib < 0:
        raise ValueError("C2O_POOL_WORKER_FLOOR_GIB must be >= 0")
    # Global other-reserve override (C2O_GLOBAL_RESERVE_GIB;
    # 0 = the memory plan's own reserve_gib, 128). 12-24 MTP:2
    # budget: socket-B (981.8 GiB fresh) must hold pool 845.0 +
    # PLE 47.7 + other + 4x floor. At other=16/node the max floor
    # is 6.3 GiB - below the ~3.4 GiB unbudgeted worker runtime
    # that lands in the window (boot 11 OOM: margin 6.4, observed
    # 3.0). other=8/node funds a 13 GiB floor; Faisal 12-24
    # approved total free down to 20 GiB.
    global_reserve_gib = float(os.environ.get("C2O_GLOBAL_RESERVE_GIB", "0"))
    if global_reserve_gib < 0:
        raise ValueError("C2O_GLOBAL_RESERVE_GIB must be >= 0")
    if global_reserve_gib == 0:
        global_reserve_gib = plan["reserve_gib"]
    h4 = h4_plan(
        live, dist, list(nodes),
        pool_bytes_per_rank=pool_bytes,
        ple_bytes_total=int(plan["ple_planning_gib"] * GIB + 0.999),
        global_reserve_bytes=int(global_reserve_gib * GIB + 0.999),
        node_floor_bytes=int(node_floor_gib * GIB),
        worker_floor_bytes=int(worker_floor_gib * GIB),
        production=True,
    )
    plan_dir = Path(os.environ.get("C2O_H4_PLAN_DIR", "/tmp"))
    plan_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out = plan_dir / f"h4-plan-{ts}.json"
    out.write_text(json.dumps(h4, indent=2) + "\n")
    os.environ["C2O_H4_PLAN"] = str(out)
    os.environ["C2O_H4_HOMES"] = ",".join(str(n) for n in nodes)
    print(
        f"H4 PAIRED-NUMA plan: {out} per_rank_pool={pool_bytes / GIB:.1f} GiB "
        f"mode={h4['mode']} — workers will consume it via C2O_H4_PLAN",
        flush=True,
    )
    soft, _ = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    if soft != resource.RLIM_INFINITY and soft < per_rank:
        raise ValueError("Raise the worker memlock limit before launching")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.context <= 524288 or not 1 <= args.concurrency <= 32:
        parser.error("context must be 1..524288 and concurrency must be 1..32")
    if not 1 <= args.port <= 65535:
        parser.error("port must be 1..65535")
    config = json.loads((args.model / "config.json").read_text())
    # Opt-in (C2O_MODEL_PREWARM=1): pre-warming alone does NOT help the
    # H4 plan - the MemFree-basis planner would count the resident model
    # cache as occupied, shrinking the budget below the 13-layer MTP
    # demand (observed 12-23: capacity 2854 < demand 3380 after a 335
    # GiB prewarm). The model cache is instead released with fadvise
    # DONTNEED immediately before the pool allocation (binding.py), so
    # plan-time free == allocation-time free. Keep prewarm off unless
    # iterating on boot time with a plan already known to fit.
    if args.launch and os.environ.get("C2O_MODEL_PREWARM", "0") == "1":
        prewarm_model_cache(args.model)
    # MTP draft layer in the pool plan: C2O_QSA_ALLOW_MTP is baked
    # into the inner env by the launcher only when the serve script
    # enables a valid C2O_MTP (1..2), i.e. exactly when the
    # Qwen4ExpMTP draft (one extra QSA layer, independent of K)
    # joins the KV-cache groups.
    mtp_layers = 1 if os.environ.get("C2O_QSA_ALLOW_MTP") == "1" else 0
    plan = memory_plan(config, args.context, args.concurrency, mtp_layers)
    print(json.dumps(plan, indent=2), flush=True)

    # Native Python frontend preserves the importable HF override callable.
    os.environ["VLLM_USE_RUST_FRONTEND"] = "0"
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

    # Env knobs for the base serve args (defaults = the validated regime).
    # HISPARSE_SERVE_EXTRA_ARGS must NOT repeat these keys: vLLM's
    # FlexibleArgumentParser rejects duplicate keys (verified 2026-12-20:
    # "Found duplicate keys --gpu-memory-utilization, --max-num-batched-tokens,
    # --host" -> engine init failure). Override via env, not extra args.
    gmu = float(os.environ.get("HISPARSE_SERVE_GMU", "0.85"))
    mbt = int(os.environ.get("HISPARSE_SERVE_MBT", "16384"))
    host = os.environ.get("HISPARSE_SERVE_HOST", "127.0.0.1")

    import torch

    from vllm.platforms import current_platform
    from vllm.v1.hisparse.backend import get_hisparse_backend

    if not current_platform.is_rocm() or torch.cuda.device_count() != TP:
        raise ValueError("This profile requires exactly eight visible ROCm GCDs")
    for i in range(TP):
        props = torch.cuda.get_device_properties(i)
        if props.gcnArchName.split(":")[0] != "gfx90a":
            raise ValueError(f"Visible device {i} is not gfx90a")
        free, total = torch.cuda.mem_get_info(i)
        if free < total * gmu or total - total * gmu < 4 * GIB:
            raise ValueError(
                f"GPU {i} fails the HBM preflight reserve (gmu={gmu})")
    get_hisparse_backend().check_available()
    nodes = current_platform.get_all_device_numa_nodes()
    if nodes is None:
        raise ValueError("GPU-to-NUMA topology unavailable")
    verify_host(plan, nodes)
    print(f"PREFLIGHT_PASS nodes={nodes}; no capacity qualification implied")
    if not args.launch:
        return

    from vllm.entrypoints.cli.serve import ServeSubcommand
    from vllm.entrypoints.common.cli_args import make_arg_parser
    from vllm.models.qwen4_exp.amd.hisparse_profile import apply_512k_override
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    connector = {
        "kv_connector": "HiSparseConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "host_pool_gib": plan["logical_host_pool_gib"],
        },
    }
    serve_parser = make_arg_parser(FlexibleArgumentParser())
    serve_args = serve_parser.parse_args([
        str(args.model),
        "--host", host,
        "--port", str(args.port),
        "--dtype", "bfloat16",
        "--kv-cache-dtype", "bfloat16",
        "--tensor-parallel-size", str(TP),
        "--distributed-executor-backend", "mp",
        "--max-model-len", str(args.context),
        "--max-num-seqs", str(args.concurrency),
        "--max-num-batched-tokens", str(mbt),
        "--long-prefill-token-threshold", "400",
        "--no-async-scheduling",
        "--enable-chunked-prefill",
        "--scheduler-reserve-full-isl",
        "--disable-custom-all-reduce",
        "--gpu-memory-utilization", str(gmu),
        # H8 verified default (2026-12-18): full decode graphs of the EAGER
        # model (mode=0: no inductor fusion -> token-identical to the eager
        # baseline; FULL_DECODE_ONLY: decode graph, prefill eager).
        # T-gate 16/16 + 21.07 ms/step (47.1 t/s) vs 123.59 ms eager.
        # HISPARSE_SERVE_EAGER=1 restores the eager baseline;
        # HISPARSE_SERVE_COMPILE_ARGS overrides the compile/cudagraph args.
        *([] if os.environ.get("HISPARSE_SERVE_EAGER", "0") == "1"
           else os.environ.get(
               "HISPARSE_SERVE_COMPILE_ARGS",
               "--compilation-config.mode=0 "
               "--compilation-config.cudagraph_mode=FULL_DECODE_ONLY").split()),
        # Vision (C2O_VISION env, default off): off keeps
        # --language-model-only and the argv is byte-identical to the
        # text regime. On = full multimodal serve with a bounded worst
        # case: 4 images + 1 video per prompt; per-image pixel cap
        # 4,194,304 px = 4,096 tokens (1024 px/token); 4 x 4,096 =
        # 16,384 mm tokens = exactly one encoder step (compute budget
        # = max(MBT, max item)); a video is max 12,288 tokens, also
        # under one step; 8 GiB blake3-keyed processor cache so
        # repeated images pay the encoder cost once.
        *([] if os.environ.get("C2O_VISION", "0") == "1"
           else ["--language-model-only"]),
        *([
            "--limit-mm-per-prompt", json.dumps({"image": 4, "video": 1}),
            "--mm-processor-kwargs", json.dumps(
                {"size": {"longest_edge": 4194304, "shortest_edge": 65536}}),
            "--mm-processor-cache-gb", "8",
        ] if os.environ.get("C2O_VISION", "0") == "1" else []),
        "--no-enable-prefix-caching",
        *([] if os.environ.get("HISPARSE_NUMA_BIND") == "0" else ["--numa-bind"]),
        "--kv-transfer-config", json.dumps(connector),
        "--engram-config", '{"cpu_offload":true,"embedding_across_dp":false,'
        '"dp_shared_memory":false}',
        "--seed", "123",
        # A/B + profiling pass-through (C2O tooling): space-separated extra
        # serve args, e.g. "--profiler-config.profiler=torch
        # --profiler-config.torch_profiler_dir=/abs/path".
        *os.environ.get("HISPARSE_SERVE_EXTRA_ARGS", "").split(),
    ])
    if os.environ.get("HISPARSE_NUMA_BIND") != "0":
        serve_args.numa_bind_nodes = nodes
    if args.context > 262144:
        serve_args.hf_overrides = apply_512k_override
    command = ServeSubcommand()
    command.validate(serve_args)
    command.cmd(serve_args)


if __name__ == "__main__":
    main()
