#!/usr/bin/env python3
"""c2o_hisparse | Qwen3.8 Flash Next | C32 x 524288 | TP8 BF16 MTP2.
One command starts a detached, non-restarting systemd service and follows logs.
The root supervisor holds the service lock and performs at most one clean
page-cache reclaim. vLLM and its eight GPU workers run as the service user, not root.
The OpenAI API is exposed only after the original Stage12.1 startup audits pass.
"""
import argparse
import asyncio
import contextlib
import fcntl
import hashlib
import inspect
import json
import math
import os
import pwd
import secrets
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

UNIT = os.environ.get("C2O_HISPARSE_UNIT", "c2o-hisparse-c32-512k.service")
OLD_UNIT = "qwen38-flash-next-c2o-v0110.service"
USER = os.environ.get("C2O_HISPARSE_USER") or pwd.getpwuid(os.getuid()).pw_name
# SELF-CONTAINED COPY: every path below resolves inside $C2O_HISPARSE_ARCHIVE
# so the service survives deletion of everything outside that directory.
# Remaining external references are OS-level
# only (systemd, sudo, /run, /dev/kfd, /proc, /sys, /usr/bin/python3 for the
# supervisor, and /opt/rocm PATH entries that the archived venv shadows).
if not os.environ.get("C2O_HISPARSE_ARCHIVE"):
    raise SystemExit("C2O_HISPARSE_ARCHIVE is required: the self-contained stack root"
                     " (model/, venv/, home/, runtime/, apc-reference/, campaign/)")
ARCHIVE = Path(os.environ["C2O_HISPARSE_ARCHIVE"])
HOME = ARCHIVE / "home"
SANDBOX = ARCHIVE / "runtime"
CAMPAIGN = ARCHIVE / "campaign"
REFERENCE = CAMPAIGN / "C32-compact-b16384.gghqki9o"
VENV = ARCHIVE / "venv"
PYTHON = VENV / "bin/python"
MODEL = ARCHIVE / "model"
APC_REFERENCE = ARCHIVE / "apc-reference"
LOCK = ARCHIVE / "runtime/qwen3.8-flash-next-c2o-v0.11.0.lock"
LOG = ARCHIVE / "runtime/Flash-Next-TP8-MTP2-C32-512K.log"
PID_SCRIPT = Path("/run") / (UNIT[:-len(".service")] + ".py")
GIB = 1 << 30
PORT = int(os.environ.get("C2O_HISPARSE_PORT", "8000"))
HOST = "0.0.0.0"
SERVED_MODEL = "Qwen3.8-Flash-Next"

# Pins from the uploaded, independently reconciled Stage12.1 evidence.
RECEIPT_SHA = "51379c601776452b2770014fb3e0164830f1574b5d45b918fa13c416902fcbf2"
PINS = {
    "capacity-config.json": "3cab38a128b680e884351820760ec8100e9e267596dae8363be41cc9e21378f1",
    "source-hashes.json": "dc367891bb0759485837448c85da0c19bd88021e1d2a252db3b15da5643ff3fe",
    "manifest.json": "dccf25c37eb523869dcf190087347a23d831859f16253ed6ed07166e43ec5c82",
    "capacity_runtime.py": "6272e73c5f88294fd1215793a511717035aba5e46f7d867c24eedfa47b82884f",
    "stage11c_rope_fix.py": "d470a91c4f27d1a3cadcd3e0c3fea4963a52e10c51e4984a86585671fd91ea34",
    "ple-reference.json": "1cc709874b8dd9c5808d2b0a2c88fee6981d984cacf2a638cd630529e46a7564",
    "residency.cpp": "729c373e209ee282591827801afd0b6b0a53cc3f9febc47c97a8f5d1090f51f5",
}
# No ambient shell overrides, user-site packages, or previous allocator settings
# are inherited. These are the Stage11A make_env / Stage12.1 values, with paths
# pointing to the isolated service run. VLLM_ALLOW_LONG_MAX_MODEL_LEN is omitted:
# the qualified callable configures both target and MTP to 524288.
FIXED_ENV = {
    "HOME": str(HOME), "USER": USER, "LOGNAME": USER,
    "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
    "VIRTUAL_ENV": str(VENV),
    "PATH": str(VENV / "bin") + ":/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/opt/rocm/bin:/opt/rocm/llvm/bin",
    "PYTHONNOUSERSITE": "1", "PYTHONUNBUFFERED": "1",
    "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
    "HSA_ENABLE_SDMA": "0", "SDMA": "0",
    "HSA_FORCE_STD_CONCURRENT": "1", "HSA_NO_SCRATCH_RECLAIM": "1",
    "HIP_FORCE_DEV_KERNARG": "1",
    "VLLM_USE_V2_MODEL_RUNNER": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "VLLM_ALLOW_INSECURE_SERIALIZATION": "0",
    "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS": "120",
    "VLLM_ENGINE_READY_TIMEOUT_S": "1800",
    "VLLM_ENABLE_V1_MULTIPROCESSING": "1",
    "VLLM_NO_USAGE_STATS": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    "C2O_STAGE8P6_NUMA_POLICY": "paired", "RUN_MODE": "host",
    "PREFILL_BATCH": "16384", "PROFILE_TOKENS": "524224", "PROFILE_EVERY": "4",
    "C2O_HISPARSE_STAGE6_LAYERS": "all",
    "OMP_NUM_THREADS": "8", "TOKENIZERS_PARALLELISM": "false",
    "C2O_PAD_GEMM": "1", "C2O_SKINNY_GEMM": "1",
    "C2O_PREFILL_BLOCKM": "128", "C2O_SMALLM_VERBOSE": "0",
    "PYTORCH_TUNABLEOP_ENABLED": "0", "PYTORCH_TUNABLEOP_TUNING": "0",
    "NCCL_ALGO": "Tree", "NCCL_PROTO": "LL", "NCCL_P2P_DISABLE": "0",
    "NCCL_DEBUG": "WARN", "TORCH_BLAS_PREFER_HIPBLASLT": "1",
    "STAGE8PC2_REFERENCE": str(APC_REFERENCE), "STAGE8PC2_MODE": "pilot",
    "STAGE8P8M_CHUNK": "1", "STAGE8PC2_CONCURRENT": "1",
    "STAGE8PC2_EVICTION": "1", "STAGE11A_PLE_MODE": "pinned",
}
# Real native API server flags, not a custom HTTP inference implementation.
# Engine attributes checked/set after parsing below preserve exactly the
# qualified LLM constructor (the callable override cannot be expressed as JSON).
SERVE_ARGS = [
    "--model", str(MODEL), "--served-model-name", SERVED_MODEL,
    "--host", HOST, "--port", str(PORT),
    "--engram-config", '{"cpu_offload":true,"embedding_across_dp":false,"dp_shared_memory":false}',
    "--speculative-config", '{"method":"mtp","num_speculative_tokens":2}',
    "--generation-config", "auto", "--enable-auto-tool-choice",
    "--tool-call-parser", "qwen3_coder", "--reasoning-parser", "qwen3",
    "--default-chat-template-kwargs", '{"preserve_thinking":true}',
    "--enable-per-request-metrics", "--enable-force-include-usage",
    "--enable-prompt-tokens-details", "--stream-interval", "1",
]
EXPECTED_ENGINE = {
    "model": str(MODEL), "trust_remote_code": True, "dtype": "bfloat16",
    "tensor_parallel_size": 8, "distributed_executor_backend": "mp",
    "disable_custom_all_reduce": True, "gpu_memory_utilization": .85,
    "max_model_len": 524288, "max_num_seqs": 32, "max_num_batched_tokens": 16384,
    "long_prefill_token_threshold": 400, "long_prefill_token_threshold_adaptive": False,
    "async_scheduling": False, "enable_chunked_prefill": True,
    "enable_prefix_caching": True, "prefix_caching_hash_algo": "sha256",
    "prefix_match_unit": 4, "prefix_cache_retention_interval": 4000,
    "enable_mamba_shared_prefix_checkpoint": True, "scheduler_reserve_full_isl": True,
    "enforce_eager": True, "seed": 123, "disable_log_stats": False,
    "num_gpu_blocks_override": 43265,
    "worker_extension_cls": "vllm.models.qwen4_exp.amd.ops.stage7_worker.Stage7WorkerExtension",
}


def require(ok, msg):
    if not ok:
        raise RuntimeError("C32_SERVE: " + str(msg))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def log(message):
    print(time.strftime("%Y-%m-%dT%H:%M:%S%z"), message, flush=True)


def run(argv, **kw):
    return subprocess.run(list(map(str, argv)), check=True, **kw)


def service_state(unit):
    p = subprocess.run(["systemctl", "show", unit, "-p", "ActiveState", "--value"],
                       text=True, capture_output=True)
    return p.stdout.strip()


def follow():
    print(f"Service: {UNIT}\nLog:     {LOG}\nStop:    sudo systemctl stop {UNIT}", flush=True)
    print("Ctrl-C stops log viewing only; the service continues.\n", flush=True)
    try:
        subprocess.run(["tail", "-n", "60", "-F", str(LOG)], check=False)
    except KeyboardInterrupt:
        print("\nLog detached; systemd service is not stopped.", flush=True)


def launch():
    require(os.geteuid() != 0 and pwd.getpwuid(os.getuid()).pw_name == USER,
            "run as the service user (the launcher will request sudo)")
    if service_state(UNIT) in ("active", "activating", "reloading"):
        follow()
        return
    require(service_state(OLD_UNIT) in ("inactive", "failed", ""),
            "stop the previous Flash Next service first")
    require(MODEL.joinpath("config.json").is_file() and PYTHON.is_file(),
            "model or venv missing")
    # Validate all immutable evidence before asking systemd to start.
    verify_reference(full=False)
    # Refresh the timestamp and install a root-owned copy.
    try:
        run(["sudo", "-v"])
    except subprocess.CalledProcessError:
        # Headless launch: sudo -v forces interactive authentication when any
        # password rule matches, even though NOPASSWD:ALL also matches. Verify
        # root privileges non-interactively instead; every subsequent sudo
        # call in this script works headless under the NOPASSWD rule.
        run(["sudo", "-n", "true"])
    # Install a root-owned transient copy in /run rather than execute a
    # mutable user-home script as root after systemd activation.
    run(["sudo", "install", "-o", "root", "-g", "root", "-m", "0755",
         str(Path(__file__).resolve()), str(PID_SCRIPT)])
    run(["sudo", "systemd-run", "--unit=" + UNIT.removesuffix(".service"),
         "--description=Qwen3.8 Flash Next TP8 BF16 MTP2 C32 512K HiSparse",
         "--collect", "--no-block",
         "--property=Type=exec", "--property=Restart=no",
         "--property=KillMode=control-group", "--property=TimeoutStopSec=240s",
         "--property=LimitMEMLOCK=infinity", "--property=LimitNOFILE=32768",
         "--property=LimitCORE=0", "--property=TasksMax=infinity",
         "--property=OOMPolicy=stop", "--property=StandardInput=null",
         "--property=StandardOutput=append:" + str(LOG),
         "--property=StandardError=inherit",
         "--", "/usr/bin/python3", "-I", str(PID_SCRIPT), "--supervisor"])
    follow()


def verify_reference(full):
    require(sha(CAMPAIGN / "STAGE121_FINALIZE_PASS.json") == RECEIPT_SHA,
            "Stage12.1 qualification receipt differs from uploaded receipt")
    receipt = load(CAMPAIGN / "STAGE121_FINALIZE_PASS.json")
    require(receipt["status"] == "PASS" and receipt["concurrency"] == 32
            and receipt["context"] == 524288 and
            receipt["source_check"] == "FULL_CLONE_3060_FILES_AND_PRIOR_NATIVE_EXACT"
            and receipt["new_gpu_collectives"] is False, "qualification receipt")
    for name, want in PINS.items():
        require(sha(REFERENCE / name) == want, "qualified asset drift: " + name)
    require((REFERENCE / "libstage6.so").is_file(), "qualified native binary missing")
    g = load(REFERENCE / "capacity-config.json")
    require(g["concurrency"] == 32 and g["context"] == 524288 and
            g["batch"] == 16384 and g["prefill"] == 400 and
            g["host_bytes"] == 1690 * GIB and g["total"] == 43265 and
            g["prefill_cache_policy"] == "uncached" and
            g["scratch_policy"] == "actual_union_1024_rows", "unexpected geometry")
    if full:
        src = REFERENCE / "source/vllm"
        hashes = {p.relative_to(src).as_posix(): sha(p)
                  for p in src.rglob("*.py") if p.is_file()}
        require(len(hashes) == 3060 and hashes == load(REFERENCE / "source-hashes.json"),
                "qualified 3060-file source clone drift")
        require(sha(ARCHIVE / "residency/C32-compact.qd3rx7yr/residency.cpp") ==
                PINS["residency.cpp"], "native source not identical to qualified compact reference")
    return g


def available():
    for l in Path("/proc/meminfo").read_text().splitlines():
        if l.startswith("MemAvailable:"):
            return int(l.split()[1]) * 1024
    raise RuntimeError("MemAvailable missing")


def isolated_env(work):
    env = dict(FIXED_ENV)
    env.update({
        "PYTHONPATH": str(work) + ":" + str(work / "source"),
        "SRC": str(work / "source/vllm"),
        "PYTHONPYCACHEPREFIX": str(work / "pycache"),
        "C2O_HISPARSE_STAGE6_WORK": str(work),
        "VLLM_CACHE_ROOT": str(work / "vllm-cache"),
        "TRITON_CACHE_DIR": str(work / "triton-cache"),
        "TORCHINDUCTOR_CACHE_DIR": str(work / "inductor-cache"),
    })
    return env


def read_private_json(fd, name):
    # No privileged symlink-following or writes outside the original dirfd.
    try:
        f = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    except FileNotFoundError:
        return None
    with os.fdopen(f, "rb") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_size <= 65536,
                "invalid control file " + name)
        return json.load(stream)


def write_private_json(fd, name, obj, uid, gid):
    tmp = "." + name + "." + secrets.token_hex(8)
    f = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600, dir_fd=fd)
    with os.fdopen(f, "w") as stream:
        json.dump(obj, stream, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
        os.fchown(stream.fileno(), uid, gid)
    os.rename(tmp, name, src_dir_fd=fd, dst_dir_fd=fd)


def supervisor():
    require(os.geteuid() == 0, "supervisor must run under systemd as root")
    account = pwd.getpwnam(USER)
    uid, gid = account.pw_uid, account.pw_gid
    require(uid != 0, "invalid model user")
    # Share the old service's launch lock, and hold it for this unit's lifetime.
    try:
        lock_fd = os.open(LOCK, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o660)
    except FileExistsError:
        lock_fd = os.open(LOCK, os.O_RDWR | os.O_NOFOLLOW)
    else:
        os.fchown(lock_fd, uid, gid)
    with os.fdopen(lock_fd, "r+") as lock:
        require(stat.S_ISREG(os.fstat(lock.fileno()).st_mode), "invalid launch lock")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(service_state(OLD_UNIT) in ("inactive", "failed", ""),
                "previous production service is active")
        require(Path("/dev/kfd").exists(), "GPU device unavailable")
        p = subprocess.run(["fuser", "-v", "/dev/kfd"], capture_output=True, text=True, timeout=30)
        require(p.returncode == 1 and not p.stdout.strip() and not p.stderr.strip(),
                "another GPU process is active or fuser failed")
        s = run(["ss", "-H", "-ltn", "sport = :8000"], capture_output=True, text=True)
        require(not s.stdout.strip(), "TCP port 8000 is occupied")
        g = verify_reference(full=True)
        need = g["host_bytes"] + g["ple_bytes"] + 96 * GIB
        require(available() >= need,
                f"RAM gate: available {available()/GIB:.2f} GiB; need {need/GIB:.2f} GiB before model load")
        require(shutil.disk_usage(SANDBOX).free >= 32 * GIB, "need 32 GiB free for caches/logs")
        work = Path(tempfile.mkdtemp(prefix="hisparse-serve-c32-512k.", dir=SANDBOX))
        log("C32_SERVE_WORK=" + str(work))
        # No writes to original qualification directories. Every run has a
        # fresh plan, nonce, cache, progress log and ARMED markers.
        (work / "source").symlink_to(REFERENCE / "source", target_is_directory=True)
        for name in ("capacity_runtime.py", "stage11c_rope_fix.py", "ple-reference.json", "libstage6.so"):
            shutil.copyfile(REFERENCE / name, work / name)
        g["control_nonce"] = secrets.token_hex(16)
        (work / "capacity-config.json").write_text(json.dumps(g, indent=2) + "\n")
        (work / "native-binary-sha256.txt").write_text(sha(work / "libstage6.so") + "\n")
        (work / "environment.json").write_text(json.dumps(isolated_env(work), indent=2) + "\n")
        # Copy binary from the exact completed attempt; the verified native
        # source and clone are unchanged, no kernel rebuild or new collectives.
        os.chmod(work, 0o700)
        for f in work.iterdir():
            if not f.is_symlink():
                os.chown(f, uid, gid)
                os.chmod(f, 0o600)
        fd = os.open(work, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        os.chown(work, uid, gid)
        try:
            env = isolated_env(work)
            proc = subprocess.Popen([str(PYTHON), "-u", str(PID_SCRIPT), "--engine"],
                cwd=str(work), env=env, stdin=subprocess.DEVNULL,
                user=uid, group=gid, extra_groups=os.getgrouplist(USER, gid))
            log(f"C32_SERVE_ENGINE_PID={proc.pid} USER={USER}")
            reclaimed = False
            api_ready_at = None
            http_verified = False
            started = time.monotonic()
            stopping = False
            def stop(_sig, _frm):
                nonlocal stopping
                stopping = True
            signal.signal(signal.SIGTERM, stop)
            signal.signal(signal.SIGINT, stop)
            try:
                while proc.poll() is None:
                    if stopping:
                        proc.terminate()
                        return proc.wait(timeout=230)
                    request = read_private_json(fd, "reclaim-request.json")
                    if request is not None and not reclaimed:
                        phase = read_private_json(fd, "phase.json")
                        require(request.get("nonce") == g["control_nonce"]
                                and request.get("kind") == "drop_clean_pagecache"
                                and phase is not None and phase.get("phase") == "postload_reclaim",
                                "invalid post-load reclaim request")
                        before = available()
                        # The exact Stage12.1 clean-page-cache-only reclaim.
                        # Do not clear anonymous memory or change kernel NUMA policy.
                        run(["/usr/bin/sync"], timeout=120)
                        Path("/proc/sys/vm/drop_caches").write_text("1\n")
                        after = available()
                        write_private_json(fd, "reclaim-response.json",
                            {"status": "OK", "nonce": g["control_nonce"],
                             "before_effective": before, "after_effective": after}, uid, gid)
                        reclaimed = True
                        log(f"C32_SERVE_RECLAIM=PASS BEFORE_GIB={before/GIB:.2f} AFTER_GIB={after/GIB:.2f}")
                    phase = read_private_json(fd, "phase.json")
                    ready = phase is not None and phase.get("phase") == "api_starting"
                    if not ready:
                        require(time.monotonic() - started < 3600,
                                "startup exceeded one hour; examine service log")
                    if ready:
                        if api_ready_at is None:
                            api_ready_at = time.monotonic()
                        if not http_verified:
                            # The native socket may already be bound but must
                            # actually answer HTTP before reporting readiness.
                            try:
                                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                                with opener.open("http://127.0.0.1:8000/health", timeout=3) as resp:
                                    require(resp.status == 200, "HTTP health response")
                                with opener.open("http://127.0.0.1:8000/v1/models", timeout=3) as resp:
                                    models = json.loads(resp.read(1 << 20))
                                require(any(x.get("id") == SERVED_MODEL for x in models.get("data", [])),
                                        "served model name not returned by native API")
                                http_verified = True
                                log("C32_SERVE_HTTP=PASS MODEL=" + SERVED_MODEL +
                                    " URL=http://0.0.0.0:8000/v1")
                            except (OSError, ValueError, RuntimeError) as e:
                                require(time.monotonic() - api_ready_at < 180,
                                        "native API readiness failed: " + repr(e))
                        # The API is now long-running; retain original 32 GiB
                        # emergency floor, and stop rather than allow disk exhaustion.
                        require(available() >= 32 * GIB, "emergency host RAM floor breached")
                        require(shutil.disk_usage(work).free >= 2 * GIB, "diagnostic disk floor breached")
                    time.sleep(2 if not ready else 15)
                return proc.returncode
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=220)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=10)
        finally:
            os.close(fd)


async def maybe_await(value):
    return await value if inspect.isawaitable(value) else value


async def initialize_engine(engine, work):
    """All allocation and validation happens before native HTTP app startup."""
    from capacity_runtime import (config, atomic, plan_round, validate_numa,
                                  request_reclaim, memory_snapshot, LAYERS)
    from stage11c_rope_fix import audit_resolved
    from vllm import SamplingParams
    g = config()
    require(g["concurrency"] == 32 and g["context"] == 524288, "runtime geometry")

    def phase(name):
        atomic(work / "phase.json", {"phase": name, "time": time.time()})
        (work / "pc2-phase").write_text(name)
        log("C32_SERVE_PHASE=" + name)

    async def rpc(method, **kwargs):
        rows = await maybe_await(engine.collective_rpc(method, timeout=1800, **kwargs))
        require(len(rows) == 8 and sorted(x["rank"] for x in rows) == list(range(8)),
                "RPC rank coverage " + method)
        return sorted(rows, key=lambda x: x["rank"])

    async def numa(name):
        rows = await rpc("c2o_stage8p6_numa_audit")
        atomic(work / (name + ".json"), rows)
        placement = validate_numa(rows, g)
        require(placement["host_bytes"] == g["host_bytes"] and
                placement["misplaced_bytes"] == placement["cross_socket_bytes"] == 0,
                "NUMA placement differs from successful exact policy")
        return placement

    async def memory(name):
        rows = await rpc("c2o_stage9b_live_scratch_audit")
        atomic(work / (name + "-hbm.json"), rows)
        for x in rows:
            b, a = x["before_trim"], x["after_trim"]
            require(b["allocated_bytes"] == a["allocated_bytes"] and
                    a["reserved_bytes"] <= b["reserved_bytes"],
                    "live storage changed by trim")
            require(x["group_slots"] == 1 and x["free_hbm_bytes"] >= 4 * GIB,
                    "post-wave 4 GiB HBM reserve")
            require(all(z["max_scratch_rows"] == 540672 and
                        z["max_union"] <= z["max_allocated_scratch_rows"] <= 540672
                        for z in x["layers"].values()), "scratch cap")
        return min(x["free_hbm_bytes"] for x in rows) / GIB

    # AsyncLLM exposes vllm_config; support the engine protocol getter too.
    cfg = getattr(engine, "vllm_config", None)
    if cfg is None:
        cfg = await maybe_await(engine.get_vllm_config())
    require(cfg is not None and cfg.model_config.max_model_len == 524288 and
            cfg.scheduler_config.max_num_seqs == 32 and
            cfg.scheduler_config.async_scheduling is False and
            cfg.parallel_config.tensor_parallel_size == 8,
            "resolved async frontend changed qualified engine settings")
    audit_resolved(SimpleNamespace(llm_engine=SimpleNamespace(vllm_config=cfg)), work)
    for method in ("collective_rpc", "get_tokenizer", "generate", "reset_prefix_cache"):
        require(callable(getattr(engine, method, None)), "engine API missing " + method)
    alloc = await rpc("c2o_stage7b_allocation")
    atomic(work / "allocation.json", alloc)
    require(all(x["gpu_bytes"] == g["arena_bytes"] and
                x["source_blocks"] == g["counts"][5] + 1 and
                x["source_gpu_bytes"] == 0 and x["bound_meta_layers"] == 13
                for x in alloc), "arena layout")
    ple = await rpc("c2o_stage11a_ple_audit", args=("pinned",))
    atomic(work / "ple-start.json", ple)
    ref = sorted(load(work / "ple-reference.json"), key=lambda x: x["rank"])
    for a, b in zip(ple, ref):
        require(len(a["layers"]) == 1 and a["layers"][0]["device"] == "cpu" and
                a["layers"][0]["pinned"] and a["layers"][0]["raw_lookup_exact"], "PLE storage")
        require(a["layers"][0]["sample_sha256"] == b["layers"][0]["sample_sha256"] and
                a["layers"][0]["weight_bytes"] == b["layers"][0]["weight_bytes"], "PLE data differs")
    phase("host_planning")
    free = await rpc("capacity_release_unused")
    atomic(work / "pre-pool-hbm.json", {"estimated_pool_device_bytes": g["pool_device_bytes"], "ranks": free})
    require(all(x["free_hbm_bytes"] >= g["pool_device_bytes"] + 4 * GIB for x in free),
            "persistent pool HBM reserve")
    atomic(work / "memory-after-model.json", memory_snapshot())
    phase("postload_reclaim")
    await asyncio.to_thread(request_reclaim, work)
    for i, layer in enumerate(LAYERS):
        phase(f"host_registration_round_{i:02d}")
        await asyncio.to_thread(plan_round, work, g, i)
        rows = await rpc("stage12_allocate_layer", args=(layer,))
        atomic(work / f"allocation-round-{i:02d}.json", rows)
        require(all(x["layer"] == layer and x["open"] == i + 1 for x in rows),
                "allocation round coverage")
        atomic(work / f"memory-after-round-{i:02d}.json", memory_snapshot())
        log(f"C32_SERVE_ALLOCATION_ROUND=PASS {i+1}/13 HOST_GIB={(i+1)*8*g['host_pool_bytes']/GIB:.2f}")
    placement = await numa("numa-start")
    log("C32_SERVE_POOLS_READY=PASS " + json.dumps(placement))
    post = await rpc("capacity_release_unused")
    atomic(work / "postpool-trim-hbm.json", post)
    require(all(x["free_hbm_bytes"] >= 4 * GIB for x in post), "persistent pools below HBM reserve")
    (work / "ARMED").touch(exist_ok=False)
    (work / "PREFILL_VERIFY_ARMED").touch(exist_ok=False)

    tok = await maybe_await(engine.get_tokenizer())
    def make(tag, n):
        ids = []
        j = 0
        while len(ids) < n:
            ids.extend(tok.encode(f"{tag} section {j}. Evaluate observation {j*97+11}; compare supporting evidence and verify the conclusion against the earlier document.\n",
                                  add_special_tokens=False))
            j += 1
        return ids[:n]

    async def generate(ids, rid):
        params = SamplingParams(temperature=0, max_tokens=16, ignore_eos=True, logprobs=5)
        final = None
        stream = engine.generate({"prompt_token_ids": ids}, params, rid)
        async for out in stream:
            final = out
        require(final is not None and list(final.prompt_token_ids) == ids and
                len(final.outputs) == 1 and len(final.outputs[0].token_ids) == 16 and
                final.num_cached_tokens == 0, "warmup output/cache mismatch")
        probs = final.outputs[0].logprobs
        require(len(probs) == 16 and all(p and all(math.isfinite(v.logprob)
                for v in p.values()) for p in probs), "nonfinite warmup logprobs")
        return {"request_id": rid, "prompt_tokens": len(ids), "output_tokens": 16}

    phase("warmup")
    warm = await generate(make("Warmup", 8192), "c32-startup-warmup")
    log(f"C32_SERVE_WARMUP=PASS FREE_HBM_GIB={await memory('warmup'):.3f}")
    phase("short_concurrent")
    # Same short C32 prompts and oracle checks as Stage12.1, using the real
    # asynchronous frontend rather than a separate SyncMPClient/barrier.
    short = await asyncio.gather(*(generate(make(f"{i:04d} Short concurrent allocation smoke", 8192),
                                f"c32-startup-smoke-{i}") for i in range(32)))
    free_hbm = await memory("short_concurrent")
    placement = await numa("numa-after-smoke")
    (work / "PREFILL_VERIFY_ARMED").unlink()
    require(await maybe_await(engine.reset_prefix_cache()) is True, "prefix reset failed")
    atomic(work / "C32_SERVE_STARTUP_PASS.json", {"status": "PASS", "warmup": warm,
        "short_concurrent": short, "numa": placement, "min_free_hbm_gib": free_hbm,
        "max_model_len": 524288, "max_num_seqs": 32, "new_gpu_collectives": False,
        "full_model_equivalence": "OPEN", "api_512k_live_test": "OPEN"})
    phase("api_starting")
    log("C32_SERVE_STARTUP=PASS RANKS=8 POOLS=104 CONTEXT=524288 MAX_SEQS=32; starting native OpenAI API")
    # Keep ARMED until worker shutdown. Removing it while requests are active
    # would send the metadata-only cache into a forbidden GPU fallback.


def engine_main():
    require(os.geteuid() != 0 and pwd.getpwuid(os.getuid()).pw_name == USER, "engine must run as the service user")
    work = Path(os.environ["C2O_HISPARSE_STAGE6_WORK"])
    from capacity_runtime import config, atomic, memory_snapshot
    from stage11c_rope_fix import apply_512k_override
    import vllm
    require(Path(vllm.__file__).resolve() == (REFERENCE / "source/vllm/__init__.py").resolve(),
            "loaded vLLM source differs from qualified clone")
    g = config()
    need = g["host_bytes"] + g["ple_bytes"] + 96 * GIB
    require(memory_snapshot()["effective_available"] >= need, "effective RAM/cgroup preflight")
    from vllm.entrypoints.openai import api_server
    from vllm.entrypoints.common import cli_args
    from vllm.entrypoints.launchers.api_server import entry as api_entry
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.engine.arg_utils import AsyncEngineArgs
    make_parser = getattr(cli_args, "make_arg_parser", None)
    if make_parser is None:
        make_parser = getattr(api_server, "make_arg_parser", None) or getattr(api_entry, "make_arg_parser", None)
    require(callable(make_parser), "native CLI parser factory not present")
    parser = make_parser(FlexibleArgumentParser(description="c2o_hisparse native C32 OpenAI API"))
    args = parser.parse_args(SERVE_ARGS)
    # Populate the actual native argparse destinations from the exact LLM
    # constructor values. Avoid version-sensitive spelling of experimental
    # flags and reject missing native fields before model allocation.
    for name, value in EXPECTED_ENGINE.items():
        require(hasattr(args, name), "CLI missing expected engine field " + name)
        setattr(args, name, value)
    require(hasattr(args, "hf_overrides"), "CLI missing hf_overrides")
    args.hf_overrides = apply_512k_override

    def validate_engine_args(e):
        for name, value in EXPECTED_ENGINE.items():
            require(getattr(e, name, None) == value,
                    f"engine argument differs: {name}={getattr(e,name,None)!r}, expected {value!r}")
        require(e.hf_overrides is apply_512k_override, "dual target/MTP callable not retained")
        engram = e.engram_config
        require((engram.get("cpu_offload") if isinstance(engram, dict)
                 else getattr(engram, "cpu_offload", None)) is True, "PLE offloading not retained")
        spec = e.speculative_config
        spec_field = (lambda k: spec.get(k)) if isinstance(spec, dict) else (lambda k: getattr(spec, k, None))
        require(spec_field("method") == "mtp" and spec_field("num_speculative_tokens") == 2,
                "MTP2 config not retained")

    validate_engine_args(AsyncEngineArgs.from_cli_args(args))
    # The native async API server constructs the engine in this context manager,
    # before it builds serving state/listens for requests. Adapt that lifecycle
    # point only; do not patch any vLLM source file or native kernel.
    # The qualified fork has split the API launcher from the legacy
    # entrypoints.openai.api_server shim. Locate the actual globals used by the
    # launcher; patch that context, not just the legacy re-export.
    run_server = getattr(api_entry, "run_server", None) or getattr(api_server, "run_server", None)
    require(callable(run_server), "native API server launcher not found")
    validate = (getattr(cli_args, "validate_parsed_serve_args", None) or
                getattr(api_entry, "validate_parsed_serve_args", None) or
                getattr(api_server, "validate_parsed_serve_args", None))
    if callable(validate):
        validate(args)
    run_fn = inspect.unwrap(run_server)
    caller = run_fn.__globals__.get("run_server_worker")
    targets = [run_fn] + ([inspect.unwrap(caller)] if callable(caller) else [])
    key = "build_async_engine_client"
    builder_scopes = []
    for fn in targets:
        if key + "(" in inspect.getsource(fn) and callable(fn.__globals__.get(key)):
            if not any(fn.__globals__ is x for x in builder_scopes):
                builder_scopes.append(fn.__globals__)
    require(builder_scopes, "native API engine context call site differs")
    original = builder_scopes[0][key]
    require(all(scope[key] is original for scope in builder_scopes), "ambiguous API engine contexts")
    fn = inspect.unwrap(original)
    lower_key = "build_async_engine_client_from_engine_args"
    lower = fn.__globals__.get(lower_key)
    require(callable(lower) and lower_key + "(" in inspect.getsource(fn),
            "native API engine-args context call site differs")
    lower_scope = fn.__globals__
    called = False
    checked = False

    @contextlib.asynccontextmanager
    async def verified_engine_args(engine_args, *a, **kw):
        nonlocal checked
        validate_engine_args(engine_args)
        checked = True
        async with lower(engine_args, *a, **kw) as client:
            yield client

    @contextlib.asynccontextmanager
    async def ready_engine(*a, **kw):
        nonlocal called
        require(not called, "more than one API engine requested")
        called = True
        async with original(*a, **kw) as client:
            require(checked, "native engine argument hook was not invoked")
            await initialize_engine(client, work)
            yield client

    lower_scope[lower_key] = verified_engine_args
    for scope in builder_scopes:
        scope[key] = ready_engine
    atomic(work / "phase.json", {"phase": "model_loading", "time": time.time()})
    (work / "pc2-phase").write_text("model_loading")
    log("C32_SERVE_ENGINE_ARGUMENTS=PASS; loading native API engine")
    try:
        asyncio.run(run_server(args))
        require(called, "native server never invoked startup adapter")
    finally:
        # The native API context shuts down its engine and workers. Keep
        # ARMED present until all workers are gone; do not free live pools.
        for scope in builder_scopes:
            scope[key] = original
        lower_scope[lower_key] = lower


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--supervisor", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--engine", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.supervisor:
        return supervisor()
    if args.engine:
        return engine_main()
    return launch()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as e:
        log("C32_SERVE_FAILED: " + repr(e))
        raise
