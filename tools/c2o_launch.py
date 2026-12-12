#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Foreground, loopback-only launcher for the unqualified C2O candidate."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILES = {"mtp2": ("1", "LL"), "nomtp-c3": ("3", "Simple")}
TUNING = {
    "C2O_ATTN_SEGMENTS": ("16", "256"),
    "C2O_PREFILL_BLOCKM": (None, "128"),
    "C2O_PAD_GEMM": ("0", "1"),
    "C2O_SKINNY_GEMM": ("0", "1"),
    "C2O_SMALLM_DISPATCH": ("0", "1"),
    "C2O_GEMV": ("0", "0"),
    "C2O_FORCE_MM": ("0", "0"),
    "C2O_SMALLM_VERBOSE": ("0", "0"),
    "C2O_EAGER_LCTX_TOKENS": ("0", "0"),
}
TRANSPORT = {
    "HSA_ENABLE_SDMA": "0",
    "HSA_FORCE_STD_CONCURRENT": "1",
    "HSA_NO_SCRATCH_RECLAIM": "1",
    "TORCH_BLAS_PREFER_HIPBLASLT": "1",
    "NCCL_ALGO": "Tree",
    "NCCL_MIN_NCHANNELS": "112",
}
PHASE_OPTIONS = (
    "C2O_ATTN_TILE", "C2O_ATTN_WARPS", "C2O_ATTN_STAGES",
    "C2O_PREFILL_TILE", "C2O_PREFILL_WARPS", "C2O_PREFILL_STAGES",
    "C2O_ATTN_SCRATCH_MAX_MIB", "C2O_SHAPE_CENSUS",
)


def flag(env, name):
    value = env.get(name, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1")
    return value == "1"


def launch_config(profile, source_env):
    if profile not in PROFILES:
        raise ValueError("Unknown C2O profile")
    env = dict(source_env)
    experimental = flag(env, "C2O_EXPERIMENTAL_TUNING")
    trust_code = flag(env, "C2O_TRUST_LOCAL_MODEL_CODE")
    # No public listener: upstream API-key coverage is not comprehensive.
    host = env.get("HOST", "127.0.0.1")
    if host not in ("127.0.0.1", "::1"):
        raise ValueError("HOST must be loopback; use an authenticated proxy or SSH tunnel")
    port = int(env.get("PORT", "8000"))
    if not 1 <= port <= 65535:
        raise ValueError("PORT must be between 1 and 65535")
    model = Path(env.get("MODEL", "")).expanduser()
    if not env.get("MODEL") or not model.is_dir():
        raise ValueError("MODEL must name an existing local model directory")
    model = model.resolve()
    name = env.get("SERVED_NAME", "c2o-model")
    if not name or name.startswith("-") or any(c.isspace() for c in name):
        raise ValueError("SERVED_NAME must be a nonempty name without whitespace")
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    env["VLLM_NO_USAGE_STATS"] = "1"
    # Do not silently load a different package via PYTHONPATH or a user site.
    env.pop("PYTHONPATH", None)
    env["PYTHONNOUSERSITE"] = "1"
    # Native preflight checks the existing visibility mask; do not replace it.
    for key, (baseline, tuned) in TUNING.items():
        value = env.get(key, tuned) if experimental else baseline
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    if not experimental:
        for key in PHASE_OPTIONS:
            env.pop(key, None)
        for key in (*TRANSPORT, "NCCL_PROTO"):
            env.pop(key, None)
    else:
        for key, value in TRANSPORT.items():
            env.setdefault(key, value)
        env.setdefault("NCCL_PROTO", PROFILES[profile][1])
    # The bundled cache belongs to the previous Torch/HIP/BLAS fingerprint.
    # A separate qualification run must establish a new cache before reuse.
    env["PYTORCH_TUNABLEOP_ENABLED"] = "0"
    env["PYTORCH_TUNABLEOP_TUNING"] = "0"
    env.pop("PYTORCH_TUNABLEOP_FILENAME", None)
    if flag(env, "C2O_FORCE_MM"):
        raise ValueError("C2O_FORCE_MM requires separate TunableOp requalification")
    rows, _ = PROFILES[profile]
    args = [
        sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", str(model),
        "--served-model-name", name, "--host", host, "--port", str(port),
        "--dtype", "bfloat16", "--max-model-len", "262144",
        "--tensor-parallel-size", "8", "--gpu-memory-utilization", "0.9",
        "--enable-prefix-caching", "--max-num-batched-tokens", "16384",
        "--max-num-seqs", rows, "--enable-chunked-prefill",
        "--mamba-cache-mode", "align", "--attention-backend", "TRITON_ATTN",
    ]
    if profile == "mtp2":
        args += ["--speculative-config", '{"method":"mtp","num_speculative_tokens":2}']
    if trust_code:
        args.append("--trust-remote-code")
    return args, env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("--check", action="store_true", help="validate launch policy only")
    args = parser.parse_args()
    try:
        command, env = launch_config(args.profile, os.environ)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.check:
        print("Launch policy valid (native compatibility not checked).")
        return 0
    # Use a single interpreter and working tree for the gate and server.
    os.chdir(ROOT)
    subprocess.run(
        [sys.executable, str(ROOT / "tools/c2o_runtime_preflight.py"), "--devices", "8"],
        env=env, check=True,
    )
    # No nohup, shared /tmp logs, PID files, detached children or PID-based kill.
    # The terminal/service manager owns the foreground vLLM process.
    os.execve(sys.executable, command, env)


if __name__ == "__main__":
    raise SystemExit(main())
