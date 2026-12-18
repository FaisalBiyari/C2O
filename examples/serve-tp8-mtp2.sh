#!/usr/bin/env bash
# ============================================================================
# C2O example launcher — TP8 + MTP:2 + C1 (the lab's decode-latency profile)
# ============================================================================
# Derived from the launcher the lab actually runs, with local paths removed.
# Candidate: optimization knobs retained; CLI updated for the pinned upstream.
#
# Prerequisite: an environment whose `import vllm` resolves to THIS checkout
# (editable install: `uv pip install -e .` from the repo root), on ROCm with
# a native build matching this upstream revision and gfx90a. The historical
# TunableOp cache is fingerprint-locked; regenerate it for a changed stack.
#
# Edit the three variables in CONFIG, then:  ./serve-tp8-mtp2.sh
# Stop:   kill "$(cat /tmp/c2o-serve.pid)"
# Health: curl -sf http://127.0.0.1:8000/health
# ============================================================================
set -euo pipefail

# --------------------------- CONFIG (edit these) ----------------------------
MODEL="${MODEL:-/path/to/your/model}"          # model path or HF repo id
SERVED_NAME="${SERVED_NAME:-c2o-model}"
PORT="${PORT:-8000}"
VENV="${VENV:-}"                               # optional: venv to run under
C2O_ROOT="${C2O_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
LOG="${LOG:-/tmp/c2o-serve.log}"
PIDFILE="${PIDFILE:-/tmp/c2o-serve.pid}"
# -----------------------------------------------------------------------------

PY_BIN="${VENV:+$VENV/bin/python}"; PY_BIN="${PY_BIN:-python3}"

# --- refuse double start ----------------------------------------------------
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "already running (pid $(cat "$PIDFILE")). stop: kill \"$(cat "$PIDFILE")\"" >&2
  exit 1
fi

# --- purity gate: prove C2O code is the code that will run -------------------
"$PY_BIN" - "$C2O_ROOT" <<'PY'
import os, sys, torch, vllm
root = os.path.realpath(sys.argv[1])
real = os.path.realpath(vllm.__file__)
assert real.startswith(root), f"vllm imported from {vllm.__file__}, want it under {root}\n  -> run `uv pip install -e .` from the repo root"
import vllm.model_executor.c2o_smm  # fails loudly if the C2O modules are absent
print(f"purity gate: vllm {vllm.__version__} from {real} | torch {torch.__version__} | C2O modules present")
PY

# --- C2O levers (all default OFF in source; this block is what makes v0.11.0) -
export C2O_ATTN_SEGMENTS="${C2O_ATTN_SEGMENTS:-256}"   # compiled-in default; explicit here
export C2O_PREFILL_BLOCKM="${C2O_PREFILL_BLOCKM:-128}"
export C2O_PAD_GEMM="${C2O_PAD_GEMM:-1}"
export C2O_SKINNY_GEMM="${C2O_SKINNY_GEMM:-1}"
export C2O_SMALLM_DISPATCH=1
export C2O_SMALLM_VERBOSE=1
export C2O_FORCE_MM=1        # hybrid: M=1 -> wvSplitK, M>=2 -> tuned hipBLASLt

# --- TunableOp: consume the pre-tuned algo cache, no runtime tuning ----------
# NOTE the filename is a GLOB PATTERN: torch expands "x.csv" -> "x?.csv", so
# rank-suffixed files (tunableop-cache-gfx90a0.csv, ...1.csv, ...) merge too.
# A single file works for all ranks because the cache is a per-rank superset.
export PYTORCH_TUNABLEOP_ENABLED="${PYTORCH_TUNABLEOP_ENABLED:-1}"
export PYTORCH_TUNABLEOP_TUNING=0
export PYTORCH_TUNABLEOP_FILENAME="${PYTORCH_TUNABLEOP_FILENAME:-$C2O_ROOT/tunableop/tunableop-cache-gfx90a.csv}"

# --- ROCm / NCCL transport ---------------------------------------------------
export HSA_ENABLE_SDMA=0
export HSA_FORCE_STD_CONCURRENT=1
export HSA_NO_SCRATCH_RECLAIM=1
export TORCH_BLAS_PREFER_HIPBLASLT=1
export NCCL_ALGO=Tree
export NCCL_MIN_NCHANNELS="${NCCL_MIN_NCHANNELS:-112}"
# MTP:2 decode is small-allreduce latency-critical: LL wins for this profile.
# Use Simple instead for prefill/concurrency-heavy profiles (see the nomtp example).
export NCCL_PROTO=LL
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"

: > "$LOG"

# Keep the original Python API frontend for comparison.
export VLLM_USE_RUST_FRONTEND=0
setsid nohup "$PY_BIN" -m vllm.entrypoints.cli.main serve "$MODEL" \
  --served-model-name "$SERVED_NAME" \
  --trust-remote-code \
  --dtype bfloat16 \
  --max-model-len 262144 \
  --tensor-parallel-size 8 \
  --gpu-memory-utilization 0.9 \
  --enable-prefix-caching \
  --max-num-batched-tokens 16384 \
  --max-num-seqs 1 \
  --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":2}" \
  --enable-chunked-prefill \
  --attention-backend TRITON_ATTN \
  --port "$PORT" >> "$LOG" 2>&1 &
echo $! > "$PIDFILE"

echo "launched C2O TP8 MTP:2 | pid=$(cat "$PIDFILE") | port=$PORT | log=$LOG"
echo "stop: kill \"\$(cat $PIDFILE)\"  |  health: curl -sf http://127.0.0.1:$PORT/health"

# --- live tail (Ctrl-C here leaves the server running) -----------------------
tail -F "$LOG"
