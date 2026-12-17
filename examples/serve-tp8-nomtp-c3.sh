#!/usr/bin/env bash
# ============================================================================
# C2O example launcher — TP8 + no MTP + C3 (prefill / concurrency profile)
# ============================================================================
# Same C2O levers as serve-tp8-mtp2.sh; three differences that define this
# profile: no speculative config, --max-num-seqs 3, and NCCL_PROTO=Simple
# (large-flit prefill allreduces favour Simple; LL regresses small-flit AR on
# some P2P topologies).
#
# Edit CONFIG, then:  ./serve-tp8-nomtp-c3.sh
# ============================================================================
set -euo pipefail

# --------------------------- CONFIG (edit these) ----------------------------
MODEL="${MODEL:-/path/to/your/model}"
SERVED_NAME="${SERVED_NAME:-c2o-model}"
PORT="${PORT:-8000}"
VENV="${VENV:-}"
C2O_ROOT="${C2O_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
LOG="${LOG:-/tmp/c2o-serve-c3.log}"
PIDFILE="${PIDFILE:-/tmp/c2o-serve-c3.pid}"
# -----------------------------------------------------------------------------

PY_BIN="${VENV:+$VENV/bin/python}"; PY_BIN="${PY_BIN:-python3}"

if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "already running (pid $(cat "$PIDFILE")). stop: kill \"$(cat "$PIDFILE")\"" >&2
  exit 1
fi

"$PY_BIN" - "$C2O_ROOT" <<'PY'
import os, sys, torch, vllm
root = os.path.realpath(sys.argv[1])
real = os.path.realpath(vllm.__file__)
assert real.startswith(root), f"vllm imported from {vllm.__file__}, want it under {root}"
import vllm.model_executor.c2o_smm
print(f"purity gate: vllm {vllm.__version__} from {real} | torch {torch.__version__} | C2O modules present")
PY

# --- C2O levers --------------------------------------------------------------
export C2O_ATTN_SEGMENTS="${C2O_ATTN_SEGMENTS:-256}"
export C2O_PREFILL_BLOCKM="${C2O_PREFILL_BLOCKM:-128}"
export C2O_PAD_GEMM="${C2O_PAD_GEMM:-1}"
export C2O_SKINNY_GEMM="${C2O_SKINNY_GEMM:-1}"
export C2O_SMALLM_DISPATCH=1
export C2O_SMALLM_VERBOSE=1
export C2O_FORCE_MM=1

# --- TunableOp ---------------------------------------------------------------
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
export NCCL_PROTO=Simple     # prefill/concurrency profile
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
  --max-num-seqs 3 \
  --enable-chunked-prefill \
  --attention-backend TRITON_ATTN \
  --port "$PORT" >> "$LOG" 2>&1 &
echo $! > "$PIDFILE"

echo "launched C2O TP8 NOMTP C3 | pid=$(cat "$PIDFILE") | port=$PORT | log=$LOG"
echo "stop: kill \"\$(cat $PIDFILE)\"  |  health: curl -sf http://127.0.0.1:$PORT/health"

tail -F "$LOG"
