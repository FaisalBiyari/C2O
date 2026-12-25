#!/bin/bash
# serve-c32-524k-cdna2.sh — C2O QFN C32 x 524,288 on CDNA2 (gfx90a / MI250X)
# Generic deployment for the verified `cdna2` branch (tag c2o-cdna2-20261222).
# Self-daemonizing, fail-closed preflights, port 8000 by default.
#
# Required env:
#   C2O_SRC      source tree root (this repo checkout)
#   C2O_BUILD    build dir containing venv/ (venv with torch 2.14+rocm10.1)
#   C2O_MODEL    model directory (Qwen3.8-Flash-Next)
#   C2O_PLAN_DIR directory holding the H4 production plan (generate once per host)
# Optional:
#   C2O_PORT (8000)  C2O_CTX (524288)  C2O_CONC (32)  C2O_USER (current user)
#   C2O_PIN          commit SHA to pin (fail-closed if HEAD differs or tree dirty)
#   C2O_LOCK         lock file (default: $C2O_SRC/.serve-c32.lock)
#   C2O_DRY_RUN=1    write the generated server script to stdout, do not exec
#   C2O_EXTRA_ARGS   extra vLLM serve args appended after the fixed EXTRA block;
#   (HISPARSE_SERVE_* env values are baked into the generated inner script at
#                     generation time; export them before invoking the launcher)
#                     must not duplicate base keys (vLLM FlexibleArgumentParser
#                     rejects duplicates; see serve_c2o_hisparse.py)
#   C2O_VISION       0 (text regime, default) or 1 (multimodal: 4 images
#                    + 1 video per prompt, 4,096 tokens/image pixel cap)
#
# STOP: PID=$(ss -H -ltnp "sport = :$C2O_PORT" | grep -oE "pid=[0-9]+" | head -1 | cut -d= -f2)
#       kill -TERM -$(ps -o pgid= -p $PID); verify port free + /dev/kfd holders = 0
(
set -euo pipefail

: "${C2O_SRC:?set C2O_SRC to the repo checkout}"
: "${C2O_BUILD:?set C2O_BUILD to the build dir containing venv/}"
: "${C2O_MODEL:?set C2O_MODEL to the model directory}"
: "${C2O_PLAN_DIR:?set C2O_PLAN_DIR to the H4 plan directory}"
C2O_PORT=${C2O_PORT:-8000}
C2O_CTX=${C2O_CTX:-524288}
C2O_CONC=${C2O_CONC:-32}
C2O_USER=${C2O_USER:-$(id -un)}
C2O_LOCK=${C2O_LOCK:-$C2O_SRC/.serve-c32.lock}
C2O_EXTRA_ARGS=${C2O_EXTRA_ARGS:-}
CG_BAKED=${HISPARSE_SERVE_COMPILE_ARGS:---compilation-config.mode=0 --compilation-config.cudagraph_mode=FULL_DECODE_ONLY}

cd "$C2O_SRC"

# --- optional commit pin: fail-closed before any lock/GPU work ---------------
if [ -n "${C2O_PIN:-}" ]; then
    HEAD_NOW=$(git rev-parse HEAD)
    if [ "$HEAD_NOW" != "$C2O_PIN" ]; then
        echo "FATAL: tree HEAD ${HEAD_NOW} != pinned ${C2O_PIN}."
        exit 1
    fi
    if [ -n "$(git status --porcelain | grep -v '^??' || true)" ]; then
        echo "FATAL: tracked working tree is dirty — refusing to boot uncommitted changes:"
        git status --short | grep -v '^??' | head -10
        exit 1
    fi
    echo "pin OK: HEAD ${HEAD_NOW}"
fi
# -----------------------------------------------------------------------------

mkdir -p "$(dirname "$C2O_LOCK")"
exec 9>"$C2O_LOCK"
flock -n 9 || { echo "FATAL: another instance holds $C2O_LOCK"; exit 1; }

if pgrep -f '[s]erve_c2o_hisparse.py' >/dev/null; then
    echo "FATAL: C2O server already running."
    exit 1
fi
if [ -n "$(ss -H -ltn "sport = :$C2O_PORT")" ]; then
    echo "FATAL: Port $C2O_PORT already occupied."
    exit 1
fi

VENV=$C2O_BUILD/venv
# SDK layout: ask the venv python itself (bulletproof). pyvenv.cfg
# version_info carries the patch number (3.14.4) but the lib dir does not
# (lib/python3.14); and bin/python is a symlink that readlink resolves
# OUTSIDE the venv (to /usr/bin, yielding "bin").
VENV_SITE=$("$VENV/bin/python" -c "import site; print(site.getsitepackages()[0])")
: "${VENV_SITE:?venv broken ($VENV/bin/python does not report site-packages)}"
case "$VENV_SITE" in "$VENV"/*) ;; *) echo "FATAL: site-packages $VENV_SITE not inside $VENV"; exit 1;; esac
SDK=$VENV_SITE
SDK_DEV=$SDK/_rocm_sdk_devel
SDK_CORE=$SDK/_rocm_sdk_core
LOGF=$C2O_BUILD/serve-c32.log

# Inner server script: generated with all values expanded HERE (we control
# them), so the executed file needs no further quoting layers.
INNER=$(mktemp "$C2O_BUILD/.serve-c32-inner.XXXXXX")
trap 'rm -f "$INNER"' EXIT

cat > "$INNER" <<EOF
#!/bin/bash
set -euo pipefail
ulimit -l unlimited || exit 1
ulimit -n 1048576 || exit 1

exec sudo -n -u $C2O_USER env \\
  -u PYTHONHOME \\
  -u PYTHONPATH \\
  -u LD_PRELOAD \\
  -u HIP_VISIBLE_DEVICES \\
  -u ROCR_VISIBLE_DEVICES \\
  -u GPU_DEVICE_ORDINAL \\
  -u HSA_OVERRIDE_GFX_VERSION \\
  -u PYTORCH_CUDA_ALLOC_CONF \\
  -u PYTORCH_HIP_ALLOC_CONF \\
  -u PYTORCH_ALLOC_CONF \\
  -u HISPARSE_NUMA_BIND \\
  -u C2O_H4_PLAN \\
  -u C2O_H4_HOMES \\
  HOME=/home/$C2O_USER \\
  USER=$C2O_USER \\
  LOGNAME=$C2O_USER \\
  ROCM_PATH=$SDK_DEV \\
  ROCM_HOME=$SDK_DEV \\
  HIP_PATH=$SDK_DEV \\
  HIP_CLANG_PATH=$SDK_DEV/lib/llvm/bin \\
  HIP_DEVICE_LIB_PATH=$SDK_CORE/lib/llvm/amdgcn/bitcode \\
  LD_LIBRARY_PATH=$SDK_DEV/lib:$SDK_DEV/lib/rocm_sysdeps/lib:$SDK_CORE/lib:$SDK_CORE/lib/rocm_sysdeps/lib \\
  PATH=$VENV/bin:$SDK_DEV/bin:$SDK_DEV/lib/llvm/bin:$SDK_CORE/bin:/usr/local/bin:/usr/bin:/bin \\
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \\
  HSA_NO_SCRATCH_RECLAIM=1 \\
  ROCPROFILER_QUEUE_INTERPOSITION=0 \\
  DEBUG_CLR_DEVICE_ORDERING_EDGE=2 \\
  HSA_ENABLE_SDMA=0 \\
  HSA_FORCE_STD_CONCURRENT=1 \\
  NCCL_ALGO=Tree \\
  NCCL_MIN_NCHANNELS=112 \\
  TORCH_BLAS_PREFER_HIPBLASLT=1 \\
  C2O_H4_ENABLE=1 \\
  C2O_H4_PLAN_DIR=$C2O_PLAN_DIR \\
  C2O_SMALLM_DISPATCH=1 \\
  C2O_FORCE_MM=1 \\
  PYTORCH_TUNABLEOP_ENABLED=1 \\
  PYTORCH_TUNABLEOP_TUNING=0 \\
  PYTORCH_TUNABLEOP_FILENAME=\${C2O_TUNABLE_CACHE:-$C2O_BUILD/tunable_cache.json} \\
  OMP_NUM_THREADS=8 \\
  TOKENIZERS_PARALLELISM=false \\
  PYTHONNOUSERSITE=1 \\
  PYTHONUNBUFFERED=1 \\
  VLLM_NO_USAGE_STATS=1 \\
  VLLM_ENGINE_READY_TIMEOUT_S=3600 \\
  VLLM_USE_RUST_FRONTEND=0 \\
  VLLM_WORKER_MULTIPROC_METHOD=spawn \\
  HISPARSE_SERVE_EAGER=0 \\
  C2O_QSA_ALLOW_MTP=${C2O_QSA_ALLOW_MTP:-0} \\
  C2O_SPEC_EAGER=${C2O_SPEC_EAGER:-0} \\
  C2O_POOL_EXTRA_SEGMENTS=${C2O_POOL_EXTRA_SEGMENTS:-0} \\
  C2O_GLOBAL_RESERVE_GIB=${C2O_GLOBAL_RESERVE_GIB:-0} \\
  C2O_POOL_NODE_FLOOR_GIB=${C2O_POOL_NODE_FLOOR_GIB:-0} \\
  C2O_POOL_WORKER_FLOOR_GIB=${C2O_POOL_WORKER_FLOOR_GIB:-0} \\
  HISPARSE_POOL_MLOCK=${HISPARSE_POOL_MLOCK:-0} \\
  C2O_VISION=${C2O_VISION:-0} \\
  C2O_DRIFT_DEBUG=${C2O_DRIFT_DEBUG:-0} \\
  C2O_DRIFT_GUARD=${C2O_DRIFT_GUARD:-0} \\
  C2O_DRIFT_GUARD_EPS=${C2O_DRIFT_GUARD_EPS:-0.05} \\
  C2O_DRIFT_GUARD_DEBUG=${C2O_DRIFT_GUARD_DEBUG:-0} \\
  C2O_LOGITS_SHA=${C2O_LOGITS_SHA:-0} \\
  VLLM_BATCH_INVARIANT=${VLLM_BATCH_INVARIANT:-0} \\
  C2O_LOGITS_SHA_FILE=${C2O_LOGITS_SHA_FILE:-} \\
  C2O_LAYER_SHA=${C2O_LAYER_SHA:-0} \\
  C2O_LAYER_SHA_FILE=${C2O_LAYER_SHA_FILE:-} \\
  HISPARSE_SERVE_GMU=0.92 \\
  HISPARSE_SERVE_MBT=16384 \\
  HISPARSE_SERVE_HOST=0.0.0.0 \\
  HISPARSE_SERVE_COMPILE_ARGS="${CG_BAKED//\"/\\\"}" \\
  HISPARSE_SERVE_EXTRA_ARGS="
--served-model-name Qwen3.8-Flash-Next \\
--enable-prefix-caching \\
--prefix-caching-hash-algo sha256 \\
--prefix-cache-retention-interval 4032 \\
--enable-mamba-shared-prefix-checkpoint \\
--scheduling-policy fcfs \\
--generation-config auto \\
--enable-auto-tool-choice \\
--tool-call-parser qwen3_coder \\
--reasoning-parser qwen3 \\
--default-chat-template-kwargs {\"preserve_thinking\":true} \\
--enable-per-request-metrics \\
--enable-force-include-usage \\
--enable-prompt-tokens-details \\
--stream-interval 1 ${C2O_EXTRA_ARGS//\"/\\\"}" \\
  "$VENV/bin/python" \\
  -c '
import runpy
import torch

GIB = 2 ** 30

if torch.cuda.device_count() != 8:
    raise RuntimeError("Expected eight visible GPUs")

for i in range(8):
    free, total = torch.cuda.mem_get_info(i)
    budget = total * 0.92
    reserve = total - budget
    print(
        f"GPU {i}: free={free/GIB:.2f} GiB, "
        f"budget={budget/GIB:.2f} GiB, "
        f"nominal reserve={reserve/GIB:.2f} GiB",
        flush=True,
    )
    if free < budget or reserve < 4 * GIB:
        raise RuntimeError(f"GPU {i}: 0.92 HBM preflight FAILED")

print("HBM_PREFLIGHT_PASS", flush=True)

runpy.run_path(
    "$C2O_SRC/examples/deployment/serve_c2o_hisparse.py",
    run_name="__main__",
)
' \\
  --model "$C2O_MODEL" \\
  --context $C2O_CTX \\
  --concurrency $C2O_CONC \\
  --port $C2O_PORT \\
  --launch
EOF

if [ "${C2O_DRY_RUN:-0}" = "1" ]; then
    echo "=== DRY RUN: generated inner server script (not executed) ==="
    cat "$INNER"
    bash -n "$INNER" && echo "=== inner script syntax OK ==="
    KW=$(grep -m1 -- "--default-chat-template-kwargs" "$INNER" | sed 's/.*--default-chat-template-kwargs //' | sed 's/ *\\$//' | sed 's/\\"/"/g')
    python3 -m json.tool <<< "$KW" >/dev/null && echo "template-kwargs JSON OK: $KW" || { echo "FATAL: template-kwargs value is not valid JSON: $KW"; exit 1; }
    exit 0
fi

sudo -n bash -c "bash '$INNER'" 2>&1 | tee -a "$LOGF"
)
