#!/bin/bash
# Standard vllm serve on the v0.35 release tree: QSA attention, KV in HBM,
# NO HiSparse connector. Self-daemonizing (setsid nohup), status file, log.
# A/B-C: isolate the HiSparse overhead vs the legacy 70 t/s stock-style stack.
set -uo pipefail
R=${C2O_ROOT:?set C2O_ROOT to the C2O install root (builds/ src/ receipts/)}
B=$R/builds/v0350-rocm101-gfx90a
S=$R/src/c2o-hisparse-v0350-20261218
VENV=$B/venv
SDK_DEV=$VENV/lib/python3.14/site-packages/_rocm_sdk_devel
SDK_CORE=$VENV/lib/python3.14/site-packages/_rocm_sdk_core
CTX=${HISPARSE_CTX:-8192}
LABEL="serve-v0350-C1x${CTX}-nohisparse-legacy"
LOG=$R/receipts/$LABEL.log
STATUS=$B/$LABEL.status
PIDF=$B/$LABEL.pid

if [ -f "$PIDF" ] && kill -0 "$(cat $PIDF)" 2>/dev/null; then
  echo "already running (pid $(cat $PIDF))"; exit 1
fi
: > "$LOG"
{
  echo "label=$LABEL"
  echo "mode=STANDARD-NHISPARSE"
  echo "ctx=$CTX"
} > "$STATUS"

setsid sudo -n sh -c "ulimit -l unlimited; ulimit -n 1048576 2>/dev/null; exec sudo -n -u ${C2O_USER:-$(id -un)} sh -c '
export ROCM_PATH=$SDK_DEV ROCM_HOME=$SDK_DEV HIP_PATH=$SDK_DEV
export HIP_CLANG_PATH=$SDK_DEV/lib/llvm/bin
export HIP_DEVICE_LIB_PATH=$SDK_CORE/lib/llvm/amdgcn/bitcode
export LD_LIBRARY_PATH=$SDK_DEV/lib:$SDK_DEV/lib/rocm_sysdeps/lib:$SDK_CORE/lib:$SDK_CORE/lib/rocm_sysdeps/lib
export PATH=$VENV/bin:$SDK_DEV/bin:$SDK_DEV/lib/llvm/bin:$SDK_CORE/bin:/usr/local/bin:/usr/bin:/bin
export HSA_NO_SCRATCH_RECLAIM=1
export C2O_SMALLM_DISPATCH=1 C2O_FORCE_MM=1 PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=0 PYTORCH_TUNABLEOP_FILENAME=${C2O_TUNABLE_CACHE:-$R/receipts/c2e_tunable_cache.json} HSA_ENABLE_SDMA=0 HSA_FORCE_STD_CONCURRENT=1 NCCL_ALGO=Tree NCCL_MIN_NCHANNELS=112 TORCH_BLAS_PREFER_HIPBLASLT=1
export PYTHONPATH=$S
cd /tmp
exec $VENV/bin/python -m vllm.entrypoints.openai.api_server --model ${C2O_MODEL:?set C2O_MODEL to the model directory} --served-model-name qwen38-flash-next --trust-remote-code --dtype bfloat16 --max-model-len $CTX --tensor-parallel-size 8 --language-model-only --gpu-memory-utilization 0.85 --max-num-batched-tokens 16384 --max-num-seqs 8 --enable-chunked-prefill --no-enable-prefix-caching --port ${C2O_PORT:-8000} --compilation-config.cudagraph_mode=FULL_DECODE_ONLY --compilation-config.mode=0 --seed 123
'" >> "$LOG" 2>&1 < /dev/null &
WPID=$!
echo $WPID > "$PIDF"
echo "pgid=$WPID" >> "$STATUS"
echo "launched $LABEL pid=$WPID log=$LOG"
