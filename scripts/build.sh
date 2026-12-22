#!/usr/bin/env bash
# build.sh — from-scratch C2O CDNA2 (gfx90a / MI250X) build.
#
# LOCATION-INDEPENDENT: works from any checkout of this repo (git clone or a
# plain copy) as long as this file is <tree>/scripts/build.sh. All paths are
# derived from this file's own location; nothing is hardcoded.
#
# Produces a ready-to-serve tree:
#   <tree>/venv/             CPython (3.12-3.14 auto) + ROCm 10.1 SDK (AMD index)
#                            + torch 2.14.0+rocm10.1.0 + vLLM develop-installed
#                            from THIS tree
#   <tree>/tunable_cache.json  (committed at the repo root — the launcher reads
#                            it by default; no install step needed)
#
# Staged and resume-safe: markers in <tree>/.build/; re-run after a stage
# failure to continue past completed work. Force a stage: rm <tree>/.build/<stage>.done
#
# Usage:          bash scripts/build.sh
# Env overrides:  C2O_PYTHON    python binary (default: auto python3.14 -> 3.13 -> 3.12)
#                 C2O_MAX_JOBS  compile parallelism (default: nproc)
#                 C2O_AMD_INDEX wheel index (default: AMD rocm whl-next)
#                 C2O_PIP_EXTRA extra pip index (default: pypi.org)
#
# Every stage encodes a lesson from the 12-22 from-scratch release exercise
# (see docs/cdna2/BUILD-CDNA2.md): uv venvs need --seed, the build toolchain is
# NOT in rocm.txt, the venv bin must be on PATH for setup.py cmake discovery,
# rocm-sdk init expands the devel payload, and amdsmi==27.2.0 (in rocm.txt) is
# required for vLLM 0.35 ROCm platform detection.
set -uo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
TREE=$(dirname "$SCRIPT_DIR")
VENV=$TREE/venv
LOG=$TREE/build.log
MARK=$TREE/.build
AMD_INDEX=${C2O_AMD_INDEX:-https://stable.repo.amd.com/rocm/whl-next/}
PIP_EXTRA=${C2O_PIP_EXTRA:-https://pypi.org/simple/}
MAX_JOBS=${C2O_MAX_JOBS:-$(nproc)}

mkdir -p "$MARK"
stage() { echo; echo "########## STAGE $1 ########## $(date '+%F %T')"; }
mark()  { date '+%F %T' > "$MARK/$1.done"; }
skip()  { if [ -f "$MARK/$1.done" ]; then echo "STAGE $1: already done (marker) — skipping (force: rm $MARK/$1.done)"; return 0; fi; return 1; }
fail()  { echo "########## STAGE $1 FAILED rc=$2 ########## $(date '+%F %T')" | tee -a "$LOG"; exit $2; }
pipi()  { "$VENV/bin/python" -m pip "$@"; }

stage preflight
# Repo sanity: this script must sit in <tree>/scripts/ of a full checkout.
for f in setup.py requirements/rocm.txt tunable_cache.json \
         examples/deployment/serve-c32-524k-cdna2.sh scripts/serve-qwen3.8-flash-next.sh; do
    [ -f "$TREE/$f" ] || { echo "FATAL: $TREE/$f missing — is this a full checkout of the C2O repo?"; exit 1; }
done
# Python: explicit C2O_PYTHON wins; else the newest of 3.14 / 3.13 / 3.12.
if [ -n "${C2O_PYTHON:-}" ]; then
    PYBIN=$C2O_PYTHON
else
    PYBIN=""
    for c in python3.14 python3.13 python3.12; do
        command -v "$c" >/dev/null 2>&1 && { PYBIN=$(command -v "$c"); break; }
    done
fi
[ -x "$PYBIN" ] || { echo "FATAL: no CPython 3.12-3.14 found. Install one or set C2O_PYTHON=/path/to/python3.1x"; exit 1; }
PYVER=$("$PYBIN" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
# uv is optional but preferred (it can fetch the interpreter itself).
UV=$(command -v uv 2>/dev/null || true)
if [ -z "$UV" ] && [ -x "$HOME/.local/bin/uv" ]; then UV=$HOME/.local/bin/uv; fi
# Disk: the built tree is ~20G (venv + SDK + develop artifacts); require 30G free.
AVAIL_KB=$(df -Pk "$TREE" | awk 'NR==2 {print $4}')
AVAIL_G=$((AVAIL_KB / 1024 / 1024))
[ "$AVAIL_G" -ge 30 ] || { echo "FATAL: need >= 30G free on the filesystem holding $TREE, have ${AVAIL_G}G"; exit 1; }
echo "preflight OK: tree=$TREE python=$PYBIN (cp$PYVER) uv=${UV:-none} max_jobs=$MAX_JOBS avail=${AVAIL_G}G" | tee -a "$LOG"

stage venv
if skip venv; then :; else
    if [ -n "$UV" ] && [ -x "$UV" ]; then
        # uv venvs have NO pip unless --seed is passed (release defect #1).
        "$UV" venv --seed --python "$PYVER" "$VENV" 2>&1 | tee -a "$LOG" || fail venv $?
    else
        "$PYBIN" -m venv "$VENV" 2>&1 | tee -a "$LOG" || fail venv $?
    fi
    # Resume-safety: an existing venv may predate --seed.
    if ! "$VENV/bin/python" -m pip --version >/dev/null 2>&1; then
        "$VENV/bin/python" -m ensurepip --upgrade 2>&1 | tee -a "$LOG" || fail venv-pip $?
    fi
    grep -E "version_info|home" "$VENV/pyvenv.cfg" | tee -a "$LOG"
    mark venv
fi

stage sdk
if skip sdk; then :; else
    pipi install --index-url "$AMD_INDEX" --extra-index-url "$PIP_EXTRA" \
        "rocm[libraries,devel,device-gfx90a]==10.1.0" \
        "torch[device-gfx90a]==2.14.0+rocm10.1.0" \
        "torchvision[device-gfx90a]==0.29.2+rocm10.1.0" \
        "triton==3.8.0+git669b31ac.rocm10.1.0" \
        "pybind11==3.0.4" 2>&1 | tee -a "$LOG" || fail sdk $?
    "$VENV/bin/python" -m pip list 2>/dev/null | grep -iE "^(torch|triton|rocm) " | tee -a "$LOG"
    mark sdk
fi

stage deps
if skip deps; then :; else
    pipi install --index-url "$AMD_INDEX" --extra-index-url "$PIP_EXTRA" \
        -r "$TREE/requirements/rocm.txt" 2>&1 | tee -a "$LOG" || fail deps $?
    # Build toolchain (release defect #2): not pinned in rocm.txt; setup.py's
    # cmake discovery needs the venv bin on PATH for it.
    pipi install --index-url "$AMD_INDEX" --extra-index-url "$PIP_EXTRA" \
        "cmake==3.31.10" "ninja==1.13.2" "setuptools" "wheel" 2>&1 | tee -a "$LOG" || fail deps-buildtools $?
    mark deps
fi

stage sdkinit
if skip sdkinit; then :; else
    # rocm-sdk init expands the _rocm_sdk_devel payload (release defect #3):
    # math-library headers for HIP compilation + the SDK layout the launcher
    # env expects. Without it, native extensions fail at JIT time, not build
    # time — the worst failure class.
    "$VENV/bin/rocm-sdk" init 2>&1 | tee -a "$LOG" || fail sdkinit $?
    mark sdkinit
fi

stage build
if skip build; then :; else
    cd "$TREE"
    PATH="$VENV/bin:$PATH" \
    VLLM_TARGET_DEVICE=rocm PYTORCH_ROCM_ARCH=gfx90a \
    CMAKE_ARGS="-DCMAKE_HIP_FLAGS=-D_GLIBCXX_ASSERTIONS" CMAKE_HIP_FLAGS="-D_GLIBCXX_ASSERTIONS" \
    MAX_JOBS="$MAX_JOBS" "$VENV/bin/python" setup.py develop 2>&1 | tee -a "$LOG" || fail build $?
    mark build
fi

stage verify
if skip verify; then :; else
    "$VENV/bin/python" - << 'PYEOF' 2>&1 | tee -a "$LOG" || fail verify $?
import vllm
print("vllm:", vllm.__version__, "|", vllm.__file__)
import torch
print("torch:", torch.__version__)
# Production import order (what the server boot does): the model module first.
# amd/qsa.py (`from . import model`) <-> amd/model.py (`from .qsa import ...`)
# is a benign cycle that only breaks if you ENTER from the qsa/ops side;
# entering from the model side (registry order) resolves cleanly.
import vllm.models.qwen4_exp.amd.model
import vllm.models.qwen4_exp.amd.qsa as qsa_mod
from vllm.models.qwen4_exp.amd.ops.qsa import (
    qsa_sparse_paged_attention, qsa_mqa_paged, _ROWS_KERNEL_PROFILES,
)
print("_ROWS_KERNEL_PROFILES:", _ROWS_KERNEL_PROFILES)
assert _ROWS_KERNEL_PROFILES.get(2) == (4, 32, 4), "E1a CDNA2 row-profile entry missing"
assert hasattr(qsa_mod, "Qwen4ExpQSAAttention"), "fused-gate-era qsa module incomplete"
import vllm.v1.hisparse.numa_plan
print("hisparse numa_plan import OK")
print("VERIFY_OK")
PYEOF
    bash -n "$TREE/scripts/serve-qwen3.8-flash-next.sh" || fail verify-syntax $?
    # Tunable cache must sit where the launcher looks by default
    # (PYTORCH_TUNABLEOP_FILENAME=$C2O_BUILD/tunable_cache.json; C2O_BUILD=<tree>).
    [ -s "$TREE/tunable_cache.json" ] || fail verify-cache $?
    echo "tunable_cache.json present at tree root (launcher default path)" | tee -a "$LOG"
    # Full pre-boot self-test: dry-run the serve script (generates the inner
    # server script, checks its syntax + the chat-template kwargs JSON) without
    # touching GPUs. Needs a model; skip gracefully on hosts without one.
    MODEL="${C2O_MODEL:-}"
    for cand in /sync/models/hf/Qwen3.8/Qwen3.8-Flash-Next \
                /sync/Models/hf/Qwen3.8/Qwen3.8-Flash-Next; do
        if [ -z "$MODEL" ] && [ -d "$cand" ]; then MODEL=$cand; fi
    done
    if [ -n "$MODEL" ] && [ -d "$MODEL" ]; then
        if pgrep -f '[s]erve_c2o_hisparse.py' >/dev/null 2>&1 || ss -H -ltn "sport = :${C2O_PORT:-8000}" 2>/dev/null | grep -q .; then
            echo "note: a C2O server is active on this host — serve dry-run skipped (the launcher's" | tee -a "$LOG"
            echo "      exclusivity guard runs before its DRY_RUN exit, so it rejects dry-runs too;" | tee -a "$LOG"
            echo "      the real serve validates the same generation path)" | tee -a "$LOG"
        else
            C2O_MODEL="$MODEL" C2O_DRY_RUN=1 bash "$TREE/scripts/serve-qwen3.8-flash-next.sh" --dry-run 2>&1 | tee -a "$LOG" || fail verify-dryrun $?
        fi
    else
        echo "note: no Qwen3.8-Flash-Next found on this host — serve dry-run skipped (set C2O_MODEL to serve)" | tee -a "$LOG"
    fi
    mark verify
fi

echo "BUILD_DONE $(date '+%F %T')" | tee -a "$LOG"
cat << EOF
============================================================
BUILD_DONE — this tree is ready to serve.
  next:  bash $TREE/scripts/serve-qwen3.8-flash-next.sh
  log:   $TREE/build.log
  (stop: see the stop command the serve script prints)
============================================================
EOF
