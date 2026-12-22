#!/usr/bin/env bash
# serve-qwen3.8-flash-next.sh — serve Qwen3.8-Flash-Next from THIS checkout.
#
# Regime: C32 x 524,288, HiSparse + H4 paired-NUMA, 8x gfx90a (MI250X),
# port 8000 (C2O_CTX / C2O_CONC / C2O_PORT overridable via env).
#
# LOCATION-INDEPENDENT: works from any checkout (git clone or plain copy) as
# long as this file is <tree>/scripts/serve-qwen3.8-flash-next.sh and
# scripts/build.sh has already run in the same tree (venv/ inside <tree>).
#
# Usage:   bash scripts/serve-qwen3.8-flash-next.sh [--dry-run]
# Env:     C2O_MODEL  model dir (default: auto-probe the standard lab path)
#          C2O_PORT   serve port (default 8000)
#          C2O_PIN    commit pin (default: this checkout's own HEAD when .git
#                     is present; the launcher fail-closes on HEAD mismatch or
#                     a dirty tracked tree — untracked/ignored files are fine)
#
# The heavy lifting (lock, exclusivity, HBM preflight, H4 pool, plan
# generation, server launch) is the repo's public launcher:
#   examples/deployment/serve-c32-524k-cdna2.sh
# This script only wires the environment to THIS tree and pre-flights.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
TREE=$(dirname "$SCRIPT_DIR")
VENV=$TREE/venv
PLAN_DIR=$TREE/plans
PORT=${C2O_PORT:-8000}
DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1

# 1) Model: explicit C2O_MODEL wins; else the standard lab location.
if [ -n "${C2O_MODEL:-}" ]; then
    :
elif [ -d /sync/models/hf/Qwen3.8/Qwen3.8-Flash-Next ]; then
    C2O_MODEL=/sync/models/hf/Qwen3.8/Qwen3.8-Flash-Next
elif [ -d /sync/Models/hf/Qwen3.8/Qwen3.8-Flash-Next ]; then
    C2O_MODEL=/sync/Models/hf/Qwen3.8/Qwen3.8-Flash-Next   # pre-migration layout
else
    echo "FATAL: C2O_MODEL not set and no Qwen3.8-Flash-Next found at the standard"
    echo "       lab path. Re-run with:"
    echo "         C2O_MODEL=/path/to/Qwen3.8-Flash-Next bash $0"
    exit 1
fi
[ -d "$C2O_MODEL" ] || { echo "FATAL: model dir does not exist: $C2O_MODEL"; exit 1; }

# 2) The built venv (created by scripts/build.sh, inside this tree).
if [ ! -x "$VENV/bin/python" ]; then
    echo "FATAL: $VENV missing — build first:"
    echo "         bash $SCRIPT_DIR/build.sh"
    exit 1
fi
if ! "$VENV/bin/python" -c "import vllm" >/dev/null 2>&1; then
    echo "FATAL: venv present but vllm does not import — re-run:"
    echo "         bash $SCRIPT_DIR/build.sh"
    exit 1
fi

# 3) Commit pin: this checkout's own HEAD (self-pin). A plain copy without
#    .git serves pinless (the launcher skips the pin check when C2O_PIN is empty).
if [ -d "$TREE/.git" ]; then
    PIN=${C2O_PIN:-$(git -C "$TREE" rev-parse HEAD)}
else
    PIN=${C2O_PIN:-}
    [ -z "$PIN" ] && echo "note: no .git in $TREE — serving without a commit pin"
fi

# 4) Pre-boot doctrine: /tmp must have >= 20G free (kernel JIT + boot scratch).
TMP_AVAIL_G=$(df -BG /tmp | awk 'NR==2 {print $4}' | tr -d 'G')
[ "$TMP_AVAIL_G" -ge 20 ] || { echo "FATAL: /tmp has ${TMP_AVAIL_G}G free; C32 boot needs >= 20G"; exit 1; }

mkdir -p "$PLAN_DIR"
export C2O_SRC=$TREE C2O_BUILD=$TREE C2O_MODEL C2O_PLAN_DIR=$PLAN_DIR C2O_PORT=$PORT C2O_PIN=$PIN
[ "$DRY" = 1 ] && export C2O_DRY_RUN=1

echo "serve: Qwen3.8-Flash-Next — C32 x 524,288 (HiSparse, H4), port $PORT"
echo "  tree    $TREE"
echo "  venv    $VENV"
echo "  model   $C2O_MODEL"
echo "  plans   $PLAN_DIR (auto-generated per boot)"
echo "  pin     ${PIN:-(none)}"
echo "  log     $TREE/serve-c32.log"
echo "stop:    PID=\$(ss -H -ltnp \"sport = :$PORT\" | grep -oE \"pid=[0-9]+\" | head -1 | cut -d= -f2); kill -TERM -\$(ps -o pgid= -p \$PID | tr -d \" \")"

exec bash "$C2O_SRC/examples/deployment/serve-c32-524k-cdna2.sh"
