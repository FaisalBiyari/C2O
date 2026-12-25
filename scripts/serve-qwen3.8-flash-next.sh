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

# MTP speculative decoding (C2O_MTP knob): C2O_MTP=K serves with
# --speculative-config method=mtp and K draft tokens; C2O_MTP=0 = off
# (default: the v0.13.x production regime, identical serve args).
# K is limited to 1..2 on gfx90a: the HiSparse residency kernel has a
# 65536 B per-block shared-memory cap; K=2 fits with
# device_buffer_size=6176 (3*2051 = worst-case union of all
# verification rows' top-k, padded to the 32-row kernel block; the
# K=2 default buffer of (K+2)*2051=8204 rows needs 68752 B and does
# not fit). required = 4*(2*(max_union+1)+3*cdiv(buf,32)+7)+2*buf
# (vllm/v1/hisparse/runtime.py _check_residency_shared_memory); K>=3
# needs (K+2)*2051 rows and does not fit. The H4 host pool plans the
# MTP draft's extra QSA layer (memory_plan, mtp_layers in
# examples/deployment/serve_c2o_hisparse.py).
MTP_K=${C2O_MTP:-0}
case "$MTP_K" in
    0)
        # v0.13.x production regime: verified base compile config
        # (dot form); decode graphs use the vLLM default request
        # ladder (1..max_num_seqs = 1..32, one graph per size).
        export HISPARSE_SERVE_COMPILE_ARGS="--compilation-config.mode=0 --compilation-config.cudagraph_mode=FULL_DECODE_ONLY"
        ;; 
    1|2)
        # MTP:K. Decode graphs in this vLLM are request-count keyed
        # (decode_cudagraph_capture_request_sizes; the token-keyed
        # 1..96 grid is dspark/adaptive-verification only). MTP:2
        # steady-state decode is q=3 tokens/request, so the 32
        # request graphs cover tokens 3,6,...,96 — one per size, no
        # padding (K=1, q=2, is covered by the same ladder). The
        # list field has no dot- or top-level CLI flag in this
        # vLLM (both rejected), and a partial JSON alongside the
        # dot form is silently dropped by the parser — so the full
        # config goes through the --compilation-config JSON (the
        # launcher escapes quotes for the inner-script bake).
        CG_JSON=$(python3 -c 'import json; print(json.dumps({"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY", "decode_cudagraph_capture_request_sizes": list(range(1, 33))}, separators=(",", ":")))')
        export HISPARSE_SERVE_COMPILE_ARGS="--compilation-config $CG_JSON"
        export C2O_EXTRA_ARGS="--speculative-config {\"method\":\"mtp\",\"num_speculative_tokens\":$MTP_K} --attention-config {\"hisparse_config\":{\"device_buffer_size\":6176}}"
        export C2O_QSA_ALLOW_MTP=1
        # Node-local RAM safety (Faisal 12-23/24): keep 512K x C32
        # (845 segments/rank - the 512K budget; 300K rejected). The
        # H4 plan enforces a 6 GiB per-node MemFree floor for the
        # allocation window (the 30 GiB total buffer variant
        # OOM-panicked the machine 12-24; an 8 GiB floor is infeasible
        # for socket-B at 512K x C32 (FAIL_CLOSED by design); 6 GiB is
        # the boot-7 proven profile, now enforced by the planner
        # (~69 GiB buffer). The pool is
        # mlocked so GPU-visible pages can never be swapped (root
        # cause of the C32 64K SVM restore-storm hang 12-23). Needs
        # the serve user's memlock cap raised (/etc/security/
        # limits.d/60-faisal-memlock.conf).
        # Boot-11 (12-24) OOM'd with the 6 GiB floor: the plan margin
        # on node 7 was 6.4 GiB but ~3.4 GiB of unbudgeted worker
        # runtime (2 workers' Python/torch/HIP + SVM page tables)
        # lands between plan time and the allocation, plus a cache
        # re-fill race from sibling ranks still loading. With
        # Faisal's 12-24 approval (total free may drop to 20 GiB),
        # redirect the global other-reserve 128 -> 64 GiB into a
        # 13 GiB per-node floor (socket-B stays feasible: 20
        # segments of headroom) and re-release the model cache
        # right before the pool allocation (runtime.py).
        # Boot-12 (12-24 09:01) OOMed DURING graph capture: the
        # uniform 13 GiB floor under-budgeted the per-worker
        # overhead (each homed worker adds ~11 GiB of non-POOL
        # non-PLE: other /dev/shm + anon + TTM/SVM/SCG; pool-only
        # nodes ~2 GiB). Worker-aware floors: 4 GiB node base +
        # 12 GiB/worker (28 on two-worker nodes, 4 on pool-only).
        # Other-reserve 64 -> 24 GiB (phantom planning slack;
        # Faisal 12-24: total free may drop to 20 GiB).
        export C2O_GLOBAL_RESERVE_GIB=24
        export C2O_POOL_NODE_FLOOR_GIB=4
        export C2O_POOL_WORKER_FLOOR_GIB=12
        export HISPARSE_POOL_MLOCK=1
        # Eager draft: the speculator's own graph capture does not fit
        # the 13-layer MTP pool's per-node margin (node 7, 231 GiB).
        export C2O_SPEC_EAGER=1
        ;; 
    *)
        echo "FATAL: C2O_MTP=$MTP_K unsupported on gfx90a (K in {1,2} only; residency kernel 64 KB LDS cap)" >&2
        exit 1
        ;; 
esac

# Vision (C2O_VISION knob, default off = the text regime): on = multimodal
# serve. The launcher builds the mm argv (--limit-mm-per-prompt image:4 +
# video:1, 4,096-token/image pixel cap, 8 GiB processor cache) from this
# env; the wrapper bakes it into the inner-script env (closed set). Off
# leaves the argv byte-identical to the text line (M0 T-gate proof).
C2O_VISION=${C2O_VISION:-0}
case "$C2O_VISION" in
    0|1) ;;
    *)
        echo "FATAL: C2O_VISION=$C2O_VISION unsupported (0 or 1)" >&2
        exit 1
        ;;
esac
export C2O_VISION

mkdir -p "$PLAN_DIR"
export C2O_SRC=$TREE C2O_BUILD=$TREE C2O_MODEL C2O_PLAN_DIR=$PLAN_DIR C2O_PORT=$PORT C2O_PIN=$PIN
[ "$DRY" = 1 ] && export C2O_DRY_RUN=1

echo "serve: Qwen3.8-Flash-Next — C32 x 524,288 (HiSparse, H4), port $PORT"
echo "  tree    $TREE"
echo "  venv    $VENV"
echo "  model   $C2O_MODEL"
echo "  plans   $PLAN_DIR (auto-generated per boot)"
echo "  pin     ${PIN:-(none)}"
MTP_SHOW=$( [ "$MTP_K" -ge 1 ] 2>/dev/null && echo "on, K=$MTP_K" || echo off )
echo "  graphs  decode request sizes 1..32 (MTP:2 -> tokens 3..96; MTP-off -> tokens 1..32; one graph each)"
echo "  mtp     $MTP_SHOW (C2O_MTP knob)"
VISION_SHOW=$( [ "$C2O_VISION" = 1 ] && echo "on (image:4, video:1, 4,096 tok/image cap)" || echo off )
echo "  vision  $VISION_SHOW (C2O_VISION knob)"
echo "  log     $TREE/serve-c32.log"
echo "stop:    PID=\$(ss -H -ltnp \"sport = :$PORT\" | grep -oE \"pid=[0-9]+\" | head -1 | cut -d= -f2); kill -TERM -\$(ps -o pgid= -p \$PID | tr -d \" \")"

exec bash "$C2O_SRC/examples/deployment/serve-c32-524k-cdna2.sh"
