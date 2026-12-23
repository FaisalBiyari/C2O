#!/usr/bin/env bash
# serve-c2o-hisparse.sh — boot the c2o_hisparse custom-engine serve.
#
# c2o_hisparse = C2O's fully-custom HiSparse engine (stage6/7/8 line) that
# qualified the C32 x 524,288 MTP:2 regime. The mainline upstream vLLM
# HiSparse (vllm/v1/hisparse) is a SEPARATE implementation and remains the
# repo's default serve path; this script serves the custom one.
#
# Env (all overridable):
#   C2O_HISPARSE_ARCHIVE  self-contained stack root — REQUIRED. Must contain:
#                         model/  venv/  home/  runtime/  apc-reference/
#                         campaign/<ref>/  (engine source + native binary)
#   C2O_HISPARSE_HOME     product root holding launch/ + SHA256SUMS
#                         (default: this script's parent dir)
#   C2O_HISPARSE_UNIT     systemd unit (default c2o-hisparse-c32-512k.service)
#   C2O_HISPARSE_USER     service user (default: current user; needs sudo
#                         NOPASSWD for systemctl + sync/drop_caches)
#   C2O_HISPARSE_PORT     API port (default 8000)
#
# Fail-closed gates: repo-file pins, RAM, GPU, port, unit state.
# Boot takes ~17 min (13 allocation rounds, ~1.7 TiB pinned host pool, warmup).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
D="${C2O_HISPARSE_HOME:-$HERE/..}"
A="${C2O_HISPARSE_ARCHIVE:?C2O_HISPARSE_ARCHIVE is required (self-contained stack root)}"
UNIT="${C2O_HISPARSE_UNIT:-c2o-hisparse-c32-512k.service}"
USER_RUN="${C2O_HISPARSE_USER:-$(id -un)}"
PORT="${C2O_HISPARSE_PORT:-8000}"

echo "c2o_hisparse boot gates:"
( cd "$D" && sha256sum -c SHA256SUMS >/dev/null ) \
    && echo "  repo pins OK" \
    || { echo "  FATAL: SHA256SUMS mismatch — product files changed; not booting"; exit 1; }
[ -f "$A/model/config.json" ] && [ -x "$A/venv/bin/python" ] \
    && echo "  stack OK ($A)" \
    || { echo "  FATAL: stack root $A missing model/ or venv/"; exit 1; }
AV=$(free -g | awk 'NR==2 {print $7}')
[ "$AV" -gt 1800 ] && echo "  RAM OK (${AV}G available)" \
    || { echo "  FATAL: need >1800G available RAM (1.7T pinned host pool), have ${AV}G"; exit 1; }
HOLDERS=$(fuser /dev/kfd 2>/dev/null | tr ' ' '\n' | grep -c . || true)
[ "$HOLDERS" -eq 0 ] && echo "  GPUs free" \
    || { echo "  FATAL: $HOLDERS process(es) hold /dev/kfd"; exit 1; }
if ss -H -ltn "sport = :$PORT" 2>/dev/null | grep -q .; then
    echo "  FATAL: port $PORT busy"; exit 1
fi
echo "  port $PORT free"
STATE=$(systemctl show "$UNIT" -p ActiveState --value 2>/dev/null || echo inactive)
case "$STATE" in
    active|activating|reloading)
        echo "  unit already $STATE — following its log"
        tail -F "$A/runtime/Flash-Next-TP8-MTP2-C32-512K.log" ;;
    *) echo "  unit $STATE — launching" ;;
esac

echo
echo "Launching c2o_hisparse (MTP:2, C32 x 524288, eager, port $PORT)..."
export C2O_HISPARSE_ARCHIVE="$A" C2O_HISPARSE_UNIT="$UNIT" \
       C2O_HISPARSE_USER="$USER_RUN" C2O_HISPARSE_PORT="$PORT"
python3 "$D/launch/launch-c2o-hisparse.py"
echo
echo "c2o_hisparse is booting under unit $UNIT (~17 min)."
echo "  log:    $A/runtime/Flash-Next-TP8-MTP2-C32-512K.log"
echo "  health: curl -s http://127.0.0.1:$PORT/health"
echo "  stop:   bash $HERE/stop-c2o-hisparse.sh"
