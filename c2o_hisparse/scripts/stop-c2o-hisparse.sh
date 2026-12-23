#!/usr/bin/env bash
# stop-c2o-hisparse.sh — stop the c2o_hisparse engine (systemd unit + verify).
set -uo pipefail
UNIT="${C2O_HISPARSE_UNIT:-c2o-hisparse-c32-512k.service}"
PORT="${C2O_HISPARSE_PORT:-8000}"
echo "stopping $UNIT ..."
sudo -n systemctl stop "$UNIT" 2>&1 | tail -2 || true
for i in $(seq 1 80); do
    sleep 3
    if [ "$(systemctl show "$UNIT" -p ActiveState --value 2>/dev/null)" = "inactive" ]; then
        echo "unit inactive after $((i*3))s"
        break
    fi
done
for i in $(seq 1 40); do
    fuser /dev/kfd >/dev/null 2>&1 || { echo "GPUs released (kfd clear) after $((i*3))s"; break; }
    sleep 3
done
ss -H -ltn "sport = :$PORT" 2>/dev/null | head -1 || echo "port $PORT free"
AV=$(free -g | awk 'NR==2 {print $7}')
echo "MemAvailable: ${AV}G"
echo "stop done"
