#!/usr/bin/env bash
# bench-c2o-hisparse.sh — bench the running c2o_hisparse server.
# Runs a bench-v2.1-style harness (C1 cold, C2+ APC-auto, per-level results).
#
# Env:
#   C2O_HISPARSE_BENCH  path to the bench-v2.1.sh harness — REQUIRED
#   C2O_HISPARSE_PORT   server port (default 8000)
#   BENCH_CONCURRENCIES e.g. 1,2,32 (default 1,2,32)
#   BENCH_CONTEXTS      e.g. 1K,128K,240K (default: the harness matrix)
set -uo pipefail
H="${C2O_HISPARSE_BENCH:?C2O_HISPARSE_BENCH is required (path to bench-v2.1.sh)}"
export BENCH_URL="http://127.0.0.1:${C2O_HISPARSE_PORT:-8000}"
export BENCH_CONCURRENCIES="${BENCH_CONCURRENCIES:-1,2,32}"
echo "c2o_hisparse bench: URL=$BENCH_URL concurrencies=$BENCH_CONCURRENCIES"
exec bash "$H"
