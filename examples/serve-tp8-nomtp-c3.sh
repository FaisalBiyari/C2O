#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
py="${VENV:+$VENV/bin/python}"
py="${py:-python3}"
exec "$py" "$root/tools/c2o_launch.py" nomtp-c3 "$@"
