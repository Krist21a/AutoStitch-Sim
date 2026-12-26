#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia
mode=${1:-s1}
if (( $# )); then shift; fi
case "$mode" in
  s0) exec .venv/bin/python -m simulation.smoke --viewer "$@" ;;
  s1) exec .venv/bin/python -m simulation.inspect_robot --config configs/bench.yaml "$@" ;;
  s2) exec .venv/bin/python -m teleoperation.debug --config configs/bench.yaml "$@" ;;
  *) echo "Usage: $0 s0|s1|s2";exit 2 ;;
esac
