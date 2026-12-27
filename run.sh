#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
# Use the desktop GLX provider. Forced PRIME offload can present black frames on NVIDIA-only X11.
mode=${1:-s1}
if (( $# )); then shift; fi
case "$mode" in
  s0) exec .venv/bin/python -m simulation.smoke --viewer "$@" ;;
  s1) exec .venv/bin/python -m simulation.inspect_robot --config configs/bench.yaml "$@" ;;
  s2) exec .venv/bin/python -m teleoperation.debug --config configs/bench.yaml "$@" ;;
  s25) exec .venv/bin/python -m teleoperation.debug --config configs/bench.yaml --view stereo "$@" ;;
  s3) exec .venv/bin/python -m teleoperation.transfer --config configs/bench.yaml --view stereo "$@" ;;
  s4) exec .venv/bin/python -m teleoperation.vision --config configs/bench.yaml --view stereo "$@" ;;
  s5) exec .venv/bin/python -m teleoperation.mechanics --config configs/bench.yaml --view stereo "$@" ;;
  s6) exec .venv/bin/python -m teleoperation.stitch --config configs/bench.yaml --view stereo "$@" ;;
  s7) exec .venv/bin/python -m teleoperation.suture --config configs/bench.yaml --view stereo "$@" ;;
  s8) exec .venv/bin/python -m teleoperation.tie "$@" ;;
  s8-demo) exec ffplay -hide_banner -loglevel error -autoexit -window_title "AutoStitch | S8 contact" -i "${1:-runs/s8/nominal/demo.mp4}" ;;
  demo)
    film="${1:-runs/s7/demo.mp4}"
    if [[ ! -f "$film" ]]; then
      echo "No local S7 review found. Run ./run.sh s7 or see docs/S7.md to export a review." >&2
      exit 1
    fi
    exec ffplay -hide_banner -loglevel error -autoexit -window_title 'AutoStitch | S7 simulation review 4x' -i "$(realpath "$film")"
    ;;
  *) echo "Usage: $0 s0|s1|s2|s25|s3|s4|s5|s6|s7|s8|s8-demo|demo";exit 2 ;;
esac
