#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
# Use the desktop GLX provider. Forced PRIME offload can present black frames on NVIDIA-only X11.
mode=${1:-s1}
if (( $# )); then shift; fi
case "$mode" in
  review|full-demo|s8-demo|demo|demo-left|demo-original) ;;
  s[0-9]*)
    if [[ ! -x .venv/bin/python ]]; then
      echo "Run bash setup.sh first. For offline playback open review/index.html." >&2
      exit 1
    fi
    ;;
esac
case "$mode" in
  s0) exec .venv/bin/python -m simulation.smoke --viewer "$@" ;;
  s1) exec .venv/bin/python -m simulation.inspect_robot --config configs/installed.yaml --layout upright "$@" ;;
  s2) exec .venv/bin/python -m teleoperation.debug --config configs/installed.yaml --layout upright "$@" ;;
  s25) exec .venv/bin/python -m teleoperation.debug --config configs/installed.yaml --layout upright --view stereo "$@" ;;
  s3) exec .venv/bin/python -m teleoperation.transfer --config configs/bench.yaml --view stereo "$@" ;;
  s4) exec .venv/bin/python -m teleoperation.vision --config configs/bench.yaml --view stereo "$@" ;;
  s5) exec .venv/bin/python -m teleoperation.mechanics --config configs/bench.yaml --view stereo "$@" ;;
  s6) exec .venv/bin/python -m teleoperation.stitch --config configs/bench.yaml --view stereo "$@" ;;
  s7) exec .venv/bin/python -m teleoperation.suture --config configs/installed.yaml --layout upright --view stereo --pad flex "$@" ;;
  s7-left) exec .venv/bin/python -m teleoperation.suture_left --config configs/installed.yaml --layout upright --view stereo --pad flex "$@" ;;
  s7-original) exec .venv/bin/python -m teleoperation.suture --config configs/bench.yaml --view stereo "$@" ;;
  s8) exec .venv/bin/python -m teleoperation.tie --pad flex "$@" ;;
  review) exec xdg-open "$(realpath review/index.html)" ;;
  full-demo) exec ffplay -hide_banner -loglevel error -autoexit -window_title "AutoStitch | S7 + S8" -i "${1:-review/full.mp4}" ;;
  s8-demo) exec ffplay -hide_banner -loglevel error -autoexit -window_title "AutoStitch | S8 contact" -i "${1:-review/tie/demo.mp4}" ;;
  demo|demo-left|demo-original)
    case "$mode" in
      demo) dir=review/right ;;
      demo-left) dir=review/left ;;
      demo-original) dir=runs/s7 ;;
    esac
    film="${1:-$dir/demo.mp4}"
    if [[ ! -f "$film" ]]; then
      echo "No S7 review found. Run ./run.sh s7 or see docs/INSTALLED.md to export a review." >&2
      exit 1
    fi
    exec ffplay -hide_banner -loglevel error -autoexit -window_title 'AutoStitch | S7 simulation review 4x' -i "$(realpath "$film")"
    ;;
  *) echo "Usage: $0 s0|s1|s2|s25|s3|s4|s5|s6|s7|s7-left|s7-original|s8|s8-demo|review|full-demo|demo|demo-left|demo-original";exit 2 ;;
esac
