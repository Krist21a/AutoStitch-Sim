#!/bin/bash
set -euo pipefail
B=${AUTOSTITCH_BUNDLE:-$HOME/research/AutoStitch-Sim}
out=${1:?new output directory}
mkdir -p "$out"
for tool in verify_scene verify_assets check_ur_frames verify_legacy_sim verify_kinematics; do
  echo "$tool"
  test ! -e "$out/$tool.json"
  python -B "$B/tools/$tool.py" >"$out/$tool.json" 2>"$out/$tool.stderr"
done
