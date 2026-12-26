#!/bin/bash
set -euo pipefail
d=${1:?new run}
mkdir "$d"
git rev-parse HEAD > "$d/revision"
python -m pip check
python -c 'import numpy; numpy.show_config()' >"$d/blas"
python -m pytest -q tests/s0 --junitxml="$d/results.xml"
MUJOCO_GL=egl python -m simulation.smoke --offscreen --out "$d/egl"
