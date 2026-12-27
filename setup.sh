#!/usr/bin/env bash
# Install only into the checkout's virtual environment.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
if [[ ! -x .venv/bin/python ]]; then
    if [[ -e .venv ]]; then
        echo "Existing .venv is incomplete. Move it aside before installing." >&2
        exit 1
    fi
    if command -v uv >/dev/null; then
        uv venv --python 3.11 .venv
    else
        "${PYTHON:-python3.11}" -m venv .venv
    fi
fi
py=.venv/bin/python
"$py" -c 'import sys; assert sys.prefix != sys.base_prefix and sys.version_info[:2] == (3, 11), "Use a CPython 3.11 virtual environment"'
if command -v uv >/dev/null; then
    uv pip install --python "$py" -r requirements.lock
else
    "$py" -m pip install -r requirements.lock
fi
"$py" -m pip check
AUTOSTITCH_PORTABLE=1 OPENBLAS_NUM_THREADS=1 "$py" -m pytest -q tests/test_portable.py
