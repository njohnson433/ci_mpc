#!/bin/bash
# One-time, ON EULER (login node): Python venv for push_env (CPU only: numpy / scipy / osqp + our code; no ROS, Isaac, GPU).
# Versions pinned to the workstation's (OSQP / numpy versions change solver results). Untested on Euler as of 2026-11-25:
# check the module names with `module avail python` if the load fails.
set -euo pipefail
PY_MODULES=${PY_MODULES:-"stack/2024-06 python/3.11.6"}
VENV=${VENV:-$HOME/venvs/push_env}
module load $PY_MODULES
python3 -m venv "$VENV"
"$VENV/bin/pip" install --upgrade pip
"$VENV/bin/pip" install numpy==2.2.6 scipy==1.15.3 osqp==1.1.3 pyyaml
"$VENV/bin/python" -c "import numpy, scipy, osqp; print('ok', numpy.__version__, scipy.__version__, osqp.__version__)"
