"""Alias of ci_mpc_planner.c3plus.controller (the C3+ core moved to ci_mpc_planner on 2026-11-09).

`import controller` from mujoco_push (run.py, sweep, diag, scripts/isaac/push_c3plus.py) returns that module itself, so
classes and module state are shared, not copied.
"""
import os
import sys

_PKG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ci_mpc_planner")
if _PKG not in sys.path:
    sys.path.insert(0, _PKG)
from ci_mpc_planner.c3plus import controller as _m  # noqa: E402

sys.modules[__name__] = _m
