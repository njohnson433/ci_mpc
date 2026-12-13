"""grasp_check.check_v2 (hand check v2, 2026-12-13) vs the unchanged v1 check. Needs coal with qhull (IsaacLab venv):
    ~/IsaacLab/.venv/bin/python -m pytest ci_mpc_planner/test/test_grasp_check_v2.py"""
import math
import os
import sys

import numpy as np
import pytest

import importlib.util  # noqa: E402
_spec = importlib.util.find_spec("coal")
if _spec is None or "/opt/ros/" in (_spec.origin or ""):
    pytest.skip("needs coal with qhull (IsaacLab venv); importing the ROS coal segfaults under ROS python",
                allow_module_level=True)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ci_mpc_planner import grasp_check as GC  # noqa: E402
from ci_mpc_planner.episode_rules import grasp_areas  # noqa: E402

KINDS = ["pin", "nut_m8", "cube_wood", "pa_T", "ycb_wrench"]


@pytest.mark.parametrize("kind", KINDS)
def test_isolated_part_is_graspable_v2(kind):
    r = GC.check_v2(kind, np.array([0.5, 0.0, 0.3]), [])
    assert r["graspable"] is True
    w = grasp_areas()["objects"][kind]["width_mm"]
    assert math.isclose(r["opening_mm"], w + 2 * 8.0)


def test_ring_of_neighbours_blocks_closing_sweep_not_open_hand():
    """neighbours 22 mm around a nut: outside the 80 mm open hand (v1 graspable) but inside the v2 closing sweep."""
    c = np.array([0.5, 0.0, 0.0])
    ring = [("nut_m8", c + [0.022 * math.cos(a), 0.022 * math.sin(a), 0.0]) for a in np.arange(6) * math.pi / 3 + 0.1]
    assert GC.check("nut_m8", c, ring)["graspable"] is True
    r = GC.check_v2("nut_m8", c, ring)
    assert r["graspable"] is False
    assert all(k["why"].startswith("sweep:") for k in r["candidates"])


def test_gap_too_large_exceeds_max_opening():
    r = GC.check_v2("cube_wood", np.array([0.5, 0.0, 0.0]), [], gap=0.03)
    assert r["graspable"] is False and r["why"] == "opening > max"


def test_v1_unchanged_by_gap_key():
    """v1 ignores hand.pregrasp_gap_mm (it keeps opening_mm = 80)."""
    cfg = grasp_areas()
    assert cfg["hand"]["opening_mm"] == 80.0 and cfg["hand"]["pregrasp_gap_mm"] == 8.0
