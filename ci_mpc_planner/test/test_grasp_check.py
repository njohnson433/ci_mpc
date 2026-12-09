"""Hand check (free-floating open Franka Hand at the fixed grasp area): free, blocked by a neighbour, table clearance."""
import copy
import math

import pytest

coal = pytest.importorskip("coal")

from ci_mpc_planner import episode_rules as ER  # noqa: E402
from ci_mpc_planner import grasp_check as GC  # noqa: E402
from ci_mpc_planner.c3plus import object_set as OS  # noqa: E402


def test_isolated_objects_are_graspable_and_clear_of_the_table():
    for name in ER.grasp_areas()["objects"]:
        kind = name if name == "pin" else "os_" + name
        r = GC.check(kind, (0.5, 0.1, 0.7), [])
        assert r["graspable"] is True, name
        assert not r["table_contact"], name
        assert all(c["table_clearance_mm"] >= 2.0 - 0.06 for c in r["candidates"]), name


def test_far_neighbour_does_not_block():
    r = GC.check("pin", (0.5, 0.0, 0.0), [("pin", (0.5, 0.30, 0.0))])
    assert r["graspable"] and r["min_clearance_mm"] == pytest.approx(50.0)      # reported up to 50 mm


def test_neighbour_under_a_finger_blocks_the_pin():
    """pin along x, head at x = +6 mm; the fingers stand at y = +-(40 .. 55) mm beside the head. A second pin lying
    there blocks BOTH allowed yaws (the two yaws put fingers at the same two places)."""
    blocker = ("pin", (0.506, 0.047, 0.0))
    r = GC.check("pin", (0.5, 0.0, 0.0), [blocker])
    assert r["graspable"] is False
    assert all(c["collision"] and c["clearance_mm"] < 0 and c["closest"] == 0 for c in r["candidates"])
    # 12 mm further out: beyond the finger -> free again, clearance positive and small
    r2 = GC.check("pin", (0.5, 0.0, 0.0), [("pin", (0.506, 0.047 + 0.022, 0.0))])
    assert r2["graspable"] is True and 0 < r2["min_clearance_mm"] < 15


def test_one_free_yaw_is_enough():
    """cube: two closing directions. A second cube beside the +y face blocks closing along y; closing along x stays
    free. (A 10 mm pin there would NOT block: the cube's fingertips are 10.8 mm above the table.)"""
    assert GC.check("os_cube_wood", (0.5, 0.0, 0.0), [("pin", (0.5, 0.047, 0.0))])["min_clearance_mm"] > 0
    blk = [("os_cube_wood", (0.5, 0.0675, 0.0))]
    r = GC.check("os_cube_wood", (0.5, 0.0, 0.0), blk)
    col = {c["yaw_deg"]: c["collision"] for c in r["candidates"]}
    assert col[90.0] and col[270.0] and not col[0.0] and not col[180.0]
    assert r["graspable"] is True


def test_low_neighbour_under_a_high_grasp_does_not_block():
    """mustard bottle: fingertips 149 mm above the table; a 10 mm pin beside it is far below the hand."""
    r = GC.check("os_ycb_mustard", (0.5, 0.0, 0.0), [("pin", (0.5, 0.047, 0.0))])
    assert r["graspable"] is True and r["min_clearance_mm"] > 50 - 1e-6


def test_rigid_motion_invariance_and_inputs_untouched():
    others = [("pin", (0.52, 0.03, 0.4)), ("os_nut_m8", (0.47, -0.02, 0.0))]
    o0 = copy.deepcopy(others)
    a = GC.check("pin", (0.5, 0.0, 0.2), others)
    assert others == o0
    th, dx, dy = 1.1, 0.2, -0.1
    c, s = math.cos(th), math.sin(th)

    def mv(p):
        return (c * p[0] - s * p[1] + dx, s * p[0] + c * p[1] + dy, p[2] + th)
    b = GC.check("pin", mv((0.5, 0.0, 0.2)), [(k, mv(p)) for k, p in others])
    for ca, cb in zip(a["candidates"], b["candidates"]):
        assert ca["clearance_mm"] == pytest.approx(cb["clearance_mm"], abs=1e-3)
        assert ca["collision"] == cb["collision"]


def test_object_without_area_is_na():
    assert "box_card" in OS.OBJECTS
    r = GC.check("os_box_card", (0.5, 0.0, 0.0), [])
    assert r["graspable"] is None
