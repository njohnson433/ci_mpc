"""S1 attempt rules: goal error with symmetry, success as soon as both tolerances hold, 90 s timeout, margins."""
import math

import numpy as np
import pytest

from ci_mpc_planner import episode_rules as ER


def test_yaw_error_wrap_and_symmetry():
    assert ER.yaw_error(math.pi - 0.02, -math.pi + 0.03) == pytest.approx(0.05)
    assert ER.yaw_error(0.3, 0.0) == pytest.approx(0.3)
    assert ER.yaw_error(math.pi + 0.04, 0.0, math.pi) == pytest.approx(0.04)          # flipped, 180 deg symmetry
    assert ER.yaw_error(math.pi / 2 + 0.07, 0.0, math.pi / 2) == pytest.approx(0.07)
    assert ER.yaw_error(math.radians(59), 0.0, math.radians(60)) == pytest.approx(math.radians(1))
    assert ER.yaw_error(math.pi, 0.0, 0.0) == pytest.approx(math.pi)                  # no symmetry: flipped = pi


def test_config_symmetries():
    assert ER.yaw_symmetry("pin") == 0.0                          # user decision 2026-12-10: a flipped pin IS a failure
    assert ER.yaw_symmetry("os_pa_T") == 0.0
    assert ER.yaw_symmetry("os_nut_m8") == pytest.approx(math.pi / 3)
    assert len(ER.grasp_areas()["objects"]) == 14


def test_reached_needs_both():
    g = (0.5, 0.0, 0.0)
    assert ER.reached((0.5049, 0.0, 0.099), g)
    assert not ER.reached((0.5051, 0.0, 0.0), g)
    assert not ER.reached((0.5, 0.0, 0.101), g)
    assert ER.reached((0.5, 0.0, math.pi + 0.05), g, math.pi)


def _att(**kw):
    kinds = ["pin", "pin", "pin"]
    P0 = np.array([[0.40, 0.00, 0.0], [0.50, 0.10, 0.5], [0.60, -0.10, 1.0]])
    return ER.Attempt("a0", kinds, 0, P0, (0.45, 0.0, 0.3), **kw), P0


def test_success_at_first_step_where_both_hold():
    att, P0 = _att()
    P = P0.copy()
    assert att.update(0.0, P, ee_xy=(0.3, 0.0), mode="repos") is None
    P[0] = [0.447, 0.0, 0.0]                       # position ok (3 mm), yaw 0.3 rad off
    assert att.update(5.0, P, ee_xy=(0.42, 0.0), mode="c3") is None
    P[0] = [0.456, 0.0, 0.25]                      # yaw ok, position 6 mm
    assert att.update(6.0, P, ee_xy=(0.43, 0.0), mode="c3") is None
    P[0] = [0.452, 0.001, 0.22]
    assert att.update(7.5, P, ee_xy=(0.43, 0.0), mode="c3") == "success"
    P[0] = [0.60, 0.0, 0.0]                        # later motion does not change the verdict
    assert att.update(8.0, P) == "success"
    r = att.finish(P)
    assert r["goal_success"] and not r["timeout"] and r["time_to_goal_s"] == pytest.approx(7.5)
    assert r["t_first_5mm_s"] == pytest.approx(5.0) and r["t_first_5mm_0.1rad_s"] == pytest.approx(7.5)
    assert r["min_pos_margin"] <= 1.0 and r["min_joint_margin"] <= 1.0
    assert r["goal_dist_mm"] == pytest.approx(50.0) and r["goal_rot_rad"] == pytest.approx(0.3)
    assert r["n_pushes"] == 1 and r["n_repos"] == 1


def test_goal_rot_descriptor():
    att, _ = _att()
    assert att.desc["goal_rot_rad"] == pytest.approx(0.3)
    assert att.desc["push_dir_obj_rad"] == pytest.approx(0.0)


def test_timeout_after_90_s_only():
    att, P0 = _att()
    assert att.update(89.9, P0) is None
    assert att.update(90.0, P0) is None
    assert att.update(90.01, P0) == "timeout"
    r = att.finish(P0)
    assert r["timeout"] and not r["goal_success"] and math.isnan(r["time_to_goal_s"])
    assert math.isnan(r["t_first_10mm_0.2rad_s"]) and r["end_pos_err_mm"] == pytest.approx(50.0)
    assert r["end_pos_margin"] == pytest.approx(10.0)


def test_flipped_pin_fails():
    att, P0 = _att()
    P = P0.copy()
    P[0] = [0.45, 0.0, 0.3 + math.pi]               # in position, flipped by 180 deg: not a success (2026-12-10)
    assert att.update(1.0, P) is None
    P[0] = [0.45, 0.0, 0.3]
    assert att.update(1.1, P) == "success"


def test_series_rate_and_other_displacement():
    att, P0 = _att()
    P = P0.copy()
    for i in range(301):                           # 3 s at 100 Hz
        P[1, 0] = 0.50 + 0.00001 * i
        att.update(0.01 * i, P, ee_xy=(0.30, 0.0), mode="c3")
    assert 29 <= len(att.series) <= 32             # ~10 Hz
    r = att.finish(P)
    assert r["max_other_disp_mm"] == pytest.approx(3.0, abs=0.02)
    assert r["min_nn_dist_mm"] > 0


def test_pusher_gap_and_distance():
    assert ER.pusher_gap("pin", (0.0, 0.0, 0.0), (0.006, 0.010), 0.003) == pytest.approx(0.002, abs=1e-9)
    assert ER.pusher_gap("pin", (0.0, 0.0, 0.0), (0.006, 0.0), 0.003) < 0
    d = ER.body_distance("os_cube_wood", (0, 0, 0), "os_cube_wood", (0.05, 0, 0))
    assert d == pytest.approx(0.010, abs=1e-9)
    assert ER.body_distance("os_cube_wood", (0, 0, 0), "os_cube_wood", (0.03, 0, 0.3)) == 0.0
