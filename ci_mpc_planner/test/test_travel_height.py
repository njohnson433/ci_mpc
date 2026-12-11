"""Travel height rule (user 2026-12-11): travel moves stay >= tallest object top + rod radius + 10 mm, never below the
configured height. Pin scenes must stay BIT-IDENTICAL (the pin pass is running): the rule returns the configured float
itself, the approach set-points and C3+'s repositioning height are unchanged."""
import numpy as np
import pytest

from ci_mpc_planner import pin_approach as PA
from ci_mpc_planner import s1_episode as SE
from ci_mpc_planner.c3plus import object_set as OS

TZ = 0.2


def test_pin_scenes_return_the_configured_value_itself():
    for base in (0.03, 0.025, 0.04, 0.1064):
        for kinds in (["pin"], ["pin"] * 7):
            assert PA.travel_z(kinds, base) is base
    assert PA.travel_z([], 0.03) == 0.03 and PA.travel_z(None, 0.03) == 0.03


@pytest.mark.parametrize("name", ["cube_wood", "pa_T", "nut_m8", "ycb_wrench"])
def test_objects(name):
    need = OS.height(name) + PA.ROD_RADIUS + PA.TRAVEL_CLEARANCE
    z = PA.travel_z(["os_" + name] * 3, 0.03)
    assert z == pytest.approx(max(0.03, need), abs=1e-12)
    assert PA.travel_z(["pin", "os_" + name], 0.03) == pytest.approx(max(0.03, need), abs=1e-12)   # tallest counts


def test_cube_rod_bottom_clears_top():
    z = PA.travel_z(["os_cube_wood"], 0.03)
    assert z - PA.ROD_RADIUS >= 0.040 + 0.010 - 1e-12


def _approach(kinds, poses, start_xy, p0):
    from test_s1_episode import ToySim
    cfg = SE.EpisodeConfig(seed=0, t_limit=3.0, table_z=TZ)
    sim = ToySim(poses)
    sim.p = np.array(p0, float)
    ep = SE.Episode(cfg, kinds, "toy")
    ep.reset(sim.state())
    ep.step(sim.state())
    ep.set_goal(0, (poses[0][0] + 0.05, poses[0][1], 0.0))
    ep.set_approach(np.asarray(start_xy, float), 0.3)
    return ep, cfg


@pytest.mark.parametrize("p0", [(0.40, 0.0, 0.10), (0.43, 0.02, 0.008), (0.5, -0.1, 0.03)])
def test_pin_approach_moves_bit_identical(p0):
    """the episode's approach moves for a pin scene == pin_approach.approach_moves with approach_start_z (pre-rule)."""
    poses = [(0.45, 0.0, 0.0), (0.47, 0.05, 1.0), (0.40, -0.06, 2.0)]
    ep, cfg = _approach(["pin"] * 3, poses, (0.42, 0.0), p0)
    ref = PA.approach_moves(ep.appr["p0"], np.array([0.42, 0.0]), cfg.z_push, cfg.approach_start_z, cfg.approach_speed,
                            cfg.approach_descent_speed, cfg.approach_settle)
    got = ep.appr["moves"]
    assert len(got) == len(ref)
    for (a, Ta, sa), (b, Tb, sb) in zip(got, ref):
        assert np.array_equal(a, b) and Ta == Tb and sa == sb


def test_cube_approach_travels_above_cubes_and_descends_vertically():
    poses = [(0.45, 0.0, 0.0), (0.42, 0.06, 0.0)]
    ep, cfg = _approach(["os_cube_wood"] * 2, poses, (0.40, 0.0), (0.30, 0.0, 0.008))
    mv = ep.appr["moves"]
    z_tr = PA.travel_z(["os_cube_wood"], cfg.approach_start_z)
    assert mv[0][0][2] == pytest.approx(z_tr) and mv[1][0][2] == pytest.approx(z_tr)          # up, over
    np.testing.assert_allclose(mv[2][0], [0.40, 0.0, cfg.z_push])                               # straight down
    np.testing.assert_allclose(mv[1][0][:2], mv[2][0][:2])


def _planner(kinds, cp):
    from ci_mpc_planner import s1_planner as SP
    cfg = dict(object="pin", mass=0.0226, mu_ee=0.2, mu_ground=0.46, ee_radius=0.0031, N=7, admm=3, samples=4, seed=0,
               g_scale=1.0, table_z=TZ, over=dict(pp={}, c3={}, cp=dict(cp, use_predicted_x0=False)))
    return SP.C3Planner(cfg, kinds=kinds, masses=[0.0226] * len(kinds))


def test_pin_repos_height_unchanged():
    for cp in ({}, {"repos_height": 0.03}, {"repos_height": 0.04}):
        pl = _planner(["pin", "pin"], cp)
        ref = cp.get("repos_height", type(pl.ctrl.cp)().repos_height)
        assert pl.ctrl.cp.repos_height == ref


def test_object_repos_height_raised():
    pl = _planner(["os_cube_wood"], {"repos_height": 0.03})
    assert pl.ctrl.cp.repos_height == pytest.approx(0.040 + PA.ROD_RADIUS + 0.010)


def test_uniform_push_distances_and_T_primitives():
    from ci_mpc_planner import declutter as DC
    try:
        for k in ("os_pa_T", "os_ycb_wrench", "os_cube_wood", "os_nut_m8"):
            DC.set_shape_object(k)
            assert DC.SHAPE["radii"] == DC._PIN_RADII
    finally:
        DC.set_shape(None)
    assert OS.collision_meshes("pa_T") is None and OS.spawn_z("pa_T") == pytest.approx(0.020)
    assert len(OS.collider_offsets("pa_T")[0]) == len(OS.OBJECTS["pa_T"]["parts"]) == 2


def test_push_height_rule():
    """push height = max(H/2, rod radius + 2 mm) for every object (user 12-11); pin explicit 8 mm; H1 values unchanged."""
    for n in OS.OBJECTS:
        exp = OS.OBJECTS[n].get("z_push", max(OS.height(n) / 2, OS.ROD_RADIUS + 0.002))
        assert OS.z_push(n) == exp
    for n, mm in (("pin", 8.0), ("nut_m8", 5.1), ("cube_wood", 20.0), ("pa_T", 20.0), ("ycb_wrench", 7.33)):
        assert OS.z_push(n) * 1e3 == pytest.approx(mm, abs=0.01)
