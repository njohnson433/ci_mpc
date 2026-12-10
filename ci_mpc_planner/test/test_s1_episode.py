"""s1_episode.Episode (v2) on a toy planar sim + s1_planner (real C3+ first-knot test, coal labels).

Toy sim at 240 Hz: the pusher tracks the set-point as a critically damped spring (+ velocity feed-forward); a pin is
pushed when the pusher disc overlaps it (it takes the pusher's velocity), otherwise it slides with exponential decay
(time constant tau), so settling takes time. The toy planner pushes straight from behind.
"""
import math

import numpy as np
import pytest

from ci_mpc_planner import s1_episode as SE

DT = 1.0 / 240
TZ = 0.2


class ToySim:
    def __init__(self, poses, tau=0.05):
        P = np.array(poses, float)
        self.P, self.V = P, np.zeros_like(P)
        self.p, self.v = np.array([0.30, 0.0, 0.008]), np.zeros(3)
        self.t, self.tau = 0.0, tau

    def state(self):
        n = len(self.P)
        pos = np.c_[self.P[:, :2], np.full(n, TZ + 0.005)]
        quat = np.array([SE.quat_yaw(y) for y in self.P[:, 2]])
        lin = np.c_[self.V[:, :2], np.zeros(n)]
        ang = np.c_[np.zeros((n, 2)), self.V[:, 2]]
        return SE.SimState(self.t, pos, quat, lin, ang, self.p.copy(), self.v.copy(), hand_yaw=0.0)

    def step(self, cmd):
        w = 60.0
        a = w * w * (cmd.p - self.p) + 2 * w * (cmd.v - self.v)
        self.v = self.v + a * DT
        self.p = self.p + self.v * DT
        for i in range(len(self.P)):
            if np.linalg.norm(self.P[i, :2] - self.p[:2]) < 0.012 and self.p[2] < 0.02:
                self.V[i, :2] = self.v[:2]
            else:
                self.V[i] *= math.exp(-DT / self.tau)
            self.P[i] += self.V[i] * DT
        self.t += DT


class LinePlanner:
    """pushes the target along the line to the goal (knot 0 = current pusher position); speed 0 = does nothing."""

    def __init__(self, speed=0.05, N=7, dt=0.075):
        self.speed, self.N, self.dt = speed, N, dt

    def __call__(self, req):
        s = req.state
        obj, g = np.r_[req.obs_pos[:2], SE.planar_yaw(req.obs_quat)], req.goal
        d = g[:2] - obj[:2]
        u = d / max(np.linalg.norm(d), 1e-9)
        p0 = s.pusher.copy()
        behind = np.r_[obj[:2] - 0.012 * u, 0.008]
        pts = [p0]
        for _ in range(1, self.N):
            tgt = behind if np.linalg.norm(pts[-1][:2] - behind[:2]) > 0.002 else pts[-1] + np.r_[u * self.speed * self.dt, 0]
            step = tgt - pts[-1]
            n, lim = np.linalg.norm(step), max(self.speed, 1e-9) * self.dt
            pts.append(pts[-1] + (step if n <= lim else step / n * lim))
        p = np.array(pts)
        f = np.zeros((self.N, 3))
        f[:, :2] = 0.3 * u
        return SE.Plan(self.dt * np.arange(self.N), p, f, "c3", pred_pusher=p, pred_obj=np.tile(obj, (self.N, 1)),
                       phantom=False, artifact_travel=0.0,
                       solve=dict(wall_ms=123.0, sample_wall_ms=[10.0, 20.0, 30.0], n_samples=3, admm_rounds=3,
                                  osqp_iters=[5, 7], final_qp_ms=4.0, sample_rank_ms=2.0, warm_start=False,
                                  eval_workers=4, cpu_model="toy", node="toy", cpu_load1=0.5))


def run(goals, planner, poses=((0.45, 0.0, 0.0),), cfg=None, tau=0.05, max_steps=240 * 400):
    cfg = cfg or SE.EpisodeConfig(latency_samples=(0.15, 0.2, 0.25), seed=3, table_z=TZ)
    sim = ToySim(poses, tau)
    ep = SE.Episode(cfg, ["pin"] * len(poses), "toy", meta=dict(run="t", config="c"))
    ep.reset(sim.state())
    goals = list(goals)
    logs = {k: [] for k in ("attempts", "cycles", "series", "settle")}
    firsts = []
    for _ in range(max_steps):
        out = ep.step(sim.state())
        while out.freeze:
            assert ep.frozen and out.command is None
            with pytest.raises(AssertionError):
                ep.step(sim.state())          # the freeze is a state guarantee: no step until the answer
            if out.goal_request is not None:
                out = ep.set_goal(*goals.pop(0)) if goals else ep.set_goal(None)
            elif out.approach_request is not None:       # runner first contact: 30 mm behind the pin, yaw 0.3
                rq = out.approach_request
                o, g = rq.state.poses[rq.target], rq.goal
                u = (g[:2] - o[:2]) / max(np.linalg.norm(g[:2] - o[:2]), 1e-9)
                out = ep.set_approach(o[:2] - 0.03 * u, 0.3)
            else:
                plan = planner(out.plan_request)
                out = ep.set_plan(plan)       # knot 0 / u_0 for the frozen state
                firsts.append((plan, out.command))
        if ep.done:
            break
        sim.step(out.command)
    for k, v in ep.drain_logs().items():
        logs[k] += v
    return ep, logs, firsts


def test_success_then_done_and_first_knot():
    ep, L, firsts = run([(0, (0.50, 0.0, 0.0))], LinePlanner())
    assert ep.done and len(L["attempts"]) == 1
    r = L["attempts"][0]
    assert r["success"] and r["end_reason"] == "success" and r["pos_err_min"] <= 5.0
    assert r["clock_end"] == pytest.approx(r["t_push"] + r["t_settle"] + r["t_solve"], abs=1e-9)
    assert r["t_solve"] == pytest.approx(sum(c["latency_drawn"] for c in L["cycles"]))
    for plan, cmd in firsts:
        np.testing.assert_allclose(cmd.p, plan.p[0])
        np.testing.assert_allclose(cmd.f_plan, plan.f[0])
    assert set(SE.ATTEMPT_FIELDS) <= set(r), set(SE.ATTEMPT_FIELDS) - set(r)
    full = [c for c in L["cycles"] if c["K_done"]]
    assert full and set(SE.CYCLE_FIELDS) <= set(full[0]), set(SE.CYCLE_FIELDS) - set(full[0])
    assert set(SE.SERIES_FIELDS) <= set(L["series"][0]) and set(SE.SETTLE_FIELDS) <= set(L["settle"][0])
    assert {"exec", "settle", "retract"} <= {s["phase"] for s in L["series"]}


def test_rows_are_flat():
    _, L, _ = run([(0, (0.50, 0.0, 0.0))], LinePlanner())
    for name, rows in L.items():
        for row in rows:
            bad = {k: type(v) for k, v in row.items() if not (v is None or isinstance(v, (bool, int, float, str, np.bool_)))}
            assert not bad, (name, bad)


def test_command_fields_and_preroll():
    cfg = SE.EpisodeConfig(seed=0, t_limit=3.0, table_z=TZ, max_speed_z=0.05, first_contact="c3plus", hand_yaw_rule="face")
    sim = ToySim([(0.45, 0.0, 0.0)])
    ep = SE.Episode(cfg, ["pin"], "toy")
    ep.reset(sim.state())
    out = ep.step(sim.state())
    out = ep.set_goal(0, (0.50, 0.0, 0.0))
    c = out.command
    assert c.mode == "preroll" and c.integral and np.allclose(c.ff, 0) and isinstance(c.yaw, float)
    zs = []
    for _ in range(240 * 6):
        if out.freeze:
            out = ep.set_plan(LinePlanner()(out.plan_request))
        sim.step(out.command)
        zs.append(out.command.p[2])
        out = ep.step(sim.state())
    dz = np.abs(np.diff(zs))
    assert dz.max() <= 0.05 * cfg.control_dt + 1e-9            # set-point height rate limit, per tick


def test_timeout_counts_latency():
    cfg = SE.EpisodeConfig(latency_samples=(0.25,), seed=0, t_limit=5.0, table_z=TZ)
    _, L, _ = run([(0, (0.60, 0.0, 0.0))], LinePlanner(speed=0.0), cfg=cfg)
    r = L["attempts"][0]
    assert not r["success"] and r["end_reason"] == "timeout"
    assert 5.0 <= r["clock_end"] <= 5.0 + 0.25 + DT
    assert r["t_solve"] == pytest.approx(0.25 * r["n_cycles"])


def test_deterministic_and_seeded():
    a = run([(0, (0.50, 0.0, 0.0))], LinePlanner())[1]
    b = run([(0, (0.50, 0.0, 0.0))], LinePlanner())[1]
    assert a["attempts"] == b["attempts"] and a["cycles"] == b["cycles"]
    c = run([(0, (0.50, 0.0, 0.0))], LinePlanner(),
            cfg=SE.EpisodeConfig(latency_samples=(0.15, 0.2, 0.25), seed=4, table_z=TZ))[1]
    assert [x["latency_drawn"] for x in a["cycles"]] != [x["latency_drawn"] for x in c["cycles"]]


def test_solver_wall_time_has_no_effect():
    def slow(req, base=LinePlanner()):
        p = base(req)
        p.solve["wall_ms"] = 5000.0
        return p
    a = run([(0, (0.50, 0.0, 0.0))], LinePlanner())[1]["attempts"][0]
    b = run([(0, (0.50, 0.0, 0.0))], slow)[1]["attempts"][0]
    assert a["clock_end"] == b["clock_end"] and a["pos_err_final"] == b["pos_err_final"]


def test_settle_cap_hit_logged():
    _, L, _ = run([(0, (0.55, 0.0, 0.0))], LinePlanner(speed=0.08), tau=1.0,
                  cfg=SE.EpisodeConfig(seed=0, t_limit=8.0, table_z=TZ))
    caps = [c for c in L["cycles"] if c["settle_cap_hit"]]
    assert caps and all(c["settle_time"] == pytest.approx(0.5, abs=2 * DT) for c in caps)
    assert L["attempts"][0]["n_settle_cap_hit"] == len(caps)


def test_flipped_pin_is_not_success():
    _, L, _ = run([(0, (0.45, 0.0, math.pi))], LinePlanner(speed=0.0), cfg=SE.EpisodeConfig(seed=0, t_limit=2.0, table_z=TZ))
    r = L["attempts"][0]
    assert not r["success"] and r["pos_err_final"] < 1.0 and r["yaw_err_mod_pi_final"] < 1e-6


def test_obs_noise_inside_seeded_true_pose_for_success():
    cfg = SE.EpisodeConfig(seed=5, t_limit=3.0, table_z=TZ, obs_pos_std=0.003, obs_yaw_std=0.05)
    _, L, _ = run([(0, (0.60, 0.0, 0.0))], LinePlanner(speed=0.0), cfg=cfg)
    d = np.array([(c["obs_x"] - c["true_x"], c["obs_y"] - c["true_y"]) for c in L["cycles"]])
    assert len(d) > 5 and 1.0 < d.std() < 6.0 and np.abs(d).max() > 0.5
    _, L2, _ = run([(0, (0.60, 0.0, 0.0))], LinePlanner(speed=0.0), cfg=cfg)
    assert [c["obs_x"] for c in L["cycles"]] == [c["obs_x"] for c in L2["cycles"]]
    assert all(c["pos_err"] == pytest.approx(150.0, abs=1e-6) for c in L["cycles"])   # TRUE error, not the observed


def test_planar_yaw_tilted():
    def qaxis(ax, ang):
        return np.r_[math.cos(ang / 2), math.sin(ang / 2) * np.asarray(ax, float)]
    q = SE.quat_mul(SE.quat_yaw(0.7), qaxis([1, 0, 0], 0.5))          # rolled about its own x, then yawed
    assert SE.planar_yaw(q) == pytest.approx(0.7)
    q = SE.quat_mul(SE.quat_yaw(0.7), qaxis([0, 1, 0], math.pi / 2))  # x axis vertical: from the y axis
    assert SE.planar_yaw(q) == pytest.approx(0.7)


def test_phantom_flag_from_executed_segment():
    def phantom(req, base=LinePlanner(speed=0.0)):
        p = base(req)
        g, o = req.goal, req.obs_pos
        u = (g[:2] - o[:2]) / np.linalg.norm(g[:2] - o[:2])
        p.pred_obj = np.array([[*(o[:2] + u * 0.0025 * i), 0.0] for i in range(len(p.t_rel))])
        p.phantom = None
        return p
    _, L, _ = run([(0, (0.60, 0.0, 0.0))], phantom, cfg=SE.EpisodeConfig(seed=0, t_limit=2.0, table_z=TZ))
    full = [c for c in L["cycles"] if c["K_done"]]
    assert full and all(c["phantom"] is True and c["plan_g"] == pytest.approx(10.0, abs=0.01) for c in full)


def test_labels_neighbour_blocks_grasp():
    pytest.importorskip("coal")
    from ci_mpc_planner import s1_planner as SP
    try:
        SP.CoalGraspChecker().check(0, ["pin", "pin"], np.array([(0.45, 0, 0), (0.6, 0.1, 0)]))
    except RuntimeError as e:                                         # coal built without qhull (ROS python)
        pytest.skip(f"coal without qhull: {e}")
    # a second pin where a finger of the open hand comes down beside the first pin's head
    _, L, _ = run([(0, (0.45, 0.0, 0.0))], LinePlanner(speed=0.0), poses=[(0.45, 0.0, 0.0), (0.456, 0.04, 0.0)],
                  cfg=SE.EpisodeConfig(seed=0, t_limit=1.0, table_z=TZ))
    r = SP.label_attempts(L["attempts"])[0]
    assert r["hand_graspable"] is False and r["grasp_final_closest_id"] == 1 and r["goal_pose_graspable"] is False
    assert set(SE.LABEL_FIELDS) <= set(r)


def test_c3planner_first_knot_is_measured_state():
    """real C3+ (pin): with latency compensation off the plan starts AT the request (t_rel[0] = 0) from the MEASURED
    pusher position, and the same request gives the same plan (determinism given the call sequence)."""
    from ci_mpc_planner import s1_planner as SP
    cfg = dict(object="pin", mass=0.0226, mu_ee=0.2, mu_ground=0.46, ee_radius=0.0031, N=7, admm=3, samples=4, seed=0,
               g_scale=1.0, table_z=TZ, over=dict(pp={}, c3={}, cp={"use_predicted_x0": False}))

    def one():
        pl = SP.C3Planner(cfg, kinds=["pin"], masses=[0.0226])
        sim = ToySim([(0.45, 0.0, 0.3)])
        sim.p = np.array([0.43, 0.004, 0.008])
        s = sim.state()
        req = SE.PlanRequest("a0", 0, 0, np.array([0.50, 0.02, 0.3]), s, s.pos[0], s.quat[0], [], t_planner=12.0, t_exec=0.0,
                             new_goal=True, latency_drawn=0.0)
        return pl.plan(req), s
    p1, s = one()
    p2, _ = one()
    assert p1.t_rel[0] == pytest.approx(0.0, abs=1e-12) and len(p1.t_rel) >= 5
    np.testing.assert_allclose(p1.p[0][:2], s.pusher[:2], atol=1e-9)
    np.testing.assert_array_equal(p1.p, p2.p)
    assert "n_samples" in p1.solve and "osqp_iters" in p1.solve


def test_c3planner_eval_pool_path():
    """with cp.eval_workers the candidate solves run in the pool (the timing wrapper must exist in the workers too: the
    first Euler dev run fell back to serial evaluation)."""
    from ci_mpc_planner import s1_planner as SP
    cfg = dict(object="pin", mass=0.0226, mu_ee=0.2, mu_ground=0.46, ee_radius=0.0031, N=7, admm=3, samples=4, seed=0,
               g_scale=1.0, table_z=TZ, over=dict(pp={}, c3={}, cp={"use_predicted_x0": False, "eval_workers": 2}))
    pl = SP.C3Planner(cfg, kinds=["pin"], masses=[0.0226])
    sim = ToySim([(0.45, 0.0, 0.3)])
    sim.p = np.array([0.43, 0.004, 0.008])
    s = sim.state()
    p = pl.plan(SE.PlanRequest("a0", 0, 0, np.array([0.50, 0.02, 0.3]), s, s.pos[0], s.quat[0], [], t_planner=12.0,
                               t_exec=0.0, new_goal=True, latency_drawn=0.0))
    assert pl.ctrl.pool is not None, "eval pool fell back to serial"
    assert p.solve["n_samples"] >= 2 and all(np.isfinite(p.solve["sample_wall_ms"]))


def test_stop_holds_last_commanded_setpoint():
    """settle fix (2026-12-10): with the height rate limit, a fast planned lift is not finished when the K intervals
    end; the stop must hold the last COMMANDED set-point, not keep climbing to the plan's knot K."""
    def lift(req, N=7, dt=0.075):
        p0 = req.state.pusher.copy()
        p = np.array([p0 + [0, 0, 0.02 * i] for i in range(N)])           # 0.27 m/s up: above the 0.05 m/s limit
        return SE.Plan(dt * np.arange(N), p, np.zeros((N, 3)), "repos", pred_pusher=p,
                       solve=dict(wall_ms=1.0))
    cfg = SE.EpisodeConfig(seed=0, t_limit=3.0, table_z=TZ, max_speed_z=0.05, preroll_time=0.1, preroll_settle=0.1,
                           first_contact="c3plus", hand_yaw_rule="face")
    sim = ToySim([(0.45, 0.0, 0.0)])
    ep = SE.Episode(cfg, ["pin"], "toy")
    ep.reset(sim.state())
    out = ep.step(sim.state())
    out = ep.set_goal(0, (0.60, 0.0, 0.0))
    last_exec, settle_cmds = None, []
    for _ in range(240 * 3):
        while out.freeze:
            out = ep.set_plan(lift(out.plan_request))
        if out.command.mode == "repos":
            last_exec, settle_cmds = out.command.p.copy(), []
        elif out.command.mode == "hold" and last_exec is not None:
            settle_cmds.append(out.command.p.copy())
        if len(settle_cmds) >= 5:
            break
        sim.step(out.command)
        out = ep.step(sim.state())
    assert len(settle_cmds) >= 5
    for c in settle_cmds:                                                    # no further climb while stopping
        assert c[2] <= last_exec[2] + 1e-9


def test_runner_approach_moves_and_clock():
    """first_contact runner (default): ApproachRequest -> up / over / down moves with the move_to timing, the hand yaw
    from the answer held during the push, the approach outside the attempt clock (as the robot's t_goal0)."""
    cfg = SE.EpisodeConfig(seed=0, t_limit=3.0, table_z=TZ)
    sim = ToySim([(0.45, 0.0, 0.0)])
    sim.p = np.array([0.40, 0.0, 0.10])
    ep = SE.Episode(cfg, ["pin"], "toy")
    ep.reset(sim.state())
    out = ep.step(sim.state())
    out = ep.set_goal(0, (0.50, 0.0, 0.0))
    assert out.freeze and out.approach_request is not None
    out = ep.set_approach(np.array([0.42, 0.0]), 0.3)
    traj, yaws = [], []
    while not out.freeze:
        traj.append(out.command.p.copy())
        yaws.append(out.command.yaw)
        assert out.command.mode == "approach_runner" and out.command.integral
        sim.step(out.command)
        out = ep.step(sim.state())
    P = np.array(traj)
    np.testing.assert_allclose(P[-1], [0.42, 0.0, cfg.z_push], atol=1e-9)     # ends at the start point, push height
    assert P[:, 2].max() <= 0.10 + 1e-9 and yaws[-1] == pytest.approx(0.3)
    assert ep.clock == pytest.approx(0.0, abs=1e-9)                          # the approach is not on the attempt clock
    # move_to timing T = max(1.5, d / v * 1.875) + 0.8 s settle: up (0 m) 1.5; over (0.02, 0, -0.07) at 0.06 m/s
    # 2.275; down 22 mm at 0.03 m/s 1.5
    T_over = max(1.5, float(np.linalg.norm([0.02, 0.0, 0.07])) / 0.06 * 1.875)
    assert len(P) * DT == pytest.approx(1.5 + T_over + 1.5 + 3 * 0.8, abs=3 * DT)
