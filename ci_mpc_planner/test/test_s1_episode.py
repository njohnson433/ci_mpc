"""s1_episode.Episode on a toy planar sim (no Isaac, no C3+): stop-and-go protocol, clock, success / timeout, logging.

Toy sim at 240 Hz: the pusher tracks the set-point as a critically damped spring (+ velocity feed-forward); a pin is
pushed when the pusher disc overlaps its footprint (it takes the pusher's velocity) and otherwise slides with
exponential velocity decay (time constant `tau`), so settling takes time. The toy planner pushes straight from behind.
"""
import math

import numpy as np
import pytest

from ci_mpc_planner import episode_rules as ER
from ci_mpc_planner import s1_episode as SE

DT = 1.0 / 240


class ToySim:
    def __init__(self, poses, tau=0.05):
        self.P = np.array(poses, float)
        self.V = np.zeros_like(self.P)
        self.p = np.array([0.30, 0.0, 0.008])
        self.v = np.zeros(3)
        self.t, self.tau = 0.0, tau

    def state(self):
        return SE.SimState(self.t, self.P.copy(), self.V.copy(), self.p.copy(), self.v.copy())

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
        P = s.poses if s.obs_poses is None else s.obs_poses
        obj, g = P[req.target], req.goal
        d = g[:2] - obj[:2]
        u = d / max(np.linalg.norm(d), 1e-9)
        p0 = s.pusher.copy()
        behind = np.r_[obj[:2] - 0.012 * u, 0.008]
        t = self.dt * np.arange(self.N)
        pts = [p0]
        for i in range(1, self.N):
            tgt = behind if np.linalg.norm(pts[-1][:2] - behind[:2]) > 0.002 else pts[-1] + np.r_[u * self.speed * self.dt, 0]
            step = tgt - pts[-1]
            n = np.linalg.norm(step)
            lim = max(self.speed, 1e-9) * self.dt
            pts.append(pts[-1] + (step if n <= lim else step / n * lim))
        p = np.array(pts)
        f = np.zeros((self.N, 3))
        f[:, :2] = 0.3 * u
        po = np.tile(obj, (self.N, 1))
        return SE.Plan(t, p, f, "c3", pred_pusher=p, pred_obj=po, phantom=False, artifact_travel=0.0,
                       solve=dict(wall_ms=123.0, sample_wall_ms=[10.0, 20.0, 30.0], n_samples=3, admm_rounds=3,
                                  osqp_iters=[5, 7], final_qp_ms=4.0, sample_rank_ms=2.0, warm_start=True,
                                  eval_workers=4, cpu_model="toy", node="toy", cpu_load1=0.5))


class Goals:
    def __init__(self, goals):
        self.g = list(goals)

    def next_goal(self, kinds, poses):
        return self.g.pop(0) if self.g else None

    def planner_graspable(self, k, kinds, poses):
        return True


class NoGrasp:
    def check(self, k, kinds, poses, pose_k=None):
        return dict(graspable=True, table_contact=False,
                    candidates=[dict(yaw_deg=90.0, clearance_mm=10.0, closest=None, table_clearance_mm=2.0)])


def run(goals, planner, poses=((0.45, 0.0, 0.0),), cfg=None, tau=0.05, max_steps=240 * 400, grasp=None):
    cfg = cfg or SE.EpisodeConfig(latency_samples=(0.15, 0.2, 0.25), seed=3)
    sim = ToySim(poses, tau)
    ep = SE.Episode(cfg, ["pin"] * len(poses), "toy", Goals(goals), grasp or NoGrasp(), meta=dict(run="t", config="c"))
    ep.reset(sim.state())
    logs = {k: [] for k in ("attempts", "cycles", "series", "settle")}
    firsts = []
    for _ in range(max_steps):
        out = ep.step(sim.state())
        if out.freeze:
            with pytest.raises(AssertionError):
                ep.step(sim.state())          # stepping while frozen is a protocol error
            plan = planner(out.plan_request)
            ep.set_plan(plan)
            out = ep.step(sim.state())        # same (frozen) state: knot 0 / u_0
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
    assert r["success"] and r["end_reason"] == "success"
    assert r["pos_err_min"] <= 5.0
    assert r["clock_end"] == pytest.approx(r["t_push"] + r["t_settle"] + r["t_solve"], abs=1e-9)
    assert r["t_solve"] == pytest.approx(sum(c["latency_drawn"] for c in L["cycles"]))
    for plan, cmd in firsts:                   # u_0 at knot 0 is applied first
        np.testing.assert_allclose(cmd.p, plan.p[0])
        np.testing.assert_allclose(cmd.f, plan.f[0])
    assert set(SE.ATTEMPT_FIELDS) <= set(r), set(SE.ATTEMPT_FIELDS) - set(r)
    full = [c for c in L["cycles"] if c["K_done"]]
    assert full and set(SE.CYCLE_FIELDS) <= set(full[0]), set(SE.CYCLE_FIELDS) - set(full[0])
    assert set(SE.SERIES_FIELDS) <= set(L["series"][0])
    assert set(SE.SETTLE_FIELDS) <= set(L["settle"][0])
    assert {"exec", "settle", "retract"} <= {s["phase"] for s in L["series"]}


def test_timeout_counts_latency():
    cfg = SE.EpisodeConfig(latency_samples=(0.25,), seed=0, t_limit=5.0)
    ep, L, _ = run([(0, (0.60, 0.0, 0.0))], LinePlanner(speed=0.0), cfg=cfg)
    r = L["attempts"][0]
    assert not r["success"] and r["end_reason"] == "timeout"
    assert 5.0 <= r["clock_end"] <= 5.0 + 0.25 + DT
    assert r["t_solve"] == pytest.approx(0.25 * r["n_cycles"])


def test_deterministic_and_seeded():
    a = run([(0, (0.50, 0.0, 0.0))], LinePlanner())[1]
    b = run([(0, (0.50, 0.0, 0.0))], LinePlanner())[1]
    assert a["attempts"][0]["clock_end"] == b["attempts"][0]["clock_end"]
    assert [c["latency_drawn"] for c in a["cycles"]] == [c["latency_drawn"] for c in b["cycles"]]
    c = run([(0, (0.50, 0.0, 0.0))], LinePlanner(), cfg=SE.EpisodeConfig(latency_samples=(0.15, 0.2, 0.25), seed=4))[1]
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
    # slow decay (tau 1 s): the pin is still sliding when the 0.5 s settle cap hits
    _, L, _ = run([(0, (0.55, 0.0, 0.0))], LinePlanner(speed=0.08), tau=1.0,
                  cfg=SE.EpisodeConfig(seed=0, t_limit=8.0))
    caps = [c for c in L["cycles"] if c["settle_cap_hit"]]
    assert caps and all(c["settle_time"] == pytest.approx(0.5, abs=2 * DT) for c in caps)
    assert L["attempts"][0]["n_settle_cap_hit"] == len(caps)


def test_flipped_pin_is_not_success():
    # goal = start pose rotated by pi: in position, wrong way round -> never a success (the pin has no symmetry)
    cfg = SE.EpisodeConfig(seed=0, t_limit=2.0)
    _, L, _ = run([(0, (0.45, 0.0, math.pi))], LinePlanner(speed=0.0), cfg=cfg)
    r = L["attempts"][0]
    assert not r["success"] and r["pos_err_final"] < 1.0 and r["yaw_err_mod_pi_final"] < 1e-6


def test_obs_vs_true():
    # planner sees a 3 mm offset: errors / success use the TRUE pose, obs errors are logged separately
    cfg = SE.EpisodeConfig(seed=0, t_limit=2.0)
    sim = ToySim([(0.45, 0.0, 0.0)])
    ep = SE.Episode(cfg, ["pin"], "toy", Goals([(0, (0.45, 0.0, 0.0))]), NoGrasp())
    s = sim.state()
    ep.reset(s)
    s.obs_poses = s.poses + np.array([[0.003, 0.0, 0.0]])
    out = ep.step(s)
    assert out.plan_request is None and ep.done is False      # already at the goal: success on the true pose
    for _ in range(240 * 3):
        s = sim.state()
        s.obs_poses = s.poses + np.array([[0.003, 0.0, 0.0]])
        out = ep.step(s)
        if ep.done:
            break
        sim.step(out.command)
    r = ep.drain_logs()["attempts"][0]
    assert r["success"] and r["pos_err_final"] < 0.5 and r["obs_pos_err_final"] == pytest.approx(3.0, abs=0.5)


def test_neighbour_blocks_grasp():
    pytest.importorskip("coal")
    # a second pin where a finger of the open hand (80 mm, closing across the head) comes down, 40 mm beside the
    # first pin's head: hand_graspable False, closest = that pin (5 mm penetration)
    poses = [(0.45, 0.0, 0.0), (0.456, 0.04, 0.0)]
    cfg = SE.EpisodeConfig(seed=0, t_limit=1.0)
    _, L, _ = run([(0, (0.45, 0.0, 0.0))], LinePlanner(speed=0.0), poses=poses, cfg=cfg,
                  grasp=SE.CoalGraspChecker())
    r = L["attempts"][0]
    assert r["hand_graspable"] is False and r["grasp_final_closest_id"] == 1
    assert r["goal_pose_graspable"] is False
    free = SE.CoalGraspChecker().check(0, ["pin", "pin"], np.array([(0.45, 0.0, 0.0), (0.60, 0.1, 0.0)]))
    assert free["graspable"] is True


def test_phantom_flag_from_executed_segment():
    # the plan predicts the pin 10 mm toward the goal over the horizon, but the pusher never touches it: phantom
    def phantom(req, base=LinePlanner(speed=0.0)):
        p = base(req)
        g, o = req.goal, req.state.poses[req.target]
        u = (g[:2] - o[:2]) / np.linalg.norm(g[:2] - o[:2])
        p.pred_obj = np.array([[*(o[:2] + u * 0.0025 * i), o[2]] for i in range(len(p.t_rel))])
        p.phantom = None
        return p
    _, L, _ = run([(0, (0.60, 0.0, 0.0))], phantom, cfg=SE.EpisodeConfig(seed=0, t_limit=2.0))
    full = [c for c in L["cycles"] if c["K_done"]]
    assert full and all(c["phantom"] is True and c["plan_g"] == pytest.approx(10.0, abs=0.01) for c in full)
