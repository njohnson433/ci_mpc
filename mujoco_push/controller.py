"""Sampling-based C3+ controller after Push Anything (dairlib push_anything_dev, systems/controllers/
sampling_based_c3_controller.cc; parameters from examples/sampling_c3/anything/parameters/*.yaml).

Each control loop:
  1. lookahead goal (<= 0.15 m, <= 2 rad from the current object pose toward the final goal);
  2. cost: "position" weights until the object is within 5 cm of the goal (latched), then "pose" weights with the
     quaternion block = 1000 (H + max(0, -lmin(H)) I), H = Hessian of the squared angle error at the current q;
  3. candidates: the current pusher location + new samples (C3 mode: 4 + best buffered; repos mode: previous
     target + 3), each = side-face point pushed out 3.5 cm along the face normal at the pushing height, rejected if
     closer than 2.7 cm to the object;
  4. per candidate: LCS at that state, C3+ plan, cost = object-only cost of a PD + feed-forward rollout of the plan
     on a finer LCS (dt / 4, true LCP per step: no relaxation "cheating");
  5. mode switch with relative hysteresis (C3 -> repos if best < 0.4 curr or no 50 % config-cost drop over 16
     loops; repos keeps its target unless a new one is < 0.3 x its cost; repos -> C3 once at the target);
  6. output: time-stamped pusher position knots + feed-forward force (C3), or a piecewise-linear lift-move-lower
     path at 0.18 m/s (repos), for the low-level OSC.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from c3plus import C3Options, C3Plus, solve_lcp
from lcs import (IPE, IPO, IQ, IVE, LCSFactory, ObjectGeometry, PlannerParams, quat_mul, quat_to_mat, quat_yaw,
                 yaw_of)


@dataclass
class ControllerParams:
    # costs (w x diag(q_vector), dairlib sampling_c3plus_options.yaml, 1-object slice)
    w_Q: float = 80.0
    q_pose: tuple = (0.01, 0.01, 0.01, 0.1, 0.1, 0.1, 0.1, 150, 150, 120, 15, 15, 10) + (0.05,) * 6
    w_Q_pos: float = 50.0
    q_position: tuple = (0.01, 0.01, 0.01, 0, 0, 0, 0, 200, 200, 120, 15, 15, 10) + (0.05,) * 6
    w_R: float = 10.0
    r: tuple = (0.01, 0.01, 1.0)
    quat_weight: float = 1000.0
    switch_dist: float = 0.05            # cost_switching_threshold_distance
    # goal
    lookahead_step: float = 0.15
    lookahead_angle: float = 2.0
    pos_tol: float = 0.02
    ang_tol: float = 0.1
    # sampling
    n_samples_c3: int = 4
    n_samples_repos: int = 3
    buffer_distance: float = 0.035
    sample_clearance: float = 0.027
    z_push: float = 0.0215               # pusher-centre height while pushing (radius 19.5 mm + 2 mm)
    c3_min_clearance: float = 0.01
    buffer_size: int = 200
    buffer_pos_tol: float = 0.004
    buffer_ang_tol: float = 0.05
    unsucc_size: int = 10
    unsucc_radius: float = 0.01
    # switching
    c3_to_repos_frac: float = 0.6
    repos_to_c3_frac: float = 0.9
    repos_to_repos_frac: float = 0.7
    progress_drop: float = 0.5
    progress_loops: int = 16
    finished_repos_cost: float = 1e9
    # reposition path
    repos_speed: float = 0.18
    repos_height: float = 0.0774
    repos_straight_xy: float = 0.008
    # rollout
    kp_roll: tuple = (100.0, 100.0, 50.0)
    kd_roll: tuple = (0.5, 0.5, 0.5)
    roll_resolution: int = 4
    ws_lo: tuple = (0.23, -0.507)
    ws_hi: tuple = (0.80, 0.507)
    radius_lim: tuple = (0.28, 0.75)
    seed: int = 0


@dataclass
class Command:
    mode: str
    t: np.ndarray                 # knot times (sim time)
    p: np.ndarray                 # (K, 3) pusher-centre positions
    f: np.ndarray                 # (K, 3) feed-forward force on the pusher (planner convention, incl. m_ee g)
    info: dict = field(default_factory=dict)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def quat_angle_sq(q, qg):
    p = quat_mul(q, qg * np.array([1, -1, -1, -1]))
    s, v = p[0], np.linalg.norm(p[1:])
    return (2 * np.arctan2(v, abs(s))) ** 2


def quat_angle_hessian(q, qg, h=1e-4):
    H = np.zeros((4, 4))
    f0 = quat_angle_sq(q, qg)
    E = np.eye(4) * h
    for i in range(4):
        for j in range(i, 4):
            fpp = quat_angle_sq(q + E[i] + E[j], qg)
            fpm = quat_angle_sq(q + E[i] - E[j], qg)
            fmp = quat_angle_sq(q - E[i] + E[j], qg)
            fmm = quat_angle_sq(q - E[i] - E[j], qg)
            H[i, j] = H[j, i] = (fpp - fpm - fmp + fmm) / (4 * h * h)
    del f0
    return H


class SamplingC3:
    def __init__(self, geom: ObjectGeometry, pp: PlannerParams, c3o: C3Options | None = None,
                 cp: ControllerParams | None = None):
        self.geom, self.pp = geom, pp
        self.cp = cp or ControllerParams()
        self.c3o = c3o or C3Options()
        self.c3 = C3Plus(self.c3o)
        self.fac = LCSFactory(geom, pp)
        fpp = PlannerParams(**{**pp.__dict__, "dt": pp.dt / self.cp.roll_resolution})
        self.fac_fine = LCSFactory(geom, fpp)
        self.rng = np.random.default_rng(self.cp.seed)
        self.faces = self._side_faces()
        self.reset_goal(None, None)

    # ------------------------------------------------------------------------------------------ goal / cost
    def reset_goal(self, goal_xy, goal_yaw):
        self.goal_xy = None if goal_xy is None else np.asarray(goal_xy, float)
        self.goal_yaw = goal_yaw
        self.mode = "c3"
        self.repos_target = None
        self.repos_finished = False
        self.crossed = False
        self.buffer = []                  # (ee_xyz, cost, obj_xy, obj_yaw)
        self.unsucc = deque(maxlen=self.cp.unsucc_size)
        self.progress = deque(maxlen=self.cp.progress_loops)

    def _goal_state(self, x):
        cp = self.cp
        p, yaw = x[IPO][:2], yaw_of(x[IQ])
        dp = self.goal_xy - p
        n = np.linalg.norm(dp)
        p_la = p + dp * min(1.0, cp.lookahead_step / max(n, 1e-9))
        dyaw = wrap(self.goal_yaw - yaw)
        yaw_la = yaw + np.clip(dyaw, -cp.lookahead_angle, cp.lookahead_angle)
        qg = quat_yaw(yaw_la)
        if qg @ x[IQ] < 0:
            qg = -qg
        xg = np.zeros(19)
        xg[IPE] = [p_la[0], p_la[1], cp.z_push]
        xg[IQ] = qg
        xg[IPO] = [p_la[0], p_la[1], self.geom.h]
        return xg

    def _costs(self, x, xg):
        cp = self.cp
        if not self.crossed and np.linalg.norm(x[IPO][:2] - self.goal_xy) < cp.switch_dist:
            self.crossed = True
            self.buffer = []
        if self.crossed:
            Q = cp.w_Q * np.diag(cp.q_pose)
            H = quat_angle_hessian(x[IQ], xg[IQ])
            lmin = np.linalg.eigvalsh(H).min()
            Q[3:7, 3:7] = cp.quat_weight * (H + max(0.0, -lmin) * np.eye(4))
        else:
            Q = cp.w_Q_pos * np.diag(cp.q_position)
        R = cp.w_R * np.diag(cp.r)
        return Q, R

    def at_goal(self, x):
        return (np.linalg.norm(x[IPO][:2] - self.goal_xy) < self.cp.pos_tol and
                abs(wrap(yaw_of(x[IQ]) - self.goal_yaw)) < self.cp.ang_tol)

    # ------------------------------------------------------------------------------------------ sampling
    def _side_faces(self):
        """Vertical side faces in the body frame: (kind, centre, normal, half-extent / radius, area)."""
        faces = []
        for p in self.geom.obj.parts:
            c = np.array(p.pos)
            if p.kind == "box":
                a, b, hz = p.size
                for n, half, area in (((1, 0, 0), b, 4 * b * hz), ((-1, 0, 0), b, 4 * b * hz),
                                      ((0, 1, 0), a, 4 * a * hz), ((0, -1, 0), a, 4 * a * hz)):
                    n = np.array(n, float)
                    off = a if n[0] != 0 else b
                    faces.append(("plane", c + n * off, n, half, area))
            else:
                r, hz = p.size
                faces.append(("cyl", c, r, None, 2 * np.pi * r * 2 * hz))
        w = np.array([f[4] for f in faces])
        self.face_w = w / w.sum()
        return faces

    def _sample_point(self, x):
        cp = self.cp
        R = quat_to_mat(x[IQ])
        p_o = x[IPO]
        for _ in range(100):
            f = self.faces[self.rng.choice(len(self.faces), p=self.face_w)]
            if f[0] == "plane":
                _, c, n, half, _ = f
                t = np.cross([0, 0, 1.0], n)
                pb = c + t * self.rng.uniform(-half, half)
            else:
                _, c, r, _, _ = f
                th = self.rng.uniform(0, 2 * np.pi)
                n = np.array([np.cos(th), np.sin(th), 0.0])
                pb = c + r * n
            pw = p_o + R @ pb + cp.buffer_distance * (R @ n)
            pw[2] = cp.z_push
            if self._acceptable(pw, x):
                return pw
        return None

    def _acceptable(self, pw, x):
        cp = self.cp
        dist, _, _ = self.geom.nearest_to_sphere(pw, quat_to_mat(x[IQ]), x[IPO])
        if dist <= cp.sample_clearance:
            return False
        rr = np.linalg.norm(pw[:2])
        if not (cp.ws_lo[0] <= pw[0] <= cp.ws_hi[0] and cp.ws_lo[1] <= pw[1] <= cp.ws_hi[1]
                and cp.radius_lim[0] <= rr <= cp.radius_lim[1]):
            return False
        return all(np.linalg.norm(pw[:2] - u[:2]) > cp.unsucc_radius for u in self.unsucc)

    def _prune_buffer(self, x):
        cp = self.cp
        yaw, pxy = yaw_of(x[IQ]), x[IPO][:2]
        self.buffer = [b for b in self.buffer if np.linalg.norm(b[2] - pxy) <= cp.buffer_pos_tol and
                       abs(wrap(b[3] - yaw)) <= cp.buffer_ang_tol]

    # ------------------------------------------------------------------------------------------ evaluation
    def _evaluate(self, x, Q, R, xg):
        L = self.fac.build(x)
        plan = self.c3.solve(L, x, Q, R, Q, xg)
        if not plan["ok"]:
            return np.inf, plan
        plan["cost_roll"] = self._rollout_cost(x, plan, Q, xg)
        return plan["cost_roll"], plan

    def _rollout_cost(self, x0, plan, Q, xg):
        """PD + feed-forward pusher tracking of the plan on the fine LCS (frozen at x0); object-only cost."""
        cp = self.cp
        res = cp.roll_resolution
        L = self.fac_fine.build(x0)
        Qo = Q.copy()
        Qo[0:3] = Qo[:, 0:3] = 0
        Qo[10:13] = Qo[:, 10:13] = 0
        X = plan["X"]
        x = x0.copy()
        cost = 0.0
        kp, kd = np.array(cp.kp_roll), np.array(cp.kd_roll)
        N = len(plan["U"])
        for k in range(N):
            for j in range(res):
                a = (j + 1) / res
                p_ref = (1 - a) * X[k][IPE] + a * X[k + 1][IPE]
                v_ref = (X[k + 1][IPE] - X[k][IPE]) / self.pp.dt
                u = plan["U"][k] + kp * (p_ref - x[IPE]) + kd * (v_ref - x[IVE])
                lam = solve_lcp(L.F, L.E @ x + L.H @ u + L.c)
                x = L.A @ x + L.B @ u + L.D @ lam + L.d
                x[IQ] /= np.linalg.norm(x[IQ])
            e = x - xg
            if xg[IQ] @ x[IQ] < 0:
                e[IQ] = x[IQ] + xg[IQ]
            cost += e @ Qo @ e
        return float(cost)

    def _config_cost(self, x, xg, Q):
        e = np.r_[x[IQ] - xg[IQ], x[IPO] - xg[IPO]]
        return float(e @ Q[3:10, 3:10] @ e)

    # ------------------------------------------------------------------------------------------ main
    def step(self, x, t):
        cp = self.cp
        xg = self._goal_state(x)
        Q, R = self._costs(x, xg)
        self._prune_buffer(x)

        cands = [x[IPE].copy()]
        tags = ["curr"]
        if self.mode == "repos" and self.repos_target is not None:
            cands.append(self.repos_target.copy())
            tags.append("target")
        n_new = cp.n_samples_c3 if self.mode == "c3" else cp.n_samples_repos
        for _ in range(n_new):
            s = self._sample_point(x)
            if s is not None:
                cands.append(s)
                tags.append("new")
        if self.mode == "c3" and self.buffer:
            b = min(self.buffer, key=lambda b: b[1])
            if np.linalg.norm(b[0] - x[IPE]) > 1e-3:
                cands.append(b[0].copy())
                tags.append("buffer")

        costs, plans = [], []
        for pe, tag in zip(cands, tags):
            xs = x.copy()
            xs[IPE] = pe
            c, plan = self._evaluate(xs, Q, R, xg)
            if tag == "target" and self.repos_finished:
                c += cp.finished_repos_cost
            costs.append(c)
            plans.append(plan)
        costs = np.array(costs)
        # buffer: every non-current candidate (dairlib keeps them with the object pose they were scored at)
        for pe, c, tag in zip(cands[1:], costs[1:], tags[1:]):
            if np.isfinite(c) and tag != "target":
                self.buffer.append((pe, c, x[IPO][:2].copy(), yaw_of(x[IQ])))
        self.buffer = self.buffer[-cp.buffer_size:]

        curr = costs[0]
        others = np.arange(1, len(costs))
        ib = int(others[np.argmin(costs[1:])]) if len(others) else 0
        best = costs[ib] if len(others) else np.inf
        prev_mode = self.mode
        reason = ""

        cfg = self._config_cost(x, xg, Q)
        if self.mode == "c3":
            self.progress.append(cfg)
            prog_fail = False
            if len(self.progress) == self.progress.maxlen:
                c_old = self.progress[0]
                prog_fail = (cfg - c_old) / max(c_old, 1e-12) > -cp.progress_drop
            if prog_fail:
                reason = "progress"
            elif curr > best + cp.c3_to_repos_frac * curr:
                reason = "cheaper sample"
            if reason and len(others):
                self.mode = "repos"
                self.repos_target = cands[ib].copy()
                self.repos_finished = False
                if tags[ib] == "buffer":
                    self.buffer = [b for b in self.buffer if np.linalg.norm(b[0] - cands[ib]) > 1e-9]
        else:
            if "target" in tags:
                it = tags.index("target")
                repos_cost = costs[it]
                new = [i for i in others if i != it]
                if new:
                    ib = int(new[np.argmin(costs[new])])
                    best = costs[ib]
                if not new or repos_cost < best + cp.repos_to_repos_frac * repos_cost:
                    ib, best = it, repos_cost
                else:
                    best += cp.repos_to_repos_frac * repos_cost
                    self.repos_target = cands[ib].copy()
                    self.repos_finished = False
            if best > curr + cp.repos_to_c3_frac * best and x[IPE][2] < cp.z_push + cp.c3_min_clearance:
                self.mode = "c3"
                self.unsucc.append(x[IPE].copy())
                self.progress.clear()
                reason = "at target"
        cmd = self._command(x, t, plans[0])
        cmd.info.update(dict(costs=costs, tags=tags, cands=np.array(cands), curr=curr, best=best,
                             mode_prev=prev_mode, reason=reason, xg=xg, crossed=self.crossed, cfg_cost=cfg,
                             solve_ms=np.array([p.get("time", np.nan) for p in plans]) * 1e3))
        return cmd

    def _command(self, x, t, plan_curr):
        cp, dt = self.cp, self.pp.dt
        N = self.c3o.N
        if self.mode == "c3":
            P = plan_curr["X"][:, IPE].copy()
            P[:, 2] = cp.z_push                         # planar_demo: knots at the pushing height
            F = np.vstack([plan_curr["U"], plan_curr["U"][-1:]])
            return Command("c3", t + dt * np.arange(N + 1), P, F, {"plan": plan_curr})
        P = self._repos_path(x[IPE], self.repos_target, N + 1)
        if np.linalg.norm(P[1] - self.repos_target) < 1e-4:
            self.repos_finished = True
        F = np.zeros((N + 1, 3))
        F[:, 2] = self.pp.m_ee * 9.81
        return Command("repos", t + dt * np.arange(N + 1), P, F, {"plan": plan_curr})

    def _repos_path(self, ee, target, K):
        cp = self.cp
        step = cp.repos_speed * self.pp.dt
        if np.linalg.norm(target[:2] - ee[:2]) < cp.repos_straight_xy:
            wps = [ee, target]
        else:
            h = cp.repos_height
            wps = [ee, np.r_[ee[:2], max(h, ee[2])], np.r_[target[:2], h], target]
        wps = [np.asarray(w, float) for w in wps]
        seg = np.array([np.linalg.norm(b - a) for a, b in zip(wps[:-1], wps[1:])])
        cum = np.r_[0, np.cumsum(seg)]
        out = []
        for k in range(K):
            s = min(k * step, cum[-1])
            i = min(np.searchsorted(cum, s, side="right") - 1, len(seg) - 1)
            a = 0.0 if seg[i] < 1e-12 else (s - cum[i]) / seg[i]
            out.append(wps[i] + a * (wps[i + 1] - wps[i]))
        return np.array(out)
