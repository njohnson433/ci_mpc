"""S1 episode logic: ONE sim-agnostic module (2026-12-10; interface approved by the user the same day).

Used unchanged by the Isaac pipeline (scripts/isaac/s1_runner.py), the vectorized Isaac Lab envs (branch vec-env) and,
as a switchable mode, the real-robot runner. No ROS, no file protocol, no globals, no wall clock inside: the caller owns
the simulator, the low-level impedance controller, the C3+ solver and the output files.

One `Episode` per environment = one scene, sequential decluttering:
  goal (GoalSetter = plan_push) -> attempt [STOP+SETTLE -> PLAN -> EXECUTE K knot intervals]* -> success / 90 s
  -> RETRACT + final settle -> grasp checks -> next goal ... -> done.

Stop-and-go (the first knot of every plan is applied to exactly the state it was planned from):
  STOP+SETTLE  the pusher holds the last commanded set-point (zero velocity, zero force feed-forward): the impedance
           controller brakes it to rest; sim time and velocities run normally. Ends when every object within
           settle_radius of the pusher or the target moves < settle_v_obj (1 mm/s) AND the pusher < settle_v_pusher
           (2 mm/s), at the latest after settle_max (0.5 s; the hit is logged).
  PLAN     step() returns a PlanRequest and freeze=True: the caller must NOT advance physics until set_plan() (the world
           stays at rest; results do not depend on the solver's wall time). The episode clock adds a seeded draw from
           the robot's plan-latency samples; the planner's real wall time is only logged.
  EXECUTE  K knot intervals from knot 0 (= the planning moment, the measured state): position linearly interpolated
           between knots, velocity feed-forward = the segment's slope, force = the segment's start knot (u_0 first).
           K = 4 at 0.075 s = 0.30 s (~ the old 0.317 s replan interval).
Episode clock of an attempt = sim time in STOP+SETTLE + EXECUTE + the drawn latencies. Retract time is not counted.
Success = TRUE target pose within pos_tol AND |yaw err| <= yaw_tol (symmetry from grasp_areas.yaml; pin: none), checked
on every step(); as soon as it holds the attempt ends and the pusher retracts. Timeout: clock >= t_limit (90 s).
What the planner sees: SimState.obs_poses (the caller's noise model; default = true poses); success, graspability and
every error in the logs use the TRUE poses; both are logged.

Determinism: every random draw comes from the Episode's own np.random.Generator(cfg.seed); the outputs depend only on
the sequence of states passed to step() and plans passed to set_plan().
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol, Sequence

import numpy as np

from ci_mpc_planner import episode_rules as ER


# ---------------------------------------------------------------------------------------------------------- config
@dataclass(frozen=True)
class EpisodeConfig:
    pos_tol: float = 0.005                     # [m] goal success
    yaw_tol: float = 0.1                       # [rad]
    t_limit: float = 90.0                      # [s] episode clock per attempt
    K: int = 4                                 # knot intervals executed per cycle (same for all H1 configs)
    knot_dt: float = 0.075                     # [s] C3+ knot spacing (lcs.py dt); only for the run config
    settle_v_obj: float = 0.001                # [m/s] objects within settle_radius of the pusher or the target
    settle_w_obj: float = math.inf             # [rad/s] optional angular-speed criterion (default: off, logged)
    settle_v_pusher: float = 0.002             # [m/s]
    settle_max: float = 0.5                    # [s]
    settle_radius: float = 0.10                # [m] "within reach"
    retract_z: float = 0.10                    # [m] pusher height after the retract (straight up)
    retract_time: float = 1.5                  # [s]
    retract_settle: float = 1.0                # [s] before the final poses / grasp check
    series_rate: float = 10.0                  # [Hz] per-attempt time series
    ee_radius: float = 0.0031                  # [m] pusher rod radius (gap in the series)
    contact_gap: float = 0.001                 # [m] series contact flag when the sim gives none
    latency_samples: tuple = ()                # robot plan latencies [s]; empty = 0
    seed: int = 0
    max_goals: int = 0                         # 0 = until the GoalSetter returns None


TOL_LEVELS = (("5mm_0.1rad", 0.005, 0.1), ("5mm", 0.005, math.inf), ("5mm_0.2rad", 0.005, 0.2),
              ("10mm_0.2rad", 0.010, 0.2))


# ---------------------------------------------------------------------------------------------------------- I/O
@dataclass
class SimState:
    """Everything the episode needs at one control step. poses / vel = TRUE; obs_poses = what the planner sees."""
    t: float                                   # sim time [s]
    poses: np.ndarray                          # (n_obj, 3) x, y, yaw of ALL objects (ids = row index)
    vel: np.ndarray                            # (n_obj, 3) vx, vy, wz
    pusher: np.ndarray                         # (3,) pusher tip x, y, z
    pusher_vel: np.ndarray                     # (3,)
    contact: bool | None = None                # pusher-object contact flag from the sim (series only)
    obs_poses: np.ndarray | None = None        # perception / noise model output (None = true poses)


@dataclass
class PusherCommand:
    """Set-point for the caller's impedance controller (Cartesian, pusher tip)."""
    p: np.ndarray                              # (3,) position
    v: np.ndarray                              # (3,) velocity feed-forward
    f: np.ndarray                              # (3,) force feed-forward (C3+ U), zeros outside C3 mode
    mode: str                                  # "hold" | "c3" | "repos" | "approach" | "retract"


@dataclass
class PlanRequest:
    """Solve C3+ for this snapshot, then call Episode.set_plan(). Physics stays frozen until then."""
    attempt_id: str
    cycle: int
    target: int                                # object id being pushed
    goal: np.ndarray                           # (3,)
    state: SimState                            # the exact state the plan starts from (plan from state.obs_poses)
    new_goal: bool                             # first cycle of this attempt (planner: reset its goal / warm start)
    latency_drawn: float = 0.0                 # [s] added to the episode clock for this plan (planner time may include it)


@dataclass
class Plan:
    """C3+ output, knot times relative to the planning moment (t_rel[0] = 0)."""
    t_rel: np.ndarray                          # (N,) N >= K + 1
    p: np.ndarray                              # (N, 3) pusher positions
    f: np.ndarray                              # (N, 3) force feed-forward per knot (segment start value is used)
    mode: str                                  # "c3" | "repos" | "approach"
    pred_pusher: np.ndarray | None = None      # (N, 3) planner-predicted pusher positions
    pred_obj: np.ndarray | None = None         # (N, 3) planner-predicted target pose (x, y, yaw)
    phantom: bool | None = None                # phantom-plan flag (paper definition), from the planner
    artifact_travel: float | None = None       # [m]
    solve: dict = field(default_factory=dict)  # wall_ms, sample_wall_ms (list), n_samples, admm_rounds, osqp_iters
                                               # (list), final_qp_ms, sample_rank_ms, warm_start, eval_workers,
                                               # cpu_model, node, cpu_load1


@dataclass
class StepOut:
    command: PusherCommand | None              # None only while frozen
    freeze: bool = False                       # True: do not step physics until set_plan()
    plan_request: PlanRequest | None = None    # set once per cycle (the step that freezes)
    events: list = field(default_factory=list) # dicts: goal_set / attempt_end / episode_done


# ---------------------------------------------------------------------------------------------------------- plugins
class GoalSetter(Protocol):
    """High-level planner (declutter.plan_push with the approved grasp points, own 2-D footprint test, 12 mm margin).
    next_goal: (target id, goal pose) or None when the scene is finished."""
    def next_goal(self, kinds: Sequence[str], poses: np.ndarray) -> tuple[int, np.ndarray] | None: ...
    def planner_graspable(self, k: int, kinds: Sequence[str], poses: np.ndarray) -> bool: ...


class GraspChecker(Protocol):
    """3-D hand check: free-floating open Franka Hand at the fixed grasp areas of object k (at pose_k, default its pose
    in `poses`) against every OTHER object at `poses` (collision models). Must not change any scene. Returns
    dict(graspable=bool | None (None = N/A: no grasp area), table_contact=bool,
         candidates=[dict(yaw_deg, clearance_mm (> 0 free, < 0 penetration), closest (object id), table_clearance_mm)])."""
    def check(self, k: int, kinds: Sequence[str], poses: np.ndarray, pose_k: np.ndarray | None = None) -> dict: ...


class CoalGraspChecker:
    """GraspChecker on grasp_check.check (coal; imported on first use)."""

    def check(self, k, kinds, poses, pose_k=None):
        from ci_mpc_planner import grasp_check as GC
        P = np.asarray(poses, float)
        ids = [j for j in range(len(kinds)) if j != k]
        r = GC.check(kinds[k], P[k] if pose_k is None else np.asarray(pose_k, float), [(kinds[j], P[j]) for j in ids])
        for c in r["candidates"]:
            c["closest"] = None if c["closest"] is None else ids[c["closest"]]
        return r


# ---------------------------------------------------------------------------------------------------------- episode
def _seg_cmd(plan: Plan, tau: float, K: int):
    """set-point of plan at tau in [0, t_rel[K]]: linear position, slope velocity, force of the segment start."""
    t = plan.t_rel
    i = int(min(max(np.searchsorted(t, tau, side="right") - 1, 0), K - 1))
    h = max(t[i + 1] - t[i], 1e-9)
    a = min(max((tau - t[i]) / h, 0.0), 1.0)
    p = (1 - a) * plan.p[i] + a * plan.p[i + 1]
    return p, (plan.p[i + 1] - plan.p[i]) / h, np.asarray(plan.f[i], float)


def _stats(v):
    v = [x for x in (v or []) if x is not None]
    if not v:
        return math.nan, math.nan, math.nan
    a = np.asarray(v, float)
    return float(np.median(a)), float(a.mean()), float(a.max())


class Episode:
    def __init__(self, cfg: EpisodeConfig, kinds: Sequence[str], scene_id: str, goals: GoalSetter,
                 grasp: GraspChecker | None, meta: dict | None = None):
        """grasp=None: the hand labels are left empty here and computed afterwards from the logged final poses of ALL
        objects (same GraspChecker, same result). meta: identity columns (run, config, seed) copied into every row."""
        self.cfg, self.kinds, self.scene_id = cfg, list(kinds), str(scene_id)
        self.goals, self.grasp = goals, grasp
        self.meta = {"run": "", "config": "", "seed": cfg.seed, **(meta or {})}
        self.rng = np.random.default_rng(cfg.seed)
        self.lat = np.asarray(cfg.latency_samples, float)
        self.phase, self._done = "idle", False
        self.logs = {"attempts": [], "cycles": [], "series": [], "settle": []}
        self.n_att, self.att, self.plan, self.req = 0, None, None, None
        self.t_prev = None

    # ------------------------------------------------------------------ public
    def reset(self, state: SimState) -> None:
        self.phase, self._done, self.att, self.plan, self.req = "goal", False, None, None, None
        self.hold = np.asarray(state.pusher, float).copy()
        self.t_prev = float(state.t)

    @property
    def done(self) -> bool:
        return self._done

    @property
    def clock(self) -> float:
        return self.att["clock"] if self.att else 0.0

    def drain_logs(self) -> dict[str, list[dict]]:
        out = self.logs
        self.logs = {k: [] for k in out}
        return out

    def set_plan(self, plan: Plan) -> None:
        """Answer to the pending PlanRequest. Then call step() again with the SAME state (physics was frozen): it returns
        the set-point of knot 0 (u_0) for the first physics interval."""
        assert self.phase == "plan" and self.req is not None, "set_plan without a pending PlanRequest"
        K = self.cfg.K
        assert len(plan.t_rel) >= K + 1 and abs(float(plan.t_rel[0])) < 1e-9, "plan needs K + 1 knots from t_rel = 0"
        a, cy = self.att, self.cyc
        cy["solve_wall_ms"] = float(plan.solve.get("wall_ms", math.nan))
        cy["plan_mode"] = plan.mode
        cy["phantom"] = plan.phantom
        cy["artifact_travel"] = None if plan.artifact_travel is None else 1e3 * float(plan.artifact_travel)
        cy.update(self._solve_cols(plan.solve))
        if plan.pred_pusher is not None:
            cy.update(zip(("pred_pusher_x", "pred_pusher_y", "pred_pusher_z"), (1e3 * float(v) for v in plan.pred_pusher[K])))
        if plan.pred_obj is not None:
            q = plan.pred_obj[K]
            cy.update(pred_obj_x=1e3 * float(q[0]), pred_obj_y=1e3 * float(q[1]), pred_obj_yaw=float(q[2]))
            self._pred_obj0 = np.asarray(plan.pred_obj[0], float)
        a["solve_wall"].append(cy["solve_wall_ms"])
        a["phantom"].append(plan.phantom)
        a["travel"].append(cy["artifact_travel"])
        self.plan, self.req = plan, None
        self.t_exec0 = self.t_prev                 # physics was frozen: the next step() is the first of the segment
        self.phase = "exec"

    def step(self, state: SimState) -> StepOut:
        assert self.phase != "plan", "physics must stay frozen until set_plan()"
        t = float(state.t)
        dt = 0.0 if self.t_prev is None else max(0.0, t - self.t_prev)
        self.t_prev = t
        ev = []
        if self.phase == "done":
            return StepOut(PusherCommand(self.hold.copy(), np.zeros(3), np.zeros(3), "hold"), events=ev)
        if self.phase == "goal":
            if not self._new_goal(state, ev):
                return StepOut(self._hold_cmd(), events=ev)
            dt = 0.0                               # the attempt clock starts now
        if self.phase == "retract":
            return self._retract(state, ev)
        a = self.att
        a["clock"] += dt
        a["t_settle" if self.phase == "settle" else "t_push"] += dt
        end = self._track(state)                   # success / timeout on the TRUE pose
        if end:
            return self._end_attempt(state, end, ev)
        if self.phase == "exec":
            tau = t - self.t_exec0
            T = float(self.plan.t_rel[self.cfg.K])
            if tau < T - 1e-9:
                p, v, f = _seg_cmd(self.plan, tau, self.cfg.K)
                self.hold = np.asarray(self.plan.p[self.cfg.K], float).copy()
                self._series(state, "exec")
                return StepOut(PusherCommand(p, v, f, self.plan.mode), events=ev)
            self._close_cycle(state)
            self._start_settle(t)
        # settle (stop + settle): hold the last set-point
        self._series(state, "settle")
        vo, vid, vp = self._speeds(state)
        st = t - self.t_settle0
        if (vo < self.cfg.settle_v_obj and vp < self.cfg.settle_v_pusher) or st >= self.cfg.settle_max - 1e-9:
            return self._request(state, st, st >= self.cfg.settle_max - 1e-9 and not (
                vo < self.cfg.settle_v_obj and vp < self.cfg.settle_v_pusher), vo, vid, vp, ev)
        return StepOut(PusherCommand(self.hold.copy(), np.zeros(3), np.zeros(3), "hold"), events=ev)

    # ------------------------------------------------------------------ attempt start / end
    def _hold_cmd(self):
        return PusherCommand(self.hold.copy(), np.zeros(3), np.zeros(3), "hold")

    def _obs(self, state):
        return np.asarray(state.poses if state.obs_poses is None else state.obs_poses, float)

    def _new_goal(self, state: SimState, ev: list) -> bool:
        c = self.cfg
        r = None if (c.max_goals and self.n_att >= c.max_goals) else self.goals.next_goal(self.kinds, self._obs(state))
        if r is None:
            self.phase, self._done = "done", True
            ev.append(dict(event="episode_done", scene_id=self.scene_id, n_attempts=self.n_att))
            return False
        k, g = int(r[0]), np.asarray(r[1], float).reshape(3)
        P0 = np.asarray(state.poses, float).copy()
        kind = self.kinds[k]
        sym = ER.yaw_symmetry(kind)
        s = P0[k]
        d = g[:2] - s[:2]
        cs, sn = math.cos(s[2]), math.sin(s[2])
        a = dict(id=f"{self.scene_id}_a{self.n_att}", idx=self.n_att, k=k, kind=kind, goal=g, P0=P0, sym=sym,
                 clock=0.0, t_push=0.0, t_settle=0.0, t_solve=0.0, n_cycles=0, n_cap=0, status=None, clock_end=math.nan,
                 min_pos=math.inf, t_min_pos=math.nan, min_yaw=math.inf, t_min_yaw=math.nan,
                 min_margin=math.inf, t_min_margin=math.nan, first={n: math.nan for n, _, _ in TOL_LEVELS},
                 disp=np.zeros(len(self.kinds)), min_nn=math.inf, next_ts=0.0, last_err=(math.nan, math.nan),
                 solve_wall=[], phantom=[], travel=[],
                 desc=dict(goal_dist=1e3 * float(np.linalg.norm(d)), goal_rot=ER.yaw_error(s[2], g[2], sym),
                           nn_dist_start=1e3 * ER.nearest_neighbour(k, self.kinds, P0),
                           nn_dist_goal=1e3 * ER.nearest_neighbour(k, self.kinds, P0, g),
                           n_nb_30mm_goal=int(sum(ER.body_distance(kind, g, self.kinds[j], P0[j]) <= ER.NEAR
                                                  for j in range(len(self.kinds)) if j != k)),
                           push_dir_obj=float(math.atan2(-sn * d[0] + cs * d[1], cs * d[0] + sn * d[1]))
                           if np.linalg.norm(d) > 1e-9 else math.nan))
        a["grasp_goal"] = self.grasp.check(k, self.kinds, P0, pose_k=g) if self.grasp else None
        self.att, self.n_att, self.ncyc = a, self.n_att + 1, 0
        ev.append(dict(event="goal_set", attempt_id=a["id"], target=k, goal=g.tolist()))
        self._start_settle(float(state.t))
        return True

    def _track(self, state: SimState):
        a, c = self.att, self.cfg
        P = np.asarray(state.poses, float)
        ep, ey = ER.pose_error(P[a["k"]], a["goal"], a["sym"])
        a["last_err"] = (ep, ey)
        t = a["clock"]
        if ep < a["min_pos"]:
            a["min_pos"], a["t_min_pos"] = ep, t
        if ey < a["min_yaw"]:
            a["min_yaw"], a["t_min_yaw"] = ey, t
        m = max(ep / c.pos_tol, ey / c.yaw_tol)
        if m < a["min_margin"]:
            a["min_margin"], a["t_min_margin"] = m, t
        for n, pt, yt in TOL_LEVELS:
            if math.isnan(a["first"][n]) and ep <= pt and ey <= yt:
                a["first"][n] = t
        a["disp"] = np.maximum(a["disp"], np.linalg.norm(P[:, :2] - a["P0"][:, :2], axis=1))
        if ep <= c.pos_tol and ey <= c.yaw_tol:
            return "success"
        if t >= c.t_limit:
            return "timeout"
        return None

    def _end_attempt(self, state: SimState, end: str, ev: list) -> StepOut:
        a = self.att
        if self.phase == "exec":                   # interrupted segment: logged, no predicted-vs-actual
            self.cyc["K_done"] = False
            self.logs["cycles"].append(self.cyc)
        a["status"], a["clock_end"] = end, a["clock"]
        self.phase, self.t_ret0 = "retract", float(state.t)
        self.p_ret0 = np.asarray(state.pusher, float).copy()
        self.hold = self.p_ret0.copy()
        ev.append(dict(event="attempt_end", attempt_id=a["id"], status=end, clock=a["clock"]))
        return self._retract(state, ev)

    def _retract(self, state: SimState, ev: list) -> StepOut:
        c, t = self.cfg, float(state.t)
        tau = t - self.t_ret0
        if tau < c.retract_time:
            z0 = self.p_ret0[2]
            vz = (max(c.retract_z, z0) - z0) / c.retract_time
            p = self.p_ret0 + np.array([0.0, 0.0, vz * tau])
            self.hold = self.p_ret0 + np.array([0.0, 0.0, vz * c.retract_time])
            self._series(state, "retract")
            return StepOut(PusherCommand(p, np.array([0.0, 0.0, vz]), np.zeros(3), "retract"), events=ev)
        if tau < c.retract_time + c.retract_settle:
            self._series(state, "retract")
            return StepOut(self._hold_cmd(), events=ev)
        self._finish(state)
        self.phase = "goal"
        return StepOut(self._hold_cmd(), events=ev)

    def _finish(self, state: SimState):
        a, c = self.att, self.cfg
        k, kind = a["k"], a["kind"]
        F = np.asarray(state.poses, float)
        O = self._obs(state)
        ep, ey = ER.pose_error(F[k], a["goal"], a["sym"])
        oep, oey = ER.pose_error(O[k], a["goal"], a["sym"])
        ey_pi = ER.yaw_error(F[k][2], a["goal"][2], math.pi)
        gf = self.grasp.check(k, self.kinds, F) if self.grasp else None
        gg = a["grasp_goal"]
        others = [j for j in range(len(self.kinds)) if j != k]
        jd = max(others, key=lambda j: a["disp"][j]) if others else None
        sw = _stats(a["solve_wall"])
        ph = [p for p in a["phantom"] if p is not None]
        tr = [v for v in a["travel"] if v is not None]
        row = dict(**self.meta, scene_id=self.scene_id, attempt_id=a["id"], attempt_idx=a["idx"], target_id=k,
                   kind=ER.object_name(kind), yaw_symmetry=a["sym"], first_goal=a["idx"] == 0,
                   goal_x=1e3 * a["goal"][0], goal_y=1e3 * a["goal"][1], goal_yaw=float(a["goal"][2]),
                   start_x=1e3 * a["P0"][k][0], start_y=1e3 * a["P0"][k][1], start_yaw=float(a["P0"][k][2]),
                   success=a["status"] == "success", end_reason=a["status"], clock_end=a["clock_end"],
                   t_push=a["t_push"], t_settle=a["t_settle"], t_solve=a["t_solve"],
                   n_cycles=a["n_cycles"], n_settle_cap_hit=a["n_cap"],
                   solve_wall_s_total=1e-3 * float(np.nansum(a["solve_wall"])) if a["solve_wall"] else 0.0,
                   pos_err_final=1e3 * ep, yaw_err_final=ey, yaw_err_mod_pi_final=ey_pi,
                   obs_pos_err_final=1e3 * oep, obs_yaw_err_final=oey,
                   pos_err_min=1e3 * a["min_pos"], t_pos_err_min=a["t_min_pos"],
                   yaw_err_min=a["min_yaw"], t_yaw_err_min=a["t_min_yaw"],
                   margin_min=a["min_margin"], t_margin_min=a["t_min_margin"],
                   pos_margin_final=ep / c.pos_tol, yaw_margin_final=ey / c.yaw_tol,
                   pos_margin_min=a["min_pos"] / c.pos_tol, yaw_margin_min=a["min_yaw"] / c.yaw_tol,
                   **{f"t_first_{n}": a["first"][n] for n, _, _ in TOL_LEVELS},
                   hand_graspable=None if gf is None else gf["graspable"],
                   planner_graspable=bool(self.goals.planner_graspable(k, self.kinds, F)),
                   goal_pose_graspable=None if gg is None else gg["graspable"],
                   graspable_na=None if gf is None else gf["graspable"] is None,
                   **self._grasp_cols("final", gf), **self._grasp_cols("goal", gg),
                   max_other_disp=1e3 * float(a["disp"][jd]) if jd is not None else 0.0, max_other_disp_id=jd,
                   min_nn_dist=1e3 * a["min_nn"], **a["desc"],
                   final_poses=[[j, ER.object_name(self.kinds[j]), *map(float, F[j])] for j in range(len(F))],
                   final_obs_poses=[[j, ER.object_name(self.kinds[j]), *map(float, O[j])] for j in range(len(O))],
                   artifact_travel_mean=float(np.mean(tr)) if tr else math.nan,
                   phantom_share=float(np.mean(ph)) if ph else math.nan,
                   solve_wall_ms_p50=sw[0], solve_wall_ms_p90=float(np.nanpercentile(a["solve_wall"], 90))
                   if a["solve_wall"] else math.nan, solve_wall_ms_max=sw[2],
                   K=c.K, settle_v_obj=c.settle_v_obj, settle_v_pusher=c.settle_v_pusher, settle_max=c.settle_max,
                   pos_tol=c.pos_tol, yaw_tol=c.yaw_tol, t_limit=c.t_limit)
        self.logs["attempts"].append(row)

    @staticmethod
    def _grasp_cols(tag, g):
        if g is None:
            return {f"grasp_{tag}": None, f"grasp_{tag}_best_clearance": None, f"grasp_{tag}_closest_id": None,
                    f"table_contact_{tag}": None}
        cands = g.get("candidates", [])
        best = max(cands, key=lambda q: q["clearance_mm"]) if cands else None
        return {f"grasp_{tag}": [dict(cand=i, grasp_yaw=math.radians(q["yaw_deg"]), clearance=q["clearance_mm"],
                                      closest_id=q["closest"], table_clearance=q["table_clearance_mm"])
                                 for i, q in enumerate(cands)],
                f"grasp_{tag}_best_clearance": None if best is None else best["clearance_mm"],
                f"grasp_{tag}_closest_id": None if best is None else best["closest"],
                f"table_contact_{tag}": bool(g.get("table_contact", False))}

    # ------------------------------------------------------------------ cycles
    def _start_settle(self, t: float):
        self.phase, self.t_settle0 = "settle", t

    def _speeds(self, state: SimState):
        c, a = self.cfg, self.att
        P, V = np.asarray(state.poses, float), np.asarray(state.vel, float)
        ref = [np.asarray(state.pusher, float)[:2], P[a["k"]][:2]]
        near = [j for j in range(len(P)) if min(np.linalg.norm(P[j, :2] - r) for r in ref) <= c.settle_radius]
        near = near or [a["k"]]
        sp = np.linalg.norm(V[near, :2], axis=1)
        if math.isfinite(c.settle_w_obj):          # optional: an object turning faster counts as moving
            sp = np.where(np.abs(V[near, 2]) > c.settle_w_obj, np.inf, sp)
        i = int(np.argmax(sp))
        return float(sp[i]), near[i], float(np.linalg.norm(np.asarray(state.pusher_vel, float)))

    def _request(self, state, st, cap_hit, vo, vid, vp, ev) -> StepOut:
        a, c = self.att, self.cfg
        lat = float(self.rng.choice(self.lat)) if self.lat.size else 0.0
        P, O = np.asarray(state.poses, float), self._obs(state)
        k = a["k"]
        ep, ey = ER.pose_error(P[k], a["goal"], a["sym"])
        cy = dict(**self.meta, scene_id=self.scene_id, attempt_id=a["id"], cycle=self.ncyc, clock_start=a["clock"],
                  sim_t_plan=float(state.t), plan_mode=None, K=c.K, K_done=True,
                  settle_time=st, settle_cap_hit=bool(cap_hit), v_obj_max=1e3 * vo, v_obj_max_id=vid,
                  v_pusher=1e3 * vp, true_x=1e3 * P[k][0], true_y=1e3 * P[k][1], true_yaw=float(P[k][2]),
                  obs_x=1e3 * O[k][0], obs_y=1e3 * O[k][1], obs_yaw=float(O[k][2]),
                  pusher_x=1e3 * float(state.pusher[0]), pusher_y=1e3 * float(state.pusher[1]),
                  pusher_z=1e3 * float(state.pusher[2]), pos_err=1e3 * ep, yaw_err=ey,
                  latency_drawn=lat, solve_wall_ms=math.nan)
        self.logs["settle"].append(dict(attempt_id=a["id"], cycle=self.ncyc, kind_fastest=ER.object_name(self.kinds[vid]),
                                        id_fastest=vid, settle_time=st, settle_cap_hit=bool(cap_hit), v_obj_max=1e3 * vo,
                                        v_pusher=1e3 * vp))
        a["n_cycles"] += 1
        a["n_cap"] += int(bool(cap_hit))
        a["clock"] += lat
        a["t_solve"] += lat
        self.cyc = cy
        if a["clock"] >= c.t_limit:                # the drawn latency ran out the 90 s: no plan
            self.logs["cycles"].append(cy)
            return self._end_attempt(state, "timeout", ev)
        self.req = PlanRequest(a["id"], self.ncyc, k, a["goal"].copy(), state, new_goal=self.ncyc == 0, latency_drawn=lat)
        self.ncyc += 1
        self.phase = "plan"
        return StepOut(None, freeze=True, plan_request=self.req, events=ev)

    def _close_cycle(self, state: SimState):
        cy, k = self.cyc, self.att["k"]
        P = np.asarray(state.poses, float)
        pu = np.asarray(state.pusher, float)
        cy.update(act_pusher_x=1e3 * pu[0], act_pusher_y=1e3 * pu[1], act_pusher_z=1e3 * pu[2],
                  act_obj_x=1e3 * P[k][0], act_obj_y=1e3 * P[k][1], act_obj_yaw=float(P[k][2]))
        if "pred_pusher_x" in cy:
            cy["err_pusher"] = float(np.linalg.norm([cy["pred_pusher_x"] - cy["act_pusher_x"],
                                                     cy["pred_pusher_y"] - cy["act_pusher_y"],
                                                     cy["pred_pusher_z"] - cy["act_pusher_z"]]))
        if "pred_obj_x" in cy:
            cy["err_obj_pos"] = float(math.hypot(cy["pred_obj_x"] - cy["act_obj_x"], cy["pred_obj_y"] - cy["act_obj_y"]))
            cy["err_obj_yaw"] = ER.yaw_error(cy["act_obj_yaw"], cy["pred_obj_yaw"])
            if cy["phantom"] is None:
                # phantom plan (scripts/metrics/artifact_table.py, paper): planned target travel toward the goal > 2 mm
                # while the actual travel toward the goal < 1 mm, both over the K executed knot intervals
                g, s0 = self.att["goal"][:2], np.array([cy["true_x"], cy["true_y"]]) * 1e-3
                u = g - s0
                n = float(np.linalg.norm(u))
                if n > 1e-9:
                    u = u / n
                    plan_g = 1e3 * float(np.dot(np.array([cy["pred_obj_x"], cy["pred_obj_y"]]) * 1e-3 - self._pred_obj0[:2], u))
                    act_g = 1e3 * float(np.dot(P[k][:2] - s0, u))
                    cy.update(plan_g=plan_g, act_g=act_g, phantom=bool(plan_g > 2.0 and act_g < 1.0))
        self.logs["cycles"].append(cy)

    @staticmethod
    def _solve_cols(s: dict) -> dict:
        out = {}
        for key, v in s.items():
            if key in ("eval_workers", "cpu_model", "node", "cpu_load1"):
                out[key] = v
            elif key != "wall_ms":
                out[f"solve.{key}"] = v
        p50, _, mx = _stats(s.get("sample_wall_ms"))
        out.update({"solve.sample_wall_ms_p50": p50, "solve.sample_wall_ms_max": mx})
        _, mean, mx = _stats(s.get("osqp_iters"))
        out.update({"solve.osqp_iters_mean": mean, "solve.osqp_iters_max": mx})
        return out

    def _series(self, state: SimState, phase: str):
        a, c = self.att, self.cfg
        t = a["clock"] if phase != "retract" else a["clock_end"] + (float(state.t) - self.t_ret0)
        if t < a["next_ts"]:
            return
        a["next_ts"] = max(a["next_ts"] + 1.0 / c.series_rate, t - 1e-9)
        k = a["k"]
        P, O = np.asarray(state.poses, float), self._obs(state)
        ep, ey = ER.pose_error(P[k], a["goal"], a["sym"])
        oep, oey = ER.pose_error(O[k], a["goal"], a["sym"])
        if phase != "retract":
            a["min_nn"] = min(a["min_nn"], ER.nearest_neighbour(k, self.kinds, P))
        pu = np.asarray(state.pusher, float)
        gap = ER.pusher_gap(a["kind"], P[k], pu[:2], c.ee_radius)
        contact = state.contact if state.contact is not None else bool(gap <= c.contact_gap)
        self.logs["series"].append(dict(
            attempt_id=a["id"], clock=round(t, 4), sim_t=float(state.t), phase=phase, pos_err=1e3 * ep, yaw_err=ey,
            obs_pos_err=1e3 * oep, obs_yaw_err=oey, gap=1e3 * gap, contact=contact, obj_x=1e3 * P[k][0],
            obj_y=1e3 * P[k][1], obj_yaw=float(P[k][2]), pusher_x=1e3 * pu[0], pusher_y=1e3 * pu[1],
            pusher_z=1e3 * pu[2], v_obj=1e3 * float(np.linalg.norm(np.asarray(state.vel, float)[k, :2])),
            v_pusher=1e3 * float(np.linalg.norm(np.asarray(state.pusher_vel, float)))))


# ---------------------------------------------------------------------------------------------------------- log schema
# Flat column names (the writer flattens nested dicts with "."; lists stay JSON in CSV / list columns in Parquet).
# Units: lengths mm, angles rad, times s (episode clock unless "sim_t"), speeds mm/s.
# TRUE = simulator ground truth (success, graspability, errors); OBS = what the planner saw (noise model applied).
ATTEMPT_FIELDS = (
    # identity
    "run", "config", "scene_id", "seed", "attempt_id", "attempt_idx", "target_id", "kind", "yaw_symmetry",
    "first_goal",                                         # attempt_idx == 0 (paired across configs)
    # goal / start (TRUE)
    "goal_x", "goal_y", "goal_yaw", "start_x", "start_y", "start_yaw",
    # outcome
    "success", "end_reason",                              # "success" | "timeout"
    "clock_end", "t_push", "t_settle", "t_solve",         # clock split: executing / stopping+settling / drawn latency
    "n_cycles", "n_settle_cap_hit", "solve_wall_s_total",  # wall time: logged only
    # errors at the end (TRUE, and OBS for reference)
    "pos_err_final", "yaw_err_final", "yaw_err_mod_pi_final", "obs_pos_err_final", "obs_yaw_err_final",
    # minima over the attempt (TRUE) and when
    "pos_err_min", "t_pos_err_min", "yaw_err_min", "t_yaw_err_min",
    "margin_min", "t_margin_min",                         # min over t of max(pos/5 mm, yaw/0.1 rad)
    # normalized margins
    "pos_margin_final", "yaw_margin_final", "pos_margin_min", "yaw_margin_min",
    # first time each tolerance level held (NaN if never)
    "t_first_5mm_0.1rad", "t_first_5mm", "t_first_5mm_0.2rad", "t_first_10mm_0.2rad",
    # labels (TRUE poses)
    "hand_graspable", "planner_graspable", "goal_pose_graspable", "graspable_na",
    # grasp detail at the final pose and at the goal pose: per candidate {cand, grasp_yaw, clearance, closest_id,
    # table_clearance} (clearance > 0 free distance, < 0 penetration depth)
    "grasp_final", "grasp_final_best_clearance", "grasp_final_closest_id", "table_contact_final",
    "grasp_goal", "grasp_goal_best_clearance", "grasp_goal_closest_id", "table_contact_goal",
    # neighbours during the attempt
    "max_other_disp", "max_other_disp_id", "min_nn_dist",
    # task descriptors
    "goal_dist", "goal_rot", "nn_dist_start", "nn_dist_goal", "n_nb_30mm_goal", "push_dir_obj",
    # all objects at the end: [[id, kind, x, y, yaw], ...] TRUE and OBS
    "final_poses", "final_obs_poses",
    # per-attempt aggregates of the cycle log
    "artifact_travel_mean", "phantom_share", "solve_wall_ms_p50", "solve_wall_ms_p90", "solve_wall_ms_max",
    "K", "settle_v_obj", "settle_v_pusher", "settle_max", "pos_tol", "yaw_tol", "t_limit",
)
CYCLE_FIELDS = (
    "run", "config", "scene_id", "attempt_id", "cycle", "clock_start", "sim_t_plan", "plan_mode", "K",
    "K_done",                                             # False: the attempt ended inside the segment
    # stop + settle before this plan
    "settle_time", "settle_cap_hit", "v_obj_max", "v_obj_max_id", "v_pusher",   # residual speeds at the planning moment
    # state the plan starts from: target TRUE / OBS, pusher
    "true_x", "true_y", "true_yaw", "obs_x", "obs_y", "obs_yaw", "pusher_x", "pusher_y", "pusher_z",
    "pos_err", "yaw_err",                                 # TRUE, at the planning moment
    # clock / timing
    "latency_drawn", "solve_wall_ms",
    # solve breakdown (Plan.solve)
    "solve.n_samples", "solve.sample_wall_ms",            # list, one per sample solve
    "solve.sample_wall_ms_p50", "solve.sample_wall_ms_max",
    "solve.admm_rounds", "solve.osqp_iters",              # list per QP of the chosen solve
    "solve.osqp_iters_mean", "solve.osqp_iters_max",
    "solve.final_qp_ms", "solve.sample_rank_ms", "solve.warm_start",
    # hardware
    "eval_workers", "cpu_model", "node", "cpu_load1",
    # predicted vs actual after K knots (pusher and target object)
    "pred_pusher_x", "pred_pusher_y", "pred_pusher_z", "act_pusher_x", "act_pusher_y", "act_pusher_z", "err_pusher",
    "pred_obj_x", "pred_obj_y", "pred_obj_yaw", "act_obj_x", "act_obj_y", "act_obj_yaw", "err_obj_pos", "err_obj_yaw",
    # plan quality
    "phantom", "artifact_travel",
)
SERIES_FIELDS = (
    "attempt_id", "clock", "sim_t", "phase",              # phase: stop | settle | exec | retract
    "pos_err", "yaw_err", "obs_pos_err", "obs_yaw_err",
    "gap", "contact",                                     # pusher-object gap (footprint) / sim contact flag
    "obj_x", "obj_y", "obj_yaw", "pusher_x", "pusher_y", "pusher_z", "v_obj", "v_pusher",
)
SETTLE_FIELDS = ("attempt_id", "cycle", "kind_fastest", "id_fastest", "settle_time", "settle_cap_hit", "v_obj_max",
                 "v_pusher")  # per-object settle report
