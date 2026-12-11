"""S1 episode logic: ONE sim-agnostic module (2026-12-10; v2 with the vec session's interface points).

Used unchanged by the Isaac pipeline (scripts/isaac/push_c3plus.py --stop-and-go), the vectorized Isaac Lab envs (branch
vec-env) and, as a switchable mode, the real-robot runner. No ROS, no file protocol, no module-level state, no wall
clock: the caller owns the simulator, the impedance controller, the planner (ci_mpc_planner/s1_planner.py: C3Planner,
PlanPushGoalSetter) and the output files. step() is light (no planner, no goal search, no collision query).

One `Episode` per environment = one scene, sequential decluttering:
  GoalRequest -> set_goal -> [first goal: PRE-ROLL to cfg.start] -> attempt [SETTLE -> PlanRequest -> set_plan ->
  EXECUTE K knot intervals]* -> success / timeout -> RETRACT + final settle -> next GoalRequest ... -> done.

Request / answer + freeze (STATE GUARANTEE): a step() that returns freeze=True has issued a GoalRequest or PlanRequest.
From then until the answer (set_goal / set_plan) the caller must not advance physics; ep.frozen is True and step()
raises. The answer returns the StepOut for that SAME frozen state (for set_plan: the set-point of knot 0, u_0 first);
the caller then steps physics with it and calls step() with the next state. Results therefore cannot depend on how
long the answer took (planner wall time) or on the hardware.

Stop-and-go (the first knot of every plan is applied to exactly the state it was planned from):
  SETTLE   hold at the last set-point (zero velocity / force feed-forward, integral off: the impedance controller brakes
           the pusher); sim time runs. Ends when every object within settle_radius of the pusher or the target moves
           < settle_v_obj AND the pusher < settle_v_pusher, at the latest after settle_max (logged).
  PLAN     PlanRequest: the planner gets the OBSERVED target (Gaussian pos / yaw noise drawn here, seeded, once per plan:
           the world is at rest, so observation latency / rate do not matter) + the clutter snapshot; latency
           compensation OFF (planner time = sim time + the drawn latencies, never wall time).
  EXECUTE  K knot intervals from knot 0: position linear between knots, velocity = the segment slope, plan force = the
           segment's start knot.
Episode clock of an attempt = sim time in SETTLE + EXECUTE + seeded draws from the robot's plan-latency samples (one
per plan). Pre-roll and retract are not counted. Success = TRUE target pose within pos_tol AND |yaw err| <= yaw_tol
(symmetry: grasp_areas.yaml; pin none), checked on every step; timeout: clock >= t_limit.
Command shaping (as the runner did per publish, now per control tick of cfg.control_dt): set-point height rate limit,
hand yaw = the face toward the next contact (repositioning target), turned only above z_push + yaw_air, rate-limited;
integral on only in free space (pre-roll / retract); optional force feed-forward from the plan.
Frames: object pos / quat world; pusher (and every PusherCommand position / plan knot) in the PLANNER frame = world
x, y and z above the table top (cfg.table_z). Planar yaw of a body = heading of its x axis projected on the table plane
(y axis - 90 deg when the x axis is vertical): defined for tilted / rolling objects too.
Logs (drain_logs): flat rows (scalars and JSON strings only), schemas at the bottom. Hand-check labels (coal) and the
planner's 2-D graspable rule are added afterwards from the logged poses (s1_planner.label_attempts): same poses ->
same labels, wherever they are computed.
Determinism: all draws come from np.random.Generator(cfg.seed) (latency) and (cfg.seed + 1000) (observation noise).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np

from ci_mpc_planner import episode_rules as ER


# ---------------------------------------------------------------------------------------------------------- config
@dataclass(frozen=True)
class EpisodeConfig:
    pos_tol: float = 0.005                     # [m] goal success
    yaw_tol: float = 0.1                       # [rad]
    t_limit: float = 90.0                      # [s] episode clock per attempt
    K: int = 4                                 # knot intervals executed per cycle (same for all H1 configs)
    knot_dt: float = 0.075                     # [s] C3+ knot spacing (lcs.py dt); run-config record only
    control_dt: float = 1.0 / 60.0             # [s] the caller's control tick (rate limits are per tick)
    settle_v_obj: float = 0.001                # [m/s] objects within settle_radius of the pusher or the target
    settle_w_obj: float = math.inf             # [rad/s] optional angular-speed criterion (default off)
    settle_v_pusher: float = 0.002             # [m/s]
    settle_max: float = 0.5                    # [s]
    settle_radius: float = 0.10                # [m] "within reach"
    table_z: float = 0.2                       # [m] table top (world z)
    z_push: float = 0.008                      # [m] push height above the table (planner frame)
    start: tuple = (0.38, 0.0, 0.03)           # [m] pre-roll target (planner frame)
    preroll_time: float = 4.0                  # [s] min-jerk move to start (first goal only)
    preroll_settle: float = 1.0                # [s]
    retract_z: float = 0.10                    # [m] pusher height after the retract (planner frame)
    retract_time: float = 1.5                  # [s]
    retract_settle: float = 1.0                # [s] before the final poses
    yaw_air: float = 0.03                      # [m] turn the hand only above z_push + yaw_air
    max_speed_z: float = 0.0                   # [m/s] set-point height rate limit (0 = off)
    max_rot_speed: float = 0.0                 # [rad/s] hand-yaw rate limit (0 = off)
    ff_force: bool = False                     # send the plan's xy force as feed-forward in contact (C3 mode)
    ff_max: float = 5.0                        # [N] |F_xy| clip
    obs_pos_std: float = 0.0                   # [m] planner's view of the target: Gaussian xy noise, per plan
    obs_yaw_std: float = 0.0                   # [rad]
    clutter_snapshot: bool = True              # planner clutter = the poses at goal set, at rest (--multi-static)
    series_rate: float = 10.0                  # [Hz] per-attempt time series
    ee_radius: float = 0.0031                  # [m] pusher rod radius (gap in the series)
    contact_gap: float = 0.001                 # [m] series contact flag when the sim gives none
    latency_samples: tuple = ()                # robot plan latencies [s]; empty = 0
    seed: int = 0
    max_goals: int = 0                         # 0 = until the goal setter returns None
    # first contact and hand yaw (user 2026-12-10: default = the real-robot runner; the old sim rules selectable)
    first_contact: str = "runner"              # "runner": ApproachRequest -> start point (pin_approach.start_point) +
                                               # up / over / down moves before C3+ (push_c3plus_real --first-contact
                                               # runner, --flat-push on); "c3plus": C3+ repositions to its own contact
    hand_yaw_rule: str = "cost"                # "cost": the yaw answered with the ApproachRequest (hand_yaw.YawChooser),
                                               # held during the push; "face": face toward the next contact (old sim rule)
    approach_start_z: float = 0.03             # [m] runner approach: start height above the table (pins)
    approach_speed: float = 0.06               # [m/s] move_to speed (push_c3plus_real --move-speed)
    approach_descent_speed: float = 0.03       # [m/s] flat-push descent
    approach_settle: float = 0.8               # [s] move_to settle after each move


TOL_LEVELS = (("5mm_0.1rad", 0.005, 0.1), ("5mm", 0.005, math.inf), ("5mm_0.2rad", 0.005, 0.2),
              ("10mm_0.2rad", 0.010, 0.2))


# ---------------------------------------------------------------------------------------------------------- geometry
def quat_to_R(q):
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def planar_yaw(q) -> float:
    """heading of the body x axis projected on the table plane; y axis - pi/2 if the x axis is (near) vertical."""
    R = quat_to_R(q)
    if math.hypot(R[0, 0], R[1, 0]) > 1e-6:
        return math.atan2(R[1, 0], R[0, 0])
    return math.atan2(R[1, 1], R[0, 1]) - math.pi / 2


def tilt(q) -> float:
    """angle of the body z axis from the world vertical [rad] (tipping / rolling)."""
    return float(math.acos(max(-1.0, min(1.0, quat_to_R(q)[2, 2]))))


def quat_yaw(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def face_yaw(kind: str, obj_pose, target_xy, psi0: float) -> float:
    """hand yaw whose pad normal is the normal of the object face nearest to target_xy (footprint rectangles of the
    kind, body-frame axis-aligned); of the two (180 deg apart) the one closest to psi0 (runner rule since 2026-11)."""
    c, s = math.cos(obj_pose[2]), math.sin(obj_pose[2])
    d = np.array([[c, s], [-s, c]]) @ (np.asarray(target_xy, float)[:2] - np.asarray(obj_pose[:2], float))
    best = None
    for cx, cy, hx, hy in ER.rects(kind):
        o = np.abs(d - [cx, cy]) - [hx, hy]
        dist = float(np.linalg.norm(np.maximum(o, 0.0))) if (o > 0).any() else float(o.max())
        if best is None or dist < best[0]:
            best = (dist, 0 if o[0] >= o[1] else 1)
    ang = obj_pose[2] + (0.0 if best[1] == 0 else math.pi / 2)
    return min((ang, ang + math.pi), key=lambda a: abs(float(ER.wrap(a - psi0))))


def _js(v):
    """JSON string of a list / array (flat rows)."""
    return json.dumps(np.asarray(v).tolist() if isinstance(v, np.ndarray) else v, default=float)


# ---------------------------------------------------------------------------------------------------------- I/O
@dataclass
class SimState:
    """TRUE state at one control step. Object rows = ids (row 0 .. n-1, fixed for the episode)."""
    t: float                                   # sim time [s]
    pos: np.ndarray                            # (n, 3) world positions (body origin)
    quat: np.ndarray                           # (n, 4) w, x, y, z
    lin_vel: np.ndarray                        # (n, 3) world, body origin
    ang_vel: np.ndarray                        # (n, 3) world
    pusher: np.ndarray                         # (3,) pusher tip, planner frame (z above the table)
    pusher_vel: np.ndarray                     # (3,)
    hand_yaw: float = 0.0                      # measured hand yaw [rad] (start of the hand-yaw logic)
    q: np.ndarray | None = None                # (7,) arm joint positions (hand-yaw cost: IK from the current q)
    contact: bool | None = None                # pusher-object contact flag from the sim (series only)

    @property
    def poses(self) -> np.ndarray:
        """(n, 3) planar x, y, yaw."""
        return np.array([[p[0], p[1], planar_yaw(q)] for p, q in zip(self.pos, self.quat)])

    @property
    def vel(self) -> np.ndarray:
        """(n, 3) planar vx, vy, wz."""
        return np.c_[np.asarray(self.lin_vel)[:, :2], np.asarray(self.ang_vel)[:, 2]]


@dataclass
class PusherCommand:
    """Set-point for the caller's impedance controller (pusher tip, planner frame)."""
    p: np.ndarray                              # (3,) position
    v: np.ndarray                              # (3,) velocity feed-forward
    yaw: float                                 # hand yaw [rad] (rotation about world z of the pushing hand)
    ff: np.ndarray                             # (3,) force feed-forward to send (zeros unless cfg.ff_force in contact)
    integral: bool                             # controller integral term on (free space only)
    mode: str                                  # "hold" | "preroll" | "c3" | "repos" | "approach" | "retract"
    f_plan: np.ndarray = field(default_factory=lambda: np.zeros(3))   # the plan's force at this knot (log)


@dataclass
class GoalRequest:
    """Choose the next object + goal (high-level planner) from this state, then call Episode.set_goal()."""
    attempt_idx: int
    state: SimState


@dataclass
class ApproachRequest:
    """first_contact "runner": answer with Episode.set_approach(start_xy, hand_yaw) (s1_planner.RobotApproach:
    pin_approach.start_point + the hand-yaw cost). Physics frozen until then."""
    attempt_id: str
    target: int
    goal: np.ndarray
    state: SimState


@dataclass
class PlanRequest:
    """Plan from this snapshot (physics frozen), then call Episode.set_plan(). s1_planner.planner_state() turns it into
    the C3+ state; the planner must not see anything else of the world."""
    attempt_id: str
    cycle: int
    target: int                                # object id being pushed
    goal: np.ndarray                           # (3,) x, y, yaw
    state: SimState                            # TRUE frozen state
    obs_pos: np.ndarray                        # (3,) observed target position (world)
    obs_quat: np.ndarray                       # (4,) observed target orientation
    clutter: list                              # [(id, pos (3,), quat (4,), lin_vel (3,), ang_vel (3,))] other objects
    t_planner: float                           # planner clock = sim time + drawn latencies (no wall time)
    t_exec: float                              # executed pushing time of this attempt so far [s] (progress window)
    new_goal: bool                             # first cycle of this attempt
    latency_drawn: float                       # [s] added to the episode clock for this plan


@dataclass
class Plan:
    """Planner output, knot times relative to the planning moment (t_rel[0] = 0)."""
    t_rel: np.ndarray                          # (N,) N >= K + 1
    p: np.ndarray                              # (N, 3) pusher positions (planner frame)
    f: np.ndarray                              # (N, 3) planned force per knot
    mode: str                                  # "c3" | "repos" | "approach"
    pred_pusher: np.ndarray | None = None      # (N, 3) planner-predicted pusher positions
    pred_obj: np.ndarray | None = None         # (N, 3) planner-predicted target pose (x, y, yaw); c3 plans only
    repos_target: np.ndarray | None = None     # (3,) repositioning target (hand-yaw logic)
    artifact_travel: float | None = None       # [m]
    phantom: bool | None = None                # None: computed here from the executed segment
    solve: dict = field(default_factory=dict)  # wall_ms, sample_wall_ms (list), n_samples, admm_rounds, osqp_iters
                                               # (list), final_qp_ms, sample_rank_ms, warm_start, eval_workers,
                                               # cpu_model, node, cpu_load1  (logged only)


@dataclass
class StepOut:
    command: PusherCommand | None              # None only while frozen
    freeze: bool = False                       # True: do not step physics until the request is answered
    plan_request: PlanRequest | None = None
    goal_request: GoalRequest | None = None
    approach_request: ApproachRequest | None = None
    events: list = field(default_factory=list) # dicts: goal_set / attempt_end / episode_done


# ---------------------------------------------------------------------------------------------------------- episode
def _seg_cmd(plan: Plan, tau: float, K: int):
    """set-point at tau in [0, t_rel[K]]: linear position, slope velocity, force of the segment start."""
    t = plan.t_rel
    i = int(min(max(np.searchsorted(t, tau, side="right") - 1, 0), K - 1))
    h = max(t[i + 1] - t[i], 1e-9)
    a = min(max((tau - t[i]) / h, 0.0), 1.0)
    return (1 - a) * plan.p[i] + a * plan.p[i + 1], (plan.p[i + 1] - plan.p[i]) / h, np.asarray(plan.f[i], float)


def _stats(v):
    v = [x for x in (v or []) if x is not None]
    if not v:
        return math.nan, math.nan, math.nan
    a = np.asarray(v, float)
    return float(np.median(a)), float(a.mean()), float(a.max())


class Episode:
    def __init__(self, cfg: EpisodeConfig, kinds, scene_id: str, meta: dict | None = None):
        """kinds: body kind per object id ("pin", "os_pa_T", ...). meta: identity columns (run, config, seed)."""
        self.cfg, self.kinds, self.scene_id = cfg, list(kinds), str(scene_id)
        self.meta = {"run": "", "config": "", "seed": cfg.seed, **(meta or {})}
        self.rng = np.random.default_rng(cfg.seed)
        self.rng_obs = np.random.default_rng(cfg.seed + 1000)
        self.lat = np.asarray(cfg.latency_samples, float)
        self.logs = {"attempts": [], "cycles": [], "series": [], "settle": []}
        self.phase, self._done, self._frozen = "idle", False, None
        self.n_att, self.att, self.plan, self.cyc = 0, None, None, None
        self.t_prev, self.lat_total, self.preroll_done = None, 0.0, False

    # ------------------------------------------------------------------ public
    def reset(self, state: SimState) -> None:
        self.phase, self._done, self._frozen, self.att, self.plan = "need_goal", False, None, None, None
        self.t_prev, self.lat_total, self.preroll_done = float(state.t), 0.0, False
        self.hold = np.asarray(state.pusher, float).copy()
        self.last_p = self.hold.copy()
        self.sp_z = None
        self.psi0 = self.psi = self.psi_cmd = float(state.hand_yaw)
        self.psi_pend = None

    @property
    def done(self) -> bool:
        return self._done

    @property
    def frozen(self) -> bool:
        return self._frozen is not None

    @property
    def clock(self) -> float:
        return self.att["clock"] if self.att else 0.0

    def drain_logs(self) -> dict[str, list[dict]]:
        out = self.logs
        self.logs = {k: [] for k in out}
        return out

    def step(self, state: SimState) -> StepOut:
        assert not self.frozen, "physics is frozen: answer the pending request (set_goal / set_plan) first"
        t = float(state.t)
        dt = 0.0 if self.t_prev is None else max(0.0, t - self.t_prev)
        self.t_prev = t
        self._tip_watch(state)
        return self._advance(state, dt)

    def _phase_label(self) -> str:
        """phase of the episode for tip events: approach_up / approach_over / approach_descent (runner moves), c3 / repos
        (executed plan mode), settle, retract, preroll, ..."""
        if self.phase == "approach" and getattr(self, "appr", None) is not None:
            return ("approach_up", "approach_over", "approach_descent")[min(self.appr["i"], 2)]
        if self.phase == "exec" and self.plan is not None:
            return str(self.plan.mode)
        return str(self.phase)

    def _tip_watch(self, state: SimState):
        """tip events (user 2026-12-11, per-phase tipping): the first time in an attempt a body's tilt exceeds 0.3 rad
        (the "tipped" threshold), with the phase it happened in; bodies already tipped when the attempt opened are
        skipped. Every physics step, all phases of the attempt (approach and retract included)."""
        a = self.att
        if a is None:
            return
        tw = a.setdefault("tip_watch", dict(done=set(j for j, q in enumerate(state.quat) if tilt(q) > 0.3), ev=[]))
        for j, q in enumerate(state.quat):
            if j not in tw["done"]:
                tj = tilt(q)
                if tj > 0.3:
                    tw["done"].add(j)
                    tw["ev"].append(dict(body=j, target=bool(j == a["k"]), phase=self._phase_label(),
                                         t=round(float(state.t), 4), clock=round(float(a["clock"]), 4)))

    def set_goal(self, target: int | None, goal=None) -> StepOut:
        """answer to the GoalRequest: target id + goal (x, y, yaw), or None = scene finished."""
        assert self._frozen is not None and self._frozen[0] == "goal", "set_goal without a pending GoalRequest"
        state = self._frozen[1]
        self._frozen = None
        ev = []
        if target is None or (self.cfg.max_goals and self.n_att >= self.cfg.max_goals):
            self.phase, self._done = "done", True
            ev.append(dict(event="episode_done", scene_id=self.scene_id, n_attempts=self.n_att))
            return StepOut(self._cmd(self.hold, np.zeros(3), "hold", state), events=ev)
        self._open_attempt(state, int(target), np.asarray(goal, float).reshape(3), ev)
        if self.cfg.first_contact == "runner":
            self.phase = "need_approach"
        elif not self.preroll_done:
            self.phase, self.t_pre0, self.p_pre0 = "preroll", float(state.t), np.asarray(state.pusher, float).copy()
            P = state.poses
            self.psi = face_yaw(self.kinds[int(target)], P[int(target)], self.cfg.start, self.psi0)
        else:
            self._start_settle(float(state.t))
        out = self._advance(state, 0.0)
        out.events = ev + out.events
        return out

    def set_approach(self, start_xy, hand_yaw=None, info=None) -> StepOut:
        """answer to the ApproachRequest: runner start point (xy) and, with hand_yaw_rule "cost", the hand yaw. info:
        the start rule's record (pin_approach.start_point: rule, face_dist, head_faces), copied into the attempt row."""
        assert self._frozen is not None and self._frozen[0] == "approach", "set_approach without a pending ApproachRequest"
        state = self._frozen[1]
        self._frozen = None
        c, a = self.cfg, self.att
        if c.hand_yaw_rule == "cost":
            assert hand_yaw is not None, "hand_yaw_rule cost: set_approach needs the hand yaw"
            psi = float(hand_yaw)
        else:
            psi = face_yaw(a["kind_raw"], state.poses[a["k"]], start_xy, self.psi0)
        from ci_mpc_planner import pin_approach as PA
        # travel height (user 2026-12-11): up / over at max(approach_start_z, tallest top + rod r + 10 mm), then
        # straight down at the start point; pin scenes: approach_start_z unchanged (same float)
        z_tr = PA.travel_z(self.kinds, c.approach_start_z)
        moves = PA.approach_moves(self.last_p, np.asarray(start_xy, float), c.z_push, z_tr,
                                  c.approach_speed, c.approach_descent_speed, c.approach_settle)
        self.appr = dict(moves=moves, i=0, t0=float(state.t), p0=self.last_p.copy(), psi0=self.psi_cmd, psi=psi,
                         start=np.asarray(start_xy, float).copy())
        a["approach_start"] = np.asarray(start_xy, float).copy()
        a["approach_yaw"] = psi
        inf_ = info or {}
        a["approach_info"] = dict(approach_rule=inf_.get("rule"),
                                  approach_face_dist=None if inf_.get("face_dist") is None else 1e3 * float(inf_["face_dist"]),
                                  approach_head_faces=",".join(str(v) for v in inf_.get("head_faces", [])) or None)
        # descent check (standoff sweep, user 12-10): footprint gaps while the pusher is below the start height, and
        # how far every body moved during the whole approach (contact during the descent)
        a["desc_appr"] = dict(gap_t=math.inf, gap_n=math.inf, gap_n_id=None, P0=np.array(state.poses, float))
        a["t_approach"] = 0.0
        self.psi = psi
        self.phase = "approach"
        return self._advance(state, 0.0)

    def set_plan(self, plan: Plan) -> StepOut:
        """answer to the PlanRequest; returns the knot-0 set-point (u_0) for the frozen state."""
        assert self._frozen is not None and self._frozen[0] == "plan", "set_plan without a pending PlanRequest"
        state = self._frozen[1]
        self._frozen = None
        K = self.cfg.K
        assert len(plan.t_rel) >= K + 1 and abs(float(plan.t_rel[0])) < 1e-9, "plan needs K + 1 knots from t_rel = 0"
        a, cy = self.att, self.cyc
        cy.update(solve_wall_ms=float(plan.solve.get("wall_ms", math.nan)), plan_mode=plan.mode, phantom=plan.phantom,
                  artifact_travel=None if plan.artifact_travel is None else 1e3 * float(plan.artifact_travel))
        cy.update(self._solve_cols(plan.solve))
        self._pred_obj0 = None
        if plan.pred_pusher is not None:
            cy.update(zip(("pred_pusher_x", "pred_pusher_y", "pred_pusher_z"), (1e3 * float(v) for v in plan.pred_pusher[K])))
        if plan.pred_obj is not None:
            q = plan.pred_obj[K]
            cy.update(pred_obj_x=1e3 * float(q[0]), pred_obj_y=1e3 * float(q[1]), pred_obj_yaw=float(q[2]))
            self._pred_obj0 = np.asarray(plan.pred_obj[0], float)
        a["solve_wall"].append(cy["solve_wall_ms"])
        a["travel"].append(cy["artifact_travel"])
        if self.cfg.hand_yaw_rule == "face" and plan.mode == "repos" and plan.repos_target is not None:
            P = state.poses
            psi_new = face_yaw(a["kind_raw"], P[a["k"]], plan.repos_target, self.psi0)
            if abs(float(ER.wrap(psi_new - self.psi))) > math.radians(2):
                self.psi_pend = psi_new
        self.plan, self.t_exec0, self.phase = plan, float(state.t), "exec"
        return self._advance(state, 0.0)

    # ------------------------------------------------------------------ state machine
    def _advance(self, state: SimState, dt: float) -> StepOut:
        ev = []
        t = float(state.t)
        if self.phase == "done":
            return StepOut(self._cmd(self.hold, np.zeros(3), "hold", state), events=ev)
        if self.phase == "need_goal":
            self._frozen = ("goal", state)
            self.phase = "goal"
            return StepOut(None, freeze=True, goal_request=GoalRequest(self.n_att, state), events=ev)
        if self.phase == "need_approach":
            self._frozen = ("approach", state)
            self.phase = "approach_req"
            return StepOut(None, freeze=True, approach_request=ApproachRequest(self.att["id"], self.att["k"],
                                                                               self.att["goal"].copy(), state), events=ev)
        if self.phase == "approach":
            ap = self.appr
            self.att["t_approach"] += dt
            da = self.att.get("desc_appr")
            if da is not None and state.pusher[2] < self.cfg.approach_start_z - 0.002:
                P_ = state.poses
                k_ = self.att["k"]
                for j_ in range(len(self.kinds)):
                    g_ = ER.pusher_gap(self.kinds[j_], P_[j_], state.pusher[:2], self.cfg.ee_radius)
                    if j_ == k_:
                        da["gap_t"] = min(da["gap_t"], g_)
                    elif g_ < da["gap_n"]:
                        da["gap_n"], da["gap_n_id"] = g_, j_
            while ap["i"] < len(ap["moves"]):
                p1, T, settle = ap["moves"][ap["i"]]
                tau = t - ap["t0"]
                if tau < T + settle - 1e-9:
                    from ci_mpc_planner import pin_approach as PA
                    p, _ = PA.minjerk(ap["p0"], p1, T, tau)       # move_to: set-point line, no velocity ff (move_ff off)
                    if ap["i"] == 0:                               # the first move slerps the hand to the approach yaw
                        h = min(1.0, tau / T)
                        h = 10 * h ** 3 - 15 * h ** 4 + 6 * h ** 5
                        yaw = ap["psi0"] + float(ER.wrap(ap["psi"] - ap["psi0"])) * h
                    else:
                        yaw = ap["psi"]
                    self.hold, self.last_p, self.psi_cmd, self.sp_z = p1.copy(), p.copy(), yaw, None
                    return StepOut(PusherCommand(p, np.zeros(3), yaw, np.zeros(3), True, "approach_runner"), events=ev)
                ap["i"] += 1
                ap["t0"] += T + settle
                ap["p0"] = p1.copy()
            self.preroll_done = True                           # the runner approach replaces the pre-roll
            da = self.att.get("desc_appr")
            if da is not None:
                d_ = np.linalg.norm(np.array(state.poses, float)[:, :2] - da["P0"][:, :2], axis=1)
                da["disp_max"], da["disp_id"] = float(d_.max()), int(d_.argmax())
            self._start_settle(t)
            dt = 0.0
        if self.phase == "preroll":
            c = self.cfg
            tau = t - self.t_pre0
            if tau < c.preroll_time + c.preroll_settle - 1e-9:
                s = min(1.0, tau / c.preroll_time)
                h = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
                p = self.p_pre0 + (np.asarray(c.start, float) - self.p_pre0) * h
                yaw = self.psi0 + float(ER.wrap(self.psi - self.psi0)) * h
                self.hold, self.psi_cmd, self.sp_z = np.asarray(c.start, float).copy(), yaw, None
                return StepOut(PusherCommand(p, np.zeros(3), yaw, np.zeros(3), True, "preroll"), events=ev)
            self.preroll_done = True
            self._start_settle(t)
            dt = 0.0
        if self.phase == "retract":
            return self._retract(state, ev)
        a = self.att
        a["clock"] += dt
        a["t_settle" if self.phase == "settle" else "t_push"] += dt
        end = self._track(state)
        if end:
            return self._end_attempt(state, end, ev)
        if self.phase == "exec":
            tau = t - self.t_exec0
            K = self.cfg.K
            if tau < float(self.plan.t_rel[K]) - 1e-9:
                p, v, f = _seg_cmd(self.plan, tau, K)
                self._series(state, "exec")
                return StepOut(self._cmd(p, v, self.plan.mode, state, f), events=ev)
            self._close_cycle(state)
            # stop (user 2026-12-10): hold the last COMMANDED set-point (after the height rate limit), not the plan's
            # knot K: the rate-limited set-point kept climbing to knot K during settle (cap hits after repositioning)
            self.hold = self.last_p.copy()
            self._start_settle(t)
        self._series(state, "settle")
        vo, vid, vp = self._speeds(state)
        st = t - self.t_settle0
        calm = vo < self.cfg.settle_v_obj and vp < self.cfg.settle_v_pusher
        if calm or st >= self.cfg.settle_max - 1e-9:
            return self._request(state, st, not calm, vo, vid, vp, ev)
        return StepOut(self._cmd(self.hold, np.zeros(3), "hold", state), events=ev)

    def _cmd(self, p, v, mode, state, f=None) -> PusherCommand:
        """command shaping per control tick: height rate limit, hand yaw (pending turn above z_push + yaw_air, rate
        limit), force feed-forward, integral flag."""
        c = self.cfg
        p, v = np.asarray(p, float).copy(), np.asarray(v, float).copy()
        if c.max_speed_z > 0:
            zl = self.sp_z if self.sp_z is not None else p[2]
            p[2] = zl + float(np.clip(p[2] - zl, -c.max_speed_z * c.control_dt, c.max_speed_z * c.control_dt))
            v[2] = float(np.clip(v[2], -c.max_speed_z, c.max_speed_z))
            self.sp_z = p[2]
        if self.psi_pend is not None and float(state.pusher[2]) > c.z_push + c.yaw_air:
            self.psi, self.psi_pend = self.psi_pend, None
        yaw = self.psi
        if c.max_rot_speed > 0:
            d = float(ER.wrap(self.psi - self.psi_cmd))
            yaw = self.psi_cmd + float(np.clip(d, -c.max_rot_speed * c.control_dt, c.max_rot_speed * c.control_dt))
        self.psi_cmd = yaw
        self.last_p = p.copy()
        fp = np.zeros(3) if f is None else np.asarray(f, float)
        ff = np.zeros(3)
        if c.ff_force and mode == "c3" and float(state.pusher[2]) < c.z_push + 0.003:
            n = float(np.linalg.norm(fp[:2]))
            if n > 1e-9:
                ff[:2] = fp[:2] * min(1.0, c.ff_max / n)
        return PusherCommand(p, v, yaw, ff, mode in ("retract", "preroll"), mode, fp)

    # ------------------------------------------------------------------ attempt start / end
    def _open_attempt(self, state: SimState, k: int, g: np.ndarray, ev: list):
        P0 = state.poses
        kind = self.kinds[k]
        sym = ER.yaw_symmetry(kind)
        s = P0[k]
        d = g[:2] - s[:2]
        cs, sn = math.cos(s[2]), math.sin(s[2])
        a = dict(id=f"{self.scene_id}_a{self.n_att}", idx=self.n_att, k=k, kind=ER.object_name(kind), kind_raw=kind,
                 goal=g, P0=P0, sym=sym, clock=0.0, t_push=0.0, t_settle=0.0, t_solve=0.0, n_cycles=0, n_cap=0,
                 status=None, clock_end=math.nan, min_pos=math.inf, t_min_pos=math.nan, min_yaw=math.inf,
                 t_min_yaw=math.nan, min_margin=math.inf, t_min_margin=math.nan,
                 first={n: math.nan for n, _, _ in TOL_LEVELS}, disp=np.zeros(len(self.kinds)), min_nn=math.inf,
                 next_ts=0.0, solve_wall=[], phantom=[], travel=[], tilt0=tilt(state.quat[k]), tilt_max=0.0,
                 tilt_all_max=0.0, tilt_all_id=None,
                 clutter=[(j, np.asarray(state.pos[j], float).copy(), np.asarray(state.quat[j], float).copy(),
                           np.zeros(3), np.zeros(3)) for j in range(len(self.kinds)) if j != k],
                 desc=dict(goal_dist=1e3 * float(np.linalg.norm(d)), goal_rot=ER.yaw_error(s[2], g[2], sym),
                           nn_dist_start=1e3 * ER.nearest_neighbour(k, self.kinds, P0),
                           nn_dist_goal=1e3 * ER.nearest_neighbour(k, self.kinds, P0, g),
                           n_nb_30mm_goal=int(sum(ER.body_distance(kind, g, self.kinds[j], P0[j]) <= ER.NEAR
                                                  for j in range(len(self.kinds)) if j != k)),
                           push_dir_obj=float(math.atan2(-sn * d[0] + cs * d[1], cs * d[0] + sn * d[1]))
                           if np.linalg.norm(d) > 1e-9 else math.nan))
        self.att, self.n_att, self.ncyc = a, self.n_att + 1, 0
        ev.append(dict(event="goal_set", attempt_id=a["id"], target=k, goal=g.tolist()))

    def _track(self, state: SimState):
        a, c = self.att, self.cfg
        P = state.poses
        ep, ey = ER.pose_error(P[a["k"]], a["goal"], a["sym"])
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
        a["tilt_max"] = max(a["tilt_max"], tilt(state.quat[a["k"]]))
        ta = [tilt(q) for q in state.quat]
        j = int(np.argmax(ta))
        if ta[j] > a["tilt_all_max"]:
            a["tilt_all_max"], a["tilt_all_id"] = ta[j], j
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
        a["pose_end"] = state.poses[a["k"]].copy()          # retraction pose change: end of pushing -> final
        self.phase, self.t_ret0 = "retract", float(state.t)
        self.p_ret0 = np.asarray(state.pusher, float).copy()
        self.hold, self.psi_pend, self.sp_z = self.p_ret0.copy(), None, None
        self.psi = self.psi_cmd = float(state.hand_yaw)
        ev.append(dict(event="attempt_end", attempt_id=a["id"], target=a["k"], goal=a["goal"].tolist(), status=end,
                       clock=a["clock"]))
        return self._retract(state, ev)

    def _retract(self, state: SimState, ev: list) -> StepOut:
        c, t = self.cfg, float(state.t)
        tau = t - self.t_ret0
        if tau < c.retract_time:
            z0 = self.p_ret0[2]
            vz = (max(c.retract_z, z0) - z0) / c.retract_time
            self.hold = self.p_ret0 + np.array([0.0, 0.0, vz * c.retract_time])
            self._series(state, "retract")
            return StepOut(self._cmd(self.p_ret0 + np.array([0.0, 0.0, vz * tau]), np.array([0.0, 0.0, vz]), "retract",
                                     state), events=ev)
        if tau < c.retract_time + c.retract_settle:
            self._series(state, "retract")
            return StepOut(self._cmd(self.hold, np.zeros(3), "retract", state), events=ev)
        self._finish(state)
        self.phase = "need_goal"
        return self._advance(state, 0.0)

    def _finish(self, state: SimState):
        a, c = self.att, self.cfg
        k = a["k"]
        F = state.poses
        ep, ey = ER.pose_error(F[k], a["goal"], a["sym"])
        ey_pi = ER.yaw_error(F[k][2], a["goal"][2], math.pi)
        others = [j for j in range(len(self.kinds)) if j != k]
        jd = max(others, key=lambda j: a["disp"][j]) if others else None
        sw = _stats(a["solve_wall"])
        ph = [p for p in a["phantom"] if p is not None]
        tr = [v for v in a["travel"] if v is not None]
        o = a.get("obs_last")
        oep, oey = ER.pose_error(o, a["goal"], a["sym"]) if o is not None else (math.nan, math.nan)
        row = dict(**self.meta, scene_id=self.scene_id, attempt_id=a["id"], attempt_idx=a["idx"], target_id=k,
                   kind=a["kind"], yaw_symmetry=a["sym"], first_goal=a["idx"] == 0,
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
                   max_other_disp=1e3 * float(a["disp"][jd]) if jd is not None else 0.0, max_other_disp_id=jd,
                   min_nn_dist=1e3 * a["min_nn"], **a["desc"],
                   tilt_start=a["tilt0"], tilt_max=a["tilt_max"], tilt_final=tilt(state.quat[k]),
                   tilt_all_max=a["tilt_all_max"], tilt_all_id=a["tilt_all_id"],
                   n_tipped_final=int(sum(tilt(q) > 0.3 for q in state.quat)),
                   n_tip_events=len(a.get("tip_watch", {}).get("ev", [])),
                   tip_events=_js(a.get("tip_watch", {}).get("ev", [])),
                   first_contact=c.first_contact, hand_yaw_rule=c.hand_yaw_rule,
                   t_approach=a.get("t_approach", 0.0),
                   approach_start_x=1e3 * a["approach_start"][0] if "approach_start" in a else None,
                   approach_start_y=1e3 * a["approach_start"][1] if "approach_start" in a else None,
                   approach_yaw=a.get("approach_yaw"),
                   **a.get("approach_info", dict(approach_rule=None, approach_face_dist=None, approach_head_faces=None)),
                   **_desc_cols(a.get("desc_appr")),
                   retract_dpos=1e3 * float(np.linalg.norm(F[k][:2] - a["pose_end"][:2])),
                   retract_dyaw=ER.yaw_error(F[k][2], a["pose_end"][2]),
                   kinds=_js(self.kinds),                    # raw body kinds by object id
                   goal_set_poses=_js(np.round(a["P0"], 6)), final_poses=_js(np.round(F, 6)),
                   final_obs_pose=_js(np.round(o, 6)) if o is not None else None,
                   artifact_travel_mean=float(np.mean(tr)) if tr else math.nan,
                   phantom_share=float(np.mean(ph)) if ph else math.nan,
                   solve_wall_ms_p50=sw[0], solve_wall_ms_p90=float(np.nanpercentile(a["solve_wall"], 90))
                   if a["solve_wall"] else math.nan, solve_wall_ms_max=sw[2],
                   K=c.K, settle_v_obj=c.settle_v_obj, settle_v_pusher=c.settle_v_pusher, settle_max=c.settle_max,
                   pos_tol=c.pos_tol, yaw_tol=c.yaw_tol, t_limit=c.t_limit)
        self.logs["attempts"].append(row)

    # ------------------------------------------------------------------ cycles
    def _start_settle(self, t: float):
        self.phase, self.t_settle0 = "settle", t

    def _speeds(self, state: SimState):
        c, a = self.cfg, self.att
        P, V = state.poses, state.vel
        ref = [np.asarray(state.pusher, float)[:2], P[a["k"]][:2]]
        near = [j for j in range(len(P)) if min(np.linalg.norm(P[j, :2] - r) for r in ref) <= c.settle_radius]
        near = near or [a["k"]]
        sp = np.linalg.norm(V[near, :2], axis=1)
        if math.isfinite(c.settle_w_obj):
            sp = np.where(np.abs(V[near, 2]) > c.settle_w_obj, np.inf, sp)
        i = int(np.argmax(sp))
        return float(sp[i]), near[i], float(np.linalg.norm(np.asarray(state.pusher_vel, float)))

    def _observe(self, state: SimState, k: int):
        """observed target pose (world pos, quat) with the seeded per-plan noise; tilt kept, yaw rotated."""
        c = self.cfg
        pos = np.asarray(state.pos[k], float).copy()
        q = np.asarray(state.quat[k], float).copy()
        if c.obs_pos_std > 0:
            pos[:2] += self.rng_obs.normal(0.0, c.obs_pos_std, 2)
        if c.obs_yaw_std > 0:
            q = quat_mul(quat_yaw(float(self.rng_obs.normal(0.0, c.obs_yaw_std))), q)
        return pos, q

    def _request(self, state, st, cap_hit, vo, vid, vp, ev) -> StepOut:
        a, c = self.att, self.cfg
        lat = float(self.rng.choice(self.lat)) if self.lat.size else 0.0
        P = state.poses
        k = a["k"]
        opos, oq = self._observe(state, k)
        a["obs_last"] = np.array([opos[0], opos[1], planar_yaw(oq)])
        ep, ey = ER.pose_error(P[k], a["goal"], a["sym"])
        g_t, g_n, g_id = _gaps(self.kinds, P, k, state.pusher, c.ee_radius)
        cy = dict(**self.meta, scene_id=self.scene_id, attempt_id=a["id"], cycle=self.ncyc, clock_start=a["clock"],
                  gap_target=1e3 * g_t, gap_nbr=1e3 * g_n, gap_nbr_id=g_id,
                  sim_t_plan=float(state.t), plan_mode=None, K=c.K, K_done=True,
                  settle_time=st, settle_cap_hit=bool(cap_hit), v_obj_max=1e3 * vo, v_obj_max_id=vid,
                  v_pusher=1e3 * vp, true_x=1e3 * P[k][0], true_y=1e3 * P[k][1], true_yaw=float(P[k][2]),
                  obs_x=1e3 * opos[0], obs_y=1e3 * opos[1], obs_yaw=planar_yaw(oq),
                  pusher_x=1e3 * float(state.pusher[0]), pusher_y=1e3 * float(state.pusher[1]),
                  pusher_z=1e3 * float(state.pusher[2]), pos_err=1e3 * ep, yaw_err=ey,
                  latency_drawn=lat, solve_wall_ms=math.nan, phantom=None, artifact_travel=None)
        self.logs["settle"].append(dict(attempt_id=a["id"], cycle=self.ncyc, kind_fastest=ER.object_name(self.kinds[vid]),
                                        id_fastest=vid, settle_time=st, settle_cap_hit=bool(cap_hit),
                                        v_obj_max=1e3 * vo, v_pusher=1e3 * vp))
        a["n_cycles"] += 1
        a["n_cap"] += int(bool(cap_hit))
        a["clock"] += lat
        a["t_solve"] += lat
        self.lat_total += lat
        self.cyc = cy
        if a["clock"] >= c.t_limit:                # the drawn latency ran out the clock: no plan
            self.logs["cycles"].append(cy)
            return self._end_attempt(state, "timeout", ev)
        if c.clutter_snapshot:
            clutter = a["clutter"]
        else:
            clutter = [(j, np.asarray(state.pos[j], float), np.asarray(state.quat[j], float),
                        np.asarray(state.lin_vel[j], float), np.asarray(state.ang_vel[j], float))
                       for j in range(len(self.kinds)) if j != k]
        req = PlanRequest(a["id"], self.ncyc, k, a["goal"].copy(), state, opos, oq, clutter,
                          t_planner=float(state.t) + self.lat_total, t_exec=a["t_push"], new_goal=self.ncyc == 0,
                          latency_drawn=lat)
        self.ncyc += 1
        self.phase, self._frozen = "plan", ("plan", state)
        return StepOut(None, freeze=True, plan_request=req, events=ev)

    def _close_cycle(self, state: SimState):
        cy, k = self.cyc, self.att["k"]
        P = state.poses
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
            if cy["phantom"] is None and self._pred_obj0 is not None:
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
        self.att["phantom"].append(cy["phantom"])
        self.logs["cycles"].append(cy)

    @staticmethod
    def _solve_cols(s: dict) -> dict:
        out = {}
        for key, v in s.items():
            if key == "wall_ms":
                continue
            col = key if key in ("eval_workers", "cpu_model", "node", "cpu_load1") else f"solve.{key}"
            out[col] = _js(v) if isinstance(v, (list, tuple, np.ndarray)) else v
        p50, _, mx = _stats(s.get("sample_wall_ms"))
        out.update({"solve.sample_wall_ms_p50": p50, "solve.sample_wall_ms_max": mx})
        _, mean, mx = _stats(s.get("osqp_iters"))
        out.update({"solve.osqp_iters_mean": mean, "solve.osqp_iters_max": mx})
        for k in ("fm_min_nonzero", "fm_max_sub", "fm0_min_nonzero", "fm0_max_sub"):    # planners without C3 solves
            out.setdefault(f"solve.{k}", math.nan)
        for k in ("fm_near", "fm_n"):
            out.setdefault(f"solve.{k}", 0)
        return out

    def _series(self, state: SimState, phase: str):
        a, c = self.att, self.cfg
        t = a["clock"] if phase != "retract" else a["clock_end"] + (float(state.t) - self.t_ret0)
        if t < a["next_ts"]:
            return
        a["next_ts"] = max(a["next_ts"] + 1.0 / c.series_rate, t - 1e-9)
        k = a["k"]
        P = state.poses
        ep, ey = ER.pose_error(P[k], a["goal"], a["sym"])
        o = a.get("obs_last")
        oep, oey = ER.pose_error(o, a["goal"], a["sym"]) if o is not None else (math.nan, math.nan)
        if phase != "retract":
            a["min_nn"] = min(a["min_nn"], ER.nearest_neighbour(k, self.kinds, P))
        pu = np.asarray(state.pusher, float)
        gap = ER.pusher_gap(a["kind_raw"], P[k], pu[:2], c.ee_radius)
        contact = state.contact if state.contact is not None else bool(gap <= c.contact_gap)
        V = state.vel
        self.logs["series"].append(dict(
            attempt_id=a["id"], clock=round(t, 4), sim_t=float(state.t), phase=phase, pos_err=1e3 * ep, yaw_err=ey,
            obs_pos_err=1e3 * oep, obs_yaw_err=oey, gap=1e3 * gap, contact=contact, obj_x=1e3 * P[k][0],
            obj_y=1e3 * P[k][1], obj_yaw=float(P[k][2]), pusher_x=1e3 * pu[0], pusher_y=1e3 * pu[1],
            pusher_z=1e3 * pu[2], v_obj=1e3 * float(np.linalg.norm(V[k, :2])),
            v_pusher=1e3 * float(np.linalg.norm(np.asarray(state.pusher_vel, float)))))


# ---------------------------------------------------------------------------------------------------------- log schema
# Flat rows: scalars and JSON strings only. Units: lengths mm, angles rad, times s (episode clock unless "sim_t"),
# speeds mm/s. TRUE = simulator ground truth (success, errors, labels); OBS = what the planner saw.
ATTEMPT_FIELDS = (
    "run", "config", "scene_id", "seed", "attempt_id", "attempt_idx", "target_id", "kind", "yaw_symmetry",
    "first_goal", "goal_x", "goal_y", "goal_yaw", "start_x", "start_y", "start_yaw",
    "success", "end_reason", "clock_end", "t_push", "t_settle", "t_solve", "n_cycles", "n_settle_cap_hit",
    "solve_wall_s_total",
    "pos_err_final", "yaw_err_final", "yaw_err_mod_pi_final", "obs_pos_err_final", "obs_yaw_err_final",
    "pos_err_min", "t_pos_err_min", "yaw_err_min", "t_yaw_err_min", "margin_min", "t_margin_min",
    "pos_margin_final", "yaw_margin_final", "pos_margin_min", "yaw_margin_min",
    "t_first_5mm_0.1rad", "t_first_5mm", "t_first_5mm_0.2rad", "t_first_10mm_0.2rad",
    "max_other_disp", "max_other_disp_id", "min_nn_dist",
    "tilt_start", "tilt_max", "tilt_final",                               # body z axis from vertical [rad]
    "tilt_all_max", "tilt_all_id", "n_tipped_final",                      # ALL bodies; tipped = tilt > 0.3 rad
    "n_tip_events", "tip_events",                                         # JSON: first crossing per body + phase
    "retract_dpos", "retract_dyaw",                                       # target pose change during the retract
    "first_contact", "hand_yaw_rule", "t_approach", "approach_start_x", "approach_start_y", "approach_yaw",
    "approach_rule", "approach_face_dist", "approach_head_faces", "descent_gap_target", "descent_gap_nbr",
    "descent_gap_nbr_id", "approach_disp_max", "approach_disp_id",
    "goal_dist", "goal_rot", "nn_dist_start", "nn_dist_goal", "n_nb_30mm_goal", "push_dir_obj",
    "kinds", "goal_set_poses", "final_poses", "final_obs_pose",            # JSON: [[x, y, yaw], ...] by object id
    "artifact_travel_mean", "phantom_share", "solve_wall_ms_p50", "solve_wall_ms_p90", "solve_wall_ms_max",
    "K", "settle_v_obj", "settle_v_pusher", "settle_max", "pos_tol", "yaw_tol", "t_limit",
)
# added by s1_planner.label_attempts (from goal_set_poses / final_poses; coal hand check + plan_push's 2-D rule):
LABEL_FIELDS = (
    "hand_graspable", "planner_graspable", "goal_pose_graspable", "graspable_na",
    "grasp_final", "grasp_final_best_clearance", "grasp_final_closest_id", "table_contact_final",   # grasp_*: JSON
    "grasp_goal", "grasp_goal_best_clearance", "grasp_goal_closest_id", "table_contact_goal",      # per candidate
)

def _gaps(kinds, P, k, pusher, r):
    """footprint gap pusher rod -> target k and -> the nearest other body [m] (inf / None if alone)."""
    g_t = ER.pusher_gap(kinds[k], P[k], pusher[:2], r)
    g_n, g_id = math.inf, None
    for j, kd in enumerate(kinds):
        if j != k:
            g = ER.pusher_gap(kd, P[j], pusher[:2], r)
            if g < g_n:
                g_n, g_id = g, j
    return g_t, g_n, g_id


def _desc_cols(da):
    """attempt columns of the runner-approach descent check [mm]."""
    if da is None:
        return dict(descent_gap_target=None, descent_gap_nbr=None, descent_gap_nbr_id=None, approach_disp_max=None,
                    approach_disp_id=None)
    f = lambda v: None if v is None or not math.isfinite(v) else 1e3 * v  # noqa: E731
    return dict(descent_gap_target=f(da["gap_t"]), descent_gap_nbr=f(da["gap_n"]), descent_gap_nbr_id=da["gap_n_id"],
                approach_disp_max=f(da.get("disp_max")), approach_disp_id=da.get("disp_id"))

CYCLE_FIELDS = (
    "run", "config", "scene_id", "attempt_id", "cycle", "clock_start", "sim_t_plan", "plan_mode", "K",
    "gap_target", "gap_nbr", "gap_nbr_id",
    "K_done",                                             # False: the attempt ended inside the segment
    "settle_time", "settle_cap_hit", "v_obj_max", "v_obj_max_id", "v_pusher",
    "true_x", "true_y", "true_yaw", "obs_x", "obs_y", "obs_yaw", "pusher_x", "pusher_y", "pusher_z",
    "pos_err", "yaw_err", "latency_drawn", "solve_wall_ms",
    "solve.n_samples", "solve.sample_wall_ms", "solve.sample_wall_ms_p50", "solve.sample_wall_ms_max",
    "solve.admm_rounds", "solve.osqp_iters", "solve.osqp_iters_mean", "solve.osqp_iters_max",
    "solve.final_qp_ms", "solve.sample_rank_ms", "solve.warm_start",
    "solve.fm_min_nonzero", "solve.fm_max_sub", "solve.fm_near", "solve.fm_n", "solve.fm0_min_nonzero", "solve.fm0_max_sub",
    "eval_workers", "cpu_model", "node", "cpu_load1",
    "pred_pusher_x", "pred_pusher_y", "pred_pusher_z", "act_pusher_x", "act_pusher_y", "act_pusher_z", "err_pusher",
    "pred_obj_x", "pred_obj_y", "pred_obj_yaw", "act_obj_x", "act_obj_y", "act_obj_yaw", "err_obj_pos", "err_obj_yaw",
    "phantom", "artifact_travel",
)
SERIES_FIELDS = (
    "attempt_id", "clock", "sim_t", "phase", "pos_err", "yaw_err", "obs_pos_err", "obs_yaw_err",
    "gap", "contact", "obj_x", "obj_y", "obj_yaw", "pusher_x", "pusher_y", "pusher_z", "v_obj", "v_pusher",
)
SETTLE_FIELDS = ("attempt_id", "cycle", "kind_fastest", "id_fastest", "settle_time", "settle_cap_hit", "v_obj_max",
                 "v_pusher")
