"""S1 episode logic: ONE sim-agnostic module (INTERFACE DRAFT 2026-12-10, bodies not implemented yet).

Used unchanged by the Isaac pipeline (push_c3plus), the vectorized Isaac Lab envs (branch vec-env) and, as a switchable
mode, the real-robot runner. No ROS, no file protocol, no globals, no wall clock inside: the caller owns the simulator,
the low-level impedance controller, the C3+ solver and the output files.

One `Episode` per environment = one scene, sequential decluttering:
  goal (GoalSetter = plan_push) -> attempt [STOP -> SETTLE -> PLAN -> EXECUTE K knots]* -> success / 90 s
  -> RETRACT + final settle -> grasp checks -> next goal ... -> done.

Stop-and-go (the first knot of every plan is applied to exactly the state it was planned from):
  STOP     the pusher is braked to rest by the impedance controller (hold set-point at the current position, zero
           velocity); sim time and velocities run normally.
  SETTLE   until |v_object| < settle_v_obj (1 mm/s) AND |v_pusher| < settle_v_pusher, max settle_max (0.5 s; the hit is
           logged).
  PLAN     step() returns a PlanRequest and freeze=True: the caller must NOT advance physics until set_plan() is called
           (the world stays physically at rest; bit-identical regardless of solver wall time). The planner's actual
           wall time is logged only; the episode clock adds a seeded draw from the robot's plan-latency samples.
  EXECUTE  knots 0..K of the plan (K = 4 at dt 0.075 s = 0.30 s, ~ the current 0.317 s replan interval), time-shifted so
           knot 0 = the planning moment (no solve-time offset, no predict-x0 anchoring).
Episode clock (90 s timeout, time per goal) = sim time in STOP + SETTLE + EXECUTE + sum of drawn latencies.
Success = true pose within pos_tol AND |yaw err| <= yaw_tol (symmetry from grasp_areas.yaml; pin: none), checked every
step(); as soon as it holds the attempt ends and the pusher retracts.

Determinism: every random draw comes from the Episode's own np.random.Generator(seed); the outputs depend only on the
sequence of states passed to step() and plans passed to set_plan().
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, Sequence

import numpy as np


# ---------------------------------------------------------------------------------------------------------- config
@dataclass(frozen=True)
class EpisodeConfig:
    pos_tol: float = 0.005                     # [m] goal success
    yaw_tol: float = 0.1                       # [rad]
    t_limit: float = 90.0                      # [s] episode clock per attempt
    K: int = 4                                 # plan knots executed per cycle (same for all H1 configs)
    knot_dt: float = 0.075                     # [s] C3+ knot spacing (lcs.py dt)
    settle_v_obj: float = 0.001                # [m/s] pushed object (and every object within reach of the pusher)
    settle_v_pusher: float = 0.002             # [m/s]
    settle_max: float = 0.5                    # [s]
    retract_z: float = 0.10                    # [m] above the table, straight up
    retract_time: float = 1.5                  # [s]
    retract_settle: float = 1.0                # [s] before the final poses / grasp check
    series_rate: float = 10.0                  # [Hz] per-attempt time series
    tol_levels: tuple = ((0.005, 0.1), (0.005, np.inf), (0.005, 0.2), (0.010, 0.2))
    latency_samples: tuple = ()                # robot plan latencies [s] (file named in PROGRESS); empty = 0
    seed: int = 0


# ---------------------------------------------------------------------------------------------------------- I/O
@dataclass
class SimState:
    """Everything the episode needs at one sim step (true state; obs_* = what the planner sees, default = true)."""
    t: float                                   # sim time [s]
    poses: np.ndarray                          # (n_obj, 3) x, y, yaw of ALL objects (ids = row index)
    vel: np.ndarray                            # (n_obj, 3) vx, vy, wz
    pusher: np.ndarray                         # (3,) pusher tip x, y, z
    pusher_vel: np.ndarray                     # (3,)
    contact: bool | None = None                # pusher-object contact flag from the sim (series only)
    obs_poses: np.ndarray | None = None        # perception / noise model output for the planner


@dataclass
class PusherCommand:
    """Set-point for the caller's impedance controller (Cartesian, pusher tip)."""
    p: np.ndarray                              # (3,) position
    v: np.ndarray                              # (3,) velocity feed-forward
    f: np.ndarray                              # (3,) force feed-forward (C3+ U), zeros outside C3 mode
    mode: str                                  # "hold" | "c3" | "repos" | "retract"


@dataclass
class PlanRequest:
    """Solve C3+ for this snapshot, then call Episode.set_plan(). The snapshot is frozen until then."""
    attempt_id: str
    cycle: int
    target: int                                # object id being pushed
    goal: np.ndarray                           # (3,)
    state: SimState                            # the exact state the plan starts from


@dataclass
class Plan:
    """C3+ output (controller.step Command), knot times relative to the planning moment (t_rel[0] = 0)."""
    t_rel: np.ndarray                          # (N,)
    p: np.ndarray                              # (N, 3) pusher positions
    f: np.ndarray                              # (N, 3) forces
    mode: str                                  # "c3" | "repos" | "approach"
    x_pred: np.ndarray | None = None           # (N, nx) predicted states (pusher + object) for predicted-vs-actual
    phantom: bool | None = None                # phantom-plan flag (paper definition), from the planner
    artifact_travel: float | None = None       # [m]
    solve: dict = field(default_factory=dict)  # wall_ms, per-sample wall, n_samples, admm_rounds, osqp_iters,
                                               # final_qp_ms, sample_rank_ms, warm_start, eval_workers, cpu, node, load


@dataclass
class StepOut:
    command: PusherCommand | None              # None only while freeze
    freeze: bool = False                       # True: do not step physics until set_plan()
    plan_request: PlanRequest | None = None
    events: list = field(default_factory=list) # dicts: goal_set / attempt_end / episode_done (+ ids)


# ---------------------------------------------------------------------------------------------------------- plugins
class GoalSetter(Protocol):
    """High-level planner (declutter.plan_push with the approved grasp points, own 2-D footprint test, 12 mm margin)."""
    def next_goal(self, kinds: Sequence[str], poses: np.ndarray) -> tuple[int, np.ndarray] | None: ...
    def planner_graspable(self, k: int, kinds: Sequence[str], poses: np.ndarray) -> bool: ...


class GraspChecker(Protocol):
    """3-D hand check (grasp_check.check, coal): free-floating open Franka Hand at the fixed grasp areas of object k at
    pose; others at their poses (collision models). Must not change any scene. Returns per-candidate signed clearance,
    closest object id, table clearance, hand_graspable."""
    def check(self, k: int, kinds: Sequence[str], poses: np.ndarray, pose_k: np.ndarray | None = None) -> dict: ...


# ---------------------------------------------------------------------------------------------------------- episode
class Episode:
    def __init__(self, cfg: EpisodeConfig, kinds: Sequence[str], scene_id: str, goals: GoalSetter,
                 grasp: GraspChecker | None):
        """grasp=None: the labels are computed afterwards from the logged final poses (identical result)."""
        raise NotImplementedError

    def reset(self, state: SimState) -> None:
        """Start the scene from this (settled) state; asks the GoalSetter for the first goal at the next step()."""
        raise NotImplementedError

    def step(self, state: SimState) -> StepOut:
        """Call once per control step (any rate >= knot rate; Isaac: every physics step at 240 Hz)."""
        raise NotImplementedError

    def set_plan(self, plan: Plan) -> None:
        """Answer to the pending PlanRequest; unfreezes."""
        raise NotImplementedError

    @property
    def done(self) -> bool:
        raise NotImplementedError

    @property
    def clock(self) -> float:
        """Episode clock of the current attempt [s]."""
        raise NotImplementedError

    def drain_logs(self) -> dict[str, list[dict]]:
        """Rows since the last call: {"attempts": [...], "cycles": [...], "series": [...]} (schemas below); the caller
        writes Parquet / CSV and the run config next to the results."""
        raise NotImplementedError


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
SETTLE_FIELDS = ("attempt_id", "cycle", "kind_fastest", "settle_time", "settle_cap_hit")  # per-object settle report
