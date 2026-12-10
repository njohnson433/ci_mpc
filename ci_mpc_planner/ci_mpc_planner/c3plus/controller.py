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

import atexit
import os
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .c3plus import C3Options, C3Plus, solve_lcp
from .lcs import (IPE, IPO, IQ, IVE, LCSFactory, body_slices, ObjectGeometry, PlannerParams, quat_mul, quat_to_mat, quat_yaw,
                 yaw_of)


@dataclass
class ControllerParams:
    # costs (w x diag(q_vector), dairlib sampling_c3plus_options.yaml, 1-object slice)
    w_Q: float = 80.0
    q_pose: tuple = (0.01, 0.01, 0.01, 0.1, 0.1, 0.1, 0.1, 150, 150, 120, 15, 15, 10) + (0.05,) * 6
    w_Q_pos: float = 50.0
    q_position: tuple = (0.01, 0.01, 0.01, 0, 0, 0, 0, 200, 200, 120, 15, 15, 10) + (0.05,) * 6
    w_R: float = 10.0
    w_R_pos: float = 10.0                # w_R_position
    w_G: float = 0.2                     # pose phase: G_lam = 2 w_G, G_eta = w_G (g_lambda 2, g_eta 1)
    w_G_pos: float = 0.2                 # position phase (w_G_position)
    g_scale: float = 1.0                 # multiplies both (my deviation; 1 = PA)
    g_ratio: float = 2.0                 # G_lam / G_eta (dairlib g_lambda 2 / g_eta 1)
    sampling: str = "mesh_normal"        # "mesh_normal" (strategy 7, anything) | "perimeter" (strategy 4, push_t)
    grid_x: tuple = (-0.12, 0.08)        # perimeter: body-frame sampling grid (push_t)
    grid_y: tuple = (-0.08, 0.08)
    ee_z_close: bool = True              # require the EE near z_push before entering C3
    r: tuple = (0.01, 0.01, 1.0)
    quat_weight: float = 1000.0
    switch_dist: float = 0.05            # cost_switching_threshold_distance
    switch_frac: float = 0.0             # > 0: switch at switch_frac x the object's longest footprint side instead of the
                                         # absolute switch_dist (user 2026-11-18: an object smaller than 5 cm, e.g. the
                                         # 39 mm pin, sat inside the 5 cm switch from the start -> pose cost all along)
    # goal
    lookahead_step: float = 0.15
    lookahead_angle: float = 2.0
    pos_tol: float = 0.02
    ang_tol: float = 0.1
    position_only: bool = False          # goal is (x, y) only; stay in the position cost, ignore yaw
    yaw_symmetry: float = 0.0            # object rotational symmetry [rad] (square box pi/2); 0 = none
    # sampling
    n_samples_c3: int = 4
    n_samples_repos: int = 3
    # C3+ chooses the FIRST contact (src-f1, 2026-11-23): each goal starts in repos mode; the first decision scores the
    # current tip + n_samples_first samples and repositions to the best one (or pushes from where it is if that wins by
    # the repos_to_c3 rule). Without it the runner's own start point decided the first contact (pinpush_1619: fallback
    # start beside the pin, 7-10 s hovering until the progress rule repositioned behind it)
    start_repos: bool = False
    n_samples_first: int = 12
    # PLANNED-PIN-MOTION executor (src-f1, 2026-11-23): C3+ plans for a light pin move the pin by phantom forces (the
    # planned pin moves 2.5-18 mm toward the goal while the planned tip stays, backs off or sits in front; logged robot
    # states, plan_honesty_robot.py). In C3 mode the tip set-point then follows the CONTACT POINT carried by the planned
    # pin pose at every knot (anchor = nearest pin surface point, tip centre exec_press inside it): quasi-static
    # pushing, the contact travels with the pin. If the planned pin motion needs PULLING from this side (its
    # displacement along the contact normal < exec_min_push) for exec_infeasible_n solves in a row -> reposition.
    exec_pin_motion: bool = False
    exec_press: float = 0.001
    exec_min_push: float = 0.0005
    exec_infeasible_n: int = 3
    # pushability as a DIRECTION test (pinpush_1749: 40 'infeasible side' solves had the tip BESIDE the pin, normal
    # perpendicular to the planned motion (cos ~0); candidates scored at 8-10 mm off the pin saw a corner's diagonal
    # normal and passed the absolute 0.5 mm test, then failed after landing): the planned pin displacement must lie
    # within this angle of the contact normal. <= 0: the old absolute test only
    exec_push_cone_deg: float = 40.0
    exec_switch_pushable: bool = True     # repos -> C3 only where the planned pin motion is pushable
    # approach speed to the contact anchor (pinpush_1658: repos lands the tip 4-9 mm from the pin, the anchor set-point
    # jumped 5-8 mm ahead -> the tip hit the pin and launched it at 15-37 mm/s (peaks 54-133) off the goal line; ff was
    # 0 N, not a stick-slip) -> close the gap at this speed, then follow the planned pin motion. <= 0: off (old jump)
    exec_approach_speed: float = 0.008
    exec_max_speed: float = 0.025         # cap on the tip speed while following the planned pin motion [m/s]; <= 0: off
    exec_filter_candidates: bool = True   # score unpushable candidates (planned pin motion needs pulling) as unusable
    # descent guards (pinpush_1749): push 4 descended at a repos target that the moving pin had come within 2-3 mm of;
    # push 10 resumed C3 after a runner hold with the tip at 17 mm and the executor went down + sideways onto the pin
    repos_target_check: bool = False       # re-validate the repos target against the CURRENT object pose every cycle
    # debounce (pinpush_1826: the tracked pin jittered 2.2 mm std / 48 jumps > 3 mm, the check flipped -> 23 target
    # drops in one push, the tip never landed): invalid only if the object is repos_check_margin INSIDE the sampler
    # clearance for repos_check_n consecutive cycles
    repos_check_margin: float = 0.003
    repos_check_n: int = 3
    repos_vertical_descent: bool = False
    # LEARNED DECISION RULE (RL level 2, src-f1 2026-11-23; empty = off = the hand rules): linear scores over observed
    # features replace the fixed switching rules. C3 -> repos if policy_c . F_c > 0, F_c = [1, cheaper-sample rule,
    # progress rule, infeasible rule, cost margin (curr-best)/curr, progress ratio, push-cone cos, gap/10 mm,
    # time in mode/10 s, pin speed/(10 mm/s)]; repos -> C3 if policy_r . F_r > 0 (height check stays HARD),
    # F_r = [1, repos->C3 rule, push-cone cos, margin (best-curr)/best, gap/10 mm, time in mode/10 s].
    # Init = the rules: policy_c (-1, 2, 2, 2, 0..), policy_r (-1, 2, 0..).
    # PLANNED-LINE TRACKING (src-f1 2026-11-24, user: the pin does not follow the planned path; pinpush_0853 drifted up
    # to 19 mm sideways on 30 mm pushes, out of the corridor pin_plan checked): the goal is projected onto the line
    # pin start -> target and the cross-track pin error gets line_track x the pin position weight. 0 = off.
    line_track: float = 0.0
    # DESIGNED APPROACH (problem 2, src-f1 2026-11-24; approach_taxonomy.py: of 189 robot approaches 28 % first touched
    # the pin beside / in front, 17 % never touched it, 5 % landed on it - C3+'s sampler picks spots by its phantom-force
    # cost). The approach is geometric: standoff behind the push face (outward normal opposing the push to the goal,
    # within approach_cone), standoff_dist from the face, clearance-checked (_acceptable) -> repos there (lift, over,
    # vertical descent) -> approach into the face at approach_speed until the gap <= approach_gap (or the travel limit)
    # -> C3. C3+ still decides WHEN to reposition; WHERE and HOW come from here. Off = C3+'s own targets.
    approach_designed: bool = False
    # switch_on_infeasible (user 2026-12-10, "ours" / PDS2 only): our evaluator scores a candidate whose C3 solve failed
    # with cost inf. The released rule (dairlib sampling_based_c3_controller.cc ~1151: curr > best + frac * curr) then
    # reads inf > inf = False, so a (falsely) infeasible CURRENT plan blocks every cost switch. True: an infeasible current
    # plan always allows the switch to the best finite sample (also during the close_gap hold). False = released rule.
    switch_on_infeasible: bool = False
    standoff_dist: float = 0.015
    approach_speed: float = 0.010
    approach_gap: float = 0.001
    approach_cone: float = 0.5
    standoff_clear: float = 0.005     # tip surface -> every OTHER pin outline at the standoff (3 sigma tracker + tool)
    # CLOSE THE GAP (src-pa 2026-12-03, pinpush_1159 push 5: C3+ chose a good spot behind the pin four times in a row, but
    # its plans never moved the tip across the 5-7 mm landing gap: forecast pin travel 7-11 mm with the tip still,
    # 'progress' -> reposition -> same spot). WHERE stays C3+'s (its sampled repos target); only HOW it gets into contact
    # changes: when a repos ends (repos -> C3 'at target') with a MEASURED tip-pin gap above close_gap_target, the tip
    # first moves straight toward the nearest pin surface point at approach_speed (direction re-aimed every step at the
    # measured pin) until the measured gap <= close_gap_target or it travelled the landing gap + close_gap_extra; then C3.
    # Real contact shows a measured gap of 0-3 mm (12-03 wrist frames; offline clean set p50 -0.8 mm). Off = unchanged.
    close_gap: bool = False
    # candidate ranking rollout (user 2026-12-03): "lcs" = traj_eval on the fine LCS (PA, default); "qs" = the
    # de-penetrated quasi-static pusher-slider (object moves only by pusher contact; c3plus/qs_rollout.py)
    rank_rollout: str = "lcs"
    # with rank_rollout "qs": "full" = the same Q terms as _rollout_cost; "position" = only the object position rows
    # (rank_check.py 12-03, 317 robot C3 phases: full cost Spearman vs real progress -0.06, AUC good spot 0.47;
    # position-only -0.34, AUC 0.82 - the orientation terms of the cost wash out the honest rollout's signal)
    rank_cost: str = "full"
    close_gap_target: float = 0.0
    close_gap_extra: float = 0.004
    policy_c: tuple = ()
    policy_r: tuple = ()   # short repos moves: over at the current height, then vertically down
    # learned candidate SELECTION (src-f1 2026-11-24, opt-in, CMA target): out of contact the honest C3+ costs are flat
    # (robot: 74 % of repos landings front/side), so each candidate's cost is scaled by exp(-policy_s . F_s), F_s =
    # [cos(pin -> candidate, goal -> pin) (+1 = behind), candidate gap to the pin / 10 mm, tip travel / 10 cm].
    # () = off; all-zero weights = identical to off.
    policy_s: tuple = ()
    # ROLLOUT COST-TO-GO in the sampling layer (ci-mpc-45, 2026-11-25, docs/declutter_deep_dive.md): the 0.9 s C3 cost of
    # the current contact and of every sample is flat (robot: best / current 0.97-1.00 at every contact angle), so it
    # cannot tell contacts apart. True: in C3 mode, each contact (current = tip projected onto the object, samples) is
    # scored by a rollout of the same LCS (tip moving toward the goal at ctg_v, from contact, until the object stops
    # approaching the goal) and the steady-state push / reposition cycle value
    #   V_k = t_k + d_end_k / p* x (ctg_repos + t*)   (+ ctg_repos for a sample: the tip must move there),
    # p*, t* = progress and push time of the best contact by progress per cycle. Leave the contact iff
    # V_curr > V_best + ctg_hyst or the current contact's rollout predicts < 1 mm progress (exhausted: in the cycle model
    # staying only delays the unavoidable repositioning); repositioning target = argmin V. ctg_v, ctg_repos measured in Isaac (PDGlsRCside:
    # 40 mm/s, 2.1 s). The repos -> C3 handover is unchanged.
    # REFERENCE TRACKING (step A of the deep dive, 2026-11-25): > 0 = C3 gets a time-indexed pin reference instead of the
    # end goal at every knot: the straight line pin start -> goal (what the run plan certifies), advancing at ref_speed
    # [m/s] from the first contact (tip gap <= ref_start_gap); before that the reference holds the start. 0 = off.
    # MULTI-OBJECT, made affordable and priced (ci-mpc-45, 2026-11-25; robot pinpush_0946: 267 ms per cycle with 2
    # neighbours vs 35 ms, and 62 % of the horizons ended < 2 mm from a neighbour). multi_scope "current": the candidate
    # contacts (and the current one, for the switch comparison) are scored with the SINGLE-object model in the pool;
    # only the executed plan of the current contact is solved with the neighbours ("all" = every candidate multi-object,
    # as before). extra_stay > 0: each neighbour's x, y is held at its current pose with extra_stay x the pushed pin's
    # position weight (1 = a mm of neighbour motion costs as much as a mm of pin position error); 0 = q_extra as set.
    multi_scope: str = "all"
    extra_stay: float = 0.0
    ref_speed: float = 0.0
    ref_start_gap: float = 0.002
    ctg_score: bool = False
    ctg_v: float = 0.04
    ctg_repos: float = 2.1
    ctg_hyst: float = 0.5
    ctg_tmax: float = 6.0
    c3_vertical_first: float = 0.0      # C3: tip higher than z_push + this (measured) -> descend vertically, xy held
    c3_z_measured: bool = False            # repos -> C3 height check on the MEASURED tip height (not the prediction)
    # candidate evaluation in a process pool (src-59, 2026-11-16): 0 = serial (default). Each candidate's LCS build +
    # C3 solve + rollout is independent and deterministic, so the plans are identical to serial; the caller's process
    # evaluates the first candidate itself. Workers are spawned with OMP/OPENBLAS/MKL threads = 1.
    eval_workers: int = 0
    buffer_distance: float = 0.035
    sample_clearance: float = 0.027
    obstacle_clearance: float = -1.0     # pusher samples vs obstacle discs; < 0 = sample_clearance (pins: 0.004, pinpush_1114)
    face_margin: float = 0.0             # keep samples this far from a face's ends (0 = dairlib: whole face)
    sample_parts: tuple = ()             # primary-object part indices whose faces may be sampled; () = all. Pins: (0,)
                                         # = the square head (pinpush_1134: shank / tail contacts moved the pin < 2 mm in
                                         # 5 of 11 C3 phases; user: contact on the square head only)
    z_push: float = 0.031                # z_height 0.002 in dairlib's frame (table top at -0.029) -> 31 mm here
    ee_goal_z_offset: float = 0.06       # ee_target_z_offset_above_object
    angle_hysteresis: float = 0.4
    c3_min_clearance: float = 0.01
    buffer_size: int = 200
    buffer_pos_tol: float = 0.004
    buffer_ang_tol: float = 0.05
    unsucc_size: int = 10
    unsucc_radius: float = 0.01
    # planner integration (2026-12-08, PROGRESS step B): > 0 = contact samples only where the push through the pin
    # centre points within this many degrees of the goal direction (pin centre -> goal_xy), i.e. the sampling layer
    # pushes the way the high level's target implies instead of re-deciding the side (logs: executed contact within
    # 30 deg of the planned direction 22 % of the time). Off within 10 mm of the goal (yaw corrections). 0 = off.
    sample_cone: float = 0.0
    # switching
    c3_to_repos_frac: float = 0.6        # pose phase (progress_params_c3plus hyst_*_frac)
    repos_to_c3_frac: float = 0.9
    repos_to_repos_frac: float = 0.7
    c3_to_repos_frac_pos: float = 0.7    # position phase (hyst_*_frac_position)
    repos_to_c3_frac_pos: float = 0.5
    repos_to_repos_frac_pos: float = 0.7
    progress_drop: float = 0.5
    progress_loops: int = 16
    # > 0 (S1 stop-and-go, 2026-12-10, user): the progress window in SECONDS of executed pushing (the caller sets
    # SamplingC3.exec_clock before step(); s1_planner passes the episode's push time) instead of progress_loops solves:
    # the same physical window for any K. 0 = progress_loops (unchanged default).
    progress_window_s: float = 0.0
    finished_repos_cost: float = 1e9
    # reposition path
    repos_speed: float = 0.18
    repos_height: float = 0.1064         # pwl_waypoint_height 0.0774 + 0.029
    repos_zmin: float = 0.019            # zmin + margin = -0.01 + 0.029
    repos_straight_xy: float = 0.008
    # rollout
    # neighbour term in the contact-spot ranking (2026-11-19, option 1 after pinpush_1425 push 2: a face that drives the
    # pushed object into a neighbour only cost something once the hard neighbour guard stopped it). The rollout of
    # every candidate predicts the object path; each coarse knot whose footprint gap to a neighbour (self.obstacles
    # discs) closes below min(neighbour_band, the gap at the rollout start) adds w_neighbour x (closing / scale)^2, i.e.
    # within the band every mm the predicted path moves TOWARD a neighbour costs (a 0.9 s horizon only predicts a few mm,
    # a fixed 6 mm safety distance never triggered from a 16 mm start). 0 = off. Pure ranking term: the QP is unchanged.
    w_neighbour: float = 0.0
    neighbour_band: float = 0.025
    neighbour_scale: float = 0.005
    kp_roll: tuple = (100.0, 100.0, 50.0)
    kd_roll: tuple = (0.5, 0.5, 0.5)
    roll_resolution: int = 4
    solve_time_alpha: float = 0.95       # solve_time_filter_alpha
    # False (S1 stop-and-go, 2026-12-10): plan from the MEASURED state (the world is at rest at the planning moment and
    # the plan is executed from its first knot); True = dairlib ResolvePredictedEEState (predict_x0), unchanged default
    use_predicted_x0: bool = True
    nominal_solve_time: float = 0.07     # lockstep (sim paused while solving): stands in for the filtered solve
    # predict_x0 clamp time [s]; 0 = dairlib rule (dt = min(0.1, filtered solve time)). The clamp (+-2 dt^2 position,
    # +-2 dt velocity) scales with the solve time, so a faster solver (eval_workers: ~36 ms vs ~100 ms) shrinks the
    # anchoring window 20 -> 2.6 mm and each plan restarts from the measured (lagging) EE; > 0 fixes dt (src-59,
    # 2026-11-16, fake runs: with the pool the plan stayed 1.6 mm off the face)
    predict_clamp_dt: float = 0.0
    # repos candidates scored IN CONTACT (ci-mpc-45, 2026-11-24, robot honest stack): the honest model has no gradient
    # across a gap, so candidates at sample_clearance all plan 0 pin motion and get ~equal costs (1757 push 1: all 8281)
    # -> the sampler picks the wrong side. >= 0: each non-current candidate within repos_eval_contact_max of the
    # object is evaluated with the tip moved along the contact normal to this penetration depth [m]; the candidate
    # position itself (where the tip goes) is unchanged. < 0 = off (default).
    repos_eval_contact: float = -1.0
    repos_eval_contact_max: float = 0.03
    # ... and the CURRENT tip scored the same way for the switching comparison (ci-mpc-45, 2026-11-25, rc_held): with
    # only the candidates shifted, 'cheaper sample' fires ~3x per push (0.1 without the shift) because a candidate in
    # contact is compared with the current tip out of contact. True: one extra solve with the current tip shifted onto
    # the face (same rule), used ONLY as curr in the switching rules; the executed plan stays the unshifted one.
    repos_eval_contact_curr: bool = False
                                         # time in the x0 prediction clamp (their loop ran at ~14 Hz)
    ws_lo: tuple = (0.23, -0.507)
    ws_hi: tuple = (0.80, 0.507)
    radius_lim: tuple = (0.28, 0.75)
    # robot kinematic reach (2026-12-01, pinpush_1731 push 2: a repos spot 318 mm from the base, joint-4 margin 0.09 rad
    # by the reach map, the watchdog aborted at 0.12 rad; radius_lim allows 0.28 m = margin ~0): reject sample points whose
    # best joint margin (declutter.reach_margin, scripts/real/reach_map.py) is below this [rad]; 0 = off (PA)
    reach_min: float = 0.0
    seed: int = 0
    # multi-object (Push Anything §IV-B; set_extras): cost on the extra objects (no goals of their own in the clutter
    # task): w_extra x diag(q_extra) on [q (4), p (3), w (3), v (3)] towards their CURRENT pose (0 = free to shove)
    w_extra: float = 1.0
    q_extra: tuple = (0.0,) * 7 + (0.05,) * 6
    sample_objects: str = "uniform"      # "uniform": pick an object uniformly, then a face by area (Push Anything
                                         # §IV-B.1); "primary": faces of the goal object only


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
    return (2 * np.arctan2(np.linalg.norm(p[1:]), q @ qg)) ** 2


def quat_angle_hessian(q, qg, h=1e-5):
    """Hessian of (2 atan2(|vec(q (x) r*)|, q . r))^2 in q (c3 systems/common/quaternion_error_hessian.cc; the
    closed form there, here by central differences, with c3's small-angle branch)."""
    if np.linalg.norm(q - qg) < 1e-3 or abs(q @ qg - 1) < 1e-3:
        w, x, y, z = q
        M = 0.5 * np.array([[-x, -y, -z], [w, -z, y], [z, w, -x], [-y, x, w]])
        Mp = np.linalg.pinv(M)
        return 2 * Mp.T @ Mp
    H = np.zeros((4, 4))
    E = np.eye(4) * h
    for i in range(4):
        for j in range(i, 4):
            fpp = quat_angle_sq(q + E[i] + E[j], qg)
            fpm = quat_angle_sq(q + E[i] - E[j], qg)
            fmp = quat_angle_sq(q - E[i] + E[j], qg)
            fmm = quat_angle_sq(q - E[i] - E[j], qg)
            H[i, j] = H[j, i] = (fpp - fpm - fmp + fmm) / (4 * h * h)
    return H


def _rel_margin(a, b):
    """(a - b) / a for the learned rules, defined for infeasible (inf) costs: a inf, b finite -> 1; b inf, a finite -> -1;
    both inf -> 0 (formerly inf / inf = NaN, see policy_c)."""
    fa, fb = bool(np.isfinite(a)), bool(np.isfinite(b))
    if fa and fb:
        return (a - b) / max(a, 1e-9)
    if not fa and fb:
        return 1.0
    if fa and not fb:
        return -1.0
    return 0.0


class SamplingC3:
    def __init__(self, geom: ObjectGeometry, pp: PlannerParams, c3o: C3Options | None = None,
                 cp: ControllerParams | None = None):
        self.geom, self.pp = geom, pp
        self.cp = cp or ControllerParams()
        self.c3o = c3o or C3Options()
        if pp.pusher_half_width > 0 and tuple(self.c3o.final_idx) == (0, 1, 2, 3):
            self.c3o.final_idx = tuple(range(8))         # two pusher pairs (pad), 4 cone edges each
        if getattr(pp, "quasi_dynamic", False):         # u = commanded pusher displacement per step [m], not a force
            self.c3o.u_xy_max = self.c3o.ee_v_max * pp.dt
            self.c3o.u_z_max = min(self.c3o.u_z_max, 0.003)
        self.c3 = C3Plus(self.c3o)
        self.fac = LCSFactory(geom, pp)
        fpp = PlannerParams(**{**pp.__dict__, "dt": pp.dt / self.cp.roll_resolution})
        self.fac_fine = LCSFactory(geom, fpp)
        if getattr(self.c3o, "x_from_rollout", False):
            # ci-mpc-e2 (1fff48c): plan X = exact LCP rollout of the plan's U, re-linearised every step on THIS factory
            # (set_extras / set_obstacles update it; a pickled relin would point at a stale copy -> re-set in workers)
            self.c3.relin = self.fac.build
        self.rng = np.random.default_rng(self.cp.seed)
        self.faces = self._side_faces()
        lo_, hi_ = np.full(2, np.inf), np.full(2, -np.inf)          # footprint bounding box of the primary object
        for p_ in geom.obj.parts:
            ext = np.array(p_.size[:2]) if p_.kind == "box" else np.array([p_.size[0], p_.size[0]])
            lo_ = np.minimum(lo_, np.array(p_.pos[:2]) - ext)
            hi_ = np.maximum(hi_, np.array(p_.pos[:2]) + ext)
        self.obj_size = float(np.max(hi_ - lo_))
        self.switch_dist = self.cp.switch_frac * self.obj_size if self.cp.switch_frac > 0 else self.cp.switch_dist
        self.obstacles = []
        self.extras = []                  # [ObjectGeometry] (multi-object state)
        self.extra_goals = []             # per extra: (x, y, yaw) goal from the high-level plan, or None = stay
        self.extra_faces = []
        self.pool = None
        if self.cp.eval_workers > 0:
            self._start_pool()
        self.reset_goal(None, None)

    def _start_pool(self):
        import concurrent.futures as cf
        import multiprocessing as mp
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(k, "1")         # inherited by the spawned workers (set before their numpy import)
        self.pool = cf.ProcessPoolExecutor(max_workers=self.cp.eval_workers, mp_context=mp.get_context("spawn"),
                                           initializer=_worker_init, initargs=(self.fac, self.fac_fine, self.c3, self.cp))
        # spawn + import now, not in the first control cycle
        for f in [self.pool.submit(_worker_ping) for _ in range(self.cp.eval_workers)]:
            f.result()
        atexit.register(self.pool.shutdown, wait=False, cancel_futures=True)

    def _evaluate_all(self, xss, Q, R, xg):
        """[(cost, plan)] for each candidate state, in order; parallel if a pool is up (serial fallback if it broke)."""
        if self.pool is not None and len(xss) > 1:
            try:
                # per-step state the workers' copies lack: C3 options (_costs sets g_lam / g_eta each step), obstacles, extras
                futs = [self.pool.submit(_worker_eval, self.c3.o, self.obstacles, self.extras, xs, Q, R, xg)
                        for xs in xss[1:]]
                first = self._evaluate(xss[0], Q, R, xg)
                return [first] + [f.result() for f in futs]
            except Exception as e:                  # BrokenProcessPool etc.: keep planning, serially
                print(f"SamplingC3: candidate pool failed ({e!r}), evaluating serially", flush=True)
                self.pool = None
        return [self._evaluate(xs, Q, R, xg) for xs in xss]

    def set_extras(self, geoms):
        """More free objects in the planner state (Push Anything multi-object LCS), appended after the 19-dim
        single-object state, 13 each; the count must match the state passed to step(). Call every replan (the
        nearest clutter items can change)."""
        self.extras = list(geoms)
        self.fac.extras = self.extras
        self.fac_fine.extras = self.extras
        # same object kind as the primary + sample_parts set: the extras get the primary's (filtered) faces too
        # (pins: head only, also when the sampler may touch a neighbour pin)
        self.extra_faces = [((self.faces, self.face_w) if (self.cp.sample_parts and g.obj is self.geom.obj or
                                                            (self.cp.sample_parts and getattr(g.obj, "name", 1) ==
                                                             getattr(self.geom.obj, "name", 2)))
                             else self._faces_of(g)) for g in self.extras]

    def set_obstacles(self, discs):
        """Static obstacle discs [(centre_xy, r)] (clutter items, lcs.obstacle_discs) for the LCS contacts and the
        sampler; called every replan with the current clutter poses ([] = no obstacles)."""
        self.obstacles = [(np.asarray(c, float), float(r)) for c, r in discs]
        self.fac.obstacles = self.obstacles
        self.fac_fine.obstacles = self.obstacles

    # ------------------------------------------------------------------------------------------ goal / cost
    # ---- replay (user 2026-12-10): everything a planning / switching decision depends on besides the request
    _NO_STATE = ("pool", "fac", "fac_fine", "c3", "geom", "pp", "cp")

    def state_dict(self):
        """the controller's mutable decision state (mode, repos target, buffer, progress window, close_gap hold, counters,
        histories, sampler RNG, ...) + the C3 options it rewrites each step + the LCS factory's per-step inputs. With
        load_state_dict before a step, that step reproduces the logged one exactly (test_replay)."""
        import copy as _copy
        d = {}
        for k, v in vars(self).items():
            if k in self._NO_STATE or callable(v):
                continue
            if k == "last_cmd" and v is not None:               # only t / p / mode are read (predict_x0); drop info
                v = _copy.copy(v)
                v.info = {}
            d[k] = _copy.deepcopy(v)
        d["__c3o"] = _copy.deepcopy(self.c3.o)
        d["__fac"] = {k: _copy.deepcopy(getattr(self.fac, k, None)) for k in ("extras", "obstacles", "pad_axis", "pad_axis_at")}
        return d

    def load_state_dict(self, d):
        import copy as _copy
        d = _copy.deepcopy(d)
        self.c3.o = d.pop("__c3o")
        for k, v in d.pop("__fac").items():
            setattr(self.fac, k, v)
            setattr(self.fac_fine, k, _copy.deepcopy(v))
        for k in [k for k, v in vars(self).items() if k not in self._NO_STATE and not callable(v) and k not in d]:
            delattr(self, k)                                    # lazily created after the snapshot (cg_hold, ...)
        for k, v in d.items():
            setattr(self, k, v)

    def reset_goal(self, goal_xy, goal_yaw):
        self.ref_p0, self.ref_t0, self.ref_now = None, None, None
        self.goal_xy = None if goal_xy is None else np.asarray(goal_xy, float)
        self.goal_yaw = goal_yaw
        self.mode = "repos" if self.cp.start_repos else "c3"
        self.line_p0 = None               # pin position at the first step of this goal (line tracking)
        self.n_infeasible = 0
        self.t_mode0, self.obj_hist = None, deque(maxlen=64)
        self.n_target_bad = 0
        self.first_decision = bool(self.cp.start_repos)
        self.repos_target = None
        self.repos_finished = False
        self.crossed = False
        self.buffer = []                  # (ee_xyz, cost, obj_xy, obj_yaw)
        self.unsucc = deque(maxlen=self.cp.unsucc_size)
        self.progress = _Progress(self.cp.progress_loops, self.cp.progress_window_s)
        self.last_axis = None
        self.last_cmd = None
        if not hasattr(self, "fst"):
            self.fst = 0.0

    def _goal_state(self, x):
        """goal_generator.cc: 3D position lookahead <= 0.15 m; orientation = axis-angle of q_goal q_cur^-1 with
        axis hysteresis (flip if the axis reverses and pi - angle < 0.4), angle <= 2 rad; EE = object + 6 cm z."""
        cp = self.cp
        p = x[IPO]
        g = np.r_[self.goal_xy, self.geom.h]
        dp = g - p
        n = np.linalg.norm(dp)
        p_la = p + (dp / n * min(cp.lookahead_step, n) if n > 1e-12 else 0.0)
        q_cur = x[IQ] / np.linalg.norm(x[IQ])
        q_goal = quat_yaw(self._eff_goal_yaw(x))
        qe = quat_mul(q_goal, q_cur * np.array([1, -1, -1, -1]))
        if qe[0] < 0:
            qe = -qe
        vn = np.linalg.norm(qe[1:])
        angle = 2 * np.arctan2(vn, qe[0])
        axis = qe[1:] / vn if vn > 1e-12 else (self.last_axis if self.last_axis is not None else np.r_[0, 0, 1.0])
        if self.last_axis is not None and axis @ self.last_axis < 0 and np.pi - angle < cp.angle_hysteresis:
            angle = 2 * np.pi - angle
            axis = -axis
        self.last_axis = axis
        angle = min(angle, cp.lookahead_angle)
        q_des = quat_mul(np.r_[np.cos(angle / 2), np.sin(angle / 2) * axis], q_cur)
        if cp.line_track > 0 and getattr(self, "line_p0", None) is not None:
            u = self.goal_xy - self.line_p0
            L = float(np.linalg.norm(u))
            if L > 1e-6:                  # lookahead goal on the PLANNED line (not re-aimed from the drifted pin)
                u /= L
                s_ = float(np.clip(u @ (p_la[:2] - self.line_p0), 0.0, L))
                p_la = np.r_[self.line_p0 + s_ * u, p_la[2]]
        xg = np.zeros(len(x))
        xg[IPE] = p_la + np.r_[0, 0, cp.ee_goal_z_offset]
        xg[IQ] = q_des
        xg[IPO] = p_la
        for b in range(1, 1 + len(self.extras)):      # extra objects: their current pose, at rest
            sq, sp_, _, _ = body_slices(b)
            xg[sq], xg[sp_] = x[sq], x[sp_]
            eg = self.extra_goals[b - 1] if b - 1 < len(self.extra_goals) else None
            if eg is not None:                          # high-level plan goal for this object (x, y, yaw)
                xg[sq] = quat_yaw(float(eg[2]))
                xg[sp_] = [float(eg[0]), float(eg[1]), x[sp_][2]]
        return xg

    def _costs(self, x, xg):
        cp = self.cp
        if (not cp.position_only and not self.crossed
                and np.linalg.norm(x[IPO][:2] - self.goal_xy) < self.switch_dist):
            self.crossed = True
            self.buffer = []
            self.progress.clear()        # dairlib ResetProgressMetrics at the crossing: cost scales change
        if self.crossed:
            Q = cp.w_Q * np.diag(cp.q_pose)
            H = quat_angle_hessian(x[IQ], xg[IQ])
            lmin = np.linalg.eigvalsh(H).min()
            Q[3:7, 3:7] = cp.quat_weight * (H + max(0.0, -lmin) * np.eye(4))
        else:
            Q = cp.w_Q_pos * np.diag(cp.q_position)
        if self.extras:
            Qx = np.zeros((len(x), len(x)))
            Qx[:19, :19] = Q
            for b in range(1, 1 + len(self.extras)):
                o = 19 + 13 * (b - 1)
                Qx[o:o + 13, o:o + 13] = cp.w_extra * np.diag(cp.q_extra)
                if cp.extra_stay > 0:
                    Qx[o + 4:o + 6, o + 4:o + 6] = cp.extra_stay * Q[7:9, 7:9]
            Q = Qx
        if cp.line_track > 0 and getattr(self, "line_p0", None) is not None:
            u = self.goal_xy - self.line_p0
            L = float(np.linalg.norm(u))
            if L > 1e-6:
                nv = np.array([-u[1], u[0]]) / L          # cross-track direction
                Q = Q.copy()
                Q[7:9, 7:9] += cp.line_track * float(Q[7, 7]) * np.outer(nv, nv)
        R = (cp.w_R if self.crossed else cp.w_R_pos) * np.diag(cp.r)
        w = (cp.w_G if self.crossed else cp.w_G_pos) * cp.g_scale
        self.c3.o.g_lam, self.c3.o.g_eta = cp.g_ratio * w, w
        return Q, R

    def _eff_goal_yaw(self, x):
        """Goal yaw; with a symmetric object, the equivalent goal yaw (goal + k * symmetry) nearest the current yaw."""
        s = self.cp.yaw_symmetry
        if s <= 0:
            return self.goal_yaw
        yaw = yaw_of(x[IQ])
        return yaw + (wrap(self.goal_yaw - yaw) + s / 2) % s - s / 2

    def yaw_error(self, x):
        return abs(wrap(yaw_of(x[IQ]) - self._eff_goal_yaw(x)))

    def at_goal(self, x):
        return (np.linalg.norm(x[IPO][:2] - self.goal_xy) < self.cp.pos_tol and
                (self.cp.position_only or self.yaw_error(x) < self.cp.ang_tol))

    # ------------------------------------------------------------------------------------------ sampling
    def _side_faces(self):
        """Vertical side faces of the primary object (sets face_w): cp.sample_parts' faces (() = all parts), always minus
        faces that lie against another part (e.g. the pin head's face towards the shank)."""
        faces, self.face_w = self._faces_of(self.geom)
        sel = tuple(self.cp.sample_parts or ())
        parts = self.geom.obj.parts
        if not sel and len(parts) < 2:
            return faces
        owner = [i for i, p in enumerate(parts) for _ in range(4 if p.kind == "box" else 1)]

        def inside_other(pt, i):
            for j, q in enumerate(parts):
                if j == i:
                    continue
                loc = pt[:2] - np.array(q.pos[:2])
                if q.kind == "box" and abs(loc[0]) <= q.size[0] and abs(loc[1]) <= q.size[1]:
                    return True
                if q.kind != "box" and np.linalg.norm(loc) <= q.size[0]:
                    return True
            return False
        # internal faces (a part's face lying against / inside another part, e.g. the pin head's back face and the
        # shank's front face) are never surfaces the pusher can touch: always dropped, also with sample_parts = () (all
        # parts). Before 2026-12-02 only with sample_parts set; R1844 (all parts) lost 16 % of its proposals to them
        # (sampler_audit.py, pinpush_0937_2: 100 % rejected by the object's own clearance).
        keep = [k for k, f in enumerate(faces) if (not sel or owner[k] in sel) and
                not (f[0] == "plane" and inside_other(f[1] + 0.001 * f[2], owner[k]))]
        assert keep, f"cp.sample_parts {sel}: no sampleable face"
        w = np.array([faces[k][4] for k in keep])
        self.face_w = w / w.sum()
        return [faces[k] for k in keep]

    @staticmethod
    def _faces_of(geom):
        """Vertical side faces in the body frame: (kind, centre, normal, half-extent / radius, area), area weights."""
        faces = []
        for p in geom.obj.parts:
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
        return faces, w / w.sum()

    def _sample_point(self, x):
        if self.cp.sampling == "perimeter":
            return self._sample_perimeter(x)
        cp = self.cp
        for _ in range(100):
            b = 0 if (cp.sample_objects == "primary" or not self.extras) else int(self.rng.integers(1 + len(self.extras)))
            faces, fw = (self.faces, self.face_w) if b == 0 else self.extra_faces[b - 1]
            sq, sp_, _, _ = body_slices(b)
            R = quat_to_mat(x[sq] / np.linalg.norm(x[sq]))
            p_o = x[sp_]
            f = faces[self.rng.choice(len(faces), p=fw)]
            if f[0] == "plane":
                _, c, n, half, _ = f
                t = np.cross([0, 0, 1.0], n)
                h_ = max(half - self.cp.face_margin, 0.0)
                pb = c + t * self.rng.uniform(-h_, h_)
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

    def _sample_perimeter(self, x):
        """generate_samples.cc PerimeterSampling (strategy 4): uniform body-frame (x, y) in the grid until the
        pusher sphere there overlaps the object; move it to the nearest surface point + (r + clearance) along
        the outward horizontal normal; reject if any part of the object is then closer than the clearance."""
        cp, r = self.cp, self.pp.ee_radius
        R = quat_to_mat(x[IQ])
        p_o = x[IPO]
        for _ in range(500):
            pb = np.array([self.rng.uniform(*cp.grid_x), self.rng.uniform(*cp.grid_y), 0.0])
            pw = p_o + R @ pb
            pw[2] = cp.z_push
            d, q, _ = self.geom.nearest_to_sphere(pw, R, p_o)
            if d - r > 0:
                continue                                  # not in collision with the object
            out = self._outward_from_inside(pb)
            if out is None:
                continue
            qb, nb = out
            cand = p_o + R @ (qb + (r + cp.sample_clearance) * nb)
            cand[2] = cp.z_push
            dd, _, _ = self.geom.nearest_to_sphere(cand, R, p_o)
            if dd - r < cp.sample_clearance - 1e-4:
                continue
            if self._acceptable(cand, x, check_clearance=False):
                return cand
        return None

    def _outward_from_inside(self, pb):
        """Nearest horizontal surface point of the part containing body point pb (or nearest part), + normal."""
        best = None
        for p in self.geom.obj.parts:
            c = np.array(p.pos)
            loc = pb[:2] - c[:2]
            if p.kind == "box":
                a, b = p.size[0], p.size[1]
                for k, (gap, nrm) in enumerate(((a - loc[0], (1, 0)), (a + loc[0], (-1, 0)),
                                                (b - loc[1], (0, 1)), (b + loc[1], (0, -1)))):
                    if best is None or abs(gap) < best[0]:
                        nb = np.array([nrm[0], nrm[1], 0.0])
                        qb = pb + nb * gap
                        best = (abs(gap), qb, nb)
            else:
                rr = np.linalg.norm(loc)
                nb = np.r_[loc / max(rr, 1e-9), 0.0] if rr > 1e-9 else np.array([1.0, 0, 0])
                gap = p.size[0] - rr
                if best is None or abs(gap) < best[0]:
                    best = (abs(gap), np.r_[c[:2] + nb[:2] * p.size[0], pb[2]], nb)
        return None if best is None else (best[1], best[2])

    def _acceptable(self, pw, x, check_clearance=True):
        cp = self.cp
        if cp.sample_cone > 0 and getattr(self, "goal_xy", None) is not None:
            po = x[IPO][:2]
            dg, ds = self.goal_xy - po, po - pw[:2]
            ng, ns = np.linalg.norm(dg), np.linalg.norm(ds)
            if ng > 0.01 and ns > 1e-6 and dg @ ds < ng * ns * np.cos(np.radians(cp.sample_cone)):
                return False
        if check_clearance:
            for b, g in enumerate([self.geom] + self.extras):     # too close to any object (Push Anything)
                sq, sp_, _, _ = body_slices(b)
                dist, _, _ = g.nearest_to_sphere(pw, quat_to_mat(x[sq] / np.linalg.norm(x[sq])), x[sp_])
                if dist <= cp.sample_clearance:
                    return False
        # obstacle_clearance >= 0: tip SURFACE -> clutter gap (pin tunings, 11-18). < 0: PA's convention as for the bodies
        # above, sample_clearance = pusher CENTRE -> object surface (generate_samples.cc ComputeSignedDistanceToPoint of
        # the sample point; 2026-12-01: was ee_radius + sample_clearance, i.e. the tip radius counted twice)
        r_e = (self.pp.ee_radius + cp.obstacle_clearance) if cp.obstacle_clearance >= 0 else cp.sample_clearance
        if any(np.linalg.norm(pw[:2] - c) <= r + r_e for c, r in self.obstacles):
            return False                                  # pusher sample inside a clutter item
        rr = np.linalg.norm(pw[:2])
        if not (cp.ws_lo[0] <= pw[0] <= cp.ws_hi[0] and cp.ws_lo[1] <= pw[1] <= cp.ws_hi[1]
                and cp.radius_lim[0] <= rr <= cp.radius_lim[1]):
            return False
        if cp.reach_min > 0:
            from ci_mpc_planner.declutter import reach_margin
            if reach_margin(float(pw[0]), float(pw[1])) < cp.reach_min:
                return False
        return all(np.linalg.norm(pw[:2] - u[:2]) > cp.unsucc_radius for u in self.unsucc)

    def _prune_buffer(self, x):
        cp = self.cp
        yaw, pxy = yaw_of(x[IQ]), x[IPO][:2]
        self.buffer = [b for b in self.buffer if np.linalg.norm(b[2] - pxy) <= cp.buffer_pos_tol and
                       abs(wrap(b[3] - yaw)) <= cp.buffer_ang_tol]

    # ------------------------------------------------------------------------------------------ evaluation
    def _evaluate(self, x, Q, R, xg):
        t_e = time.perf_counter()
        cost, plan = self._evaluate_timed(x, Q, R, xg)
        plan["eval_ms"] = (time.perf_counter() - t_e) * 1e3   # this candidate's solve + rollout ranking (wall)
        return cost, plan

    def _evaluate_timed(self, x, Q, R, xg):
        L = self.fac.build(x)
        slab = face_slab(self.fac.geom, x, self.c3.o.face_slab_margin) if self.c3.o.face_slab else None
        plan = self.c3.solve(L, x, Q, R, Q, xg, slab=slab)
        if not plan["ok"]:
            return np.inf, plan
        plan["cost_roll"] = self._rollout_cost(x, plan, Q, xg)
        return plan["cost_roll"], plan

    def _rollout_cost(self, x0, plan, Q, xg):
        """traj_eval.cc SimulatePDControlWithLCS on the fine LCS (dt / 4, built at the sample state):
        plan = GetFullSolution (x of the final QP + appended x_N, u and lam of the last projection), knots held
        (zero-order hold) over the 4 fine steps, u = Kp (p_plan - p) + Kd (v_plan - v) + u_plan, Lemke per step;
        cost on the N+1 coarse knots x_fine[4 i] with the EE blocks of Q zeroed and R = 0."""
        cp = self.cp
        if cp.rank_rollout == "qs":
            return self._rollout_cost_qs(x0, plan, Q, xg)
        res = cp.roll_resolution
        L = self.fac_fine.build(x0)
        Qo = Q.copy()
        Qo[0:3, 0:3] = 0
        Qo[10:13, 10:13] = 0
        Xp, Up = plan["X_full"], plan["U_full"]
        N = len(Up)
        kp, kd = np.array(cp.kp_roll), np.array(cp.kd_roll)
        x = Xp[0].copy()
        xgs = xg if np.ndim(xg) == 2 else None            # per-knot reference (ref_speed)
        xg = xgs[0] if xgs is not None else xg
        cost = (x - xg) @ Qo @ (x - xg)
        nb = cp.w_neighbour > 0 and len(self.obstacles) > 0
        if nb:
            if getattr(self, "_own_discs", None) is None:     # the object's own disc cover in its body frame
                from .lcs import obstacle_discs
                self._own_discs = [(np.asarray(c_), r_) for c_, r_ in obstacle_discs(self.geom.obj, 0.0, 0.0, 0.0,
                                                                                     r_min=0.004)]
            OC = np.array([c_ for c_, _ in self.obstacles])
            OR = np.array([r_ for _, r_ in self.obstacles])

            def nb_gap(xx):
                yw = yaw_of(xx[IQ])
                cy_, sy_ = np.cos(yw), np.sin(yw)
                g_ = np.inf
                for c_, r_ in self._own_discs:
                    w_ = xx[IPO][:2] + np.array([cy_ * c_[0] - sy_ * c_[1], sy_ * c_[0] + cy_ * c_[1]])
                    g_ = min(g_, float((np.linalg.norm(OC - w_, axis=1) - OR - r_).min()))
                return g_
            lim = min(cp.neighbour_band, nb_gap(x))
        qd = bool(getattr(self.fac.pp, "quasi_dynamic", False))   # self.fac: also set in the pool workers (_Evaluator)
        for i in range(N):
            for j in range(res):
                if qd:     # impedance target = planned pusher path (linear between knots); u = target - current position
                    u = Xp[i][IPE] + (j + 1) / res * (Xp[i + 1][IPE] - Xp[i][IPE]) - x[IPE]
                else:
                    u = kp * (Xp[i][IPE] - x[IPE]) + kd * (Xp[i][IVE] - x[IVE]) + Up[i]
                lam = solve_lcp(L.F, L.E @ x + L.H @ u + L.c)
                x = L.A @ x + L.B @ u + L.D @ lam + L.d
            if xgs is not None:
                xg = xgs[min(i + 1, len(xgs) - 1)]
            cost += (x - xg) @ Qo @ (x - xg)
            if nb:
                short = lim - nb_gap(x)
                if short > 0:
                    cost += cp.w_neighbour * (short / cp.neighbour_scale) ** 2
        return float(cost)

    def _rollout_cost_qs(self, x0, plan, Q, xg):
        """cp.rank_rollout = "qs" (user 2026-12-03: rank candidates with an honest rollout): the plan's pusher path through
        the de-penetrated quasi-static pusher-slider (c3plus/qs_rollout.py, src-88): the object moves ONLY by contact with
        the pusher, so a phantom forecast (pin moving without contact) earns no progress. Same cost terms as
        _rollout_cost (pusher blocks of Q zeroed, R = 0, N+1 knots); object velocity blocks zeroed (finite-difference
        velocities would charge a real push for moving); the neighbour term on the rolled-out object poses."""
        from .qs_rollout import rollout_cost as _qs_cost
        cp = self.cp
        Qv = Q.copy()
        Qv[13:19, 13:19] = 0
        if cp.rank_cost == "position":       # object position rows only (no orientation / velocity)
            keep = np.zeros(Qv.shape[0], bool)
            keep[IPO] = True
            Qv[~keep, :] = 0
            Qv[:, ~keep] = 0
        cost, X = _qs_cost(x0, np.asarray(plan["X_full"])[:, IPE], self.geom, self.pp.ee_radius, self.pp.mu_ee, Qv, xg,
                           self.pp.dt)
        if cp.w_neighbour > 0 and len(self.obstacles) > 0:
            from .lcs import obstacle_discs
            own = [(np.asarray(c_), r_) for c_, r_ in obstacle_discs(self.geom.obj, 0.0, 0.0, 0.0, r_min=0.004)]
            OC = np.array([c_ for c_, _ in self.obstacles])
            OR = np.array([r_ for _, r_ in self.obstacles])

            def nb_gap(xx):
                yw = yaw_of(xx[IQ])
                cy_, sy_ = np.cos(yw), np.sin(yw)
                return min(float((np.linalg.norm(OC - (xx[IPO][:2] + np.array([cy_ * c_[0] - sy_ * c_[1],
                                                                             sy_ * c_[0] + cy_ * c_[1]])), axis=1)
                                  - OR - r_).min()) for c_, r_ in own)
            lim = min(cp.neighbour_band, nb_gap(X[0]))
            for xx in X[1:]:
                short = lim - nb_gap(xx)
                if short > 0:
                    cost += cp.w_neighbour * (short / cp.neighbour_scale) ** 2
        return float(cost)

    def _config_cost(self, x, xg, Q):
        """Progress metric against the final goal (dairlib x_lcs_final_des), not the lookahead goal xg."""
        xg = xg.copy()
        xg[IPO][:2] = self.goal_xy
        xg[IQ] = quat_yaw(self._eff_goal_yaw(x))
        e = np.r_[x[IQ] - xg[IQ], x[IPO] - xg[IPO]]
        return float(e @ Q[3:10, 3:10] @ e)

    # ------------------------------------------------------------------------------------------ main
    def predict_x0(self, x, t):
        """ResolvePredictedEEState (use_predicted_x0_c3 / _repos: true): EE p, v from the last plan (C3 or
        reposition) at the new plan's start t + fst, clamped to cur +- 2 dt^2 / cur +- 2 dt with
        dt = min(0.1, fst). Anchoring each new plan at the previous plan, not at the measurement, keeps tracking
        errors from accumulating loop after loop. Lockstep runs have fst = 0, which would shrink the clamp to zero
        and disable this; they use nominal_solve_time for dt instead."""
        if self.last_cmd is None or self.last_cmd.mode not in ("c3", "repos"):
            return x
        c = self.last_cmd
        tq = t + self.fst
        p = np.array([np.interp(tq, c.t, c.p[:, j]) for j in range(3)])
        i = int(np.clip(np.searchsorted(c.t, tq) - 1, 0, len(c.t) - 2))
        v = (c.p[i + 1] - c.p[i]) / (c.t[i + 1] - c.t[i]) if tq < c.t[-1] else np.zeros(3)
        dt = self.cp.predict_clamp_dt or min(0.1, self.fst if self.fst > 0 else self.cp.nominal_solve_time)
        xp = x.copy()
        xp[IPE] = np.clip(p, x[IPE] - 2 * dt * dt, x[IPE] + 2 * dt * dt)
        xp[IVE] = np.clip(v, x[IVE] - 2 * dt, x[IVE] + 2 * dt)
        return xp

    def record_solve_time(self, seconds):
        a = self.cp.solve_time_alpha
        self.fst = (1 - a) * seconds + a * self.fst

    def step(self, x, t):
        t_s0 = time.perf_counter()
        cp = self.cp
        if getattr(self, "line_p0", None) is None and self.goal_xy is not None:
            self.line_p0 = np.asarray(x[IPO][:2], float).copy()
        z_meas = float(x[IPE][2])     # MEASURED tip height: the repos -> C3 height check must not use the prediction
        self._z_meas = z_meas
        x_meas = x                     # designed approach: arrival / gap / travel on the MEASURED tip (pinpush_1840)
        x = self.predict_x0(x, t) if cp.use_predicted_x0 else x   # (pinpush_1658 push 9: predicted ~11 mm while the tip was at 19 mm -> C3 started high,
                                       #  the diagonal descent landed on the pin top, 9.5 N abort; 1607 push 3 the same)
        xg = self._goal_state(x)
        Q, R = self._costs(x, xg)
        xg_eval = xg
        if cp.ref_speed > 0 and self.goal_xy is not None:
            if self.ref_p0 is None:
                self.ref_p0 = np.asarray(x[IPO][:2], float).copy()
            if self.ref_t0 is None:
                ph_, _, _ = self.geom.nearest_to_sphere(x[IPE], quat_to_mat(x[IQ] / np.linalg.norm(x[IQ])), x[IPO])
                if ph_ - self.pp.ee_radius <= cp.ref_start_gap:
                    self.ref_t0 = t
            dvec = np.asarray(self.goal_xy, float) - self.ref_p0
            Lr = float(np.linalg.norm(dvec))
            ur = dvec / max(Lr, 1e-9)
            dt_ = self.fac.pp.dt
            xg_eval = np.repeat(xg[None, :], self.c3.o.N + 1, axis=0)
            for k_ in range(self.c3.o.N + 1):
                s_ = 0.0 if self.ref_t0 is None else min(cp.ref_speed * (t - self.ref_t0 + k_ * dt_), Lr)
                pr = self.ref_p0 + s_ * ur
                xg_eval[k_][IPO][:2] = pr
                xg_eval[k_][IPE][:2] = pr
            self.ref_now = xg_eval[0][IPO][:2].copy()
        self._prune_buffer(x)

        cands = [x[IPE].copy()]
        tags = ["curr"]
        if self.mode == "repos" and self.repos_target is not None:
            cands.append(self.repos_target.copy())
            tags.append("target")
        n_new = cp.n_samples_c3 if self.mode == "c3" else cp.n_samples_repos
        if getattr(self, "first_decision", False):
            n_new = max(n_new, cp.n_samples_first)
        for _ in range(n_new):
            s = self._sample_point(x)
            if s is not None:
                cands.append(s)
                tags.append("new")
        if self.mode == "c3" and self.buffer:
            # a buffered spot is world-fixed; re-check it against the CURRENT object pose like a new sample
            # (pinpush_1457 push 5: the cheapest candidate was a buffer spot 1.0 mm INSIDE the pin outline after the
            # pin had moved; the reposition descended onto the pin, 15.2 N abort)
            self.buffer = [b_ for b_ in self.buffer if self._acceptable(b_[0], x)]
        if self.mode == "c3" and self.buffer:
            b = min(self.buffer, key=lambda b: b[1])
            if np.linalg.norm(b[0] - x[IPE]) > 1e-3:
                cands.append(b[0].copy())
                tags.append("buffer")

        xss = []
        R_o = quat_to_mat(x[IQ] / np.linalg.norm(x[IQ]))
        for k, pe in enumerate(cands):
            xs = x.copy()
            xs[IPE] = pe
            if cp.repos_eval_contact >= 0 and k > 0:      # score the candidate as if the approach reached contact
                phi, _, nrm = self.geom.nearest_to_sphere(pe, R_o, x[IPO])
                gap = phi - self.pp.ee_radius
                if 0 < gap <= cp.repos_eval_contact_max:
                    shift = (gap + cp.repos_eval_contact) * np.array([nrm[0], nrm[1], 0.0])
                    xs[IPE] = pe + shift
            xss.append(xs)
        x_curr_c = None
        if cp.repos_eval_contact >= 0 and cp.repos_eval_contact_curr:
            phi, _, nrm = self.geom.nearest_to_sphere(x[IPE], R_o, x[IPO])
            gap = phi - self.pp.ee_radius
            if 0 < gap <= cp.repos_eval_contact_max:
                x_curr_c = x.copy()
                x_curr_c[IPE] = x[IPE] + (gap + cp.repos_eval_contact) * np.array([nrm[0], nrm[1], 0.0])
        t_e0 = time.perf_counter()
        if self.extras and cp.multi_scope == "current" and self.pool is not None:
            # candidates single-object in the pool (fair comparison incl. the current contact), the executed plan of the
            # current contact multi-object here, in parallel
            nx1 = 19
            Q1, xg1 = Q[:nx1, :nx1], (xg_eval[..., :nx1])
            xs_all = xss + ([x_curr_c] if x_curr_c is not None else [])
            try:
                futs = [self.pool.submit(_worker_eval, self.c3.o, self.obstacles, [], xs_[:nx1], Q1, R, xg1)
                        for xs_ in xs_all]
                multi0 = self._evaluate(xss[0], Q, R, xg_eval)
                evals = [f_.result() for f_ in futs]
                evals[0] = (evals[0][0], multi0[1])      # rank by the single-object cost, execute the multi-object plan
            except Exception as e:                       # noqa: BLE001
                print(f"SamplingC3: multi_scope current failed ({e!r}), evaluating all multi-object", flush=True)
                evals = list(self._evaluate_all(xs_all, Q, R, xg_eval))
        else:
            evals = list(self._evaluate_all(xss + ([x_curr_c] if x_curr_c is not None else []), Q, R, xg_eval))
        t_e1 = time.perf_counter()
        curr_c = evals.pop()[0] if x_curr_c is not None else None
        costs, plans = [], []
        for (c, plan), tag in zip(evals, tags):
            if tag == "target" and self.repos_finished:
                c += cp.finished_repos_cost
            costs.append(c)
            plans.append(plan)
        costs = np.array(costs)
        if cp.exec_pin_motion and cp.exec_filter_candidates:
            # the executor's physics in the candidate scoring too: a candidate whose planned pin motion would need
            # PULLING from that tip position cannot be executed (pinpush_1658 push 2: the sampler kept choosing positions
            # in front of the pin, 44 'infeasible side' switches in 51 s) -> it only wins if nothing else is pushable
            for i in range(1, len(costs)):
                if (np.isfinite(costs[i]) and isinstance(plans[i], dict) and "X" in plans[i]
                        and self._pin_motion_path(xss[i], plans[i]) is None):
                    costs[i] += cp.finished_repos_cost
        if len(cp.policy_s):
            costs = costs * np.exp(-np.array([float(np.dot(cp.policy_s, self._sel_features(x, xg, pe))) for pe in cands]))
        # buffer: every non-current candidate (dairlib keeps them with the object pose they were scored at)
        for pe, c, tag in zip(cands[1:], costs[1:], tags[1:]):
            if np.isfinite(c) and tag != "target":
                self.buffer.append((pe, c, x[IPO][:2].copy(), yaw_of(x[IQ])))
        self.buffer = self.buffer[-cp.buffer_size:]

        curr = costs[0] if curr_c is None else curr_c
        others = np.arange(1, len(costs))
        ib = int(others[np.argmin(costs[1:])]) if len(others) else 0
        best = costs[ib] if len(others) else np.inf
        ctg = None
        if cp.ctg_score and self.mode == "c3" and len(others):
            ctg, rolls_ = self._ctg_values(x, cands)
            self.ctg_exhausted = (rolls_[0][1] - rolls_[0][2]) < 0.001      # the current contact predicts < 1 mm
            ctg = np.where(np.isfinite(costs), ctg, np.inf)          # samples C3 could not plan from stay excluded
            ib = int(others[np.argmin(ctg[1:])])
            self.last_ctg = ctg
        prev_mode = self.mode
        reason = ""
        f_c3r, f_rc3, f_rr = ((cp.c3_to_repos_frac, cp.repos_to_c3_frac, cp.repos_to_repos_frac) if self.crossed
                              else (cp.c3_to_repos_frac_pos, cp.repos_to_c3_frac_pos, cp.repos_to_repos_frac_pos))

        cfg = self._config_cost(x, xg, Q)
        if self.mode == "approach":
            pass                                      # designed approach: handled below, no C3+ switching meanwhile
        elif self.mode == "c3":
            self.progress.append(cfg, getattr(self, "exec_clock", None))
            prog_fail = False
            if self.progress.full():
                c_old = self.progress.old()
                prog_fail = (cfg - c_old) / max(c_old, 1e-12) > -cp.progress_drop
            pm = self._pin_motion_path(x, plans[0]) if cp.exec_pin_motion else None
            self.n_infeasible = (self.n_infeasible + 1) if (cp.exec_pin_motion and pm is None) else 0
            f_inf = cp.exec_pin_motion and self.n_infeasible >= cp.exec_infeasible_n
            # designed approach: C3+'s samples are not where it would go (the module picks the standoff), so 'a sample
            # is cheaper' is no reason to leave; only observed lack of progress is (Isaac-settings check 11-24: 366
            # cheaper-sample switches -> ~75 approach / contact cycles per push, 62 vs 100 % reached)
            # close_gap: after an approach to contact only observed lack of progress may end the phase, for one full
            # progress window (gap_fake 12-03: 19 of 21 contacts left by 'cheaper sample' after p50 0.3 s: the curr
            # cost jumps once the planner sees the tip AT the pin, so the cost comparison undid every approach)
            hold = False
            if cp.close_gap and getattr(self, "cg_hold", False):
                if self.progress.full():
                    self.cg_hold = False
                else:
                    hold = True
            ctg_sw = None
            if ctg is not None:                       # rollout cost-to-go decides (seconds, additive hysteresis)
                ctg_sw = bool(ctg[0] > ctg[ib] + cp.ctg_hyst or (self.ctg_exhausted and np.isfinite(ctg[ib])))
            f_cheap = c3_leave_on_cost(curr, best, f_c3r, hold=hold, ctg_switch=ctg_sw,
                                       approach_designed=cp.approach_designed,
                                       switch_on_infeasible=cp.switch_on_infeasible)
            if prog_fail:
                reason = "progress"
            elif f_inf:
                reason = "infeasible side"
                self.n_infeasible = 0
            elif f_cheap:
                reason = "cheaper sample"
            if len(cp.policy_c):
                c_old_ = self.progress.old() if self.progress.full() else cfg
                Fc = np.array([1.0, float(f_cheap), float(prog_fail), float(f_inf),
                               _rel_margin(curr, best),
                               (cfg - c_old_) / max(c_old_, 1e-12), self._push_cos(x, plans[0]), self._gap10(x),
                               self._t_mode(t) / 10.0, self._pin_speed(t) / 0.01])
                # NaN guard (ci-mpc-45, 2026-11-24): an inf current cost made the margin inf/inf = NaN, and 0 * NaN
                # poisoned the whole score ('NaN > 0' False: no switch where the hand rules' progress rule fired)
                # logged reason (ci-mpc-45 11-25): the hand rule's own reason when one also fired, 'policy' only for a
                # switch the hand rules would not have made (with the hand-rule weights every switch keeps its reason)
                hand_reason = reason
                fire = float(np.dot(cp.policy_c, np.nan_to_num(Fc, posinf=1.0, neginf=-1.0))) > 0
                reason = (hand_reason or "policy") if fire else ""
                if reason:
                    self.n_infeasible = 0
            if reason and len(others):
                self.mode = "repos"
                self.repos_target = cands[ib].copy()
                self.repos_finished = False
                if tags[ib] == "buffer":
                    self.buffer = [b for b in self.buffer if np.linalg.norm(b[0] - cands[ib]) > 1e-9]
        else:
            bad = False
            if cp.repos_target_check and self.repos_target is not None and "target" in tags:
                dist, _, _ = self.geom.nearest_to_sphere(np.asarray(self.repos_target, float),
                                                         quat_to_mat(x[IQ] / np.linalg.norm(x[IQ])), x[IPO])
                bad_now = dist <= cp.sample_clearance - cp.repos_check_margin
                self.n_target_bad = getattr(self, "n_target_bad", 0) + 1 if bad_now else 0
                bad = self.n_target_bad >= cp.repos_check_n
            if bad:
                self.n_target_bad = 0
                # the object moved onto / next to the target: drop it, pick the best valid new sample (or keep if none)
                new_ = [i for i in others if tags[i] != "target" and np.isfinite(costs[i])]
                if new_:
                    ib = int(new_[np.argmin(costs[new_])])
                    self.repos_target = cands[ib].copy()
                    self.repos_finished = False
                    reason = "target invalid"
            if "target" in tags:
                it = tags.index("target")
                repos_cost = costs[it]
                new = [i for i in others if i != it]
                if new:
                    ib = int(new[np.argmin(costs[new])])
                    best = costs[ib]
                if not new or repos_cost < best + f_rr * repos_cost:
                    ib, best = it, repos_cost
                else:
                    best += f_rr * repos_cost
                    self.repos_target = cands[ib].copy()
                    self.repos_finished = False
            # executor: start pushing only where the planned pin motion is pushable (pinpush_1749: 25 of 37 repos -> C3
            # switches started at unpushable positions -> 'infeasible side' within 3 solves -> repos again)
            push_ok = (not (cp.exec_pin_motion and cp.exec_switch_pushable)) or self._pin_motion_path(x, plans[0]) is not None
            # designed approach: it decides the handover when it has a standoff; without one, C3+'s own rule applies
            # (app1 11-24: blocking it forever kept the tip hovering for 90 s on every push)
            rule_rc3 = push_ok and best > curr + f_rc3 * best and not (
                cp.approach_designed and getattr(self, "app_dir", None) is not None)
            if len(cp.policy_r):
                Fr = np.array([1.0, float(rule_rc3), self._push_cos(x, plans[0]),
                               _rel_margin(best, curr), self._gap10(x),
                               self._t_mode(t) / 10.0])
                rule_rc3 = float(np.dot(cp.policy_r, np.nan_to_num(Fr, posinf=1.0, neginf=-1.0))) > 0
            if rule_rc3 and (not cp.ee_z_close or
                                                                  x[IPE][2] < cp.z_push + cp.c3_min_clearance
                                                                  and (not cp.c3_z_measured
                                                                       or z_meas < cp.z_push + cp.c3_min_clearance)):
                self.mode = "c3"
                self.unsucc.append(x[IPE].copy())
                self.progress.clear()
                reason = "at target"
            if self.mode == "repos" and self.repos_target is None:     # first decision (start_repos): go to the best
                if len(others):
                    self.repos_target = cands[ib].copy()
                    self.repos_finished = False
                    reason = reason or "first contact"
                else:                                                     # no valid sample: push from here
                    self.mode = "c3"
                    self.progress.clear()
        if cp.approach_designed:
            reason = self._approach_step(x, x_meas, t, z_meas) or reason
        elif cp.close_gap:
            reason = self._close_gap_step(x_meas, prev_mode) or reason
        self.first_decision = False
        if self.mode != prev_mode or self.t_mode0 is None:
            self.t_mode0 = t
        self.obj_hist.append((t, x[IPO][:2].copy()))
        cmd = self._command(x, t, plans[0])
        cmd.info.update(dict(costs=costs, tags=tags, cands=np.array(cands), curr=curr, best=best,
                             mode_prev=prev_mode, reason=reason, xg=xg, crossed=self.crossed, cfg_cost=cfg,
                             ref=None if getattr(self, "ref_now", None) is None else self.ref_now.tolist(),
                             solve_ms=np.array([p.get("time", np.nan) for p in plans]) * 1e3))
        p0 = plans[0]
        t_end = time.perf_counter()
        cmd.info["timing"] = dict(                     # S1 cycle log (2026-12-10); wall times [ms]
            wall_ms=(t_end - t_s0) * 1e3, eval_wall_ms=(t_e1 - t_e0) * 1e3,
            sample_rank_ms=((t_e0 - t_s0) + (t_end - t_e1)) * 1e3, n_samples=len(plans),
            sample_wall_ms=[float(p.get("eval_ms", np.nan)) for p in plans],
            admm_rounds=int(p0.get("admm_rounds", self.c3.o.admm_iter)), osqp_iters=list(p0.get("qp_iters", [])),
            final_qp_ms=float(p0["qp_ms"][-1]) if p0.get("qp_ms") else float("nan"),
            warm_start=bool(p0.get("warm_start", False)), eval_workers=int(cp.eval_workers),
            **_margin_cols(plans))
        return cmd

    # ---- features of the learned decision rule
    def _push_cos(self, x, plan):
        """cos of the angle between the planned pin displacement and the contact normal (1 = straight push, <0 = pull)."""
        try:
            X = np.asarray(plan["X"])
            _, pt, n = self.geom.nearest_to_sphere(x[IPE], quat_to_mat(x[IQ] / np.linalg.norm(x[IQ])), x[IPO])
            n = np.asarray(n, float)[:2]
            d = X[-1][IPO][:2] - x[IPO][:2]
            nn, nd = float(np.linalg.norm(n)), float(np.linalg.norm(d))
            return float(d @ n / (nn * nd)) if nn > 1e-9 and nd > 1e-5 else 0.0
        except Exception:
            return 0.0

    def _ctg_roll(self, x0, pe, goal_xy):
        """rollout of one contact: (push time, start distance, closest distance to the goal)."""
        cp = self.cp
        x = np.asarray(x0, float).copy()
        x[IPE] = pe
        R0 = quat_to_mat(x[IQ] / np.linalg.norm(x[IQ]))
        phi0, _, n0 = self.geom.nearest_to_sphere(x[IPE], R0, x[IPO])
        gap0 = phi0 - self.pp.ee_radius
        if gap0 > 0:                                    # start in contact (as the samples are scored)
            n0 = np.array([n0[0], n0[1], 0.0]) / max(np.linalg.norm(np.asarray(n0)[:2]), 1e-9)
            x[IPE] = x[IPE] + (gap0 + 0.0005) * n0
        g = np.asarray(goal_xy, float)
        d0 = best = float(np.linalg.norm(x[IPO][:2] - g))
        dt, t, stall = self.fac.pp.dt, 0.0, 0
        nb = 1 + len(self.extras)
        while t < cp.ctg_tmax and best > cp.pos_tol:
            u = np.r_[g - x[IPO][:2], 0.0]
            u *= cp.ctg_v * dt / max(np.linalg.norm(u), 1e-9)
            L = self.fac.build(x)
            lam = solve_lcp(L.F, L.E @ x + L.H @ u + L.c)
            x = L.A @ x + L.B @ u + L.D @ lam + L.d
            for b_ in range(nb):
                sq = body_slices(b_)[0]
                x[sq] /= np.linalg.norm(x[sq])
            t += dt
            d = float(np.linalg.norm(x[IPO][:2] - g))
            if d < best - 1e-4:
                best, stall = d, 0
            else:
                stall += 1
                if stall >= 4:
                    break
        return t, d0, best

    def _ctg_values(self, x, cands):
        """cycle values V_k of the contacts (k 0 = current tip, travel 0; k > 0 = samples, travel ctg_repos)."""
        cp = self.cp
        rolls = [self._ctg_roll(x, pe, self.goal_xy) for pe in cands]
        rate = [((d0 - d1) / (cp.ctg_repos + t_), t_, d0 - d1) for t_, d0, d1 in rolls]
        k = int(np.argmax([r_[0] for r_ in rate]))
        p_s, t_s = max(rate[k][2], 1e-4), rate[k][1]
        vals = []
        for i, (t_, d0, d1) in enumerate(rolls):
            v = t_ + (0.0 if d1 <= cp.pos_tol else d1 / p_s * (cp.ctg_repos + t_s))
            vals.append(v + (cp.ctg_repos if i > 0 else 0.0))
        return np.array(vals), rolls

    def _sel_features(self, x, xg, pe):
        """features of a candidate tip position pe for the learned selection (policy_s)."""
        po, pg = np.asarray(x[IPO][:2], float), np.asarray(xg[IPO][:2], float)
        a_, b_ = np.asarray(pe[:2], float) - po, po - pg
        cs = float(a_ @ b_ / (np.linalg.norm(a_) * np.linalg.norm(b_) + 1e-9))
        phi, _, _ = self.geom.nearest_to_sphere(np.asarray(pe, float), quat_to_mat(x[IQ] / np.linalg.norm(x[IQ])), x[IPO])
        gap = float(phi - self.pp.ee_radius)
        travel = float(np.linalg.norm(np.asarray(pe[:2], float) - np.asarray(x[IPE][:2], float)))
        return np.array([cs, gap / 0.01, travel / 0.1])

    def _gap10(self, x):
        dist, _, _ = self.geom.nearest_to_sphere(x[IPE], quat_to_mat(x[IQ] / np.linalg.norm(x[IQ])), x[IPO])
        return float(np.clip((dist - self.pp.ee_radius) / 0.01, -1.0, 3.0))

    def _t_mode(self, t):
        return 0.0 if getattr(self, "t_mode0", None) is None else float(t - self.t_mode0)

    def _pin_speed(self, t):
        h = getattr(self, "obj_hist", None)
        if not h or len(h) < 2:
            return 0.0
        old = next(((tt, p) for tt, p in h if t - tt <= 1.0), h[0])
        return float(np.linalg.norm(h[-1][1] - old[1]) / max(h[-1][0] - old[0], 1e-3))

    def _pin_motion_path(self, x, plan):
        """Tip set-points (N, 3) that carry the contact anchor with the PLANNED pin pose per knot, or None when the
        planned pin motion cannot be pushed from the current side (needs pulling) or the plan does not move the pin."""
        cp = self.cp
        X = np.asarray(plan["X"])
        g = self.geom
        R0 = quat_to_mat(x[IQ] / np.linalg.norm(x[IQ]))
        _, pt, n = g.nearest_to_sphere(x[IPE], R0, x[IPO])
        n = np.asarray(n, float).copy()
        n[2] = 0.0
        nn = float(np.linalg.norm(n))
        if nn < 1e-9:
            return None
        n /= nn
        disp = X[-1][IPO][:2] - x[IPO][:2]
        along = float(disp @ n[:2])
        if along < cp.exec_min_push:                      # pin would have to move toward / along the tip: pulling
            return None
        if cp.exec_push_cone_deg > 0 and along < float(np.linalg.norm(disp)) * np.cos(np.radians(cp.exec_push_cone_deg)):
            return None                                   # planned motion outside the push cone of this side
        anchor_w = np.asarray(pt, float) - n * (self.pp.ee_radius - cp.exec_press)
        y0 = yaw_of(x[IQ])
        c0, s0 = np.cos(y0), np.sin(y0)
        rel = anchor_w[:2] - x[IPO][:2]
        b = np.array([c0 * rel[0] + s0 * rel[1], -s0 * rel[0] + c0 * rel[1]])     # anchor in the pin's body frame
        P = np.zeros((len(X), 3))
        for k in range(len(X)):
            yk = yaw_of(X[k][IQ])
            ck, sk = np.cos(yk), np.sin(yk)
            P[k, :2] = X[k][IPO][:2] + np.array([ck * b[0] - sk * b[1], sk * b[0] + ck * b[1]])
        if cp.exec_approach_speed > 0:
            tip = x[IPE][:2]
            d0 = float(np.linalg.norm(P[0, :2] - tip))
            if d0 > 1e-4:
                for k in range(len(P)):
                    a_ = min(1.0, cp.exec_approach_speed * (k + 1) * self.pp.dt / d0)
                    P[k, :2] = (1.0 - a_) * tip + a_ * P[k, :2]
        if cp.exec_max_speed > 0:                          # no knot step faster than exec_max_speed (direction kept)
            prev, lim = x[IPE][:2].copy(), cp.exec_max_speed * self.pp.dt
            for k in range(len(P)):
                st = P[k, :2] - prev
                ns = float(np.linalg.norm(st))
                if ns > lim:
                    P[k, :2] = prev + st * (lim / ns)
                prev = P[k, :2].copy()
        P[:, 2] = cp.z_push
        return P

    # ---- designed approach (problem 2)
    def _designed_standoff(self, x):
        """(standoff point (3,), approach direction (2,)) behind the push face, or None."""
        cp = self.cp
        R = quat_to_mat(x[IQ] / np.linalg.norm(x[IQ]))
        p_o = x[IPO]
        d = np.asarray(self.goal_xy, float) - p_o[:2]
        nd = float(np.linalg.norm(d))
        if nd < 1e-6:
            return None
        d /= nd
        cand = []
        for f in self.faces:
            if f[0] != "plane":
                continue
            _, c, n, _half, _w = f
            nw = (R @ np.asarray(n, float))[:2]
            nn = float(np.linalg.norm(nw))
            if nn < 1e-9:
                continue
            nw /= nn
            score = -float(nw @ d)                    # 1 = pushing on this face moves the pin straight to the goal
            if score >= cp.approach_cone:
                cand.append((score, (p_o + R @ np.asarray(c, float))[:2], nw))
        tw = lambda nw: np.array([-nw[1], nw[0]])           # noqa: E731  face tangent
        for score, cw, nw in sorted(cand, key=lambda c_: -c_[0]):
            for lat in (0.0, 0.003, -0.003):
                for k in (1.0, 0.8, 1.4, 1.8):
                    pw = np.r_[cw + lat * tw(nw) + nw * (self.pp.ee_radius + k * cp.standoff_dist), cp.z_push]
                    if self._standoff_valid(pw, x):
                        return pw, -nw
        return None

    def _standoff_valid(self, pw, x):
        """Only what the design specifies (NOT the C3+ sampler's clearance: Isaac's sample_clearance 12 mm rejected every
        derived 3 mm standoff, app1 11-24): inside the workspace / reach, the tip outside the pushed pin, and
        standoff_clear from every other pin."""
        cp = self.cp
        rr = float(np.linalg.norm(pw[:2]))
        if not (cp.ws_lo[0] <= pw[0] <= cp.ws_hi[0] and cp.ws_lo[1] <= pw[1] <= cp.ws_hi[1]
                and cp.radius_lim[0] <= rr <= cp.radius_lim[1]):
            return False
        dist, _, _ = self.geom.nearest_to_sphere(pw, quat_to_mat(x[IQ] / np.linalg.norm(x[IQ])), x[IPO])
        if dist - self.pp.ee_radius < 0.5 * cp.standoff_dist:
            return False
        return self._clear_of_others(pw, cp.standoff_clear)

    def _clear_of_others(self, pw, clear):
        """tip surface at pw keeps `clear` from every obstacle disc (the other pins)."""
        return all(np.linalg.norm(pw[:2] - np.asarray(c)) - r - self.pp.ee_radius >= clear for c, r in self.obstacles)

    def _close_gap_step(self, x_meas, prev_mode):
        """cp.close_gap: after a repos (C3+'s own target), approach the measured pin until contact, then C3."""
        cp = self.cp
        if self.mode not in ("approach",) and not (self.mode == "c3" and prev_mode == "repos"):
            return ""
        dist, _pt, n = self.geom.nearest_to_sphere(x_meas[IPE], quat_to_mat(x_meas[IQ] / np.linalg.norm(x_meas[IQ])),
                                                   x_meas[IPO])
        gap = float(dist - self.pp.ee_radius)
        tip = np.asarray(x_meas[IPE][:2], float)
        d = np.asarray(n, float)[:2]
        nd = float(np.linalg.norm(d))
        if self.mode == "c3":                         # a repos just ended: start the approach if not in contact
            if gap <= cp.close_gap_target + 0.0005 or nd < 1e-9:
                return ""
            self.mode = "approach"
            self.app_dir = d / nd
            self.app_p0, self.app_gap0 = tip.copy(), gap
            return "close gap"
        if nd > 1e-9:                                 # re-aim at the measured pin every step
            self.app_dir = d / nd
        if gap <= cp.close_gap_target or float(np.linalg.norm(tip - self.app_p0)) >= self.app_gap0 + cp.close_gap_extra:
            self.mode = "c3"
            self.progress.clear()
            self.cg_hold = True
            return "contact" if gap <= cp.close_gap_target else "contact (travel)"   # travel limit: gap still open
        return ""

    def _approach_step(self, x, x_meas, t, z_meas):
        """Update the designed approach; returns a reason string on a phase change.
        x = predicted state (standoff choice), x_meas = measured state: the arrival at the standoff, the gap and the
        travel use the MEASURED tip. pinpush_1840 (2026-11-24): with the predicted tip (= the last command at t + fst,
        clamped to measured +- 2 dt^2, dt = min(0.1, fst ~40 ms) -> ~3 mm) the approach set-point ran up to ~3 mm ahead
        of the lagging real tip and 'contact' was declared
        at a measured gap of 3.4-4.4 mm in 20/20 approaches -> C3 out of contact planned 0 mm -> progress repos loop."""
        cp = self.cp
        tip = x_meas[IPE][:2]
        if self.mode == "repos":
            so = self._designed_standoff(x)
            if so is None:
                self.app_dir = None
            if so is not None:
                if self.repos_target is None or np.linalg.norm(so[0][:2] - self.repos_target[:2]) > 0.004:
                    self.repos_target = so[0].copy()
                    self.repos_finished = False
                self.app_dir = so[1]
            if (getattr(self, "app_dir", None) is not None and self.repos_target is not None
                    and np.linalg.norm(tip - self.repos_target[:2]) < 0.002 and z_meas < cp.z_push + 0.003):
                self.mode = "approach"
                self.app_p0 = tip.copy()
                return "approach"
        elif self.mode == "approach":
            dist, _, _ = self.geom.nearest_to_sphere(x_meas[IPE], quat_to_mat(x_meas[IQ] / np.linalg.norm(x_meas[IQ])),
                                                     x_meas[IPO])
            gap = float(dist - self.pp.ee_radius)
            travelled = float(np.linalg.norm(tip - self.app_p0))
            if gap <= cp.approach_gap or travelled >= 1.8 * cp.standoff_dist + 0.008:
                self.mode = "c3"
                self.progress.clear()
                return "contact"
        return ""

    def _command(self, x, t, plan_curr):
        """N knots x_sol[0..N-1] at t + filtered_solve_time + i dt (planar_demo: z = z_height); forces u_sol[i].
        Repos: piecewise-linear knots, zero force (here f = m_ee g so the OSC feed-forward J^T (f - m_ee g) = 0)."""
        cp, dt = self.cp, self.pp.dt
        N = self.c3o.N
        tk = t + self.fst + dt * np.arange(N)
        if self.mode == "approach":                  # straight into the push face at approach_speed (runner: repos)
            k_ = np.arange(1, N + 1)[:, None]
            P = np.c_[x[IPE][:2] + self.app_dir * cp.approach_speed * dt * k_, np.full(N, cp.z_push)]
            F = np.zeros((N, 3))
            F[:, 2] = self.pp.m_ee * 9.81
            cmd = Command("repos", tk, P, F, {"plan": plan_curr, "phase": "approach"})
            self.last_cmd = cmd
            return cmd
        if self.mode == "c3":
            P = plan_curr["X"][:N, IPE].copy()
            P[:, 2] = cp.z_push
            if cp.exec_pin_motion:
                Pm = self._pin_motion_path(x, plan_curr)
                if Pm is not None:
                    P = Pm[:N]
            if cp.c3_vertical_first > 0 and getattr(self, "_z_meas", x[IPE][2]) > cp.z_push + cp.c3_vertical_first:
                P[:, :2] = x[IPE][:2]                      # still above push height: straight down first
            cmd = Command("c3", tk, P, plan_curr["U"][:N].copy(), {"plan": plan_curr})
        else:
            P = self._repos_path(x[IPE], self.repos_target, N)
            if np.linalg.norm(P[1] - self.repos_target) < 1e-4:
                self.repos_finished = True
            F = np.zeros((N, 3))
            F[:, 2] = self.pp.m_ee * 9.81
            cmd = Command("repos", tk, P, F, {"plan": plan_curr})
        self.last_cmd = cmd
        return cmd

    def _repos_path(self, ee, target, K):
        cp = self.cp
        step = cp.repos_speed * self.pp.dt
        if np.linalg.norm(target[:2] - ee[:2]) < cp.repos_straight_xy:
            if cp.repos_vertical_descent and ee[2] > target[2] + 0.005:
                # over at the current height, then straight down (pinpush_1749 push 4: the straight line from ~25 mm
                # down to a nearby target drifted 2-4 mm sideways per step beside the pin and landed on its edge)
                wps = [ee, np.r_[target[:2], ee[2]], target]
            else:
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
        out = np.array(out)
        if len(wps) == 4:          # only the lift-over-lower path (not the short over-then-down one: its final descent
            out[:, 2] = np.maximum(out[:, 2], cp.repos_zmin)   # must reach the target; 52301d5 clamped it -> pinpush_1837 hovered)
        return out


# ---------------------------------------------------------------------------------------------- candidate pool
def face_slab(geom, x, margin=0.0):
    """(a, lo, hi) for C3Plus.solve(slab=...): the pusher's tangential offset from the object centre, s = t . (p_ee -
    p_obj), stays within the face (box part side) its nearest point lies on, t = that face's horizontal tangent at x.
    The interval always contains the current s (feasible at knot 1). None for cylinder parts / degenerate cases."""
    R = quat_to_mat(x[IQ] / np.linalg.norm(x[IQ]))
    p_o, p_e = x[IPO], x[IPE]
    cl = R.T @ (p_e - p_o)
    best = None
    for part in geom.obj.parts:
        if part.kind != "box":
            continue
        loc = cl - np.array(part.pos)
        sz = np.array(part.size)
        q = np.clip(loc, -sz, sz)
        dist = np.linalg.norm((loc - q)[:2])
        if best is None or dist < best[0]:
            best = (dist, part, loc, sz)
    if best is None:
        return None
    _, part, loc, sz = best
    over = np.abs(loc[:2]) - sz[:2]                  # > 0: beyond that pair of faces
    nax = int(np.argmax(over))                       # the face the pusher faces (end face: x, side: y)
    tax = 1 - nax
    tb = np.zeros(3)
    tb[tax] = 1.0
    t = (R @ tb)[:2]
    t /= max(np.linalg.norm(t), 1e-9)
    c = np.array(part.pos)
    e1, e2 = c.copy(), c.copy()
    e1[tax] -= sz[tax] - margin
    e2[tax] += sz[tax] - margin
    s1, s2 = sorted((float(t @ (R @ e1)[:2]), float(t @ (R @ e2)[:2])))
    s0 = float(t @ (p_e - p_o)[:2])
    a = np.zeros(len(x))                             # multi-object states are longer than NX
    a[IPE.start:IPE.start + 2] = t
    a[IPO.start:IPO.start + 2] = -t
    return a, min(s1, s0), max(s2, s0)


class _Evaluator:
    """the part of SamplingC3 a candidate evaluation needs (LCS factories, C3 solver, params), for pool workers"""
    _evaluate = SamplingC3._evaluate
    _evaluate_timed = SamplingC3._evaluate_timed         # _evaluate wraps it (timing, 2026-12-10)
    _rollout_cost = SamplingC3._rollout_cost
    _rollout_cost_qs = SamplingC3._rollout_cost_qs      # cp.rank_rollout = "qs" (without it the pool failed -> serial)

    def __init__(self, fac, fac_fine, c3, cp):
        self.fac, self.fac_fine, self.c3, self.cp = fac, fac_fine, c3, cp
        self.geom, self.pp = fac.geom, fac.pp             # read by _rollout_cost_qs


_W = {}


def _worker_init(fac, fac_fine, c3, cp):
    if getattr(c3.o, "x_from_rollout", False):
        c3.relin = fac.build              # the worker's own factory (the one its set_extras / obstacles update)
    _W["ev"] = _Evaluator(fac, fac_fine, c3, cp)


def _worker_ping():
    return os.getpid()


def _margin_cols(plans):
    """final-QP zero-test margin over this step's C3 solves (c3plus.final_margin): fm_min_nonzero = min over solves,
    fm_max_sub = max, fm_near = solves with a real force within 3x of the threshold, fm_n = solves with a margin;
    fm0_* = the executed (current) plan's own solve."""
    ms = [p.get("final_margin") for p in plans if isinstance(p, dict) and p.get("final_margin")]
    nz = [m["min_nonzero"] for m in ms if np.isfinite(m["min_nonzero"])]
    sb = [m["max_sub"] for m in ms if np.isfinite(m["max_sub"])]
    m0 = plans[0].get("final_margin") if isinstance(plans[0], dict) else None
    return dict(fm_min_nonzero=min(nz) if nz else float("nan"), fm_max_sub=max(sb) if sb else float("nan"),
                fm_near=int(sum(m["near"] for m in ms)), fm_n=len(ms),
                fm0_min_nonzero=m0["min_nonzero"] if m0 else float("nan"), fm0_max_sub=m0["max_sub"] if m0 else float("nan"))


def c3_leave_on_cost(curr, best, frac, hold=False, ctg_switch=None, approach_designed=False,
                     switch_on_infeasible=False):
    """C3 mode: leave for the best sample on cost? Order as before 12-10: the released relative rule (not with a designed
    approach), off during the close_gap hold, replaced by the rollout cost-to-go rule when given (cp.ctg_score), and
    with switch_on_infeasible an infeasible current plan (inf cost, finite best) always switches. ONLY that case: the
    first version re-tested the whole rule there and so ended every close_gap hold on any cheaper sample."""
    f = c3_cost_switch(curr, best, frac) and not approach_designed
    if hold:
        f = False
    if ctg_switch is not None:
        f = bool(ctg_switch) and not approach_designed
    if switch_on_infeasible and not approach_designed and not f and not np.isfinite(curr) and np.isfinite(best):
        f = True
    return f


def c3_cost_switch(curr, best, frac, switch_on_infeasible=False):
    """C3 -> repos on cost with relative hysteresis: the released rule curr > best + frac * curr (dairlib
    sampling_based_c3_controller.cc). switch_on_infeasible: an infeasible (inf) current cost switches to any finite best
    (the released rule gives inf > inf = False there)."""
    if switch_on_infeasible and not np.isfinite(curr) and np.isfinite(best):
        return True
    return bool(curr > best + frac * curr)


class _Progress:
    """progress window of the C3 -> repos rule: the last progress_loops config costs (default; = the old
    deque(maxlen=progress_loops)), or with window_s > 0 the costs over window_s seconds of executed pushing (clock =
    SamplingC3.exec_clock): full() once the oldest kept entry is >= window_s old, old() = its cost."""

    def __init__(self, loops, window_s=0.0):
        self.loops, self.window, self.q = int(loops), float(window_s), deque()

    def clear(self):
        self.q.clear()

    def __len__(self):
        return len(self.q)

    def append(self, cost, clock=None):
        if self.window > 0:
            assert clock is not None, "progress_window_s needs SamplingC3.exec_clock"
            self.q.append((float(clock), cost))
            while len(self.q) >= 2 and self.q[-1][0] - self.q[1][0] >= self.window:
                self.q.popleft()                    # keep the newest entry that is still >= window old
        else:
            self.q.append((None, cost))
            while len(self.q) > self.loops:
                self.q.popleft()

    def full(self):
        if self.window > 0:
            return len(self.q) >= 2 and self.q[-1][0] - self.q[0][0] >= self.window
        return len(self.q) == self.loops

    def old(self):
        return self.q[0][1]


def _worker_eval(c3o, obstacles, extras, xs, Q, R, xg):
    ev = _W["ev"]
    ev.c3.o = c3o
    ev.fac.obstacles = ev.fac_fine.obstacles = obstacles
    ev.obstacles = obstacles                         # the rollout's neighbour term (w_neighbour) reads these
    ev.fac.extras = ev.fac_fine.extras = extras
    return ev._evaluate(xs, Q, R, xg)
