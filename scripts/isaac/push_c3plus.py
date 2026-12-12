#!/usr/bin/env python3
"""C3+ box pushing in Isaac Sim with the closed gripper (ROS side; a CHECKER for run_impedance_test.sh).

    PUSH=1 PUSH_PUSHER=fingers PUSH_SIZE=0.10,0.10,0.06 PUSH_MASS=0.05 PUSH_MU=0.46,0.42 PUSH_TABLE=0.6,0.8 \
    PUSH_XY=0.5,0 PUSH_YAW=0 CAMERA_CONFIG=$PWD/ci_mpc_perception/config/wrist_mount_2x_gemini_sim.yaml \
    CONTROLLER_CONFIG=$PWD/scripts/isaac/controller_configs/isaac_sim_controllers_spacer3.yaml \
    CHECKER=$PWD/scripts/isaac/push_c3plus.py scripts/isaac/run_impedance_test.sh --out runs/x [--goal-seq ...]

The planner is the MuJoCo C3+ port (mujoco_push: controller.SamplingC3, lcs, c3plus; pure numpy / OSQP) with the
box preset, run unchanged:
  - state (19): pusher centre, object quaternion (w x y z), object position, pusher velocity, object angular and
    linear velocity (world). Planner frame = world shifted down by the table top (planner table at z 0).
  - pusher = the closed fingertip block approximated by a sphere of radius 8.8 mm (half the pad width, hand x), centre
    on the tool axis 0.7 mm past fr3_hand_tcp (tip z 0.1129 - 0.0088 in the hand frame; TCP at 0.1034).
  - hand yaw: the pad faces (hand +-x) are turned to face the pushed box face (normal of the face nearest to the
    repositioning target), only while the pusher is in the air; within +-90 deg of the start yaw (the block is
    symmetric under 180 deg).
Sources: pusher centre and velocity from /joint_states + Pinocchio (fr3_spacer3.urdf: the camera bracket's 3 mm plate);
object pose, velocities and sim time from <sync>/object.json (push_scene.Poller, 30 Hz, ground truth for now).
The solver runs in a spawned process (solves take 90-300 ms; the controller holds after 50 ms without a command),
while this process streams the interpolated plan at --cmd-rate (sim time) on /cartesian_impedance_controller/mpc_command.
Outputs in --out: log.jsonl (per replan), traj.npz (--traj-dt), summary.json (per-goal results as mujoco_push/run.py).
"""
import argparse
import ast
import concurrent.futures as cf
import json
import multiprocessing as mp
import os
import signal
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MJP = os.path.join(os.path.dirname(os.path.dirname(HERE)), "mujoco_push")
sys.path.insert(0, MJP)

from c3plus import C3Options  # noqa: E402
from controller import ControllerParams, SamplingC3  # noqa: E402
from lcs import IPE, IPO, IQ, NX, ObjectGeometry, PlannerParams, yaw_of  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "ci_mpc_planner"))
from objects import make_object  # noqa: E402

ARM = [f"fr3_joint{i}" for i in range(1, 8)]
TIP_Z, PAD_HALF, TCP_Z = 0.1129, 0.0088, 0.1034

# declutter cost (2026-11-18, user: "reaching a position where we can grasp is more important than keeping a specific
# orientation"). Exact-LCP rollouts scored with C3's own cost (PROGRESS ~18:30): with the pose cost a real 40 / 60 mm/s
# push LOST vs not pushing (+9738 / +35149, spin w 400 + quaternion w 8000 dominate; a 3 cm goal is inside switch_dist,
# so the pose cost is on from the start); position-only + no spin + tip-velocity q 3 + N 12 (0.9 s): -24 / -35 / -40 %
# for 40 / 60 / 80 mm/s. User: keep a SLIGHT spin penalty (a push that does not spin the pin is more efficient):
# spin q 0.05 (default) / 0.02 / 0.01 / 0.005 / 0 -> 40 mm/s push vs none +109 / +29 / +2 / -11 / -24 % -> 0.005.
# q_position order: ee pos (3), quat (4), obj pos (3), ee vel (3), obj w (3), obj v (3).
DECLUTTER_CP = {"position_only": True,
                "q_position": (0.01, 0.01, 0.01, 0, 0, 0, 0, 200, 200, 120, 3, 3, 2, 0.005, 0.005, 0.005,
                               0.05, 0.05, 0.05)}
DECLUTTER_N = 12
# "phased" (user: like Push Anything - position cost first, pose cost at the end): the existing crossed switch, but at
# 8 mm from the goal instead of 5 cm (a 3 cm declutter goal started inside 5 cm, i.e. in the pose phase); the pose
# phase keeps the light tip-velocity / spin weights so the last mm are not blocked; yaw done at 0.35 rad. The switch is
# RELATIVE to the object (user): 0.2 x the longest footprint side = 7.8 mm for the 39 mm pin, 2 cm for a 10 cm box
DECLUTTER_PHASED_CP = {"position_only": False, "switch_frac": 0.2, "ang_tol": 0.35,
                       "q_position": DECLUTTER_CP["q_position"],
                       "q_pose": (0.01, 0.01, 0.01, 0.1, 0.1, 0.1, 0.1, 150, 150, 120, 3, 3, 2, 0.005, 0.005, 0.005,
                                  0.05, 0.05, 0.05)}


def apply_declutter_cost(a, over):
    """--declutter-cost [position|phased]: DECLUTTER_CP / DECLUTTER_PHASED_CP (unless --set overrides a key) and N 12
    (unless --N was given explicitly)."""
    preset = DECLUTTER_PHASED_CP if a.declutter_cost == "phased" else DECLUTTER_CP
    for k, v in preset.items():
        over["cp"].setdefault(k, v)
    if a.N == 7:
        a.N = DECLUTTER_N


# ------------------------------------------------------------------------------------------------ solver process
_C = {}


def w_init(cfg):
    pp = PlannerParams(m_obj=cfg["mass"], inertia=None, mu_ee=cfg["mu_ee"], mu_ground=cfg["mu_ground"],
                       ee_radius=cfg["ee_radius"])
    for k, v in cfg["over"]["pp"].items():
        setattr(pp, k, v)
    geom = ObjectGeometry(make_object(cfg.get("object", "box"), pp.m_obj), pp.n_ground, pp.ground_support)
    _C["aware"], _C["route_on"] = cfg.get("aware", False), cfg.get("route", False)
    _C["multi"], _C["geoms"], _C["n_ground"] = cfg.get("multi", 0), {}, pp.n_ground
    # an explicit planner object model (pp.inertia set, e.g. Push Anything's 1 kg / diag(0.003, 0.003, 0.006)) applies to
    # EVERY object in the LCS, as in PA's *_controller.sdf; default (inertia None): each neighbour its own true model
    _C["obj_model"] = (pp.m_obj, np.diag(pp.inertia)) if pp.inertia is not None else None
    _C["table_z"] = cfg.get("table_z", 0.2)
    _C["obs_r_min"] = cfg.get("obs_r_min", 0.012)   # obstacle disc inflation; real pins: 0.004 (true half-widths)
    _C["route_mode"] = cfg.get("route_mode", "pose")
    _C["executor"] = cfg.get("executor", "c3")
    if _C["executor"] == "line":
        _C["line"] = dict(sp=None, mode="up", n=0, bk=None, v=cfg.get("line_v", 0.04), k=cfg.get("line_k", 3.0),
                          lat=cfg.get("line_lat", 0.006), dt=cfg.get("period", 0.07),
                          # robot port (2026-11-24, opt-in; Isaac PDGc8L = defaults): set-point lead cap along the push
                          # [m] and landing check of the standoff point vs all pin footprints (clearance [m], others)
                          lead=cfg.get("line_lead"), clear=float(cfg.get("line_clear", 0.0)),
                          others=[np.asarray(o, float) for o in cfg.get("line_others", [])],
                          tool_r=float(cfg.get("ee_radius", 0.0031)), fixdir=bool(cfg.get("line_fixdir", False)))
    if _C["route_on"]:
        from ci_mpc_planner.c3plus.router import Router
        cpd = ControllerParams(**cfg["over"]["cp"])
        _C["router"] = Router(make_object(cfg.get("object", "box")), radius_lim=(cpd.radius_lim[0], cpd.radius_lim[1] - 0.02))
    _C["ctrl"] = SamplingC3(geom, pp, C3Options(**{"N": cfg["N"], "admm_iter": cfg["admm"], **cfg["over"]["c3"]}),
                            ControllerParams(**{"n_samples_c3": cfg["samples"], "seed": cfg["seed"],
                                                "g_scale": cfg["g_scale"], **cfg["over"]["cp"]}))


def w_reset_goal(g, yaw):
    _C["final"] = (np.asarray(g, float), float(yaw))
    _C["route"], _C["route_items"], _C["n_route"] = None, None, 0
    _C["shortfall"] = None                       # per push: w_set_progress sets it again after the reset
    _C["ctrl"].reset_goal(np.asarray(g, float), float(yaw))
    if "line" in _C:
        _C["line"].update(sp=None, mode="up", n=0, bk=None)


def grasp_shortfall_fn(spec):
    """Declutter graspable shortfall, LOGGED per solve (log.jsonl sw.shortfall; 2026-11-20): how far the push is from its graspable
    stop, same rule as declutter.push_status: max(margin + stop_buffer - clearance(pushed pin),
    margin - clearance(each pin this push frees), 0) [m], with the pushed pin at the controller's object pose and the
    other pins at their poses from the push start. spec: dict(others [(x, y, yaw)], margin, stop_buffer, need
    [indices into others]). A pin with no grasp candidate (clearance -inf) counts as cap (5 cm)."""
    from ci_mpc_planner import declutter as DC
    if spec.get("shape"):                        # S1 object set (opt-in --declutter-shape): this worker's footprint
        DC.set_shape_object(spec["shape"])
    others = [np.asarray(o, float) for o in spec["others"]]
    g = DC.Gripper(margin=float(spec["margin"]))
    need, sb, cap = list(spec.get("need", [])), float(spec.get("stop_buffer", 0.0)), 0.05

    def fn(x):
        poses = [np.array([x[IPO][0], x[IPO][1], float(yaw_of(x[IQ]))])] + others
        s = [g.margin + sb - DC.grasp_clearance(0, poses, g)[0]]
        s += [g.margin - DC.grasp_clearance(k + 1, poses, g)[0] for k in need]
        return float(min(max(max(s), 0.0), cap))
    return fn


def w_set_progress(spec):
    """After w_reset_goal: the per-push graspable-shortfall function for the switch-decision log (None = not logged).
    Logging only: the progress-rule variants that used it (cp.progress_metric distance / task) were removed 2026-11-20."""
    _C["shortfall"] = None if spec is None else grasp_shortfall_fn(spec)


def _final_err(x):
    """(pos err, yaw err, at goal) w.r.t. the FINAL goal (the controller's goal may be a router waypoint); same rule
    as SamplingC3.at_goal (tolerances, yaw symmetry)."""
    c = _C["ctrl"]
    gxy, gyaw = _C["final"]
    ep = float(np.linalg.norm(x[IPO][:2] - gxy))
    yaw, sym = yaw_of(x[IQ]), c.cp.yaw_symmetry
    eff = gyaw if sym <= 0 else yaw + (wrap(gyaw - yaw) + sym / 2) % sym - sym / 2
    ea = float(abs(wrap(yaw - eff)))
    return ep, ea, ep < c.cp.pos_tol and (c.cp.position_only or ea < c.cp.ang_tol)


def _clutter_update(x, clutter):
    """clutter-aware planning: obstacle discs for the LCS / sampler (--clutter-aware) and the router's waypoints
    (--route; replanned when an item moved > 2 cm / 0.2 rad since the last plan or the object left the route)."""
    from ci_mpc_planner.c3plus.lcs import obstacle_discs
    c = _C["ctrl"]
    if _C["aware"]:
        c.set_obstacles([d for k, ox, oy, oyaw in clutter
                         for d in obstacle_discs(make_object(k), ox, oy, oyaw, r_min=_C["obs_r_min"])])
    if not _C["route_on"]:
        return
    pose = np.array([x[IPO][0], x[IPO][1], yaw_of(x[IQ])])
    items = np.array([[ox, oy, oyaw] for _, ox, oy, oyaw in clutter])
    moved = _C["route_items"] is None or np.any(np.linalg.norm(items[:, :2] - _C["route_items"][:, :2], axis=1) > 0.02) \
        or np.any(np.abs(wrap(items[:, 2] - _C["route_items"][:, 2])) > 0.2)
    off = _C["route"] is not None and len(_C["route"]) > 1 and \
        np.linalg.norm(pose[:2] - np.array(_C["route"][0][:2])) > 0.15
    if moved or off:
        r = _C["router"]
        r.set_items(clutter)
        gxy, gyaw = _C["final"]
        wps = r.plan(pose, (gxy[0], gxy[1], gyaw))
        _C["route"] = wps if wps else [(gxy[0], gxy[1], gyaw)]
        _C["route_items"] = items
        _C["n_route"] += 1
        c.reset_goal(*_wp_goal())
    # advance through intermediate waypoints (loose tolerance; the last one is the final goal)
    while len(_C["route"]) > 1:
        wx, wy, wyaw = _C["route"][0]
        sym = c.cp.yaw_symmetry
        dyaw = wrap(pose[2] - wyaw)
        if sym > 0:
            dyaw = (dyaw + sym / 2) % sym - sym / 2
        if _C["route_mode"] == "xy":
            ok = np.hypot(pose[0] - wx, pose[1] - wy) < 0.04
        else:
            ok = np.hypot(pose[0] - wx, pose[1] - wy) < 0.03 and abs(dyaw) < 0.35
        if ok:
            _C["route"].pop(0)
            c.reset_goal(*_wp_goal())
        else:
            break


def _wp_goal():
    """controller goal for the current route waypoint: --route-mode pose = the waypoint pose (router yaw, grid-snapped
    45 deg bins); xy = the waypoint position with the FINAL yaw (intermediate waypoints only steer the position; no
    stop-and-turn at each one)."""
    wx, wy, wyaw = _C["route"][0]
    if _C["route_mode"] == "xy":
        wyaw = _C["final"][1]
    return np.array([wx, wy]), wyaw


def _multi_state(x, clutter):
    """--multi K (Push Anything multi-object LCS): the K clutter items nearest the object appended to the planner
    state (13 each: q, p - table z, w, v); set_extras with their geometries (true kind / mass)."""
    from lcs import NX as _NX
    po = x[IPO][:2]
    near = sorted(clutter, key=lambda c: np.hypot(c["pos"][0] - po[0], c["pos"][1] - po[1]))[:_C["multi"]]
    xs = np.zeros(_NX + 13 * len(near))
    xs[:_NX] = x[:_NX]
    geoms = []
    for i, c in enumerate(near):
        o = _NX + 13 * i
        xs[o:o + 4] = c["quat_wxyz"]
        xs[o + 4:o + 7] = np.array(c["pos"]) - [0, 0, _C["table_z"]]
        xs[o + 7:o + 10] = c["ang_vel"]
        xs[o + 10:o + 13] = c["lin_vel"]
        key = (c["kind"], c.get("mass", 0.1))
        if key not in _C["geoms"]:
            if _C.get("obj_model"):
                g_ = ObjectGeometry(make_object(c["kind"], _C["obj_model"][0]), _C["n_ground"])
                g_.inertia = _C["obj_model"][1]
                _C["geoms"][key] = g_
            else:
                _C["geoms"][key] = ObjectGeometry(make_object(c["kind"], key[1]), _C["n_ground"])
        geoms.append(_C["geoms"][key])
    _C["ctrl"].set_extras(geoms)
    return xs


def w_cycle(x, t, last_solve, x_gt=None, clutter=None, exec_clock=None):
    """at-goal check, else one C3+ step. last_solve = previous solve's sim-time latency (for the knot timing).
    x = the state the planner sees (observed object with --obs-*); x_gt = ground truth for the goal errors / success
    (None: x). clutter = [(kind, x, y, yaw)] item poses (clutter-aware planning; None = off).
    exec_clock (S1 episode, 2026-12-10): seconds of executed pushing for cp.progress_window_s (None: unchanged)."""
    c = _C["ctrl"]
    if exec_clock is not None:
        c.exec_clock = float(exec_clock)
    if last_solve is not None:
        c.record_solve_time(last_solve)
    xg = x if x_gt is None else x_gt
    ep, ea, done = _final_err(xg)
    if done:
        return dict(at_goal=True, pos_err=ep, ang_err=ea)
    if _C.get("executor") == "line":
        return _line_step(x, t, ep, ea)
    if clutter and (_C["aware"] or _C["route_on"]):
        _clutter_update(x, [(k["kind"], k["pos"][0], k["pos"][1], 2 * np.arctan2(k["quat_wxyz"][3], k["quat_wxyz"][0]))
                            for k in clutter])
    if clutter and _C["multi"] > 0:
        x = _multi_state(x, clutter)
    w0 = time.perf_counter()
    cmd = c.step(x, t)
    inf = cmd.info
    pl = inf.get("plan") or {}
    lam = pl.get("Lam")
    return dict(at_goal=False, pos_err=ep, ang_err=ea, mode=cmd.mode, t=cmd.t, p=cmd.p, f=cmd.f,
                dec_contact=pl.get("dec_contact"), dec_k0=pl.get("dec_k0"), viol=pl.get("viol"),
                lam_ee0=None if lam is None else float(lam[0, list(c.c3.o.final_idx)].sum()),
                repos_target=None if c.repos_target is None else np.array(c.repos_target),
                wall_ms=(time.perf_counter() - w0) * 1e3, crossed=bool(inf.get("crossed", False)),
                reason=inf.get("reason", ""), curr=float(inf.get("curr", np.nan)), best=float(inf.get("best", np.nan)),
                route_left=None if _C.get("route") is None else len(_C["route"]), n_route=_C.get("n_route", 0),
                viz=_viz_fields(inf, pl), sw=_switch_features(c, x, inf), ref=inf.get("ref"), **_ee_contact(c, x))


def w_sg_init(cfg, kinds, masses, args):
    """--s1-lockstep: the solver process holds ONE s1_planner.C3Planner (the shared planner glue)."""
    from ci_mpc_planner import s1_planner as SP
    _C["sgp"] = SP.C3Planner(cfg, kinds=kinds, masses=masses, art_args=args)


def w_sg_plan(req, snap=False):
    """--s1-lockstep: PlanRequest -> Plan (latency compensation off; s1_planner.C3Planner.plan). snap (--sg-diag):
    (Plan, the planner's state BEFORE this call) so a logged call replays alone (C3Planner.restore + plan)."""
    if not snap:
        return _C["sgp"].plan(req)
    s_ = _C["sgp"].snapshot()
    return _C["sgp"].plan(req), s_


def _kill_pool_tree(pool):
    """kill the solver pool's processes and everything below them, without waiting."""
    # pin_learn smoke (2026-11-18): with cp.eval_workers the solver process owns a nested pool whose workers never exit;
    # a waiting shutdown hung the finished run for the whole job timeout -> kill the tree below the solver, no wait
    _procs = list(getattr(pool, "_processes", {}).values())
    _kids = {}
    for _d in os.listdir("/proc"):
        if _d.isdigit():
            try:
                _kids.setdefault(int(open(f"/proc/{_d}/stat").read().rsplit(")", 1)[1].split()[1]), []).append(int(_d))
            except (OSError, IndexError, ValueError):
                pass
    _tree, _stack = [], [p_.pid for p_ in _procs]
    while _stack:
        for _c in _kids.get(_stack.pop(), []):
            _tree.append(_c)
            _stack.append(_c)
    for _pid in reversed(_tree):
        try:
            os.kill(_pid, signal.SIGKILL)
        except OSError:
            pass
    pool.shutdown(wait=False, cancel_futures=True)
    for _p in _procs:
        try:
            _p.kill()
            _p.join(2.0)
        except Exception:                                      # noqa: BLE001
            pass


def _gpu_name():
    try:
        import subprocess
        return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True,
                              timeout=10).stdout.strip().splitlines()[0]
    except Exception:  # noqa: BLE001
        return None


def _cpu_model():
    try:
        return next(ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name"))
    except Exception:  # noqa: BLE001
        return None


def _np_blas_info():
    """numpy's BLAS build + the OpenBLAS core type it runs (run_config: determinism record)."""
    try:
        import numpy as _n
        cfg = _n.show_config(mode="dicts") if "mode" in _n.show_config.__code__.co_varnames else {}
        return dict(numpy=_n.__version__, blas=str(cfg.get("Build Dependencies", {}).get("blas", ""))[:200])
    except Exception as e:  # noqa: BLE001
        return dict(error=str(e))


def w_noop(*_a):
    pass


def _ee_contact(c, x):
    """Pusher-object contact from C3+'s own contact model at the measured state (any object shape): gap [m] of the
    nearest pusher pair and its normal (pusher -> object). For the force adaptation (ForceAdapt)."""
    try:
        ee = [ct for ct in c.fac.contacts(x) if ct[4] == "ee"]
        if not ee:
            return dict(ee_gap=None, ee_normal=None)
        ph, _, n = min(ee, key=lambda ct: ct[0])[:3]
        return dict(ee_gap=float(ph), ee_normal=np.asarray(n, float).tolist())
    except Exception:
        return dict(ee_gap=None, ee_normal=None)


class ForceAdapt:
    """Push-force adaptation on the OBSERVED object motion (user 2026-11-20: "not moving -> more force, moving too much
    -> less"; no object mass / friction needed). C3+ chooses where to touch and the push direction; this sets how hard:
    k [N] rises at up [N/s] while in contact (C3+ contact gap < gap) and the object makes < v_lo [m/s] progress toward
    the goal over win [s]; it falls with time constant tau [s] as soon as the object moves faster than v_hi [m/s] (cuts a
    stick-slip breakaway: the Cartesian integral on the TIP error did not, pinpush_1359); k = 0 after > win out of
    contact and on reset() (repositioning / new goal); 0 <= k <= kmax. Offline replay of 23 real pushes: k passed the
    FR3's ~0.8 N breakaway 2.3-6.3 s into every long stall and stayed ~0 on the pushes that worked."""

    def __init__(self, up=0.5, tau=0.2, kmax=5.0, v_lo=0.001, v_hi=0.010, gap=0.006, win=1.0, win_fast=0.3,
                 normal_dir=0.0):
        self.up, self.tau, self.kmax, self.v_lo, self.v_hi, self.gap, self.win = up, tau, kmax, v_lo, v_hi, gap, win
        # normal_dir > 0 (2026-11-23, pinpush_1619): push along C3+'s CONTACT NORMAL, not its planned force direction
        # (unconverged plans carried phantom forces across 4-6 mm gaps whose direction flipped 59-76 times in 6-9 s;
        # with the loose 6 mm gate k ramped to 5 N and dragged the tip around the pin). Use with a tight gap (~1.5 mm).
        self.normal_dir = float(normal_dir)
        self.win_fast = win_fast                      # short window for the breakaway cut (1 s lagged ~0.5 s)
        self.reset()

    def reset(self):
        self.k, self.t_last, self.t_out, self.hist = 0.0, None, 0.0, []

    def update(self, t, active, gap, obj_xy, goal_xy):
        """active: C3 mode, tip at push height, fresh track. Returns k."""
        dt = 0.0 if self.t_last is None else max(0.0, t - self.t_last)
        self.t_last = t
        obj_xy, goal_xy = np.asarray(obj_xy, float)[:2], np.asarray(goal_xy, float)[:2]
        self.hist.append((t, obj_xy.copy(), float(np.linalg.norm(obj_xy - goal_xy))))
        while len(self.hist) > 2 and t - self.hist[1][0] >= self.win:
            self.hist.pop(0)
        contact = active and gap is not None and gap < self.gap
        if not contact:
            self.t_out += dt
            if self.t_out > self.win:
                self.k = 0.0
            return self.k
        self.t_out = 0.0
        t0, p0, d0 = self.hist[0]
        span = max(t - t0, 1e-3)
        if t - t0 < 0.5 * self.win:                   # not enough history for a motion estimate yet
            return self.k
        prog = (d0 - self.hist[-1][2]) / span
        tf, pf = next(((tt, pp) for tt, pp, _ in self.hist if t - tt <= self.win_fast), (t0, p0))
        speed = float(np.linalg.norm(obj_xy - pf)) / max(t - tf, 1e-3) if t - tf > 0.1 else 0.0
        if speed > self.v_hi:
            self.k *= float(np.exp(-dt / self.tau))
        elif prog < self.v_lo:
            self.k = min(self.kmax, self.k + self.up * dt)
        return self.k

    def force(self, f_plan_xy, normal):
        """k along C3+'s planned push direction, or the contact normal when the planned force is ~0. (3,) base frame."""
        f = np.asarray(f_plan_xy, float)[:2]
        if self.normal_dir > 0:
            d = np.asarray(normal, float)[:2] if normal is not None else np.zeros(2)
        else:
            d = f if np.linalg.norm(f) > 5e-3 else (np.asarray(normal, float)[:2] if normal is not None else np.zeros(2))
        nd = float(np.linalg.norm(d))
        return np.r_[self.k * d / nd, 0.0] if nd > 1e-9 and self.k > 0 else np.zeros(3)


def _switch_features(c, x, inf):
    """What each C3+ mode decision was made on (2026-11-20, data for a learned stay / switch rule; PROGRESS
    "learn the switch"): object pose + EE at the solve, every candidate's cost / tag / EE position, progress values,
    and the declutter graspable shortfall when the runner sent a spec."""
    r6 = lambda v: [round(float(u), 6) for u in np.ravel(v)]  # noqa: E731
    sf = None
    if _C.get("shortfall") is not None:
        try:
            sf = round(float(_C["shortfall"](x)), 6)
        except Exception:
            sf = None
    return dict(obj=r6([x[IPO][0], x[IPO][1], yaw_of(x[IQ])]), ee=r6(x[IPE]), mode_prev=inf.get("mode_prev"),
                costs=r6(inf.get("costs", [])), tags=list(inf.get("tags", [])), cands=r6(inf.get("cands", [])),
                cfg=round(float(inf.get("cfg_cost", np.nan)), 6),
                shortfall=sf, n_prog=len(c.progress), crossed=bool(inf.get("crossed", False)))


def _line_standoff(L, c_, g_, x):
    """standoff point behind the pin on the push line (3.5 cm, PDGc8L). With line_clear > 0 (robot port): the first of
    3.5 / 4.5 / 2.5 / 5.5 cm whose tool disc keeps line_clear from every pin footprint (the pushed pin at its observed pose
    and the scan's others), so the vertical descent never lands on a pin; none clear -> the roomiest of them."""
    if L.get("clear", 0.0) <= 0.0:
        return c_ - 0.035 * g_
    try:
        from ci_mpc_planner import declutter as DC
    except Exception:  # noqa: BLE001
        return c_ - 0.035 * g_
    me = np.r_[c_, yaw_of(x[IQ])]
    polys = [q for pose in [me] + list(L.get("others", [])) for q in DC.pin_polys(pose)]
    best = None
    for back in (0.035, 0.045, 0.025, 0.055):
        b = c_ - back * g_
        dm = min(_pt_poly_dist(b, q) for q in polys)
        if dm >= L["tool_r"] + L["clear"]:
            L["back_used"] = back
            return b
        best = (dm, back, b) if best is None or dm > best[0] else best
    L["back_used"] = -best[1]                            # none clear: the roomiest one (negative = flagged in the log)
    return best[2]


def _pt_poly_dist(b, Q):
    """distance of point b to convex polygon Q (vertices (k, 2)); 0 inside."""
    Q = np.asarray(Q, float)
    d, cr = 9.0, []
    for k in range(len(Q)):
        a0, a1 = Q[k], Q[(k + 1) % len(Q)]
        e, w = a1 - a0, b - a0
        s_ = float(np.clip(w @ e / max(e @ e, 1e-12), 0.0, 1.0))
        d = min(d, float(np.linalg.norm(w - s_ * e)))
        cr.append(e[0] * w[1] - e[1] * w[0])
    inside = all(c >= 0 for c in cr) or all(c <= 0 for c in cr)      # either vertex order
    return 0.0 if inside else d


def _line_step(x, t, ep, ea):
    """--executor line (2026-11-19 executor ablation): classical push-through-the-centre pusher instead of C3+. Drives
    along the line pin -> goal at push height, steers back onto the line through the observed pin centre; when the
    pusher ends up beside / past the pin it lifts, moves 3 cm behind the pin and comes back down. Same command format
    as C3+ (mode, t, p, f); the set-point is integrated (not the measured pusher) so contact force builds up as on the
    impedance-controlled robot."""
    L = _C["line"]
    cp = _C["ctrl"].cp
    zp, zr = cp.z_push, max(cp.repos_height, cp.z_push + 0.025)
    pe = np.asarray(x[IPE], float)
    if L.get("sp") is None or np.linalg.norm(L["sp"] - pe) > 0.03:
        L["sp"], L["mode"], L["n"] = pe.copy(), "up", 0
        L["bk"] = None
    dt_ = L.get("dt", 0.07)
    c_ = np.asarray(x[IPO][:2], float)
    g_ = _C["final"][0] - c_
    g_ = g_ / max(np.linalg.norm(g_), 1e-9)
    if L.get("fixdir") and L.get("g_fix") is not None and L["mode"] in ("down", "push"):
        # robot port (fake check 2026-11-24): within a few mm of the goal the live pin -> goal direction swings with
        # every mm of miss / tracker noise and the pusher re-approached 20-40 times until the timeout; a classical
        # straight push keeps the line it descended on (re-approach recomputes it)
        g_ = L["g_fix"]
    n_ = np.r_[-g_[1], g_[0]]
    rel = pe[:2] - c_
    e_, a_ = float(n_ @ rel), float(g_ @ rel)
    past = bool(L.get("fixdir")) and L["mode"] == "push" and float((_C["final"][0] - c_) @ g_) <= 0.0
    if L["mode"] == "push" and (abs(e_) > L["lat"] or a_ > 0.0 or past):
        # past (fixdir): the pin went by the goal along the fixed line without reaching it (fake check: 100 s parked 12 mm
        # beside the goal) -> re-approach on a new line
        L["mode"] = "up"
        L["n"] += 1
    if L["mode"] == "up":
        L["bk"] = _line_standoff(L, c_, g_, x)
        v_ = np.r_[0.0, 0.0, 0.05]
        if L["sp"][2] >= zr - 1e-4:
            L["mode"] = "over"
    if L["mode"] == "over":
        L["bk"] = _line_standoff(L, c_, g_, x)           # follow the pin while above it
        dv = L["bk"] - L["sp"][:2]
        v_ = np.r_[min(0.08, np.linalg.norm(dv) / dt_) * dv / max(np.linalg.norm(dv), 1e-9), 0.0]
        if np.linalg.norm(dv) < 0.001 and np.linalg.norm(pe[:2] - L["bk"]) < 0.003:
            L["mode"] = "down"
            L["g_fix"] = g_.copy()
    if L["mode"] == "down":
        v_ = np.r_[0.0, 0.0, -0.05]
        if L["sp"][2] <= zp + 1e-4 and pe[2] <= zp + 0.004:
            L["mode"] = "push"
    if L["mode"] == "push":
        v_ = np.r_[L["v"] * g_ - L["k"] * e_ * n_, 0.0]
        if L.get("lead") is not None and float(g_ @ (L["sp"][:2] - pe[:2])) >= L["lead"]:
            # robot: the integrated set-point runs ahead of a stalled tip and the impedance force grows with the lead
            # (K 2500 N/m: 2 mm = 5 N); hold the along-line part, keep steering
            v_ = np.r_[-L["k"] * e_ * n_, 0.0]
    sp0 = L["sp"].copy()
    L["sp"] = L["sp"] + v_ * dt_
    L["sp"][2] = min(max(L["sp"][2], zp), zr)
    sp1 = L["sp"] + v_ * dt_
    sp1[2] = min(max(sp1[2], zp), zr)
    mode = "c3" if L["mode"] == "push" else "repos"
    return dict(at_goal=False, pos_err=ep, ang_err=ea, mode=mode, t=np.array([t, t + dt_, t + 2 * dt_]),
                p=np.stack([sp0, L["sp"], sp1]), f=np.zeros((3, 3)), dec_contact=None, dec_k0=None, viol=None,
                lam_ee0=None, repos_target=None, wall_ms=0.0, crossed=False, reason=f"line:{L['mode']}:{L['n']}" + (f":bk{L['back_used']}" if L.get("clear", 0.0) > 0 else ""),
                curr=float("nan"), best=float("nan"), route_left=None, n_route=0, viz=None)


def _hz(r):
    """C3's predicted pin trajectory of this solve for log.jsonl: [[x, y, yaw], ...] per knot (deep dive 2026-11-25:
    horizon vs the planner's desired path). None if no plan."""
    try:
        v = r.get("viz") or {}
        if v.get("obj") is None or v.get("quat") is None:
            return None
        q = np.asarray(v["quat"])
        yaw = 2 * np.arctan2(q[:, 3], q[:, 0])
        return np.round(np.c_[np.asarray(v["obj"])[:, :2], yaw], 4).tolist()
    except Exception:  # noqa: BLE001
        return None


def _ehz(r):
    """C3's planned TIP path of this solve for log.jsonl: [[x, y], ...] per knot (2026-12-01: compare where the plan sends the
    tip with the predicted (hz) and the real pin, as on the robot dash.jsonl 'ee'). None if no plan."""
    try:
        v = r.get("viz") or {}
        return None if v.get("ee") is None else np.round(np.asarray(v["ee"])[:, :2], 4).tolist()
    except Exception:  # noqa: BLE001
        return None


# ==== ARTIFACT TRAVEL begin (opt-in --artifact-travel, 2026-12-08). Logging only: reads the solve result that is
# logged anyway, feeds nothing back to the controller. Off (default): no import, no extra field, files as before. ====
_ART = dict(model=None, rows=[], ms=[])


def _art_init(args):
    from ci_mpc_planner.c3plus import artifact_travel as AT   # same function + model as scripts/metrics/artifact_travel.py
    _ART.update(AT=AT, model=AT.model_from_args(args))


def _art_fields(r, goal_xy):
    """extra log.jsonl fields of this replan: ez = planned tip height per knot (ehz holds x, y only), art = artifact
    travel of a C3 plan [mm] (plan / roll / art / share / ..., c3plus/artifact_travel.plan_metrics; None otherwise)."""
    if _ART["model"] is None:
        return {}
    w0 = time.perf_counter()
    out = dict(ez=None, art=None)
    try:
        hz, ehz = _hz(r), _ehz(r)
        if hz is not None and ehz is not None:
            out["ez"] = np.round(np.asarray(r["viz"]["ee"])[:, 2], 4).tolist()
            if r.get("mode") == "c3":
                out["art"] = _ART["AT"].plan_metrics(_ART["model"], hz, np.c_[np.asarray(ehz), np.asarray(out["ez"])],
                                                     _ART["model"]["z_push"], goal_xy=[float(v) for v in goal_xy[:2]])
                if out["art"] is not None:
                    _ART["rows"].append(out["art"])
    except Exception as e:  # noqa: BLE001  (a metric must never stop a run)
        out["art_err"] = f"{type(e).__name__}: {e}"
    _ART["ms"].append(1e3 * (time.perf_counter() - w0))
    return out


def _art_summary():
    """summary.json "artifact_travel": aggregate over the run's C3 plans + the cost of computing it in the loop."""
    if _ART["model"] is None:
        return {}
    ms = np.array(_ART["ms"] or [0.0])
    return dict(artifact_travel=dict(_ART["AT"].aggregate(_ART["rows"]), calc_ms_mean=float(ms.mean()),
                                     calc_ms_max=float(ms.max())))
# ==== ARTIFACT TRAVEL end ====


def _viz_fields(inf, pl):
    """what the live viewer draws (scripts/real/c3_viz.py, 2026-11-16): the C3+ state plan (object / pusher knots,
    planner frame = table-relative z), the candidate pusher spots with their rollout costs and the lookahead goal.
    A few hundred floats per solve; never raises (the planner must not die for the viewer)."""
    try:
        X = pl.get("X")
        xg = inf.get("xg")
        return dict(obj=None if X is None else np.asarray(X)[:, 7:10].copy(),
                    quat=None if X is None else np.asarray(X)[:, 3:7].copy(),
                    ee=None if X is None else np.asarray(X)[:, 0:3].copy(),
                    cands=np.asarray(inf.get("cands", np.zeros((0, 3)))), costs=np.asarray(inf.get("costs", [])),
                    tags=list(inf.get("tags", [])), xg_pos=None if xg is None else np.asarray(xg)[7:10].copy(),
                    xg_quat=None if xg is None else np.asarray(xg)[3:7].copy(),
                    ok=bool(pl.get("ok", False)), viol=pl.get("viol"))
    except Exception:  # noqa: BLE001
        return None


# ------------------------------------------------------------------------------------------------ helpers
class ObsModel:
    """Object state as a camera pipeline would deliver it (perception stage 3a, 2026-11-09), from the ground-truth
    readings of object.json (sim time t): a measurement every 1/rate s of the pose `latency` s old, plus Gaussian
    xy / yaw noise; velocity = the delayed ground truth (vel "gt") or a first-order low-pass (tau) of the finite
    difference of the noisy measurements (vel "fd"). All defaults = ground truth, unchanged."""

    def __init__(self, pos_std=0.0, yaw_std=0.0, latency=0.0, rate=0.0, vel="gt", tau=0.05, seed=0):
        self.pos_std, self.yaw_std, self.latency, self.rate, self.vel, self.tau = pos_std, yaw_std, latency, rate, vel, tau
        self.rng = np.random.default_rng(1000 + seed)
        self.hist = []          # (t, pos, quat_wxyz, lin, ang) ground truth
        self.meas = None        # (t, pos, yaw, quat) last measurement
        self.v = np.zeros(3)
        self.w = np.zeros(3)

    @property
    def active(self):
        return self.pos_std > 0 or self.yaw_std > 0 or self.latency > 0 or self.rate > 0 or self.vel != "gt"

    def reset(self):
        self.hist, self.meas = [], None
        self.v, self.w = np.zeros(3), np.zeros(3)

    def update(self, o):
        """o = object.json dict; returns (pos, quat_wxyz, lin, ang) observed."""
        t = float(o["t"])
        if not self.hist or t > self.hist[-1][0]:
            self.hist.append((t, np.array(o["cube"]), np.array(o["quat_wxyz"]), np.array(o["lin_vel"]),
                              np.array(o["ang_vel"])))
            self.hist = [h for h in self.hist if h[0] >= t - self.latency - 1.0]
        if self.meas is None or self.rate <= 0 or t - self.meas[0] >= 1.0 / self.rate - 1e-6:
            ts = t - self.latency
            h = max((h for h in self.hist if h[0] <= ts + 1e-9), key=lambda h: h[0], default=self.hist[0])
            pos = h[1].copy()
            pos[:2] += self.rng.normal(0.0, self.pos_std, 2) if self.pos_std > 0 else 0.0
            yaw = 2 * np.arctan2(h[2][3], h[2][0]) + (self.rng.normal(0.0, self.yaw_std) if self.yaw_std > 0 else 0.0)
            if self.vel == "fd" and self.meas is not None and t > self.meas[0]:
                dt = t - self.meas[0]
                a = dt / (self.tau + dt)
                self.v = (1 - a) * self.v + a * (pos - self.meas[1]) / dt
                self.v[2] = 0.0
                wz = wrap(yaw - self.meas[2]) / dt
                self.w = (1 - a) * self.w + a * np.array([0.0, 0.0, wz])
            elif self.vel == "gt":
                self.v, self.w = h[3], h[4]
            self.meas = (t, pos, yaw, np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]))
        return self.meas[1], self.meas[3], self.v, self.w


class PerceptionSource:
    """Object state from the camera pipeline (perception stage 3b-1, 2026-11-13): ci_mpc_perception object_tracker
    tracks (/perception/tracks, nav_msgs/Odometry per track) fed by the wrist Gemini pair + the static ZED. Same
    interface as ObsModel. Identity only: after each reset the track nearest to the known reset pose of the box is
    selected (the harness put it there), then followed by id; if it is lost, the nearest track to the last estimate
    within 5 cm. Height from the planner's object model. Ground truth is never read for the estimate."""

    active = True

    def __init__(self, node, hint_xy, z_obj, hint_yaw=0.0, sym=2 * np.pi, clock=None):
        """sym: yaw symmetry of the object (pi/2 square box, pi rectangle, 2 pi otherwise). Its yaw quadrant is not
        observable from images, so the tracked yaw is unwrapped modulo sym to the value nearest the previous output,
        starting from the known reset yaw (smoke 2, 2026-11-13: the track sat 90 deg off half the time and the sampler
        pushed on the wrong faces; observable error mod 90 was < 1 deg p90)."""
        from nav_msgs.msg import Odometry
        self.tracks = {}        # id -> (stamp, xy, yaw, v xy, wz, recv wall time)
        self.hint, self.z, self.sel, self.t_reset = np.asarray(hint_xy, float), z_obj, None, -1.0
        self.hint_yaw, self.sym, self.yaw_prev = float(hint_yaw), float(sym), float(hint_yaw)
        self.last = None
        self.stats = dict(no_track=0, reselect=0, used=0)
        self.reselect_r = 0.15
        self.yaw_rate = float(os.environ.get("PERC_YAW_RATE", "0"))   # rad/s; 0 = off
        self.t_prev = None
        # freshness = age of the track's last MEASUREMENT (Odometry stamp = estimate time = newest measurement), on the
        # camera clock: system time on the real robot (default), sim time in Isaac (pass the node clock). The tracker
        # republishes every track each frame, so arrival time said "fresh" for a track nobody had measured for up to
        # lost_after = 3 s (c3push_1207: frozen, corrupted track followed while clean fits went to another one)
        self.clock = clock if clock is not None else time.time
        node.create_subscription(Odometry, "/perception/tracks", self._on, 50)

    def _on(self, m):
        q = m.pose.pose.orientation
        self.tracks[m.child_frame_id] = (m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec,
                                         np.array([m.pose.pose.position.x, m.pose.pose.position.y]),
                                         2 * np.arctan2(q.z, q.w),
                                         np.array([m.twist.twist.linear.x, m.twist.twist.linear.y]),
                                         m.twist.twist.angular.z, time.time(), float(m.twist.covariance[0]))

    def reset(self, t_sim=None, hint_xy=None, hint_yaw=None):
        self.sel, self.last = None, None
        if hint_yaw is not None:
            self.hint_yaw = float(hint_yaw)
        self.yaw_prev = self.hint_yaw
        self.t_prev = None
        self.t_reset = -1.0 if t_sim is None else t_sim
        if hint_xy is not None:
            self.hint = np.asarray(hint_xy, float)

    def age(self, tid=None):
        """seconds since the last measurement of track tid (default: the selected one); inf if unknown."""
        v = self.tracks.get(self.sel if tid is None else tid)
        return np.inf if v is None else max(0.0, self.clock() - v[0])

    def cam_age(self, tid=None):
        """seconds since the last CAMERA fit of the track (contact / static-hold updates do not count); inf if unknown."""
        v = self.tracks.get(self.sel if tid is None else tid)
        return np.inf if v is None else max(0.0, self.clock() - v[0]) + v[6]

    def stale(self, perc_hold, cam_stale=0.0):
        """--retreat-z trigger: no measurement for perc_hold s, or (cam_stale > 0) no camera fit for cam_stale s."""
        return self.age() > perc_hold or (cam_stale > 0 and self.cam_age() > cam_stale)

    def fresh(self):
        now_ = self.clock()
        return {k: v for k, v in self.tracks.items() if now_ - v[0] < 1.0 and time.time() - v[5] < 1.0 and v[0] > self.t_reset}

    def neighbours(self, max_age=1.0):
        """tracked neighbours (pin_tracker --track-others): {j: (stamp, xy, yaw, v, w)} of every nb<j> track ever seen,
        with its age [s]; a lost one keeps its last pose (the caller decides)."""
        now_ = self.clock()
        return {int(k[2:]): (v[:5], now_ - v[0]) for k, v in self.tracks.items() if k.startswith("nb") and v[0] > self.t_reset}

    def update(self, o=None):
        # neighbour tracks (nb<j>) are never the pushed object: a lost target must not re-select a neighbour
        tr = {k: v for k, v in self.fresh().items() if not k.startswith("nb")}
        if self.sel not in tr:
            # lost (occluded in contact, or the tracker re-created it under a new id): nearest fresh track to the last
            # estimate within reselect_r. The first smoke (2026-11-13) only allowed 5 cm and then returned the stale
            # pose for 40 s: the box had moved further while hidden, so the planner pushed a frozen box.
            ref = self.hint if self.sel is None or self.last is None else self.last[0][:2]
            cand = sorted(tr, key=lambda k: np.linalg.norm(tr[k][1] - ref))
            if cand and (self.sel is None or np.linalg.norm(tr[cand[0]][1] - ref) < self.reselect_r):
                if self.sel is not None:
                    self.stats["reselect"] += 1
                    self.stats["reselect_d_max"] = max(self.stats.get("reselect_d_max", 0.0),
                                                       float(np.linalg.norm(tr[cand[0]][1] - ref)))
                self.sel = cand[0]
        if self.sel in tr:
            m_t, xy, yaw, v, w = tr[self.sel][:5]
            d = (yaw - self.yaw_prev + self.sym / 2) % self.sym - self.sym / 2
            if self.yaw_rate > 0 and self.t_prev is not None:
                # rate limit: a short occluded-view yaw transient (33 deg, real-ZED-pose smoke 2026-11-13) must not carry
                # the mod-90 unwrap into the next quadrant (planner then saw the box 90 deg off for the rest of the goal)
                lim = self.yaw_rate * max(m_t - self.t_prev, 0.0) + 1e-3
                if abs(d) > lim:
                    self.stats["yaw_limited"] = self.stats.get("yaw_limited", 0) + 1
                d = float(np.clip(d, -lim, lim))
            self.t_prev = max(m_t, self.t_prev or m_t)
            yaw = self.yaw_prev = self.yaw_prev + d
            self.last = (np.array([xy[0], xy[1], self.z]), np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]),
                         np.array([v[0], v[1], 0.0]), np.array([0.0, 0.0, w]))
            self.stats["used"] += 1
        else:
            self.stats["no_track"] += 1
            if self.last is None:      # before the first track: the known reset pose, at rest
                self.last = (np.array([self.hint[0], self.hint[1], self.z]),
                             np.array([np.cos(self.hint_yaw / 2), 0, 0, np.sin(self.hint_yaw / 2)]), np.zeros(3), np.zeros(3))
        return self.last

    def wait(self, node, rclpy, timeout=90.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            rclpy.spin_once(node, timeout_sec=0.05)
            if self.fresh():
                return True
        return False


def start_perception(cfg_path, out, seed, table_z, table_xy):
    """depth_noise per camera + object_tracker (ROS nodes, sim time). Returns the Popen list."""
    import subprocess

    import yaml
    from ament_index_python.packages import get_package_prefix
    exe = os.path.join(get_package_prefix("ci_mpc_perception"), "lib", "ci_mpc_perception")
    cfg = yaml.safe_load(open(cfg_path))
    names = [k["name"] for k in cfg.get("cameras", [])] + [k["name"] for k in cfg.get("static_cameras", [])]
    log = open(os.path.join(out, "perception.log"), "w")
    procs = []
    # one BLAS / OpenMP thread per node: numpy's threaded BLAS ran object_tracker at 1133 % CPU on small matrices
    # (2026-11-13; same finding as the push solver on 2026-10-30), load 99 on 32 cores
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for i, n in enumerate(names):
        procs.append(subprocess.Popen([os.path.join(exe, "depth_noise"), "--ros-args", "-r", f"__node:=depth_noise_{n}",
                                       "-p", "use_sim_time:=true", "-p", f"config:={cfg_path}", "-p", f"camera:={n}",
                                       "-p", f"seed:={seed * 10 + i}"], stdout=log, stderr=subprocess.STDOUT, env=env))
    lo = [0.5 - table_xy[0] / 2, -table_xy[1] / 2]
    hi = [0.5 + table_xy[0] / 2, table_xy[1] / 2]
    procs.append(subprocess.Popen([os.path.join(exe, "object_tracker"), "--ros-args", "-p", "use_sim_time:=true",
                                   "-p", f"config:={cfg_path}", "-p", f"table_z:={table_z}",
                                   "-p", f"table_lo:={lo}", "-p", f"table_hi:={hi}",
                                   "-p", f"debug_log:={os.path.join(out, 'perception_meas.jsonl')}"]
                                  + (["-p", f"dump_dir:={os.path.join(out, 'clouds')}",
                                      "-p", f"dump_every:={int(os.environ.get('PERC_DUMP_EVERY', '15'))}"]
                                     if os.environ.get("PERC_DUMP") else [])
                                  # PERC_CAMERAS=zed: tracker on a subset (ablation; all cameras still render)
                                  + (["-p", f"cameras:=[{os.environ['PERC_CAMERAS']}]"]
                                     if os.environ.get("PERC_CAMERAS") else [])
                                  # PERC_ANCHOR=zed: re-seat a track on repeated box-sized ZED fits outside its gate
                                  + (["-p", f"anchor_cams:=[{os.environ['PERC_ANCHOR']}]"]
                                     if os.environ.get("PERC_ANCHOR") else [])
                                  # PERC_OBJ_TOP=lo,hi / PERC_OBJ_EXT=min,max: object gate (real runner, ed3d925)
                                  + (["-p", f"object_top:=[{os.environ['PERC_OBJ_TOP']}]"]
                                     if os.environ.get("PERC_OBJ_TOP") else [])
                                  + (["-p", f"object_ext:=[{os.environ['PERC_OBJ_EXT']}]"]
                                     if os.environ.get("PERC_OBJ_EXT") else [])
                                  # PERC_QACC=0.1,1.0: tracker process noise (smoother / laggier)
                                  + (["-p", f"q_acc:=[{os.environ['PERC_QACC']}]"]
                                     if os.environ.get("PERC_QACC") else [])
                                  # --- real-runner tracker fusion mirror (src-eb, 2026-11-16; default off) ---
                                  # PERC_CONTACT=1: pusher fingertip as a one-sided face measurement + static hold /
                                  # freeze + no spawn next to the low pusher (push_c3plus_real.py --contact-push)
                                  + (["-p", "contact_push:=true", "-p", f"contact_r:={PAD_HALF}",
                                      "-p", f"pusher_z:={TIP_Z - PAD_HALF}",
                                      "-p", f"contact_coast:={float(os.environ.get('PERC_COAST', '2.0'))}"]
                                     if os.environ.get("PERC_CONTACT") == "1" else [])
                                  # PERC_ROI=0.008: fit tracked boxes inside their predicted footprint + margin first
                                  + (["-p", f"roi_fit:={float(os.environ['PERC_ROI'])}"]
                                     if os.environ.get("PERC_ROI") else [])
                                  # PERC_SIZE=L,W: known box footprint -> anchor static-camera face fits cut at the far edge
                                  + (["-p", f"object_size:=[{os.environ['PERC_SIZE']}]"]
                                     if os.environ.get("PERC_SIZE") else [])
                                  # PERC_ARROW=1: 360 deg yaw from the arrow on the top face (ZED colour)
                                  + (["-p", "arrow:=true"] if os.environ.get("PERC_ARROW") == "1" else [])
                                  # PERC_WRIST_GATE=0.015: wrist fits only update a track they agree with
                                  + (["-p", f"wrist_gate:={float(os.environ['PERC_WRIST_GATE'])}"]
                                     if os.environ.get("PERC_WRIST_GATE") else []),
                                  stdout=log, stderr=subprocess.STDOUT, env=env))
    print(f"push_c3plus: perception started (cameras {names}) -> {log.name}", flush=True)
    return procs


def interp(c, t):
    """First-order hold of the plan knots (as mujoco_push/run.py): position, velocity."""
    tk = c["t"]
    if t <= tk[0]:
        return c["p"][0], np.zeros(3)
    if t >= tk[-1]:
        return c["p"][-1], np.zeros(3)
    i = int(np.searchsorted(tk, t, side="right") - 1)
    a = (t - tk[i]) / (tk[i + 1] - tk[i])
    return (1 - a) * c["p"][i] + a * c["p"][i + 1], (c["p"][i + 1] - c["p"][i]) / (tk[i + 1] - tk[i])


def R_yaw(psi):
    """Hand pointing down (z = -world z), hand x = (cos psi, sin psi, 0)."""
    x = np.array([np.cos(psi), np.sin(psi), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    return np.column_stack([x, np.cross(z, x), z])


def mat_to_quat(R):
    """(x, y, z, w)."""
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x = np.copysign(x, R[2, 1] - R[1, 2])
    y = np.copysign(y, R[0, 2] - R[2, 0])
    z = np.copysign(z, R[1, 0] - R[0, 1])
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def slerp(q0, q1, s):
    d = float(q0 @ q1)
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + s * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(d)
    return (np.sin((1 - s) * th) * q0 + np.sin(s * th) * q1) / np.sin(th)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


OBJ_PARTS = [((0.0, 0.0), (0.05, 0.05))]   # (centre xy, half extents xy) per box part, set from --object in main


Q7_LIM = 3.05      # FR3 joint 7 limit as the Isaac articulation enforces it (hab1 s8: q7 sat at -3.05)


def yaw_q7_ok(cands, psi_now, q7, margin):
    """face-yaw candidates whose predicted joint 7 stays inside +-(Q7_LIM - margin). Hand yaw about +z and q7 turn in
    opposite senses (hab1 s8 log: yaw -1.57 rad -> q7 +0.9 rad within the move): q7_pred = q7 - wrap(cand - psi_now)."""
    return [c for c in cands if abs(q7 - wrap(c - psi_now)) <= Q7_LIM - margin]


def face_yaw(obj_xy, obj_yaw, target_xy, psi0):
    """Hand yaw whose pad normal (hand x) is the normal of the object face nearest to target_xy (all part faces are
    axis-aligned in the body frame: body x or y, from the nearest part); of the two (block symmetric under 180 deg)
    the one closest to psi0. Single box part = the original box rule."""
    c, s = np.cos(obj_yaw), np.sin(obj_yaw)
    d = np.array([[c, s], [-s, c]]) @ (np.asarray(target_xy) - np.asarray(obj_xy))
    best = None
    for ctr, half in OBJ_PARTS:
        e = d - np.asarray(ctr)
        o = np.abs(e) - np.asarray(half)
        dist = np.linalg.norm(np.maximum(o, 0.0)) if (o > 0).any() else float(o.max())
        if best is None or dist < best[0]:
            best = (dist, 0 if o[0] >= o[1] else 1)
    ang = obj_yaw + (0.0 if best[1] == 0 else np.pi / 2)
    return min((ang, ang + np.pi), key=lambda a: abs(wrap(a - psi0)))


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sync-dir", required=True)
    ap.add_argument("--urdf", default=os.path.expanduser("~/ci_mpc_assets/fr3_spacer3.urdf"))
    ap.add_argument("--out", default=os.path.join(MJP, "runs", "isaac_c3plus"))
    ap.add_argument("--goal-seq", type=float, nargs="+",
                    default=[0.62, 0.20, np.radians(45), 0.45, -0.23, np.pi, 0.40, 0.21, np.radians(-90)],
                    help="x y yaw triples (default: runs/sweep_box_far goals; chained, no reset)")
    ap.add_argument("--timeout", type=float, default=60.0, help="sim seconds per goal")
    ap.add_argument("--reset-per-goal", action="store_true",
                    help="every goal starts from the initial box pose and pusher start (as mujoco_push --reset-per-goal)")
    ap.add_argument("--goals-from", default="", help="python module in mujoco_push/sweep with GOALS (e.g. configs_combo)")
    ap.add_argument("--set", action="append", default=[], metavar="cp.KEY=VAL", help="as mujoco_push/run.py")
    ap.add_argument("--N", type=int, default=7)
    ap.add_argument("--admm", type=int, default=3)
    ap.add_argument("--declutter-cost", nargs="?", const="position", default="", choices=["", "position", "phased"],
                    help="position (DECLUTTER_CP): position-only, slight spin penalty, tip-velocity weight 3, N 12; phased "
                    "(DECLUTTER_PHASED_CP): position phase until 8 mm from the goal, then a light pose phase")
    ap.add_argument("--g-scale", type=float, default=0.1)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mass", type=float, default=0.05, help="planner object mass [kg]")
    ap.add_argument("--object", default="box", help="mujoco_push/objects.make_object kind (box / rect / T / L); the sim "
                    "needs the same PUSH_OBJECT")
    ap.add_argument("--mu-ee", type=float, default=0.42)
    ap.add_argument("--mu-ground", type=float, default=0.46)
    ap.add_argument("--ee-radius", type=float, default=PAD_HALF, help="pusher sphere radius [m] (pad half width)")
    ap.add_argument("--pusher-offset", type=float, default=TIP_Z - PAD_HALF - TCP_Z,
                    help="pusher centre beyond fr3_hand_tcp along the tool axis [m]")
    ap.add_argument("--table-z", type=float, default=0.2, help="table top in the world [m] (planner z = 0)")
    ap.add_argument("--obs-pos-std", type=float, default=0.0, help="observed object xy noise std [m] (0 = truth)")
    ap.add_argument("--obs-yaw-std", type=float, default=0.0, help="observed object yaw noise std [rad]")
    ap.add_argument("--obs-latency", type=float, default=0.0, help="observed object pose age [s]")
    ap.add_argument("--min-plan-latency", type=float, default=0.0, help="a finished solve is used no earlier than this many "
                    "sim seconds after its state was taken (2026-12-01: robot planning latency, multi-object 0.29-0.32 s, "
                    "single ~0.10 s per cycle; Isaac otherwise 0.13-0.17 s). 0 = as soon as ready")
    ap.add_argument("--obs-rate", type=float, default=0.0, help="object measurement rate [Hz] (0 = every reading, 30 Hz)")
    ap.add_argument("--obs-vel", choices=["gt", "fd"], default="gt",
                    help="object velocity: delayed ground truth, or low-passed finite difference of the measurements")
    ap.add_argument("--obs-tau", type=float, default=0.05, help="--obs-vel fd low-pass time constant [s]")
    ap.add_argument("--obs-source", choices=["model", "perception"], default="model",
                    help="model: --obs-* noise model on ground truth (stage 3a); perception: camera pipeline "
                         "(depth_noise + object_tracker on --perception-config; the sim needs CAMERA_CONFIG = same file)")
    ap.add_argument("--perception-config", default=os.path.join(os.path.dirname(os.path.dirname(HERE)),
                                                               "ci_mpc_perception", "config", "push_cams_sim.yaml"))
    ap.add_argument("--table-xy", type=float, nargs=2, default=[0.6, 0.8], help="table top extent (PUSH_TABLE) [m]")
    ap.add_argument("--obs-r-min", type=float, default=0.012, help="obstacle disc inflation for --clutter-aware [m]; "
                    "real pins: 0.004 (true half-widths; 0.012 blocked every side in a cluster, pinpush_1114)")
    ap.add_argument("--clutter-aware", action="store_true", help="clutter items (object.json clutter) as static "
                    "obstacle contacts in the LCS + sampler, updated every replan")
    ap.add_argument("--route", action="store_true", help="object-level router (c3plus.router) around the clutter: C3+ "
                    "gets intermediate waypoints")
    ap.add_argument("--route-mode", choices=["pose", "xy"], default="pose", help="pose: each waypoint is a full goal "
                    "(router yaw, advance within 3 cm / 0.35 rad); xy: waypoints steer the position only (final yaw "
                    "throughout, advance within 4 cm)")
    ap.add_argument("--multi-static", action="store_true", help="as the robot runner (2026-12-01): the planner's clutter / "
                    "neighbour states are frozen at each goal / push start (the robot uses the scan poses, untracked) "
                    "instead of the true per-cycle states")
    ap.add_argument("--multi", type=int, default=0, help="Push Anything multi-object LCS: the K nearest clutter items "
                    "in the planner state (free bodies with contacts; sampler picks an object uniformly)")
    ap.add_argument("--reset-tol", type=float, default=0.02, help="pusher error after the reset move that triggers a "
                    "joint-space re-home in the sim (m)")
    ap.add_argument("--start", type=float, nargs=3, default=[0.38, 0.0, 0.10], help="pusher centre start (planner frame)")
    # declutter (pin sorting, 2026-11-17): every pin on the table (slider + PUSH_CLUTTER pins) is pushable; the high-level
    # planner (ci_mpc_planner.declutter.plan_push, the real pinpush loop's) picks pin + target from the TRUE poses, C3+
    # pushes it, then re-plan from where everything ended up (no reset: knocked neighbours stay knocked) until every pin
    # is graspable / --declutter pushes / --declutter-budget sim s
    ap.add_argument("--declutter", type=int, default=0, help="max pushes of the declutter loop (0 = off)")
    ap.add_argument("--declutter-select", choices=["score", "centroid", "rollout"], default="score",
                    help="rollout (opt-in, 2026-12-08): declutter_rollout.plan_push_rollout - plan_push's top-K candidates "
                    "re-scored on a multi-pin rollout (predicted pins left + --rollout-w-shove per mm of neighbour shove), "
                    "hard path_clear off")
    ap.add_argument("--rollout-k", type=int, default=12)
    ap.add_argument("--rollout-w-shove", type=float, default=10.0)
    ap.add_argument("--rollout-w-miss", type=float, default=5.0)
    ap.add_argument("--rollout-reaim", action="store_true",
                    help="score with the closed-loop re-aiming push (declutter_rollout.rollout_reaim) instead of a straight one")
    ap.add_argument("--declutter-landing", default="", help="declutter goal (opt-in, 2026-11-26): JSON of measured landing "
                    "residuals (ci_mpc_planner/data/landing_residuals_isaac.json); plan_push scores the EXPECTED pins "
                    "left over them instead of assuming the pin lands exactly on the target")
    ap.add_argument("--keep-free", action="store_true")
    ap.add_argument("--declutter-shape", action="store_true", help="declutter (S1 object set, 2026-12-08, opt-in): the "
                    "grasp / clearance / push-target geometry from --object (declutter.set_shape_object: its footprint "
                    "rectangles and grasps) instead of the pin; off = the pin geometry (unchanged)")
    ap.add_argument("--grasp-margin", type=float, default=0.004)
    ap.add_argument("--declutter-region", default="0.30,0.70,-0.30,0.30", help="x0,x1,y0,y1 pins that may be pushed / "
                    "targets (the real runner's region)")
    ap.add_argument("--w-sep", type=float, default=0.0, help="declutter goal: separation reward per mm of (capped) gap "
                    "between the target and every other pin (plan_push w_sep; real default 1.0, 2026-11-19)")
    ap.add_argument("--sep-cap", type=float, default=0.03, help="declutter: per-pin cap of the separation reward [m]")
    ap.add_argument("--stop-graspable", action="store_true", help="declutter: end a push as soon as the pushed pin is "
                    "graspable (margin + --stop-buffer) - the real runner's default (pinpush_1152)")
    ap.add_argument("--stop-buffer", type=float, default=0.002)
    ap.add_argument("--neighbour-guard", type=float, default=0.0, help="declutter: end a push (failed) when the pushed pin "
                    "comes closer than this to another pin [m] (real default 0.0015); 0 = off")
    ap.add_argument("--declutter-budget", type=float, default=900.0, help="[sim s] total")
    ap.add_argument("--ff-force", choices=["off", "on"], default="off", help="send C3+'s planned contact force "
                    "(horizontal) as MpcCommand.wrench (controller F_ff_), as push_c3plus_real --ff-force; C3 mode at push "
                    "height only")
    ap.add_argument("--ff-max", type=float, default=5.0, help="--ff-force / --ff-adapt safety clip of |F_xy| [N]")
    ap.add_argument("--ffa", action="append", default=[], metavar="KEY=VAL", help="--ff-adapt: ForceAdapt overrides "
                    "(up, tau, v_lo, v_hi, gap, win, win_fast, normal_dir), as the real runner's --ffa")
    ap.add_argument("--ff-adapt", choices=["off", "on"], default="off", help="push force from the observed object motion "
                    "(ForceAdapt), as push_c3plus_real --ff-adapt; replaces --ff-force when on")
    ap.add_argument("--conv-gate", choices=["off", "on"], default="off", help="hold instead of executing a C3 plan whose "
                    "last ADMM violation exceeds --viol-gate (as push_c3plus_real --conv-gate)")
    ap.add_argument("--viol-gate", type=float, default=10.0)
    ap.add_argument("--away-stop", type=float, default=0.0, help="stop the push when the object's goal error grows this far "
                    "above its minimum in this push [m]; 0 = off")
    ap.add_argument("--executor", choices=["c3", "line"], default="c3", help="who executes a push: c3 = SamplingC3, "
                    "line = classical push-through-the-centre line pusher (2026-11-19 executor ablation)")
    ap.add_argument("--line-v", type=float, default=0.04, help="--executor line: push speed [m/s]")
    ap.add_argument("--line-k", type=float, default=3.0, help="--executor line: lateral gain [1/s]")
    ap.add_argument("--line-lat", type=float, default=0.006, help="--executor line: lateral offset -> reposition [m]")
    ap.add_argument("--period", type=float, default=0.07, help="replanning period [sim s]")
    ap.add_argument("--cmd-rate", type=float, default=200.0, help="command rate [Hz sim]")
    ap.add_argument("--traj-dt", type=float, default=0.05)
    ap.add_argument("--yaw-air", type=float, default=0.03, help="turn the hand only above z_push + this [m]")
    ap.add_argument("--yaw-q7-guard", type=float, default=0.0,
                    help="> 0: joint-limit-aware hand yaw on repositioning (2026-11-24, hab1 s8: q7 at its limit -3.05, the "
                         "face rule asked for a turn the wrist cannot make and the arm swung to the q1 limit). Of the two "
                         "equivalent face yaws keep those whose predicted q7 (= q7 - wrap(yaw change)) stays this far [rad] "
                         "inside +-Q7_LIM; none -> keep the current yaw. 0 = off (unchanged).")
    ap.add_argument("--max-rot-speed", type=float, default=0.0, help="hand-yaw rate limit of the streamed command [rad/s "
                    "sim]; 0 = off (default: planner yaw changes are steps). Mirrors push_c3plus_real.py --max-rot-speed 0.6 "
                    "(fd3c7f9: 25-70 deg steps drove joint 7 at 3.9 rad/s and the 37 Hz buzz on the real FR3)")
    ap.add_argument("--retreat-z", type=float, default=0.0, help="--obs-source perception: box track older than "
                    "--perc-hold s (sim) -> no new solves, pusher straight up to this height above the table, then to the "
                    "robot side of the box (last estimate - 0.12 along the radial), resume when fresh. 0 = off (default: "
                    "keep planning on the last estimate). Mirrors push_c3plus_real.py 4346a1b (c3push_1202: the hand hid "
                    "the cube from the ZED and holding kept it hidden)")
    ap.add_argument("--perc-hold", type=float, default=1.0, help="--retreat-z: stale-track threshold [s sim]")
    ap.add_argument("--cam-stale", type=float, default=0.0, help="--retreat-z also when the box had no CAMERA fit for this "
                    "long [s sim] (contact / static-hold updates keep the track stamp fresh: ovn_ho OH+T+S s0, hand hovering "
                    "over the box, robot + estimate frozen 68 s). 0 = off; > contact coast (2 s), e.g. 4")
    ap.add_argument("--max-speed-z", type=float, default=0.0, help="vertical set-point speed limit of the streamed plan "
                    "[m/s sim]; 0 = off (default, as before). Mirrors push_c3plus_real.py --max-speed-z 0.05 (db98003)")
    ap.add_argument("--protocol", choices=["", "h1"], default="", help="h1 (2026-12-09, S1 rebuild; needs --declutter): an "
                    "attempt = one planner goal and ends ONLY on success (true pose within 5 mm AND 0.1 rad, symmetry from "
                    "config/grasp_areas.yaml; ci_mpc_planner/episode_rules.py) or after 90 s sim; no graspable stop, no "
                    "neighbour guard, no away stop; the pusher retracts after every attempt; attempts.jsonl + series/*.csv")
    ap.add_argument("--artifact-travel", action="store_true", help="ARTIFACT TRAVEL (opt-in, logging only): per C3 plan "
                    "the planned part travel minus the path-rollout travel -> log.jsonl art / ez, summary.json artifact_travel")
    ap.add_argument("--s1-lockstep", action="store_true", help="S1 episode, plain lockstep (opt-in; 2026-12-12, replaces "
                    "the 12-10 stop-and-go; needs --protocol h1, the sim started with LOCKSTEP=1 (+ PHYSICS_HZ, 100 for "
                    "H1) and the controller with the mpc_command ack): every control step = one physics step: read "
                    "state, plan if due (every K knot intervals, no stop, no settle, no latency), apply, step; episode "
                    "logic in ci_mpc_planner/s1_episode.py; outputs attempts (+ cycles / series with --sg-diag) .csv + "
                    "run_config.json")
    ap.add_argument("--sg-k", type=int, default=4, help="--s1-lockstep: knot intervals executed per plan (replan interval)")
    ap.add_argument("--sg-first-contact", choices=["runner", "c3plus"], default="runner", help="--s1-lockstep: runner = "
                    "the real-robot runner's approach (pin_approach: start behind the head face, up / over / down; "
                    "default, user 2026-12-10); c3plus = C3+ repositions to its own first contact (the old sim rule)")
    ap.add_argument("--sg-hand-yaw", choices=["cost", "face"], default="cost", help="--s1-lockstep: cost = the robot's "
                    "hand-yaw cost at the start pose, held during the push (default); face = face toward the contact")
    ap.add_argument("--sg-tool", default="", help="--s1-lockstep hand-yaw cost: robot tool yaml (tool mask of the camera "
                    "view term); default ci_mpc_planner/config/robot_tool_1040.yaml")
    ap.add_argument("--dump-planner-cfg", default="", help="write the effective planner cfg (the dict the solver process "
                    "gets: object, mass, N, admm, samples, over{pp, c3, cp}, ...) as json to this path and exit (no ROS / "
                    "Isaac; robot-vs-sim configuration checks)")
    ap.add_argument("--sg-goals", default="", help="--s1-lockstep: 'x,y,yaw;x,y,yaw;...' fixed goals for body 0 instead of "
                    "plan_push (single-object push scenes, e.g. the mustard tipping check)")
    ap.add_argument("--physics-check", choices=["", "rest", "push"], default="", help="--s1-lockstep: physics check "
                    "instead of an episode (12-10, mass sweep): rest = 10 s untouched; push = scripted straight push of "
                    "body 0 along +x at 0.05 m/s for 0.10 m; both report PhysX mass / inertia -> physics_check.json")
    ap.add_argument("--sg-rep", type=int, default=0, help="--s1-lockstep replicate: planner + episode seeds = seed + "
                    "7919 rep (observation noise, sampler); the scene stays the one of --seed")
    ap.add_argument("--sg-start-head", type=float, default=0.025, help="--s1-lockstep runner approach: standoff from the "
                    "pin head face [m] (robot --start-head); retries at 0.8x / 0.6x of it (pin_approach.HEAD_LADDER)")
    ap.add_argument("--expect-qp-solver", default="", help="--s1-lockstep: the run fails unless the planner's effective "
                    "c3.qp_solver is this (and c3.final_zero_tol is 0); set per config by c3plus_batch")
    ap.add_argument("--sg-diag", action="store_true", help="--s1-lockstep: extra diagnostics (off by default): episode "
                    "cycles / series logs (EpisodeConfig.diag), per-cycle printout (gap, planned vs actual pusher at the "
                    "executed knots, goal error) + every PlanRequest pickled to <out>/diag_requests.pkl")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    H1 = a.protocol == "h1"
    rm_ = os.environ.get("DECLUTTER_REACH_MAP")
    if rm_ and not os.path.exists(rm_):
        print(f"push_c3plus: FAIL reach map {rm_} missing (code tree synced without its .npz inputs?)", flush=True)
        return 2
    if a.s1_lockstep:
        # determinism across machines + 1 BLAS thread per process (user 2026-12-10): ci_mpc_planner.run_env.REQUIRED
        from ci_mpc_planner import run_env
        bad = run_env.problems()
        if bad:
            print(f"push_c3plus: FAIL environment: {'; '.join(bad)} (set by run_batch.sh / run_local.py)", flush=True)
            return 2
    if a.s1_lockstep:
        assert H1, "--s1-lockstep needs --protocol h1"
        assert a.ff_adapt != "on" and a.obs_source != "perception" and a.retreat_z <= 0, \
            "--s1-lockstep: force adaptation / live perception / retreat are not part of the S1 protocol"
        a.artifact_travel = True                        # cycle log: artifact travel per plan (logging only)
    if H1:
        from ci_mpc_planner import episode_rules as ER
        assert a.declutter > 0 or a.physics_check, "--protocol h1 needs --declutter"
        a.stop_graspable, a.neighbour_guard, a.away_stop, a.timeout = False, 0.0, 0.0, ER.T_LIMIT
        os.makedirs(os.path.join(a.out, "series"), exist_ok=True)
    if a.artifact_travel:
        _art_init(vars(a))

    over = {"cp": {}, "c3": {}, "pp": {}}
    for s in a.set:
        k, v = s.split("=", 1)
        grp, key = k.split(".", 1)
        try:
            v = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            pass
        over[grp][key] = v
    if a.declutter_cost:
        apply_declutter_cost(a, over)
    for grp, cls in (("cp", ControllerParams), ("c3", C3Options), ("pp", PlannerParams)):
        bad = set(over[grp]) - set(cls.__dataclass_fields__)
        assert not bad, f"--set: unknown {grp} fields {bad}"
    goals = [(np.array(a.goal_seq[i:i + 2]), a.goal_seq[i + 2]) for i in range(0, len(a.goal_seq), 3)]
    if a.goals_from:
        import importlib
        sys.path.insert(0, os.path.join(MJP, "sweep"))
        goals = [(np.array(g[:2]), float(g[2])) for g in importlib.import_module(a.goals_from).GOALS]
    global OBJ_PARTS
    spec = make_object(a.object, a.mass)
    OBJ_PARTS = [(tuple(p.pos[:2]), tuple(p.size[:2]) if p.kind == "box" else (p.size[0], p.size[0])) for p in spec.parts]
    cfg = dict(object=a.object, mass=a.mass, mu_ee=a.mu_ee, mu_ground=a.mu_ground, ee_radius=a.ee_radius, N=a.N, admm=a.admm,
               samples=a.samples, seed=a.seed + 7919 * a.sg_rep, g_scale=a.g_scale, over=over, aware=a.clutter_aware, route=a.route,
               route_mode=a.route_mode, multi=a.multi, table_z=a.table_z, obs_r_min=a.obs_r_min,
               executor=a.executor, line_v=a.line_v, line_k=a.line_k, line_lat=a.line_lat, period=a.period)
    z_push = ControllerParams(**over["cp"]).z_push
    if a.s1_lockstep:                         # solver check (user 2026-12-10): effective planner cfg vs the config's intent
        qs_ = cfg["over"]["c3"].get("qp_solver", "osqp")
        zt_ = float(cfg["over"]["c3"].get("final_zero_tol", 0.0))
        if not a.expect_qp_solver or qs_ != a.expect_qp_solver or zt_ != 0.0:
            print(f"push_c3plus: FAIL solver check: qp_solver {qs_!r} (expected {a.expect_qp_solver or 'unset'!r}), "
                  f"final_zero_tol {zt_} (must be 0)", flush=True)
            return 2
    if a.dump_planner_cfg:
        json.dump(cfg, open(a.dump_planner_cfg, "w"), indent=1, default=str)
        print(f"push_c3plus: planner cfg -> {a.dump_planner_cfg}", flush=True)
        return 0
    pool = cf.ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"),
                                  initializer=w_noop if a.s1_lockstep else w_init, initargs=(cfg,))

    import pinocchio as pin
    import rclpy
    from ci_mpc_msgs.msg import MpcCommand
    from rclpy.parameter import Parameter
    from sensor_msgs.msg import JointState

    full = pin.buildModelFromUrdf(a.urdf)
    lock = [full.getJointId(n) for n in full.names if n.startswith("fr3_finger")]
    model = pin.buildReducedModel(full, lock, pin.neutral(full)) if lock else full
    data = model.createData()
    fid = model.getFrameId("fr3_hand_tcp")
    qidx = [model.idx_qs[model.getJointId(n)] for n in ARM]

    rclpy.init()
    node = rclpy.create_node("push_c3plus", parameter_overrides=[Parameter("use_sim_time", value=True)])
    js = {}
    node.create_subscription(JointState, "/joint_states",
                             lambda m: js.update(zip(m.name, zip(m.position, m.velocity or [0.0] * len(m.name)))), 10)
    pub = node.create_publisher(MpcCommand, "/cartesian_impedance_controller/mpc_command", 10)

    def now():
        return node.get_clock().now().nanoseconds * 1e-9

    LS = dict(s=None)                    # --s1-lockstep: the lockstep server's last state replaces object.json / joint states

    def ee_state():
        if LS["s"] is not None:
            jq = dict(zip(ARM, zip(LS["s"]["q"], LS["s"]["dq"])))    # Isaac DOF velocities (they are fine)
        elif not all(n in js for n in ARM):
            return None
        else:
            jq = js
        q = pin.neutral(model)
        dq = np.zeros(model.nv)
        for n, i in zip(ARM, qidx):
            q[i], dq[i] = jq[n]
        pin.forwardKinematics(model, data, q, dq)
        if a.s1_lockstep:
            # 2026-12-10 (sg_diag2): getFrameJacobian reads data.J, which forwardKinematics does NOT fill: without this
            # the pusher velocity was exactly 0 in every push_c3plus run since 2026-11-06 (the old protocol keeps that
            # behaviour for reproducibility; user decision pending). push_c3plus_real.fk has the same pattern.
            pin.computeJointJacobians(model, data, q)
        pin.updateFramePlacements(model, data)
        M = data.oMf[fid]
        J = pin.getFrameJacobian(model, data, fid, pin.LOCAL_WORLD_ALIGNED)
        R = M.rotation
        p = M.translation + R[:, 2] * a.pusher_offset
        w = J[3:] @ dq
        v = J[:3] @ dq + np.cross(w, R[:, 2] * a.pusher_offset)
        return p, v, R

    obj_path = os.path.join(a.sync_dir, "object.json")
    TARGET = [0]                         # --declutter: the pushed body (0 = slider, k = clutter k-1)

    def obj_raw():
        if LS["s"] is not None:
            b0, cl = LS["s"]["bodies"][0], LS["s"]["bodies"][1:]
            return dict(cube=b0["pos"], quat_wxyz=b0["quat_wxyz"], lin_vel=b0["lin_vel"], ang_vel=b0["ang_vel"],
                        t=LS["s"]["t"], clutter=cl)
        try:
            o = json.load(open(obj_path))
        except (OSError, ValueError):
            return None
        if "lin_vel" not in o:
            return None
        return o

    def bodies(o):
        """slider + clutter as one list of dicts (kind, pos, quat_wxyz, lin_vel, ang_vel, mass)."""
        return [dict(kind=a.object, pos=o["cube"], quat_wxyz=o["quat_wxyz"], lin_vel=o["lin_vel"], ang_vel=o["ang_vel"],
                     mass=a.mass)] + list(o.get("clutter") or [])

    def obj_state():
        o = obj_raw()
        if o is None or not a.declutter:
            return o
        B = bodies(o)                    # the target as "the object", every other body as clutter
        tb = B[TARGET[0]]
        o2 = dict(o, cube=tb["pos"], quat_wxyz=tb["quat_wxyz"], lin_vel=tb["lin_vel"], ang_vel=tb["ang_vel"])
        o2["clutter"] = [b for i_, b in enumerate(B) if i_ != TARGET[0]]
        return o2

    def all_poses():
        """(n, 3) x, y, yaw of every body (declutter indices), z column separately: (P, z)."""
        o = obj_raw()
        B = bodies(o)
        P = np.array([[b["pos"][0], b["pos"][1], 2 * np.arctan2(b["quat_wxyz"][3], b["quat_wxyz"][0])] for b in B])
        return P, np.array([b["pos"][2] for b in B])

    dc = dict(log=[], t0=None)
    if a.declutter:
        from ci_mpc_planner import declutter as DC
        dreg = [float(v_) for v_ in a.declutter_region.split(",")]
        dgrip = DC.Gripper(margin=a.grasp_margin)
        if a.declutter_shape:
            DC.set_shape_object(a.object)
    LANDING, LANDING_YAW = None, "target"
    if a.declutter and a.declutter_landing:
        import json as _json
        _f = a.declutter_landing
        if not os.path.isabs(_f) and not os.path.exists(_f):    # relative to the planner package (data/...)
            import ci_mpc_planner as _cmp
            _f = os.path.join(os.path.dirname(_cmp.__file__), _f)
        _lj = _json.load(open(os.path.expanduser(_f)))
        LANDING, LANDING_YAW = _lj["residuals"], _lj.get("yaw_mode", "target")
        print(f"push_c3plus: declutter landing model {_f} ({len(LANDING)} residuals, yaw {LANDING_YAW})", flush=True)

    h1 = dict(att=None, rows=[], next=0.0)

    def h1_start(t_abs):
        """--protocol h1: open the attempt for the goal just set (true poses of all bodies at this moment)."""
        if not H1:
            return
        P_, _ = all_poses()
        kinds_ = [b_["kind"] for b_ in bodies(obj_raw())]
        g_, gy_ = goals[gi]
        h1["att"] = ER.Attempt(f"a{len(h1['rows']):02d}", kinds_, TARGET[0], P_, [g_[0], g_[1], gy_], t_limit=a.timeout,
                               ee_radius=a.ee_radius)
        h1["t_abs"], h1["next"] = float(t_abs), float(t_abs)
        h1["pg_start"] = [bool(v_) for v_ in DC.graspable(list(P_), dgrip)]

    def h1_finish(Pf):
        """--protocol h1: close the attempt with the poses after the retract; attempts.jsonl row + series csv."""
        att_ = h1["att"]
        row = att_.finish(Pf)
        pg_ = [bool(v_) for v_ in DC.graspable(list(Pf), dgrip)]
        row.update(t_goal_set_sim=h1["t_abs"], planner_graspable=pg_[att_.k], planner_graspable_start=h1["pg_start"][att_.k],
                   planner_graspable_all=pg_, n_planner_graspable=int(sum(pg_)))
        with open(os.path.join(a.out, "series", f"{att_.id}.csv"), "w") as fh_:
            fh_.write("attempt_id,t_s,pos_err_mm,yaw_err_rad,gap_mm,contact,mode\n")
            for r_ in att_.series:
                fh_.write(f"{att_.id},{r_['t']},{r_['pos_err_mm']},{r_['yaw_err_rad']},"
                          f"{'' if r_['gap_mm'] is None else r_['gap_mm']},"
                          f"{'' if r_['contact'] is None else int(r_['contact'])},{r_['mode'] or ''}\n")
        with open(os.path.join(a.out, "attempts.jsonl"), "a") as fh_:
            fh_.write(json.dumps(row, default=float) + "\n")
        h1["rows"].append(row)
        h1["att"] = None
        return row

    def send_progress():
        """per push: the graspable-shortfall spec for the switch-decision log (after w_reset_goal)."""
        if not (a.declutter and a.stop_graspable):
            return
        P_, _ = all_poses()
        k_ = TARGET[0]
        others_ = [q_.tolist() for j_, q_ in enumerate(P_) if j_ != k_]
        need_ = [j_ if j_ < k_ else j_ - 1 for j_ in dc.get("need_idx", [])]
        pool.submit(w_set_progress, dict(others=others_, margin=a.grasp_margin, stop_buffer=a.stop_buffer,
                                         **({"shape": a.object} if a.declutter_shape else {}),
                                         need=need_)).result()

    def declutter_plan():
        """next push from the true poses: (pin, target) or None (all graspable / no valid push / limits)."""
        P, Z = all_poses()
        ok = DC.graspable(list(P), dgrip)
        movable = [i_ for i_, p_ in enumerate(P) if dreg[0] <= p_[0] <= dreg[1] and dreg[2] <= p_[1] <= dreg[3]
                   and Z[i_] - a.table_z > -0.01]
        why = {}
        _pkw = dict(reach=((dreg[0], dreg[1]), (dreg[2], dreg[3])), why=why, movable=movable, tool_r=a.ee_radius,
                    keep_free=a.keep_free, avoid=[(e["pin"], e["target"][:2]) for e in dc["log"] if not e.get("success")],
                    w_sep=a.w_sep, r_cap=a.sep_cap, landing=LANDING, landing_yaw=LANDING_YAW)
        if a.declutter_select == "rollout":
            from ci_mpc_planner import declutter_rollout as DRO
            plan = DRO.plan_push_rollout(list(P), dgrip, K=a.rollout_k, w_shove=a.rollout_w_shove, w_miss=a.rollout_w_miss,
                                         reaim=a.rollout_reaim, **_pkw)
        else:
            plan = DC.plan_push(list(P), dgrip, select=a.declutter_select, **_pkw)
        if plan is not None:
            dc["gap0"] = DC.min_pin_dist(plan.pin, list(P))
            dc["need_idx"] = [j_ for j_ in range(len(P)) if j_ != plan.pin and j_ in
                              [k_ if k_ < plan.pin else k_ + 1 for k_ in
                               DC.freed_by(P[plan.pin], plan.target, [q_ for j2, q_ in enumerate(P) if j2 != plan.pin],
                                           dgrip)]]
        ent = dict(n_graspable=int(sum(ok)), n=len(P), poses=P.tolist(), z=Z.tolist(), why=why)
        if plan is None:
            ent.update(stop="all graspable" if all(ok) else "no valid push")
        dc.setdefault("states", []).append(ent)
        print(f"push_c3plus: declutter state {sum(ok)}/{len(P)} graspable" +
              (f" -> push pin {plan.pin} to ({plan.target[0]:.3f}, {plan.target[1]:.3f}, "
               f"{np.degrees(plan.target[2]):.0f} deg), {plan.n_left} left after" if plan is not None else
               f": STOP ({ent['stop']}; rejections {why})"), flush=True)
        return plan

    def clutter_poses():
        """(n, 3) x, y, yaw of the clutter bodies (object.json "clutter"), or None without clutter."""
        o = obj_state()
        if o is None or not o.get("clutter"):
            return None
        return np.array([[c["pos"][0], c["pos"][1], 2 * np.arctan2(c["quat_wxyz"][3], c["quat_wxyz"][0])]
                         for c in o["clutter"]])

    def clutter_items():
        """object.json clutter dicts (kind, pos, quat_wxyz, lin_vel, ang_vel, mass) as planner input with
        --clutter-aware / --route / --multi, else None."""
        if not (a.clutter_aware or a.route or a.multi > 0):
            return None
        o = obj_state()
        if o is None or not o.get("clutter"):
            return None
        return o["clutter"]

    _static = {"t0": None, "c": None}

    def clutter_for_plan():
        """clutter_items(); with --multi-static the snapshot from this goal's start, at rest (robot: scan poses)."""
        c = clutter_items()
        if not a.multi_static or c is None:
            return c
        if _static["t0"] != t_goal0:
            _static["t0"] = t_goal0
            _static["c"] = [dict(d, lin_vel=[0.0, 0.0, 0.0], ang_vel=[0.0, 0.0, 0.0]) for d in c]
        return _static["c"]

    def clutter_disp(c0):
        """per clutter body: xy displacement [m], |yaw change| [rad] since c0."""
        c1 = clutter_poses()
        if c0 is None or c1 is None:
            return None
        return [dict(d=float(np.linalg.norm(b[:2] - a_[:2])), dyaw=float(abs(wrap(b[2] - a_[2])))) for a_, b in zip(c0, c1)]

    obs = ObsModel(a.obs_pos_std, a.obs_yaw_std, a.obs_latency, a.obs_rate, a.obs_vel, a.obs_tau, a.seed)
    if obs.active:
        print(f"push_c3plus: observed object state: pos std {a.obs_pos_std * 1e3:.1f} mm, yaw std "
              f"{np.degrees(a.obs_yaw_std):.1f} deg, latency {a.obs_latency * 1e3:.0f} ms, rate {a.obs_rate:.0f} Hz, "
              f"velocity {a.obs_vel}", flush=True)

    def state(observed=False):
        """ground-truth state (default) or, with observed=True, the --obs-* observed object (planner input)."""
        e, o = ee_state(), obj_state()
        if e is None or o is None:
            return None, None
        p, v, R = e
        x = np.zeros(NX)
        x[0:3] = p - [0, 0, a.table_z]
        x[3:7] = o["quat_wxyz"]
        x[7:10] = np.array(o["cube"]) - [0, 0, a.table_z]
        x[10:13] = v
        x[13:16] = o["ang_vel"]
        x[16:19] = o["lin_vel"]
        if observed and obs.active:
            po, qo, lo, ao = obs.update(o)
            x[3:7], x[7:10], x[13:16], x[16:19] = qo, po - [0, 0, a.table_z], ao, lo
        return x, R

    def physics_check(req, send, kinds, masses, dt_tick):
        """--physics-check (mass sweep prerequisite, user 12-10). rest: the arm holds still above the table, every body
        untouched for 10 s: drift, speeds after 1 s, z range (penetration / jitter), tilt. push: the pusher goes to 15 mm
        behind body 0 (approach_moves), pushes along +x at 0.05 m/s for 0.10 m, holds 1 s: body motion, tracking lag /
        lateral error, force estimates (stiffness 2500 N/m x lag; mu m g from the steady push). PhysX mass / inertia."""
        from ci_mpc_planner import pin_approach as PA
        from ci_mpc_planner import s1_episode as SE_
        mp = req("massprops")
        out = dict(mode=a.physics_check, kinds=kinds, masses_cfg=masses, massprops=mp.get("massprops"), dt_tick=dt_tick)
        xs_, R_ = state()
        psi = float(np.arctan2(R_[1, 0], R_[0, 0]))
        p_hold = xs_[IPE].copy()

        def snap():
            s_ = LS["s"]
            B = s_["bodies"]
            return (float(s_["t"]), np.array([b_["pos"] for b_ in B], float), np.array([b_["quat_wxyz"] for b_ in B], float),
                    np.array([b_["lin_vel"] for b_ in B], float), np.array([b_["ang_vel"] for b_ in B], float))
        rows = []
        if a.physics_check == "rest":
            send(p_hold, np.zeros(3), R_yaw(psi), True)
            for _ in range(int(round(10.0 / 0.1))):
                req("step", n=max(1, int(round(0.1 / dt_tick))))
                rows.append(snap())
            P0 = rows[0][1]
            body = []
            for j in range(len(kinds)):
                pos = np.array([r_[1][j] for r_ in rows])
                late = [r_ for r_ in rows if r_[0] - rows[0][0] >= 1.0]
                body.append(dict(
                    id=j, kind=kinds[j], drift_xy_mm=1e3 * float(np.linalg.norm(pos[-1, :2] - P0[j, :2])),
                    drift_xy_max_mm=1e3 * float(np.max(np.linalg.norm(pos[:, :2] - P0[j, :2], axis=1))),
                    z_range_mm=1e3 * float(pos[:, 2].max() - pos[:, 2].min()), z_first_mm=1e3 * float(pos[0, 2]),
                    z_min_mm=1e3 * float(pos[:, 2].min()),
                    v_max_after_1s_mm_s=1e3 * float(max(np.linalg.norm(r_[3][j]) for r_ in late)),
                    w_max_after_1s=float(max(np.linalg.norm(r_[4][j]) for r_ in late)),
                    tilt_max=float(max(SE_.tilt(r_[2][j]) for r_ in rows))))
            out["bodies"] = body
            print("PHYSICS rest: " + "; ".join(f"{b_['id']} drift {b_['drift_xy_max_mm']:.3f} mm z-range "
                                               f"{b_['z_range_mm']:.3f} mm v>1s {b_['v_max_after_1s_mm_s']:.2f} mm/s"
                                               for b_ in body), flush=True)
        else:
            t0, P0 = snap()[0], snap()[1]
            o = P0[0]
            from ci_mpc_planner.c3plus import object_set as OS_
            nm_ = kinds[0][3:] if str(kinds[0]).startswith("os_") else kinds[0]
            half = max(abs(r_[0]) + r_[2] for r_ in OS_.footprint_rects(nm_)) if nm_ in OS_.OBJECTS else 0.02
            u = np.array([1.0, 0.0])
            start = o[:2] - (half + a.ee_radius + 0.015) * u
            p_last = p_hold.copy()
            for p1, T, settle in PA.approach_moves(p_hold, start, z_push, 0.03, 0.06, 0.03, 0.8):
                p0_ = p_last
                n_ = int(np.ceil((T + settle) / dt_tick))
                for i_ in range(n_):
                    p_, v_ = PA.minjerk(p0_, p1, T, (i_ + 1) * dt_tick)
                    send(p_, np.zeros(3), R_yaw(psi), True)
                    req("step", n=1)
                p_last = p1.copy()
            v_push, L = 0.05, 0.10
            n_push, n_hold = int(round(L / v_push / dt_tick)), int(round(1.0 / dt_tick))
            for i_ in range(n_push + n_hold):
                tau = min((i_ + 1) * dt_tick, L / v_push)
                p_cmd = p_last + np.r_[u * v_push * tau, 0.0]
                v_cmd = np.r_[u * v_push, 0.0] if i_ < n_push else np.zeros(3)
                send(p_cmd, v_cmd, R_yaw(psi), True)
                req("step", n=1)
                xs2, _ = state()
                t_, P_, Q_, V_, W_ = snap()
                rows.append(dict(t=t_, p_cmd=p_cmd.tolist(), p_meas=xs2[IPE].tolist(), body0=P_[0].tolist(),
                                 v0=V_[0].tolist(), tilt0=SE_.tilt(Q_[0]), pushing=i_ < n_push))
            pc = np.array([r_["p_cmd"] for r_ in rows])
            pm = np.array([r_["p_meas"] for r_ in rows])
            ob = np.array([r_["body0"] for r_ in rows])
            vb = np.array([r_["v0"] for r_ in rows])
            ps = np.array([r_["pushing"] for r_ in rows])
            lag = (pc[:, :2] - pm[:, :2]) @ u
            lat = np.abs((pc[:, :2] - pm[:, :2]) @ np.array([-u[1], u[0]]))
            steady = ps & (np.arange(len(rows)) * dt_tick >= 0.8)      # after the first 0.8 s of the push
            m0 = masses[0]
            out.update(push=dict(
                body_disp_mm=1e3 * float(np.linalg.norm(ob[-1, :2] - P0[0, :2])),
                body_v_steady_mm_s=1e3 * float(np.mean(vb[steady, :2] @ u)) if steady.any() else None,
                lag_mean_mm=1e3 * float(lag[steady].mean()) if steady.any() else None, lag_max_mm=1e3 * float(lag.max()),
                lateral_max_mm=1e3 * float(lat.max()), z_err_max_mm=1e3 * float(np.abs(pc[:, 2] - pm[:, 2]).max()),
                force_est_stiffness_N=2500.0 * float(lag[steady].mean()) if steady.any() else None,
                force_mu_m_g_N=0.46 * m0 * 9.81, tilt_max=float(max(r_["tilt0"] for r_ in rows))), series=rows)
            print(f"PHYSICS push: {json.dumps(out['push'])}", flush=True)
        print(f"PHYSICS massprops: {json.dumps(out['massprops'])}", flush=True)
        json.dump(out, open(os.path.join(a.out, "physics_check.json"), "w"), indent=1, default=float)
        json.dump(dict(args=vars(a), physics_check=a.physics_check, n_attempts=0, n_success=0, results=[]),
                  open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=float)
        print(f"SUMMARY isaac physics check {a.physics_check}", flush=True)
        req("quit")
        return 0

    def s1_lockstep():
        """S1 episode on the lockstep sim, plain lockstep (2026-12-12; stop-and-go 12-10 removed). Physics advances only
        here (req "step", one physics step per control step); every command
        is acknowledged by the controller before the step that uses it; the episode (ci_mpc_planner/s1_episode.py) and
        the planner glue (s1_planner.C3Planner in the solver process) are the same modules the vectorized envs use.
        Nothing derived from wall time enters the planner or the plan application."""
        import csv
        import platform
        import socket

        from std_msgs.msg import Header

        from ci_mpc_planner import episode_rules as ER_
        from ci_mpc_planner import s1_episode as SE
        from ci_mpc_planner import s1_planner as SP
        from ci_mpc_planner.c3plus.controller import ControllerParams as _CP
        assert not _CP(**over["cp"]).use_predicted_x0, "--s1-lockstep needs --set cp.use_predicted_x0=False"
        assert a.declutter_select in ("score", "centroid") and not a.declutter_landing, \
            "--s1-lockstep: goal setter = plan_push (score / centroid) without landing model"
        # --declutter-shape: declutter's footprint is set process-wide (DC.set_shape_object in main): one object type
        # per scene. Known module-level state, to be moved into PlanPushGoalSetter for mixed scenes.
        # ---- lockstep connection + command ack
        port_f = os.path.join(a.sync_dir, "lockstep_port")
        t_w = time.time()
        while not os.path.exists(port_f) and time.time() - t_w < 300:
            time.sleep(0.1)
        sock = socket.create_connection(("127.0.0.1", int(open(port_f).read())), timeout=900)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        rf = sock.makefile("rb")

        def req(op, **kw):
            sock.sendall((json.dumps(dict(op=op, **kw)) + "\n").encode())
            s_ = json.loads(rf.readline())
            if "bodies" in s_:
                LS["s"] = s_
            return s_

        acked = {"tag": None}
        node.create_subscription(Header, "/cartesian_impedance_controller/mpc_command_ack",
                                 lambda m: acked.update(tag=m.frame_id), 50)
        seq, n_resend = [0], [0]

        def send(p_c, v, R, integral, ff=None):
            """publish, then wait (wall) until the controller has this command in its buffer; resend if lost."""
            seq[0] += 1
            tag = f"sg{seq[0]}"
            for k_ in range(100):
                publish(p_c, v, R, integral, ff=ff, tag=tag)
                t0_ = time.time()
                while time.time() - t0_ < 0.25:
                    rclpy.spin_once(node, timeout_sec=0.002)
                    if acked["tag"] == tag:
                        n_resend[0] += k_
                        return
            raise RuntimeError("s1-lockstep: no mpc_command ack (controller without the ack? build_ctrl.sh + CTRL_OVERLAY=1)")

        s0 = req("lock")
        print(f"push_c3plus: LOCKSTEP at sim t {s0['t']:.4f} (sim steps so far {s0['n_steps']})", flush=True)
        # plain lockstep: one physics step per control step (sim --physics-hz: app dt = physics dt)
        dt_tick, dt_phys = float(s0.get("update_dt") or 0.0), float(s0.get("physics_dt") or 0.0)
        print(f"push_c3plus: control step {dt_tick * 1e3:.4f} ms, physics step {dt_phys * 1e3:.4f} ms", flush=True)
        if not (dt_phys > 0 and abs(dt_tick - dt_phys) < 1e-5):
            print("push_c3plus: FAIL plain lockstep needs one physics step per app update (sim PHYSICS_HZ / --physics-hz)",
                  flush=True)
            req("quit")
            return 2
        dt_tick = dt_phys
        B0 = bodies(obj_raw())
        kinds, masses = [b_["kind"] for b_ in B0], [b_.get("mass", a.mass) for b_ in B0]
        masses[0] = a.mass
        CONFIG_NAME = os.path.basename(os.path.dirname(os.path.abspath(a.out)))      # <root>/<run>/<config>/s<seed>
        RUN_NAME = os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(a.out))))
        if a.physics_check:
            return physics_check(req, send, kinds, masses, dt_tick)
        pool.submit(w_sg_init, cfg, kinds, masses, vars(a)).result()

        def sim_state():
            s_ = LS["s"]
            B = s_["bodies"]
            xs_, R_ = state()
            return SE.SimState(float(s_["t"]), np.array([b_["pos"] for b_ in B], float),
                               np.array([b_["quat_wxyz"] for b_ in B], float), np.array([b_["lin_vel"] for b_ in B], float),
                               np.array([b_["ang_vel"] for b_ in B], float), xs_[IPE].copy(), xs_[10:13].copy(),
                               hand_yaw=float(np.arctan2(R_[1, 0], R_[0, 0])), q=np.asarray(s_["q"], float))

        cfg_e = SE.EpisodeConfig(t_limit=a.timeout, K=a.sg_k, physics_dt=dt_tick, control_dt=dt_tick, table_z=a.table_z, z_push=z_push, start=tuple(a.start),
                                 retract_z=max(a.start[2], 0.10), yaw_air=a.yaw_air, max_speed_z=a.max_speed_z,
                                 max_rot_speed=a.max_rot_speed, ff_force=a.ff_force == "on", ff_max=a.ff_max,
                                 obs_pos_std=a.obs_pos_std, obs_yaw_std=a.obs_yaw_std, clutter_snapshot=bool(a.multi_static),
                                 ee_radius=a.ee_radius, seed=a.seed + 7919 * a.sg_rep, diag=bool(a.sg_diag),
                                 max_goals=a.declutter,
                                 first_contact=a.sg_first_contact, hand_yaw_rule=a.sg_hand_yaw)
        ra = None
        if a.sg_first_contact == "runner":
            import ci_mpc_planner as _cmp2
            cpe = _CP(**over["cp"])
            tool_ = a.sg_tool or os.path.join(os.path.dirname(_cmp2.__file__), "..", "config", "robot_tool_1040.yaml")
            ra = SP.RobotApproach(a.ee_radius, cpe.sample_clearance, cpe.ws_lo, cpe.ws_hi, table_z=a.table_z,
                                  start_head=a.sg_start_head, kinds=kinds, sample_parts=tuple(cpe.sample_parts),
                                  yaw=dict(urdf=a.urdf, pusher_offset=a.pusher_offset, tool=tool_)
                                  if a.sg_hand_yaw == "cost" else None)
        if a.sg_goals:
            gs = SP.FixedGoalSetter([[float(v_) for v_ in g_.split(",")] for g_ in a.sg_goals.split(";") if g_],
                                    margin=a.grasp_margin)
        else:
            gs = SP.PlanPushGoalSetter(margin=a.grasp_margin, region=tuple(dreg), select=a.declutter_select,
                                       tool_r=a.ee_radius, keep_free=a.keep_free, w_sep=a.w_sep, r_cap=a.sep_cap,
                                       table_z=a.table_z, max_pushes=a.declutter)
        ep = SE.Episode(cfg_e, kinds, scene_id=f"s{a.seed}", meta=dict(run=RUN_NAME, config=CONFIG_NAME))
        cpu_model = next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name")), "")
        hw = dict(cpu_model=cpu_model, node=platform.node())
        logs = {k_: [] for k_ in ("attempts", "cycles", "series")}
        log_fh = open(os.path.join(a.out, "log.jsonl"), "w")
        # rows on disk as they come (2026-12-10, user: long runs; the csv / parquet are written again complete at the end)
        live = {k_: open(os.path.join(a.out, f"{k_}.jsonl"), "w") for k_ in logs}

        def take_logs():
            for k_, v_ in ep.drain_logs().items():
                logs[k_] += v_
                for r_ in v_:
                    live[k_].write(json.dumps(r_, default=float) + "\n")
                if v_:
                    live[k_].flush()

        diag = dict(plan=None, t0=None, knots=[], pre_v=None, clock0=None, n=0) if a.sg_diag else None
        diag_reqs = []

        def diag_print_cycle(ss_):
            """the cycle that just ended (diagnostic): planned vs actual pusher at the executed knots (world frame: tip =
            flange + tool offset, z + table_z), clock split, goal error."""
            pl_, K_ = diag["plan"], a.sg_k
            att_ = ep.att
            tz = np.array([0.0, 0.0, a.table_z])
            lines = [f"[diag] cycle {diag['n']} done: mode {pl_.mode}"]
            for i_, (tk_, pk_) in enumerate(diag["knots"]):
                pp_ = pl_.p[i_] + tz
                lines.append(f"[diag]   knot {i_} t {tk_:.3f}: planned {np.round(pp_ * 1e3, 1).tolist()} actual "
                             f"{np.round((pk_ + tz) * 1e3, 1).tolist()} mm, err {1e3 * np.linalg.norm(pk_ - pl_.p[i_]):.1f} mm")
            c0 = diag["clock0"]
            lines.append(f"[diag]   clock +{att_['clock'] - c0[0]:.3f} s (pushing)")
            P_ = ss_.poses
            ep_, ey_ = ER_.pose_error(P_[att_['k']], att_['goal'], att_['sym'])
            lines.append(f"[diag]   goal error after: {1e3 * ep_:.1f} mm / {ey_:.3f} rad")
            print("\n".join(lines), flush=True)
        ep.reset(sim_state())
        t_start = LS["s"]["t"]
        # wall-time breakdown of the lockstep loop (12-12, speed check; cheap, always on): seconds per category
        tw = dict(state=0.0, episode=0.0, goal=0.0, approach=0.0, plan=0.0, send=0.0, step=0.0, logs=0.0)
        n_ticks, w_loop0 = 0, time.perf_counter()
        pc = time.perf_counter
        while not ep.done and LS["s"]["t"] - t_start < a.declutter_budget:
            w_ = pc()
            ss = sim_state()
            w2_ = pc()
            tw["state"] += w2_ - w_
            out = ep.step(ss)
            tw["episode"] += pc() - w2_
            while out.freeze:
                if out.goal_request is not None:
                    w_ = pc()
                    g_ = gs.next_goal(out.goal_request.state)
                    tw["goal"] += pc() - w_
                    log_fh.write(json.dumps(dict(t=ss.t, goal_request=out.goal_request.attempt_idx,
                                                 goal=None if g_ is None else [g_[0], g_[1].tolist()], why=gs.last_why),
                                            default=float) + "\n")
                    out = ep.set_goal(*(g_ if g_ is not None else (None,)))
                elif out.approach_request is not None:
                    w_ = pc()
                    st_, psi_, inf_ = ra.plan(out.approach_request)
                    tw["approach"] += pc() - w_
                    log_fh.write(json.dumps(dict(t=ss.t, approach=out.approach_request.attempt_id, start=st_.tolist(),
                                                 hand_yaw=psi_, info=inf_), default=float) + "\n")
                    out = ep.set_approach(st_, psi_, info=inf_)
                else:
                    rq = out.plan_request
                    if diag is not None and diag["plan"] is not None:
                        diag_print_cycle(ss)
                    w_ = pc()
                    plan = pool.submit(w_sg_plan, rq, diag is not None).result()
                    tw["plan"] += pc() - w_
                    snap_ = None
                    if diag is not None:
                        plan, snap_ = plan
                    plan.solve.update(hw, cpu_load1=os.getloadavg()[0])
                    log_fh.write(json.dumps(dict(t=ss.t, t_planner=rq.t_planner, attempt=rq.attempt_id, cycle=rq.cycle,
                                                 mode=plan.mode, wall_ms=plan.solve.get("wall_ms"),
                                                 knots=np.round(plan.p, 5).tolist()), default=float) + "\n")
                    out = ep.set_plan(plan)
                    if diag is not None:
                        att_ = ep.att
                        k_ = rq.target
                        P_ = rq.state.poses
                        gap_ = ER_.pusher_gap(kinds[k_], P_[k_], rq.state.pusher[:2], a.ee_radius)
                        K_ = a.sg_k
                        dK = 1e3 * np.linalg.norm(plan.p[K_] - plan.p[0])
                        dN = 1e3 * np.linalg.norm(plan.p[-1] - plan.p[0])
                        dO = (1e3 * np.linalg.norm(plan.pred_obj[K_][:2] - plan.pred_obj[0][:2])
                              if plan.pred_obj is not None else float("nan"))
                        cy_ = ep.cyc
                        print(f"[diag] cycle {rq.cycle} ({rq.attempt_id}) plan {plan.mode}: gap {1e3 * gap_:.1f} mm, pusher "
                              f"{np.round(1e3 * rq.state.pusher, 1).tolist()} mm (planner frame), obj "
                              f"{np.round(1e3 * P_[k_][:2], 1).tolist()} mm yaw {P_[k_][2]:.3f}; "
                              f"v_obj {cy_['v_obj']:.2f} v_pusher {cy_['v_pusher']:.2f} mm/s; "
                              f"planned pusher |dp| K={K_}: {dK:.1f} mm, horizon ({len(plan.p) - 1} int.): {dN:.1f} mm; "
                              f"planned obj K: {dO:.1f} mm; pusher v before the replan "
                              f"{'n/a' if diag['pre_v'] is None else round(1e3 * float(np.linalg.norm(diag['pre_v'])), 1)} mm/s",
                              flush=True)
                        diag.update(plan=plan, t0=ss.t, knots=[], n=rq.cycle,
                                    clock0=(att_["clock"], att_["t_push"]))
                        diag_reqs.append(dict(req=rq, pre_v=diag["pre_v"], plan=plan, state=snap_))
                        if len(diag_reqs) % 20 == 0:          # partial dump: offline replans while the run goes on
                            import pickle
                            pickle.dump(dict(planner_cfg=cfg, kinds=kinds, masses=masses, args=vars(a), K=a.sg_k,
                                             cycles=diag_reqs), open(os.path.join(a.out, "diag_requests.pkl"), "wb"))
            if diag is not None and diag["plan"] is not None and ep.phase == "exec":
                tau_ = ss.t - diag["t0"]
                i_ = len(diag["knots"])
                if i_ <= a.sg_k and tau_ >= float(diag["plan"].t_rel[i_]) - 1e-9:
                    diag["knots"].append((tau_, ss.pusher.copy()))
                if i_ == a.sg_k - 1:
                    diag["pre_v"] = ss.pusher_vel.copy()          # last executed interval: speed before the replan
            for e_ in out.events:
                if e_["event"] == "attempt_end":
                    gs.report(e_["target"], e_["goal"], e_["status"] == "success")
                    print(f"push_c3plus: {e_['attempt_id']} {e_['status']} at clock {e_['clock']:.1f} s", flush=True)
            w_ = pc()
            take_logs()
            tw["logs"] += pc() - w_
            if ep.done:
                break
            c_ = out.command
            tick_ff = c_.ff if np.any(c_.ff) else None
            w_ = pc()
            send(c_.p, c_.v, R_yaw(c_.yaw), c_.integral, tick_ff)
            w2_ = pc()
            req("step", n=1)
            tw["send"] += w2_ - w_
            tw["step"] += pc() - w2_
            n_ticks += 1
        w_loop = pc() - w_loop0
        print("push_c3plus: loop wall %.1f s, %d ticks (%.2f ms / tick): " % (w_loop, n_ticks, 1e3 * w_loop / max(n_ticks, 1))
              + ", ".join(f"{k_} {v_:.1f} s ({1e3 * v_ / max(n_ticks, 1):.2f} ms/tick)" for k_, v_ in tw.items()),
              flush=True)
        take_logs()
        for f_ in live.values():
            f_.close()
        log_fh.close()
        if diag_reqs:
            import pickle
            pickle.dump(dict(planner_cfg=cfg, kinds=kinds, masses=masses, args=vars(a), K=a.sg_k, cycles=diag_reqs),
                        open(os.path.join(a.out, "diag_requests.pkl"), "wb"))
        req("quit")
        # ---- outputs: flat csv (+ parquet when pandas / pyarrow are there), run config, summary.json (batch marker).
        # Hand labels (coal with qhull; not in this python) afterwards: scripts/h1/label_sg.py on attempts.csv.
        for name, rows in logs.items():
            cols = list(dict.fromkeys(k_ for r_ in rows for k_ in r_))
            with open(os.path.join(a.out, f"{name}.csv"), "w", newline="") as fh_:
                w_ = csv.DictWriter(fh_, fieldnames=cols)
                w_.writeheader()
                w_.writerows(rows)
            try:
                import pandas as pd
                pd.DataFrame(rows, columns=cols).to_parquet(os.path.join(a.out, f"{name}.parquet"))
            except Exception:  # noqa: BLE001
                pass
        run_cfg = dict(protocol="h1 s1-lockstep (plain lockstep, 2026-12-12)", episode=dict(cfg_e.__dict__), K=a.sg_k,
                       knot_dt=cfg_e.knot_dt, control_tick_s=dt_tick, physics_dt=dt_tick, physics_steps_per_tick=1,
                       planner="s1_planner.C3Planner: fst = 0, cp.use_predicted_x0 = False, t = sim t (no latency)",
                       goal_setter="s1_planner.PlanPushGoalSetter = declutter.plan_push (select %s) with its own 2-D "
                                   "footprint test, grasp margin %.3f m, region %s" % (a.declutter_select, a.grasp_margin, dreg),
                       hand_check="post hoc: scripts/h1/label_sg.py (grasp_check, coal; config/grasp_areas.yaml)",
                       obs="planner sees the target with seeded per-plan noise (pos std %.4f m, yaw std %.4f rad); "
                           "success / errors / labels on true poses" % (a.obs_pos_std, a.obs_yaw_std),
                       ack_resends=n_resend[0], kinds=kinds, masses=masses, config=CONFIG_NAME,
                       pusher_velocity="J(q) dq with computeJointJacobians (fix 2026-12-10)",
                       host=platform.node(), executor=os.environ.get("S1_EXECUTOR", ""),
                       openblas_coretype=os.environ.get("OPENBLAS_CORETYPE"), numpy_blas=_np_blas_info(),
                       run_env={k: os.environ.get(k) for k in ("OPENBLAS_CORETYPE", "OPENBLAS_NUM_THREADS",
                                                               "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
                       code_commit=os.environ.get("S1_CODE_COMMIT", ""), args=vars(a),
                       qp_solver=cfg["over"]["c3"].get("qp_solver", "osqp"),
                       final_zero_tol=float(cfg["over"]["c3"].get("final_zero_tol", 0.0)),
                       start_head=a.sg_start_head, gpu=_gpu_name(), cpu_model=_cpu_model(),
                       loop_wall_s=w_loop, loop_ticks=n_ticks, loop_wall_breakdown_s=tw,
                       load1_end=os.getloadavg()[0])
        json.dump(run_cfg, open(os.path.join(a.out, "run_config.json"), "w"), indent=1, default=str)
        att = logs["attempts"]
        cyc_ = logs["cycles"]

        def _fm(k, f):
            v_ = [c_.get(k) for c_ in cyc_ if c_.get(k) is not None and np.isfinite(c_.get(k))]
            return f(v_) if v_ else None
        final_margin = dict(                            # final-QP zero-test margin over every C3 solve of the run
            solves=int(sum(c_.get("solve.fm_n") or 0 for c_ in cyc_)),
            near_3x=int(sum(c_.get("solve.fm_near") or 0 for c_ in cyc_)),
            min_nonzero_frac=_fm("solve.fm_min_nonzero", min), max_sub_frac=_fm("solve.fm_max_sub", max),
            final_zero_tol=cfg["over"]["c3"].get("final_zero_tol", 0.0))
        json.dump(dict(args=vars(a), s1_lockstep=True, physics_dt=dt_tick, n_attempts=len(att), n_success=int(sum(r_["success"] for r_ in att)),
                       final_margin=final_margin,
                       results=[dict(goal=r_["attempt_idx"], success=r_["success"], time=r_["clock_end"],
                                     pos_err=r_["pos_err_final"] * 1e-3, ang_err=r_["yaw_err_final"]) for r_ in att]),
                  open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=float)
        print(f"SUMMARY isaac s1-lockstep: {sum(r_['success'] for r_ in att)}/{len(att)} goals reached, "
              f"{len(logs['cycles'])} cycles, ack resends {n_resend[0]}", flush=True)
        return 0

    # PUSH_FIXED_GAINS=<yaml with stiffness / damping lines> (2026-11-16): send fixed K / D in every command, as the real
    # runner does (push_c3plus_real.py --fixed-gains push_gains_Dhalf.yaml); unset = zeros = the controller's own K / D
    fixed_K, fixed_D = [0.0] * 6, [0.0] * 6
    if os.environ.get("PUSH_FIXED_GAINS"):
        for ln in open(os.environ["PUSH_FIXED_GAINS"]):
            t_ = ln.split("#")[0].strip()
            if t_.startswith("stiffness:"):
                fixed_K = [float(v_) for v_ in json.loads(t_.split(":", 1)[1])]
            elif t_.startswith("damping:"):
                fixed_D = [float(v_) for v_ in json.loads(t_.split(":", 1)[1])]
        assert any(fixed_K) and any(fixed_D), "PUSH_FIXED_GAINS: stiffness / damping not found"
        print(f"push_c3plus: fixed gains K {fixed_K} D {fixed_D}", flush=True)

    def publish(p_centre, v, R_des, integral, ff=None, tag=""):
        m = MpcCommand()
        m.header.stamp = node.get_clock().now().to_msg()
        m.header.frame_id = tag                       # --s1-lockstep: echoed on mpc_command_ack
        tcp = p_centre + [0, 0, a.table_z] - R_des[:, 2] * a.pusher_offset
        m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(c) for c in tcp)
        qx, qy, qz, qw = mat_to_quat(R_des)
        m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = qx, qy, qz, qw
        m.twist.linear.x, m.twist.linear.y, m.twist.linear.z = (float(c) for c in v)
        m.stiffness = list(fixed_K)
        m.damping = list(fixed_D)
        m.integral_enabled = bool(integral)
        if ff is not None:
            m.wrench.force.x, m.wrench.force.y, m.wrench.force.z = (float(c) for c in ff)
        pub.publish(m)

    # ---- bring-up as scripts/check_impedance_tracking.py: Controller Manager -> joint_state_broadcaster ->
    # Isaac's home_done -> cartesian_impedance_controller (Isaac boots ~1.5 min)
    import subprocess

    from controller_manager_msgs.srv import ListControllers

    def ctrl_state(name, timeout=30.0):
        """state of controller `name` from /controller_manager/list_controllers ("active", "inactive", "unconfigured",
        ...), or None if not loaded / no answer."""
        if not cli.wait_for_service(timeout_sec=timeout):
            return None
        fut_ = cli.call_async(ListControllers.Request())
        t_ = time.time()
        while not fut_.done() and time.time() - t_ < timeout:
            rclpy.spin_once(node, timeout_sec=0.05)
        if not fut_.done() or fut_.result() is None:
            return None
        return next((c_.state for c_ in fut_.result().controller if c_.name == name), None)

    def ros2_control(name, tries=5):
        """load + activate, idempotent. The CLI gives up after 10 s per service call, but on a loaded 6-CPU node the
        controller manager often finishes the load anyway; a blind retry then fails with "already loaded" (h1_tune 12-10:
        6 of 760 runs). So every try first asks the controller manager what state the controller is in."""
        for k in range(tries):
            st = ctrl_state(name)
            if st == "active":
                print(f"push_c3plus: {name} active (try {k + 1})", flush=True)
                return True
            if st is None:
                cmd_ = ["ros2", "control", "load_controller", "--set-state", "active", name]
            elif st == "unconfigured":
                cmd_ = ["ros2", "control", "set_controller_state", name, "inactive"]
            else:
                cmd_ = ["ros2", "control", "set_controller_state", name, "active"]
            r = subprocess.run(cmd_, capture_output=True, text=True, timeout=120)
            out = (r.stdout + r.stderr).strip()
            print(f"push_c3plus: {' '.join(cmd_[2:4])} {name} (try {k + 1}, was {st}): {out[-160:]}", flush=True)
            t_ = time.time()
            while time.time() - t_ < 3.0:
                rclpy.spin_once(node, timeout_sec=0.1)
        st = ctrl_state(name)
        print(f"push_c3plus: {name} final state {st}", flush=True)
        return st == "active"

    # a ros2 CLI daemon left on this ROS_DOMAIN_ID by an earlier (killed / finished) run holds a stale graph; the 3
    # failed loads on 2026-11-13 all ran on domains with such a daemon. Restart it for this run.
    subprocess.run(["ros2", "daemon", "stop"], capture_output=True, text=True, timeout=30)
    cli = node.create_client(ListControllers, "/controller_manager/list_controllers")
    if not cli.wait_for_service(timeout_sec=600) or not ros2_control("joint_state_broadcaster"):
        print("push_c3plus: FAIL controller manager / joint_state_broadcaster", flush=True)
        return 2
    t_wall0 = time.time()
    while not os.path.exists(os.path.join(a.sync_dir, "home_done")) and time.time() - t_wall0 < 300:
        rclpy.spin_once(node, timeout_sec=0.05)
    for _ in range(40):
        rclpy.spin_once(node, timeout_sec=0.05)
    if not ros2_control("cartesian_impedance_controller"):
        return 2
    t_wall0 = time.time()
    x = None
    while x is None and time.time() - t_wall0 < 60:
        rclpy.spin_once(node, timeout_sec=0.05)
        x, R0 = state()
    if x is None:
        print("push_c3plus: no joint state / object.json (PUSH_PUSHER=fingers?)", flush=True)
        return 2
    if a.s1_lockstep:
        rc = s1_lockstep()
        # sg_smoke3 (12-10): the stop-and-go path returned before this teardown and every finished run hung until the
        # job time limit (the planner's nested eval pool never exits)
        _kill_pool_tree(pool)
        return rc
    if a.declutter:
        a.reset_per_goal = False             # declutter chains pushes on the current scene (batch COMMON sets it)
        plan0 = declutter_plan()
        if plan0 is None:
            json.dump(dict(args=vars(a), results=[], declutter=dict(pushes=[], states=dc["states"])),
                      open(os.path.join(a.out, "summary.json"), "w"), indent=1)
            print("SUMMARY isaac declutter: nothing to push", flush=True)
            return 0
        TARGET[0] = plan0.pin
        goals[:] = [(np.array(plan0.target[:2]), float(plan0.target[2]))]
        dc["log"].append(dict(pin=plan0.pin, target=plan0.target.tolist()))
        x, R0 = state()
    psi0 = float(np.arctan2(R0[1, 0], R0[0, 0]))
    psi = face_yaw(x[IPO][:2], yaw_of(x[IQ]), np.array(a.start[:2]), psi0)
    print(f"push_c3plus: start yaw {np.degrees(psi0):.1f} deg -> {np.degrees(psi):.1f} deg; box at "
          f"{np.round(x[IPO], 3).tolist()}, yaw {np.degrees(yaw_of(x[IQ])):.1f} deg", flush=True)

    # ---- moves: min-jerk position + slerp orientation (integral on), then 1 s settle
    def quat_to_R(qd):
        xq, yq, zq, wq = qd
        return np.array([[1 - 2 * (yq * yq + zq * zq), 2 * (xq * yq - zq * wq), 2 * (xq * zq + yq * wq)],
                         [2 * (xq * yq + zq * wq), 1 - 2 * (xq * xq + zq * zq), 2 * (yq * zq - xq * wq)],
                         [2 * (xq * zq - yq * wq), 2 * (yq * zq + xq * wq), 1 - 2 * (xq * xq + yq * yq)]])

    def move_to(p1, R1, T, settle=1.0):
        xs, Rs = state()
        p0, q_0, q_1 = xs[IPE].copy(), mat_to_quat(Rs), mat_to_quat(R1)
        t0 = now()
        while now() - t0 < T + settle:
            rclpy.spin_once(node, timeout_sec=0.002)
            s_ = min(1.0, (now() - t0) / T)
            h = 10 * s_ ** 3 - 15 * s_ ** 4 + 6 * s_ ** 5
            publish(p0 + (np.asarray(p1) - p0) * h, np.zeros(3), quat_to_R(slerp(q_0, q_1, h)), True)
        return state()[0]

    obj0_xy, obj0_yaw = x[IPO][:2].copy(), float(yaw_of(x[IQ]))   # --reset-per-goal puts the box back here
    procs = []
    if a.obs_source == "perception":
        procs = start_perception(a.perception_config, a.out, a.seed, a.table_z, a.table_xy)
        p0 = spec.parts[0]
        sym = (np.pi / 2 if abs(p0.size[0] - p0.size[1]) < 1e-6 else np.pi) if len(spec.parts) == 1 and p0.kind == "box" \
            else 2 * np.pi
        if os.environ.get("PERC_ARROW") == "1":    # arrow on the top face: the yaw is observable over 360 deg
            sym = 2 * np.pi
        obs = PerceptionSource(node, obj0_xy, a.table_z + p0.size[2], obj0_yaw, sym, clock=now)
        if not obs.wait(node, rclpy):
            print("push_c3plus: FAIL: no perception track within 90 s (see perception.log)", flush=True)
            for pr in procs:
                pr.terminate()
            return 3
        print(f"push_c3plus: perception track up: {obs.update()[0][:2].round(4).tolist()} (truth "
              f"{obj0_xy.round(4).tolist()})", flush=True)
    x = move_to(a.start, R_yaw(psi), 4.0)
    print(f"push_c3plus: at start, pusher {np.round(x[IPE], 4).tolist()} (target {a.start})", flush=True)

    def reset_episode():
        """--reset-per-goal: pusher up, box back to its start pose (sim teleport), pusher to the start pose."""
        nonlocal psi
        xs, _ = state()
        # transit height >= 0.10 (a low --start, e.g. the real runner's z_push + 0.01, would otherwise sweep sideways
        # through the box's reset pose); with the default start z 0.10 this is unchanged
        z_tr = max(a.start[2], 0.10)
        move_to(np.r_[xs[IPE][:2], z_tr], R_yaw(psi), 1.5, settle=0.3)
        ack = os.path.join(a.sync_dir, "reset_ack")
        if os.path.exists(ack):
            os.remove(ack)
        tmp = os.path.join(a.sync_dir, "reset_box.json.tmp")
        json.dump(dict(xy=obj0_xy.tolist(), yaw=obj0_yaw), open(tmp, "w"))
        os.replace(tmp, os.path.join(a.sync_dir, "reset_box.json"))
        t0w = time.time()
        while not os.path.exists(ack) and time.time() - t0w < 30:
            rclpy.spin_once(node, timeout_sec=0.01)
            xs, _ = state()
            publish(np.r_[xs[IPE][:2], z_tr], np.zeros(3), R_yaw(psi), True)
        psi = face_yaw(obj0_xy, obj0_yaw, np.array(a.start[:2]), psi0)
        if a.start[2] < z_tr:                    # over the start xy first, then straight down
            move_to(np.r_[a.start[:2], z_tr], R_yaw(psi), 2.0, settle=0.2)
        xs = move_to(a.start, R_yaw(psi), 3.0 if a.start[2] >= z_tr else 1.5)
        err = float(np.linalg.norm(xs[IPE] - np.asarray(a.start)))
        if err > a.reset_tol:
            # arm stuck (2026-11-07: 8 runs ended a goal at r ~0.75 and the reset slid along r ~0.75 instead of coming
            # back): log the joints, then joint-space re-home in the sim (<sync>/home_robot -> set_home_pose)
            q_now = [js[n][0] for n in ARM]
            print(f"push_c3plus: RESET STUCK before goal {gi}: pusher {np.round(xs[IPE], 3).tolist()} err "
                  f"{err * 1e3:.0f} mm, q {np.round(q_now, 3).tolist()}", flush=True)
            hack = os.path.join(a.sync_dir, "home_robot_ack")
            if os.path.exists(hack):
                os.remove(hack)
            open(os.path.join(a.sync_dir, "home_robot"), "w").close()
            t0w = time.time()
            while not os.path.exists(hack) and time.time() - t0w < 30:
                rclpy.spin_once(node, timeout_sec=0.01)
                xh, _ = state()
                publish(xh[IPE], np.zeros(3), R_yaw(psi), True)
            for _ in range(20):
                rclpy.spin_once(node, timeout_sec=0.01)
                xh, _ = state()
                publish(xh[IPE], np.zeros(3), R_yaw(psi), True)
            psi = face_yaw(obj0_xy, obj0_yaw, np.array(a.start[:2]), psi0)
            xs = move_to(a.start, R_yaw(psi), 3.0)
            err2 = float(np.linalg.norm(xs[IPE] - np.asarray(a.start)))
            print(f"push_c3plus: re-homed, pusher err {err2 * 1e3:.0f} mm", flush=True)
            reset_events.append(dict(goal=gi, err=err, q=q_now, ack=os.path.exists(hack), err_after=err2))

    # ---- C3+ loop
    log_fh = open(os.path.join(a.out, "log.jsonl"), "w")
    tj = {k: [] for k in ("t", "goal", "t_goal", "obj", "yaw", "ee", "pd", "mode", "pos_err", "ang_err", "psi", "q",
                          "clutter", "obs_obj", "obs_yaw", "obs_v", "ff")}
    results = []
    reset_events = []
    gi = 0
    pool.submit(w_reset_goal, *goals[0]).result()
    send_progress()
    t_goal0 = now()
    h1_start(t_goal0)
    ffa_kw = {k: float(v) for k, v in (kv.split("=", 1) for kv in a.ffa)}
    assert set(ffa_kw) <= {"up", "tau", "v_lo", "v_hi", "gap", "win", "win_fast", "normal_dir"}, f"--ffa: {set(ffa_kw)}"
    ffa = ForceAdapt(kmax=a.ff_max, **ffa_kw) if a.ff_adapt == "on" else None
    ffs = dict(ee=(None, None), err_min=float("inf"), n_gated=0)
    clutter0 = clutter_poses()
    if clutter0 is not None:
        print(f"push_c3plus: {len(clutter0)} clutter bodies at {np.round(clutter0, 3).tolist()}", flush=True)
    fut, fut_t, last_solve = None, None, None
    cmd = dict(mode="hold", t=np.array([now()]), p=x[IPE][None].copy(), f=np.zeros((1, 3)))
    psi_pending = None
    sp_z = [None]                        # --max-speed-z state
    psi_cmd = [None]                     # --max-rot-speed state (commanded hand yaw)
    held, n_retreat = False, 0           # --retreat-z state
    next_solve, next_pub, next_tj = now(), now(), now()
    while gi < len(goals):
        rclpy.spin_once(node, timeout_sec=0.001)
        t = now()
        if a.retreat_z > 0 and a.obs_source == "perception":
            if obs.sel is None:              # after a reset: select the box track first (else age = inf -> retreat)
                obs.update()
            age = obs.age()                  # sim time since the selected track's last measurement
            stale = obs.stale(a.perc_hold, a.cam_stale)
            if stale and not held:
                held = True
                n_retreat += 1
                xs, _ = state()
                if xs is not None:
                    p0_ = xs[IPE].copy()
                    bxy = obs.last[0][:2] if obs.last is not None else xs[IPO][:2]
                    u_r = bxy / max(np.linalg.norm(bxy), 1e-6)
                    p1_ = np.r_[p0_[:2], max(p0_[2], a.retreat_z)]
                    p2_ = np.r_[bxy - 0.12 * u_r, p1_[2]]
                    vz_ = 0.8 * (a.max_speed_z if a.max_speed_z > 0 else 0.05)
                    t1_ = t + max(0.2, (p1_[2] - p0_[2]) / vz_)
                    t2_ = t1_ + max(0.2, float(np.linalg.norm(p2_[:2] - p1_[:2])) / 0.08)
                    cmd = dict(mode="hold", t=np.array([t, t1_, t2_]), p=np.stack([p0_, p1_, p2_]), f=np.zeros((3, 3)))
            elif not stale and held:
                held = False
                next_solve = t
        h1_end = None
        if H1 and h1["att"] is not None and t >= h1["next"]:
            h1["next"] = t + 1.0 / 60.0              # object.json is written at ~30 Hz: every new sample is judged
            try:
                P_h, _ = all_poses()
                x_h, _ = state()
            except (TypeError, KeyError):
                P_h, x_h = None, None
            if P_h is not None and x_h is not None:
                h1_end = h1["att"].update(t - t_goal0, P_h, ee_xy=x_h[IPE][:2], ee_low=bool(x_h[IPE][2] < z_push + 0.003),
                                          mode=cmd["mode"])
        if h1_end is not None or (fut is not None and fut.done() and t - fut_t >= a.min_plan_latency):
            if h1_end is not None:               # the attempt is over NOW (true pose / 90 s); a pending solve is dropped
                _, ep_h, ey_h = h1["att"].last
                r = dict(at_goal=h1_end == "success", pos_err=ep_h, ang_err=ey_h, mode="hold")
            else:
                r = fut.result()
                last_solve = t - fut_t
            fut = None
            pstat = None
            if r.get("ee_gap") is not None:
                ffs["ee"] = (r["ee_gap"], r.get("ee_normal"))
            if a.declutter and (a.stop_graspable or a.neighbour_guard > 0) and dc["log"]:
                P_, _ = all_poses()
                k_ = TARGET[0]
                pstat, pgap = DC.push_status(P_[k_], [q_ for j_, q_ in enumerate(P_) if j_ != k_], dgrip,
                                             start_gap=dc.get("gap0"), stop_buffer=a.stop_buffer,
                                             guard=a.neighbour_guard if a.neighbour_guard > 0 else -1.0,
                                             need=[j_ if j_ < k_ else j_ - 1 for j_ in dc.get("need_idx", [])])
                if pstat == "graspable" and not a.stop_graspable:
                    pstat = None
                if pstat is not None:
                    dc["log"][-1]["stop"] = dict(reason=pstat, gap_mm=float(1e3 * pgap))
                    print(f"push_c3plus: STOP push ({pstat}, gap {pgap * 1e3:.1f} mm) after {t - t_goal0:.1f} s sim",
                          flush=True)
            if a.away_stop > 0 and pstat is None and not r["at_goal"]:
                ffs["err_min"] = min(ffs["err_min"], float(r["pos_err"]))
                if r["pos_err"] > ffs["err_min"] + a.away_stop:
                    pstat = "away"
                    if a.declutter and dc["log"]:
                        dc["log"][-1]["stop"] = dict(reason="away", gap_mm=None)
                    print(f"push_c3plus: STOP push (away: {r['pos_err'] * 1e3:.0f} mm, best {ffs['err_min'] * 1e3:.0f} mm) "
                          f"after {t - t_goal0:.1f} s sim", flush=True)
            if h1_end is not None or (not H1 and (r["at_goal"] or pstat is not None or t - t_goal0 > a.timeout)):
                ok = bool(r["at_goal"]) or pstat == "graspable"
                res = dict(goal=gi, success=ok, time=t - t_goal0, pos_err=r["pos_err"], ang_err=r["ang_err"],
                           stop=pstat)
                if H1:                           # stop pushing, retract straight up, let the scene settle, then log
                    xs_r, Rs_r = state()
                    move_to(np.r_[xs_r[IPE][:2], max(a.start[2], 0.10)], Rs_r, 1.5, settle=1.0)
                    psi = float(np.arctan2(Rs_r[1, 0], Rs_r[0, 0]))
                    psi_pending, held = None, False
                    psi_cmd[0] = None
                    xs_r, _ = state()
                    cmd = dict(mode="hold", t=np.array([now()]), p=xs_r[IPE][None].copy(), f=np.zeros((1, 3)))
                    row_h = h1_finish(all_poses()[0])
                    res.update(attempt_id=row_h["attempt_id"], final_pos_err_mm=row_h["final_pos_err_mm"],
                               final_yaw_err_rad=row_h["final_yaw_err_rad"], planner_graspable=row_h["planner_graspable"])
                    t = now()
                cd = clutter_disp(clutter0)
                if cd is not None:
                    res["clutter"] = cd
                results.append(res)
                ctxt = "" if cd is None else ", clutter moved " + " ".join(f"{c['d'] * 1e3:.0f}" for c in cd) + " mm"
                print(f"push_c3plus: goal {gi} {'reached' if ok else 'TIMEOUT'} in {t - t_goal0:.1f} s sim, "
                      f"err {r['pos_err'] * 1e3:.1f} mm / {r['ang_err']:.3f} rad{ctxt}", flush=True)
                gi += 1
                if a.declutter:
                    dc["log"][-1].update(success=ok, time=t - t_goal0, pos_err=r["pos_err"], ang_err=r["ang_err"])
                    dc["t0"] = dc["t0"] if dc["t0"] is not None else t_goal0
                    if len(dc["log"]) < a.declutter and t - dc["t0"] < a.declutter_budget:
                        nxt = declutter_plan()
                        if nxt is not None:
                            TARGET[0] = nxt.pin
                            goals.append((np.array(nxt.target[:2]), float(nxt.target[2])))
                            dc["log"].append(dict(pin=nxt.pin, target=nxt.target.tolist()))
                            obs.reset()
                    else:
                        declutter_plan()             # final state for the record
                        dc["states"][-1]["stop"] = "push / time limit"
                if gi >= len(goals):
                    break
                if a.reset_per_goal:
                    reset_episode()
                    if a.obs_source == "perception":
                        obs.reset(now(), obj0_xy, obj0_yaw)
                        if not obs.wait(node, rclpy, 15.0):
                            print("push_c3plus: no fresh perception track after the reset", flush=True)
                    else:
                        obs.reset()
                    psi_pending = None
                    psi_cmd[0] = None            # move_to set the hand yaw directly
                    held = False
                    xs, _ = state()
                    cmd = dict(mode="hold", t=np.array([now()]), p=xs[IPE][None].copy(), f=np.zeros((1, 3)))
                pool.submit(w_reset_goal, *goals[gi]).result()
                send_progress()
                t_goal0, last_solve = now(), None
                h1_start(t_goal0)
                if ffa is not None:
                    ffa.reset()
                ffs["err_min"] = float("inf")
                # declutter: the clutter list is re-ordered when the target pin changes -> new reference per push
                clutter0 = clutter_poses() if (a.reset_per_goal or a.declutter) else clutter0
                next_solve = now()
            elif held:
                pass                             # retreating: keep the retreat plan, drop this solve
            else:
                if a.conv_gate == "on" and r.get("mode") == "c3" and r.get("viol") and float(r["viol"][-1]) > a.viol_gate:
                    ffs["n_gated"] += 1
                    xg_, _ = state()
                    cmd = dict(mode="hold", t=np.array([t]), p=(xg_[IPE] if xg_ is not None else cmd["p"][-1])[None].copy(),
                               f=np.zeros((1, 3)))
                else:
                    cmd = r
                if r["mode"] == "repos" and r["repos_target"] is not None:
                    xs, _ = state()
                    psi_new = face_yaw(xs[IPO][:2], yaw_of(xs[IQ]), r["repos_target"][:2], psi0)
                    if a.yaw_q7_guard > 0 and "fr3_joint7" in js:
                        cands = [psi_new, psi_new + np.pi]          # the two equivalent faces (block symmetric under 180)
                        ok_ = yaw_q7_ok(cands, psi if psi_cmd[0] is None else psi_cmd[0], float(js["fr3_joint7"][0]),
                                        a.yaw_q7_guard)
                        psi_new = min(ok_, key=lambda c_: abs(wrap(c_ - psi0))) if ok_ else psi
                    if abs(wrap(psi_new - psi)) > np.radians(2):
                        psi_pending = psi_new
                log_fh.write(json.dumps(dict(t=fut_t, goal=gi, mode=r["mode"], pos_err=r["pos_err"],
                                             ang_err=r["ang_err"], wall_ms=r["wall_ms"], solve_sim=last_solve,
                                             crossed=r["crossed"], reason=r["reason"], curr=r["curr"], best=r["best"],
                                             psi=psi, dec_contact=r["dec_contact"], dec_k0=r["dec_k0"],
                                             viol=r["viol"], lam_ee0=r["lam_ee0"], route_left=r.get("route_left"),
                                             n_route=r.get("n_route"), sw=r.get("sw"), ref=r.get("ref"),
                                             hz=_hz(r), ehz=_ehz(r), **_art_fields(r, goals[gi][0]))) + "\n")
                log_fh.flush()       # a job killed at its time limit kept 0 bytes (PASM1R smoke 2026-12-01)
        # a held (stale-track) run must still reach its goal timeout: the timeout is evaluated on a solve result, and
        # with no solves while held a run hung until the batch job limit (ovn_b1 ON/s0, src-eb 2026-11-16)
        if fut is None and t >= next_solve and (not held or t - t_goal0 > a.timeout):
            xs, _ = state()
            xo, _ = state(observed=True)
            if xs is not None:
                fut, fut_t = pool.submit(w_cycle, xo, t, last_solve, xs if obs.active else None, clutter_for_plan()), t
                next_solve = t + a.period
        if t >= next_pub:
            p, v = interp(cmd, t)
            if a.max_speed_z > 0:            # real-runner mirror: rate-limit the set-point height
                zl = sp_z[0] if sp_z[0] is not None else p[2]
                dz = float(np.clip(p[2] - zl, -a.max_speed_z / a.cmd_rate, a.max_speed_z / a.cmd_rate))
                p = np.array([p[0], p[1], zl + dz])
                v = np.array([v[0], v[1], float(np.clip(v[2], -a.max_speed_z, a.max_speed_z))])
                sp_z[0] = p[2]
            xs, _ = state()
            if psi_pending is not None and xs is not None and xs[IPE][2] > z_push + a.yaw_air:
                psi, psi_pending = psi_pending, None
            psi_out = psi
            if a.max_rot_speed > 0:          # real-runner mirror: rate-limit the hand yaw (shortest way)
                pc_ = psi if psi_cmd[0] is None else psi_cmd[0]
                psi_out = pc_ + float(np.clip(wrap(psi - pc_), -a.max_rot_speed / a.cmd_rate, a.max_rot_speed / a.cmd_rate))
                psi_cmd[0] = psi_out
            ff = None
            if ffa is not None:
                if cmd["mode"] == "repos":
                    ffa.reset()
                act_ = cmd["mode"] == "c3" and xs is not None and xs[IPE][2] < z_push + 0.003
                if xs is not None:
                    ffa.update(t, act_, ffs["ee"][0], xs[IPO][:2], goals[gi][0])
                if act_:
                    fpl = np.zeros(2)
                    if cmd.get("f") is not None and len(cmd["f"]):
                        i_f = int(np.clip(np.searchsorted(cmd["t"], t, side="right") - 1, 0, len(cmd["f"]) - 1))
                        fpl = np.asarray(cmd["f"][i_f], float)[:2]
                    ff = ffa.force(fpl, ffs["ee"][1])
                    nf = float(np.linalg.norm(ff))
                    ff = ff * min(1.0, a.ff_max / nf) if nf > 1e-9 else ff
            elif a.ff_force == "on" and cmd["mode"] == "c3" and xs is not None and xs[IPE][2] < z_push + 0.003 \
                    and cmd.get("f") is not None and len(cmd["f"]):
                i_f = int(np.clip(np.searchsorted(cmd["t"], t, side="right") - 1, 0, len(cmd["f"]) - 1))
                fxy = np.asarray(cmd["f"][i_f], float)[:2]
                nf = float(np.linalg.norm(fxy))
                ff = np.r_[fxy * (min(1.0, a.ff_max / nf) if nf > 1e-9 else 0.0), 0.0]
            publish(p, v, R_yaw(psi_out), cmd["mode"] == "hold", ff=ff)
            next_pub = max(next_pub + 1.0 / a.cmd_rate, t)
            if t >= next_tj and xs is not None:
                g, gyaw = goals[gi]
                for k, val in (("t", t), ("goal", gi), ("t_goal", t - t_goal0), ("obj", xs[IPO].copy()),
                               ("yaw", float(yaw_of(xs[IQ]))), ("ee", xs[IPE].copy()), ("pd", np.array(p)),
                               ("mode", {"c3": 0, "repos": 1}.get(cmd["mode"], -1)),
                               ("pos_err", float(np.linalg.norm(xs[IPO][:2] - g))),
                               ("ang_err", float(abs(wrap(yaw_of(xs[IQ]) - gyaw)))), ("psi", psi),
                               ("q", np.array([js[n][0] for n in ARM])),
                               ("ff", np.zeros(3) if ff is None else np.asarray(ff, float))):
                    tj[k].append(val)
                cp_ = clutter_poses()
                tj["clutter"].append(cp_ if cp_ is not None else np.zeros((0, 3)))
                po = (getattr(obs, "last", None) if a.obs_source == "perception" else
                      (obs.meas[1], obs.meas[3], obs.v, obs.w) if obs.active and obs.meas is not None else None)
                if obs.active:                     # what the planner saw (3a / 3b); NaN rows keep it aligned with t
                    tj["obs_obj"].append(np.array(po[0]) if po is not None else np.full(3, np.nan))
                    tj["obs_yaw"].append(float(2 * np.arctan2(po[1][3], po[1][0])) if po is not None else np.nan)
                    tj["obs_v"].append(np.array(po[2]) if po is not None else np.full(3, np.nan))
                next_tj = t + a.traj_dt
    log_fh.close()
    np.savez(os.path.join(a.out, "traj.npz"), **{k: np.array(v) for k, v in tj.items()})
    n_ok = sum(r["success"] for r in results)
    times = [r["time"] for r in results if r["success"]]
    dsum = None
    if a.declutter:
        fin = dc["states"][-1]
        P0, Pf = np.array(dc["states"][0]["poses"]), np.array(fin["poses"])
        dsum = dict(pushes=dc["log"], states=dc["states"], n_pushes=len(dc["log"]), final_graspable=fin["n_graspable"],
                    n=fin["n"], start_graspable=dc["states"][0]["n_graspable"], stop=fin.get("stop"),
                    all_graspable=fin["n_graspable"] == fin["n"],
                    sim_time=float(sum(e.get("time", 0.0) for e in dc["log"])),
                    off_table=int(sum(z_ - a.table_z < -0.01 for z_ in fin["z"])),
                    moved_mm=(1e3 * np.linalg.norm(Pf[:, :2] - P0[:, :2], axis=1)).round(1).tolist())
        print(f"SUMMARY isaac declutter: {dsum['start_graspable']} -> {dsum['final_graspable']}/{dsum['n']} graspable in "
              f"{dsum['n_pushes']} pushes ({sum(bool(e.get('success')) for e in dc['log'])} reached), "
              f"{dsum['sim_time']:.0f} s sim, stop: {dsum['stop']}, off table {dsum['off_table']}", flush=True)
    json.dump(dict(args=vars(a), results=results, reset_events=reset_events, n_retreat=n_retreat,
                   perception=obs.stats if a.obs_source == "perception" else None, declutter=dsum,
                   **({"protocol": dict(name="h1", pos_tol=ER.POS_TOL, yaw_tol=ER.YAW_TOL, t_limit=ER.T_LIMIT),
                       "attempts": h1["rows"]} if H1 else {}), **_art_summary()),
              open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=float)
    for pr in procs:
        pr.terminate()
    print(f"SUMMARY isaac c3plus box: {n_ok}/{len(results)} goals, mean time "
          f"{np.mean(times) if times else float('nan'):.1f} s sim, wall {time.time() - t_wall0:.0f} s -> {a.out}",
          flush=True)
    # hold where we are
    x, _ = state()
    for _ in range(50):
        rclpy.spin_once(node, timeout_sec=0.002)
        publish(x[IPE] + [0, 0, 0.05], np.zeros(3), R_yaw(psi), True)
    _kill_pool_tree(pool)
    return 0


if __name__ == "__main__":
    sys.exit(main())
