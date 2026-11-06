#!/usr/bin/env python3
"""FR3 + Push Anything sampling C3+ in MuJoCo.

    ~/venvs/mjc3/bin/python run.py --object T --goals 3 --viewer
    MUJOCO_GL=egl ~/venvs/mjc3/bin/python run.py --object box --goals 5 --video runs/box.mp4

Lockstep: the simulation pauses while the controller solves (zero solve latency); --latency applies a fixed delay.
The controller replans every --period s of sim time (Push Anything ran ~14 Hz -> 0.07 s); the OSC runs every
physics step (1 kHz). Goals: random (x, y, yaw) in the Push Anything goal region unless --goal is given; success =
2 cm / 0.1 rad (their "tight" tolerance), timeout per goal --timeout.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import mujoco
import numpy as np

from c3plus import C3Options
from controller import ControllerParams, SamplingC3, wrap
from lcs import IPO, IQ, NX, ObjectGeometry, PlannerParams, yaw_of
from osc import OSC, DairOSC, ImpedanceController, ImpedanceParams, OSCGains, ik
from scene import Fr3Ids, SceneConfig, build_model, make_object
from viz import draw_plan, status_text

HERE = os.path.dirname(os.path.abspath(__file__))


def lcs_state(m, d, ids, osc):
    x = np.zeros(NX)
    p, v, _ = osc.ee_state(d)
    x[0:3] = p
    qo = d.qpos[ids.obj_q:ids.obj_q + 7]
    x[3:7] = qo[3:7]
    x[7:10] = qo[0:3]
    x[10:13] = v
    R = d.xmat[ids.obj_body].reshape(3, 3)
    x[13:16] = R @ d.qvel[ids.obj_v + 3:ids.obj_v + 6]     # free-joint angular velocity is body-frame
    x[16:19] = d.qvel[ids.obj_v:ids.obj_v + 3]
    return x


def interp(cmd, t):
    tk = cmd.t
    if t <= tk[0]:
        return cmd.p[0], np.zeros(3), cmd.f[0]
    if t >= tk[-1]:
        return cmd.p[-1], np.zeros(3), cmd.f[-1]
    i = int(np.searchsorted(tk, t, side="right") - 1)
    a = (t - tk[i]) / (tk[i + 1] - tk[i])
    p = (1 - a) * cmd.p[i] + a * cmd.p[i + 1]
    v = (cmd.p[i + 1] - cmd.p[i]) / (tk[i + 1] - tk[i])
    return p, v, (1 - a) * cmd.f[i] + a * cmd.f[i + 1]      # FirstOrderHold for position and force


def plan_stats(inf, ctrl):
    """Per-replan solver / plan statistics of the plan at the current pusher location (the one executed in C3
    mode): candidate QP failures, ADMM consensus violation per round, complementarity residual, planned object
    step over the first knot (compare with the real step to measure plan realism), planned contact forces."""
    costs = np.asarray(inf.get("costs", []), float)
    pl = inf.get("plan") or {}
    out = dict(n_cand=int(len(costs)), n_fail=int(np.sum(~np.isfinite(costs))), plan_ok=bool(pl.get("ok", False)))
    viol = pl.get("viol") or []
    out["viol"] = [float(v) for v in viol]
    if "X" in pl:
        X, U, Lam = pl["X"], pl["U"], pl["Lam"]
        out.update(comp=float(pl.get("comp", np.nan)),
                   plan_dobj=(X[1, 7:9] - X[0, 7:9]).tolist(),                # planned object xy step, one knot
                   plan_dobj_N=(X[-1, 7:9] - X[0, 7:9]).tolist(),             # over the horizon
                   plan_dee=(X[1, 0:2] - X[0, 0:2]).tolist(),
                   u0=U[0].tolist(),
                   lam_ee=float(Lam[0, 0:4].sum()),                           # pusher-object cone-edge sum, knot 0
                   lam_table=float(Lam[0, 4:].sum()),                         # object-table cone-edge sum, knot 0
                   dt_plan=float(ctrl.pp.dt))
    return out


def random_goal(rng, obj_xy):
    for _ in range(1000):
        g = np.array([rng.uniform(0.40, 0.62), rng.uniform(-0.25, 0.25)])
        if 0.15 <= np.linalg.norm(g - obj_xy) <= 0.30:
            return g, rng.uniform(-np.pi, np.pi)
    return np.array([0.5, 0.0]), 0.0


# dairlib examples/sampling_c3/push_t/parameters (push_anything_dev), heights shifted +0.029 to our table at z 0
PUSHT_DEFAULTS = dict(object="pusht", mass=1.0, mu_ee=0.42, mu_ground=0.46, N=10, g_scale=1.0, samples=5,
                      progress_loops=35, timeout=120.0, goal_mode="pusht", obj_yaw=0.0)
PUSHT_CTRL = dict(w_G=0.18, w_R=6.0, w_G_pos=0.18, w_R_pos=6.0, n_samples_repos=4, unsucc_size=20,
                  unsucc_radius=0.02, z_push=0.025, repos_height=0.089, sampling="perimeter",
                  sample_clearance=0.02, ee_z_close=False)


# simple box push: 10 x 10 x 6 cm box with a heading arrow on top; goal pose (x, y, yaw) 0.15-0.30 m from the box,
# the arrow must line up with the goal arrow (full 360 deg yaw; --yaw-symmetry 90 treats the box as square);
# success 2 cm / 0.1 rad
BOX_DEFAULTS = dict(object="box", obj_yaw=0.0, goal_mode="random", arrow=True)
BOX_CTRL = dict()


def pusht_goal(rng, prev):
    """goal_generator.cc for push_t: x U(0.50, 0.51); y U(-0.3, 0.3) for the first goal, then 0.20 m from the
    previous goal (pairwise_goal_distance) inside y +-0.3; yaw = previous goal yaw + U(pi/2, 3pi/2) (no topple),
    first nominal yaw pi/2 (fixed_target_orientations)."""
    x = rng.uniform(0.50, 0.51)
    if prev is None:
        y, yaw0 = rng.uniform(-0.3, 0.3), np.pi / 2
    else:
        opts = [prev[0][1] + s for s in (0.2, -0.2) if -0.3 <= prev[0][1] + s <= 0.3]
        y, yaw0 = opts[rng.integers(len(opts))], prev[1]
    yaw = wrap(yaw0 + rng.uniform(np.pi / 2, 3 * np.pi / 2))
    return np.array([x, y]), yaw


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--object", default="box", choices=["box", "rect", "cylinder", "T", "L", "pusht"])
    ap.add_argument("--goals", type=int, default=3)
    ap.add_argument("--goal", type=float, nargs=3, metavar=("X", "Y", "YAW"), help="single fixed goal")
    ap.add_argument("--goal-seq", type=float, nargs="+", metavar="X Y YAW",
                    help="fixed goal sequence x1 y1 yaw1 x2 y2 yaw2 ... (yaw in rad); sets --goals to its length")
    ap.add_argument("--set", action="append", default=[], metavar="cp.KEY=VAL",
                    help="override a parameter: cp.<ControllerParams>, c3.<C3Options>, pp.<PlannerParams> "
                         "(value parsed as a Python literal); repeatable")
    ap.add_argument("--reset-per-goal", action="store_true",
                    help="reset object, arm and controllers to the initial state before every goal (independent "
                         "episodes from the same start) instead of chaining goals")
    ap.add_argument("--traj-dt", type=float, default=0.0,
                    help="> 0: write traj.npz sampled every this many sim seconds (object, pusher, target, mode, "
                         "errors, contact)")
    ap.add_argument("--timeout", type=float, default=60.0, help="sim seconds per goal")
    ap.add_argument("--period", type=float, default=0.07, help="replanning period [sim s]")
    ap.add_argument("--latency", type=float, default=0.0, help="apply each new plan this many sim s later")
    ap.add_argument("--async", dest="async_", action="store_true",
                    help="real-time emulation: the sim keeps running for the measured solve time, loops run back to "
                         "back, knots start at t + filtered solve time, x0 predicted from the last plan (dairlib)")
    ap.add_argument("--obj-rate", type=float, default=0.0,
                    help="controller sees the object state sampled at this rate [Hz] (dairlib object_publish_rate 10); "
                         "0 = exact state every replan. Goal check always uses the true state.")
    ap.add_argument("--N", type=int, default=7)
    ap.add_argument("--admm", type=int, default=3)
    ap.add_argument("--g-scale", type=float, default=0.1,
                    help="scale the ADMM penalty G (PA: lam 0.4, eta 0.2). < 1 counters the 'stops at contact, never "
                         "pushes' lock near the goal (2026-11-03; LCS sandbox 2026-11-01: rho0 is the driver)")
    ap.add_argument("--samples", type=int, default=4, help="new samples per loop in C3 mode")
    ap.add_argument("--progress-loops", type=int, default=16, help="C3 progress window [loops] (PA 16)")
    ap.add_argument("--progress-drop", type=float, default=0.5, help="required config-cost drop over the window (PA 0.5)")
    ap.add_argument("--face-margin", type=float, default=0.0, help="no samples within this of a face end [m] (PA 0)")
    ap.add_argument("--mu-ground", type=float, default=0.46, help="sim truth (default = controller's 0.46)")
    ap.add_argument("--mu-ee", type=float, default=0.42, help="sim truth (default = controller's 0.42)")
    ap.add_argument("--mass", type=float, default=0.05,
                    help="sim truth [kg]: Push Anything's sim objects (urdf/*/<obj>.sdf) are 0.05 kg while the "
                         "controller models (<obj>_controller.sdf) assume 1.0 kg")
    # Controller model: by default exact (mass, inertia from the geometry, mu = the sim truth). Override any of
    # them to test model error, or --pa-model for Push Anything's 1 kg / diag(.003, .003, .006) for every object.
    ap.add_argument("--plan-mu-ground", type=float, help="controller mu object-ground (default = --mu-ground)")
    ap.add_argument("--plan-mu-ee", type=float, help="controller mu EE-object (default = --mu-ee)")
    ap.add_argument("--plan-mass", type=float, help="controller object mass (default = --mass)")
    ap.add_argument("--pa-model", action="store_true",
                    help="Push Anything controller model: 1 kg, inertia diag(0.003, 0.003, 0.006) for all objects")
    ap.add_argument("--osc", choices=["impedance", "dairlib", "simple"], default="impedance",
                    help="impedance: our real-robot Cartesian impedance controller (default); dairlib: port of their QP "
                         "OSC (no force feed-forward, as in their code); simple: my earlier task-space ID with "
                         "J^T(u - m g) feed-forward")
    ap.add_argument("--imp-k", type=float, nargs=6, help="impedance stiffness K (x y z rx ry rz)")
    ap.add_argument("--imp-null-k", type=float, default=10.0,
                    help="impedance: nullspace posture stiffness toward the start pose [Nm/rad] (robot code: 0, commented out; 3-30 all 15/15 on the box)")
    ap.add_argument("--imp-ff", action="store_true", help="impedance: feed the C3 force forward as F_ff")
    ap.add_argument("--imp-friction", choices=["hybrid", "velocity", "none"], default="hybrid",
                    help="impedance: joint friction compensation (real FR3: hybrid, identified values)")
    ap.add_argument("--no-ff", action="store_true", help="--osc simple: no feed-forward C3 force")
    ap.add_argument("--friction-comp", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--realtime", action="store_true", help="with --viewer: slow the sim to real time")
    ap.add_argument("--video", help="mp4 path (offscreen; set MUJOCO_GL=egl)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--out", default=None, help="log directory (default runs/<object>_<seed>)")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--no-plan-viz", action="store_true", help="don't draw the lookahead target / C3 plan / samples")
    ap.add_argument("--trace", action="store_true",
                    help="also save trace.npz: every physics step (1 kHz) t, pusher pos / vel, OSC target p_d / v_d, "
                         "mode, joint torques, object pose")
    ap.add_argument("--pa-ground", action="store_true",
                    help="Push-T: plan with dairlib's T ground contact spheres (x -0.12 / 0.08) instead of ours")
    ap.add_argument("--max-time", type=float, default=None, help="stop after this many sim seconds")
    ap.add_argument("--preset", choices=["none", "pusht", "box"], default="none",
                    help="pusht: Push Anything's Push-T configuration (dairlib push_t/parameters + urdf/push_t.sdf)")
    ap.add_argument("--goal-mode", choices=["random", "pusht"], default="random")
    ap.add_argument("--arrow", action="store_true", help="heading arrow on the object and the goal")
    ap.add_argument("--yaw-symmetry", type=float, default=0.0,
                    help="object yaw symmetry [deg]: goal yaw counts modulo this (0 = none, 90 = square box)")
    ap.add_argument("--obj-yaw", type=float, default=None, help="initial object yaw (default random)")
    pre, _ = ap.parse_known_args()
    if pre.preset == "pusht":
        ap.set_defaults(**PUSHT_DEFAULTS)
    elif pre.preset == "box":
        ap.set_defaults(**BOX_DEFAULTS)
    a = ap.parse_args()
    ctrl_extra = dict({"pusht": PUSHT_CTRL, "box": BOX_CTRL}.get(a.preset, {}), yaw_symmetry=np.radians(a.yaw_symmetry))

    rng = np.random.default_rng(a.seed)
    obj = make_object(a.object, a.mass)
    obj.arrow = a.arrow
    obj.mu_ground, obj.mu_ee = a.mu_ground, a.mu_ee
    goal_list = [(np.array(a.goal[:2]), a.goal[2])] if a.goal else None
    if a.goal_seq:
        assert len(a.goal_seq) % 3 == 0, "--goal-seq takes x y yaw triples"
        goal_list = [(np.array(a.goal_seq[i:i + 2]), a.goal_seq[i + 2]) for i in range(0, len(a.goal_seq), 3)]
        a.goals = len(goal_list)
    over = {"cp": {}, "c3": {}, "pp": {}}
    for s in a.set:
        import ast
        k, v = s.split("=", 1)
        grp, key = k.split(".", 1)
        try:
            v = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            pass
        over[grp][key] = v
    for grp, cls in (("cp", ControllerParams), ("c3", C3Options), ("pp", PlannerParams)):
        bad = set(over[grp]) - set(cls.__dataclass_fields__)
        assert not bad, f"--set: unknown {grp} fields {bad}"
    scfg = SceneConfig(obj=obj, ee_radius=0.0195, obj_xy=(0.50, 0.0), obj_yaw=a.obj_yaw if a.obj_yaw is not None else rng.uniform(-np.pi, np.pi))
    m = build_model(scfg)
    d = mujoco.MjData(m)
    ids = Fr3Ids(m)

    # initial arm pose: pusher 10 cm above the table, pointing down, 12 cm behind the object
    q_home = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853])
    d.qpos[ids.qadr] = q_home
    mujoco.mj_forward(m, d)
    R_down = d.site_xmat[ids.site].reshape(3, 3).copy()
    if a.osc in ("dairlib", "impedance"):
        # Push Anything q_init_franka (sim_params.yaml), joint2 held at 1.1 by the OSC elbow task: IK with joint2
        # locked. (Seeding from the Menagerie home pose gives joint2 ~ 0.03, where joints 1 and 3 are coaxial and
        # the 7-task OSC chatters at the torque limits.)
        q_pa = np.array([2.191, 1.1, -1.33, -2.22, 1.30, 2.02, 0.08])
        q0 = ik(m, d, ids, np.array([0.38, 0.0, 0.10]), R_down, q_pa, iters=2000, lock=(1,))
    else:
        q0 = ik(m, d, ids, np.array([0.38, 0.0, 0.10]), R_down, q_home)
    d.qpos[:] = 0
    d.qpos[ids.qadr] = q0
    d.qpos[ids.obj_q:ids.obj_q + 3] = [scfg.obj_xy[0], scfg.obj_xy[1], obj.half_height]
    d.qpos[ids.obj_q + 3:ids.obj_q + 7] = [np.cos(scfg.obj_yaw / 2), 0, 0, np.sin(scfg.obj_yaw / 2)]
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)

    gains = OSCGains(ff_force=not a.no_ff, friction_comp=a.friction_comp)
    plan_mass = 1.0 if a.pa_model else (a.plan_mass if a.plan_mass is not None else a.mass)
    pp = PlannerParams(m_obj=plan_mass,
                       inertia=(0.003, 0.003, 0.006) if a.pa_model else None,   # None: from geometry and mass
                       mu_ee=a.plan_mu_ee if a.plan_mu_ee is not None else a.mu_ee,
                       mu_ground=a.plan_mu_ground if a.plan_mu_ground is not None else a.mu_ground,
                       ee_radius=0.0195)
    for k, v in over["pp"].items():
        setattr(pp, k, v)
    if a.osc == "dairlib":
        osc = DairOSC(m, ids, elbow_target=1.1)
    elif a.osc == "impedance":
        ip = ImpedanceParams(ff_force=a.imp_ff, friction=a.imp_friction, nullspace_stiffness=a.imp_null_k)
        if a.imp_k:
            ip.K = tuple(a.imp_k)
        osc = ImpedanceController(m, ids, ip, pp.m_ee)
        osc.q_null = q0.copy()
    else:
        osc = OSC(m, ids, gains, pp.m_ee)
        osc.q_null = q0.copy()
    osc.R_des = R_down
    geom = ObjectGeometry(make_object(a.object, pp.m_obj), pp.n_ground)
    if a.pa_ground:     # dairlib push_t_control.sdf ground spheres (r 1 mm), instead of our max-margin support points
        assert a.object == "pusht", "--pa-ground is Push-T only"
        geom.ground_pts = np.array([[-0.12, 0.08, -0.021], [-0.12, -0.08, -0.021], [0.08, 0.0, -0.021]])
    ctrl = SamplingC3(geom, pp, C3Options(**{"N": a.N, "admm_iter": a.admm, **over["c3"]}),
                      ControllerParams(**{"n_samples_c3": a.samples, "seed": a.seed,
                                          "progress_loops": a.progress_loops, "progress_drop": a.progress_drop,
                                          "face_margin": a.face_margin, "g_scale": a.g_scale, **ctrl_extra,
                                          **over["cp"]}))

    out = a.out or os.path.join(HERE, "runs", f"{a.object}_s{a.seed}")
    os.makedirs(out, exist_ok=True)
    viewer = None
    if a.viewer:
        from mujoco import viewer as mjviewer
        viewer = mjviewer.launch_passive(m, d)
    renderer, frames = None, []
    if a.video:
        renderer = mujoco.Renderer(m, 480, 720)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.5, 0.0, 0.05]
        cam.distance, cam.azimuth, cam.elevation = 0.9, 215, -48

    n_ctrl = int(round(a.period / m.opt.timestep))
    n_frame = int(round(1.0 / a.fps / m.opt.timestep))
    log, results = [], []
    hold_p = d.site_xpos[ids.site].copy()
    from controller import Command
    cmd = Command("hold", np.array([0.0]), hold_p[None], np.array([[0, 0, pp.m_ee * 9.81]]))
    pending = None
    t_goal0 = 0.0
    goal_i = 0

    prev_goal = [None]
    qpos0, hold0 = d.qpos.copy(), hold_p.copy()

    def reset_episode():
        """--reset-per-goal: every goal starts from the initial state (object, arm, low-level controller, command)."""
        nonlocal cmd, pending, obj_held
        d.qpos[:] = qpos0
        d.qvel[:] = 0
        d.qacc_warmstart[:] = 0
        d.ctrl[:] = 0
        mujoco.mj_forward(m, d)
        for attr, val in (("I", np.zeros(6)), ("F_sat", np.zeros(6, bool)), ("tau_prev", None), ("J_prev", None),
                          ("t_prev", None)):
            if hasattr(osc, attr):
                setattr(osc, attr, val)
        cmd = Command("hold", np.array([0.0]), hold0[None], np.array([[0, 0, pp.m_ee * 9.81]]))
        pending, obj_held = None, None

    def new_goal():
        if a.reset_per_goal and goal_i > 0:
            reset_episode()
        x = lcs_state(m, d, ids, osc)
        if goal_list:
            g, yaw = goal_list[min(goal_i, len(goal_list) - 1)]
        elif a.goal_mode == "pusht":
            g, yaw = pusht_goal(rng, prev_goal[0])
            prev_goal[0] = (g, yaw)
        else:
            g, yaw = random_goal(rng, x[IPO][:2])
        if ctrl.cp.position_only:
            yaw = float(yaw_of(x[IQ]))      # orientation free: draw the green marker aligned with the box
        ctrl.reset_goal(g, yaw)
        d.mocap_pos[ids.goal_mocap] = [g[0], g[1], 0.0005]
        d.mocap_quat[ids.goal_mocap] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        return g, yaw

    goal = new_goal()
    viz_state = None
    tr = {k: [] for k in ("t", "p", "pd", "vd", "mode", "tau", "obj", "v")}
    TJ_KEYS = ("t", "goal", "t_goal", "obj", "yaw", "ee", "pd", "mode", "pos_err", "ang_err", "contact", "f_n",
               "crossed")
    tj = {k: [] for k in TJ_KEYS}
    n_traj = int(round(a.traj_dt / m.opt.timestep)) if a.traj_dt > 0 else 0
    step = 0
    next_ctrl = 0.0
    obj_next, obj_held = 0.0, None
    OBJ_IDX = np.r_[3:10, 13:19]
    wall0 = time.time()
    try:
        while goal_i < a.goals:
            t = d.time
            if pending is not None and d.time >= pending[0] - 1e-9:   # apply before the next solve can replace it
                cmd, pending = pending[1], None
            if (a.async_ and d.time >= next_ctrl - 1e-9) or (not a.async_ and step % n_ctrl == 0):
                x = lcs_state(m, d, ids, osc)
                if ctrl.at_goal(x):
                    results.append(dict(goal=goal_i, success=True, time=t - t_goal0))
                    if not a.quiet:
                        print(f"goal {goal_i}: reached in {t - t_goal0:.1f} s")
                    goal_i += 1
                    if goal_i >= a.goals:
                        break
                    goal, t_goal0 = new_goal(), t
                elif t - t_goal0 > a.timeout:
                    ep = np.linalg.norm(x[IPO][:2] - goal[0])
                    ea = ctrl.yaw_error(x)
                    results.append(dict(goal=goal_i, success=False, time=t - t_goal0, pos_err=ep, ang_err=ea))
                    if not a.quiet:
                        print(f"goal {goal_i}: TIMEOUT, err {ep * 100:.1f} cm / {ea:.2f} rad")
                    goal_i += 1
                    if goal_i >= a.goals:
                        break
                    goal, t_goal0 = new_goal(), t
                if a.reset_per_goal:    # a new goal may just have reset the episode: plan from the current state
                    x = lcs_state(m, d, ids, osc)
                if a.obj_rate > 0:      # stale object state, as from dairlib's 10 Hz object publisher
                    if obj_held is None or t >= obj_next - 1e-9:
                        obj_held, obj_next = x[OBJ_IDX].copy(), t + 1.0 / a.obj_rate
                    x = x.copy()
                    x[OBJ_IDX] = obj_held
                w0 = time.perf_counter()
                c = ctrl.step(x, t + a.latency)
                wall = time.perf_counter() - w0
                if a.async_:
                    ctrl.record_solve_time(wall)
                    pending = (t + wall, c)
                    next_ctrl = t + wall
                elif a.latency > 0:
                    pending = (t + a.latency, c)
                else:
                    cmd = c
                inf = c.info
                viz_state = (c.mode, inf, ctrl.repos_target, t, ep_now := float(np.linalg.norm(x[IPO][:2] - goal[0])),
                             float(ctrl.yaw_error(x)))
                ep = np.linalg.norm(x[IPO][:2] - goal[0])
                ea = ctrl.yaw_error(x)
                log.append(dict(t=t, goal=goal_i, goal_xy=[float(goal[0][0]), float(goal[0][1])],
                                goal_yaw=float(goal[1]), mode=c.mode, ee=x[0:3].tolist(), obj=x[7:10].tolist(),
                                yaw=float(yaw_of(x[IQ])), pos_err=float(ep), ang_err=float(ea),
                                curr=float(inf["curr"]), best=float(inf["best"]), reason=inf["reason"],
                                crossed=bool(inf["crossed"]), wall_ms=wall * 1e3,
                                c3_ms=float(np.nanmean(inf["solve_ms"])), **plan_stats(inf, ctrl)))
                if not a.quiet and len(log) % 15 == 1:
                    print(f"t {t:6.2f}  goal {goal_i}  {c.mode:5s}  err {ep * 100:5.1f} cm {ea:5.2f} rad  "
                          f"cost curr {inf['curr']:9.1f} best {inf['best']:9.1f}  loop {wall * 1e3:5.0f} ms"
                          f"{'  -> ' + inf['reason'] if inf['reason'] else ''}")
                for k, mk in enumerate(ids.plan_mocap):
                    d.mocap_pos[mk] = c.p[k] if k < len(c.p) else [0, 0, -1]
            p_d, v_d, f = interp(cmd, d.time)
            d.ctrl[:] = osc.torque(d, p_d, v_d, f)
            if a.trace:
                tr["t"].append(d.time); tr["p"].append(d.site_xpos[ids.site].copy()); tr["pd"].append(p_d)
                tr["vd"].append(v_d); tr["mode"].append({"c3": 0, "repos": 1}.get(cmd.mode, -1))
                tr["tau"].append(d.ctrl.copy()); tr["obj"].append(d.qpos[ids.obj_q:ids.obj_q + 7].copy())
                tr["v"].append(osc.ee_state(d)[1])
            if n_traj and step % n_traj == 0:
                xs = lcs_state(m, d, ids, osc)
                fn, inc = 0.0, False
                for ci in range(d.ncon):
                    con = d.contact[ci]
                    if (con.geom1 == ids.tip_geom and con.geom2 in ids.obj_geoms) or \
                            (con.geom2 == ids.tip_geom and con.geom1 in ids.obj_geoms):
                        f6 = np.zeros(6)
                        mujoco.mj_contactForce(m, d, ci, f6)
                        fn += abs(f6[0])
                        inc = True
                for k, v in (("t", d.time), ("goal", goal_i), ("t_goal", d.time - t_goal0), ("obj", xs[IPO].copy()),
                             ("yaw", float(yaw_of(xs[IQ]))), ("ee", xs[0:3].copy()), ("pd", np.array(p_d)),
                             ("mode", {"c3": 0, "repos": 1}.get(cmd.mode, -1)),
                             ("pos_err", float(np.linalg.norm(xs[IPO][:2] - goal[0]))),
                             ("ang_err", float(ctrl.yaw_error(xs))), ("contact", inc), ("f_n", fn),
                             ("crossed", bool(ctrl.crossed))):
                    tj[k].append(v)
            if a.max_time is not None and d.time >= a.max_time:
                break
            mujoco.mj_step(m, d)
            step += 1
            if viewer is not None and step % 16 == 0:
                if not viewer.is_running():
                    break
                if viz_state is not None and not a.no_plan_viz:
                    with viewer.lock():
                        draw_plan(viewer.user_scn, obj, viz_state[1], viz_state[0], viz_state[2])
                    l, r = status_text(viz_state[3], viz_state[0], viz_state[1], viz_state[4], viz_state[5])
                    viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, l, r))
                viewer.sync()
                if a.realtime:
                    lag = d.time - (time.time() - wall0)
                    if lag > 0:
                        time.sleep(lag)
            if renderer is not None and step % n_frame == 0:
                renderer.update_scene(d, cam)
                if viz_state is not None and not a.no_plan_viz:
                    draw_plan(renderer.scene, obj, viz_state[1], viz_state[0], viz_state[2], append=True)
                frames.append(renderer.render())
            if not np.all(np.isfinite(d.qpos)):
                raise RuntimeError("simulation diverged (non-finite qpos)")
    finally:
        if viewer is not None:
            viewer.close()
        ns = sum(r["success"] for r in results)
        times = [r["time"] for r in results if r["success"]]
        summary = dict(object=a.object, seed=a.seed, goals=len(results), success=ns,
                       mean_time=float(np.mean(times)) if times else None,
                       loop_ms_median=float(np.median([l["wall_ms"] for l in log])) if log else None,
                       sim_time=d.time, wall_time=time.time() - wall0, args=vars(a), results=results)
        with open(os.path.join(out, "summary.json"), "w") as fh:
            json.dump(summary, fh, indent=1, default=float)
        if tj["t"]:
            np.savez_compressed(os.path.join(out, "traj.npz"), goals=np.array([[g[0][0], g[0][1], g[1]] for g in
                                                                                goal_list] if goal_list else []),
                                **{k: np.array(v) for k, v in tj.items()})
        if a.trace and tr["t"]:
            np.savez_compressed(os.path.join(out, "trace.npz"), **{k: np.array(v) for k, v in tr.items()})
        with open(os.path.join(out, "log.jsonl"), "w") as fh:
            for l in log:
                fh.write(json.dumps(l) + "\n")
        print(f"SUMMARY {a.object} seed {a.seed}: {ns}/{len(results)} goals, mean time "
              f"{summary['mean_time'] if summary['mean_time'] is None else round(summary['mean_time'], 1)} s, "
              f"loop median {summary['loop_ms_median'] or 0:.0f} ms, sim {d.time:.1f} s in "
              f"{summary['wall_time']:.0f} s wall -> {out}")
        if renderer is not None and frames:
            import imageio
            imageio.mimsave(a.video, frames, fps=a.fps, quality=7)
            print(f"video: {a.video} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
