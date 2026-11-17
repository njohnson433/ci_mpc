"""Real-vs-model gap study (src-eb, 2026-11-17; copy of mujoco_push/diag/multi_lcs_test.py, single object): C3+ on the LCS as
plant reaches today's real goal in 14-20 s, the real robot takes 23-78 s. Each switch below adds ONE real-robot effect:
  --delay S        the planner sees the box as it was S seconds ago (perception + solve latency)
  --noise M        box position noise [m] (per plan, Gaussian) and yaw noise M*10 rad
  --freeze D       box estimate frozen while the pusher is within D of a face (old tracker in contact), max --freeze-max s
  --plant-mu / --plant-mass   plant ground friction / box mass differ from the planner's
  --plant-K        pusher tracking stiffness of the plant PD (real impedance lag)

Original header:
Closed-loop check of multi-object C3+ (Push Anything) vs blind single-object C3+ on the LCS as plant (2026-11-09).

Plant = multi-object LCSFactory: the box + free clutter items (100 g), dt 0.01; pusher tracks the plan with a PD
(K 300, critical damping) + plan feed-forward. Planner: "blind" = the single-object model (box only), "multi" = the
box + the clutter items in the state (SamplingC3.set_extras), sampling an object uniformly then a face by area.
Success = the box at the goal (5 mm / 0.05 rad); also reports how far each item was moved.

    ~/venvs/mjc3/bin/python3 mujoco_push/diag/multi_lcs_test.py --mode multi --items rect:0.63,0,90
"""
import argparse
import ast
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "ci_mpc_planner"))
from ci_mpc_planner.c3plus.c3plus import C3Options, solve_lcp  # noqa: E402
from ci_mpc_planner.c3plus.controller import ControllerParams, SamplingC3  # noqa: E402
from ci_mpc_planner.c3plus.lcs import (IPE, IPO, IQ, IVE, NX, LCSFactory, ObjectGeometry, PlannerParams,  # noqa: E402
                                       body_slices, quat_yaw, yaw_of)
from ci_mpc_planner.c3plus.objects import make_object  # noqa: E402


def interp(cmd, t):
    tk = cmd.t
    if t <= tk[0]:
        return cmd.p[0], cmd.f[0]
    if t >= tk[-1]:
        return cmd.p[-1], cmd.f[-1]
    i = int(np.searchsorted(tk, t, side="right") - 1)
    a = (t - tk[i]) / (tk[i + 1] - tk[i])
    return (1 - a) * cmd.p[i] + a * cmd.p[i + 1], cmd.f[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["blind", "multi"], default="multi")
    ap.add_argument("--items", default="rect:0.55,0,90", help="kind:x,y,yaw_deg[;...] free clutter items")
    ap.add_argument("--goal", type=float, nargs=3, default=[0.65, 0.0, 0.0])
    ap.add_argument("--start", type=float, nargs=2, default=[0.45, 0.0], help="box start xy")
    ap.add_argument("--T", type=float, default=40.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--N", type=int, default=7)
    ap.add_argument("--item-mass", type=float, default=0.1)
    ap.add_argument("--verbose", type=int, default=0)
    # pin sorting (2026-11-17): pushed object / pusher / tolerances as options (defaults = the 11-09 box test)
    ap.add_argument("--obj", default="box", help="pushed object kind (objects.make_object), e.g. pin")
    ap.add_argument("--obj-mass", type=float, default=0.05)
    ap.add_argument("--start-yaw", type=float, default=0.0, help="pushed object start yaw [rad], like --goal's yaw")
    ap.add_argument("--mu-ee", type=float, default=0.42)
    ap.add_argument("--mu-ground", type=float, default=0.46)
    ap.add_argument("--ee-radius", type=float, default=0.0088, help="pusher sphere radius (screwdriver shaft ~0.003)")
    ap.add_argument("--pos-tol", type=float, default=0.005)
    ap.add_argument("--ang-tol", type=float, default=0.05)
    ap.add_argument("--z-push", type=float, default=0.031, help="pusher centre height for pushes [m] (31 mm = the box "
                    "setup; a 10 mm pin needs ~5 mm or the pusher passes over it)")
    ap.add_argument("--repos-height", type=float, default=0.1064)
    ap.add_argument("--set", action="append", default=[], metavar="cp.KEY=VAL", help="override a ControllerParams field")
    ap.add_argument("--delay", type=float, default=0.0)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--freeze", type=float, default=0.0)
    ap.add_argument("--freeze-max", type=float, default=3.0)
    ap.add_argument("--plant-mu", type=float, default=-1.0)
    ap.add_argument("--plant-mass", type=float, default=-1.0)
    ap.add_argument("--plant-K", type=float, default=300.0)
    ap.add_argument("--plant-pad", type=float, default=0.0, help="plant pusher = Franka fingertip pad, half width [m] "
                    "(0.0152 from the CAD); the pad axis is fixed at the start of each push (the hand yaw does not follow the box)")
    ap.add_argument("--plan-pad", type=float, default=0.0, help="planner pusher_half_width [m] (0 = sphere)")
    ap.add_argument("--plan-pad-fixed", action="store_true",
                    help="the planner's pad axis = the plant's fixed hand yaw for the push (real: the runner knows the hand yaw), "
                         "instead of re-aligning it with the nearest face every plan (which hides angled contacts)")
    a = ap.parse_args()
    if not a.items:
        a.items = ""
    pp = PlannerParams(m_obj=a.obj_mass, inertia=None, mu_ee=a.mu_ee, mu_ground=a.mu_ground, ee_radius=a.ee_radius,
                       pusher_half_width=a.plan_pad)
    geom = ObjectGeometry(make_object(a.obj, a.obj_mass), 3)
    items = []
    for it in (a.items.split(";") if a.items else []):
        k, v = it.split(":")
        ox, oy, oyaw = (float(z) for z in v.split(","))
        items.append((ObjectGeometry(make_object(k, a.item_mass), 3), ox, oy, np.radians(oyaw)))
    ppl = {**pp.__dict__, "dt": 0.01, "pusher_half_width": a.plant_pad}
    if a.plant_mu > 0:
        ppl["mu_ground"] = a.plant_mu
    if a.plant_mass > 0:
        ppl["m_obj"] = a.plant_mass
    geom_pl = ObjectGeometry(make_object(a.obj, ppl["m_obj"]), 3)
    plant = LCSFactory(geom_pl, PlannerParams(**ppl))
    plant.extras = [g for g, *_ in items]
    ctrl = SamplingC3(geom, pp, C3Options(N=a.N, admm_iter=3, rho_scale=1.73),
                      ControllerParams(n_samples_c3=4, seed=a.seed, g_scale=0.1, radius_lim=(0.28, 0.78),
                                       pos_tol=a.pos_tol, ang_tol=a.ang_tol, z_push=a.z_push,
                                       repos_height=a.repos_height,
                                       **{kv.split("=", 1)[0].split(".", 1)[1]: ast.literal_eval(kv.split("=", 1)[1])
                                          for kv in a.set}))
    if a.mode == "multi":
        ctrl.set_extras(plant.extras)
    ctrl.reset_goal(np.array(a.goal[:2]), a.goal[2])
    x = np.zeros(NX + 13 * len(items))
    x[IPE] = [a.start[0] - 0.12, a.start[1], 0.10]
    x[IQ] = quat_yaw(a.start_yaw)
    x[IPO] = [a.start[0], a.start[1], geom.h]
    for b, (g, ox, oy, oyaw) in enumerate(items, start=1):
        sq, sp_, _, _ = body_slices(b)
        x[sq], x[sp_] = quat_yaw(oyaw), [ox, oy, g.h]
    x0_items = x[NX:].copy()
    t, dt, next_plan, cmd = 0.0, 0.01, 0.0, None
    K, Dd = a.plant_K, 2 * np.sqrt(a.plant_K * pp.m_ee)
    hist = []                      # (t, box pos, box quat) for --delay
    rng = np.random.default_rng(1000 + a.seed)
    frozen = None                  # (t0, pos, quat) while --freeze holds the estimate
    n_frozen = [0]
    from ci_mpc_planner.c3plus.lcs import IVO, IW
    w0, solve_ms = time.time(), []
    while t < a.T:
        if t >= next_plan:
            if ctrl.at_goal(x):
                break
            ts = time.perf_counter()
            xs = x[:NX].copy()
            if a.delay > 0:
                old = [h for h in hist if h[0] <= t - a.delay]
                if old:
                    xs[IPO], xs[IQ] = old[-1][1], old[-1][2]
                    xs[IVO], xs[IW] = 0.0, 0.0
            if a.freeze > 0:
                # estimate frozen while the pusher is within --freeze of the box (side faces ~2.5 cm from the centre),
                # refreshed every --freeze-max s (the old tracker caught a ZED frame every 1-4 s in contact)
                near = (np.linalg.norm(x[IPE][:2] - x[IPO][:2]) - 0.025 - pp.ee_radius < a.freeze) and x[IPE][2] < 0.06
                if near:
                    n_frozen[0] += 1
                    if frozen is None or t - frozen[0] > a.freeze_max:
                        frozen = (t, xs[IPO].copy(), xs[IQ].copy())
                    xs[IPO], xs[IQ] = frozen[1], frozen[2]
                    xs[IVO], xs[IW] = 0.0, 0.0
                else:
                    frozen = None
            if a.noise > 0:
                xs[IPO][:2] += rng.normal(0, a.noise, 2)
                yq = yaw_of(xs[IQ]) + rng.normal(0, a.noise * 10)
                xs[IQ] = quat_yaw(yq)
            prev_mode = cmd.mode if cmd is not None else None
            cmd = ctrl.step(xs, t)
            if a.plant_pad > 0 and cmd.mode == "c3" and prev_mode != "c3":
                # the hand yaw is set once for the push (runner face_yaw): pad axis along the face nearest to the pusher now
                from ci_mpc_planner.c3plus.lcs import quat_to_mat
                _, _, n_ = geom_pl.nearest_to_sphere(x[IPE], quat_to_mat(x[IQ] / np.linalg.norm(x[IQ])), x[IPO])
                nh = np.array([n_[0], n_[1]]); nh /= max(np.linalg.norm(nh), 1e-9)
                plant.pad_axis = (-nh[1], nh[0])
            if a.plan_pad_fixed:
                ax_ = plant.pad_axis if cmd.mode == "c3" else None
                for f_ in (ctrl.fac, ctrl.fac_fine):
                    f_.pad_axis, f_.pad_axis_at = ax_, x[IPE][:2].copy()
            solve_ms.append((time.perf_counter() - ts) * 1e3)
            next_plan = t + 0.07
        pd, ff = interp(cmd, t)
        u = K * (pd - x[IPE]) - Dd * x[IVE] + ff
        L = plant.build(x)
        lam = solve_lcp(L.F, L.E @ x + L.H @ u + L.c)
        x = L.A @ x + L.B @ u + L.D @ lam + L.d
        for b in range(1 + len(items)):
            sq = body_slices(b)[0]
            x[sq] /= np.linalg.norm(x[sq])
        t += dt
        hist.append((t, x[IPO].copy(), x[IQ].copy()))
        if len(hist) > 400:
            hist.pop(0)
        if a.verbose and abs(t / 1.0 - round(t / 1.0)) < 1e-6:
            it_xy = [np.round(x[body_slices(b)[1]][:2], 3).tolist() for b in range(1, 1 + len(items))]
            print(f"  t {t:4.1f} {cmd.mode:5s} box {np.round(x[IPO][:2], 3).tolist()} yaw {yaw_of(x[IQ]):+.2f} "
                  f"items {it_xy} ee {np.round(x[IPE], 3).tolist()}", flush=True)
    e = np.linalg.norm(x[IPO][:2] - np.array(a.goal[:2]))
    ea = abs((yaw_of(x[IQ]) - a.goal[2] + np.pi) % (2 * np.pi) - np.pi)
    moved = [float(np.linalg.norm(x[body_slices(b)[1]][:2] - x0_items[13 * (b - 1) + 4:13 * (b - 1) + 6]))
             for b in range(1, 1 + len(items))]
    if a.freeze > 0:
        print(f"plans with a frozen estimate: {n_frozen[0]}")
    print(f"mode {a.mode} items {a.items} seed {a.seed}: {'REACHED' if ctrl.at_goal(x) else 'not reached'} "
          f"t {t:.1f} s, err {e * 1e3:.1f} mm / {ea:.3f} rad, box {np.round(x[IPO][:2], 3).tolist()}, items moved "
          f"{[round(m_ * 1e3) for m_ in moved]} mm, solve med {np.median(solve_ms):.0f} ms, wall {time.time() - w0:.0f} s",
          flush=True)


if __name__ == "__main__":
    main()
