"""Closed-loop check of clutter-aware C3+ on the planner's own LCS as the plant (2026-11-09, no MuJoCo / Isaac).

Plant = LCSFactory with static obstacle discs (always present), dt 0.01, the pusher tracking the plan with a PD
(K 300, critical damping, + plan feed-forward). Planner = SamplingC3 with or without set_obstacles (same discs).
Scenario: box (10 cm, 50 g) at (0.5, 0), goal (0.75, 0) / given yaw, obstacle item in between.

    ~/venvs/mjc3/bin/python3 mujoco_push/diag/obstacle_lcs_test.py --aware 1 --obstacle rect:0.63,0,90
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "ci_mpc_planner"))
from ci_mpc_planner.c3plus.c3plus import C3Options, solve_lcp  # noqa: E402
from ci_mpc_planner.c3plus.controller import ControllerParams, SamplingC3  # noqa: E402
from ci_mpc_planner.c3plus.lcs import (IPE, IPO, IQ, IVE, NX, LCSFactory, ObjectGeometry, PlannerParams,  # noqa: E402
                                       obstacle_discs, quat_yaw, yaw_of)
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
    ap.add_argument("--aware", type=int, default=1)
    ap.add_argument("--obstacle", default="rect:0.63,0,90", help="kind:x,y,yaw_deg[;...]")
    ap.add_argument("--goal", type=float, nargs=3, default=[0.75, 0.0, 0.0])
    ap.add_argument("--T", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verbose", type=int, default=0)
    ap.add_argument("--object", default="box")
    ap.add_argument("--start", type=float, nargs=3, default=[0.5, 0.0, 0.0], help="object start x y yaw")
    ap.add_argument("--plant-ground", default="3", help="plant support points: N (best-margin subset, as the planner) "
                    "or 'all' (every candidate: part corners + edge midpoints; ~ Isaac's distributed patch)")
    ap.add_argument("--planner-ground", default="best", choices=["best", "corners", "all"])
    ap.add_argument("--route-mode", default="pose", choices=["pose", "xy"])
    ap.add_argument("--route", type=int, default=0, help="1: run through scripts/isaac/push_c3plus worker (router + "
                    "obstacle contacts if --aware), the Isaac code path")
    a = ap.parse_args()
    pp = PlannerParams(m_obj=0.05, inertia=None, mu_ee=0.42, mu_ground=0.46, ee_radius=0.0088)
    pp.ground_support = a.planner_ground
    geom = ObjectGeometry(make_object(a.object, 0.05), 3, a.planner_ground)
    discs = []
    for it in filter(None, a.obstacle.split(";")):
        k, v = it.split(":")
        ox, oy, oyaw = (float(z) for z in v.split(","))
        discs += obstacle_discs(make_object(k), ox, oy, np.radians(oyaw))
    if a.plant_ground == "all":
        gp = ObjectGeometry(make_object(a.object, 0.05), 3)
        cand = []
        for p in gp.obj.parts:
            zb = p.pos[2] - p.size[2]
            cand += [[p.pos[0] + sx * p.size[0], p.pos[1] + sy * p.size[1], zb] for sx in (-1, 0, 1) for sy in (-1, 0, 1)]
        gp.ground_pts = np.array(cand)
    else:
        gp = ObjectGeometry(make_object(a.object, 0.05), int(a.plant_ground))
    plant = LCSFactory(gp, PlannerParams(**{**pp.__dict__, "dt": 0.01, "n_obstacle": 3, "n_ground": len(gp.ground_pts)}))
    plant.obstacles = discs
    ctrl = SamplingC3(geom, pp, C3Options(N=7, admm_iter=3, rho_scale=1.73),
                      ControllerParams(n_samples_c3=4, seed=a.seed, g_scale=0.1, radius_lim=(0.28, 0.78),
                                       pos_tol=0.005, ang_tol=0.05))
    if a.aware:
        ctrl.set_obstacles(discs)
    ctrl.reset_goal(np.array(a.goal[:2]), a.goal[2])
    items = []
    for it in filter(None, a.obstacle.split(";")):
        k, v = it.split(":")
        ox, oy, oyaw = (float(z) for z in v.split(","))
        items.append((k, ox, oy, np.radians(oyaw)))
    W = None
    if a.route:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts", "isaac"))
        import push_c3plus as W
        W.w_init(dict(object=a.object, mass=0.05, mu_ee=0.42, mu_ground=0.46, ee_radius=0.0088, N=7, admm=3, samples=4,
                      seed=a.seed, g_scale=0.1, aware=bool(a.aware), route=True, route_mode=a.route_mode,
                      over={"cp": {"radius_lim": (0.28, 0.78), "pos_tol": 0.005, "ang_tol": 0.05},
                            "c3": {"rho_scale": 1.73}, "pp": {}}))
        W.w_reset_goal(a.goal[:2], a.goal[2])
        ctrl = W._C["ctrl"]
    x = np.zeros(NX)
    x[IPE] = [a.start[0] - 0.12, a.start[1], 0.10]
    x[IQ] = quat_yaw(a.start[2])
    x[IPO] = [a.start[0], a.start[1], geom.h]
    t, dt, next_plan, cmd = 0.0, 0.01, 0.0, None
    K, Dd = 300.0, 2 * np.sqrt(300.0 * pp.m_ee)
    w0, min_gap = time.time(), np.inf
    while t < a.T:
        if t >= next_plan:
            if W is not None:
                r = W.w_cycle(x, t, None, None, [dict(kind=k, pos=[ox, oy, 0.0], quat_wxyz=list(quat_yaw(oyaw)))
                                                 for k, ox, oy, oyaw in items])
                if r["at_goal"]:
                    break

                class _C:
                    pass
                cmd = _C()
                cmd.t, cmd.p, cmd.f, cmd.mode, cmd.info = r["t"], r["p"], r["f"], r["mode"], dict(reason=r["reason"])
                if a.verbose and r.get("n_route") and abs(t / 0.5 - round(t / 0.5)) < 0.08:
                    print(f"    route: {r['route_left']} waypoints left, goal {np.round(ctrl.goal_xy, 3).tolist()}, "
                          f"replans {r['n_route']}", flush=True)
            else:
                if ctrl.at_goal(x):
                    break
                cmd = ctrl.step(x, t)
            next_plan = t + 0.07
        pd, ff = interp(cmd, t)
        u = K * (pd - x[IPE]) - Dd * x[IVE] + ff
        L = plant.build(x)
        lam = solve_lcp(L.F, L.E @ x + L.H @ u + L.c)
        x = L.A @ x + L.B @ u + L.D @ lam + L.d
        x[IQ] /= np.linalg.norm(x[IQ])
        min_gap = min(min_gap, min(L.phi[4:])) if len(L.phi) > 4 else min_gap
        t += dt
        if a.verbose and abs(t / 0.5 - round(t / 0.5)) < 1e-6:
            print(f"  t {t:4.1f} mode {cmd.mode:5s} box {np.round(x[IPO][:2], 3).tolist()} yaw {yaw_of(x[IQ]):+.2f} "
                  f"ee {np.round(x[IPE], 3).tolist()} obs gaps {np.round(L.phi[4:] * 1e3, 1).tolist()} "
                  f"reason {cmd.info.get('reason', '')}", flush=True)
    e = np.linalg.norm(x[IPO][:2] - np.array(a.goal[:2]))
    ea = abs((yaw_of(x[IQ]) - a.goal[2] + np.pi) % (2 * np.pi) - np.pi)
    done = W._final_err(x)[2] if W is not None else ctrl.at_goal(x)
    print(f"route {a.route} aware {a.aware} obstacle {a.obstacle} seed {a.seed}: {'REACHED' if done else 'not reached'} "
          f"t {t:.1f} s, err {e * 1e3:.1f} mm / {ea:.3f} rad, box {np.round(x[IPO][:2], 3).tolist()}, min obstacle gap "
          f"{min_gap * 1e3:.1f} mm, wall {time.time() - w0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
