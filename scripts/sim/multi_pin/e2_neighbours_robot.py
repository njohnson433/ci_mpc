"""E2 of docs/declutter_deep_dive.md (2026-11-25): does multi-object C3+ (neighbours as free bodies in the LCS) stop the
horizons from driving the pushed pin into neighbours, at logged robot states, on the honest model?

States: C3-mode states with the tip < 12 mm from the table of every push of the given runs (up to 6 per push), pins
= the push's summary 'others' (scan poses, static), pushed pin = tracked pose, goal = declutter target.
Configs (honest planner: quasi_dynamic + limit_surface, ls_v_nom 0.1, x_from_rollout + re-linearised, ADMM 8, N 12):
  single      the pushed pin only (what ran on the robot); neighbours checked against the plan afterwards
  multi       + the K nearest neighbours as free bodies, no stay cost (q_extra default)
  multi+stay  + a neighbour displacement cost equal per mm to the pushed pin's position cost
Metrics (exact re-linearised rollout of each plan's inputs in the multi-body model, so 'single' plans are also judged
with the neighbours present): pushed-pin progress toward the goal, min footprint gap pushed pin <-> any neighbour over
the horizon (planned single: vs static neighbours), neighbour displacement, solve time.

  python3 scripts/sim/multi_pin/e2_neighbours_robot.py [RUN ...]   (CPU only, no robot interaction)
"""
import json
import math
import os
import re
import sys
import glob

import numpy as np

R = "/home/njohnson/franka_ros2_ws/src/ci_mpc"
sys.path[:0] = [R + "/ci_mpc_planner", R + "/scripts/isaac", R + "/scripts/real"]
import push_c3plus as pc  # noqa: E402
from ci_mpc_planner import declutter as DC  # noqa: E402
from ci_mpc_planner.c3plus.c3plus import C3Options, solve_lcp  # noqa: E402
from ci_mpc_planner.c3plus.controller import ControllerParams, SamplingC3  # noqa: E402
from ci_mpc_planner.c3plus.lcs import IPE, IPO, IQ, NX, ObjectGeometry, PlannerParams, body_slices, quat_yaw  # noqa: E402
from ci_mpc_planner.c3plus.objects import make_object  # noqa: E402

K = 2
RUNS = sys.argv[1:] or ["/home/njohnson/ci_mpc_runs/real/mpc_free/pinpush_0908"]


def make(target, n_extra, stay):
    cp = dict(n_samples_c3=4, g_scale=0.1, radius_lim=(0.28, 0.78), pos_tol=0.005, ang_tol=0.2, repos_speed=0.1,
              yaw_symmetry=2 * math.pi, w_Q=8000.0, w_Q_pos=5000.0, repos_height=0.04, progress_loops=64,
              progress_drop=0.1, buffer_distance=0.010, sample_clearance=0.008, sample_parts=(0,), z_push=0.008, seed=1)
    cp.update(pc.DECLUTTER_CP)
    if stay:      # neighbour position held at its current pose with the pushed pin's position weight (x, y)
        qpos = ControllerParams().q_position
        cp.update(w_extra=cp["w_Q_pos"], q_extra=(0.0,) * 4 + (qpos[7], qpos[8], 0.0) + (0.05,) * 6)
    pp = PlannerParams(m_obj=0.0226, inertia=None, mu_ee=0.2, mu_ground=0.46, ee_radius=0.00307)
    pp.n_obstacle = 0
    pp.quasi_dynamic, pp.ground_model, pp.ls_v_nom = True, "limit_surface", 0.1
    o = C3Options(N=pc.DECLUTTER_N, admm_iter=8, rho_scale=1.73)
    o.x_from_rollout = True
    g = ObjectGeometry(make_object("pin", 0.0226), pp.n_ground)
    c = SamplingC3(g, pp, o, ControllerParams(**cp))
    if n_extra:
        c.set_extras([ObjectGeometry(make_object("pin", 0.0226), pp.n_ground) for _ in range(n_extra)])
    c.reset_goal(np.array(target[:2]), float(target[2]))
    c.mode = "c3"
    o.u_xy_max, o.u_z_max = 0.14 * pp.dt, 0.003
    c.c3.relin = c.fac.build
    return c, g


def rollout_traj(fac, x, U):
    xs = [x.copy()]
    x = x.copy()
    for u in U:
        L = fac.build(x)
        lam = solve_lcp(L.F, L.E @ x + L.H @ u + L.c)
        x = L.A @ x + L.B @ u + L.D @ lam + L.d
        for b in range(len(fac.geoms())):
            sq = body_slices(b)[0]
            x[sq] /= np.linalg.norm(x[sq])
        xs.append(x.copy())
    return xs


def yaw_q(q):
    return 2 * math.atan2(q[3], q[0])


def gap(pa, pb):
    A = np.array(DC._pin_quads([pa])).reshape(-1, 4, 2)
    B = np.array(DC._pin_quads([pb])).reshape(-1, 4, 2)
    return float(DC.poly_dist_matrix(A, B).min())


def states(run):
    out = []
    for pd in sorted([p for p in glob.glob(run + "/push_*") if re.search(r"push_\d+$", p)], key=lambda s: int(s.split("_")[-1])):
        try:
            S = json.load(open(pd + "/summary.json"))
        except OSError:
            continue
        others = [np.array(o, float) for o in (S.get("others") or [])]
        tg = (S.get("declutter") or {}).get("target")
        if not others or tg is None:
            continue
        D = [json.loads(l) for l in open(pd + "/dash.jsonl")]
        St = [d["data"] for d in D if d["type"] == "state" and d["data"].get("box") and d["data"].get("ee")]
        Pl = [d for d in D if d["type"] == "plan"]
        ix = [i for i, s in enumerate(St) if s.get("cmd_mode") == "c3" and s["ee"][2] - s["table_z"] < 0.012
              and np.linalg.norm(np.array(s["ee"][:2]) - s["box"][:2]) < 0.03]
        if not ix:
            continue
        for i in [ix[j] for j in np.linspace(0, len(ix) - 1, min(6, len(ix))).astype(int)]:
            s = St[i]
            out.append((os.path.basename(run), os.path.basename(pd), s["t"], np.array(s["box"], float),
                        np.array(s["ee"], float) - [0, 0, s["table_z"]], others, tg))
    return out


def main():
    cfgs = [("single", 0, False), ("multi", K, False), ("multi+stay", K, True)]
    rows = {n: [] for n, _, _ in cfgs}
    for run_, push, tt, pin, tip, others, tg in [s for r in RUNS for s in states(r)]:
        near = sorted(others, key=lambda o: np.hypot(*(o[:2] - pin[:2])))[:K]
        u = np.array(tg[:2]) - pin[:2]
        u /= np.linalg.norm(u)
        g0 = min(gap(pin, o) for o in near)
        line = f"{run_[-4:]} {push} t {tt:5.1f} gap now {1e3 * g0:4.1f} |"
        # judge every plan in the same multi-body model (neighbours free)
        judge, gj = make(tg, K, False)
        xj = np.zeros(NX + 13 * K)
        xj[IPE] = [tip[0], tip[1], max(tip[2], 0.008)]
        xj[IQ] = quat_yaw(pin[2])
        xj[IPO] = [pin[0], pin[1], gj.h]
        for b, o in enumerate(near):
            xj[NX + 13 * b:NX + 13 * b + 4] = quat_yaw(o[2])
            xj[NX + 13 * b + 4:NX + 13 * b + 7] = [o[0], o[1], gj.h]
        for name, nx_, stay in cfgs:
            c, g = make(tg, nx_, stay)
            x = xj[:NX + 13 * nx_].copy()
            xg = c._goal_state(x)
            Q, Rm = c._costs(x, xg)
            p = c.c3.solve(c.fac.build(x), x, Q, Rm, Q, xg)
            X, U = np.asarray(p["X"]), np.asarray(p["U"])
            # planned min gap (in the planner's own prediction; single: vs the static neighbours)
            gp = min(gap([xk[IPO][0], xk[IPO][1], yaw_q(xk[IQ])], o) for xk in X for o in near)
            T = rollout_traj(judge.fac, xj, U)        # truth in the multi-body model
            gt = min(gap([xk[IPO][0], xk[IPO][1], yaw_q(xk[IQ])], [xk[NX + 13 * b + 4], xk[NX + 13 * b + 5], yaw_q(xk[NX + 13 * b:NX + 13 * b + 4])])
                     for xk in T for b in range(K))
            prog = 1e3 * (T[-1][IPO][:2] - pin[:2]) @ u
            nbm = max(1e3 * np.linalg.norm(T[-1][NX + 13 * b + 4:NX + 13 * b + 6] - xj[NX + 13 * b + 4:NX + 13 * b + 6]) for b in range(K))
            r = dict(gp=1e3 * gp, gt=1e3 * gt, prog=prog, nb=nbm, ms=1e3 * p["time"], g0=1e3 * g0)
            rows[name].append(r)
            line += f" {name}: planned gap {r['gp']:+5.1f} true gap {r['gt']:+5.1f} prog {prog:+5.1f} nb moved {nbm:4.1f} {r['ms']:4.0f}ms |"
        print(line, flush=True)
    print(f"\nsummary over {len(rows['single'])} states (K {K}; gaps = min footprint gap pushed pin <-> neighbours over the horizon):")
    for name, rs in rows.items():
        a = {k: np.array([r[k] for r in rs]) for k in rs[0]}
        closing = a["gt"] < a["g0"] - 0.5
        print(f"  {name:10s}: true gap median {np.median(a['gt']):5.1f} mm, < 1 mm in {np.mean(a['gt'] < 1) * 100:3.0f} %, closes > 0.5 mm in "
              f"{closing.mean() * 100:3.0f} % | planned gap median {np.median(a['gp']):5.1f} | progress median {np.median(a['prog']):+5.1f} mm"
              f" | neighbour moved median {np.median(a['nb']):4.1f} max {a['nb'].max():4.1f} mm | solve median {np.median(a['ms']):4.0f} ms")


if __name__ == "__main__":
    main()
