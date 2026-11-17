#!/usr/bin/env python3
"""Where does "the planned cube moves 2-3x farther than the pusher" come from? (src-eb, 2026-11-17)

Re-runs the C3+ planner offline on states logged by a real run (dash.jsonl, c3 mode) with the run's own planner settings,
and compares over the first K knots of each plan:
  relaxed  the C3 solution X (ADMM: complementarity only approximately enforced) - what the runner logs and executes
  rollout  the same plan simulated on the fine LCS with an exact LCP per step (the planner's own candidate scoring)
  pusher   the planned pusher motion
If the rollout cube moves much less than the relaxed one, the planner's plan relies on contact forces the exact model
does not produce (relaxation); if both overshoot the pusher, the LCS model itself is off.
Usage: plan_vs_rollout.py RUN_DIR [--n 25] [--k 3]"""
import argparse, ast, json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "isaac"))
import push_c3plus as pc  # noqa: E402
from lcs import IPE, IPO, IVE  # noqa: E402
from c3plus import solve_lcp  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--set", action="append", default=[], help="extra planner setting cp.X=V / c3.X=V / pp.X=V")
    ap.add_argument("--admm", type=int, default=0, help="ADMM iterations (0 = the run's)")
    ap.add_argument("--N", type=int, default=0, help="horizon knots (0 = the run's)")
    a = ap.parse_args()
    S = json.load(open(os.path.join(a.run, "summary.json")))
    A = S["args"]
    over = {"cp": {}, "c3": {}, "pp": {}}
    for s in S["planner_sets"] + a.set:
        k, v = s.split("=", 1)
        g, n = k.split(".", 1)
        over[g][n] = ast.literal_eval(v)
    cfg = dict(object=A["object"], mass=A["mass"], mu_ee=A["mu_ee"], mu_ground=A["mu_ground"], ee_radius=A["ee_radius"],
               N=a.N or A["N"], admm=a.admm or A["admm"], samples=A["samples"], seed=A["seed"], g_scale=A["g_scale"], over=over,
               aware=False, route=False, route_mode="pose", multi=0, table_z=S["table_z"])
    pc.w_init(cfg)
    c = pc._C["ctrl"]
    tz = S["table_z"]
    st = [json.loads(l)["data"] for l in open(os.path.join(a.run, "dash.jsonl")) if '"state"' in l[:40]]
    goal = st[0]["goal"]
    pc.w_reset_goal(goal[:2], goal[2])
    # c3-mode samples with the pusher low and near the box
    sel = [i for i in range(1, len(st)) if st[i].get("cmd_mode") == "c3" and st[i]["ee"][2] < 0.045
           and np.linalg.norm(np.subtract(st[i]["ee"][:2], st[i]["box"][:2])) < 0.05]
    sel = sel[:: max(1, len(sel) // a.n)][: a.n]
    rel, rol, pus, lam_gap, solve_ms = [], [], [], [], []
    for i in sel:
        s, s0 = st[i], st[i - 1]
        dt = max(s["t"] - s0["t"], 1e-3)
        x = np.zeros(19)
        x[0:3] = np.array(s["ee"]) - [0, 0, tz]
        yaw = s["box"][2]
        x[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        x[7:9] = s["box"][:2]
        x[9] = 0.025
        x[10:13] = (np.array(s["ee"]) - np.array(s0["ee"])) / dt
        xg = c._goal_state(x)
        Q, R = c._costs(x, xg)
        L = c.fac.build(x)
        import time as _t
        t0 = _t.perf_counter()
        plan = c.c3.solve(L, x, Q, R, Q, xg)
        solve_ms.append(1e3 * (_t.perf_counter() - t0))
        if not plan["ok"]:
            continue
        X = np.asarray(plan["X"])
        # exact rollout (controller._rollout_cost without the cost)
        Lf = c.fac_fine.build(x)
        Xp, Up = plan["X_full"], plan["U_full"]
        kp, kd = np.array(c.cp.kp_roll), np.array(c.cp.kd_roll)
        xr = Xp[0].copy()
        traj = [xr.copy()]
        for kk in range(len(Up)):
            for _ in range(c.cp.roll_resolution):
                u = kp * (Xp[kk][IPE] - xr[IPE]) + kd * (Xp[kk][IVE] - xr[IVE]) + Up[kk]
                lam = solve_lcp(Lf.F, Lf.E @ xr + Lf.H @ u + Lf.c)
                xr = Lf.A @ xr + Lf.B @ u + Lf.D @ lam + Lf.d
            traj.append(xr.copy())
        K = a.k
        rel.append(np.linalg.norm(X[K, 7:9] - X[0, 7:9]))
        rol.append(np.linalg.norm(traj[K][7:9] - traj[0][7:9]))
        pus.append(np.linalg.norm(X[K, 0:2] - X[0, 0:2]))
    rel, rol, pus = (np.array(v) * 1e3 for v in (rel, rol, pus))
    print(f"{os.path.basename(a.run)}: {len(rel)} c3 states, over {a.k} knots ({a.k * 0.075:.3f} s), median [p90]:")
    print(f"  planned pusher motion        {np.median(pus):6.1f} [{np.percentile(pus, 90):5.1f}] mm")
    print(f"  cube, relaxed C3 plan        {np.median(rel):6.1f} [{np.percentile(rel, 90):5.1f}] mm   (logged / executed)")
    print(f"  cube, exact-contact rollout  {np.median(rol):6.1f} [{np.percentile(rol, 90):5.1f}] mm")
    print(f"  one C3 solve {np.median(solve_ms):.0f} ms (median, this machine, 1 thread)")
    print(f"  relaxed / pusher {np.median(rel / np.maximum(pus, 0.1)):.2f}, rollout / pusher {np.median(rol / np.maximum(pus, 0.1)):.2f}")


if __name__ == "__main__":
    main()
