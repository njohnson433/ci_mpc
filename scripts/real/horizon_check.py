#!/usr/bin/env python3
"""Would a longer horizon stop the planner abandoning a working push? (src-eb, 2026-11-17)

At every 'cheaper sample' switch of real runs, re-scores the candidates the planner had (logged positions) on the logged
state, with the run's planner settings and N = 7 (as run) vs a longer N, and splits the current push's rollout cost into
position / orientation / other terms. Ratio = best other candidate / current push (the switch fires below ~0.3).
Usage: horizon_check.py RUN_DIR [RUN_DIR ...] [--N 14]"""
import argparse, ast, json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "isaac"))
import push_c3plus as pc  # noqa: E402
from lcs import IPE, IPO, IQ, IVE  # noqa: E402
from c3plus import solve_lcp  # noqa: E402


def make(S, N):
    A = S["args"]
    over = {"cp": {}, "c3": {}, "pp": {}}
    for s in S["planner_sets"]:
        k, v = s.split("=", 1)
        g, n = k.split(".", 1)
        over[g][n] = ast.literal_eval(v)
    cfg = dict(object=A["object"], mass=A["mass"], mu_ee=A["mu_ee"], mu_ground=A["mu_ground"], ee_radius=A["ee_radius"],
               N=N, admm=A["admm"], samples=A["samples"], seed=A["seed"], g_scale=A["g_scale"], over=over,
               aware=False, route=False, route_mode="pose", multi=0, table_z=S["table_z"])
    pc.w_init(cfg)
    return pc._C["ctrl"], over


def rollout(c, x, plan):
    Lf = c.fac_fine.build(x)
    Xp, Up = plan["X_full"], plan["U_full"]
    kp, kd = np.array(c.cp.kp_roll), np.array(c.cp.kd_roll)
    xr = Xp[0].copy()
    tr = [xr.copy()]
    for k in range(len(Up)):
        for _ in range(c.cp.roll_resolution):
            u = kp * (Xp[k][IPE] - xr[IPE]) + kd * (Xp[k][IVE] - xr[IVE]) + Up[k]
            lam = solve_lcp(Lf.F, Lf.E @ xr + Lf.H @ u + Lf.c)
            xr = Lf.A @ xr + Lf.B @ u + Lf.D @ lam + Lf.d
        tr.append(xr.copy())
    return np.array(tr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--N", type=int, default=14)
    a = ap.parse_args()
    res = {7: [], a.N: []}
    for run in a.runs:
        S = json.load(open(os.path.join(run, "summary.json")))
        D = [json.loads(l) for l in open(os.path.join(run, "dash.jsonl"))]
        st = [d["data"] for d in D if d["type"] == "state"]
        off = np.median([s["wall"] - s["t"] for s in st])
        sw = np.array([s["wall"] for s in st])
        sw_events = [d["data"] for d in D if d["type"] == "plan" and d["data"]["reason"] == "cheaper sample"]
        goal = st[0]["goal"]
        tz = S["table_z"]
        for N in (7, a.N):
            c, over = make(S, N)
            pc.w_reset_goal(goal[:2], goal[2])
            zp = over["cp"]["z_push"]
            for ev in sw_events:
                i = int(np.clip(np.searchsorted(sw, ev["t"]), 1, len(sw) - 1))
                s, s0 = st[i], st[i - 1]
                x = np.zeros(19)
                x[0:3] = np.array(s["ee"]) - [0, 0, tz]
                yaw = s["box"][2]
                x[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
                x[7:9] = s["box"][:2]
                x[9] = s["half"][2] if "half" in s else 0.025
                x[10:13] = (np.array(s["ee"]) - np.array(s0["ee"])) / max(s["t"] - s0["t"], 1e-3)
                xg = c._goal_state(x)
                Q, R = c._costs(x, xg)
                costs, parts = [], None
                for j, cd in enumerate(ev["cands"]):
                    xs = x.copy()
                    if j > 0:
                        xs[IPE] = [cd[0], cd[1], zp]
                    cost, plan = c._evaluate(xs, Q, R, xg)
                    costs.append(cost)
                    if j == 0 and np.isfinite(cost):
                        tr = rollout(c, xs, plan)
                        e = tr - xg
                        Qo = Q.copy()
                        Qo[0:3, 0:3] = 0
                        Qo[10:13, 10:13] = 0
                        pos = sum(float(ei[7:10] @ Qo[7:10, 7:10] @ ei[7:10]) for ei in e)
                        rot = sum(float(ei[3:7] @ Qo[3:7, 3:7] @ ei[3:7]) for ei in e)
                        parts = (pos, rot, float(sum(ei @ Qo @ ei for ei in e)) - pos - rot,
                                 float(np.linalg.norm(tr[-1][7:9] - tr[0][7:9]) * 1e3),
                                 float(np.linalg.norm(tr[-1][7:9] - np.array(goal[:2])) - np.linalg.norm(tr[0][7:9] - np.array(goal[:2]))) * 1e3)
                cur = costs[0]
                best = min(v for v in costs[1:] if np.isfinite(v)) if any(np.isfinite(v) for v in costs[1:]) else np.inf
                res[N].append((os.path.basename(run), ev["t"] - off, cur, best, best / cur if cur > 0 else np.nan, parts))
    print(f"{'run':12s} {'t':>6s} | {'N=7 cur':>8s} {'best':>7s} {'ratio':>5s} | {f'N={a.N} cur':>9s} {'best':>7s} {'ratio':>5s} | current push (N={a.N}): pos / rot / other cost, cube moved, err change")
    for r7, rN in zip(res[7], res[a.N]):
        p = rN[5]
        ps = f"{p[0]:7.0f} / {p[1]:6.0f} / {p[2]:5.0f}, {p[3]:5.1f} mm, {p[4]:+6.1f} mm" if p else "-"
        print(f"{r7[0]:12s} {r7[1]:6.1f} | {r7[2]:8.1f} {r7[3]:7.1f} {r7[4]:5.2f} | {rN[2]:9.1f} {rN[3]:7.1f} {rN[4]:5.2f} | {ps}")


if __name__ == "__main__":
    main()
