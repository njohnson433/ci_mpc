#!/usr/bin/env python3
"""Does the optimizer CHOOSE phantom motion because it pays? (2026-11-24)

At a logged robot state, C3+ is solved normally (cold, as the controller does), then its FINAL QP is re-solved with the
same ADMM contact guess delta and weights G, but with the planned pin travel along pin -> goal at the end of the horizon
fixed to d (C3Plus.solve final_eq). For each d:
    J(d) = task(d) + penalty(d)     task = goal cost (Q, R) on the QP's own states,
                                    penalty = sum G_final (z - delta)^2 (the "fine" for breaking the contact guess)
Prediction (fine ~ a d^2, reward ~ g d): J has its minimum at d* > 0 = the chosen plan's travel, J(0) > J(d*),
and d* shrinks toward 0 (never to real sliding) as more ADMM rounds raise G.

  phantom_choice.py PUSH_DIR T [--admm 3 8 16 32] [--json out.json]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import propulsion_budget as PB  # noqa: E402
import propulsion_storyboard as SB  # noqa: E402
from ci_mpc_planner.c3plus.c3plus import solve_lcp  # noqa: E402


def curve(c, x, u_goal, n_d=13):
    o = c.c3.o
    xg = c._goal_state(x)
    Q, R = c._costs(x, xg)
    L = c.fac.build(x)
    base = c.c3.solve(L, x, Q, R, Q, xg)
    N = len(base["U"])
    nl = L.D.shape[1]
    nx = len(x)
    d_star = float((base["X"][-1, 7:9] - x[7:9]) @ u_goal)
    G = np.tile(np.r_[np.full(nl, o.g_lam), np.full(nl, o.g_eta)], N) * o.rho_scale ** o.admm_iter

    def parts(plan):
        s = plan["scale"]
        delta = np.asarray(plan["warm"][0]).reshape(N, 2, nl)
        Gf = G.reshape(N, 2, nl).copy()
        for k in range(N):
            for j in o.final_idx:
                if delta[k, 0, j] == 0:
                    Gf[k, 0, j] *= o.final_scaling
                else:
                    Gf[k, 1, j] *= o.final_scaling
        z = np.stack([np.asarray(plan["Lam"]) / s, np.asarray(plan["Eta"])], axis=1)   # Eta: solver units (any scale_eta)
        X, U = np.asarray(plan["X"]), np.asarray(plan["U"])
        task = float(sum((X[i] - xg) @ Q @ (X[i] - xg) + U[i] @ R @ U[i] for i in range(N)) + (X[N] - xg) @ Q @ (X[N] - xg))
        pen = float(np.sum(Gf * (z - delta) ** 2))
        tip = float((X[-1, 0:2] - X[0, 0:2]) @ u_goal)
        return task, pen, tip

    a = np.zeros(nx)
    a[7:9] = u_goal
    hi = max(2.2 * d_star, 0.002)
    ds = np.unique(np.r_[np.linspace(0.0, hi, n_d), d_star])
    rows = []
    for d in ds:
        p = c.c3.solve(L, x, Q, R, Q, xg, final_eq=(a, float(a @ x + d)))
        if not p["ok"]:
            continue
        task, pen, tip = parts(p)
        xr = x.copy()                                   # exact physics of this plan's inputs (frozen LCS)
        for uk in np.asarray(p["U"]):
            lt = solve_lcp(L.F, L.E @ xr + L.H @ uk + L.c)
            xr = L.A @ xr + L.B @ uk + L.D @ lt + L.d
        rows.append(dict(d=1e3 * float(d), task=task, pen=pen, J=task + pen, tip=1e3 * tip,
                         real=1e3 * float((xr[7:9] - x[7:9]) @ u_goal)))
    t0, p0 = parts(base)[:2]
    return dict(d_star=1e3 * d_star, J_star=t0 + p0, rows=rows, G_final=float(o.g_eta * o.rho_scale ** o.admm_iter))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("push")
    ap.add_argument("t", type=float)
    ap.add_argument("--admm", type=int, nargs="+", default=[8])
    ap.add_argument("--json", default="")
    ap.add_argument("--honest", action="store_true", help="also the honest stack (limit surface + exact rollout off for the probe)")
    ap.add_argument("--tight", action="store_true", help="accurate OSQP (eps 1e-9, polish, 50k iterations) for the probe")
    a = ap.parse_args()
    D = [json.loads(l) for l in open(os.path.join(a.push, "dash.jsonl"))]
    S = [d for d in D if d["type"] == "state" and d["data"].get("box") and d["data"].get("ee")]
    ts = np.array([d["ts"] - S[0]["ts"] for d in S])
    goal = np.array(S[0]["data"]["goal"][:2])
    k = int(np.searchsorted(ts, a.t) - 1)
    bx, ee = S[k]["data"]["box"], S[k]["data"]["ee"]
    x = SB.x_of(bx, ee, S[0]["data"]["table_z"])
    u = goal - np.array(bx[:2])
    u /= np.linalg.norm(u)
    out = {}
    for ad in a.admm:
        c, _ = PB.setup(os.path.join(a.push, "summary.json"), 0.0, [f"admm={ad}"])
        c.reset_goal(goal, float(S[0]["data"]["goal"][2]))
        if a.tight:
            c.c3.o.osqp = dict(c.c3.o.osqp, eps_abs=1e-9, eps_rel=1e-9, max_iter=50000, polishing=True,
                               check_termination=25)
        r = curve(c, x, u)
        out[ad] = r
        J0 = next((rw["J"] for rw in r["rows"] if rw["d"] == 0.0), float("nan"))
        print(f"ADMM {ad}: chosen plan pin travel d* = {r['d_star']:+.2f} mm, J(d*) = {r['J_star']:.0f}, J(0) = {J0:.0f} "
              f"(phantom saves {J0 - r['J_star']:.0f})")
        for rw in r["rows"]:
            print(f"   d {rw['d']:6.2f} mm | J {rw['J']:10.1f} | task {rw['task']:10.1f} | penalty {rw['pen']:9.1f} | tip {rw['tip']:+6.2f} mm")
    if a.honest:      # honest model: the FINAL QP's own states (x_from_rollout off, so J(d) is the QP's objective)
        c, _ = PB.setup(os.path.join(a.push, "summary.json"), 0.0,
                        ["pp.quasi_dynamic=True", "pp.ground_model=limit_surface", "pp.ls_v_nom=0.1", "admm=8"])
        c.reset_goal(goal, float(S[0]["data"]["goal"][2]))
        if a.tight:
            c.c3.o.osqp = dict(c.c3.o.osqp, eps_abs=1e-9, eps_rel=1e-9, max_iter=50000, polishing=True, check_termination=25)
        r = curve(c, x, u)
        out["honest"] = r
        print(f"HONEST: chosen pin travel d* = {r['d_star']:+.2f} mm, J(d*) = {r['J_star']:.0f}")
        for rw in r["rows"]:
            print(f"   d {rw['d']:6.2f} mm | J {rw['J']:10.1f} | task {rw['task']:10.1f} | penalty {rw['pen']:9.1f} | tip {rw['tip']:+6.2f} mm")
    if a.json:
        json.dump(out, open(a.json, "w"))


if __name__ == "__main__":
    main()
