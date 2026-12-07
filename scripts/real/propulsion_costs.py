#!/usr/bin/env python3
"""Cost landscape of one C3+ solve (2026-11-24): why not pushing is cost-optimal for the planner.

cost_info(c, x, u_goal) re-solves C3+ at state x and compares
  planner's objective (the final QP's objective = task cost + ADMM consensus penalty to the projection target delta,
  final weights G rho^admm with x final_scaling on the pusher edges, as c3plus.py):
    - the chosen plan (its own, phantom states)
    - physically consistent constant pushes (tip force F along the goal, F in FGRID; states / lam / eta from the exact LCP)
  true task cost (same Q / R, states from the exact LCP of the frozen LCS):
    - the chosen plan's inputs
    - the same constant pushes (best of the grid)
  python3 propulsion_costs.py PUSH_DIR T     -> prints the table for the logged state at time T
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ci_mpc_planner.c3plus.c3plus import solve_lcp  # noqa: E402

FGRID = [0.0, 0.02, 0.05, 0.08, 0.10, 0.11, 0.13, 0.16, 0.20, 0.30]     # [N]


def cost_info(c, x, u_goal):
    o = c.c3.o
    xg = c._goal_state(x)
    Q, R = c._costs(x, xg)
    L = c.fac.build(x)
    _, plan = c._evaluate(x, Q, R, xg)
    N = len(plan["U"])
    nl = L.D.shape[1]
    s = plan["scale"]
    s_e = plan.get("scale_eta", s)                 # two-scale rule (c3.scale_eta): eta in units of 1 / s_e
    G = np.tile(np.r_[np.full(nl, o.g_lam), np.full(nl, o.g_eta)], N) * o.rho_scale ** o.admm_iter
    delta = np.asarray(plan["warm"][0]).reshape(N, 2, nl)
    Gf = G.reshape(N, 2, nl).copy()
    for k in range(N):
        for j in o.final_idx:
            if delta[k, 0, j] == 0:
                Gf[k, 0, j] *= o.final_scaling
            else:
                Gf[k, 1, j] *= o.final_scaling

    def task(X, U):
        return float(sum((X[i] - xg) @ Q @ (X[i] - xg) + U[i] @ R @ U[i] for i in range(N)) + (X[N] - xg) @ Q @ (X[N] - xg))

    def penalty(Lam, Eta):
        z = np.stack([np.asarray(Lam) / s, np.asarray(Eta) / s_e], axis=1)
        return float(np.sum(Gf * (z - delta) ** 2))

    def rollout(U):
        X, Lm, Et, xr = [x.copy()], [], [], x.copy()
        for u in U:
            lt = solve_lcp(L.F, L.E @ xr + L.H @ u + L.c)
            Et.append(L.E @ xr + L.F @ lt + L.H @ u + L.c)
            Lm.append(lt)
            xr = L.A @ xr + L.B @ u + L.D @ lt + L.d
            X.append(xr.copy())
        return np.array(X), np.array(Lm), np.array(Et)

    Xp, Up = np.asarray(plan["X"]), np.asarray(plan["U"])
    out = dict(qp_plan=task(Xp, Up) + penalty(plan["Lam"], np.asarray(plan["Eta"]) * s_e), qp_plan_task=task(Xp, Up),
               true_plan=task(rollout(Up)[0], Up))
    grid = []
    for F in FGRID:
        U = np.tile(np.r_[F * u_goal, c.pp.m_ee * 9.81], (N, 1))
        X_, L_, E_ = rollout(U)
        grid.append((F, float((X_[-1, 7:9] - x[7:9]) @ u_goal), task(X_, U), task(X_, U) + penalty(L_, E_)))
    out["grid"] = grid
    out["qp_phys_min"] = min(g[3] for g in grid)
    out["true_best"] = min(g[2] for g in grid)
    out["true_best_F"] = min(grid, key=lambda g: g[2])[0]
    return out


def main():
    import math
    import propulsion_budget as PB
    import propulsion_storyboard as SB
    pdir, T = sys.argv[1], float(sys.argv[2])
    D = [json.loads(l) for l in open(os.path.join(pdir, "dash.jsonl"))]
    S = [d for d in D if d["type"] == "state" and d["data"].get("box") and d["data"].get("ee")]
    ts = np.array([d["ts"] - S[0]["ts"] for d in S])
    goal = np.array(S[0]["data"]["goal"][:2])
    c, _ = PB.setup(os.path.join(pdir, "summary.json"))
    c.reset_goal(goal, float(S[0]["data"]["goal"][2]))
    k = int(np.searchsorted(ts, T) - 1)
    bx, ee = S[k]["data"]["box"], S[k]["data"]["ee"]
    u = goal - np.array(bx[:2])
    u /= np.linalg.norm(u)
    r = cost_info(c, SB.x_of(bx, ee, S[0]["data"]["table_z"]), u)
    print(f"planner objective: chosen plan {r['qp_plan']:.0f} (task {r['qp_plan_task']:.0f}); best physical push "
          f"{r['qp_phys_min']:.0f}  |  true cost: chosen plan {r['true_plan']:.0f}; best push {r['true_best']:.0f} "
          f"(F {1e3 * r['true_best_F']:.0f} mN)")
    for F, tr, tk, qp in r["grid"]:
        print(f"  F {1e3 * F:5.0f} mN: pin {1e3 * tr:+8.2f} mm, true {tk:12.0f}, planner {qp:14.0f}")
    _ = math


if __name__ == "__main__":
    main()
