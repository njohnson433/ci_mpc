#!/usr/bin/env python3
"""Candidate ranking vs planner model mass (c3.scale_eta follow-up, 2026-12-08).

Closed loop (Isaac S1) two-scale arms differ by model mass (22.6 g 55 % vs 1 kg 72 % at s_eta 0.4) although the
first-QP / ADMM paths are mass-free to < 0.6 mm (two_scale_pin_mass.py). The executed command is the planned pusher
path only (--ff-force off), predict_x0 is kinematic, so the remaining mass-dependent stage is the candidate ranking:
SamplingC3._evaluate = C3+ plan + cost_roll, a fine-LCS rollout with u = kp (p_plan - p) + kd (v_plan - v) + u_plan
(kp 100 N/m on the 57 g pusher). Same scene as two_scale_pin_mass.py; candidates = tip on a ring around the pin.
Per candidate: planned pin travel (plan), rollout pin travel, cost_roll; then the ranking at 22.6 g vs 1 kg.

    python3 scripts/derivations/two_scale_rank_mass.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import two_scale_pin_mass as T  # noqa: E402
from ci_mpc_planner.c3plus.c3plus import C3Options  # noqa: E402
from ci_mpc_planner.c3plus.controller import ControllerParams, SamplingC3  # noqa: E402
from ci_mpc_planner.c3plus.lcs import IPE, IPO, IQ, NX, ObjectGeometry, PlannerParams, quat_yaw  # noqa: E402
from ci_mpc_planner.c3plus.c3plus import solve_lcp  # noqa: E402
from ci_mpc_planner.c3plus.objects import make_object  # noqa: E402


def setup(m, kw):
    pp = PlannerParams(m_obj=m, inertia=None, mu_ee=0.2, mu_ground=0.46, ee_radius=0.00306)
    pp.n_obstacle = 0
    pp.mu_oo = 0.3
    geo = ObjectGeometry(make_object("pin", m), pp.n_ground)
    o = C3Options(N=7, admm_iter=3, rho_scale=3.0, final_scaling=1000.0, u_lam_oo=0.5, seed_oo=True, **kw)
    cp = dict(n_samples_c3=4, g_scale=1.0, pos_tol=0.005, ang_tol=0.2, w_Q=80.0, w_Q_pos=50.0, extra_stay=1.0, seed=1,
              eval_workers=0)
    c = SamplingC3(geo, pp, o, ControllerParams(**{k: v for k, v in cp.items() if k in ControllerParams.__dataclass_fields__}))
    c.set_extras([ObjectGeometry(make_object("pin", m), pp.n_ground)])
    c.reset_goal(T.GOAL, 0.0)
    x = np.zeros(NX + 13)
    x[IQ] = quat_yaw(T.PIN[2]); x[IPO] = [T.PIN[0], T.PIN[1], geo.h]
    x[NX:NX + 4] = quat_yaw(T.NB[2]); x[NX + 4:NX + 7] = [T.NB[0], T.NB[1], geo.h]
    return c, x, geo


def cands(x):
    out = []
    for ang in np.deg2rad([180, 160, 200, 135, 225, 90, 270]):      # tip direction from the pin centre (180 = behind)
        r = 0.005 + 0.00306 + 0.001 if abs(np.cos(ang)) > 0.7 else 0.04 + 0.00306 + 0.001   # pin 10 x 80 mm
        xs = x.copy()
        xs[IPE] = [x[IPO][0] + r * np.cos(ang), x[IPO][1] + r * np.sin(ang), 0.008]
        out.append((int(round(np.rad2deg(ang))), xs))
    return out


def roll_pin(c, x0, plan):
    """pin x travel of the cost_roll rollout (same loop as SamplingC3._rollout_cost)."""
    cp, L = c.cp, c.fac_fine.build(x0)
    Xp, Up = plan["X_full"], plan["U_full"]
    x = Xp[0].copy()
    for i in range(len(Up)):
        for _ in range(cp.roll_resolution):
            u = np.array(cp.kp_roll) * (Xp[i][IPE] - x[IPE]) + np.array(cp.kd_roll) * (Xp[i][IVE] - x[IVE]) + Up[i]
            lam = solve_lcp(L.F, L.E @ x + L.H @ u + L.c)
            x = L.A @ x + L.B @ u + L.D @ lam + L.d
    return 1e3 * (x[IPO][0] - x0[IPO][0]), 1e3 * (x[IPE][0] - x0[IPE][0])


from ci_mpc_planner.c3plus.lcs import IVE  # noqa: E402


def main():
    arms = [("fixed s 0.4", dict(scale_fixed=0.4)), ("two-scale s_eta 0.4", dict(scale_fixed=0.0, scale_eta=0.4)),
            ("heuristic s", dict(scale_fixed=0.0))]
    for name, kw in arms:
        print(f"=== {name}: per candidate angle  plan pin dx / rollout pin dx / rollout tip dx [mm], cost_roll")
        ranks = {}
        for m in (0.0226, 1.0):
            c, x, _ = setup(m, kw)
            xg = c._goal_state(x)
            Q, R = c._costs(x, xg)
            rows = []
            for ang, xs in cands(x):
                cost, plan = c._evaluate(xs, Q, R, xg)
                if not np.isfinite(cost):
                    rows.append((ang, np.nan, np.nan, np.nan, np.inf)); continue
                rp, rt = roll_pin(c, xs, plan)
                rows.append((ang, 1e3 * (plan["X"][-1, 7] - plan["X"][0, 7]), rp, rt, cost))
            ranks[m] = [r[0] for r in sorted(rows, key=lambda r: r[4])]
            print(f"  m {1e3 * m:6.1f} g: " + "  ".join(f"{a:>4}: {p:5.1f}/{q:5.1f}/{t:5.1f} {cst:8.3g}" for a, p, q, t, cst in rows))
        print(f"  ranking 22.6 g {ranks[0.0226]}  |  1 kg {ranks[1.0]}")


if __name__ == "__main__":
    main()
