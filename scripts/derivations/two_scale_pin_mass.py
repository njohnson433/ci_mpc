#!/usr/bin/env python3
"""Mass (in)dependence of full C3+ solves on the real pin LCS (c3.scale_eta, 2026-12-07).

Pin (22.6 g geometry) + one modelled neighbour, tip behind the pin at several gaps, Push Anything solver settings
(N 7, ADMM 3, rho 3, final_scaling 1000, u_lam_oo 0.5, seed_oo) and PA weights (w_Q 80 / 50). The planner model mass
(pin and neighbour, geometric inertia) is swept 5 g .. 1 kg. Reported per arm: planned pin travel along the goal
direction and planned tip travel over the horizon, and the largest plan difference (U) between masses.

The 1-D toy is exactly mass-free under the two-scale rule because its pusher is kinematic (v_p = dt u). Here the
pusher is a 57 g point mass driven by u and by the contact force, so the D rows of the pusher do not scale with the
part mass and the scaled LCS is not exactly invariant: this script measures how far from invariant it is.

    python3 scripts/derivations/two_scale_pin_mass.py
"""
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in ("ci_mpc_planner", "scripts/isaac", "scripts/real"):
    sys.path.insert(0, os.path.join(ROOT, p))
from ci_mpc_planner.c3plus.c3plus import C3Options, C3Plus  # noqa: E402
from ci_mpc_planner.c3plus.controller import ControllerParams, SamplingC3  # noqa: E402
from ci_mpc_planner.c3plus.lcs import IPE, IPO, IQ, NX, ObjectGeometry, PlannerParams, quat_yaw  # noqa: E402
from ci_mpc_planner.c3plus.objects import make_object  # noqa: E402

GOAL = np.array([0.55, 0.0])
PIN = np.array([0.50, 0.0, 0.0])            # x, y, yaw (pin long axis along y; pushed along +x)
NB = np.array([0.50, 0.035, 0.0])           # neighbour, 35 mm to the side


def build(m, gap):
    pp = PlannerParams(m_obj=m, inertia=None, mu_ee=0.2, mu_ground=0.46, ee_radius=0.00306)
    pp.n_obstacle = 0
    pp.mu_oo = 0.3
    geo = ObjectGeometry(make_object("pin", m), pp.n_ground)
    cp = dict(n_samples_c3=4, g_scale=1.0, pos_tol=0.005, ang_tol=0.2, w_Q=80.0, w_Q_pos=50.0, extra_stay=1.0, seed=1)
    c = SamplingC3(geo, pp, C3Options(), ControllerParams(**cp))
    c.set_extras([ObjectGeometry(make_object("pin", m), pp.n_ground)])
    c.reset_goal(GOAL, 0.0)
    x = np.zeros(NX + 13)
    x[IQ] = quat_yaw(PIN[2]); x[IPO] = [PIN[0], PIN[1], geo.h]
    half = 0.005                                       # pin half width across the push direction (10 mm wide)
    x[IPE] = [PIN[0] - half - 0.00306 - gap, PIN[1], 0.008]
    x[NX:NX + 4] = quat_yaw(NB[2]); x[NX + 4:NX + 7] = [NB[0], NB[1], geo.h]
    xg = c._goal_state(x)
    Q, R = c._costs(x, xg)
    return c.fac.build(x), x, Q, R, xg


def solve(m, gap, **kw):
    L, x, Q, R, xg = build(m, gap)
    o = C3Options(N=7, admm_iter=3, rho_scale=3.0, final_scaling=1000.0, u_lam_oo=0.5, seed_oo=True, **kw)
    r = C3Plus(o).solve(L, x, Q, R, Q, xg)
    X = r["X"]
    return dict(U=r["U"], P=np.c_[X[:, 0:2], X[:, 7:9]], pin=1e3 * (X[-1, 7] - X[0, 7]), tip=1e3 * (X[-1, 0] - X[0, 0]), s=r["scale"], ok=r["ok"])


def main():
    masses = [0.005, 0.0226, 0.1, 1.0]
    arms = [("heuristic s", {}), ("fixed s 0.043", dict(scale_fixed=0.043)), ("fixed s 0.4", dict(scale_fixed=0.4))]
    arms += [(f"two-scale s_eta {se}", dict(scale_eta=se)) for se in (0.043, 0.13, 0.4)]
    for gap in (0.0, 0.005):
        print(f"--- tip gap {1e3 * gap:.0f} mm; per mass: planned pin / tip travel along +x [mm]; max |d path| (tip + pin xy, all knots) vs 22.6 g [mm]")
        print("arm".ljust(22) + "".join(f"{1e3 * m:>16.1f} g" for m in masses) + "  max|dpath|")
        for name, kw in arms:
            R_ = [solve(m, gap, **kw) for m in masses]
            ref = R_[1]["P"]                       # u is a FORCE on the 57 g pusher: pushing a heavier part needs a
            du = 1e3 * max(float(np.abs(r["P"] - ref).max()) for r in R_)   # larger u, so compare the planned paths

            print(name.ljust(22) + "".join(f"{r['pin']:>9.2f}/{r['tip']:<8.2f}" for r in R_) + f"   {du:.2f}"
                  + ("" if all(r["ok"] for r in R_) else "  (QP fail)"))
    print("heuristic s per mass: " + ", ".join(f"{solve(m, 0.0)['s']:.3g}" for m in masses))


if __name__ == "__main__":
    main()
