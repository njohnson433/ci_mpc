#!/usr/bin/env python3
"""H1 definitions (2026-12-09): the s each rule gives per object of the S1 object set.

Per-part rule = s = ||A|| / ||D|| of the object's own LCS (true mass, R1844 planner settings: PA weights, mu_oo 0.3,
one modelled neighbour of the same object 2 mm to the side as in decluttering, tip in contact behind the object).
Fixed = 0.4 for every object. Two-scale = s_lam per part (the same number), s_eta = 0.4.
Also the same number with a 1 kg model of the same geometry ("as if the part weighed 1 kg").

    python3 scripts/derivations/h1_scale_table.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in ("ci_mpc_planner", "scripts/isaac"):
    sys.path.insert(0, os.path.join(ROOT, p))
from ci_mpc_planner.c3plus import object_set as OS  # noqa: E402
from ci_mpc_planner.c3plus.controller import ControllerParams, SamplingC3  # noqa: E402
from ci_mpc_planner.c3plus.c3plus import C3Options  # noqa: E402
from ci_mpc_planner.c3plus.lcs import IPE, IPO, IQ, NX, ObjectGeometry, PlannerParams, quat_yaw  # noqa: E402
from ci_mpc_planner.c3plus.objects import make_object  # noqa: E402
import object_set_configs as OC  # noqa: E402


def s_rule(name, m, neighbour=True):
    o = OS.OBJECTS[name]
    pp = PlannerParams(m_obj=m, inertia=None, mu_ee=o["mu_ee"], mu_ground=OS.TABLE_MU, ee_radius=0.0031)
    pp.n_obstacle = 0
    pp.mu_oo = 0.3
    geo = ObjectGeometry(make_object(OC.kind(name), m), pp.n_ground)
    c = SamplingC3(geo, pp, C3Options(), ControllerParams(g_scale=1.0, w_Q=80.0, w_Q_pos=50.0, extra_stay=1.0, seed=1,
                                                          z_push=OS.z_push(name)))
    if neighbour:
        c.set_extras([ObjectGeometry(make_object(OC.kind(name), m), pp.n_ground)])
    c.reset_goal(np.array([0.55, 0.0]), 0.0)
    R = float(max(np.hypot(*np.asarray(p_)[:2]) for p_ in OS.footprint(name))) if hasattr(OS, "footprint") else 0.05
    x = np.zeros(NX + (13 if neighbour else 0))
    x[IQ] = quat_yaw(0.0); x[IPO] = [0.50, 0.0, geo.h]
    x[IPE] = [0.50 - R - 0.0031, 0.0, OS.z_push(name)]
    if neighbour:
        x[NX:NX + 4] = quat_yaw(0.0); x[NX + 4:NX + 7] = [0.50, 2 * R + 0.002, geo.h]
    L = c.fac.build(x)
    A, D = (L["A"], L["D"]) if isinstance(L, dict) else (L.A, L.D)
    A, D = np.asarray(A), np.asarray(D)
    if A.ndim == 3:
        A, D = A[0], D[0]
    return np.linalg.norm(A) / np.linalg.norm(D)


def main():
    print("| object | mass | per-part s (true mass) | same geometry at 1 kg | fixed | two-scale (s_lam, s_eta) | fixed / per-part |")
    print("|---|---|---|---|---|---|---|")
    for n in OS.NAMES:
        m = OS.OBJECTS[n]["mass"]
        s, s1 = s_rule(n, m), s_rule(n, 1.0)
        print(f"| {n} | {1e3 * m:g} g | {s:.2e} | {s1:.3f} | 0.4 | ({s:.2e}, 0.4) | {0.4 / s:.0f} |")


if __name__ == "__main__":
    main()
