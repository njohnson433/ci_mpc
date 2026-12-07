#!/usr/bin/env python3
"""One-step pusher / box check of the two-scale rule (c3.scale_eta) against Eq. (6) of the paper (korrektur/main.tex,
Sec. "A One-Step Example", Proposition 1), solved by the real C3Plus.solve.

The toy of the paper as an LCS (1-D, one step dt from rest, pusher in contact):
    x = (q, v, v_p, v_z), x0 = 0, x1 = B u + D lam + d,  lam = (lam_p, lam_+, lam_-)
    v = dt/m (lam_p + mu (lam_+ - lam_-)),  v_z = -dt g + dt/m (lam_+ + lam_-),  q = dt v,  v_p = dt u
    eta = (v - v_p, v_z + mu v, v_z - mu v)        (in x0 = 0 coordinates: eta = F lam + H u + c)
    cost Q (q - q*)^2 + Q (v_p^2 + v^2) + R u^2 + G-penalties on lam / s_lam and eta / s_eta (first QP: targets 0)
admm_iter = 0 and final_scaling = 1 make C3Plus's final QP the first QP of a solve. Eq. (6) with two scales:
alpha = G_lam / s_lam^2, beta = G_eta / s_eta^2.

    python3 scripts/derivations/two_scale_onestep.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "ci_mpc_planner"))
from types import SimpleNamespace  # noqa: E402

from ci_mpc_planner.c3plus.c3plus import C3Options, C3Plus  # noqa: E402

DT, MU, GRAV = 0.1, 0.42, 9.81
QW, RW, QSTAR = 1.0, 0.01, 0.01
G_LAM, G_ETA = 0.4, 0.2                      # C3Options defaults (w_G 0.2 x g_lambda 2 / g_eta 1)


def toy(m):
    k = DT / m
    dv = np.array([k, MU * k, -MU * k])          # v as a function of lam
    dz = np.array([0.0, k, k])                   # v_z
    D = np.vstack([DT * dv, dv, np.zeros(3), dz])
    B = np.zeros((4, 3)); B[2, 0] = DT
    d = np.array([0.0, 0.0, 0.0, -DT * GRAV])
    F = np.vstack([dv, dz + MU * dv, dz - MU * dv])
    H = np.zeros((3, 3)); H[0, 0] = -DT
    c = np.array([0.0, -DT * GRAV, -DT * GRAV])
    return SimpleNamespace(A=np.eye(4), B=B, D=D, d=d, E=np.zeros((3, 4)), F=F, H=H, c=c, phi=None, kinds=None)


def solve(m, scale_fixed=0.0, scale_eta=0.0):
    o = C3Options(N=1, admm_iter=0, final_scaling=1.0, final_idx=(0,), g_lam=G_LAM, g_eta=G_ETA, scale_lcs=True,
                  scale_fixed=scale_fixed, scale_eta=scale_eta, u_lam_oo=0.0)
    o.osqp = dict(o.osqp, eps_abs=1e-10, eps_rel=1e-10, max_iter=200000, polishing=True)
    QN = np.diag([QW, QW, QW, 0.0])
    r = C3Plus(o).solve(toy(m), np.zeros(4), QN, RW * np.eye(3), QN, np.array([QSTAR, 0, 0, 0]))
    return float(r["X"][1, 1]), float(r["scale"]), float(r["scale_eta"])


def eq6(m, s_lam, s_eta):
    ap = at = G_LAM / s_lam ** 2
    bp = bt = G_ETA / s_eta ** 2
    cF = ap * at / (at + 2 * MU ** 2 * ap)
    Qp = QW + RW / DT ** 2
    cp = bp * Qp / (Qp + bp)
    return QW * DT * QSTAR / (QW * (1 + DT ** 2) + 2 * MU ** 2 * bt + cF * m ** 2 / DT ** 2 + cp)


def main():
    masses = [0.005, 0.0226, 0.1, 0.3, 1.0]
    arms = [("heuristic s (single)", {}), ("fixed s 0.043", dict(scale_fixed=0.043)),
            ("fixed s 0.4", dict(scale_fixed=0.4))]
    for se in (0.043, 0.13, 0.4):
        arms.append((f"two-scale s_eta {se}", dict(scale_eta=se)))
    print(f"dt {DT}, mu {MU}, Q {QW}, R {RW}, q* {QSTAR}, G_lam {G_LAM}, G_eta {G_ETA}")
    print("v* [mm/s] from C3Plus.solve (first QP) | max rel. error vs Eq. (6) | max/min over mass")
    print("arm".ljust(24) + "".join(f"{1e3 * m:>10.1f} g" for m in masses) + "   err      max/min")
    for name, kw in arms:
        vs, err = [], 0.0
        for m in masses:
            v, sl, se = solve(m, **kw)
            ref = eq6(m, sl, se)
            vs.append(v)
            err = max(err, abs(v - ref) / abs(ref))
        print(name.ljust(24) + "".join(f"{1e3 * v:>12.4g}" for v in vs) + f"   {err:.1e}  {max(vs) / min(vs):.4g}")
    print("s_lam (heuristic) per mass: " + ", ".join(f"{solve(m)[1]:.3g}" for m in masses))


if __name__ == "__main__":
    main()
