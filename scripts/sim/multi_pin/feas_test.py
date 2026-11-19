"""Is the QP really infeasible with a 2nd body? Build the exact-LCP rollout (Lemke per knot, u = gravity hold of the
pusher) as a candidate z and check every QP constraint row (equalities + bounds, lam >= 0)."""
import sys, os, math, numpy as np
exec(open('fix_test.py').read().split('import time')[0])
from ci_mpc_planner.c3plus.c3plus import solve_lcp
import scipy.sparse as sp
for name, multi in (("single", 0), ("FAR", 2), ("near", 1)):
    c, g = make(min(multi, 1), "all", 12, 8, 1.73)
    x = np.zeros(NX); x[IQ] = quat_yaw(pin[2]); x[IPO] = [pin[0], pin[1], g.h]
    x[IPE] = [pin[0] - 0.03, pin[1], 0.03]                     # pusher away from everything
    if multi:
        nb_ = near if multi == 1 else np.array([pin[0] + 0.12, pin[1] + 0.12, 0.3])
        xs = np.zeros(NX + 13); xs[:NX] = x; xs[NX:NX + 4] = quat_yaw(nb_[2]); xs[NX + 4:NX + 7] = [nb_[0], nb_[1], g.h]
        c.set_extras([g]); x = xs
    L = c.fac.build(x)
    s = np.linalg.norm(L.A) / np.linalg.norm(L.D)
    u = np.array([0.0, 0.0, c.pp.m_ee * 9.81])
    # exact rollout with the FROZEN LCS (as the QP), N knots
    N = 12; X = [x]; LAM = []; ETA = []; ok = True
    for k in range(N):
        lam = solve_lcp(L.F, L.E @ X[-1] + L.H @ u + L.c)
        if lam is None: ok = False; break
        eta = L.E @ X[-1] + L.F @ lam + L.H @ u + L.c
        LAM.append(lam); ETA.append(eta); X.append(L.A @ X[-1] + L.B @ u + L.D @ lam + L.d)
    X = np.array(X)
    print(f"{name:6s}: LCS scale {s:.5f}; frozen-LCS rollout ok {ok}; min lam {min(l.min() for l in LAM):.2e}, "
          f"min eta {min(e.min() for e in ETA):.2e}, max |lam*eta| {max(np.abs(l * e).max() for l, e in zip(LAM, ETA)):.2e}; "
          f"pin drift {1e3*np.linalg.norm(X[-1, 7:9]-X[0, 7:9]):.2f} mm, pin z {1e3*X[-1, 9]:.2f} mm" +
          (f", neighbour drift {1e3*np.linalg.norm(X[-1, NX+4:NX+6]-X[0, NX+4:NX+6]):.2f} mm z {1e3*X[-1, NX+6]:.2f}" if multi else ""))
