#!/usr/bin/env python3
"""(src-pa 2026-12-03) Fixed-lag factor-graph smoother for the pushed pin's pose (the "rigorous" version of
gated_tracker.py; contact / physics constraints in the estimator as Lambert et al. 2019 arXiv 1903.03699, Yu & Rodriguez
ICRA 2018), solved as a sliding-window nonlinear least-squares problem (Gauss-Newton with re-linearised contact terms
and IRLS for the robust measurement loss; numpy, no GTSAM here).

Window: the last N samples (20 Hz). Variables: pin poses p_j = (x, y, yaw), j in the window, and the tip-to-pin offset b
(true tip = measured tip + b). Factors (sigma in brackets):
  measurement   p_j - z_j                          (0.8 mm, 0.8 mm, 0.05 rad), Huber at 2 sigma (track jumps)
  motion        p_{j+1} - p_j - s_j d_j            s_j = soft contact = sigmoid((GATE - g_j) / 1 mm) on the corrected
                                                   gap g_j; d_j = the tip's displacement INTO the pin (quasi-static);
                                                   sigma = s_j (1.5 mm, 0.08 rad) + (1 - s_j) (0.1 mm, 0.003 rad):
                                                   a pin nobody touches does not move
  no penetration  g_j >= 0                         (0.5 mm), hinge, active when violated
  contact gap   g_j = 0 while the pin moves        m_j = sigmoid((pin motion along the push - 0.5 mm) / 0.2 mm) on
                with the tip                       the CURRENT estimate (smoothed motion, not raw jitter) (1 mm)
  offset prior  b - b_prior                        (1 mm per window step; 3 mm at the start of a run)
The gap is linearised per Gauss-Newton iteration: g(p, b) ~ g0 + n . (db - dp_xy) (n = outline normal pin -> tip).
The NEWEST pose of each window is the causal estimate (what the planner would get); b is carried to the next window.
run_smoother(pd, b0) returns the same dict as gated_tracker.run_filter, so gated_tracker.py --estimator fg evaluates it
with the same metrics.
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import contact_bias as CB  # noqa: E402

N_WIN = int(os.environ.get("FG_WIN", "30"))
GATE = float(os.environ.get("FG_GATE", "0.004"))
SZ = np.array([0.0008, 0.0008, 0.05])
SC = np.array([0.0015, 0.0015, 0.08])
SF = np.array([0.0001, 0.0001, 0.003])
S_PEN, S_GAP, S_B, S_B0 = 0.0005, 0.001, 0.001, 0.003
N_GN = 3


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def solve_window(Z, T, P0, b0, b_prior, s_bp):
    """Z (n, 3) measurements, T (n, 2) measured tips (low = at push height), P0 (n, 3) init, b0 init."""
    n = len(Z)
    nv = 3 * n + 2
    P, b = P0.copy(), b0.copy()
    for _ in range(N_GN):
        g = np.zeros(n)
        nn = np.zeros((n, 2))
        for j in range(n):
            g[j], nn[j] = CB.gap_and_normal(T[j] + b, (float(P[j, 0]), float(P[j, 1]), float(P[j, 2])))
        s = sig((GATE - g) / 0.001)
        rows, rhs = [], []

        def add(coef, val, w):
            rows.append(coef * w)
            rhs.append(val * w)
        # measurements (IRLS Huber)
        for j in range(n):
            for a in range(3):
                r = (P[j, a] - Z[j, a]) / SZ[a]
                w = 1.0 if abs(r) <= 2.0 else math.sqrt(2.0 / abs(r))
                c = np.zeros(nv)
                c[3 * j + a] = 1.0 / SZ[a]
                add(c, Z[j, a] / SZ[a], w)
        # motion
        for j in range(n - 1):
            dt_ = T[j + 1] - T[j]
            vin = max(0.0, -(dt_ @ nn[j]))                    # tip displacement into the pin
            dpred = np.r_[s[j] * vin * -nn[j], 0.0]
            sg = s[j] * SC + (1 - s[j]) * SF
            for a in range(3):
                c = np.zeros(nv)
                c[3 * (j + 1) + a] = 1.0 / sg[a]
                c[3 * j + a] = -1.0 / sg[a]
                add(c, dpred[a] / sg[a], 1.0)
        # no penetration (hinge on the linearised gap) and contact-gap while moving with the tip
        for j in range(n):
            mv = 0.0
            if j > 0:
                dp = P[j, :2] - P[j - 1, :2]
                mv = sig(((dp @ -nn[j]) - 0.0005) / 0.0002) * s[j]
            for active, sgm, wgt in ((g[j] < 0, S_PEN, 1.0), (mv > 0.05, S_GAP, math.sqrt(mv))):
                if not active:
                    continue
                c = np.zeros(nv)
                c[3 * n:3 * n + 2] = nn[j] / sgm                  # d g / d b
                c[3 * j:3 * j + 2] = -nn[j] / sgm                 # d g / d p_xy
                lin0 = (nn[j] @ b - nn[j] @ P[j, :2])
                add(c, (lin0 - g[j]) / sgm, wgt)                  # target g_lin = 0
        # offset prior
        for a in range(2):
            c = np.zeros(nv)
            c[3 * n + a] = 1.0 / s_bp
            add(c, b_prior[a] / s_bp, 1.0)
        A = np.array(rows)
        y = np.array(rhs)
        x = np.linalg.lstsq(A, y, rcond=None)[0]
        P = x[:3 * n].reshape(n, 3)
        b = x[3 * n:]
        nb = np.linalg.norm(b)
        if nb > 0.008:
            b *= 0.008 / nb
    g_new, _ = CB.gap_and_normal(T[-1] + b, (float(P[-1, 0]), float(P[-1, 1]), float(P[-1, 2])))
    return P, b, float(g_new)


def run_smoother(pd, b0):
    z = np.load(os.path.join(pd, "traj.npz"), allow_pickle=True)
    t, O, Y, E, M, A = z["t"], z["obj"], np.unwrap(z["yaw"]), z["ee"], z["mode"], z["track_age"]
    if O.ndim < 2 or len(t) < 10:
        return None
    Zm = np.c_[O[:, :2], Y]
    tips = E[:, :2].astype(float)
    low = E[:, 2] < 0.015
    F, G, C, BH = [Zm[0].copy()], [np.nan], [False], [np.array(b0, float)]
    b = np.array(b0, float)
    Pw = Zm[:1].copy()
    first = True
    for k in range(1, len(t)):
        i0 = max(0, k - N_WIN + 1)
        idx = np.arange(i0, k + 1)
        # tips that are lifted cannot touch: push them far away for the contact terms
        T = tips[idx].copy()
        T[~low[idx]] = T[~low[idx]] + 1.0
        Zw = Zm[idx].copy()
        stale = A[idx] >= 0.15
        if stale.any():                                     # stale track samples: hold the previous estimate's value
            Zw[stale] = np.nan
        P0 = np.vstack([Pw[-(len(idx) - 1):], F[-1][None]])      # previous window (shifted) + newest at the last estimate
        Zf = np.where(np.isnan(Zw), P0, Zw)
        P, b, g = solve_window(Zf, T, P0, b, b, S_B0 if first else S_B)
        first = False
        Pw = P
        F.append(P[-1].copy())
        G.append(g)
        C.append(bool(low[k] and g <= GATE))
        BH.append(b.copy())
    return dict(t=t, raw=Zm, filt=np.array(F), tip=E, mode=M, age=A, contact=np.array(C), gap=np.array(G),
                b=np.array(BH), reacq=0, dur=float(t[-1] - t[0]))
