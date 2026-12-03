#!/usr/bin/env python3
"""(src-pa 2026-12-03) Does a QUASI-STATIC pushing rule predict the real pin better than the planner's LCS?

Windows: model_fit.py's 0.3 s C3 windows (fit_all.json), tip path re-read from traj.npz. Predictors, all driven by
the measured tip path (6 steps of 50 ms), pin starting at the tracked pose:
  lcs     the planner's LCS with the tip prescribed (residual_replay.predict, theta 0) = "fixed model" (7.0 mm^2)
  qs_trans  the pin centre follows the tip's displacement INTO the pin (normal component), no rotation
  qs_cone   quasi-static pusher-slider (Mason; Lynch & Mason 1996; Hogan & Rodriguez 2016): ellipsoidal limit surface
            about the pin origin, V ~ diag(1, 1, 1/c^2) F, c = mean |r| over the 39 x 10 mm footprint (uniform
            pressure), tip friction mu 0.2; sticking inside the motion cone, sliding on its edge otherwise; the tip's
            normal approach speed sets the magnitude.  (A diagnostic predictor, not a planner model.)
Contact: measured tip-outline gap <= 0 (the tip radius is in the gap); variant "+b": tip corrected by the causal
session offset (contact_bias, earlier pushes of the run).
Scores (xy + yaw arc at 19.5 mm, mm^2): all windows and windows with real motion >= 2 mm; recall / precision of
">= 2 mm"; on moving windows the angle between predicted and real displacement.

    qs_compare.py fit_all.json
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
import contact_bias as CB  # noqa: E402
import residual_replay as RR  # noqa: E402

MU_TIP = 0.2
HL, HW = 0.0195, 0.005
_xs, _ys = np.meshgrid(np.linspace(-HL, HL, 79), np.linspace(-HW, HW, 21))
C_LS = float(np.mean(np.hypot(_xs, _ys)))


def step_qs(pose, tip0, tip1, mode):
    g, n_out = CB.gap_and_normal(tip1.astype(float), tuple(pose))
    if g > 0:
        return pose
    dv = tip1 - tip0
    n_in = -n_out
    vn = dv @ n_in
    if vn <= 0:
        return pose
    if mode == "trans":
        p = pose.copy()
        p[:2] += vn * n_in
        return p
    d = DCdist(tip1, pose)
    cpt = tip1 - d * n_out                               # contact point on the outline (world)
    c, s = math.cos(pose[2]), math.sin(pose[2])
    Rw = np.array([[c, -s], [s, c]])
    pb = Rw.T @ (cpt - pose[:2])                         # contact point, body frame (origin = pin origin ~ COM)
    nb = Rw.T @ n_in
    tb = np.array([-nb[1], nb[0]])
    vb = Rw.T @ dv
    A = np.diag([1.0, 1.0, 1.0 / C_LS ** 2])
    Jc = np.array([[1.0, 0.0, -pb[1]], [0.0, 1.0, pb[0]]])   # twist -> contact point velocity
    Jf = Jc.T                                                # contact force -> wrench (fx, fy, px fy - py fx)
    K = Jc @ A @ Jf
    f = np.linalg.solve(K, vb)                               # sticking: contact point moves with the tip
    fn, ft = f @ nb, f @ tb
    if fn > 0 and abs(ft) <= MU_TIP * fn:
        V = A @ Jf @ f
    else:
        fe = nb + math.copysign(MU_TIP, ft) * tb             # sliding: force on the friction-cone edge
        Ve = A @ Jf @ fe
        vn_e = (Jc @ Ve) @ nb
        if vn_e <= 1e-12:
            return pose
        V = Ve * ((vb @ nb) / vn_e)
    p = pose.copy()
    p[:2] += Rw @ V[:2]
    p[2] += V[2]
    return p


def DCdist(tip, pose):
    from ci_mpc_planner import declutter as DC
    return DC.point_outline_dist(tip.astype(float), tuple(pose))


def main():
    d = json.load(open(sys.argv[1]))
    W = d["windows"]
    fac, geo, pp = RR.make_fac()
    cache, bsess = {}, {}
    rows = []
    for k, w in enumerate(W):
        pd = w["pd"]
        if pd not in cache:
            cache[pd] = np.load(os.path.join(pd, "traj.npz"), allow_pickle=True)["ee"]
        E = cache[pd]
        tip = E[w["i"]:w["i"] + 7].astype(float)
        run = os.path.dirname(pd)
        if pd not in bsess:                                  # causal session offset: events of earlier pushes
            import glob
            import re
            pn = int(re.findall(r"\d+$", pd)[0])
            ev = []
            for q in glob.glob(os.path.join(run, "push_*")):
                if re.search(r"push_\d+$", q) and int(re.findall(r"\d+$", q)[0]) < pn and os.path.exists(os.path.join(q, "traj.npz")):
                    ev += CB.events_of(q)
            bsess[pd] = CB.solve(ev, "world") if len(ev) >= 6 else np.zeros(2)
        o = np.array(w["o"], float)
        real = np.array(w["real"], float)
        out = dict(real=real)
        out["lcs"] = np.array(RR.predict(fac, geo, pp, list(o), tip, w["nb"], np.zeros(RR.NTH)))
        for lab, b in (("", np.zeros(2)), ("+b", bsess[pd])):
            for mode in ("trans", "cone"):
                p = o.copy()
                for j in range(6):
                    p = step_qs(p, tip[j, :2] + b, tip[j + 1, :2] + b, mode)
                out[f"qs_{mode}{lab}"] = p - o
        rows.append(out)
        if k % 500 == 0:
            print(f"  {k} / {len(W)}", flush=True)

    def sc(X):
        X = np.array(X, float) * 1e3
        X[:, 2] = ((X[:, 2] / 1e3 + np.pi) % (2 * np.pi) - np.pi) * 1e3 * 0.0195
        return X
    R = sc([r["real"] for r in rows])
    mv = np.linalg.norm(R[:, :2], axis=1)
    m = mv >= 2
    print(f"{len(R)} windows, {m.sum()} with real motion >= 2 mm; no-motion MSE all {np.mean(np.linalg.norm(R, axis=1) ** 2):.1f}, moving {np.mean(np.linalg.norm(R[m], axis=1) ** 2):.1f}")
    for key in ("lcs", "qs_trans", "qs_cone", "qs_trans+b", "qs_cone+b"):
        P = sc([r[key] for r in rows])
        e = np.linalg.norm(P - R, axis=1) ** 2
        pm = np.linalg.norm(P[:, :2], axis=1)
        tp = np.sum((pm >= 2) & m)
        both = m & (pm >= 0.5)
        ang = np.degrees(np.arccos(np.clip(np.sum(P[both, :2] * R[both, :2], 1) / (pm[both] * mv[both]), -1, 1)))
        print(f"  {key:11s}: MSE all {e.mean():5.1f}, moving {e[m].mean():5.1f}; recall {tp / max(m.sum(), 1):.2f}, precision "
              f"{tp / max(np.sum(pm >= 2), 1):.2f}; direction error on moving windows p50 {np.median(ang) if len(ang) else float('nan'):.0f} deg "
              f"(n {both.sum()}); predicted travel / real on moving p50 {np.median(pm[m] / mv[m]):.2f}")
    print(f"(c = {1e3 * C_LS:.1f} mm, mu_tip {MU_TIP})")


if __name__ == "__main__":
    main()
