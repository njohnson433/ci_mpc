#!/usr/bin/env python3
"""(src-pa 2026-12-03) Per-session tip-to-pin offset vector from contact events (step 1 of the physics-gated pin
tracker; contact constraints in the state estimator as Yu & Rodriguez ICRA 2018 / Vysics RSS 2025).

Contact event = a moment where the tracked pin is clearly being PUSHED: C3 mode, tip at push height, fresh track, pin
speed >= 10 mm/s and tip speed >= 5 mm/s over a centred 0.2 s window, pin velocity within 60 deg of the tip velocity,
measured tip-outline gap within -10..+12 mm (excludes tracker swaps). At such a moment the TRUE gap is 0, so with the
measured gap g_i and its gradient n_i (unit, pin -> tip) the offset b (true tip = measured tip + b) satisfies
    g_i + n_i . b = 0        (one linear equation per event)
b is solved by ridge least squares (prior 0, ridge 1e-6 m^2), in two frames:
  world   b constant in the table frame (tracker / camera bias)
  flange  b = R(psi) c, c constant in the hand frame (tool-calibration error rotating with the hand yaw psi)
Causal evaluation: b from events BEFORE the current time of the same run (all pushes in order).
Outputs per run: n events, b (world, flange), |gap| at events before / after the causal correction (held-out
events), and the onset / penetration statistics; with --windows FIT.json also re-scores the model_fit windows with the
tip corrected by the causal b (prescribed-tip LCS of residual_replay, theta = 0).

    contact_bias.py RUN_DIR [...] [--windows fit_all.json] [--out OUT.json]
"""
import argparse
import glob
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
from ci_mpc_planner import declutter as DC  # noqa: E402

R_TIP = 0.00306
RIDGE = 1e-6


def gap_and_normal(tip, pose):
    g = DC.point_outline_dist(tip, pose) - R_TIP
    h = 1e-5
    gx = (DC.point_outline_dist(tip + [h, 0], pose) - DC.point_outline_dist(tip - [h, 0], pose)) / (2 * h)
    gy = (DC.point_outline_dist(tip + [0, h], pose) - DC.point_outline_dist(tip - [0, h], pose)) / (2 * h)
    n = np.array([gx, gy])
    nn = np.linalg.norm(n)
    return g, (n / nn if nn > 1e-9 else n)


def events_of(pd):
    z = np.load(os.path.join(pd, "traj.npz"), allow_pickle=True)
    t, O, Y, E, M, A = z["t"], z["obj"], np.unwrap(z["yaw"]), z["ee"], z["mode"], z["track_age"]
    if O.ndim < 2 or len(t) < 10:
        return []
    psi = z["psi"] if "psi" in z.files else np.zeros(len(t))
    out = []
    for i in range(2, len(t) - 2):
        if not (np.all(M[i - 2:i + 3] == 0) and np.all(E[i - 2:i + 3, 2] < 0.015) and np.all(A[i - 2:i + 3] < 0.15)):
            continue
        dtw = t[i + 2] - t[i - 2]
        if dtw <= 0:
            continue
        vp = (O[i + 2, :2] - O[i - 2, :2]) / dtw
        vt = (E[i + 2, :2] - E[i - 2, :2]) / dtw
        sp, st = np.linalg.norm(vp), np.linalg.norm(vt)
        if sp < 0.010 or st < 0.005 or vp @ vt < math.cos(math.radians(60)) * sp * st:
            continue
        pose = (float(O[i, 0]), float(O[i, 1]), float(Y[i]))
        g, n = gap_and_normal(E[i, :2].astype(float), pose)
        if not (-0.010 <= g <= 0.012):
            continue
        out.append(dict(t=float(t[i]), g=float(g), n=n.tolist(), psi=float(psi[i])))
    return out


def solve(ev, frame):
    if not ev:
        return np.zeros(2)
    A = []
    for e in ev:
        n = np.array(e["n"])
        if frame == "flange":
            c, s = math.cos(e["psi"]), math.sin(e["psi"])
            n = np.array([[c, -s], [s, c]]).T @ n          # n . (R c) = (R^T n) . c
        A.append(n)
    A = np.array(A)
    y = -np.array([e["g"] for e in ev])
    return np.linalg.solve(A.T @ A + RIDGE * len(ev) * np.eye(2) * 0 + RIDGE * np.eye(2), A.T @ y)


def corrected_gap(e, b, frame):
    n = np.array(e["n"])
    if frame == "flange":
        c, s = math.cos(e["psi"]), math.sin(e["psi"])
        b = np.array([[c, -s], [s, c]]) @ b
    return e["g"] + n @ b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args()
    res = {}
    for r in a.runs:
        pds = sorted((p for p in glob.glob(os.path.join(r, "push_*")) if re.search(r"push_\d+$", p)
                      and os.path.exists(os.path.join(p, "traj.npz"))), key=lambda p: int(re.findall(r"\d+$", p)[0]))
        ev = []
        for pd in pds:
            for e in events_of(pd):
                e["pd"] = pd
                ev.append(e)
        ev.sort(key=lambda e: e["t"])
        if len(ev) < 6:
            print(f"{os.path.basename(r)}: {len(ev)} events, skipped")
            continue
        g = np.array([e["g"] for e in ev]) * 1e3
        line = f"{os.path.basename(r):16s} {len(ev):4d} events: measured gap at events p50 {np.median(g):+.1f} mm (p10 {np.percentile(g, 10):+.1f}, p90 {np.percentile(g, 90):+.1f})"
        rec = dict(n=len(ev), gap_raw=g.tolist())
        for frame in ("world", "flange"):
            b_all = solve(ev, frame)
            # causal: each event corrected with b from earlier events (needs >= 5 earlier)
            gc, gr = [], []
            for k in range(5, len(ev)):
                b = solve(ev[:k], frame)
                gc.append(corrected_gap(ev[k], b, frame))
                gr.append(ev[k]["g"])
            gc, gr = np.abs(np.array(gc)) * 1e3, np.abs(np.array(gr)) * 1e3
            fit = np.abs([corrected_gap(e, b_all, frame) for e in ev]) * 1e3
            line += (f"\n      {frame:6s} b = ({1e3 * b_all[0]:+.1f}, {1e3 * b_all[1]:+.1f}) mm (|b| {1e3 * np.linalg.norm(b_all):.1f}); "
                     f"|gap| in-sample {np.median(np.abs(g)):.1f} -> {np.median(fit):.1f} mm; causal held-out "
                     f"{np.median(gr):.1f} -> {np.median(gc):.1f} mm (p90 {np.percentile(gr, 90):.1f} -> {np.percentile(gc, 90):.1f})")
            rec[frame] = dict(b=b_all.tolist(), heldout_raw=float(np.median(gr)), heldout_corr=float(np.median(gc)))
        # per-push stability of the world b
        bp = []
        for pd in sorted(set(e["pd"] for e in ev)):
            sub = [e for e in ev if e["pd"] == pd]
            if len(sub) >= 6:
                bp.append(1e3 * solve(sub, "world"))
        if bp:
            line += "\n      world b per push (>= 6 events): " + ", ".join(f"({x:+.1f}, {y:+.1f})" for x, y in bp)
        print(line, flush=True)
        res[r] = rec
    if a.out:
        json.dump(res, open(a.out, "w"))


if __name__ == "__main__":
    main()
