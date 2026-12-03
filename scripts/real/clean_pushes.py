#!/usr/bin/env python3
"""(src-pa 2026-12-03) CLEAN evaluation set for the model-error track: which 0.3 s windows are REAL pushes?

Input: model_fit.py's 0.3 s C3 windows (fit_all.json: pd, i, start pose, neighbour; 2729 windows from 8 runs of 12-02).
Per window (6 samples of 50 ms, i .. j = i + 6) from traj.npz:
  net      |end - start| of the track, both ends a centred 3-sample mean (non-causal, measurement only: no motion model
           inside the ground truth); raw = the plain end-minus-start of model_fit
  path     summed |step| of the raw track; straight = net_raw / path
  tip      tip displacement d_tip; adv = d_tip . (pin motion direction); ang = angle(pin motion, tip motion)
  gap      min over the window of the measured tip-outline gap (kinematic tip vs tracked pose, minus r_tip 3.06 mm)
  fg       (--fg) the same net motion on fg_smoother.run_smoother's track (another session's estimator, imported, not
           edited). NOTE: its motion factor IS a quasi-static "follow the tip's normal motion" prior, so scoring the
           quasi-static predictor against it is partly circular; used only as a sensitivity check of the labels.
Labels (exclusive, in this order):
  push       net >= 4 mm, straight >= 0.8, tip advance >= 2 mm along the pin motion, ang <= 60 deg, gap <= 10 mm
  neighbour  net >= 4 mm, straight >= 0.8, but gap > 10 mm or the tip not advancing with it (moved by a neighbour /
             track swap: not a tip-pin contact event)
  still      net < 1 mm, path < 3 mm, gap <= 3 mm (tip at or near the outline, pin not moving: model false positives)
  jitter     straight < 0.5 and net >= 1 mm (zig-zag track: tracker noise near the tool)
  other      the rest (small or slow moves, ambiguous)

    clean_pushes.py fit_all.json OUT.json [--fg] [--workers 8]
"""
import argparse
import json
import math
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
import contact_bias as CB  # noqa: E402

N6 = 6


def smooth_at(P, k):
    lo, hi = max(0, k - 1), min(len(P), k + 2)
    return P[lo:hi].mean(0)


def fg_track(pd):
    import fg_smoother as FG
    f = FG.run_smoother(pd, np.zeros(2))
    return pd, (None if f is None else f["filt"])


def label(net, straight, adv, ang, gap, path):
    if net >= 4 and straight >= 0.8:
        if gap <= 10 and adv >= 2 and ang <= 60:
            return "push"
        return "neighbour"
    if net < 1 and path < 3 and gap <= 3:
        return "still"
    if straight < 0.5 and net >= 1:
        return "jitter"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fit")
    ap.add_argument("out")
    ap.add_argument("--fg", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    W = json.load(open(a.fit))["windows"]
    pds = sorted(set(w["pd"] for w in W))
    fg = {}
    if a.fg:
        with ProcessPoolExecutor(a.workers) as ex:
            for pd, F in ex.map(fg_track, pds):
                fg[pd] = F
                print("  fg", pd, flush=True)
    cache = {}
    rows = []
    for w in W:
        pd, i = w["pd"], w["i"]
        if pd not in cache:
            z = np.load(os.path.join(pd, "traj.npz"), allow_pickle=True)
            cache[pd] = (np.c_[z["obj"][:, :2], np.unwrap(z["yaw"])], z["ee"].astype(float))
        P, E = cache[pd]
        j = i + N6
        dr = P[j] - P[i]
        ds = smooth_at(P, j) - smooth_at(P, i)
        net_raw = np.linalg.norm(dr[:2]) * 1e3
        net = np.linalg.norm(ds[:2]) * 1e3
        path = np.sum(np.linalg.norm(np.diff(P[i:j + 1, :2], axis=0), axis=1)) * 1e3
        straight = net_raw / max(path, 1e-9)
        dt = (E[j, :2] - E[i, :2]) * 1e3
        u = ds[:2] / max(np.linalg.norm(ds[:2]), 1e-12)
        adv = float(dt @ u)
        ang = math.degrees(math.acos(np.clip(dt @ u / max(np.linalg.norm(dt), 1e-9), -1, 1))) if np.linalg.norm(dt) > 0.1 else 180.0
        gaps = [CB.gap_and_normal(E[q, :2], (float(P[q, 0]), float(P[q, 1]), float(P[q, 2])))[0] for q in range(i, j + 1)]
        gap = min(gaps) * 1e3
        lab = label(net, straight, adv, ang, gap, path)
        r = dict(pd=pd, i=i, lab=lab, net=net, net_raw=net_raw, path=path, straight=straight, adv=adv, ang=ang, gap=gap,
                 d_s=ds.tolist(), d_raw=dr.tolist(), tip_d=dt.tolist())
        if pd in fg and fg[pd] is not None:
            F = fg[pd]
            r["d_fg"] = (F[j] - F[i]).tolist()
            r["lab_fg"] = label(np.linalg.norm(F[j, :2] - F[i, :2]) * 1e3,
                                np.linalg.norm(F[j, :2] - F[i, :2]) / max(np.sum(np.linalg.norm(np.diff(F[i:j + 1, :2], axis=0), axis=1)), 1e-12),
                                adv, ang, gap, np.sum(np.linalg.norm(np.diff(F[i:j + 1, :2], axis=0), axis=1)) * 1e3)
        rows.append(r)
    c = Counter(r["lab"] for r in rows)
    print(f"{len(rows)} windows: " + ", ".join(f"{k} {v}" for k, v in c.most_common()))
    pushes = [r for r in rows if r["lab"] == "push"]
    print(f"push windows: {len(pushes)} from {len(set(r['pd'] for r in pushes))} pushes; per run "
          + ", ".join(f"{k} {v}" for k, v in sorted(Counter(os.path.basename(os.path.dirname(r['pd'])) for r in pushes).items())))
    if pushes:
        g = np.array([r["gap"] for r in pushes])
        print(f"  min measured gap in push windows p10 / p50 / p90 {np.percentile(g, 10):+.1f} / {np.median(g):+.1f} / "
              f"{np.percentile(g, 90):+.1f} mm; > 0 in {100 * np.mean(g > 0):.0f} %, > 3 mm in {100 * np.mean(g > 3):.0f} %")
        print(f"  net p50 {np.median([r['net'] for r in pushes]):.1f} mm, pin / tip advance p50 "
              f"{np.median([r['net'] / max(r['adv'], 1e-9) for r in pushes]):.2f}")
    if a.fg:
        both = Counter((r["lab"], r.get("lab_fg")) for r in rows)
        print("label raw-smoothed vs fg track: " + ", ".join(f"{k}: {v}" for k, v in both.most_common(12)))
    json.dump(rows, open(a.out, "w"))
    print("->", a.out)


if __name__ == "__main__":
    main()
