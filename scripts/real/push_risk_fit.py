#!/usr/bin/env python3
"""(src-pa 2026-12-03) Execution risk of a planned declutter push, fitted from ROBOT pushes (high-level planner rework,
user: "the planner moves inside pins around in impossible ways").

Data: every pinpush_*/push_N with a declutter step (summary.json "declutter": pin index + target, args.pins_json = the
pin list the plan used). Outcome FAIL = neighbour stop, abort, or no graspable stop / goal (timeout, push cap); OK =
graspable stop or goal reached. Features of the push in its START list (all from the planner's own pin list):
  gap      min outline gap of the pushed pin to any other pin [mm]
  n10      other pins within 10 mm (outline gap)
  depth    1 - r / r_max, r = distance to the cluster centroid (0 = outermost, 1 = centre)
  path     min gap of the pushed pin to the others along the straight path start -> target [mm] (swept, 2 mm steps)
  length   planned push length [mm]
  outward  cos(push direction, outward radial)
Logistic regression (numpy IRLS, L2 1e-2, standardised features); held-out = the newest day (12-03) vs earlier days.
Writes the model (means, scales, weights) to --out (JSON) for declutter.push_risk().

    push_risk_fit.py [--out ci_mpc_planner/ci_mpc_planner/push_risk.json]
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
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
from ci_mpc_planner import declutter as DC  # noqa: E402

RUNS = os.path.expanduser("~/ci_mpc_runs/real/mpc_free")
NAMES = ["gap", "n10", "depth", "path", "length", "outward"]
USE = [3, 1, 4]        # path, n10, length: gap is collinear with path (sign flips in the joint fit), depth / outward weak
CLIP = 40.0            # mm: gaps / path clearance above this are "free" (keeps the logistic inside the data range)


def load_pins(path):
    d = json.load(open(path))
    L = d["pins"] if isinstance(d, dict) else d
    return [np.asarray(q["pose"] if isinstance(q, dict) else q, float) for q in L]


def features(P, i, t):
    p = P[i]
    others = [j for j in range(len(P)) if j != i]
    gaps = [DC.min_pin_dist(0, [p, P[j]]) for j in others] or [1.0]
    cen = np.mean([q[:2] for q in P], 0)
    r = [float(np.linalg.norm(q[:2] - cen)) for q in P]
    depth = 1.0 - r[i] / max(max(r), 1e-6)
    t = np.asarray(t, float)
    L = float(np.linalg.norm(t[:2] - p[:2]))
    n = max(2, int(L / 0.002) + 1)
    path = 1.0
    for a in np.linspace(0, 1, n)[1:]:
        q = (1 - a) * p + a * t
        path = min(path, min(DC.min_pin_dist(0, [q, P[j]]) for j in others) if others else 1.0)
    rad = p[:2] - cen
    d = t[:2] - p[:2]
    outward = float(rad @ d / max(np.linalg.norm(rad) * np.linalg.norm(d), 1e-9))
    return [min(CLIP, 1e3 * min(gaps)), float(sum(1 for x in gaps if x < 0.010)), depth, min(CLIP, 1e3 * path), 1e3 * L, outward]


def dataset():
    X, y, day, key = [], [], [], []
    for f in sorted(glob.glob(os.path.join(RUNS, "pinpush_*/push_*/summary.json"))):
        try:
            s = json.load(open(f))
        except Exception:  # noqa: BLE001
            continue
        dc = s.get("declutter")
        pj = (s.get("args") or {}).get("pins_json")
        if not dc or not pj or not os.path.exists(pj):
            continue
        try:
            P = load_pins(pj)
            i = int(dc["pin"])
            if i >= len(P):
                continue
            x = features(P, i, dc["target"])
        except Exception:  # noqa: BLE001
            continue
        st = (s.get("stop") or {}).get("reason")
        res = (s.get("results") or [{}])[0]
        ok = (not s.get("aborted")) and (st == "graspable" or (st is None and bool(res.get("success"))))
        X.append(x)
        y.append(0 if ok else 1)
        m = re.search(r"pinpush_(\d{4})", f)
        day.append(int(os.path.getmtime(f) // 86400))
        key.append(f)
    return np.array(X), np.array(y), np.array(day), key


def fit(X, y, l2=1e-2, iters=50):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    w = np.zeros(Z.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Z @ w))
        W = p * (1 - p)
        H = Z.T @ (Z * W[:, None]) + l2 * np.eye(len(w))
        w = w + np.linalg.solve(H, Z.T @ (y - p) - l2 * w)
    return mu, sd, w


def predict(model, X):
    mu, sd, w = model
    return 1 / (1 + np.exp(-(np.c_[np.ones(len(X)), (X - mu) / sd] @ w)))


def auc(p, y):
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    return float(np.mean([(a > b) + 0.5 * (a == b) for a in pos for b in neg]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "..", "..", "ci_mpc_planner", "ci_mpc_planner", "push_risk.json"))
    a = ap.parse_args()
    X, y, day, key = dataset()
    print(f"{len(y)} robot pushes, fail rate {y.mean():.2f}; days {len(set(day))}")
    for k, n in enumerate(NAMES):
        print(f"  {n:8s} p50 OK {np.median(X[y == 0, k]):7.2f}  FAIL {np.median(X[y == 1, k]):7.2f}")
    last = day.max()
    tr, te = day < last, day == last
    m = fit(X[tr][:, USE], y[tr])
    p = predict(m, X[te][:, USE])
    print(f"held-out newest day: n {te.sum()}, fail rate {y[te].mean():.2f}, AUC {auc(p, y[te]):.2f}; "
          f"base (always mean) Brier {np.mean((y[te] - y[tr].mean()) ** 2):.3f} vs model {np.mean((y[te] - p) ** 2):.3f}")
    for k, n in enumerate(NAMES):                                   # single-feature AUCs on held-out
        mk = fit(X[tr][:, [k]], y[tr])
        print(f"  single {n:8s}: held-out AUC {auc(predict(mk, X[te][:, [k]]), y[te]):.2f}, weight {mk[2][1]:+.2f}")
    mf = fit(X[:, USE], y)
    json.dump(dict(names=[NAMES[k] for k in USE], use=USE, clip=CLIP, mu=mf[0].tolist(), sd=mf[1].tolist(), w=mf[2].tolist(), n=int(len(y)),
                   fail_rate=float(y.mean())), open(a.out, "w"), indent=1)
    print("weights (all data, standardised):", dict(zip(["bias"] + [NAMES[k] for k in USE], np.round(mf[2], 2))), "->", a.out)


if __name__ == "__main__":
    main()
