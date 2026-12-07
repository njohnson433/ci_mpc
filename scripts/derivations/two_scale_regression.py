#!/usr/bin/env python3
"""Regression check of c3.scale_eta (two-scale rule, 2026-12-07) on the stored C3+ solves (scripts/rl/c3_dump.py set).

For every stored solve (or a subsample): re-solve with the stored options (a) as stored, (b) with scale_eta = the
solve's own s (s_lam), and on top (c) the same two with scale_fixed = 0.043 (the fixed-s path). (b) must equal (a)
bit for bit (X, U, Lam, Eta, X_full, U_full, Lam_full, cost); (a) is also compared with the stored output (code drift
since the dump, informative only).

    python3 scripts/derivations/two_scale_regression.py [--every 5]
"""
import argparse
import copy
import glob
import os
import pickle
import sys
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in ("ci_mpc_planner", "scripts/rl", "mujoco_push"):
    sys.path.insert(0, os.path.join(ROOT, p))
from ci_mpc_planner.c3plus.c3plus import C3Plus  # noqa: E402

KEYS = ("X", "U", "Lam", "Eta", "X_full", "U_full", "Lam_full", "cost")


def mk_lcs(d):
    return SimpleNamespace(**{k: d[k] for k in ("A", "B", "D", "d", "E", "F", "H", "c")}, phi=d.get("phi"),
                           kinds=d.get("kinds"), pts=None, normals=None, pair_b=None)


def solve(r, opts):
    c = C3Plus(opts)
    if r["relin"]:                       # replay the stored re-linearizations in order (x_from_rollout)
        seq = [mk_lcs(e["lcs"]) for e in r["relin"]]
        it = iter(seq)
        c.relin = lambda x: next(it)
    return c.solve(mk_lcs(r["lcs"]), r["x0"], r["Q"], r["R"], r["QN"], r["xg"], slab=r["slab"], warm=r["warm"],
                   final_eq=r["final_eq"])


def maxdiff(a, b):
    return max(float(np.max(np.abs(np.asarray(a[k], float) - np.asarray(b[k], float)))) for k in KEYS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.expanduser("~/ci_mpc_runs/c3gpu/regset"))
    ap.add_argument("--every", type=int, default=5)
    a = ap.parse_args()
    n = 0
    worst = {"stored": 0.0, "eq_heur": 0.0, "eq_fixed": 0.0}
    bad = 0
    for f in sorted(glob.glob(os.path.join(a.dir, "ep_*.pkl"))):
        d = pickle.load(open(f, "rb"))
        for r in d["solves"][::a.every]:
            o = copy.copy(r["opts"])
            o.scale_eta = 0.0
            base = solve(r, o)
            worst["stored"] = max(worst["stored"], maxdiff(base, r["out"]))
            o2 = copy.copy(o)
            o2.scale_eta = float(base["scale"])
            two = solve(r, o2)
            dh = maxdiff(base, two)
            o3 = copy.copy(o)
            o3.scale_fixed = 0.043
            fb = solve(r, o3)
            o4 = copy.copy(o3)
            o4.scale_eta = 0.043
            df = maxdiff(fb, solve(r, o4))
            worst["eq_heur"] = max(worst["eq_heur"], dh)
            worst["eq_fixed"] = max(worst["eq_fixed"], df)
            bad += (dh != 0.0) + (df != 0.0)
            n += 1
    print(f"solves checked: {n} (x2 paths)")
    print(f"max |diff| scale_eta = s_lam vs off, heuristic s: {worst['eq_heur']:.3e}")
    print(f"max |diff| scale_eta = s_lam vs off, scale_fixed 0.043: {worst['eq_fixed']:.3e}")
    print(f"non-identical: {bad}")
    print(f"(info) off vs stored output (code drift since the dump): {worst['stored']:.3e}")


if __name__ == "__main__":
    main()
