#!/usr/bin/env python3
"""Planner-only declutter benchmark (src-e2, 2026-11-17): pin selection rules on many random dense clusters.

Each cluster: 5-7 pins, non-overlapping, in a 9 cm square, at most 2 graspable at the start (like the LCS held-out scenes).
declutter.plan_sequence with each rule assumes every push lands exactly, so this measures the PLAN (pushes needed,
fully sorted, distance pushed) plus a shove-risk proxy: the smallest gap between the pushed pin's swept path and any
other pin (small gap = in the real / LCS push the pin tends to drag or hit the neighbour). The closed-loop check stays
declutter_lcs_test.py.

    declutter_bench.py --n 60 --workers 8 --rules score,centroid,hybrid
"""
import argparse
import json
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
from ci_mpc_planner import declutter as D  # noqa: E402


def cluster(seed, size=0.09, centre=(0.50, 0.0)):
    r = np.random.default_rng(seed)
    while True:
        n = int(r.integers(5, 8))
        P = []
        tries = 0
        while len(P) < n and tries < 2000:
            tries += 1
            q = np.array([centre[0] + r.uniform(-size / 2, size / 2), centre[1] + r.uniform(-size / 2, size / 2),
                          r.uniform(-math.pi, math.pi)])
            if all(D.poly_dist(a, b) > 0.0005 for p in P for a in D.pin_polys(q) for b in D.pin_polys(p)):
                P.append(q)
        if len(P) == n and sum(D.graspable(P)) <= 2:
            return P


def path_gap(i, p, t, poses, step=0.005):
    n = max(2, int(np.linalg.norm(t[:2] - p[:2]) / step) + 1)
    return min(D.min_pin_dist(i, poses[:i] + [(1 - a) * p + a * t] + poses[i + 1:]) for a in np.linspace(0, 1, n)[1:])


RULES = {"score": dict(select="score"), "centroid": dict(select="centroid"), "hybrid": dict(select="hybrid"),
         "centroid_sep": dict(select="centroid", w_sep=1.0), "hybrid_sep": dict(select="hybrid", w_sep=1.0),
         "score_sep": dict(select="score", w_sep=1.0), "hybrid_out": dict(select="hybrid", w_out=1.0, w_dir=0.0), "hybrid_dir": dict(select="hybrid", w_out=0.0,
                                                                                       w_dir=40.0)}


def run(args):
    seed, rule = args
    P = cluster(seed)
    poses = [p.copy() for p in P]
    seq, gaps, dist = [], [], 0.0
    for _ in range(15):
        pu = D.plan_push(poses, tool_r=0.003, **RULES[rule])
        if pu is None:
            break
        gaps.append(path_gap(pu.pin, poses[pu.pin], pu.target, poses))
        dist += float(np.linalg.norm(pu.target[:2] - poses[pu.pin][:2]))
        poses[pu.pin] = pu.target
        seq.append(pu.pin)
    ok = D.graspable(poses)
    return dict(seed=seed, rule=rule, n=len(P), start_ok=int(sum(D.graspable(P))), done=bool(all(ok)), n_ok=int(sum(ok)),
                pushes=len(seq), dist_mm=dist * 1e3, min_gap_mm=float(min(gaps) * 1e3) if gaps else float("nan"),
                close_pushes=int(sum(g < 0.003 for g in gaps)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--rules", default="score,centroid,hybrid")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    import multiprocessing as mp
    jobs = [(s, r) for s in range(a.n) for r in a.rules.split(",")]
    with mp.get_context("fork").Pool(a.workers) as pool:
        R = pool.map(run, jobs, chunksize=1)
    print(f"{a.n} clusters (5-7 pins, <= 2 graspable at start), plan assumes exact pushes")
    print(f"{'rule':11s} | {'fully sorted':>12s} | {'pins sorted':>11s} | {'pushes (done)':>13s} | {'dist mm':>7s} | "
          f"{'pushes with path gap < 3 mm':>27s}")
    for r in a.rules.split(","):
        x = [e for e in R if e["rule"] == r]
        done = [e for e in x if e["done"]]
        print(f"{r:11s} | {len(done):5d}/{len(x):<6d} | {sum(e['n_ok'] for e in x):4d}/{sum(e['n'] for e in x):<6d} | "
              f"{np.mean([e['pushes'] for e in done]) if done else float('nan'):13.2f} | "
              f"{np.mean([e['dist_mm'] for e in done]) if done else float('nan'):7.0f} | "
              f"{sum(e['close_pushes'] for e in x):5d} of {sum(e['pushes'] for e in x)}")
    if a.out:
        json.dump(R, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
