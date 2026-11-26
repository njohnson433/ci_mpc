#!/usr/bin/env python3
"""Pooled, scene-paired A/B over several Isaac batch passes (local + Euler) of the same configs.

Each pass dir holds <config>/s<seed>/ (c3plus_batch layout). Per (pass, scene) pair, base vs arm: done (all pins
graspable), reached / pushes, repositions per push (declutter_report.run_stats). Reports per pass and pooled, with an
exact two-sided sign test on 'done' over discordant pairs and the paired reach-rate difference (mean +- se over pairs).
    pool_ab.py --base PDGlsRCsideN7 --arms PDGlsRCsideN7A16 PDGlsRCsideN7TOL1 --dirs DIR [DIR ...]
"""
import argparse
import glob
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import declutter_report as DR  # noqa: E402


def sign_p(b, w):
    n = b + w
    if n == 0:
        return 1.0
    k = min(b, w)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def stats(pass_dir, cfg):
    out = {}
    for d in glob.glob(os.path.join(pass_dir, cfg, "s*")):
        if os.path.exists(os.path.join(d, "summary.json")):
            try:
                out[os.path.basename(d)] = DR.run_stats(d)
            except Exception:
                pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--dirs", nargs="+", required=True)
    a = ap.parse_args()
    for arm in a.arms:
        print(f"=== {arm} vs {a.base}")
        pool = dict(better=0, worse=0, n=0, d_reach=[], db=0, da=0)
        for p in a.dirs:
            B, A = stats(p, a.base), stats(p, arm)
            sc = sorted(set(B) & set(A))
            if not sc:
                continue
            better = sum(1 for s in sc if A[s]["done"] and not B[s]["done"])
            worse = sum(1 for s in sc if B[s]["done"] and not A[s]["done"])
            rr = lambda x: x["reached"] / max(x["pushes"], 1)
            dr = [rr(A[s]) - rr(B[s]) for s in sc]
            print(f"  {os.path.basename(p.rstrip('/')):14s} scenes {len(sc):2d}: done base {sum(B[s]['done'] for s in sc):2d} arm "
                  f"{sum(A[s]['done'] for s in sc):2d} (better {better}, worse {worse}); reach rate diff {np.mean(dr):+.3f}")
            pool["better"] += better
            pool["worse"] += worse
            pool["n"] += len(sc)
            pool["db"] += sum(B[s]["done"] for s in sc)
            pool["da"] += sum(A[s]["done"] for s in sc)
            pool["d_reach"] += dr
        d = np.array(pool["d_reach"])
        print(f"  POOLED {pool['n']} scene pairs: done base {pool['db']} arm {pool['da']}, better {pool['better']} / worse "
              f"{pool['worse']} (sign p {sign_p(pool['better'], pool['worse']):.3f}); reach rate diff {d.mean():+.3f} "
              f"(se {d.std() / math.sqrt(max(len(d), 1)):.3f})")


if __name__ == "__main__":
    main()
