#!/usr/bin/env python3
# Summary of push_ci_offline.py results: per (config, controller) the push error statistics; ranks the configs by the
# ci_obs score (median |along| + median |lateral|, failures = |along| > 10 mm or |lateral| > 10 mm or |yaw| > 10 deg).
#   push_ci_summary.py <dir with <config>.jsonl> [--best N]   (--best prints only the N best config names, ci_obs)
import argparse
import glob
import json
import os

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("dir")
p.add_argument("--best", type=int, default=0)
a = p.parse_args()
rows = []
for f in sorted(glob.glob(os.path.join(a.dir, "*.jsonl"))):
    cfg = os.path.basename(f)[:-6]
    R = [json.loads(line) for line in open(f) if line.strip()]
    for ctrl in sorted({r["ctrl"] for r in R}):
        X = [r for r in R if r["ctrl"] == ctrl]
        al = np.array([r["along_mm"] for r in X])
        la = np.array([r["lat_mm"] for r in X])
        ya = np.array([r["yaw_deg"] for r in X])
        fail = (np.abs(al) > 10) | (np.abs(la) > 10) | (np.abs(ya) > 10) | ~np.isfinite(al)
        ok = ~fail
        score = (np.median(np.abs(al[ok])) + np.median(np.abs(la[ok]))) if ok.any() else np.inf
        rows.append((cfg, ctrl, len(X), int(fail.sum()), score,
                     np.median(np.abs(al[ok])) if ok.any() else np.nan, np.median(np.abs(la[ok])) if ok.any() else np.nan,
                     np.median(np.abs(ya[ok])) if ok.any() else np.nan,
                     np.percentile(np.abs(la[ok]), 90) if ok.any() else np.nan))
if a.best:
    obs = sorted([r for r in rows if r[1] == "ci_obs"], key=lambda r: (r[3], r[4]))
    print(" ".join(r[0] for r in obs[:a.best]))
    raise SystemExit
print(f"{'config':14s} {'ctrl':8s} {'n':>4s} {'fail':>4s} {'score':>6s} {'|along| med':>11s} {'|lat| med':>9s} "
      f"{'|yaw| med':>9s} {'|lat| p90':>9s}")
for r in sorted(rows, key=lambda r: (r[1], r[3], r[4])):
    print(f"{r[0]:14s} {r[1]:8s} {r[2]:4d} {r[3]:4d} {r[4]:6.2f} {r[5]:11.2f} {r[6]:9.2f} {r[7]:9.2f} {r[8]:9.2f}")
