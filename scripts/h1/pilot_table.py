#!/usr/bin/env python3
"""Pilot table (asynchronous coupling, 2026-12-10): per-config counts with a flipped pin counted as a FAILURE.
    pilot_table.py BATCH [BATCH ...]      (attempts.csv from collect.py; later batches fill missing (config, scene) runs)
Runs judged with the 180 deg pin symmetry ended an attempt on a flipped arrival; such an attempt is counted as failed
here (lower bound: under the strict rule it would have continued to 90 s). Position-only = within 5 mm at some step."""
import os as _os  # noqa: E402  (environment check before numpy is imported)
import sys as _sys  # noqa: E402
if __name__ == "__main__":
    _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "ci_mpc_planner"))
    from ci_mpc_planner import run_env as _run_env
    _run_env.require(_os.path.basename(__file__))
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report import wilson

D = pd.concat([pd.read_csv(os.path.join(os.path.expanduser(b), "attempts.csv")).assign(batch=i) for i, b in enumerate(sys.argv[1:])])
first = D.groupby(["config", "scene"])["batch"].transform("min")
D = D[D["batch"] == first].reset_index(drop=True)                    # one batch per (config, scene) run
B = lambda c: D[c].astype(str) == "True"
yaw = D.apply(lambda r: abs((json.loads(r.final_pose)[2] - json.loads(r.goal_pose)[2] + np.pi) % (2 * np.pi) - np.pi), axis=1)
flip = B("goal_success") & (yaw > np.pi / 2)        # arrived flipped (final yaw error near pi)
gs, hg, gp = B("goal_success") & ~flip, B("hand_graspable"), B("goal_pose_graspable")
p5 = D["t_first_5mm_s"].notna()
f = lambda k, n: "%d/%d = %.2f [%.2f, %.2f]" % ((k, n) + wilson(k, n))
rows = []
VAL = {str(v).replace(".", ""): v for v in (0.005, 0.015, 0.043, 0.075, 0.13, 0.23, 0.27, 0.4, 0.6, 0.7, 0.9, 1.49, 2.6, 4.47)}
for c, g in D.groupby("config"):
    i = g.index
    m = "part" if c == "PDH1p" else "fixed" if c.startswith("PDH1s") else "two_scale"        # runs without summary.json carry no s_mode
    v = VAL.get(c[5:], float("nan"))
    key = ({"part": 0, "fixed": 1, "two_scale": 2}[m], v if m != "part" else 0)
    lab = {"part": "part scale", "fixed": "fixed s %g" % v, "two_scale": "two-scale c_eta %g" % v}[m]
    f0 = i[g.attempt == 0]
    rows.append((key, f"| {lab} | {g.scene.nunique()} | {f(gs[i].sum(), len(i))} | {gs[f0].sum()}/{len(f0)} | {flip[i].sum()} | "
                      f"{f(p5[i].sum(), len(i))} | {f(hg[i].sum(), len(i))} | {f(gp[i].sum(), len(i))} | {(gs[i] & hg[i]).sum()} | "
                      f"{(gs[i] & ~hg[i]).sum()} | {(~gs[i] & hg[i]).sum()} | {(~gs[i] & ~hg[i]).sum()} |"))
print("| config | scenes | goal success (flip = failure) | first goals | flipped arrivals | within 5 mm (position only) | hand_graspable | "
      "goal_pose_graspable | goal+ hand+ | goal+ hand- | goal- hand+ | goal- hand- |\n|" + "---|" * 12)
print("\n".join(r for _, r in sorted(rows)))
print(f"\n{len(D)} attempts, {D.groupby(['config', 'scene']).ngroups} runs, flipped arrivals {flip.sum()}")
