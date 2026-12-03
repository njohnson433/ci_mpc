#!/usr/bin/env python3
"""(src-pa 2026-12-03) Offline comparison of declutter planning modes on the robot's real first scans
(pinpush_*/scan_1/pinsee/pins.json): pin_plan.py run per mode (env vars), then the planned sequence replayed (targets
applied in order) and scored:
  pushes      planned pushes
  left        pins the planner's own model leaves ungraspable
  risk_sum    sum over the steps of P(fail) from the robot-fitted push-risk model (declutter.push_risk; NOTE: modes that
              plan WITH the risk model are scored by the same model -> optimistic for them)
  tight       steps whose path passes another pin closer than 4 mm (robot fail rate 54-79 % there, model-free)
  inner       steps on a pin in the inner half of the cluster (depth > 0.5)
    plan_mode_eval.py [--workers 6]
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
from ci_mpc_planner import declutter as DC  # noqa: E402

BASE = dict(DECLUTTER_MAX_PUSH="0.05", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
MODES = {
    "score": dict(DECLUTTER_SELECT="score"),
    "centroid": dict(DECLUTTER_SELECT="centroid"),
    "centroid+blk": dict(DECLUTTER_SELECT="centroid", DECLUTTER_BLOCKERS="1"),
    "score+risk": dict(DECLUTTER_SELECT="score", DECLUTTER_W_RISK="100"),
    "centroid+blk+risk": dict(DECLUTTER_SELECT="centroid", DECLUTTER_BLOCKERS="1", DECLUTTER_W_RISK="100"),
    "hybrid+risk": dict(DECLUTTER_SELECT="hybrid", DECLUTTER_W_RISK="100"),
}


MODES2 = {
    "score": dict(DECLUTTER_SELECT="score"),
    "score+risk300": dict(DECLUTTER_SELECT="score", DECLUTTER_W_RISK="300"),
    "score+clear4.4": dict(DECLUTTER_SELECT="score", DECLUTTER_PATH_CLEAR="0.0044"),
    "cen+blk+risk300": dict(DECLUTTER_SELECT="centroid", DECLUTTER_BLOCKERS="1", DECLUTTER_W_RISK="300"),
    "lookahead+real+risk": dict(DECLUTTER_SELECT="score", DECLUTTER_LOOKAHEAD="1", DECLUTTER_REALISTIC="1",
                                DECLUTTER_W_RISK="100"),
}
if os.environ.get("PLAN_MODES") == "2":
    MODES = MODES2


def run(args):
    scan, mode = args
    env = dict(os.environ, **BASE, **MODES[mode])
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "plan.json")
        subprocess.run([sys.executable, os.path.join(HERE, "pin_plan.py"), "--pins", scan, "--out", out], env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=600)
        if not os.path.exists(out):
            return scan, mode, None
        p = json.load(open(out))
    Q = [np.asarray(q, float) for q in p["pins"]]
    risk, tight, inner = 0.0, 0, 0
    for st in p["steps"]:
        i, t = st["pin"], np.asarray(st["target"], float)
        f = DC.push_risk_features(Q, i, t)
        risk += DC.push_risk(Q, i, t)
        tight += int(f[3] < 4.0)
        inner += int(f[2] > 0.5)
        Q[i] = t
    return scan, mode, dict(pushes=len(p["steps"]), left=int(p.get("final_left") or 0), risk=risk, tight=tight,
                            inner=inner)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    scans = sorted(glob.glob(os.path.expanduser("~/ci_mpc_runs/real/mpc_free/pinpush_*/scan_1/pinsee/pins.json")))
    jobs = [(s, m) for s in scans for m in MODES]
    R = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for scan, mode, r in ex.map(run, jobs):
            if r is not None:
                R.setdefault(scan, {})[mode] = r
    full = [s for s in R if len(R[s]) == len(MODES)]
    print(f"{len(full)} first scans with all {len(MODES)} modes")
    print(f"{'mode':18s} {'pushes':>7s} {'pins left':>9s} {'all done':>8s} {'risk sum':>8s} {'tight steps':>11s} {'inner steps':>11s}")
    for m in MODES:
        X = np.array([[R[s][m][k] for k in ("pushes", "left", "risk", "tight", "inner")] for s in full])
        print(f"{m:18s} {X[:, 0].mean():7.2f} {X[:, 1].mean():9.2f} {100 * np.mean(X[:, 1] == 0):7.0f}% {X[:, 2].mean():8.2f} "
              f"{X[:, 3].sum():5.0f} ({X[:, 3].sum() / max(X[:, 0].sum(), 1) * 100:3.0f}%) {X[:, 4].sum():5.0f} "
              f"({X[:, 4].sum() / max(X[:, 0].sum(), 1) * 100:3.0f}%)")
    json.dump(R, open(os.path.join(tempfile.gettempdir(), "plan_mode_eval.json"), "w"))


if __name__ == "__main__":
    main()
