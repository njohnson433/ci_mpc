#!/usr/bin/env python3
"""Push-outcome dataset from Isaac declutter runs (high-level planner learning, src-f1 2026-11-26).

Every declutter push k of a run gives one row: the scene BEFORE it (summary declutter.states[k].poses), the planner's
choice (pin, target), and what happened (states[k+1], pushes[k]):
  success, time        push reached its goal (pos/ang tol) and its duration [s]
  err_pos, err_yaw     pushed pin's pose after the push vs the target [m, rad]
  coll_max, n_moved    largest displacement of any OTHER pin [m], others moved > 3 mm
  gain, gain_plan      graspable pins after - before (real), and what the geometric planner expected (target reached
                       exactly, nothing else moves)
Features (`push_features`) are computed from the pre-push poses and the candidate push only, so the same function scores
candidates inside the planner.

  push_outcome_data.py build --dirs DIR [DIR ...] --out rows.pkl      DIR = <out>/<config>/s<seed>/summary.json trees
"""
import argparse
import glob
import math
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import push_env  # noqa: E402,F401  (sys.path for ci_mpc_planner)
from ci_mpc_planner import declutter as DC  # noqa: E402

FEATURES = ["dist", "dyaw", "dir_cos", "dir_sin", "n30_start", "n50_start", "n30_tgt", "n50_tgt", "gap_start",
            "gap_tgt", "path_clear", "n_path", "n75_mid", "r_cen", "out_cos", "n_pins", "frac_ok", "clr_start",
            "behind_free", "n_ahead", "slack_tgt", "slack_freed", "n_freed_plan"]


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _seg_point_dist(p, a, b):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0)
    return float(np.linalg.norm(p - (a + t * ab)))


def push_features(poses, i, target, g=DC.Gripper()):
    """feature vector (FEATURES order) of pushing pin i of `poses` [(x, y, yaw)] to `target` (x, y, yaw)."""
    P = [np.asarray(q, float) for q in poses]
    p, t = P[i], np.asarray(target, float)
    others = [q for j, q in enumerate(P) if j != i]
    oxy = np.array([q[:2] for q in others]) if others else np.zeros((0, 2))
    d = t[:2] - p[:2]
    dist = float(np.linalg.norm(d))
    th = math.atan2(d[1], d[0]) if dist > 1e-9 else p[2]
    rel = _wrap(th - p[2])                                   # push direction in the pin frame (+x = towards the head)
    ds = np.linalg.norm(oxy - p[:2], axis=1) if len(oxy) else np.zeros(0)
    dt = np.linalg.norm(oxy - t[:2], axis=1) if len(oxy) else np.zeros(0)
    mid = 0.5 * (p[:2] + t[:2])
    dm = np.linalg.norm(oxy - mid, axis=1) if len(oxy) else np.zeros(0)
    dpath = np.array([_seg_point_dist(q, p[:2], t[:2]) for q in oxy]) if len(oxy) else np.zeros(0)
    cen = np.mean([q[:2] for q in P], 0)
    rad = p[:2] - cen
    rn = float(np.linalg.norm(rad))
    out_cos = float(np.dot(d, rad) / (dist * rn)) if dist > 1e-9 and rn > 1e-9 else 0.0
    new = P[:i] + [t] + P[i + 1:]
    ok = DC.graspable(P, g)
    u = d / dist if dist > 1e-9 else np.array([math.cos(p[2]), math.sin(p[2])])
    # pins in the strip BEHIND the start (where the tool goes) and AHEAD beyond the target (what the pin may hit)
    rel_o = oxy - p[:2]
    along = rel_o @ u if len(oxy) else np.zeros(0)
    across = np.abs(rel_o @ np.array([-u[1], u[0]])) if len(oxy) else np.zeros(0)
    behind_free = float(np.min(np.where((along < 0) & (across < 0.02), -along, 0.1))) if len(oxy) else 0.1
    n_ahead = int(np.sum((along > dist) & (along < dist + 0.04) & (across < 0.02))) if len(oxy) else 0
    # planned grasp-clearance SLACK (clearance - margin) at the target: the planner prefers short pushes, i.e. targets
    # that are graspable by a hair, while pushes land ~4 mm off (pos_tol 5 mm)
    slack_tgt = float(DC.grasp_clearance(i, new, g)[0]) - g.margin
    ok_new = DC.graspable(new, g)
    freed = [j for j in range(len(P)) if j != i and ok_new[j] and not ok[j]]
    slack_freed = min([float(DC.grasp_clearance(j, new, g)[0]) - g.margin for j in freed], default=0.05)
    return np.array([
        dist, abs(_wrap(t[2] - p[2])), math.cos(rel), math.sin(rel),
        int(np.sum(ds < 0.03)), int(np.sum(ds < 0.05)), int(np.sum(dt < 0.03)), int(np.sum(dt < 0.05)),
        min(DC.min_pin_dist(i, P), DC.NEAR), min(DC.min_pin_dist(i, new), DC.NEAR),      # inf = nothing within NEAR
        float(dpath.min()) if len(dpath) else 0.1, int(np.sum(dpath < 0.02)), int(np.sum(dm < 0.075)),
        rn, out_cos, len(P), float(np.mean(ok)), float(DC.grasp_clearance(i, P, g)[0]),
        behind_free, n_ahead, min(slack_tgt, 0.05), min(slack_freed, 0.05), len(freed)], float)


def run_rows(d, src):
    import json
    s = json.load(open(os.path.join(d, "summary.json")))
    dc = s.get("declutter") or {}
    pushes, states = dc.get("pushes") or [], dc.get("states") or []
    rows = []
    for k, pu in enumerate(pushes):
        if k + 1 >= len(states):
            break
        P0 = [np.asarray(q, float) for q in states[k]["poses"]]
        P1 = [np.asarray(q, float) for q in states[k + 1]["poses"]]
        i, t = int(pu["pin"]), np.asarray(pu["target"], float)
        if len(P0) != len(P1) or i >= len(P0):
            continue
        disp = [float(np.linalg.norm(P1[j][:2] - P0[j][:2])) for j in range(len(P0)) if j != i]
        new = P0[:i] + [t] + P0[i + 1:]
        rows.append(dict(
            src=src, run=d, k=k, pin=i, target=t.tolist(), poses=[q.tolist() for q in P0],
            x=push_features(P0, i, t),
            success=bool(pu.get("success")), time=float(pu.get("time") or np.nan),
            err_pos=float(np.linalg.norm(P1[i][:2] - t[:2])), err_yaw=abs(_wrap(P1[i][2] - t[2])),
            coll_max=max(disp) if disp else 0.0, n_moved=int(sum(x > 0.003 for x in disp)),
            gain=int(states[k + 1]["n_graspable"]) - int(states[k]["n_graspable"]),
            gain_plan=int(sum(DC.graspable(new))) - int(sum(DC.graspable(P0)))))
    return rows


def build(a):
    rows = []
    for D in a.dirs:
        for f in sorted(glob.glob(os.path.join(D, "*", "s*", "summary.json"))):
            d = os.path.dirname(f)
            cfg, seed = d.split(os.sep)[-2], int(d.split(os.sep)[-1][1:])
            try:
                rr = run_rows(d, os.path.basename(D.rstrip("/")))
            except Exception as e:                       # noqa: BLE001
                print("skip", d, repr(e))
                continue
            for r in rr:
                r.update(cfg=cfg, seed=seed)
            rows += rr
    pickle.dump(dict(rows=rows, features=FEATURES), open(a.out, "wb"))
    X = np.array([r["x"] for r in rows])
    print(f"{len(rows)} pushes from {len({r['run'] for r in rows})} runs -> {a.out}")
    for key in ("success", "time", "err_pos", "coll_max", "n_moved", "gain", "gain_plan"):
        v = np.array([r[key] for r in rows], float)
        print(f"  {key:9s} mean {np.nanmean(v):.4g}  p50 {np.nanmedian(v):.4g}  p90 {np.nanpercentile(v, 90):.4g}")
    print("  features finite:", bool(np.isfinite(X).all()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dict(build=build)[a.cmd](a)


if __name__ == "__main__":
    main()
