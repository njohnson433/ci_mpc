#!/usr/bin/env python3
"""Per-push audit of declutter e2e runs (2026-11-19): are the pushes meaningful, how often does the pusher reposition,
and is a miss the planner's or the executor's?

  push_audit.py RUN_DIR [RUN_DIR ...] [--group REGEX]     (RUN_DIR = a declutter_e2e run or a batch dir of runs)

Per push (from push_*/summary.json + traj.npz):
  d_plan      planned pin travel (start -> target) [mm]
  moved       pin travel start -> end [mm];  wasted = moved < 2 mm
  progress    (|start - target| - |end - target|) / d_plan  (1 = landed, 0 = no closer, < 0 = away)
  end_err     |end - target| [mm]
  drift       max sideways distance of the pin from the planned line [mm];  spin = |yaw change| [deg]
  repos       pusher lift-offs during the push (descents to push height after the first one)
  eff         pin path / pusher path at push height (1 = every mm of pusher motion moved the pin)
  pred_gain   graspable pins the PLAN expected from this step (scan poses, pin at target) - before
  gain        graspable pins after - before (true world when logged, else scan poses with the pin's end pose)
  collateral  other pins moved > 2 mm (true world only)
Verdict per push:
  landed      end_err <= tol (8 mm loosen/blocker, 5 mm else) or stopped 'graspable' with gain >= pred_gain
  exec_miss   the plan expected a gain, the pin did not get there (progress < 0.7) -> controller
  plan_miss   the pin got there (progress >= 0.7) but the gain fell short of the plan's -> planner / its model
  no_effect   the push neither moved the pin toward its target nor changed graspability
"""
import argparse
import glob
import json
import math
import os
import re
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
from ci_mpc_planner import declutter as DC  # noqa: E402

Z_LIFT, Z_PUSH = 0.020, 0.013          # pusher above / below the pin top (10 mm + tip radius)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def audit_push(d, g):
    s = json.load(open(os.path.join(d, "summary.json")))
    if s.get("nothing_to_do") or "declutter" not in s:
        return None
    zp = [np.asarray(p, float) for p in s["zed_pins"]]
    k = s["declutter"]["pin"]
    tgt = np.asarray(s["declutter"]["target"], float)
    p0 = zp[k]
    T = np.load(os.path.join(d, "traj.npz"))
    obj, yaw, ee = T["obj"], T["yaw"], T["ee"]
    if len(obj) == 0:
        return None
    p_end = np.r_[obj[-1], yaw[-1]]
    if "true_after" in s:                                  # true start of the pushed pin
        p0t = np.asarray(s["true_before"][s["k_true"]], float)
    else:
        p0t = np.r_[obj[0], yaw[0]]
    d_plan = float(np.linalg.norm(tgt[:2] - p0[:2]))
    ax = (tgt[:2] - p0[:2]) / max(d_plan, 1e-9)
    nrm = np.r_[-ax[1], ax[0]]
    moved = float(np.linalg.norm(p_end[:2] - p0t[:2]))
    end_err = float(np.linalg.norm(p_end[:2] - tgt[:2]))
    progress = (np.linalg.norm(p0t[:2] - tgt[:2]) - end_err) / max(d_plan, 1e-9)
    drift = float(np.max(np.abs((obj - p0t[:2]) @ nrm)))
    spin = abs(math.degrees(wrap(p_end[2] - p0t[2])))
    z = ee[:, 2]
    low = z < Z_PUSH
    desc = int(np.sum(low[1:] & ~low[:-1] & (np.maximum.accumulate(z)[1:] > Z_LIFT)))
    lifts = 0
    was_low, hi = False, False
    for zz in z:                                           # lift-off = low -> above Z_LIFT -> low again
        if zz < Z_PUSH:
            if was_low and hi:
                lifts += 1
            was_low, hi = True, False
        elif zz > Z_LIFT and was_low:
            hi = True
    pin_path = float(np.sum(np.linalg.norm(np.diff(obj, axis=0), axis=1)))
    ee_low = ee[low]
    ee_path = float(np.sum(np.linalg.norm(np.diff(ee_low[:, :2], axis=0), axis=1))) if len(ee_low) > 1 else 0.0
    before = DC.graspable(zp, g)
    plan_after = list(zp)
    plan_after[k] = tgt
    pred_gain = sum(DC.graspable(plan_after, g)) - sum(before)
    coll = 0
    if "true_after" in s:
        A = [np.asarray(p, float) for p in s["true_before"]]
        B = [np.asarray(p, float) for p in s["true_after"]]
        gain = sum(DC.graspable(B, g)) - sum(DC.graspable(A, g))
        coll = sum(1 for j in range(len(A)) if j != s["k_true"] and np.linalg.norm(B[j][:2] - A[j][:2]) > 0.002)
        lost = sum(1 for j in range(len(A)) if DC.graspable(A, g)[j] and not DC.graspable(B, g)[j])
    else:
        act = list(zp)
        act[k] = p_end
        gain = sum(DC.graspable(act, g)) - sum(before)
        lost = sum(1 for j in range(len(zp)) if before[j] and not DC.graspable(act, g)[j])
    blocker = bool(before[k])
    tol = 0.008 if blocker else 0.005
    stop = (s.get("stop") or {}).get("reason")
    landed = end_err <= tol + 1e-9 or (stop == "graspable" and gain >= pred_gain)
    if landed:
        verdict = "landed"
    elif moved < 0.002 and gain <= 0:
        verdict = "no_effect"
    elif progress < 0.7:
        verdict = "exec_miss"
    elif gain < pred_gain:
        verdict = "plan_miss"
    else:
        verdict = "landed"
    return dict(d_plan=1e3 * d_plan, moved=1e3 * moved, progress=float(progress), end_err=1e3 * end_err,
                drift=1e3 * drift, spin=spin, repos=lifts, eff=pin_path / ee_path if ee_path > 1e-4 else float("nan"),
                time=float(s["results"][0]["time"]) if s.get("results") else float("nan"), pred_gain=pred_gain,
                gain=gain, lost=lost, collateral=coll, wasted=moved < 0.002, blocker=blocker, stop=stop or "",
                verdict=verdict, _desc=desc)


def runs_of(paths):
    for p in paths:
        if glob.glob(os.path.join(p, "push_*", "summary.json")):
            yield p
        else:
            for q in sorted(glob.glob(os.path.join(p, "*"))):
                if os.path.isdir(q) and glob.glob(os.path.join(q, "push_*", "summary.json")):
                    yield q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--group", default=r"^(.*?)_(real\d+|rand|pinpush_\d+)", help="regex on the run name; group 1 = row")
    ap.add_argument("--grasp-margin", type=float, default=0.012)
    ap.add_argument("--per-push", action="store_true")
    a = ap.parse_args()
    g = DC.Gripper(margin=a.grasp_margin)
    rows = defaultdict(list)
    for r in runs_of(a.dirs):
        nm = os.path.basename(r.rstrip("/"))
        m = re.match(a.group, nm)
        key = m.group(1) if m else nm
        for d in sorted(glob.glob(os.path.join(r, "push_*")), key=lambda x: int(x.rsplit("_", 1)[1])):
            if not os.path.exists(os.path.join(d, "traj.npz")):
                continue
            x = audit_push(d, g)
            if x is None:
                continue
            rows[key].append(x)
            if a.per_push:
                print(f"{nm}/{os.path.basename(d)}: " + " ".join(
                    f"{k_}={v:.1f}" if isinstance(v, float) else f"{k_}={v}" for k_, v in x.items() if k_[0] != "_"))
    hdr = ("group", "pushes", "landed", "exec_miss", "plan_miss", "no_effect", "wasted", "repos/push", "progress",
           "end_err", "drift", "spin", "eff", "t [s]", "pred_gain", "gain", "lost", "collat")
    print("| " + " | ".join(hdr) + " |")
    print("|" + "---|" * len(hdr))
    for key in sorted(rows):
        X = rows[key]
        n = len(X)
        c = lambda v: sum(1 for x in X if x["verdict"] == v)      # noqa: E731
        med = lambda f: float(np.nanmedian([x[f] for x in X]))  # noqa: E731
        print(f"| {key} | {n} | {c('landed')} | {c('exec_miss')} | {c('plan_miss')} | {c('no_effect')} | "
              f"{sum(x['wasted'] for x in X)} | {np.mean([x['repos'] for x in X]):.2f} | {med('progress'):.2f} | "
              f"{med('end_err'):.0f} | {med('drift'):.1f} | {med('spin'):.0f} | {med('eff'):.2f} | {med('time'):.1f} | "
              f"{sum(x['pred_gain'] for x in X)} | {sum(x['gain'] for x in X)} | {sum(x['lost'] for x in X)} | "
              f"{sum(x['collateral'] for x in X)} |")


if __name__ == "__main__":
    main()
