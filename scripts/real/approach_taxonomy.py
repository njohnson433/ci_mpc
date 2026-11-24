#!/usr/bin/env python3
"""Problem 2 (src-f1, 2026-11-24): how do APPROACHES fail on the robot? Every logged approach = from the start of a
descent (runner start or a C3+ reposition) until first contact or the end of that C3 phase. Classified as:
  landing     f_z < -4 N with the tip above 9.5 mm (came down on a pin)
  wrong_side  first contact with the tip beside / in front of the pin (cos(tip->pin, pin->target) < 0.3)
  launch      pin moves > 8 mm (net, median-filtered track) within 0.6 s after first contact
  hover       tip within 6 mm of the pin outline for > 3 s after landing without the pin moving 3 mm (no push)
  no_contact  phase ended without the tip reaching 2 mm of the outline
  clean       first contact behind the pin, no launch, pin moving
Per approach also: source (runner start / repos), descent shape (max xy speed while descending below 20 mm), time from
descent start to contact, run / executor stack. Output: counts per run and overall + ~/ci_mpc_runs/real/approach_taxonomy.json

    approach_taxonomy.py [--runs pinpush_1549 ...]   (default: all pinpush runs with traj.npz since 11-20)
"""
import argparse
import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.expanduser("~/franka_ros2_ws/src/ci_mpc/ci_mpc_planner"))
from ci_mpc_planner import declutter as DC  # noqa: E402

R = os.path.expanduser("~/ci_mpc_runs/real/mpc_free")
RT = 0.0031


def gap(tip, pose):
    return min(DC.poly_dist(np.asarray(tip)[None] + 1e-6 * np.eye(2), q) for q in DC.pin_polys(pose)) - RT


def medf(a, w=3):
    out = np.empty_like(a)
    for i in range(len(a)):
        out[i] = np.median(a[max(0, i - w):i + w + 1], axis=0)
    return out


def stack_of(args):
    s = args.get("set") or []
    if any("exec_pin_motion=True" in x for x in s):
        return "executor"
    if int(args.get("multi") or 0):
        return "multi"
    if (args.get("ff_adapt") == "on"):
        return "ffa"
    return "plain"


def approaches(d):
    try:
        s = json.load(open(d + "/summary.json"))
        z = np.load(d + "/traj.npz", allow_pickle=True)
    except Exception:
        return []
    if z["obj"].ndim != 2 or not s.get("declutter"):
        return []
    tg = np.array(s["declutter"]["target"][:2])
    t, m, ee, o, yw, fe = z["t"], z["mode"], z["ee"], z["obj"][:, :2], z["yaw"], z["f_ext"]
    om = medf(o)
    out = []
    # descent starts: first sample, and every repos -> C3 transition (the C3 phase begins after a descent)
    starts = [0] + [i for i in range(1, len(t)) if m[i] == 0 and m[i - 1] == 1]
    ends = starts[1:] + [len(t)]
    for k, (a, b) in enumerate(zip(starts, ends)):
        # the descent itself: from the last sample >= 20 mm before this C3 phase (or the start)
        dstart = a
        j = a
        while j > 0 and ee[j, 2] < 0.020:
            j -= 1
        dstart = j
        idx = np.arange(a, b)
        if len(idx) < 3:
            continue
        g = np.array([gap(ee[i, :2], (o[i, 0], o[i, 1], yw[i])) for i in idx])
        land = [i for i in range(dstart, b) if fe[i, 2] < -4.0 and ee[i, 2] > 0.0095]
        rec = dict(src="runner start" if k == 0 else "repos", t0=float(t[a]))
        desc = np.arange(dstart, min(b, len(t) - 1))
        low = desc[ee[desc, 2] < 0.020]
        if len(low) > 1:
            v = np.linalg.norm(np.diff(ee[low, :2], axis=0), axis=1) / np.maximum(np.diff(t[low]), 1e-3)
            rec["descent_xy_speed_max"] = float(v.max())
        if land:
            rec["cls"] = "landing"; out.append(rec); continue
        ic = np.where(g < 0.002)[0]
        if len(ic) == 0:
            rec["cls"] = "no_contact"; out.append(rec); continue
        i1 = idx[ic[0]]
        rec["t_to_contact"] = float(t[i1] - t[dstart])
        a_ = o[i1] - ee[i1, :2]; b_ = tg - o[i1]
        cs = float(a_ @ b_ / (np.linalg.norm(a_) * np.linalg.norm(b_) + 1e-9))
        rec["side_cos"] = cs
        j6 = np.searchsorted(t, t[i1] + 0.6)
        # net displacement (frame-to-frame speeds are tracker noise: 0.9 mm jitter at 18 Hz ~ 25 mm/s)
        rec["pin_disp_06"] = float(np.linalg.norm(om[min(j6, len(t) - 1)] - om[i1]))
        near = idx[(g < 0.006)]
        near = near[near >= i1]
        hov = False
        if len(near) > 1:
            j3 = np.searchsorted(t, t[i1] + 3.0)
            if t[near[-1]] - t[i1] > 3.0 and np.linalg.norm(om[min(j3, len(t) - 1)] - om[i1]) < 0.003:
                hov = True
        if cs < 0.3:
            rec["cls"] = "wrong_side"
        elif rec["pin_disp_06"] > 0.008:
            rec["cls"] = "launch"
        elif hov:
            rec["cls"] = "hover"
        else:
            rec["cls"] = "clean"
        out.append(rec)
    for r in out:
        r["stack"] = stack_of(s.get("args") or {})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=None)
    a = ap.parse_args()
    runs = a.runs or sorted({os.path.basename(p) for p in glob.glob(f"{R}/pinpush_*") if re.search(r"pinpush_\d", p)})
    allr = []
    for run in runs:
        for d in sorted([d for d in glob.glob(f"{R}/{run}/push_*") if re.search(r"push_\d+$", d)]):
            for r in approaches(d):
                r["run"] = run; r["push"] = os.path.basename(d); allr.append(r)
    print(f"{len(allr)} approaches in {len({r['run'] for r in allr})} runs")
    for key in ("src", "stack"):
        print(f"\nby {key}:")
        for v in sorted({r[key] for r in allr}):
            c = Counter(r["cls"] for r in allr if r[key] == v); n = sum(c.values())
            print(f"  {v:12s} n {n:3d}: " + ", ".join(f"{k} {c[k]} ({c[k]/n:.0%})" for k in ("clean", "wrong_side", "hover", "launch", "landing", "no_contact")))
    c = Counter(r["cls"] for r in allr); n = len(allr)
    print("\noverall: " + ", ".join(f"{k} {c[k]} ({c[k]/n:.0%})" for k in ("clean", "wrong_side", "hover", "launch", "landing", "no_contact")))
    tc = [r["t_to_contact"] for r in allr if "t_to_contact" in r]
    print(f"time from descent start to first contact: median {np.median(tc):.1f} s, p90 {np.percentile(tc, 90):.1f} s")
    ds = [r["descent_xy_speed_max"] for r in allr if r["cls"] == "landing" and "descent_xy_speed_max" in r]
    dc = [r["descent_xy_speed_max"] for r in allr if r["cls"] != "landing" and "descent_xy_speed_max" in r]
    if ds:
        print(f"max sideways speed while descending below 20 mm: landings median {1e3*np.median(ds):.0f} mm/s vs others {1e3*np.median(dc):.0f} mm/s")
    json.dump(allr, open(os.path.expanduser("~/ci_mpc_runs/real/approach_taxonomy.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
