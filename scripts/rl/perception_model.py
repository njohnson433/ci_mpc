#!/usr/bin/env python3
"""Phase 0.3 of docs/PLAN_principled_2026-11-26.md: perception (pin tracker) model from the logged real pushes.

Ground truth where it is known:
  untouched pin  = the first seconds of a push while the tip is > 40 mm from the pin (nobody touches it): the track's
                   scatter about its own median is pure measurement noise; split by camera count
  non-penetration = the measured tip (kinematics, sub-mm) cannot be inside the pin: penetration of the tip disc into the
                   tracked footprint is a LOWER BOUND of the contact-normal perception error near the tip
  jumps          = track steps > 5 mm within 0.1 s while the tip is > 40 mm away (the pin is not being pushed)
Per bin of tip distance (occlusion) it reports noise, two-camera disagreement, one-camera share and penetration.
Output: ~/ci_mpc_runs/rl/perception_model.json (consumed by the simulator side in 0.4).
    perception_model.py [--data ~/ci_mpc_runs/rl/real_push_dataset.jsonl]
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import push_env as E  # noqa: E402
import robot_replay_calib as RC  # noqa: E402

R_TIP = 0.0031
BINS = [(0.0, 0.010), (0.010, 0.025), (0.025, 0.040), (0.040, 1.0)]   # tip to pin outline distance [m]


def load_push(src):
    d = os.path.join(RC.RUNS, src)
    z = np.load(d + "/traj.npz", allow_pickle=True)
    st = next(json.loads(l)["data"] for l in open(d + "/dash.jsonl") if '"type": "state"' in l)
    off = st["wall"] - st["t"]
    T = [json.loads(l) for l in open(d + "/pin_tracks.jsonl") if l.strip()]
    tw = np.array([r["t"] for r in T]) - off
    tip = np.array([np.interp(tw, z["t"], z["ee"][:, k]) for k in range(2)]).T
    return T, tw, tip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.expanduser("~/ci_mpc_runs/rl/real_push_dataset.jsonl"))
    ap.add_argument("--out", default=os.path.expanduser("~/ci_mpc_runs/rl/perception_model.json"))
    a = ap.parse_args()
    D = [json.loads(l) for l in open(a.data)]
    noise = {1: [], 2: []}                 # (dx, dy, dyaw) about the untouched median
    per_bin = [dict(one=[], dis=[], pen=[], n=0) for _ in BINS]
    jumps, far_time = 0, 0.0
    for p in D:
        try:
            T, tw, tip = load_push(p["src"])
        except (OSError, StopIteration, KeyError, ValueError):
            continue
        if len(T) < 10:
            continue
        xy = np.array([r["xy"] for r in T])
        yaw = np.array([r["yaw"] for r in T])
        sd = np.array([E._rect_sd(tip[k], np.r_[xy[k], yaw[k]])[0] for k in range(len(T))])
        # untouched window: from the start until the tip first comes within 40 mm of the outline
        first_near = np.argmax(sd < 0.040) if (sd < 0.040).any() else len(T)
        if first_near >= 10:
            w = slice(0, first_near)
            for nc in (1, 2):
                m = np.array([r.get("n_cams") == nc for r in T[w]])
                if m.sum() >= 5:
                    dxy = xy[w][m] - np.median(xy[w][m], axis=0)
                    dyw = (yaw[w][m] - np.median(yaw[w][m]) + math.pi) % (2 * math.pi) - math.pi
                    noise[nc] += [np.r_[dxy[k], dyw[k]] for k in range(len(dxy))]
        for b, (lo, hi) in enumerate(BINS):
            m = (sd >= lo) & (sd < hi)
            per_bin[b]["n"] += int(m.sum())
            per_bin[b]["one"] += [r.get("n_cams") == 1 for r, k in zip(T, m) if k]
            per_bin[b]["dis"] += [np.linalg.norm(np.subtract(r["per"][0][:2], r["per"][1][:2]))
                                  for r, k in zip(T, m) if k and len(r.get("per") or []) >= 2]
            per_bin[b]["pen"] += list(np.maximum(R_TIP - sd[m], 0.0))
        j = np.searchsorted(tw, tw - 0.1)
        stp = np.linalg.norm(xy - xy[j], axis=1)
        far = sd > 0.040
        jumps += int(np.sum((stp > 0.005) & far))
        far_time += float(np.sum(np.diff(tw)[far[1:]])) if len(tw) > 1 else 0.0
    q = lambda x, s: float(np.percentile(x, s)) if len(x) else float("nan")
    model = dict(noise={}, bins=[], jumps_per_s_far=jumps / max(far_time, 1e-6))
    print("untouched-pin noise (scatter about the median while the tip is > 40 mm away):")
    for nc, v in noise.items():
        v = np.array(v)
        if len(v):
            model["noise"][nc] = dict(pos_sd_mm=float(v[:, :2].std(0).mean() * 1e3), yaw_sd_deg=float(np.degrees(v[:, 2].std())), n=len(v))
            print(f"  {nc} camera(s): pos sd {model['noise'][nc]['pos_sd_mm']:.2f} mm, yaw sd {model['noise'][nc]['yaw_sd_deg']:.2f} deg (n {len(v)})")
    print(f"jumps (> 5 mm / 0.1 s, tip > 40 mm away): {jumps} in {far_time:.0f} s = {model['jumps_per_s_far'] * 60:.2f} / min")
    print("by tip distance to the pin outline:")
    for (lo, hi), b in zip(BINS, per_bin):
        pen = np.array(b["pen"]) * 1e3
        dis = np.array(b["dis"]) * 1e3
        row = dict(lo_mm=lo * 1e3, hi_mm=hi * 1e3, n=b["n"], one_cam=float(np.mean(b["one"])) if b["one"] else float("nan"),
                   disagree_med_mm=q(dis, 50), disagree_p90_mm=q(dis, 90),
                   pen_share=float(np.mean(pen > 0.5)) if len(pen) else float("nan"), pen_p90_mm=q(pen, 90))
        model["bins"].append(row)
        print(f"  {lo * 1e3:4.0f}-{min(hi, 0.999) * 1e3:4.0f} mm: n {b['n']:6d}  one-camera {row['one_cam']:.2f}  "
              f"disagree med / p90 {row['disagree_med_mm']:.1f} / {row['disagree_p90_mm']:.1f} mm  "
              f"tip inside pin > 0.5 mm: {row['pen_share'] * 100:.0f} % (p90 depth {row['pen_p90_mm']:.1f} mm)")
    json.dump(model, open(a.out, "w"), indent=1)
    print("->", a.out)


if __name__ == "__main__":
    main()
