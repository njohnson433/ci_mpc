#!/usr/bin/env python3
"""Compare tracker replays (replay_tracker.py outputs) of one recorded run, no ground truth needed:
  frozen     share of track messages while the pusher is at the box whose position did not change over the last 0.3 s
  jump       position change when a frozen spell (> 0.3 s) ends: how wrong the held estimate was
  inside     the pusher (real FK position from the run) can never be inside the box: share of pushing messages with the
             pusher surface > 3 mm inside the estimated box, and the median depth of those -> estimate error lower bound
Usage: compare_replays.py RUN_DIR REPLAY_DIR [REPLAY_DIR ...]"""
import json, math, os, re, sys
import numpy as np


def box_sd(p, c, yaw, half):
    R = np.array([[math.cos(yaw), math.sin(yaw)], [-math.sin(yaw), math.cos(yaw)]])
    q = np.abs(R @ (p - c)) - half
    return np.linalg.norm(np.maximum(q, 0)) + min(q.max(), 0.0)


def main():
    run, reps = sys.argv[1], sys.argv[2:]
    S = json.load(open(os.path.join(run, "summary.json")))
    half = float(S["args"]["object"].split(":")[1].split("x")[0]) / 2
    r_p = S["args"].get("ee_radius", 0.0088)
    st = [json.loads(l)["data"] for l in open(os.path.join(run, "dash.jsonl")) if '"state"' in l[:40]]
    sw = np.array([s["wall"] for s in st]); ee = np.array([s["ee"] for s in st])
    print(f"{'replay':16s} {'push msgs':>9s} {'age>0.5s':>8s} {'jump med/p90/max mm':>21s} {'n':>4s} {'inside>3mm':>10s} {'depth med mm':>12s}")
    for r in reps:
        T = [json.loads(l) for l in open(os.path.join(r, "tracks.jsonl"))]
        box = np.array([s_["box"] for s_ in st])
        tracks = {}
        for x in T:
            tracks.setdefault(x["id"], []).append(x)
        per = {}
        for tid, L in tracks.items():
            tt = np.array([x["t"] for x in L]); u = np.r_[True, np.diff(tt) > 1e-6]
            L = [x for x, k in zip(L, u) if k]
            per[tid] = (np.array([x["t"] for x in L]), np.array([[x["x"], x["y"]] for x in L]),
                        np.array([2 * math.atan2(x["qz"], x["qw"]) for x in L]))
        # at each of the run's 20 Hz samples: the replay track nearest the live estimate (ids can hand over); its newest
        # message stamped <= that time is the estimate in force (a held estimate keeps its stamp, so its age grows)
        push_s = (ee[:, 2] < 0.045)
        age = np.full(len(sw), np.nan); exy = np.zeros((len(sw), 2)); eyaw = np.zeros(len(sw))
        for k in range(len(sw)):
            best = None
            for tid, (tt, xx, yy) in per.items():
                j = np.searchsorted(tt, sw[k], side="right") - 1
                if j < 0 or sw[k] - tt[j] > 15:
                    continue
                d = np.linalg.norm(xx[j] - box[k, :2])
                if best is None or d < best[0]:
                    best = (d, sw[k] - tt[j], xx[j], yy[j])
            if best is not None:
                _, age[k], exy[k], eyaw[k] = best
        ok = np.isfinite(age)
        near = np.linalg.norm(ee[:, :2] - exy, axis=1) < 0.05
        m = ok & push_s & near
        gap = np.array([box_sd(ee[k, :2], exy[k], eyaw[k], half) - r_p for k in range(len(sw))]) * 1e3
        ins = gap[m] < -3
        tid0 = max(per, key=lambda q: len(per[q][0])); t, xy = per[tid0][0], per[tid0][1]
        # jumps: position change between consecutive distinct updates that were > 0.3 s apart, while pushing
        dt = np.diff(t); dxy = np.linalg.norm(np.diff(xy, axis=0), axis=1) * 1e3
        kk = np.searchsorted(sw, t[1:]).clip(0, len(sw) - 1)
        sel = (dt > 0.3) & push_s[kk]
        jumps = dxy[sel] if sel.any() else np.array([0.0])
        print(f"{os.path.basename(r.rstrip('/')):16s} {m.sum():9d} {100 * np.mean(age[m] > 0.5):6.0f}% "
              f"{np.median(jumps):7.1f} /{np.percentile(jumps, 90):5.1f} /{jumps.max():5.1f} {sel.sum():4d} "
              f"{100 * ins.mean():9.0f}% {(-np.median(gap[m][ins])) if ins.any() else 0:12.1f}   age med {np.median(age[m]):.2f} p90 {np.percentile(age[m], 90):.2f} max {np.max(age[m]):.2f} s")
        log = [l for l in open(os.path.join(r, "perception.log")) if "frames" in l]
        m = re.search(r"color \{[^}]*\}", log[-1]) if log else None
        if m and m.group(0) != "color {}":
            print(f"{'':16s} {m.group(0)}")


if __name__ == "__main__":
    main()
