#!/usr/bin/env python3
"""Offline replay of pin_tracker.py --track-others (2026-12-01) on a recorded push: tracks the neighbours within R of
the pushed pin through both wrist cameras' recorded colour frames, with the tracker's per-neighbour logic (warm-started
refine, every other pin masked, jump / yaw gates, per-camera fusion within --fuse-age). The pushed pin's pose for the
masks comes from the run's own pin_tracks.jsonl at each frame stamp.

Inputs (as pin_tracker_replay.py): cam_<k>.mp4 + .avi.frames.csv, push_N/{traj.npz, dash.jsonl, summary.json,
pin_tracks.jsonl}, the tool calibration.

  nb_tracker_replay.py RUN_DIR PUSH [--radius 0.03] [--tip X,Y]   (prints each neighbour's path; --tip: distance of
                                                                    that point to every neighbour's final outline)
"""
import argparse
import csv
import json
import math
import os
import sys

import cv2
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
import pin_detect_zed as PD  # noqa: E402
import plan_ik_check as pik  # noqa: E402
from ci_mpc_planner import declutter as DC  # noqa: E402
from pin_tracker_replay import FLANGE_PROFILE, HANDEYE, INTR  # noqa: E402


def outline_dist(pt, pose):
    """signed distance [m] from point pt to the pin outline (negative = inside)."""
    best = 1e9
    for P in DC.pin_polys(tuple(pose)):
        c = P.mean(0)
        ax, ay = P[1] - P[0], P[2] - P[1]
        hx, hy = np.linalg.norm(ax) / 2, np.linalg.norm(ay) / 2
        ux, uy = ax / np.linalg.norm(ax), ay / np.linalg.norm(ay)
        v = np.asarray(pt, float) - c
        px, py = abs(v @ ux) - hx, abs(v @ uy) - hy
        best = min(best, math.hypot(max(px, 0), max(py, 0)) + min(max(px, py), 0))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("push", type=int)
    ap.add_argument("--radius", type=float, default=0.03)
    ap.add_argument("--max-jump", type=float, default=0.015)
    ap.add_argument("--lock-radius", type=float, default=0.012)
    ap.add_argument("--fuse-age", type=float, default=0.2)
    ap.add_argument("--dilate", type=int, default=8)
    ap.add_argument("--overlap", type=float, default=0.002, help="[m] allowed overlap with another pin (pose noise)")
    ap.add_argument("--tip", default="", help="x,y [m]: report its distance to each neighbour's final outline")
    a = ap.parse_args()
    pd_ = os.path.join(a.run, f"push_{a.push}")
    S = json.load(open(os.path.join(pd_, "summary.json")))
    tool = yaml.safe_load(open(S["args"]["tool"]))
    tip_f, ax_f, rad = np.array(tool["tip_flange"], float), np.array(tool["axis_flange"], float), float(tool["radius"])
    he_doc = yaml.safe_load(open(HANDEYE))
    he = {c["topic_name"]: np.array(c["T_ee_cam"], float) for c in he_doc["cameras"]}
    q_off = np.array(he_doc["joint_offsets_rad"], float)
    arm = pik.Arm(pik.URDF, FLANGE_PROFILE)
    tz = float(S.get("table_z") or 0.0033)
    others = [np.array(o, float) for o in S.get("others", [])]
    z = np.load(os.path.join(pd_, "traj.npz"), allow_pickle=True)
    st = [json.loads(l) for l in open(os.path.join(pd_, "dash.jsonl"))]
    tw = np.array([r["ts"] for r in st if r.get("type") == "state"])
    Q = np.asarray(z["q"], float)
    n = min(len(tw), len(Q))
    tw, Q = tw[:n], Q[:n]
    T = [json.loads(l) for l in open(os.path.join(pd_, "pin_tracks.jsonl"))]
    tt = np.array([r["t"] for r in T])
    tgt0 = np.array([T[0]["xy"][0], T[0]["xy"][1], T[0]["yaw"]])

    def target_at(t):
        i = int(np.clip(np.searchsorted(tt, t), 0, len(T) - 1))
        return np.array([T[i]["xy"][0], T[i]["xy"][1], T[i]["yaw"]])

    nbs = {j: dict(pose=o.copy(), scan=o.copy(), t=None, locked=False, last_fit={}, path=[], fits=0, tries=0)
           for j, o in enumerate(others) if DC.min_pin_dist(0, [tuple(tgt0), tuple(o)]) <= a.radius}
    print(f"replay {pd_}: target start ({tgt0[0]:.4f}, {tgt0[1]:.4f}), neighbours within {a.radius * 1e3:.0f} mm: "
          f"{ {j: np.round(v['scan'][:2], 4).tolist() for j, v in nbs.items()} }")
    if not nbs:
        return
    kern = np.ones((2 * a.dilate + 1, 2 * a.dilate + 1), np.uint8)
    # both cameras' frames, merged by image stamp (the live tracker handles them as they arrive)
    frames = []
    caps = {}
    for k in ("camera_1", "camera_2"):
        rows = list(csv.DictReader(open(os.path.join(a.run, f"cam_{k}.avi.frames.csv"))))
        caps[k] = cv2.VideoCapture(os.path.join(a.run, f"cam_{k}.mp4"))
        frames += [(float(r["stamp"]), k, i) for i, r in enumerate(rows)]
    frames.sort()
    pos = {k: -1 for k in caps}
    imgs = {}

    def frame(k, i):
        while pos[k] < i:
            ok, im = caps[k].read()
            pos[k] += 1
            if not ok:
                return None
            imgs[k] = im
        return imgs.get(k)

    for stamp, k, i in frames:
        img = frame(k, i)
        if img is None or stamp < tw[0] or stamp > tw[-1]:
            continue
        q = np.array([np.interp(stamp, tw, Q[:, jj]) for jj in range(7)])
        pf, Rf = arm.fk(q + q_off)
        T_bf = np.eye(4)
        T_bf[:3, :3], T_bf[:3, 3] = Rf, pf
        cam = PD.Cam.from_KT(INTR[k], T_bf @ he[k])
        ign = PD.robot_ignore_mask(cam, img.shape[:2], T_bf, tip_f, ax_f, rad)
        tgt = target_at(stamp)
        now = [nbs[jj]["pose"] if jj in nbs else o for jj, o in enumerate(others)]
        for j, nb in nbs.items():
            poses = [tgt] + [p_ for jj, p_ in enumerate(now) if jj != j]
            hm, sm = PD.render(cam, poses, tz, img.shape[:2], np.zeros(2))
            m = cv2.dilate((hm | sm).astype(np.uint8), kern).astype(bool)
            th, ts = PD.render(cam, [nb["pose"]], tz, img.shape[:2], np.zeros(2))
            m &= ~cv2.dilate((th | ts).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
            nb["tries"] += 1
            pose, info = PD.refine(img, cam, nb["pose"], tz, ignore=ign | m)
            if not info["ok"]:
                continue
            dyaw = abs((pose[2] - nb["pose"][2] + math.pi) % (2 * math.pi) - math.pi)
            if np.linalg.norm(pose[:2] - nb["pose"][:2]) > (a.max_jump if nb["locked"] else a.lock_radius) or \
                    dyaw > math.radians(45):
                continue
            # rigid pins cannot overlap: a fit inside the pushed pin or another pin is a track swap / mixed fit
            if any(DC.pins_overlap(pose, p_, a.overlap) for p_ in poses):
                nb["overlap"] = nb.get("overlap", 0) + 1
                continue
            nb["fits"] += 1
            nb["last_fit"][k] = (np.asarray(pose, float), stamp)
            newest = max(v[1] for v in nb["last_fit"].values())
            use = [v[0] for v in nb["last_fit"].values() if newest - v[1] <= a.fuse_age]
            xy = np.mean([u[:2] for u in use], 0)
            yaw = math.atan2(np.mean([math.sin(u[2]) for u in use]), np.mean([math.cos(u[2]) for u in use]))
            nb["pose"], nb["t"], nb["locked"] = np.array([xy[0], xy[1], yaw]), newest, True
            nb["path"].append((newest, xy[0], xy[1], yaw, len(use)))
    t_end = tw[-1]
    for j, nb in nbs.items():
        P = nb["path"]
        mv = np.linalg.norm(nb["pose"][:2] - nb["scan"][:2])
        tg_ = target_at(t_end)
        print(f"  (pushed pin at the end ({tg_[0]:.4f}, {tg_[1]:.4f}, {math.degrees(tg_[2]):.0f} deg); gap to neighbour {j}: "
              f"{DC.min_pin_dist(0, [tuple(tg_), tuple(nb['pose'])]) * 1e3:.1f} mm)")
        print(f"neighbour {j}: {nb['fits']} / {nb['tries']} fits accepted ({nb.get('overlap', 0)} rejected as overlapping), scan ({nb['scan'][0]:.4f}, {nb['scan'][1]:.4f}, "
              f"{math.degrees(nb['scan'][2]):.0f} deg) -> final ({nb['pose'][0]:.4f}, {nb['pose'][1]:.4f}, "
              f"{math.degrees(nb['pose'][2]):.0f} deg): moved {mv * 1e3:.1f} mm; last fit "
              f"{'never' if nb['t'] is None else '%.1f s before the end' % (t_end - nb['t'])}")
        for r in P[::max(1, len(P) // 8)]:
            print(f"    t {r[0] - tw[0]:6.1f} s  ({r[1]:.4f}, {r[2]:.4f}, {math.degrees(r[3]):4.0f} deg)  cams {r[4]}")
        if a.tip:
            tp = [float(v) for v in a.tip.split(",")]
            print(f"    tip ({tp[0]:.4f}, {tp[1]:.4f}): {outline_dist(tp, nb['pose']) * 1e3:+.1f} mm to the TRACKED outline, "
                  f"{outline_dist(tp, nb['scan']) * 1e3:+.1f} mm to the scan outline")


if __name__ == "__main__":
    main()
