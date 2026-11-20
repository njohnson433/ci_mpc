#!/usr/bin/env python3
"""Offline replay of pin_tracker.py's per-frame logic on a recorded push (2026-11-20, pinpush_1335 push 7: the track
jumped 6 mm, then relocation failed for 10 s with a clear view -> "box track lost" abort).

Inputs from the run dir: cam_<k>.mp4 + .avi.frames.csv (wrist colour at 15 fps, image stamps), push_N/traj.npz (q at
20 Hz, runner clock) + dash.jsonl (wall clock of the same samples), push_N/summary.json (pin hint, the other pins),
the tool calibration. For every frame in the window it runs what the tracker runs: refine() warm-started at the
estimate (normal mode) AND the relocation detect() around the estimate, and reports why candidates are rejected.

  pin_tracker_replay.py RUN_DIR PUSH [--est x,y,yaw_deg] [--t0 WALL --t1 WALL]   (ROS env + ~/.local/ros_numpy1)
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
import pin_detect_zed as PD  # noqa: E402
import plan_ik_check as pik  # noqa: E402

HANDEYE = os.path.join(HERE, "..", "..", "ci_mpc_perception", "config", "wrist_gemini_handeye.yaml")
FLANGE_PROFILE = os.path.join(HERE, "desk_ee_none_flange.endeffector-profile.json")
INTR = {"camera_1": [408.95, 408.94, 420.64, 264.96], "camera_2": [408.91, 408.80, 429.83, 265.11]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("push", type=int)
    ap.add_argument("--est", default="", help="estimate to relocate around (default: the last published track)")
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--t1", type=float, default=0.0)
    ap.add_argument("--step", type=int, default=3, help="every n-th frame")
    ap.add_argument("--save", default="", help="dir: save annotated frames")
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
    # q(wall): traj samples <-> dash state timestamps (same loop iteration)
    z = np.load(os.path.join(pd_, "traj.npz"), allow_pickle=True)
    st = [json.loads(l) for l in open(os.path.join(pd_, "dash.jsonl"))]
    tw = np.array([r["ts"] for r in st if r.get("type") == "state"])
    Q = np.asarray(z["q"], float)
    n = min(len(tw), len(Q))
    tw, Q = tw[:n], Q[:n]
    tracks = [json.loads(l) for l in open(os.path.join(pd_, "pin_tracks.jsonl"))]
    if a.est:
        e = [float(v) for v in a.est.split(",")]
        est = np.array([e[0], e[1], math.radians(e[2])])
    else:
        est = np.array([tracks[-1]["xy"][0], tracks[-1]["xy"][1], tracks[-1]["yaw"]])
    t0 = a.t0 or tracks[-1]["t"]
    t1 = a.t1 or tw[-1]
    print(f"replay {pd_}: estimate ({est[0]:.4f}, {est[1]:.4f}, {math.degrees(est[2]):.0f} deg), window {t0:.1f}..{t1:.1f} "
          f"(last track {tracks[-1]['t']:.1f}), {len(others)} other pins")
    kern = np.ones((17, 17), np.uint8)
    if a.save:
        os.makedirs(a.save, exist_ok=True)
    for k in ("camera_1", "camera_2"):
        rows = list(csv.DictReader(open(os.path.join(a.run, f"cam_{k}.avi.frames.csv"))))
        cap = cv2.VideoCapture(os.path.join(a.run, f"cam_{k}.mp4"))
        fi = 0
        stats = dict(frames=0, refine_ok=0, det=0, det_near=0, det_kept=0)
        while True:
            ok, img = cap.read()
            if not ok or fi >= len(rows):
                break
            stamp = float(rows[fi]["stamp"])
            fi += 1
            if stamp < t0 or stamp > t1 or (fi % a.step):
                continue
            if stamp < tw[0] or stamp > tw[-1]:
                continue
            q = np.array([np.interp(stamp, tw, Q[:, j]) for j in range(7)])
            pf, Rf = arm.fk(q + q_off)
            T_bf = np.eye(4)
            T_bf[:3, :3], T_bf[:3, 3] = Rf, pf
            cam = PD.Cam.from_KT(INTR[k], T_bf @ he[k])
            ign = PD.robot_ignore_mask(cam, img.shape[:2], T_bf, tip_f, ax_f, rad)
            # tracker: others_mask while relocating
            om = np.zeros(img.shape[:2], bool)
            if others:
                hm, sm = PD.render(cam, others, tz, img.shape[:2], np.zeros(2))
                om = cv2.dilate((hm | sm).astype(np.uint8), kern).astype(bool)
                th, ts = PD.render(cam, [est], tz, img.shape[:2], np.zeros(2))
                om &= ~cv2.dilate((th | ts).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
            stats["frames"] += 1
            pose_r, info_r = PD.refine(img, cam, est, tz, ignore=ign)
            if info_r["ok"]:
                stats["refine_ok"] += 1
            roi = PD.roi_from_region(cam, (est[0] - 0.05, est[0] + 0.05, est[1] - 0.05, est[1] + 0.05), tz, img.shape[:2])
            try:
                det, _, _ = PD.detect(img, cam, tz, roi, ignore=ign | om, verbose=False)
            except Exception as ex:                       # noqa: BLE001
                det = []
                print(f"  {k} {stamp:.1f}: detect raised {ex}")
            stats["det"] += len(det)
            why = []
            for d in det:
                dd = float(np.linalg.norm(d[:2] - est[:2]))
                closer = all(dd < float(np.linalg.norm(d[:2] - o[:2])) for o in others)
                if dd < 0.03:
                    stats["det_near"] += 1
                tag = ""
                if dd < 0.03 and closer:
                    # the live tracker's next step (yaw_known): flip to the hypothesis nearest the estimate's yaw,
                    # refine, keep only ok and <= 60 deg from the estimate
                    d_ = np.array(d, float)
                    if abs((d_[2] - est[2] + math.pi) % (2 * math.pi) - math.pi) > math.pi / 2:
                        d_ = np.array([d_[0] - 0.0075 * math.cos(d_[2]), d_[1] - 0.0075 * math.sin(d_[2]), d_[2] + math.pi])
                        tag += " flipped"
                    d2_, inf_ = PD.refine(img, cam, d_, tz, ignore=ign | om)
                    dy = abs((d2_[2] - est[2] + math.pi) % (2 * math.pi) - math.pi)
                    if not inf_["ok"]:
                        tag += " REFINE-FAIL"
                    elif dy > math.radians(95):
                        tag += f" YAW-REJECT ({math.degrees(dy):.0f} deg)"
                    else:
                        stats["det_kept"] += 1
                        tag += f" kept yaw {math.degrees(d2_[2]):.0f}"
                why.append(f"({d[0]:.4f},{d[1]:.4f},{math.degrees(d[2]):.0f}) {dd * 1e3:.0f} mm{'' if closer else ' closer-to-other'}{tag}")
            # how much of the true pin region is masked (tool / others)
            th, ts = PD.render(cam, [est], tz, img.shape[:2], np.zeros(2))
            tm = th | ts
            frac_tool = float((tm & ign).sum() / max(tm.sum(), 1))
            frac_oth = float((tm & om).sum() / max(tm.sum(), 1))
            inside = tm.sum() > 0
            print(f"  {k} {stamp - t0:5.1f} s: refine {'OK ' if info_r['ok'] else 'no '}"
                  f"{'' if not info_r['ok'] else '(%.4f,%.4f)' % (pose_r[0], pose_r[1])} | pin px {int(tm.sum())} "
                  f"tool-masked {frac_tool:.0%} others-masked {frac_oth:.0%} | detections: {'; '.join(why) or 'none'}")
            if a.save:
                vis = img.copy()
                vis[ign] = (vis[ign] * 0.4 + np.array([0, 0, 160]) * 0.6).astype(np.uint8)
                vis[om] = (vis[om] * 0.4 + np.array([160, 0, 0]) * 0.6).astype(np.uint8)
                cv2.imwrite(os.path.join(a.save, f"{k}_{stamp - t0:05.1f}.png"), vis)
        print(f"{k}: {stats}")


if __name__ == "__main__":
    main()
