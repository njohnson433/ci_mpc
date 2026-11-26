#!/usr/bin/env python3
"""Offline replay test of a "look before you land" check (2026-11-26, robot landings pinpush_1004 / 1017).

Every C3 / repositioning DESCENT in the given runs (tip z from > 30 mm to < 14 mm within 2 s) is checked with a FRESH pin
detection from the wrist cameras at the hover point (the frame when the tip passes 35 mm), exactly as the live tracker
models the cameras: K (zedcal camera_info, scaled to the recorded 848 x 530 stream) x FK(q + joint offsets) x hand-eye,
tool / fingers masked (pin_detect_zed.robot_ignore_mask), pin_detect_zed.detect in a +-40 mm ROI around the landing xy.
Clearance at the COLLISION xy (tip xy when it passes the pin-top height, 13.5 mm) = min over detected pins of the signed distance to the
pin footprint (push_env geometry) minus the tip radius. Ground truth: LANDED = the force guard fired / f_z < -4 N with the
tip above 9.5 mm at the end of the descent. A check is useful if it flags the landings without flagging clean descents.
Also printed: the clearance by the MAP the runner used (scan / tracked poses), for comparison.
    check_descent_clearance.py pinpush_0921 pinpush_0947 pinpush_1004 pinpush_1017 [--margin 0.002]
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "rl"))
import cv2  # noqa: E402
import pin_detect_zed as PD  # noqa: E402
import plan_ik_check as pik  # noqa: E402
import push_env as E  # noqa: E402

RUNS = os.path.expanduser("~/ci_mpc_runs/real/mpc_free")
HANDEYE = os.path.join(HERE, "..", "..", "ci_mpc_perception", "config", "wrist_gemini_handeye.yaml")
FLANGE_PROFILE = os.path.join(HERE, "desk_ee_none_flange.endeffector-profile.json")
R_TIP = 0.0031


def intrinsics():
    out = {}
    for k in ("camera_1", "camera_2"):
        f = sorted(glob.glob(os.path.join(RUNS, f"zedcal_*/handeye/camera_info_{k}.json")))[-1]
        d = json.load(open(f))
        s = 848.0 / d["width"]
        K = d["K"]
        out[k] = (K[0] * s, K[4] * s, K[2] * s, K[5] * s)
    return out


def frame(video, idx):
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, im = cap.read()
    cap.release()
    return im if ok else None


def descents(z):
    """(i_hover, i_bottom) pairs: tip z falls from > 30 mm to < 14 mm within 2 s."""
    t, zz = z["t"], z["ee"][:, 2]
    out, i = [], 1
    while i < len(t):
        if zz[i - 1] > 0.035 >= zz[i]:
            j = i
            while j + 1 < len(t) and t[j + 1] - t[i] < 2.0 and zz[j + 1] <= zz[j] + 0.0005:
                j += 1
            if zz[j] < 0.014:
                out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--margin", type=float, default=0.002)
    a = ap.parse_args()
    he_doc = yaml.safe_load(open(HANDEYE))
    he = {c["topic_name"]: np.array(c["T_ee_cam"], float) for c in he_doc["cameras"]}
    q_off = np.array(he_doc["joint_offsets_rad"], float)
    arm = pik.Arm(pik.URDF, FLANGE_PROFILE)
    Ks = intrinsics()
    rows = []
    for run in a.runs:
        rd = os.path.join(RUNS, run)
        stamps = {k: np.array([float(r["stamp"]) for r in csv.DictReader(open(f"{rd}/cam_{k}.avi.frames.csv"))])
                  for k in Ks if os.path.exists(f"{rd}/cam_{k}.avi.frames.csv")}
        for pd_ in sorted(glob.glob(f"{rd}/push_*/traj.npz")):
            d = os.path.dirname(pd_)
            z = np.load(pd_, allow_pickle=True)
            s = json.load(open(d + "/summary.json"))
            sa = s["args"]
            table_z = float(sa.get("table_z") or 0.0025)
            tool = yaml.safe_load(open(sa["tool"]))
            tip_f, ax_f, rad = np.array(tool["tip_flange"], float), np.array(tool["axis_flange"], float), float(tool.get("radius", 0.003))
            try:
                st = next(json.loads(l)["data"] for l in open(d + "/dash.jsonl") if '"type": "state"' in l)
            except (OSError, StopIteration):
                continue
            off = st["wall"] - st["t"]
            others = [np.array(o, float) for o in (s.get("others") or [])]
            for i_h, i_b in descents(z):
                # collision point: where the tip passes the pin-top height (head top 10 mm + tip radius + 0.4 mm), NOT the
                # bottom of the descent (there C3 is already pressing against the target's side on purpose)
                zz = z["ee"][i_h:i_b + 1, 2]
                i_c = i_h + int(np.argmax(zz <= 0.0135)) if (zz <= 0.0135).any() else i_b
                land = z["ee"][i_c, :2]
                fz = z["f_ext"][max(0, i_b - 2):i_b + 3, 2]
                landed = bool((fz < -4.0).any() and z["ee"][i_b, 2] > 0.0095) or (i_b >= len(z["t"]) - 3 and "external force" in str(s.get("aborted")))
                tgt = np.r_[z["obj"][i_h, :2], z["yaw"][i_h]]
                map_cl = min([E._rect_sd(land, p)[0] for p in others + [tgt]]) - R_TIP
                det_cl, n_det = [], 0
                for k, ts in stamps.items():
                    tw = z["t"][i_h] + off
                    fi = int(np.argmin(abs(ts - tw)))
                    im = frame(f"{rd}/cam_{k}.mp4", fi)
                    if im is None:
                        continue
                    q = np.array([np.interp(z["t"][i_h], z["t"], z["q"][:, j]) for j in range(7)])
                    pf, Rf = arm.fk(q + q_off)
                    T_bf = np.eye(4)
                    T_bf[:3, :3], T_bf[:3, 3] = Rf, pf
                    cam = PD.Cam.from_KT(Ks[k], T_bf @ he[k])
                    ign = PD.robot_ignore_mask(cam, im.shape[:2], T_bf, tip_f, ax_f, rad)
                    roi = PD.roi_from_region(cam, (land[0] - 0.04, land[0] + 0.04, land[1] - 0.04, land[1] + 0.04), table_z, im.shape[:2])
                    try:
                        poses, _, _ = PD.detect(im, cam, table_z, roi, ignore=ign, verbose=False)
                    except Exception:  # noqa: BLE001
                        continue
                    n_det += len(poses)
                    if poses:
                        det_cl.append(min(E._rect_sd(land, p)[0] for p in poses) - R_TIP)
                dcl = min(det_cl) if det_cl else float("nan")
                flag = (dcl < a.margin) if det_cl else None
                rows.append((run, os.path.basename(d), landed, map_cl, dcl, flag, n_det))
                print(f"{run}/{os.path.basename(d)} descent t {z['t'][i_h] - z['t'][0]:5.1f} s: LANDED {landed!s:5s} | map clearance "
                      f"{map_cl * 1e3:5.1f} mm | fresh-detection clearance {dcl * 1e3:5.1f} mm ({n_det} pins seen) -> "
                      f"{'FLAG' if flag else ('ok' if flag is False else 'no detection')}", flush=True)
    L = [r for r in rows if r[2]]
    C = [r for r in rows if not r[2]]
    print(f"\n{len(rows)} descents: {len(L)} landings, {len(C)} clean")
    print(f"  fresh detection flags landings: {sum(1 for r in L if r[5])} / {len(L)}; false alarms on clean descents: "
          f"{sum(1 for r in C if r[5])} / {len(C)} (no detection: {sum(1 for r in rows if r[5] is None)})")
    print(f"  map (what the runner used) would flag landings: {sum(1 for r in L if r[3] < a.margin)} / {len(L)}; clean: "
          f"{sum(1 for r in C if r[3] < a.margin)} / {len(C)}")


if __name__ == "__main__":
    main()
