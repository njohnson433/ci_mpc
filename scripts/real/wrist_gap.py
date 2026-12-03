#!/usr/bin/env python3
"""(src-pa 2026-12-03) Can the WRIST cameras measure the tip-pin gap better than ZED-tracked pin + kinematic tip?

Ground truth: push events (contact_bias.events_of: the tracked pin clearly moving with the tip) -> the true gap is ~0.
At each event (subsampled), both wrist frames (recorded mp4, frames.csv stamps) are read; the pin is detected
(pin_detect_zed.detect, ROI +-30 mm around the tracked pin, tool / fingers masked, camera = K x FK(q + offsets) x
hand-eye, exactly as check_descent_clearance.py / the live tracker) and the detection nearest the tracked pin (< 15 mm,
yaw aligned to the tracked yaw mod pi) is taken. Gap = outline distance(kinematic tip, pose) - r_tip with
  zed     the runner's tracked pose (what the planner used)
  wrist   the wrist detection (per camera; and the mean of both when both see it)
The wrist pin pose is expressed through the same kinematic chain as the tip (FK + hand-eye), so joint-offset / FK
errors largely cancel; the tool calibration does not.
Output: gap distribution (p10 / p50 / p90, |gap| p50) per source over the same events, detection rate.

    wrist_gap.py RUN [...] [--per-run 40]
"""
import argparse
import csv
import glob
import json
import math
import os
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "rl"))
import check_descent_clearance as CDC  # noqa: E402
import contact_bias as CB  # noqa: E402
import pin_detect_zed as PD  # noqa: E402
import plan_ik_check as pik  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--per-run", type=int, default=40)
    a = ap.parse_args()
    he_doc = yaml.safe_load(open(CDC.HANDEYE))
    he = {c["topic_name"]: np.array(c["T_ee_cam"], float) for c in he_doc["cameras"]}
    q_off = np.array(he_doc["joint_offsets_rad"], float)
    arm = pik.Arm(pik.URDF, CDC.FLANGE_PROFILE)
    Ks = CDC.intrinsics()
    rows = []
    for run in a.runs:
        rd = run if os.path.isabs(run) else os.path.join(CDC.RUNS, run)
        stamps = {k: np.array([float(r["stamp"]) for r in csv.DictReader(open(f"{rd}/cam_{k}.avi.frames.csv"))])
                  for k in Ks if os.path.exists(f"{rd}/cam_{k}.avi.frames.csv")}
        evs = []
        for pd_ in sorted(glob.glob(f"{rd}/push_*/traj.npz")):
            d = os.path.dirname(pd_)
            for e in CB.events_of(d):
                e["pd"] = d
                evs.append(e)
        if len(evs) > a.per_run:
            evs = [evs[i] for i in np.linspace(0, len(evs) - 1, a.per_run).astype(int)]
        caps = {k: CDC.cv2.VideoCapture(f"{rd}/cam_{k}.mp4") for k in stamps}
        zc = {}
        n_ok = 0
        for e in evs:
            d = e["pd"]
            if d not in zc:
                z = np.load(d + "/traj.npz", allow_pickle=True)
                s = json.load(open(d + "/summary.json"))
                st = next(json.loads(l)["data"] for l in open(d + "/dash.jsonl") if '"type": "state"' in l)
                tool = yaml.safe_load(open(s["args"]["tool"]))
                zc[d] = (z, float(s["args"].get("table_z") or 0.0025), st["wall"] - st["t"],
                         np.array(tool["tip_flange"], float), np.array(tool["axis_flange"], float), float(tool.get("radius", 0.003)))
            z, table_z, off, tip_f, ax_f, rad = zc[d]
            i = int(np.argmin(np.abs(z["t"] - e["t"])))
            tip = z["ee"][i, :2].astype(float)
            pz = (float(z["obj"][i, 0]), float(z["obj"][i, 1]), float(np.unwrap(z["yaw"])[i]))
            g_z = CB.gap_and_normal(tip, pz)[0]
            q = z["q"][i].astype(float)
            pf, Rf = arm.fk(q + q_off)
            T_bf = np.eye(4)
            T_bf[:3, :3], T_bf[:3, 3] = Rf, pf
            gw = {}
            for k, ts in stamps.items():
                fi = int(np.argmin(np.abs(ts - (z["t"][i] + off))))
                if abs(ts[fi] - (z["t"][i] + off)) > 0.06:
                    continue
                caps[k].set(CDC.cv2.CAP_PROP_POS_FRAMES, fi)
                ok, im = caps[k].read()
                if not ok:
                    continue
                cam = PD.Cam.from_KT(Ks[k], T_bf @ he[k])
                ign = PD.robot_ignore_mask(cam, im.shape[:2], T_bf, tip_f, ax_f, rad)
                roi = PD.roi_from_region(cam, (pz[0] - 0.03, pz[0] + 0.03, pz[1] - 0.03, pz[1] + 0.03), table_z, im.shape[:2])
                try:
                    poses, _, _ = PD.detect(im, cam, table_z, roi, ignore=ign, verbose=False)
                except Exception:  # noqa: BLE001
                    continue
                best = None
                for p in poses:
                    dd = math.hypot(p[0] - pz[0], p[1] - pz[1])
                    if dd < 0.015 and (best is None or dd < best[0]):
                        yaw = p[2] + round((pz[2] - p[2]) / math.pi) * math.pi     # align mod pi to the tracked yaw
                        best = (dd, (float(p[0]), float(p[1]), float(yaw)))
                if best:
                    gw[k] = (CB.gap_and_normal(tip, best[1])[0], best[1])
            if gw:
                n_ok += 1
                if len(gw) == 2:
                    ps = [v[1] for v in gw.values()]
                    pm = (float(np.mean([p[0] for p in ps])), float(np.mean([p[1] for p in ps])), float(np.mean([p[2] for p in ps])))
                    g_m = CB.gap_and_normal(tip, pm)[0]
                else:
                    g_m = list(gw.values())[0][0]
                rows.append(dict(run=os.path.basename(rd), zed=g_z, wrist=g_m, **{k: v[0] for k, v in gw.items()}))
        for c in caps.values():
            c.release()
        R = [r for r in rows if r["run"] == os.path.basename(rd)]
        if R:
            gz = np.array([r["zed"] for r in R]) * 1e3
            gwm = np.array([r["wrist"] for r in R]) * 1e3
            print(f"{os.path.basename(rd):16s} events {len(evs):3d}, wrist detection {n_ok:3d}: gap zed p50 {np.median(gz):+.1f} "
                  f"(|.| {np.median(np.abs(gz)):.1f}) vs wrist p50 {np.median(gwm):+.1f} (|.| {np.median(np.abs(gwm)):.1f}) mm", flush=True)
    if rows:
        for key in ("zed", "wrist", "camera_1", "camera_2"):
            v = np.array([r[key] for r in rows if key in r]) * 1e3
            if len(v):
                print(f"ALL {key:8s} n {len(v):3d}: gap p10 / p50 / p90 {np.percentile(v, 10):+.1f} / {np.median(v):+.1f} / "
                      f"{np.percentile(v, 90):+.1f} mm, |gap| p50 {np.median(np.abs(v)):.1f}, p90 {np.percentile(np.abs(v), 90):.1f}")
        both = [r for r in rows if "camera_1" in r and "camera_2" in r]
        if both:
            dc = np.array([r["camera_1"] - r["camera_2"] for r in both]) * 1e3
            print(f"camera_1 - camera_2 gap (same events, n {len(both)}): p50 {np.median(dc):+.1f}, |.| p50 {np.median(np.abs(dc)):.1f} mm")


if __name__ == "__main__":
    main()
