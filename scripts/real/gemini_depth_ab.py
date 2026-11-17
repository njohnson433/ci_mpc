#!/usr/bin/env python3
"""A/B test of wrist-Gemini depth settings at a FIXED arm pose (no robot session needed: the arm stays where it is).

Why: tool_1451 look (cameras ~0.35 m above the table, driver defaults): per-pixel depth noise 6.8-8.3 mm on the bare
table, horizontal stripes that survive a 30-frame median, a 10 mm pin not visible. Nothing was ever tuned
(device_preset Default, no filters, SW alignment to colour).

Per configuration: start both Gemini drivers with it (setsid, like the session), wait for frames, record --frames depth
frames (+ 3 colour) per camera, stop the drivers. Then score each on the base-frame height map (flange pose from --look
npz x hand-eye):
  valid    fraction of pixels with depth
  noise    median per-pixel temporal std on the bare table [mm]
  stripes  90th percentile |height| of the table in the per-pixel median map [mm] (what averaging cannot remove)
  pin      pixels 5-13 mm above the table within --pin-r of --pin-xy minus the same density elsewhere (visibility)
Writes <out>/ab_report.txt and height-map images per configuration.

    scripts/real/gemini_depth_ab.py --look ~/ci_mpc_runs/real/mpc_free/tool_1451/look/look_*.npz [--configs default,close,...]
"""
import argparse
import glob
import json
import os
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tool_tip_calib as ttc  # noqa: E402

HANDEYE = os.path.join(HERE, "..", "..", "ci_mpc_perception", "config", "wrist_gemini_handeye.yaml")
ALIGN = ["depth_registration:=true", "align_mode:=SW", "align_target_stream:=COLOR"]
BASE = ["color_width:=848", "color_height:=530", "color_fps:=30", "enable_depth:=true", "depth_fps:=30",
        "time_domain:=system", "enable_point_cloud:=false", "enable_colored_point_cloud:=false"]
CONFIGS = {
    "default": ALIGN,                                               # what every session used so far
    "close": ALIGN + ["device_preset:=Close Range High Accuracy"],
    "high": ALIGN + ["device_preset:=High Accuracy"],
    "close_filt": ALIGN + ["device_preset:=Close Range High Accuracy", "enable_temporal_filter:=true",
                           "enable_spatial_filter:=true"],
    "close_noalign": ["depth_registration:=false", "device_preset:=Close Range High Accuracy"],
}


def start_drivers(cfg, logdir):
    pids = []
    for c in yaml.safe_load(open(HANDEYE))["cameras"]:
        cmd = ["ros2", "launch", "orbbec_camera", "gemini_301_series.launch.py", f"camera_name:={c['topic_name']}",
               f"serial_number:={c['serial']}", "device_num:=2"] + BASE + CONFIGS[cfg]
        log = open(os.path.join(logdir, f"{cfg}_{c['topic_name']}.log"), "w")
        pids.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, preexec_fn=os.setsid))
        time.sleep(2.0)
    return pids


def descendants(pid):
    out, todo = [], [pid]
    while todo:
        q = todo.pop()
        kids = subprocess.run(["ps", "-o", "pid=", "--ppid", str(q)], capture_output=True, text=True).stdout.split()
        out += [int(k) for k in kids]
        todo += [int(k) for k in kids]
    return out


def stop_drivers(pids):
    """Stop the launch AND every process below it (the camera component_container). 2026-11-17: a leftover container
    kept a camera open and the next session's drivers hung at start-up (0 frames, 'look' hovered blind)."""
    allp = []
    for p in pids:
        allp += [p.pid] + descendants(p.pid)
    for q in allp:
        try:
            os.kill(q, signal.SIGINT)
        except ProcessLookupError:
            pass
    t_end = time.time() + 10
    while time.time() < t_end and any(os.path.exists(f"/proc/{q}") for q in allp):
        time.sleep(0.2)
        for p in pids:
            p.poll()
    for q in allp:
        if os.path.exists(f"/proc/{q}"):
            try:
                os.kill(q, signal.SIGKILL)
            except ProcessLookupError:
                pass
    time.sleep(1.0)
    left = subprocess.run(["bash", "-c", "ps -eo pid,cmd | grep -E '[c]omponent_container .*__ns:=/camera_|[o]rbbec_camera'"],
                          capture_output=True, text=True).stdout.strip()
    if left:
        raise SystemExit(f"camera driver processes survived the stop:\n{left}")


def record(node, n, timeout=25.0):
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image
    import rclpy
    got = {k: {"d": [], "c": [], "Kc": None, "Kd": None} for k in ("camera_1", "camera_2")}
    subs = []
    for k, g in got.items():
        def on_d(m, g=g):
            if len(g["d"]) < n:
                g["d"].append(np.frombuffer(bytes(m.data), np.uint16).reshape(m.height, m.width).copy())

        def on_c(m, g=g):
            if len(g["c"]) < 3 and m.encoding in ("rgb8", "bgr8"):
                im = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :m.width * 3].reshape(m.height, m.width, 3)
                g["c"].append(im[:, :, ::-1].copy() if m.encoding == "rgb8" else im.copy())
        subs += [node.create_subscription(Image, f"/{k}/depth/image_raw", on_d, qos_profile_sensor_data),
                 node.create_subscription(Image, f"/{k}/color/image_raw", on_c, qos_profile_sensor_data),
                 node.create_subscription(CameraInfo, f"/{k}/color/camera_info",
                                          lambda m, g=g: g.update(Kc=(m.k[0], m.k[4], m.k[2], m.k[5])), qos_profile_sensor_data),
                 node.create_subscription(CameraInfo, f"/{k}/depth/camera_info",
                                          lambda m, g=g: g.update(Kd=(m.k[0], m.k[4], m.k[2], m.k[5])), qos_profile_sensor_data)]
    t0 = time.time()
    warm = None
    while time.time() - t0 < timeout:
        rclpy.spin_once(node, timeout_sec=0.05)
        if warm is None and all(len(g["d"]) > 0 for g in got.values()):
            warm = time.time()                                   # drop the first 1.5 s (exposure / preset settling)
            for g in got.values():
                g["d"].clear()
                g["c"].clear()
            while time.time() - warm < 1.5:
                rclpy.spin_once(node, timeout_sec=0.05)
            for g in got.values():
                g["d"].clear()
        if warm is not None and all(len(g["d"]) >= n and len(g["c"]) >= 3 for g in got.values()):
            break
    for s_ in subs:
        node.destroy_subscription(s_)
    return got


def score(D, K, T, pin_xy, pin_r):
    H = []
    for d in D.astype(float) / 1000.0:
        P = ttc.backproject(np.where(d > 0, d, 0), K, T, 1)
        h = np.full(d.shape, np.nan)
        h[d > 0] = P[:, 2]
        H.append(h)
    H = np.array(H)
    valid = float(np.isfinite(H).mean())
    with np.errstate(all="ignore"):
        Hm, Hs = np.nanmedian(H, 0), np.nanstd(H, 0)
    zt = np.nanmedian(Hm[np.abs(Hm - np.nanmedian(Hm)) < 0.02])
    Hm = Hm - zt
    # base-frame xy of each pixel (from the median map) to place the pin window
    vv, uu = np.mgrid[0:Hm.shape[0], 0:Hm.shape[1]]
    zc = np.nanmedian(D.astype(float) / 1000.0, 0)
    ok = zc > 0
    pc = np.stack([(uu - K[2]) * zc / K[0], (vv - K[3]) * zc / K[1], zc], -1)
    Pw = pc @ T[:3, :3].T + T[:3, 3]
    near = ok & (np.hypot(Pw[..., 0] - pin_xy[0], Pw[..., 1] - pin_xy[1]) < pin_r)
    far = ok & (np.hypot(Pw[..., 0] - pin_xy[0], Pw[..., 1] - pin_xy[1]) > 2 * pin_r) & (np.hypot(Pw[..., 0] - pin_xy[0], Pw[..., 1] - pin_xy[1]) < 0.15)
    tab = far & (np.abs(Hm) < 0.004)
    high = (Hm > 0.005) & (Hm < 0.013)
    return dict(valid=valid, noise=float(np.nanmedian(Hs[tab]) * 1e3) if tab.any() else float("nan"),
                stripes=float(np.nanpercentile(np.abs(Hm[far]), 90) * 1e3) if far.any() else float("nan"),
                pin=float(high[near].mean() - high[far].mean()) if near.any() and far.any() else float("nan"),
                table_z=float(zt * 1e3)), Hm


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--look", required=True, help="look_*.npz of the current (unchanged) arm pose")
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--pin-xy", default="", help="x,y of a pin [m] (default: the look npz cluster centre)")
    ap.add_argument("--pin-r", type=float, default=0.03)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    import cv2
    import rclpy
    L = np.load(sorted(glob.glob(os.path.expanduser(a.look)))[-1])
    T_bf = L["T_bf"]
    pin_xy = np.array([float(v) for v in a.pin_xy.split(",")]) if a.pin_xy else L["cluster"]
    he = {c["topic_name"]: (np.array(c["T_ee_cam"], float), np.array(c.get("T_color_depth", np.eye(4)), float))
          for c in yaml.safe_load(open(HANDEYE))["cameras"]}
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(sorted(glob.glob(os.path.expanduser(a.look)))[-1])),
                                f"depth_ab_{time.strftime('%H%M%S')}")
    os.makedirs(out, exist_ok=True)
    if subprocess.run(["bash", "-c", "timeout 3 ros2 topic list | grep -q /camera_1/depth/image_raw"]).returncode == 0:
        sys.exit("camera topics are already up (a session / gemini_live running?): stop them first")
    rclpy.init()
    node = rclpy.create_node("gemini_depth_ab")
    rows, report = [], []
    try:
        for cfg in a.configs.split(","):
            print(f"=== {cfg}: {' '.join(CONFIGS[cfg])}", flush=True)
            pids = start_drivers(cfg, out)
            try:
                got = record(node, a.frames)
            finally:
                stop_drivers(pids)
                time.sleep(2.0)
            imgs = []
            for k, g in got.items():
                if not g["d"]:
                    print(f"  {k}: NO depth frames (see {out}/{cfg}_{k}.log)", flush=True)
                    continue
                D = np.array(g["d"])
                regist = "depth_registration:=true" in CONFIGS[cfg]
                K = g["Kc"] if regist else g["Kd"]
                T = T_bf @ he[k][0] @ (np.eye(4) if regist else he[k][1])
                sc, Hm = score(D, K, T, pin_xy, a.pin_r)
                rows.append((cfg, k, sc))
                line = (f"  {k}: valid {sc['valid']:.2f}, noise {sc['noise']:.2f} mm, stripes {sc['stripes']:.2f} mm, "
                        f"pin visibility {sc['pin']:+.3f}, table z {sc['table_z']:.1f} mm ({len(D)} frames)")
                print(line, flush=True)
                report.append(f"{cfg} {line.strip()}")
                vis = cv2.applyColorMap(np.clip(Hm / 0.015 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
                vis[~np.isfinite(Hm)] = 0
                cv2.putText(vis, f"{cfg} {k} median height 0-15 mm", (8, 22), 0, 0.6, (255, 255, 255), 2)
                col = g["c"][0] if g["c"] else np.zeros_like(vis)
                imgs.append(np.hstack([col if col.shape == vis.shape else cv2.resize(col, (vis.shape[1], vis.shape[0])), vis]))
                np.save(os.path.join(out, f"{cfg}_{k}_depth.npy"), D)
            if imgs:
                cv2.imwrite(os.path.join(out, f"{cfg}.png"), cv2.resize(np.vstack(imgs), None, fx=0.6, fy=0.6))
    finally:
        rclpy.try_shutdown()
        open(os.path.join(out, "ab_report.txt"), "w").write("\n".join(report) + "\n")
        json.dump([dict(cfg=c, cam=k, **v) for c, k, v in rows], open(os.path.join(out, "ab_report.json"), "w"), indent=1)
    print(f"\nreport: {out}/ab_report.txt", flush=True)


if __name__ == "__main__":
    main()
