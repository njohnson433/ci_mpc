#!/usr/bin/env python3
"""Live view of the two wrist Geminis: colour (top) + depth (bottom, 0.1-0.6 m colour map), side by side, with the
calibrated tool drawn in (axis, tip, pusher circle). A third column shows the static ZED (colour + depth 0.4-1.5 m)
as soon as /zed/color/image_raw or /zed/depth/image_raw arrive (the tool session / gemini_live.sh --zed publish them). The cameras are fixed to the flange, so the overlay needs no joint
states: if it does not sit on the real screwdriver, the calibration is off.

Keys: s = save a snapshot (PNG per camera + the grid) to --out, t = tool overlay on/off, d = depth row on/off, q = quit.
Run via gemini_live.sh (starts the drivers) or alone when the camera topics are up.
"""
import argparse
import glob
import os
import threading
import time

import cv2
import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

HERE = os.path.dirname(os.path.abspath(__file__))
HANDEYE = os.path.join(HERE, "..", "..", "ci_mpc_perception", "config", "wrist_gemini_handeye.yaml")
CAMS = ("camera_1", "camera_2")


def newest_tool():
    c = sorted(glob.glob(os.path.expanduser("~/ci_mpc_runs/real/mpc_free/tool_*/tipcal/tool_tip.yaml")), key=os.path.getmtime)
    return c[-1] if c else ""


def tool_geometry(path):
    """(grip point, tip, radius, label) in the flange frame; tip length: ruler tipcheck > ZED > SAM."""
    t = yaml.safe_load(open(path))
    tip = np.array(t["tip_flange"], float)
    ax = np.array(t["axis_flange"], float)
    # label shows WHERE the drawn length comes from, and the other estimates next to it (user: an averaged value was
    # shown as "ruler" and looked like the ZED number)
    parts = []
    if t.get("zed_axial"):
        parts.append(f"ZED {tip[2] * 1000:.1f}")
    if t.get("sam_tip_z"):
        parts.append(f"SAM {float(t['sam_tip_z']) * 1000:.1f}")
    label = "drawn: " + ("ZED" if t.get("zed_axial") else "SAM")
    if t.get("tipcheck_tip_z"):
        tip = tip + ax * ((float(t["tipcheck_tip_z"]) - tip[2]) / ax[2])
        label = f"drawn: ruler {float(t['tipcheck_tip_z']) * 1000:.1f}"
    label += " | " + ", ".join(parts)
    grip = np.array(t.get("axis_point_flange", [0.0, 0.0, 0.1009]), float)
    return grip, tip, float(t.get("radius", 0.003)), label


def project(K, T_fc, P):
    Ti = np.linalg.inv(T_fc)
    pc = P @ Ti[:3, :3].T + Ti[:3, 3]
    return np.stack([K[0] * pc[:, 0] / pc[:, 2] + K[2], K[1] * pc[:, 1] / pc[:, 2] + K[3]], 1), pc[:, 2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tool", default="", help="tool_tip.yaml (default: the newest tool session's)")
    ap.add_argument("--out", default=os.path.expanduser("~/ci_mpc_runs/real/gemini_snaps"))
    ap.add_argument("--scale", type=float, default=0.8, help="window scale")
    a = ap.parse_args()
    he = {c["topic_name"]: np.array(c["T_ee_cam"], float) for c in yaml.safe_load(open(HANDEYE))["cameras"]}
    tool_path = a.tool or newest_tool()
    tool = tool_geometry(tool_path) if tool_path else None
    print(f"gemini_view: tool overlay from {tool_path or '(none)'}" + (f" ({tool[3]} mm)" if tool else ""), flush=True)

    import signal
    from rclpy.signals import SignalHandlerOptions
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)   # own handler: rclpy's ended ROS but not this loop
    stop = {"flag": False}                                        # (user: the viewer could not be stopped by Ctrl-C)
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("flag", True))
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("flag", True))
    node = Node("gemini_view")
    st = {k: {"col": None, "dep": None, "K": None, "n": 0, "t0": time.time()} for k in CAMS}

    def img(m):
        if m.encoding in ("rgb8", "bgr8"):
            im = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :m.width * 3].reshape(m.height, m.width, 3)
            return im[:, :, ::-1].copy() if m.encoding == "rgb8" else im.copy()
        return np.frombuffer(bytes(m.data), np.uint16).reshape(m.height, m.width).copy()

    for k in CAMS:
        def on_col(m, k=k):
            st[k]["col"] = img(m)
            st[k]["n"] += 1
        node.create_subscription(Image, f"/{k}/color/image_raw", on_col, qos_profile_sensor_data)
        node.create_subscription(Image, f"/{k}/depth/image_raw", lambda m, k=k: st[k].update(dep=img(m)), qos_profile_sensor_data)
        node.create_subscription(CameraInfo, f"/{k}/color/camera_info",
                                 lambda m, k=k: st[k].update(K=(m.k[0], m.k[4], m.k[2], m.k[5])), qos_profile_sensor_data)
    zed = {"col": None, "dep": None, "n": 0, "t0": time.time()}

    def on_zcol(m):
        zed["col"] = img(m)
        zed["n"] += 1
    # RELIABLE for the ZED (zed_publisher.py publishes reliable): best effort got 1 colour frame in 8 s (690 kB frames
    # lose UDP fragments; zed_publisher.py notes the same for depth), reliable gets every frame
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    q_rel = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
    node.create_subscription(Image, "/zed/color/image_raw", on_zcol, q_rel)
    node.create_subscription(Image, "/zed/depth/image_raw", lambda m: zed.update(dep=img(m)), q_rel)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()

    def fit(im, w=848, h=530):
        """letterbox into the Gemini panel size (the ZED is 16:9)"""
        s_ = min(w / im.shape[1], h / im.shape[0])
        r = cv2.resize(im, (int(im.shape[1] * s_), int(im.shape[0] * s_)))
        out = np.zeros((h, w, 3), np.uint8)
        y0, x0 = (h - r.shape[0]) // 2, (w - r.shape[1]) // 2
        out[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
        return out

    show_tool, show_depth = True, True
    win = "wrist Geminis (s snapshot, t tool, d depth, q quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    blank = np.zeros((530, 848, 3), np.uint8)
    while True:
        cols, deps = [], []
        for k in CAMS:
            c = st[k]["col"]
            c = blank.copy() if c is None else c.copy()
            if c is blank or st[k]["col"] is None:
                cv2.putText(c, f"{k}: waiting for /{k}/color/image_raw", (20, 260), 0, 0.8, (0, 0, 255), 2)
            elif show_tool and tool is not None and st[k]["K"] is not None and k in he:
                grip, tip, r, lab = tool
                ax = (tip - grip) / np.linalg.norm(tip - grip)
                uv, z = project(st[k]["K"], he[k], np.stack([grip, tip, tip - ax * 0.02]))
                cv2.line(c, tuple(int(v) for v in uv[0]), tuple(int(v) for v in uv[1]), (255, 0, 255), 1)
                r_px = max(2, int(r * st[k]["K"][0] / z[1]))
                cv2.circle(c, tuple(int(v) for v in uv[1]), r_px, (0, 255, 255), 1)       # pusher radius at the tip
                cv2.drawMarker(c, tuple(int(v) for v in uv[1]), (0, 0, 255), cv2.MARKER_CROSS, 14, 1)
                cv2.putText(c, f"tool tip [mm] {lab}", tuple(int(v) + 8 for v in uv[1]), 0, 0.42, (0, 0, 255), 1)
            dt = time.time() - st[k]["t0"]
            if dt > 2.0:
                st[k]["fps"] = st[k]["n"] / dt
                st[k]["n"], st[k]["t0"] = 0, time.time()
            cv2.putText(c, f"{k}  {st[k].get('fps', 0):.0f} fps", (10, 22), 0, 0.6, (0, 255, 0), 2)
            cols.append(c)
            d = st[k]["dep"]
            if d is None:
                deps.append(blank.copy())
            else:
                dm = np.clip((d.astype(float) / 1000.0 - 0.1) / 0.5, 0, 1)
                dc = cv2.applyColorMap((255 * (1 - dm)).astype(np.uint8), cv2.COLORMAP_JET)
                dc[d == 0] = 0
                if dc.shape[:2] != cols[-1].shape[:2]:
                    dc = cv2.resize(dc, (cols[-1].shape[1], cols[-1].shape[0]))
                cv2.putText(dc, f"{k} depth 0.1-0.6 m (black = no depth)", (10, 22), 0, 0.6, (255, 255, 255), 2)
                deps.append(dc)
        if zed["col"] is not None or zed["dep"] is not None:  # ZED column once its topics arrive
            zc = fit(zed["col"]) if zed["col"] is not None else blank.copy()
            dt = time.time() - zed["t0"]
            if dt > 2.0:
                zed["fps"], zed["n"], zed["t0"] = zed["n"] / dt, 0, time.time()
            cv2.putText(zc, f"ZED (static)  {zed.get('fps', 0):.0f} fps", (10, 22), 0, 0.6, (0, 255, 0), 2)
            cols.append(zc)
            if zed["dep"] is not None:
                dz = zed["dep"].astype(float) / 1000.0
                dm = np.clip((dz - 0.4) / 1.1, 0, 1)
                dc = cv2.applyColorMap((255 * (1 - dm)).astype(np.uint8), cv2.COLORMAP_JET)
                dc[zed["dep"] == 0] = 0
                dc = fit(dc)
                cv2.putText(dc, "ZED depth 0.4-1.5 m (black = no depth)", (10, 22), 0, 0.6, (255, 255, 255), 2)
            else:
                dc = blank.copy()
            deps.append(dc)
        grid = np.hstack(cols)
        if show_depth:
            grid = np.vstack([grid, np.hstack(deps)])
        cv2.imshow(win, cv2.resize(grid, None, fx=a.scale, fy=a.scale))
        key = cv2.waitKey(30) & 0xFF
        if key == ord("q") or stop["flag"] or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break                                                 # q, Ctrl-C or the window closed
        if key == ord("t"):
            show_tool = not show_tool
        if key == ord("d"):
            show_depth = not show_depth
        if key == ord("s"):
            os.makedirs(a.out, exist_ok=True)
            ts = time.strftime("%H%M%S")
            cv2.imwrite(os.path.join(a.out, f"grid_{ts}.png"), grid)
            for k in CAMS:
                if st[k]["col"] is not None:
                    cv2.imwrite(os.path.join(a.out, f"{k}_{ts}.png"), st[k]["col"])
                if st[k]["dep"] is not None:
                    cv2.imwrite(os.path.join(a.out, f"{k}_{ts}_depth.png"), st[k]["dep"])
            if zed["col"] is not None:
                cv2.imwrite(os.path.join(a.out, f"zed_{ts}.png"), zed["col"])
            if zed["dep"] is not None:
                cv2.imwrite(os.path.join(a.out, f"zed_{ts}_depth.png"), zed["dep"])
            print(f"saved snapshot {ts} -> {a.out}", flush=True)
    cv2.destroyAllWindows()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
