#!/usr/bin/env python3
"""Record ROS colour image topics to MJPG .avi + frame wall times, for the run replay (user, 2026-11-19: "the ZED video
and the Gemini videos"). One file per topic: <out-dir>/cam_<name>.avi + cam_<name>.avi.frames.csv (frame, wall, stamp);
the session converts them to H.264 .mp4 after the robot stops, run_replay.py shows them synced next to the ZED.

  ros_video_recorder.py --topics /camera_1/color/image_raw,/camera_2/color/image_raw --names camera_1,camera_2 --out-dir D
Light: frames are throttled to --fps (the Geminis stream 30), JPEG-encoded per frame, nice the process; SIGINT/TERM
closes the files cleanly.
"""
import argparse
import os
import signal
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topics", required=True)
    ap.add_argument("--names", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args()
    cv2.setNumThreads(1)
    topics, names = a.topics.split(","), a.names.split(",")
    rclpy.init()
    node = rclpy.create_node("ros_video_recorder")
    # RELIABLE depth 1 as pin_tracker (1.3 MB frames over best effort mostly dropped: 1 of ~120 in the fake test)
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
    rec = {}
    lock = threading.Lock()

    def on_img(m, name):
        now = time.time()
        r = rec.setdefault(name, {"w": None, "n": 0, "t_next": 0.0})
        if now < r["t_next"]:
            return
        r["t_next"] = max(r["t_next"] + 1.0 / a.fps, now) if r["t_next"] else now + 1.0 / a.fps
        if m.encoding not in ("bgr8", "rgb8"):
            return
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step // 3, 3)[:, :m.width]
        if m.encoding == "rgb8":
            img = img[:, :, ::-1]
        if a.scale != 1.0:
            img = cv2.resize(img, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_AREA)
        img = np.ascontiguousarray(img)
        with lock:
            if r["w"] is None:
                h, w = img.shape[:2]
                path = os.path.join(a.out_dir, f"cam_{name}.avi")
                r["w"] = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), a.fps, (w // 2 * 2, h // 2 * 2))
                r["csv"] = open(path + ".frames.csv", "w")
                r["csv"].write("frame,wall,stamp\n")
                r["size"] = (w // 2 * 2, h // 2 * 2)
                print(f"ros_video_recorder: {name} {w}x{h} @ {a.fps:.0f} fps -> {path}", flush=True)
            if img.shape[1] != r["size"][0] or img.shape[0] != r["size"][1]:
                img = img[:r["size"][1], :r["size"][0]]
            r["w"].write(img)
            r["csv"].write(f"{r['n']},{now:.4f},{m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec:.4f}\n")
            r["n"] += 1

    for tp, nm in zip(topics, names):
        node.create_subscription(Image, tp, lambda m, nm=nm: on_img(m, nm), qos)
    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("flag", True))
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("flag", True))
    while not stop["flag"] and rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.1)
    with lock:
        for nm, r in rec.items():
            if r.get("w") is not None:
                r["w"].release()
                r["csv"].close()
                print(f"ros_video_recorder: {nm} {r['n']} frames", flush=True)
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
