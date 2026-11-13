#!/usr/bin/env python3
"""Static ZED 2i frames for board_calib.py: the left RECTIFIED grey image every --period s until SIGINT / SIGTERM.

Writes <out>/zed_NNNN.png, <out>/frames.json (image timestamps) and <out>/zed_calib.json (rectified left intrinsics
at the capture resolution, serial, baseline). Direct SDK, no ROS. The SDK files are readable by group zed only:
    sg zed -c "python3 zed_capture.py --out DIR"     (until the next login after `usermod -aG zed`)
    zed_capture.py --out DIR --once                  one frame + calibration, then exit (check the view)
"""
import argparse
import json
import os
import signal
import sys
import time

import cv2
import pyzed.sl as sl

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--out", required=True)
p.add_argument("--resolution", default="HD2K", choices=["HD720", "HD1080", "HD2K"])
p.add_argument("--period", type=float, default=0.5, help="[s] between saved frames")
p.add_argument("--once", action="store_true")
p.add_argument("--count", type=int, default=0, help="stop after N frames (0: until SIGINT / SIGTERM)")
p.add_argument("--pidfile", default="", help="write this process's PID here (the session stops it by PID)")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
if a.pidfile:
    open(a.pidfile, "w").write(str(os.getpid()))
if a.once:
    a.count = 1

zed = sl.Camera()
init = sl.InitParameters()
init.camera_resolution = getattr(sl.RESOLUTION, a.resolution)
init.camera_fps = 15
init.depth_mode = sl.DEPTH_MODE.NONE
init.coordinate_units = sl.UNIT.METER
err = zed.open(init)
if err != sl.ERROR_CODE.SUCCESS:
    sys.exit(f"ZED open failed: {err}")
info = zed.get_camera_information()
cfg = info.camera_configuration
L = cfg.calibration_parameters.left_cam
calib = {"serial": int(info.serial_number), "model": str(info.camera_model), "resolution": a.resolution,
         "width": int(cfg.resolution.width), "height": int(cfg.resolution.height),
         "fx": float(L.fx), "fy": float(L.fy), "cx": float(L.cx), "cy": float(L.cy),
         "baseline_m": float(cfg.calibration_parameters.get_camera_baseline()),
         "image": "left rectified (sl.VIEW.LEFT_GRAY), no distortion", "sdk": sl.Camera.get_sdk_version()}
json.dump(calib, open(os.path.join(a.out, "zed_calib.json"), "w"), indent=1)
print(f"ZED {calib['serial']} {calib['width']}x{calib['height']} fx {calib['fx']:.1f} -> {a.out}", flush=True)

stop = {"flag": False}
signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("flag", True))
signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("flag", True))
rt = sl.RuntimeParameters()
mat = sl.Mat()
frames, t_next, n = [], 0.0, 0
while not stop["flag"]:
    if zed.grab(rt) != sl.ERROR_CODE.SUCCESS:
        time.sleep(0.01)
        continue
    now = time.monotonic()
    if now < t_next:
        continue
    t_next = now + a.period
    zed.retrieve_image(mat, sl.VIEW.LEFT_GRAY)
    img = mat.get_data()
    img = img[:, :, 0] if img.ndim == 3 else img
    fn = f"zed_{n:04d}.png"
    cv2.imwrite(os.path.join(a.out, fn), img)
    frames.append({"img": fn, "stamp": zed.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds() * 1e-9,
                   "wall": time.time()})
    n += 1
    if a.count and n >= a.count:
        break
json.dump({"calib": calib, "frames": frames}, open(os.path.join(a.out, "frames.json"), "w"), indent=1)
zed.close()
print(f"ZED: {n} frames", flush=True)
