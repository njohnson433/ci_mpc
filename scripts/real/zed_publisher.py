#!/usr/bin/env python3
"""Static ZED 2i -> ROS depth for the object tracker (real FR3, 2026-11-16). Direct SDK (pyzed), no ZED ROS wrapper.

Publishes what ci_mpc_perception object_tracker reads for a static camera named --name (default zed):
  /<name>/depth/image_raw     16UC1 depth [mm] registered to the LEFT RECTIFIED image, 0 = invalid
  /<name>/color/camera_info   left rectified intrinsics (no distortion) at the capture resolution
Stamps = the SDK image timestamp (system clock, same clock as franka_hardware /joint_states headers: run the tracker
with joint_stamp:=header). HD720 by default: the resolution the ZED pose (T_base_optical) is calibrated at; HD2K vs HD720
rectified frames differ by ~2.6 mrad (src-5d, 2026-11-13). NEURAL depth: ~0.07 px disparity noise at the box range
(scripts/zed_depth_noise.py, 2026-11-14), ULTRA ~6x worse.

The SDK is readable by group zed only, and rclpy works with the SDK's numpy 2 as long as messages get bytes / lists:
    sg zed -c 'bash -c "source /opt/ros/humble/setup.bash && source ~/franka_ros2_ws/install/setup.bash && \
        python3 scripts/real/zed_publisher.py"'
--rgb also publishes /<name>/color/image_raw (bgr8, for looking only; the tracker does not use it).
--save-dir DIR also writes what zed_capture.py writes (full-resolution LEFT rectified grey PNGs every --save-period s,
zed_calib.json at start, frames.json with SDK + wall stamps at stop), so the pin-sorting tool session can publish the
ZED for the live viewer AND keep its ZED tool-length / pin-detection inputs (2026-11-17).
"""
import argparse
import os
import signal
import sys
import time

import numpy as np
import pyzed.sl as sl
import rclpy
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--name", default="zed")
p.add_argument("--resolution", default="HD720", choices=["HD720", "HD1080", "HD2K"])
p.add_argument("--fps", type=int, default=30)
p.add_argument("--depth-mode", default="NEURAL", help="sl.DEPTH_MODE name (NEURAL, ULTRA, ...)")
p.add_argument("--min-depth", type=float, default=0.3, help="[m]")
p.add_argument("--max-depth", type=float, default=3.0, help="[m]")
p.add_argument("--rate", type=float, default=15.0, help="published depth frames per second (tracker load)")
p.add_argument("--rgb", action="store_true")
p.add_argument("--depth-scale", type=float, default=1.0215,
               help="multiply SDK depth by this. NEURAL HD720 read 2.1 %% short vs the checkerboard geometry (PnP on the "
                    "same pixels, 88 corners at 0.80-1.09 m, ratio 0.9789, near 0.980 / far 0.978, 2026-11-16): ~18 mm "
                    "horizontal box error at the push region without it; 1 = off")
p.add_argument("--decimate", type=int, default=2, help="publish every n-th pixel (intrinsics scaled; 2 = 640x360 at HD720)")
p.add_argument("--best-effort", action="store_true", help="best-effort QoS (the tracker subscribes RELIABLE: then it gets "
               "nothing; only for looking with a best-effort viewer)")
p.add_argument("--pidfile", default="")
p.add_argument("--video", default="", help="also record the LEFT colour image to this MJPG .avi (cheap on the CPU; the "
               "session converts it to H.264 .mp4 after the robot stops) + <video>.frames.csv (frame, wall time)")
p.add_argument("--video-fps", type=float, default=15.0)
p.add_argument("--video-scale", type=float, default=1.0, help="video size factor of the capture resolution")
p.add_argument("--save-dir", default="", help="also save zed_capture.py-style grey PNGs + zed_calib.json + frames.json")
p.add_argument("--save-period", type=float, default=0.5, help="[s] between saved PNGs")
a = p.parse_args()
if a.pidfile:
    open(a.pidfile, "w").write(str(os.getpid()))

zed = sl.Camera()
init = sl.InitParameters()
init.camera_resolution = getattr(sl.RESOLUTION, a.resolution)
init.camera_fps = a.fps
init.depth_mode = getattr(sl.DEPTH_MODE, a.depth_mode)
init.coordinate_units = sl.UNIT.METER
init.depth_minimum_distance = a.min_depth
init.depth_maximum_distance = a.max_depth
err = zed.open(init)
if err != sl.ERROR_CODE.SUCCESS:
    sys.exit(f"ZED open failed: {err}")
info = zed.get_camera_information()
cfg = info.camera_configuration
L = cfg.calibration_parameters.left_cam
W0, H0 = int(cfg.resolution.width), int(cfg.resolution.height)
D = max(1, a.decimate)
W, H = (W0 + D - 1) // D, (H0 + D - 1) // D
# pixel u' = pixel D*u' of the full image: fx' = fx / D, cx' = cx / D (pixel-index convention, as the tracker backprojects)
fx, fy, cx, cy = L.fx / D, L.fy / D, L.cx / D, L.cy / D

rclpy.init()
node = rclpy.create_node(f"zed_publisher_{a.name}")
# RELIABLE, depth 2: object_tracker subscribes with the default (reliable) QoS, which a best-effort publisher never
# matches (2026-11-16: the first version used qos_profile_sensor_data; a best-effort probe got ~3 of 14 frames/s, the
# 1.8 MB frames lost fragments over UDP)
qos_d = qos_profile_sensor_data if a.best_effort else QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE,
                                                                   history=HistoryPolicy.KEEP_LAST)
pub_d = node.create_publisher(Image, f"/{a.name}/depth/image_raw", qos_d)
pub_i = node.create_publisher(CameraInfo, f"/{a.name}/color/camera_info", 10)
pub_c = node.create_publisher(Image, f"/{a.name}/color/image_raw", qos_d) if a.rgb else None
ci = CameraInfo()
ci.header.frame_id = f"{a.name}_left_optical"
ci.width, ci.height = W, H
ci.distortion_model = "plumb_bob"
ci.d = [0.0] * 5
ci.k = [float(fx), 0.0, float(cx), 0.0, float(fy), float(cy), 0.0, 0.0, 1.0]
ci.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
ci.p = [float(fx), 0.0, float(cx), 0.0, 0.0, float(fy), float(cy), 0.0, 0.0, 0.0, 1.0, 0.0]
print(f"zed_publisher: ZED {info.serial_number} {W}x{H} (decimate {D}) fx {fx:.1f} depth {a.depth_mode} x {a.depth_scale} -> /{a.name}/depth/image_raw "
      f"at {a.rate:.0f} Hz", flush=True)

save = None
if a.save_dir:
    import json
    import cv2
    os.makedirs(a.save_dir, exist_ok=True)
    calib = {"serial": int(info.serial_number), "model": str(info.camera_model), "resolution": a.resolution,
             "width": W0, "height": H0, "fx": float(L.fx), "fy": float(L.fy), "cx": float(L.cx), "cy": float(L.cy),
             "baseline_m": float(cfg.calibration_parameters.get_camera_baseline()),
             "image": "left rectified (sl.VIEW.LEFT_GRAY), no distortion", "sdk": sl.Camera.get_sdk_version(),
             "writer": "zed_publisher.py --save-dir"}
    json.dump(calib, open(os.path.join(a.save_dir, "zed_calib.json"), "w"), indent=1)
    save = {"frames": [], "t_next": 0.0, "mat": sl.Mat()}
vid = None
if a.video:
    import cv2
    vw, vh = int(W0 * a.video_scale) // 2 * 2, int(H0 * a.video_scale) // 2 * 2
    vid = {"w": cv2.VideoWriter(a.video, cv2.VideoWriter_fourcc(*"MJPG"), a.video_fps, (vw, vh)),
           "csv": open(a.video + ".frames.csv", "w"), "n": 0, "t_next": 0.0, "mat": sl.Mat(), "size": (vw, vh)}
    vid["csv"].write("frame,wall,stamp\n")
    print(f"zed_publisher: recording {vw}x{vh} @ {a.video_fps:.0f} fps -> {a.video}", flush=True)
stop = {"flag": False}
signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("flag", True))
signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("flag", True))
rt = sl.RuntimeParameters()
mat_d, mat_c = sl.Mat(), sl.Mat()
n, t_next, t_rep, valid = 0, 0.0, time.monotonic() + 5.0, []
while not stop["flag"]:
    if zed.grab(rt) != sl.ERROR_CODE.SUCCESS:
        time.sleep(0.005)
        continue
    now = time.monotonic()
    if save is not None and now >= save["t_next"]:          # zed_capture.py-compatible stills (full resolution)
        save["t_next"] = now + a.save_period
        zed.retrieve_image(save["mat"], sl.VIEW.LEFT_GRAY)
        g = save["mat"].get_data()
        g = g[:, :, 0] if g.ndim == 3 else g
        fn = f"zed_{len(save['frames']):04d}.png"
        # write + rename (atomic): readers take the newest zed_*.png as soon as it appears; a half-written PNG read
        # as None crashed pinsee (pinpush_1722, 2026-11-23)
        tmp_ = os.path.join(a.save_dir, ".tmp_" + fn)
        cv2.imwrite(tmp_, g)
        os.replace(tmp_, os.path.join(a.save_dir, fn))
        save["frames"].append({"img": fn, "stamp": zed.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds() * 1e-9,
                               "wall": time.time()})
    if vid is not None and now >= vid["t_next"]:                # run video (replay.html)
        vid["t_next"] += 1.0 / a.video_fps
        if vid["t_next"] < now:
            vid["t_next"] = now + 1.0 / a.video_fps
        zed.retrieve_image(vid["mat"], sl.VIEW.LEFT)
        f_ = np.ascontiguousarray(vid["mat"].get_data()[:, :, :3])
        if f_.shape[1] != vid["size"][0]:
            f_ = cv2.resize(f_, vid["size"], interpolation=cv2.INTER_AREA)
        vid["w"].write(f_)
        vid["csv"].write(f"{vid['n']},{time.time():.4f},{zed.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds() * 1e-9:.4f}\n")
        vid["n"] += 1
    if now < t_next:
        continue
    t_next = now + 1.0 / a.rate
    ns = zed.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
    zed.retrieve_measure(mat_d, sl.MEASURE.DEPTH)
    d = mat_d.get_data()[::D, ::D]
    ok = np.isfinite(d) & (d > 0)
    mm = np.where(ok, np.clip(d * (1000.0 * a.depth_scale), 0, 65535), 0).astype(np.uint16)
    valid.append(float(ok.mean()))
    m = Image()
    m.header.stamp.sec, m.header.stamp.nanosec = int(ns // 1_000_000_000), int(ns % 1_000_000_000)
    m.header.frame_id = ci.header.frame_id
    m.height, m.width, m.encoding, m.is_bigendian, m.step = H, W, "16UC1", 0, 2 * W
    m.data = mm.tobytes()
    ci.header.stamp = m.header.stamp
    pub_i.publish(ci)
    pub_d.publish(m)
    if pub_c is not None:
        zed.retrieve_image(mat_c, sl.VIEW.LEFT)
        c = np.ascontiguousarray(mat_c.get_data()[::D, ::D, :3])
        mc = Image()
        mc.header = m.header
        mc.height, mc.width, mc.encoding, mc.is_bigendian, mc.step = H, W, "bgr8", 0, 3 * W
        mc.data = c.tobytes()
        pub_c.publish(mc)
    n += 1
    if now > t_rep:
        lag = time.time() - ns * 1e-9
        print(f"zed_publisher: {n} frames, valid depth {np.mean(valid):.2f}, image age at publish {lag * 1e3:.0f} ms",
              flush=True)
        valid, t_rep = [], now + 10.0
if save is not None:
    json.dump({"calib": calib, "frames": save["frames"]}, open(os.path.join(a.save_dir, "frames.json"), "w"), indent=1)
if vid is not None:
    vid["w"].release()
    vid["csv"].close()
    print(f"zed_publisher: video {vid['n']} frames -> {a.video}", flush=True)
zed.close()
node.destroy_node()
rclpy.shutdown()
print(f"zed_publisher: stopped after {n} frames", flush=True)
