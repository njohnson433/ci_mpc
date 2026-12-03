#!/usr/bin/env python3
"""Live single-pin tracker for the C3+ pin push (push_c3plus_real.py --tracker pin), 2026-11-17.

Both wrist Geminis' COLOUR images (the depth is too noisy for 10 mm pins at ~0.3 m: tool_1451 A/B); per new image:
camera pose = FK_flange(q at the image stamp + joint offsets) x hand-eye, the held tool + fingers masked
(robot_ignore_mask, calibrated tool), pin_detect_zed.refine() warm-started at the current estimate (~6 ms, real frames
0.3-0.5 mm / 2 deg from +-5 mm / +-20 deg starts). Accepted fits of both cameras are fused (mean xy, circular-mean yaw,
a fit > 15 mm / 45 deg from the estimate is rejected). Lost > --relocate s: full detect() in +-5 cm around the last
estimate. Publishes /perception/tracks (nav_msgs/Odometry, child_frame_id "pin0", stamp = newest image, twist =
finite-difference velocity, twist.covariance[0] = 0) - the interface PerceptionSource / the runner already use.

    pin_tracker.py --hint X,Y[,YAW_DEG] --table-z Z --tool tool_tip.yaml [--handeye ...] [--log FILE]
"""
import argparse
import json
import math
import os
import sys
import threading
import time
from collections import deque

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pin_detect_zed as PD  # noqa: E402
import plan_ik_check as pik  # noqa: E402

HANDEYE = os.path.join(HERE, "..", "..", "ci_mpc_perception", "config", "wrist_gemini_handeye.yaml")
FLANGE_PROFILE = os.path.join(HERE, "desk_ee_none_flange.endeffector-profile.json")
CAMS = ("camera_1", "camera_2")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hint", required=True, help="x,y[,yaw_deg] of the pin to track (base frame) - e.g. the ZED cluster")
    ap.add_argument("--table-z", type=float, required=True)
    ap.add_argument("--tool", required=True, help="tool_tip.yaml (tool mask)")
    ap.add_argument("--handeye", default=HANDEYE)
    ap.add_argument("--relocate", type=float, default=1.0, help="[s] without an accepted fit -> full detection")
    ap.add_argument("--max-jump", type=float, default=0.015, help="[m] reject a camera fit this far from the estimate")
    ap.add_argument("--fuse-age", type=float, default=0.2, help="[s] fuse camera fits at most this much older than "
                    "the newest")
    ap.add_argument("--others", default="", help="x,y,yaw_deg;... the OTHER pins (ZED): masked out (footprint + "
                    "--others-dilate px, minus the target's) until the first lock and while relocating. pinpush_1646: in a "
                    "5-pin cluster the target never fitted, relocation locked a neighbour 4.2 cm away and C3+ pushed it")
    ap.add_argument("--others-dilate", type=int, default=8, help="[px] dilation of the other pins' mask (ZED pose error)")
    ap.add_argument("--lock-radius", type=float, default=0.012, help="[m] first lock: only a fit this close to --hint")
    ap.add_argument("--relocate-radius", type=float, default=0.03, help="[m] relocation: only detections this close to "
                    "the last estimate (and closer to it than to any other pin)")
    ap.add_argument("--hold-gate", type=float, default=0.0, help="[m] (src-pa 2026-12-03) while the tool tip is far "
                    "from the pin (> --hold-far from its outline, or > --hold-z above the table) a pin nobody touches cannot "
                    "move: a fit / relocation farther than this (or > --hold-yaw) from the pose held since the tip left is "
                    "replaced by the held pose. pinpush_1647_2: at the look pose the fit slid 15 mm / 35 deg onto a "
                    "touching neighbour in two frames (each under --max-jump) -> 3 neighbour stops + a wrong-pin abort. "
                    "0 = off")
    ap.add_argument("--hold-yaw", type=float, default=20.0, help="[deg] see --hold-gate")
    ap.add_argument("--hold-far", type=float, default=0.010, help="[m] see --hold-gate")
    ap.add_argument("--hold-z", type=float, default=0.015, help="[m] see --hold-gate")
    ap.add_argument("--log", default="")
    ap.add_argument("--track-others", type=float, default=0.0, help="[m] ALSO track every --others pin whose outline is "
                    "within this of the target's (2026-12-01: neighbours were frozen at their scan pose during a push; "
                    "pinpush_1812 p5 landed on a neighbour the pushed pin had shoved along, 1829 p4 / 1854 p2 timed out "
                    "next to one). Published as nb<j> (j = index in --others); 0 = off")
    ap.add_argument("--nb-overlap", type=float, default=0.002, help="[m] neighbour fits overlapping another pin by more "
                    "than this are rejected (rigid pins; ~pose noise)")
    ap.add_argument("--nb-per-image", type=int, default=1, help="neighbours refined per camera image, round-robin "
                    "(refine ~10 ms each: 3 neighbours x 2 cameras x 15 fps on every image would take ~0.9 s/s of the "
                    "tracker's single loop and slow the pushed pin's own track)")
    ap.add_argument("--log-nb", default="", help="neighbour tracks log (jsonl: t, id, xy, yaw, n_cams)")
    a = ap.parse_args()
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image, JointState

    he_doc = yaml.safe_load(open(a.handeye))
    he = {c["topic_name"]: np.array(c["T_ee_cam"], float) for c in he_doc["cameras"]}
    q_off = np.array(he_doc["joint_offsets_rad"], float)
    arm = pik.Arm(pik.URDF, FLANGE_PROFILE)
    tool = yaml.safe_load(open(a.tool))
    tip_f, ax_f, rad = np.array(tool["tip_flange"], float), np.array(tool["axis_flange"], float), float(tool.get("radius", 0.003))
    h = [float(v) for v in a.hint.split(",")]
    est = {"pose": np.array([h[0], h[1], math.radians(h[2]) if len(h) > 2 else 0.0]), "t": None, "t_ok": time.time(),
           "yaw_known": len(h) > 2, "v": np.zeros(2), "w": 0.0, "locked": False}
    others = [np.array([float(v) for v in o.split(",")]) for o in a.others.split(";") if o.strip()]
    for o in others:
        o[2] = math.radians(o[2])
    import cv2
    kern = np.ones((2 * a.others_dilate + 1, 2 * a.others_dilate + 1), np.uint8)
    # neighbour tracks: est-like dicts for the --others pins near the target (scan pose until the first accepted fit)
    nbs = {}
    if a.track_others > 0 and others:
        sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
        from ci_mpc_planner import declutter as DC
        for j, o in enumerate(others):
            if DC.min_pin_dist(0, [tuple(est["pose"]), tuple(o)]) <= a.track_others:
                nbs[j] = {"pose": o.copy(), "t": None, "v": np.zeros(2), "w": 0.0, "locked": False, "last_fit": {}}
        print(f"pin_tracker: also tracking neighbours {sorted(nbs)} (within {a.track_others * 1e3:.0f} mm)", flush=True)

    def others_now():
        """the other pins at their newest pose: tracked neighbours' estimates, the rest at the scan pose."""
        return [nbs[j]["pose"] if j in nbs else o for j, o in enumerate(others)]

    def others_mask(cam, shape):
        """The other pins' footprints (dilated) minus the target's predicted footprint (lightly dilated)."""
        if not others:
            return np.zeros(shape, bool)
        hm, sm = PD.render(cam, others_now(), a.table_z, shape, np.zeros(2))
        m = cv2.dilate((hm | sm).astype(np.uint8), kern).astype(bool)
        th, ts = PD.render(cam, [est["pose"]], a.table_z, shape, np.zeros(2))
        return m & ~cv2.dilate((th | ts).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    lock = threading.Lock()

    rclpy.init()
    node = rclpy.create_node("pin_tracker")
    qbuf = deque(maxlen=400)                                   # (stamp, q) for the image-time camera pose

    def on_js(m):
        if all(f"fr3_joint{i}" in m.name for i in range(1, 8)):
            t = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
            qbuf.append((t, np.array([m.position[m.name.index(f"fr3_joint{i}")] for i in range(1, 8)])))

    def q_at(t):
        if not qbuf:
            return None
        ts = np.array([b[0] for b in qbuf])
        if t <= ts[0] or t >= ts[-1]:
            return qbuf[0][1] if t <= ts[0] else qbuf[-1][1]
        i = int(np.searchsorted(ts, t))
        u = (t - ts[i - 1]) / max(ts[i] - ts[i - 1], 1e-9)
        return (1 - u) * qbuf[i - 1][1] + u * qbuf[i][1]

    cams = {k: {"img": None, "stamp": None, "K": None, "done": None} for k in CAMS}

    def on_img(m, k):
        im = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :m.width * 3].reshape(m.height, m.width, 3)
        cams[k]["img"] = im[:, :, ::-1].copy() if m.encoding == "rgb8" else im.copy()   # BGR for pin_detect_zed
        cams[k]["stamp"] = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec

    node.create_subscription(JointState, "/joint_states", on_js, 200)
    # RELIABLE image subscription: best effort lost most ~1.3 MB frames (fragments over UDP; offline replay: 9 fits in
    # 10 s; the session notes the same for the box tracker's wrist depth: "a RELIABLE subscriber gets the full rate")
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    q_img = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
    for k in CAMS:
        node.create_subscription(Image, f"/{k}/color/image_raw", lambda m, k=k: on_img(m, k), q_img)
        node.create_subscription(CameraInfo, f"/{k}/color/camera_info",
                                 lambda m, k=k: cams[k].update(K=(m.k[0], m.k[4], m.k[2], m.k[5])), qos_profile_sensor_data)
    pub = node.create_publisher(Odometry, "/perception/tracks", 10)
    logf = open(a.log, "w") if a.log else None
    lognb = open(a.log_nb, "w") if (a.log_nb and nbs) else None

    def nb_mask(cam, shape, j):
        """for neighbour j: every OTHER pin (target estimate + the other others, dilated) minus j's own footprint."""
        poses = [est["pose"]] + [p_ for i_, p_ in enumerate(others_now()) if i_ != j]
        hm, sm = PD.render(cam, poses, a.table_z, shape, np.zeros(2))
        m = cv2.dilate((hm | sm).astype(np.uint8), kern).astype(bool)
        th, ts = PD.render(cam, [nbs[j]["pose"]], a.table_z, shape, np.zeros(2))
        return m & ~cv2.dilate((th | ts).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)

    def track_neighbours(k, img, cam, ign_robot, stamp):
        """warm-started refine of each tracked neighbour in this camera image; fuse per neighbour over the cameras'
        fits younger than --fuse-age; publish nb<j>. No relocation: a lost neighbour keeps its last pose.
        --nb-per-image neighbours per image, round-robin."""
        ids = sorted(nbs)
        rr = stats.get("nb_rr", 0)
        stats["nb_rr"] = rr + a.nb_per_image
        for j in [ids[(rr + i) % len(ids)] for i in range(min(a.nb_per_image, len(ids)))]:
            nb = nbs[j]
            pose, info = PD.refine(img, cam, nb["pose"], a.table_z, ignore=ign_robot | nb_mask(cam, img.shape[:2], j))
            if not info["ok"]:
                continue
            dyaw = abs((pose[2] - nb["pose"][2] + math.pi) % (2 * math.pi) - math.pi)
            if np.linalg.norm(pose[:2] - nb["pose"][:2]) > (a.max_jump if nb["locked"] else a.lock_radius) or \
                    dyaw > math.radians(45):
                continue
            # rigid pins cannot overlap: a fit inside the pushed pin or another pin is a track swap / mixed fit
            # (nb_tracker_replay on pinpush_1812 p5: without this, neighbour 6's track slid onto the pushed pin)
            if any(DC.pins_overlap(pose, p_, a.nb_overlap)
                   for p_ in [est["pose"]] + [p_ for i_, p_ in enumerate(others_now()) if i_ != j]):
                stats["nb_overlap"] = stats.get("nb_overlap", 0) + 1
                continue
            nb["last_fit"][k] = (np.asarray(pose, float), stamp)
            newest = max(v[1] for v in nb["last_fit"].values())
            use = [v[0] for v in nb["last_fit"].values() if newest - v[1] <= a.fuse_age]
            xy = np.mean([u[:2] for u in use], 0)
            yaw = math.atan2(np.mean([math.sin(u[2]) for u in use]), np.mean([math.cos(u[2]) for u in use]))
            if nb["t"] is not None and newest > nb["t"] + 1e-3:
                dt = newest - nb["t"]
                nb["v"] = 0.6 * nb["v"] + 0.4 * (xy - nb["pose"][:2]) / dt
                nb["w"] = 0.6 * nb["w"] + 0.4 * (((yaw - nb["pose"][2] + math.pi) % (2 * math.pi) - math.pi) / dt)
            nb["pose"], nb["t"], nb["locked"] = np.array([xy[0], xy[1], yaw]), newest, True
            m = Odometry()
            m.header.stamp.sec, m.header.stamp.nanosec = int(newest), int((newest % 1) * 1e9)
            m.header.frame_id, m.child_frame_id = "base", f"nb{j}"
            m.pose.pose.position.x, m.pose.pose.position.y = float(xy[0]), float(xy[1])
            m.pose.pose.position.z = float(a.table_z + 0.005)
            m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            m.twist.twist.linear.x, m.twist.twist.linear.y = float(nb["v"][0]), float(nb["v"][1])
            m.twist.twist.angular.z = float(nb["w"])
            pub.publish(m)
            stats["nb_pub"] = stats.get("nb_pub", 0) + 1
            if lognb:
                lognb.write(json.dumps(dict(t=newest, id=j, xy=xy.tolist(), yaw=yaw, n_cams=len(use))) + "\n")
                lognb.flush()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    stats = {"fits": 0, "ok": 0, "relocate": 0, "pub": 0}
    print(f"pin_tracker: tracking from {np.round(est['pose'][:2], 3).tolist()} (table z {a.table_z * 1000:.1f} mm)", flush=True)

    def cam_model(k, stamp):
        q = q_at(stamp)
        if q is None or cams[k]["K"] is None:
            return None, None
        pf, Rf = arm.fk(q + q_off)
        T_bf = np.eye(4)
        T_bf[:3, :3], T_bf[:3, 3] = Rf, pf
        return PD.Cam.from_KT(cams[k]["K"], T_bf @ he[k]), T_bf

    sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
    from ci_mpc_planner import declutter as DC_                # noqa: E402

    def tip_far(T_bf):
        tip = T_bf[:3, :3] @ tip_f + T_bf[:3, 3]
        if tip[2] - a.table_z > a.hold_z:
            return True
        p_ = est["pose"]
        return DC_.point_outline_dist(tip[:2], (float(p_[0]), float(p_[1]), float(p_[2]))) - rad > a.hold_far

    def held(pose_):
        """--hold-gate: None = accept the fit; else the held pose that replaces it"""
        if a.hold_gate <= 0 or est.get("anchor") is None:
            return None
        an = est["anchor"]
        dy_ = abs((pose_[2] - an[2] + math.pi) % (2 * math.pi) - math.pi)
        if np.linalg.norm(np.asarray(pose_[:2]) - an[:2]) > a.hold_gate or dy_ > math.radians(a.hold_yaw):
            stats["held"] = stats.get("held", 0) + 1
            return an.copy()
        return None

    t_rep = time.time() + 5
    last_fit = {}                                              # camera -> (pose, image stamp) of its newest accepted fit
    while rclpy.ok():
        fits, newest = [], None
        for k in CAMS:
            c = cams[k]
            if c["img"] is None or c["stamp"] == c["done"]:
                continue
            img, stamp = c["img"], c["stamp"]
            c["done"] = stamp
            cam, T_bf = cam_model(k, stamp)
            if cam is None:
                continue
            ign = PD.robot_ignore_mask(cam, img.shape[:2], T_bf, tip_f, ax_f, rad)
            if a.hold_gate > 0 and est["locked"]:
                if tip_far(T_bf):
                    if est.get("anchor") is None:
                        est["anchor"] = est["pose"].copy()
                else:
                    est["anchor"] = None
            if nbs:
                track_neighbours(k, img, cam, ign, stamp)
            lost = time.time() - est["t_ok"] > a.relocate
            if not est["locked"] or lost:
                ign = ign | others_mask(cam, img.shape[:2])
            stats["fits"] += 1
            if lost:                                           # lost: full detection around the last estimate
                stats["relocate"] += 1
                p_ = est["pose"]
                roi = PD.roi_from_region(cam, (p_[0] - 0.05, p_[0] + 0.05, p_[1] - 0.05, p_[1] + 0.05), a.table_z,
                                         img.shape[:2])
                try:
                    det, _, _ = PD.detect(img, cam, a.table_z, roi, ignore=ign, verbose=False)
                except Exception:                              # noqa: BLE001
                    det = []
                r_ok = a.relocate_radius if est["locked"] else a.lock_radius
                det = [d for d in det if np.linalg.norm(d[:2] - p_[:2]) < r_ok and
                       all(np.linalg.norm(d[:2] - p_[:2]) < np.linalg.norm(d[:2] - o[:2]) for o in others_now())]
                if det:
                    d_ = np.array(min(det, key=lambda d: np.linalg.norm(d[:2] - p_[:2])), float)
                    if est["yaw_known"]:
                        # keep the head direction across a relocation (pinpush_1241 push 6: the detection put the head
                        # on the other end twice, yaw -30 -> -200 deg, the estimate jumped ~7 mm, C3 saw the tool inside
                        # the pin and pressed on it, 8.4 N abort). Seed with the hypothesis closest to the estimate's
                        # yaw (flipped: origin moves 7.5 mm along the axis), refine, keep only a consistent result.
                        if abs((d_[2] - p_[2] + math.pi) % (2 * math.pi) - math.pi) > math.pi / 2:
                            d_ = np.array([d_[0] - 0.0075 * math.cos(d_[2]), d_[1] - 0.0075 * math.sin(d_[2]),
                                           d_[2] + math.pi])
                            stats["flip_fixed"] = stats.get("flip_fixed", 0) + 1
                        d2_, inf_ = PD.refine(img, cam, d_, a.table_z, ignore=ign)
                        # no extra yaw gate after the flip choice (pinpush_1335 push 7: a blocker push spun the pin ~80 deg,
                        # every relocation found it 7-8 mm from the estimate and was rejected by a 60 deg gate -> 10 s
                        # "box track lost" abort). The flip above already keeps the head on the estimate's side (<= 90
                        # deg off, the 1241 180-deg case stays fixed); a fresh detection may rotate the estimate.
                        if not inf_["ok"]:
                            continue
                        d_ = np.asarray(d2_, float)
                    h_ = held(d_)
                    fits.append((k, d_ if h_ is None else h_, stamp))
                elif est.get("anchor") is not None:        # nothing near the held pin: it cannot have left -> hold
                    fits.append((k, est["anchor"].copy(), stamp))
                continue
            pose, info = PD.refine(img, cam, est["pose"], a.table_z, ignore=ign)
            if not info["ok"]:
                continue
            h_ = held(pose)
            if h_ is not None:
                fits.append((k, h_, stamp))
                continue
            dyaw = abs((pose[2] - est["pose"][2] + math.pi) % (2 * math.pi) - math.pi)
            jump = a.max_jump if est["locked"] else a.lock_radius
            if np.linalg.norm(pose[:2] - est["pose"][:2]) > jump or (est["yaw_known"] and dyaw > math.radians(45)):
                continue
            fits.append((k, pose, stamp))
        if fits:
            stats["ok"] += len(fits)
            for k_, pose_, st_ in fits:                          # keep each camera's newest accepted fit
                last_fit[k_] = (pose_, st_)
            # fuse every camera fit younger than --fuse-age (the cameras' images arrive at different moments: per-loop
            # fusion used one camera at a time, the estimate alternated by their 3.7 mm disagreement)
            newest = max(v[1] for v in last_fit.values())
            use = [v for v in last_fit.values() if newest - v[1] <= a.fuse_age]
            fits = [(None, v[0], v[1]) for v in use]
            xy = np.mean([f[1][:2] for f in fits], 0)
            yaw = math.atan2(np.mean([math.sin(f[1][2]) for f in fits]), np.mean([math.cos(f[1][2]) for f in fits]))
            stamp = newest
            with lock:
                if est["t"] is not None and stamp > est["t"] + 1e-3:
                    dt = stamp - est["t"]
                    v_new = (xy - est["pose"][:2]) / dt
                    w_new = ((yaw - est["pose"][2] + math.pi) % (2 * math.pi) - math.pi) / dt
                    est["v"] = 0.6 * est["v"] + 0.4 * v_new        # light smoothing of the finite difference
                    est["w"] = 0.6 * est["w"] + 0.4 * w_new
                est["pose"], est["t"], est["t_ok"], est["yaw_known"] = np.array([xy[0], xy[1], yaw]), stamp, time.time(), True
                if not est["locked"]:
                    print(f"pin_tracker: LOCKED at {np.round(xy, 4).tolist()} yaw {math.degrees(yaw):.0f} deg", flush=True)
                est["locked"] = True
            m = Odometry()
            m.header.stamp.sec, m.header.stamp.nanosec = int(stamp), int((stamp % 1) * 1e9)
            m.header.frame_id = "base"
            m.child_frame_id = "pin0"
            m.pose.pose.position.x, m.pose.pose.position.y = float(xy[0]), float(xy[1])
            m.pose.pose.position.z = float(a.table_z + 0.005)
            m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            m.twist.twist.linear.x, m.twist.twist.linear.y = float(est["v"][0]), float(est["v"][1])
            m.twist.twist.angular.z = float(est["w"])
            pub.publish(m)
            stats["pub"] += 1
            if logf:
                logf.write(json.dumps(dict(t=stamp, xy=xy.tolist(), yaw=yaw, n_cams=len(fits),
                                           per=[f[1].tolist() for f in fits])) + "\n")
                logf.flush()
        else:
            time.sleep(0.003)
        if time.time() > t_rep:
            print(f"pin_tracker: {stats}, estimate {np.round(est['pose'][:2], 4).tolist()} yaw "
                  f"{math.degrees(est['pose'][2]):.0f} deg, last fit {time.time() - est['t_ok']:.2f} s ago", flush=True)
            t_rep = time.time() + 5


if __name__ == "__main__":
    main()
