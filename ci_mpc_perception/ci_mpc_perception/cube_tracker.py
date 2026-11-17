#!/usr/bin/env python3
"""cube_tracker: colour-based pose tracker for ONE known-colour, known-size box on the table (src-eb, 2026-11-17).

Replaces object_tracker (depth box fits + many special-case gates) for the real C3+ push runs. Why: in contact the depth
fits failed (ZED top face cut / blurred next to the hand -> slivers rejected by the size gate; wrist views dropped as
partial or gated against the frozen estimate), so the estimate froze for 1-4 s while the pusher moved the cube
(c3push_0942-1106). The colour image shows the red cube in every frame (c3push_1013 bag: 379 / 379 ZED frames).

Per camera frame (static ZED, wrist Geminis; colour + depth registered to it):
  1. colour mask of the box colour (color_fit.color_mask)
  2. occluder pixels from the same-frame depth: something in front of the box (the hand), not box-coloured
  3. pose (x, y, yaw) whose projected box outline matches the mask (color_fit.fit_box_2d), from the filter's prediction
  4. accept if the outline mismatch is low and enough of the box is visible
One Kalman filter (x, y, yaw, vx, vy, wz; constant velocity) fuses the accepted fits; yaw is resolved mod the box
symmetry against the prediction. Two physical constraints from the robot's own pusher (FK at the joint-state stamp):
  - the pusher cannot be inside the box: if it is, the box estimate is moved out along the shortest axis (contact)
  - a box the pusher is not touching does not move: the estimate is held (velocity 0) and stays fresh for hold_max s
Output: /perception/tracks (nav_msgs/Odometry, child_frame_id "track_0"; stamp = newest update; twist.covariance[0] =
seconds since the last camera fit), /perception/detections (size). Log: debug_log jsonl (fits per frame), 5 s report.
"""
import bisect
import collections
import json
import math
import time

import cv2
import numpy as np
import pinocchio as pin
import rclpy
import yaml
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image, JointState
from vision_msgs.msg import Detection3D, Detection3DArray

from ci_mpc_perception import color_fit as CF

ARM = [f"fr3_joint{i}" for i in range(1, 8)]


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def pusher_contact(box_xy, yaw, size_xy, pusher_xy, r):
    """(gap, shift): gap = how far the pusher surface is outside the box footprint along the axis it is closest to
    (< 0: overlapping); shift = the box displacement that removes an overlap (along the axis of least penetration,
    away from the pusher), zero if none."""
    c, s = math.cos(yaw), math.sin(yaw)
    d = np.asarray(pusher_xy, float) - np.asarray(box_xy, float)
    loc = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])
    pen = np.asarray(size_xy, float) / 2 + r - np.abs(loc)
    if np.all(pen > 0):
        i = int(np.argmin(pen))
        e = np.array([c, s]) if i == 0 else np.array([-s, c])
        return -float(pen[i]), (-1.0 if loc[i] > 0 else 1.0) * pen[i] * e
    return float(np.max(-pen)) if np.any(pen <= 0) else 0.0, np.zeros(2)


class BoxFilter:
    """Constant-velocity KF on (x, y, yaw, vx, vy, wz); measurements (x, y, yaw)."""

    def __init__(self, t, xy, yaw, q_acc=(0.3, 3.0)):
        self.x = np.array([xy[0], xy[1], yaw, 0.0, 0.0, 0.0])
        self.P = np.diag([1e-4, 1e-4, 1e-2, 1e-2, 1e-2, 1e-1])
        self.t, self.q = t, q_acc

    def predict(self, t, commit=True):
        dt = max(0.0, t - self.t)
        F = np.eye(6)
        F[0, 3] = F[1, 4] = F[2, 5] = dt
        qa, qw = self.q
        G = np.array([[dt ** 2 / 2, 0, 0], [0, dt ** 2 / 2, 0], [0, 0, dt ** 2 / 2], [dt, 0, 0], [0, dt, 0], [0, 0, dt]])
        Q = G @ np.diag([qa ** 2, qa ** 2, qw ** 2]) @ G.T
        x, P = F @ self.x, F @ self.P @ F.T + Q
        if commit:
            self.x, self.P, self.t = x, P, max(self.t, t)
        return x, P

    def update(self, z, R):
        H = np.zeros((3, 6))
        H[0, 0] = H[1, 1] = H[2, 2] = 1.0
        y = z - H @ self.x
        y[2] = wrap(y[2])
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.x[2] = wrap(self.x[2])
        self.P = (np.eye(6) - K @ H) @ self.P


class CubeTracker(Node):
    def __init__(self):
        super().__init__("cube_tracker")
        dp = self.declare_parameter
        dp("config", "")                    # push_cams_real.yaml: static camera poses (T_base_optical)
        dp("handeye", "")                   # wrist_gemini_handeye.yaml: T_ee_cam (flange -> colour optical), joint offsets
        dp("urdf_path", "/home/njohnson/ci_mpc_assets/fr3_spacer3.urdf")
        dp("cameras", ["zed"])              # static and / or wrist camera names (topics /<name>/color/..., /<name>/depth/...)
        dp("table_z", 0.0)
        dp("region", [0.25, 0.75, -0.35, 0.35])     # x lo, x hi, y lo, y hi: where the box may be found at start
        dp("size", [0.05, 0.05, 0.05])               # box L, W, H [m]
        dp("color", "red")
        dp("symmetry", math.pi / 2)                  # yaw symmetry of the box [rad]
        dp("wrist_every", 3)                         # process every n-th wrist frame (30 Hz cameras)
        dp("wrist_scale", 0.5)                       # wrist images downscaled for the fit
        dp("max_cost", 0.4)
        dp("min_vis", 0.2)
        dp("occ_cost", 0.3)
        dp("std_static", [0.004, 0.15])              # [m, rad] colour fit noise, static camera
        dp("std_wrist", [0.004, 0.10])
        dp("occ_gain", 3.0)                          # position std * (1 + occ_gain * hidden fraction)
        dp("prior", 2.0)                             # fit cost per m from the prediction
        dp("pusher_r", 0.0088)                       # pusher (closed fingertips) radius
        dp("pusher_z", 0.1071)                       # pusher centre along the hand z axis from fr3_hand
        dp("hold_max", 2.0)                          # [s] pusher-only freshness (hold / contact) after the last camera fit
        dp("late_max", 0.15)                         # [s] apply camera fits up to this much older than the filter
        dp("init_margin", 0.05)                      # [m] the start search region is the run region + this margin
        dp("debug_log", "")
        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        cfg = yaml.safe_load(open(gp("config")))
        self.tz = float(gp("table_z"))
        self.size = np.array(gp("size"), float)
        self.color, self.sym = gp("color"), float(gp("symmetry"))
        mg = float(gp("init_margin"))
        rg = list(gp("region"))
        self.region = [rg[0] - mg, rg[1] + mg, rg[2] - mg, rg[3] + mg]
        self.late_max = float(gp("late_max"))
        self.max_cost, self.min_vis, self.occ_cost = gp("max_cost"), gp("min_vis"), gp("occ_cost")
        self.std = {True: gp("std_wrist"), False: gp("std_static")}
        self.occ_gain, self.prior = gp("occ_gain"), gp("prior")
        self.pusher_r, self.pusher_z, self.hold_max = gp("pusher_r"), gp("pusher_z"), gp("hold_max")
        self.wrist_every, self.wrist_scale = int(gp("wrist_every")), float(gp("wrist_scale"))
        he = yaml.safe_load(open(gp("handeye"))) if gp("handeye") else {"cameras": [], "joint_offsets_rad": [0.0] * 7}
        self.q_off = np.array(he.get("joint_offsets_rad", [0.0] * 7), float)
        statics = {k["name"]: np.array(k["T_base_optical"], float) for k in cfg.get("static_cameras", [])}
        wrists = {c["topic_name"]: np.array(c["T_ee_cam"], float) for c in he.get("cameras", [])}
        self.cams = {}
        for n in gp("cameras"):
            if n in statics:
                self.cams[n] = dict(wrist=False, T=statics[n])
            elif n in wrists:
                self.cams[n] = dict(wrist=True, T_flange=wrists[n])
            else:
                raise RuntimeError(f"cube_tracker: camera {n} neither static in {gp('config')} nor in {gp('handeye')}")
        full = pin.buildModelFromUrdf(gp("urdf_path"))
        self.model = pin.buildReducedModel(full, [j for j in range(1, full.njoints) if full.names[j] not in ARM],
                                           pin.neutral(full))
        self.data = self.model.createData()
        self.f_flange, self.f_hand = self.model.getFrameId("fr3_link8"), self.model.getFrameId("fr3_hand")
        self.js = collections.deque(maxlen=3000)
        self.kf = None
        self.last_cam = -1e9
        self.n = collections.Counter()
        self.proc = collections.deque(maxlen=300)
        self.log = open(gp("debug_log"), "a") if gp("debug_log") else None
        self.pub = self.create_publisher(Odometry, "/perception/tracks", 50)
        self.pub_det = self.create_publisher(Detection3DArray, "/perception/detections", 10)
        self.create_subscription(JointState, "/joint_states", self.on_js, 200)
        for n, c in self.cams.items():
            c["info"], c["depth"], c["k"] = None, collections.deque(maxlen=6), 0
            self.create_subscription(CameraInfo, f"/{n}/color/camera_info", lambda m, c=c: c.__setitem__("info", m), 5)
            self.create_subscription(Image, f"/{n}/depth/image_raw", lambda m, c=c: c["depth"].append(m), 5)
            self.create_subscription(Image, f"/{n}/color/image_raw", lambda m, n=n: self.on_color(n, m), 5)
        self.create_timer(5.0, self.report)
        self.get_logger().info(f"cube_tracker: cameras {list(self.cams)}, size {self.size.tolist()}, colour {self.color}")

    @staticmethod
    def stamp(m):
        return m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec

    # ---------------------------------------------------------------- robot
    def on_js(self, m):
        if not all(n in m.name for n in ARM):
            return
        t = self.stamp(m)
        q = np.array([m.position[m.name.index(n)] for n in ARM]) + self.q_off
        self.js.append((t, q))
        if self.kf is not None and len(self.js) % 5 == 0:          # ~ every 5th sample: pusher constraints
            self.pusher_constraints(t, q)

    def fk(self, q):
        pin.framesForwardKinematics(self.model, self.data, q)
        Mf, Mh = self.data.oMf[self.f_flange], self.data.oMf[self.f_hand]
        Tf = np.eye(4)
        Tf[:3, :3], Tf[:3, 3] = Mf.rotation, Mf.translation
        return Tf, Mh.translation + Mh.rotation[:, 2] * self.pusher_z

    def q_at(self, t):
        ts = [s for s, _ in self.js]
        if not ts:
            return None
        i = min(bisect.bisect_left(ts, t), len(ts) - 1)
        if i > 0 and abs(ts[i - 1] - t) < abs(ts[i] - t):
            i -= 1
        return self.js[i][1] if abs(ts[i] - t) < 0.05 else None

    def pusher_constraints(self, t, q):
        if t < self.kf.t:
            return
        _, p = self.fk(q)
        x, _ = self.kf.predict(t, commit=False)
        L, W, H = self.size
        gap, shift = pusher_contact(x[:2], x[2], (L, W), p[:2], self.pusher_r)
        below_top = p[2] - self.pusher_r < self.tz + H
        if below_top and gap < 0:
            # contact: the pusher overlaps the estimate -> the box is where the pusher pushed it
            self.kf.predict(t)
            self.kf.x[:2] += shift
            self.n["contact"] += 1
            if t - self.last_cam < self.hold_max:
                self.publish(t)
        elif not below_top or gap > 0.015:
            # not touching (above the box or > 15 mm away): the box is at rest
            if t - self.last_cam < self.hold_max and t - self.kf.t > 0.1:
                self.kf.predict(t)
                self.kf.x[3:6] = 0.0
                self.n["hold"] += 1
                self.publish(t)

    # ---------------------------------------------------------------- cameras
    def on_color(self, name, m):
        c = self.cams[name]
        if c["info"] is None:
            self.n[f"{name}: no camera_info"] += 1
            return
        if c["wrist"]:
            c["k"] += 1
            if c["k"] % self.wrist_every:
                return
        t0 = time.perf_counter()
        t = self.stamp(m)
        if c["wrist"]:
            q = self.q_at(t)
            if q is None:
                self.n[f"{name}: no joint state"] += 1
                return
            T_wc = self.fk(q)[0] @ c["T_flange"]
        else:
            T_wc = c["T"]
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)[..., :3]
        if m.encoding == "rgb8":
            img = img[..., ::-1]
        k = c["info"].k
        K = np.array([k[0], k[4], k[2], k[5]], float)
        dm = min(c["depth"], key=lambda d: abs(self.stamp(d) - t), default=None)
        z = None
        if dm is not None and abs(self.stamp(dm) - t) < 0.02 and (dm.width, dm.height) == (m.width, m.height):
            z = np.frombuffer(dm.data, np.uint16).reshape(dm.height, dm.width).astype(np.float64) / 1000.0
        if c["wrist"] and self.wrist_scale != 1.0:
            s = self.wrist_scale
            img = cv2.resize(np.ascontiguousarray(img), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            z = cv2.resize(z, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) if z is not None else None
            K = K * s
        mask = CF.color_mask(np.ascontiguousarray(img), self.color)
        if self.kf is None:
            if not c["wrist"]:
                self.initialise(t, mask, T_wc, K)
            return
        x, _ = self.kf.predict(t, commit=False)
        L, W, H = self.size
        top = self.tz + H
        occ = CF.occluder_mask(z, T_wc, K, x[:3], (L, W), self.tz, top) if z is not None else None
        r = CF.fit_box_2d(mask, T_wc, K, x[:3], (L, W), self.tz, top, occ=occ, w_prior=self.prior if occ is not None else 0.0)
        gate = ""
        if r is None:
            gate = "none"
        elif r["cost"] > self.max_cost:
            gate = "cost"
        elif r["vis_frac"] < self.min_vis or (r["occ_frac"] > 0.5 and r["cost"] > self.occ_cost):
            gate = "hidden"
        self.n[f"{name}: {gate or 'ok'}"] += 1
        # a frame older than the filter by up to late_max (the ZED's ~50 ms latency vs camera_1: 533 of 1220 ZED fits
        # were dropped as late on the c3push_1045 bag) is applied at the filter time; older ones are dropped
        if not gate and t >= self.kf.t - self.late_max:
            yaw = x[2] + wrap(r["yaw"] - x[2] + self.sym / 2) % self.sym - self.sym / 2   # the branch nearest the prediction
            sd = self.std[c["wrist"]]
            ps = sd[0] * (1.0 + self.occ_gain * r["occ_frac"])
            self.kf.predict(t)
            self.kf.update(np.array([r["xy"][0], r["xy"][1], yaw]), np.diag([ps ** 2, ps ** 2, sd[1] ** 2]))
            self.last_cam = max(self.last_cam, t)
            self.publish(t)
        elif not gate:
            self.n[f"{name}: late"] += 1
        if self.log and r is not None:
            self.log.write(json.dumps(dict(t=t, cam=name, fits=[dict(
                xy=[float(v) for v in r["xy"]], yaw=r["yaw"], ext=[float(L), float(W)], top=top, n=r["n_px"], gate=gate,
                src="color", cost=r["cost"], occ=r["occ_frac"], vis=r["vis_frac"])])) + "\n")
        self.proc.append(1e3 * (time.perf_counter() - t0))

    def initialise(self, t, mask, T_wc, K):
        """First pose: the box-coloured component inside the region whose size matches the box seen from here."""
        n, lab, st, cen = cv2.connectedComponentsWithStats(np.asarray(mask, np.uint8))
        L, W, H = self.size
        best = None
        for i in range(1, n):
            if st[i, 4] < 60:
                continue
            # pixel centre -> ray -> plane at half height
            ray = T_wc[:3, :3] @ np.array([(cen[i][0] - K[2]) / K[0], (cen[i][1] - K[3]) / K[1], 1.0])
            if abs(ray[2]) < 1e-6:
                continue
            lam = (self.tz + H / 2 - T_wc[2, 3]) / ray[2]
            p = T_wc[:3, 3] + lam * ray
            if not (self.region[0] < p[0] < self.region[1] and self.region[2] < p[1] < self.region[3]):
                continue
            uv = CF.project(CF.box_corners(p[0], p[1], 0.0, L, W, self.tz, self.tz + H), T_wc, K)
            area = cv2.contourArea(cv2.convexHull(uv.astype(np.float32)))
            ratio = st[i, 4] / max(area, 1.0)
            if 0.4 < ratio < 1.6 and (best is None or abs(ratio - 1) < abs(best[0] - 1)):
                best = (ratio, p[:2])
        if best is None:
            self.n["init: no box-sized blob"] += 1
            return
        r = CF.fit_box_2d(mask, T_wc, K, (best[1][0], best[1][1], 0.0), (L, W), self.tz, self.tz + H,
                          yaw_starts_deg=(-35, -15, 0, 15, 35))
        if r is None or r["cost"] > 0.2:
            self.n["init: poor fit"] += 1
            return
        self.kf = BoxFilter(t, r["xy"], r["yaw"])
        self.last_cam = t
        self.get_logger().info(f"cube_tracker: box found at {np.round(r['xy'], 4).tolist()}, yaw "
                               f"{math.degrees(r['yaw']):.1f} deg, outline mismatch {r['cost']:.2f}")
        self.publish(t)

    # ---------------------------------------------------------------- output
    def publish(self, t):
        x, P = self.kf.x, self.kf.P
        o = Odometry()
        o.header.frame_id = "base"
        o.header.stamp.sec = int(self.kf.t)
        o.header.stamp.nanosec = int(round((self.kf.t - int(self.kf.t)) * 1e9)) % 1000000000
        o.child_frame_id = "track_0"
        o.pose.pose.position.x, o.pose.pose.position.y = float(x[0]), float(x[1])
        o.pose.pose.position.z = float(self.tz + self.size[2] / 2)
        o.pose.pose.orientation.z, o.pose.pose.orientation.w = math.sin(x[2] / 2), math.cos(x[2] / 2)
        pc = [0.0] * 36
        pc[0], pc[7], pc[35] = float(P[0, 0]), float(P[1, 1]), float(P[2, 2])
        o.pose.covariance = pc
        o.twist.twist.linear.x, o.twist.twist.linear.y, o.twist.twist.angular.z = float(x[3]), float(x[4]), float(x[5])
        tc = [0.0] * 36
        tc[0] = float(max(0.0, self.kf.t - self.last_cam))
        o.twist.covariance = tc
        self.pub.publish(o)
        if self.n["published"] % 10 == 0:
            d = Detection3DArray()
            d.header = o.header
            det = Detection3D()
            det.header, det.id = o.header, "track_0"
            det.bbox.center.position.x, det.bbox.center.position.y = float(x[0]), float(x[1])
            det.bbox.size.x, det.bbox.size.y, det.bbox.size.z = map(float, self.size)
            d.detections.append(det)
            self.pub_det.publish(d)
        self.n["published"] += 1

    def report(self):
        pm = float(np.median(self.proc)) if self.proc else float("nan")
        st = "none" if self.kf is None else f"[{self.kf.x[0]:.3f}, {self.kf.x[1]:.3f}] yaw {math.degrees(self.kf.x[2]):.1f}"
        self.get_logger().info(f"box {st}, counts {dict(sorted(self.n.items()))}, proc {pm:.1f} ms med")
        if self.log:
            self.log.flush()


def main():
    rclpy.init()
    node = CubeTracker()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    except Exception:  # noqa: BLE001
        if rclpy.ok():
            raise                     # a real error; after SIGINT a frame still in flight fails to publish (c3push_1252)
    finally:
        if node.log:
            node.log.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
