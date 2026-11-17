"""Multi-camera object tracker (perception stage 3b-1, 2026-11-13): the wrist Gemini pair + static cameras (ZED) ->
planar box tracks for the C3+ push planner. Core in tracking.py (see there for the pipeline).

Subscribes, per camera in the config (`cameras` on the wrist bracket, `static_cameras` in the world):
  /<name>/depth/image_raw (16UC1 [mm], from depth_noise or the real driver), /<name>/color/camera_info, /joint_states.
Camera poses: wrist cameras from Pinocchio FK of fr3_hand at the image stamp x the mount (config), static cameras from
eye / target. The hand pose at the stamp also masks the hand / fingers / bracket out of every camera's points.
Publishes:
  /perception/tracks       nav_msgs/Odometry per track and camera frame (child_frame_id "track_<id>"; pose = centre
                           (z = mid height) + yaw, twist = filtered velocity, header.stamp = estimate time = newest
                           measurement); pose.covariance[0, 7, 35] = x, y, yaw variance
  /perception/detections   vision_msgs/Detection3DArray (id "track_<id>", size = tracked top extents x height)
Parameter debug_log: jsonl of the raw per-camera measurements (for the accuracy check against ground truth).
"""
import bisect
import collections
import json
import math
import threading

import numpy as np
import pinocchio as pin
import rclpy
import yaml
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image, JointState
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose

from ci_mpc_perception import tracking as T

DEFAULT_CONFIG = "/home/njohnson/franka_ros2_ws/src/ci_mpc/ci_mpc_perception/config/push_cams_sim.yaml"
ARM = [f"fr3_joint{i}" for i in range(1, 8)]


def mount_optical_in_hand(cfg, k):
    """Same construction as scripts/isaac/wrist_camera.add_mount_cameras: T(clock) @ T(camera in mount)."""
    c = math.radians(cfg["mount"].get("clock_deg", 0.0))
    T_m = np.eye(4)
    T_m[:2, :2] = [[math.cos(c), -math.sin(c)], [math.sin(c), math.cos(c)]]
    z = np.array(k["z_axis"], float)
    z /= np.linalg.norm(z)
    x = np.array(k["x_axis"], float)
    x -= (x @ z) * z
    x /= np.linalg.norm(x)
    Tc = np.eye(4)
    Tc[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    Tc[:3, 3] = k["position"]
    return T_m @ Tc


def static_optical_pose(k):
    if "T_base_optical" in k:          # calibrated pose (scripts/real calibration session), overrides eye / target
        return np.array(k["T_base_optical"], float)
    eye, tgt = np.array(k["eye"], float), np.array(k["target"], float)
    z = tgt - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    Tw = np.eye(4)
    Tw[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    Tw[:3, 3] = eye
    return Tw


class ObjectTracker(Node):
    def __init__(self):
        super().__init__("object_tracker")
        dp = self.declare_parameter
        dp("config", DEFAULT_CONFIG)
        dp("viz", False)                           # live viewer topics /perception/viz* (viz.py)
        dp("viz_log", "")                          # + replay jsonl of /perception/dash (dashboard.py)
        dp("urdf_path", "/home/njohnson/ci_mpc_assets/fr3_spacer3.urdf")
        dp("table_z", 0.2)
        dp("table_lo", [0.2, -0.4])
        dp("table_hi", [0.8, 0.4])
        dp("stride", 2)
        dp("meas_std_wrist", [0.0015, 0.026])     # [m, rad] per measurement
        dp("meas_std_static", [0.003, 0.05])
        dp("joint_stamp", "arrival")               # "arrival" (Isaac: /joint_states stamps ~0.24 s behind) | "header"
        dp("cameras", [""])                        # subset of camera names ("" = all in the config)
        dp("q_acc", [0.3, 3.0])                    # tracker process noise: [m/s^2, rad/s^2] white acceleration
        dp("anchor_cams", [""])                    # static cameras that veto wrist fits / re-seat a track that lost the
                                                   # box while occluded (tracking.Tracker anchor_cams); "" = off
        dp("debug_log", "")
        dp("wrist_full_only", True)                # wrist cameras only with the full top face in view
        dp("dump_dir", "")                         # every dump_every-th frame per camera: raw world points + poses (npz)
        dp("dump_every", 15)
        # object gate (real FR3, 2026-11-16, c3push_1146): half of all ZED fits were robot parts leaking through the hand
        # mask (fingertips at push height: 24 points, top 25 mm; hand housing: top 0.15 m); the planner switched to them
        # when the box track went stale and chased its own hand. Keep only fits whose top is in object_top [lo, hi] (base
        # z, m) and whose sides are in object_ext [min, max] (m). On that run: 276 of 792 fits kept, all on the box path.
        # hi <= lo = off (default; Isaac unchanged).
        dp("object_top", [0.0, 0.0])
        dp("object_ext", [0.0, 0.0])
        # FR3 joint offsets added to the measured q for the hand / arm mask (wrist_gemini_handeye.yaml joint_offsets_rad:
        # ~7 mm at the hand); zeros = off (Isaac)
        dp("joint_offsets", [0.0] * 7)
        # --- fusion (src-eb, 2026-11-16; user: use the wrist Geminis + the robot's own pusher position in contact) ---
        # handeye: wrist_gemini_handeye.yaml -> wrist cameras whose name matches a topic_name there use
        # FK_flange(q + joint_offsets) @ T_ee_cam (calibrated colour optical frame) instead of the config's mount pose.
        dp("handeye", "")
        # depth_only: wrist depth arrives UNregistered (driver without colour / depth_registration, for rate + CPU): use
        # /<name>/depth/camera_info and T_color_depth from the handeye yaml (captured once from the driver's depth_to_color)
        dp("depth_only", False)
        # wrist_gate [m]: a wrist fit may only update a track it agrees with (xy within gate + 2 sigma, yaw within the yaw
        # gate); wrist fits never start tracks while an anchor camera is set. 0 = off
        dp("wrist_gate", 0.0)
        # contact_push: the pusher fingertip (FK, contact_r radius, pusher_z along the hand z axis) is a one-sided
        # measurement of the touched face (tracking.Track.contact); applied at contact_rate Hz below the box top
        dp("contact_push", False)
        dp("contact_r", 0.0088)
        dp("pusher_z", 0.1041)
        dp("contact_rate", 50.0)
        dp("contact_coast", 2.0)        # [s] contact-only tracking allowed this long after the last camera / static moment
        # stride for the wrist cameras (0 = stride): 848x530 depth at stride 2 is ~110k points per frame; with two Geminis at
        # 30 Hz + the ZED the single callback thread fell behind and 50 % of wrist frames found no joint state at their
        # stamp (c3push_1244). Joint states now have their own thread as well.
        dp("stride_wrist", 0)
        # process only every wrist_every-th frame per wrist camera (2 Geminis at 30 Hz + the ZED overloaded the one callback
        # thread: queued joint states -> 50 % "no joint state at stamp", c3push_1244)
        dp("wrist_every", 1)
        # roi_fit [m]: for every sized track, fit the top face from the points inside its PREDICTED footprint dilated by
        # roi_fit (and below the object gate's top bound) before clustering the rest. With the hand behind the cube the
        # ZED's cube cluster merged with robot / flying edge pixels (38 x 203 mm, top 72) and the object gate dropped it ->
        # track lost at the start pose (c3push_1307; also 1244, 1202). 0 = off.
        dp("roi_fit", 0.0)
        # arrow: read a dark arrow drawn on the box top face from the STATIC cameras' colour image (pixel-aligned with their
        # depth) and use it to pick the yaw branch (360 deg instead of mod 90; tracking.arrow_yaw / Track.arrow)
        dp("arrow", False)
        # object_size [L, W] (m): the box's KNOWN footprint. A static-camera face fit shorter than it on an axis is cut at
        # the far edge (seen at a grazing angle): put the centre half the known size behind the edge facing the camera.
        # Isaac ovn_b1 (ON+T s0 / ON+T+C3 s0, ~14k ZED fits each): the estimate sat ~5.5 mm towards the ZED; raw error med
        # 4.2 / p90 7.2 mm -> 1.2 / 2.5 mm offline. Most fine-correction misses had the cube truly within 5 mm while the
        # estimate said 5-10 mm. [] = off. (Real ZED faces read 54-57 mm, i.e. not shorter -> mostly inactive there.)
        dp("object_size", [0.0])
        # wrist_stale / wrist_gate_stale: tracking.Tracker (wrist fits update a track the anchor camera lost; 0 = off)
        dp("wrist_stale", 0.0)
        dp("wrist_gate_stale", 0.04)
        # color_fit (color_fit.py): box pose from the STATIC cameras' colour image (needs zed_publisher --rgb) for each tracked
        # box. "fallback": only when no depth fit of this frame lies in the track's footprint (pusher at the cube: depth
        # fits rejected as slivers, c3push_0942-1013); "always": every frame, alongside the depth fit; "off".
        # color_size [L, W, H] (m): box size for the outline (0 = the track's measured footprint + object_top centre).
        from rcl_interfaces.msg import ParameterDescriptor
        dp("color_fit", "off", ParameterDescriptor(dynamic_typing=True))   # "off" on the command line arrives as bool False
        dp("color_name", "red")
        dp("color_size", [0.0])
        dp("color_max_cost", 0.4)                  # mask/outline mismatch above this: fit not used
        dp("color_std", [0.004, 0.15])             # [m, rad] measurement noise (yaw: 8-12 deg apart from the depth fit)
        # occlusion (c3push_1045: the hand passed between the ZED and the cube, the fit slid onto the visible part, was
        # rejected and the track went stale -> 4 retreats): outline pixels hidden behind something in front (same-frame
        # depth) are not penalised, a prior (cost per m from the prediction) holds a mostly hidden box, and the position
        # noise grows with the hidden fraction: std * (1 + color_occ_gain * occ_frac)
        dp("color_occlusion", True)
        dp("color_prior", 2.0)
        dp("color_occ_gain", 3.0)
        # reject fits of a mostly hidden box (c3push_1106: the hand covered the cube, 48-150 red px of ~800, fits 14-45 mm
        # off moved the estimate out of the region -> ABORT; fits with >= 175 px were within 3-8 mm): box-coloured pixels <
        # color_min_vis of the fitted outline, or hidden fraction > 0.5 with mismatch > color_occ_cost
        dp("color_min_vis", 0.2)
        dp("color_occ_cost", 0.3)
        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        cfg = yaml.safe_load(open(gp("config")))
        self.table_z, self.lo, self.hi, self.stride = gp("table_z"), gp("table_lo"), gp("table_hi"), gp("stride")
        self.joint_stamp = gp("joint_stamp")
        self.obj_top, self.obj_ext = list(gp("object_top")), list(gp("object_ext"))
        self.q_off = np.array(gp("joint_offsets"), float)
        assert len(self.q_off) == 7, "joint_offsets needs 7 values"
        self.wrist_full_only = gp("wrist_full_only")
        sw, ss = gp("meas_std_wrist"), gp("meas_std_static")
        want = [c for c in gp("cameras") if c]
        self.cams = {}
        for k in cfg.get("cameras", []):
            self.cams[k["name"]] = dict(wrist=True, T=mount_optical_in_hand(cfg, k), R=np.diag([sw[0] ** 2, sw[0] ** 2, sw[1] ** 2]))
        for k in cfg.get("static_cameras", []):
            self.cams[k["name"]] = dict(wrist=False, T=static_optical_pose(k), R=np.diag([ss[0] ** 2, ss[0] ** 2, ss[1] ** 2]))
        self.depth_only = bool(gp("depth_only"))
        if gp("handeye"):
            he = yaml.safe_load(open(gp("handeye")))
            assert he.get("ee_frame", "flange") == "flange", "handeye: T_ee_cam must be in the flange frame"
            for hc in he["cameras"]:
                c = self.cams.get(hc["topic_name"])
                if c is None or not c["wrist"]:
                    continue
                c["T_flange"] = np.array(hc["T_ee_cam"], float)
                if self.depth_only:
                    assert "T_color_depth" in hc, f"depth_only: no T_color_depth for {hc['topic_name']} in {gp('handeye')}"
                    c["T_flange"] = c["T_flange"] @ np.array(hc["T_color_depth"], float)
        if want:
            self.cams = {n: c for n, c in self.cams.items() if n in want}
        full = pin.buildModelFromUrdf(gp("urdf_path"))
        lock = [j for j in range(1, full.njoints) if full.names[j] not in ARM]
        self.model = pin.buildReducedModel(full, lock, pin.neutral(full))
        self.data = self.model.createData()
        self.data_c = self.model.createData()          # contact FK runs on the joint-state thread
        self.js_lock = threading.Lock()
        self.stride_wrist = int(gp("stride_wrist")) or self.stride
        self.wrist_every = max(1, int(gp("wrist_every")))
        self.n_in = collections.Counter()
        self.roi_fit = float(gp("roi_fit"))
        self.arrow_on = bool(gp("arrow"))
        osz = [float(v) for v in gp("object_size")]
        self.obj_size = np.array(osz[:2]) if len(osz) >= 2 and min(osz[:2]) > 0 else None
        self.n_size_anchor = 0
        self.n_arrow = collections.Counter()
        cm = gp("color_fit")
        self.color_mode = "off" if cm is False else str(cm)
        assert self.color_mode in ("off", "fallback", "always"), f"color_fit: off | fallback | always, not {self.color_mode}"
        self.color_name, self.color_max_cost = str(gp("color_name")), float(gp("color_max_cost"))
        csz = [float(v) for v in gp("color_size")]
        self.color_size = np.array(csz[:3]) if len(csz) >= 3 and min(csz[:3]) > 0 else None
        cs = gp("color_std")
        self.R_color = np.diag([cs[0] ** 2, cs[0] ** 2, cs[1] ** 2])
        self.n_color = collections.Counter()
        self.color_occ, self.color_prior, self.color_occ_gain = bool(gp("color_occlusion")), float(gp("color_prior")), \
            float(gp("color_occ_gain"))
        self.color_min_vis, self.color_occ_cost = float(gp("color_min_vis")), float(gp("color_occ_cost"))
        self.hand = self.model.getFrameId(cfg["mount"]["parent_frame"])
        self.flange = self.model.getFrameId("fr3_link8")
        self.link_frames = [self.model.getFrameId(n) for n in ("fr3_link4", "fr3_link5", "fr3_link6", "fr3_link7")]
        self.js = collections.deque(maxlen=4000)
        self.tracker = T.Tracker(anchor_cams=tuple(c for c in gp("anchor_cams") if c), q_acc=tuple(gp("q_acc")),
                                 wrist_gate=float(gp("wrist_gate")), wrist_stale=float(gp("wrist_stale")),
                                 wrist_gate_stale=float(gp("wrist_gate_stale")),
                                 wrist_cams=tuple(n for n, c in self.cams.items() if c["wrist"]))
        self.contact_push, self.contact_r, self.pusher_z = bool(gp("contact_push")), gp("contact_r"), gp("pusher_z")
        self.contact_dt, self.contact_t = 1.0 / max(gp("contact_rate"), 1e-3), -1e9
        self.contact_coast = float(gp("contact_coast"))
        # box top for the contact test: the object gate's lower top bound + its 15 mm tolerance (= table + H), else 5 cm
        self.box_top = (self.obj_top[0] + 0.015) if self.obj_top[1] > self.obj_top[0] else self.table_z + 0.05
        self.n_contact = 0
        self.contact_rej = collections.Counter()
        self.n_static = 0
        self.n_freeze = 0
        self.pub = self.create_publisher(Odometry, "/perception/tracks", 50)
        self.pub_det = self.create_publisher(Detection3DArray, "/perception/detections", 10)
        self.create_subscription(JointState, "/joint_states", self.on_js, 200)
        for name, c in self.cams.items():
            c["info"] = None
            info_topic = "depth" if (self.depth_only and c["wrist"]) else "color"
            self.create_subscription(CameraInfo, f"/{name}/{info_topic}/camera_info",
                                     lambda m, c=c: c.__setitem__("info", m), 10)
            self.create_subscription(Image, f"/{name}/depth/image_raw", lambda m, n=name: self.on_depth(n, m), 2)
            if (self.arrow_on or self.color_mode != "off") and not c["wrist"]:
                # a short buffer, matched to the depth stamp: in Isaac the depth comes ~60 ms after its colour image (the
                # depth_noise node's latency), so "latest colour" was always a newer frame (381 of 384 unmatched, ovn_b1)
                c["rgb"] = collections.deque(maxlen=12)
                self.create_subscription(Image, f"/{name}/color/image_raw", lambda m, n=name: self.on_rgb(n, m), 5)
        self.counts = collections.Counter()
        self.drops = collections.Counter()
        self.proc_ms = collections.deque(maxlen=200)
        self.log = open(gp("debug_log"), "a") if gp("debug_log") else None
        self.viz = None
        if gp("viz"):
            from ci_mpc_perception.viz import TrackerViz
            self.viz = TrackerViz(self, list(self.cams), self.table_z, log_path=gp("viz_log") or None)
        self.dump_dir, self.dump_every = gp("dump_dir"), gp("dump_every")
        import os as _os
        if not self.dump_dir and _os.environ.get("PERC_DUMP_DIR"):   # real runs: enable cloud dumps without a param
            self.dump_dir = _os.environ["PERC_DUMP_DIR"]
            self.dump_every = int(_os.environ.get("PERC_DUMP_EVERY", self.dump_every))
        if self.dump_dir:
            import os
            os.makedirs(self.dump_dir, exist_ok=True)
        self.create_timer(5.0, self.report)
        self.get_logger().info(f"object tracker: cameras {list(self.cams)} (wrist: "
                               f"{[n for n, c in self.cams.items() if c['wrist']]})")

    @staticmethod
    def stamp(msg):
        return msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec

    def on_js(self, msg):
        if all(n in msg.name for n in ARM):
            t = self.stamp(msg) if self.joint_stamp == "header" else self.get_clock().now().nanoseconds * 1e-9
            q = np.array([msg.position[msg.name.index(n)] for n in ARM]) + self.q_off
            with self.js_lock:
                self.js.append((t, q))
            if self.contact_push and t - self.contact_t >= self.contact_dt:
                self.contact_t = t
                self.feed_contact(t, q)

    def feed_contact(self, t, q):
        """pusher fingertip from FK at the joint-state stamp -> one-sided face measurement on every sized track"""
        pin.framesForwardKinematics(self.model, self.data_c, q)
        M = self.data_c.oMf[self.hand]
        p = M.translation + M.rotation[:, 2] * self.pusher_z
        # spawn guard in tracker.step (no new tracks next to the hand) - only while the hand is down near box height
        self.pusher_xy = p[:2].copy() if p[2] < self.box_top + 0.05 else None
        prev = getattr(self, "_p_prev", None)
        v = None if prev is None or t - prev[0] <= 1e-4 or t - prev[0] > 0.2 else (p[:2] - prev[1]) / (t - prev[0])
        self._p_prev = (t, p[:2].copy())
        if p[2] - self.contact_r > self.box_top:
            with self.js_lock:              # above the box: cannot touch it -> every track may be held static
                for tr in list(self.tracker.tracks.values()):
                    self._static_hold(tr, t, away=True)
            return
        with self.js_lock:          # the tracker is also stepped from the image thread
            self._contact_tracks(t, p, v)

    def _contact_tracks(self, t, p, v):
        for tr in list(self.tracker.tracks.values()):
            why = tr.contact(t, p[:2], self.contact_r, next(iter(tr.size_cam.values()), None), v_p=v, coast=self.contact_coast)
            if why == "":
                self.n_contact += 1
            elif why not in ("gap",):
                self.contact_rej[why] += 1
            self._static_hold(tr, t, away=(why == "gap"))

    def _static_hold(self, tr, t, away):
        """Pusher not touching the box: it cannot move. When a hold is first needed (no camera fit for > 0.3 s while away),
        the track is frozen at its pose at the last contact / camera time with zero velocity (Track.freeze; the KF had
        coasted on the push velocity, src-59 fake r2), then zero-velocity holds at 10 Hz keep it fresh. A new camera fit
        re-arms the freeze. If the freeze reference is > 0.6 s old the track is NOT held (a drifted estimate is never
        re-certified) and goes stale -> the runner retreats. 1f4ee2a only froze at a contact->away transition, so an
        untouched box occluded by an approaching hand went stale again (src-59 fake s4: 10 retreats in a 3.3 s loop)."""
        if not away:
            tr.away_since = None
            tr.freeze_cam = None                 # contact: the next hold must freeze again (pose may have changed)
            return
        if getattr(tr, "away_since", None) is None:
            tr.away_since = t
        last_cam = getattr(tr, "last_cam", tr.last_meas)
        if t - last_cam <= 0.3 or t - getattr(tr, "static_t", -1e9) < 0.1 or tr.n_meas < 3:
            return
        if getattr(tr, "freeze_cam", None) != last_cam:          # first hold since the last camera fit / contact
            if not tr.freeze(t):
                return
            tr.freeze_cam = last_cam
            self.n_freeze += 1
        if tr.static_hold(t):
            tr.static_t = t
            self.n_static += 1

    def hand_pose(self, t):
        with self.js_lock:
            js = list(self.js)
        if not js:
            return None
        ts = [s for s, _ in js]
        i = min(bisect.bisect_left(ts, t), len(ts) - 1)
        if i > 0 and abs(ts[i - 1] - t) < abs(ts[i] - t):
            i -= 1
        if abs(ts[i] - t) > 0.05:
            return None
        pin.framesForwardKinematics(self.model, self.data, js[i][1])
        M = self.data.oMf[self.hand]
        Th = np.eye(4)
        Th[:3, :3], Th[:3, 3] = M.rotation, M.translation
        pts = [self.data.oMf[f].translation.copy() for f in self.link_frames] + [Th[:3, 3].copy()]
        self.capsules = [(a, b, 0.08) for a, b in zip(pts[:-1], pts[1:])]   # forearm / wrist links (pose at stamp)
        return Th

    def flange_pose(self, t):
        """fr3_link8 pose at the joint state used by the last hand_pose(t) call (same sample)"""
        M = self.data.oMf[self.flange]
        Tf = np.eye(4)
        Tf[:3, :3], Tf[:3, 3] = M.rotation, M.translation
        return Tf

    def on_depth(self, name, msg):
        import time
        t0 = time.perf_counter()
        c = self.cams[name]
        if c["wrist"]:
            self.n_in[name] += 1
            if self.n_in[name] % self.wrist_every:
                return
        t = self.stamp(msg)
        if c["info"] is None:
            self.drops[f"{name}: no camera_info"] += 1
            return
        Th = self.hand_pose(t)
        if Th is None:
            self.drops[f"{name}: no joint state at stamp"] += 1
            return
        if c["wrist"] and "T_flange" in c:
            T_wc = self.flange_pose(t) @ c["T_flange"]
        else:
            T_wc = Th @ c["T"] if c["wrist"] else c["T"]
        k = c["info"].k
        z = np.frombuffer(msg.data, np.uint16).reshape(msg.height, msg.width).astype(np.float64) / 1000.0
        P = T.backproject(z, (k[0], k[4], k[2], k[5]), T_wc, self.stride_wrist if c["wrist"] else self.stride)
        if self.dump_dir and self.counts[name] % self.dump_every == 0:
            import os
            np.savez_compressed(os.path.join(self.dump_dir, f"{name}_{t:09.3f}.npz"), P=P[::2].astype(np.float32), T_wc=T_wc,
                                T_hand=Th, capsules=np.array([np.r_[a, b, r] for a, b, r in self.capsules]), t=t, t_recv=self.get_clock().now().nanoseconds * 1e-9, K=np.array(k))
        table = P[(np.abs(P[:, 2] - self.table_z) < 0.006) & (P[:, 0] > self.lo[0]) & (P[:, 0] < self.hi[0])
                  & (P[:, 1] > self.lo[1]) & (P[:, 1] < self.hi[1])]
        P = T.object_points(P, self.table_z, self.lo, self.hi, Th, capsules=self.capsules)
        P_obj = P
        roi_fits = []
        if self.roi_fit > 0 and len(P):
            z_hi = self.obj_top[1] if self.obj_top[1] > self.obj_top[0] else np.inf
            with self.js_lock:
                trs = [(tid, tr.estimate(t)[1], next(iter(tr.size_cam.values()), None))
                       for tid, tr in self.tracker.tracks.items() if tr.n_meas >= 3]
            for tid, x, size in trs:
                if size is None:
                    continue
                c_, s_ = math.cos(x[2]), math.sin(x[2])
                d_ = P[:, :2] - x[:2]
                loc = np.stack([c_ * d_[:, 0] + s_ * d_[:, 1], -s_ * d_[:, 0] + c_ * d_[:, 1]], axis=1)
                m = np.all(np.abs(loc) < np.asarray(size) / 2 + self.roi_fit, axis=1) & (P[:, 2] < z_hi)
                if m.sum() >= 40:
                    f = T.fit_top(P[m])
                    if f is not None and f["top"] > self.table_z + 0.015:
                        f["roi"] = tid
                        roi_fits.append(f)
                P = P[~m]                                                     # the rest is clustered as before
        fits = roi_fits + [f for f in (T.fit_top(cl) for cl in T.clusters(P))
                           if f is not None and f["top"] > self.table_z + 0.015]          # objects >= 15 mm tall
        # object gate: failing fits are DROPPED (not used to update or spawn). History: ed3d925 dropped them; c3push_1154
        # then lost the cube near the hand -> d8f1eb1 kept them for existing tracks; that cause was really fit_top's
        # one-sided band (6d3f7f1). c3push_1207: kept merged cube + finger fits in contact (53 x 128, 66 x 147 mm, yaw 30)
        # updated the cube track, its yaw jumped -3 -> -57 deg and the planner's repositioning landed on the cube (16 N).
        kept = []
        for f in fits:
            why = []
            if self.obj_top[1] > self.obj_top[0] and not (self.obj_top[0] <= f["top"] <= self.obj_top[1]):
                why.append("top")
            if self.obj_ext[1] > self.obj_ext[0] and not (min(f["ext"]) >= self.obj_ext[0] and max(f["ext"]) <= self.obj_ext[1]):
                why.append("size")
            f["gate"] = "+".join(why)
            for w in why:
                self.drops[f"gate: {w}"] += 1
            if not why:
                kept.append(f)
        rejected = [f for f in fits if f["gate"]]
        fits = kept
        for f in fits:
            f["edges"] = T.edge_support(f, table)
        if self.obj_size is not None and not c["wrist"]:
            cam_xy = T_wc[:2, 3]
            for f in fits:
                xy, a, ext = f["xy"], f["yaw"], f["ext"]
                sz = self.obj_size if abs(self.obj_size[0] - self.obj_size[1]) < 1e-6 else \
                    (self.obj_size if (ext[0] - ext[1]) * (self.obj_size[0] - self.obj_size[1]) >= 0 else self.obj_size[::-1])
                c_new = xy.copy()
                for i in range(2):
                    if ext[i] < sz[i] - 0.002:
                        ax = np.array([math.cos(a + i * math.pi / 2), math.sin(a + i * math.pi / 2)])
                        toward = 1.0 if ax @ (cam_xy - xy) >= 0 else -1.0     # the edge facing the camera is the real one
                        c_new = c_new - toward * ax * (sz[i] - ext[i]) / 2
                if np.any(c_new != xy):
                    f["xy"] = c_new
                    f["ext"] = np.maximum(ext, sz)
                    self.n_size_anchor += 1
        if self.arrow_on and not c["wrist"] and fits:
            buf = list(c.get("rgb") or [])
            m_ = min(buf, key=lambda m: abs(self.stamp(m) - t)) if buf else None
            if m_ is not None and abs(self.stamp(m_) - t) < 0.02 and m_.encoding in ("rgb8", "bgr8"):
                img = np.frombuffer(m_.data, np.uint8).reshape(m_.height, m_.width, 3)
                if m_.encoding == "bgr8":
                    img = img[..., ::-1]
                for f in fits:
                    ra = T.arrow_yaw(f["face"], f["top"], T_wc, (k[0], k[4], k[2], k[5]), img)
                    f["arrow"] = None if ra is None else ra[0]
                    if ra is not None:
                        f["arrow_px"], f["arrow_ratio"] = ra[1], ra[3]
                    self.n_arrow["seen" if ra is not None else "none"] += 1
            else:
                self.n_arrow["no_rgb"] += 1
        with self.js_lock:
            self.tracker.step(t, fits, c["R"], cam=name, full_only=c["wrist"] and self.wrist_full_only,
                              pusher_xy=getattr(self, "pusher_xy", None) if self.contact_push else None)
        color_fits = []
        if self.color_mode != "off" and not c["wrist"]:
            # after the depth step ("fallback" = for tracks it did not update at t). zed_publisher sends the colour image
            # AFTER the depth image with the same stamp (c3push_1013 bag): if it is not here yet, the colour step runs
            # from on_rgb when it arrives (single-threaded executor: no race)
            if self._rgb_at(c, t) is None:
                c["pending_color"] = (t, T_wc, k, list(fits), msg.header, z)
            else:
                color_fits = self._color_fits(c, t, T_wc, k, fits, z)
                self._color_step(name, t, color_fits)
        fits = fits + color_fits
        self.counts[name] += 1
        if self.viz is not None:
            with self.js_lock:
                self.viz.frame(name, msg.header.stamp, T_wc, P_obj, fits, rejected, list(self.tracker.tracks.items()), t)
        if self.log:
            self.log.write(json.dumps(dict(t=t, cam=name, fits=[dict(xy=f["xy"].tolist(), yaw=f["yaw"], ext=f["ext"].tolist(),
                                                                     top=f["top"], n=f["n"], gate=f.get("gate", ""),
                                                                     roi=f.get("roi", -1), arrow=f.get("arrow"),
                                                                     src=f.get("src", "depth"),
                                                                     edges=[bool(e[2]) for e in f.get("edges", ())])
                                                                for f in fits + rejected])) + "\n")
        self.publish(msg.header)
        self.proc_ms.append(1e3 * (time.perf_counter() - t0))

    def _rgb_at(self, c, t):
        buf = list(c.get("rgb") or [])
        m_ = min(buf, key=lambda m: abs(self.stamp(m) - t)) if buf else None
        return m_ if (m_ is not None and abs(self.stamp(m_) - t) <= 0.02) else None

    def on_rgb(self, name, m):
        c = self.cams[name]
        c["rgb"].append(m)
        p = c.get("pending_color")
        if p is None or abs(self.stamp(m) - p[0]) > 0.02:
            return
        c["pending_color"] = None
        t, T_wc, k, depth_fits, header, z = p
        color_fits = self._color_fits(c, t, T_wc, k, depth_fits, z)
        if not color_fits:
            return
        self._color_step(name, t, color_fits)
        if self.log:
            self.log.write(json.dumps(dict(t=t, cam=name, fits=[dict(xy=f["xy"].tolist(), yaw=f["yaw"], ext=f["ext"].tolist(),
                                                                     top=f["top"], n=f["n"], gate="", src="color",
                                                                     cost=f.get("cost")) for f in color_fits])) + "\n")
        self.publish(header)

    def _color_step(self, name, t, color_fits):
        for f in color_fits:              # one step per fit: its noise grows with the hidden fraction
            R = self.R_color.copy()
            R[:2, :2] *= (1.0 + self.color_occ_gain * f.get("occ_frac", 0.0)) ** 2
            with self.js_lock:
                self.tracker.step(t, [f], R, cam=name, full_only=False,
                                  pusher_xy=getattr(self, "pusher_xy", None) if self.contact_push else None)

    def _color_fits(self, c, t, T_wc, k, depth_fits, z=None):
        """colour-image box fits (color_fit.py) for the tracked boxes this frame's depth fits missed ("fallback") / all."""
        from ci_mpc_perception import color_fit as CF
        m_ = self._rgb_at(c, t)
        if m_ is None or m_.encoding not in ("rgb8", "bgr8"):
            self.n_color["no_rgb"] += 1
            return []
        with self.js_lock:
            trs = [(tid, tr, tr.estimate(t)[1], next(iter(tr.size_cam.values()), None))
                   for tid, tr in self.tracker.tracks.items() if tr.n_meas >= 3]
        out, mask = [], None
        for tid, tr, x, size in trs:
            if self.color_size is not None:
                size_, top = self.color_size[:2], self.table_z + self.color_size[2]
            elif size is not None:
                size_ = np.asarray(size, float)
                top = (self.obj_top[0] + self.obj_top[1]) / 2 if self.obj_top[1] > self.obj_top[0] else self.table_z + float(np.mean(size_))
            else:
                continue
            if self.color_mode == "fallback":
                if getattr(tr, "last_cam", -1e9) >= t - 1e-6:     # the depth step updated this track at t
                    self.n_color["depth_ok"] += 1
                    continue
            if mask is None:
                img = np.frombuffer(m_.data, np.uint8).reshape(m_.height, m_.width, -1)[..., :3]
                if m_.encoding == "rgb8":
                    img = np.ascontiguousarray(img[..., ::-1])
                mask = CF.color_mask(img, self.color_name)
            K4 = (k[0], k[4], k[2], k[5])
            occ = None
            if self.color_occ and z is not None and z.shape == mask.shape:
                occ = CF.occluder_mask(z, T_wc, K4, x[:3], size_, self.table_z, top)
            r = CF.fit_box_2d(mask, T_wc, K4, x[:3], size_, self.table_z, top, occ=occ,
                              w_prior=self.color_prior if occ is not None else 0.0)
            if r is None:
                self.n_color["none"] += 1
                continue
            if r["cost"] > self.color_max_cost:
                self.n_color["cost"] += 1
                continue
            if r.get("vis_frac", 1.0) < self.color_min_vis or (r.get("occ_frac", 0.0) > 0.5 and r["cost"] > self.color_occ_cost):
                self.n_color["hidden"] += 1
                continue
            face = CF.top_face_points(r["xy"], r["yaw"], size_, top)
            f = dict(xy=r["xy"], yaw=r["yaw"], ext=np.array(size_, float), top=float(top), n=r["n_px"], face=face,
                     edges=[], spawn_ok=False, gate="", src="color", cost=r["cost"], trusted=True,
                     occ_frac=r.get("occ_frac", 0.0))
            out.append(f)
            self.n_color["ok"] += 1
        return out

    def publish(self, header):
        det = Detection3DArray()
        det.header.frame_id = "base"
        det.header.stamp = header.stamp
        with self.js_lock:
            tracks = list(self.tracker.tracks.items())
        for tid, tr in tracks:
            if tr.n_meas < 3:
                continue
            with self.js_lock:
                te, x, P = tr.estimate()
            size = next(iter(tr.size_cam.values()), tr.last_ext)
            o = Odometry()
            o.header.frame_id = "base"
            o.header.stamp.sec = int(te)
            o.header.stamp.nanosec = int(round((te - int(te)) * 1e9)) % 1000000000
            o.child_frame_id = f"track_{tid}"
            o.pose.pose.position.x, o.pose.pose.position.y = float(x[0]), float(x[1])
            o.pose.pose.position.z = float(self.table_z)
            o.pose.pose.orientation.z, o.pose.pose.orientation.w = math.sin(x[2] / 2), math.cos(x[2] / 2)
            cov = [0.0] * 36
            cov[0], cov[7], cov[35] = float(P[0, 0]), float(P[1, 1]), float(P[2, 2])
            o.pose.covariance = cov
            o.twist.twist.linear.x, o.twist.twist.linear.y = float(x[3]), float(x[4])
            o.twist.twist.angular.z = float(x[5])
            # twist.covariance[0] = CAMERA age at the stamp: s since the last camera fit (contact and static-hold updates
            # also move the stamp, so the stamp alone looked fresh while the hand hovered over the box and hid it from the
            # ZED: Isaac ovn_ho OH+T+S s0 goal 3, robot and estimate frozen for 68 s, 15 mm off; c3push_1202 on the robot)
            tc = [0.0] * 36
            tc[0] = float(max(0.0, te - getattr(tr, "last_cam", te)))
            o.twist.covariance = tc
            self.pub.publish(o)
            d = Detection3D()
            d.header = det.header
            d.id = o.child_frame_id
            d.bbox.center = o.pose.pose
            d.bbox.size.x, d.bbox.size.y = float(size[0]), float(size[1])
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = "box"
            hyp.hypothesis.score = 1.0
            d.results.append(hyp)
            det.detections.append(d)
        self.pub_det.publish(det)

    def report(self):
        pm = np.median(self.proc_ms) if self.proc_ms else float("nan")
        self.get_logger().info(f"frames {dict(self.counts)}, tracks {len(self.tracker.tracks)} {self.tracker.stats}, "
                               f"contact {self.n_contact} rej {dict(self.contact_rej)} static {self.n_static} freeze {self.n_freeze}, "
                               f"arrow {dict(self.n_arrow)}, size_anchor {self.n_size_anchor}, color {dict(self.n_color)}, "
                               f"proc {pm:.1f} ms med, dropped {dict(self.drops)}")
        if self.log:
            self.log.flush()


def main():
    rclpy.init()
    node = ObjectTracker()
    # single-threaded: a 2-thread MultiThreadedExecutor (joint states on their own thread) raised the per-frame time from
    # 13 to 60-80 ms (GIL + rclpy executor overhead at 200-500 Hz joint states) and starved the ZED (src-59 fake cp3/cp4,
    # 4d09402). The load is cut at the source instead: wrist_every, stride_wrist, image queue depth 2.
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
