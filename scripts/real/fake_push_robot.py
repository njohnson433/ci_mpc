#!/usr/bin/env python3
"""Fake FR3 + fake static ZED + a pushable box, for testing push_c3plus_real.py without the robot (2026-11-16).

Same topics as the real setup (franka_hardware + zed_publisher.py), so the runner, the object_tracker and the safety
checks run unchanged:
  - arm: follows /cartesian_impedance_controller/mpc_command (pose = Desk-profile TCP in the NOMINAL model) with damped
    least-squares IK; publishes /joint_states (header stamp = system clock, 500 Hz, like franka_hardware) and
    franka_robot_state (Move mode, O_F_ext_hat_K = 0). The TRUE arm has the src-5d joint offsets (wrist_gemini_handeye.yaml):
    the world (box contact, rendering) uses FK(q + offsets), the published q is the measured one, so the runner's
    offset mapping is exercised (without it the pusher would sit a few mm off where the planner thinks it is).
  - box: planar quasi-static pushing by the pusher sphere (closed-finger block, r 8.8 mm, 0.7 mm past the TCP);
    ellipsoidal limit surface (v ~ F, w ~ m / c^2, c = sqrt((a^2 + b^2) / 3)); no pusher-box friction.
  - ZED: depth of table plane + box ray-cast from the camera config's T_base_optical at 640x360 (zed_publisher.py
    --decimate 2 intrinsics), 0.5 mm noise, ~12 Hz, RELIABLE QoS. The arm is not rendered (no occlusion).
Ground truth of the box -> --truth (jsonl, 10 Hz).
  fake_push_robot.py --box 0.50,0.0,10 --size 0.10,0.10,0.06 --truth /tmp/truth.jsonl
"""
import os

# one BLAS / OpenMP thread (set before numpy loads; inherited by spawned children): numpy's threaded BLAS ran the first
# fake test at ~2700 % CPU, load ~20, and caused communication_constraints_violation reflexes on a real-FR3 zedcal run
# in parallel (src-9b, 2026-11-16 09:46). Same rule as the Isaac tracker / push solver (2026-10-30, 2026-11-13).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import json
import sys
import time

import numpy as np
import pinocchio as pin
import rclpy
import yaml
from ci_mpc_msgs.msg import MpcCommand
from franka_msgs.msg import FrankaRobotState
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, JointState

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ARM = [f"fr3_joint{i}" for i in range(1, 8)]

p = argparse.ArgumentParser()
p.add_argument("--tip-bias", default="0,0", help="x,y [m]: the arm settles this far SHORT of the commanded position (robot "
               "impedance equilibrium offset, src-f1 fit 11-24: ~ +0.0023,-0.0005 in base x,y; default none)")
p.add_argument("--tip-deadband", type=float, default=0.0, help="[m] position errors below this are not corrected "
               "(joint friction against K; robot fit 11-24 ~0.001; default 0)")
p.add_argument("--box", default="0.50,0.0,10", help="x,y,yaw_deg (with --pin: the pin's COM pose, +x = towards the head)")
p.add_argument("--pin", action="store_true", help="the object is a pin (2026-11-17): footprint 39 x 10 x 10 mm, its centre "
               "3.5 mm from the COM towards the shank (objects.make_object('pin'))")
p.add_argument("--tool", default="", help="tool_tip.yaml: pusher = the calibrated tool (centre + radius, ruler length if "
               "present), as push_c3plus_real.py --tool")
p.add_argument("--track", action="store_true", help="publish the object pose (COM) on /perception/tracks (id pin0) at 10 Hz "
               "with --track-noise (runner --tracker external); the ZED depth is still published")
p.add_argument("--track-noise", default="0.0005,1.0", help="position [m], yaw [deg] noise std of --track")
p.add_argument("--track-rate", type=float, default=10.0, help="--track publish rate [Hz] (real pin_tracker ~9 Hz)")
p.add_argument("--track-latency", type=float, default=0.0, help="--track: publish the pose from this long ago with its "
               "capture stamp [s] (camera -> fit delay; real ~0.05)")
p.add_argument("--size", default="0.10,0.10,0.06", help="full extents L,W,H [m]")
p.add_argument("--table-z", type=float, default=0.01)
p.add_argument("--camera-config", default=os.path.join(ROOT, "ci_mpc_perception", "config", "push_cams_real.yaml"))
p.add_argument("--joint-offsets", default=os.path.join(ROOT, "ci_mpc_perception", "config", "wrist_gemini_handeye.yaml"))
p.add_argument("--urdf", default=os.path.expanduser("~/ci_mpc_assets/fr3_spacer3.urdf"))
p.add_argument("--truth", default="")
p.add_argument("--q0", default="", help="start joint configuration q1..q7 [rad] (default: home)")
p.add_argument("--noise", type=float, default=0.0005, help="depth noise std [m]")
p.add_argument("--zed-rate", type=float, default=12.0)
p.add_argument("--blind-contact", type=float, default=0.0, help="after the pusher has been within 3 mm of the box for 1 s, "
               "hide the box from the fake ZED for this long [s] (forces a stale track -> retreat that starts IN CONTACT, as "
               "on the real robot where the hand next to the cube spoils the ZED fits: c3push_1219 / 1221); 0 = off")
p.add_argument("--blind-max", type=int, default=2, help="at most this many --blind-contact episodes")
p.add_argument("--mu-push", type=float, default=0.0, help="Coulomb friction at the pusher-box contact (0 = frictionless, "
               "the old model: only the normal component pushes). With mu > 0 the pusher's tangential motion during a push "
               "drags the contact point (sticking up to the friction cone), as the planner's LCS assumes (mu_ee 0.42)")
p.add_argument("--occlude-hand", action="store_true", help="draw the hand into the ZED depth as two cylinders along the "
               "hand axis: the pusher finger (r 9 mm, tip to 10 cm) and the hand body (r 5 cm, 10-25 cm above the tip). "
               "Occludes the box from the camera side, adds hand pixels next to it (real c3push_1315: the descending "
               "hand on the box's ZED side hid it, stale -> retreat loop)")
p.add_argument("--blind-side", type=float, default=0.0, help="hide the box from the ZED whenever the pusher is within this "
               "horizontal distance [m] of the box footprint on the camera's side, below 15 cm over the table (rule "
               "version of --occlude-hand); 0 = off")
a = p.parse_args()

full = pin.buildModelFromUrdf(a.urdf)
model = pin.buildReducedModel(full, [j for j in range(1, full.njoints) if full.names[j] not in ARM], pin.neutral(full))
data = model.createData()
fid = model.getFrameId("fr3_hand_tcp")
q_off = np.array(yaml.safe_load(open(a.joint_offsets))["joint_offsets_rad"], float) if a.joint_offsets != "none" else np.zeros(7)
PUSH_OFF, R_PUSH = 0.1129 - 0.0088 - 0.1034, 0.0088
q = np.array([0.0, -np.pi / 4, 0.0, -3 * np.pi / 4, 0.0, np.pi / 2, np.pi / 4])
if a.q0:                                     # start configuration (e.g. a real run's joint state before a push)
    q = np.array([float(v) for v in a.q0.split(",")], float)
Q0 = q.copy()

bx, by, byaw = (float(v) for v in a.box.split(","))
box = np.array([bx, by, np.radians(byaw)])
L, W, H = (float(v) for v in a.size.split(","))
COM_OFF = 0.0
if a.pin:                                   # 'box' = the footprint centre; the pin COM is 3.5 mm towards the head (+x)
    L, W, H = 0.039, 0.010, 0.010
    COM_OFF = 0.0035
    box[:2] -= COM_OFF * np.array([np.cos(box[2]), np.sin(box[2])])
if a.tool:                                  # pusher = calibrated tool, exactly as push_c3plus_real.py --tool
    tl = yaml.safe_load(open(a.tool))
    pcf = np.array(tl["pusher_centre_flange"], float)
    if tl.get("tipcheck_tip_z"):
        tipf, axf = np.array(tl["tip_flange"], float), np.array(tl["axis_flange"], float)
        tipf = tipf + axf * ((float(tl["tipcheck_tip_z"]) - tipf[2]) / axf[2])
        pcf = tipf - float(tl["radius"]) * axf
    pin.framesForwardKinematics(model, data, pin.neutral(model))
    T_f_tcp = data.oMf[model.getFrameId("fr3_link8")].actInv(data.oMf[fid])
    PUSH_OFF_V = T_f_tcp.actInv(pcf)
    R_PUSH = float(tl["radius"])
else:
    PUSH_OFF_V = np.array([0.0, 0.0, PUSH_OFF])
hb = np.array([L / 2, W / 2])
c2 = (hb[0] ** 2 + hb[1] ** 2) / 3.0

zk = yaml.safe_load(open(a.camera_config))["static_cameras"][0]
T_bz = np.array(zk["T_base_optical"], float)
ZW, ZH = 640, 360
fx = fy = 959.8 / 2
cx, cy = ZW / 2, ZH / 2
vv, uu = np.mgrid[0:ZH, 0:ZW]
D_cam = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu, float)], -1).reshape(-1, 3)
D_w = D_cam @ T_bz[:3, :3].T
O_w = T_bz[:3, 3]
rng = np.random.default_rng(0)


def fk(qq):
    pin.framesForwardKinematics(model, data, qq)
    return data.oMf[fid].copy()


def box_gap(pc):
    """distance from the pusher sphere surface to the box (3D, box as a cuboid on the table) [m]"""
    c, s_ = np.cos(box[2]), np.sin(box[2])
    d = np.array([[c, s_], [-s_, c]]) @ (pc[:2] - box[:2])
    dz = pc[2] - (a.table_z + H / 2)
    e = np.maximum(np.abs(np.r_[d, dz]) - np.r_[hb, H / 2], 0.0)
    return float(np.linalg.norm(e)) - R_PUSH


def ray_cyl(p0, ax, r, s0, s1):
    """ray parameter (= depth) of each ZED pixel ray hitting the cylinder p0 + s ax, s in [s0, s1], radius r (inf: miss)"""
    w = O_w - p0
    dp = D_w - np.outer(D_w @ ax, ax)
    wp = w - (w @ ax) * ax
    A, B, C = np.einsum("ij,ij->i", dp, dp), 2 * dp @ wp, wp @ wp - r * r
    disc = B * B - 4 * A * C
    with np.errstate(invalid="ignore", divide="ignore"):
        t = (-B - np.sqrt(disc)) / (2 * A)
        s_ = w @ ax + t * (D_w @ ax)
    return np.where((disc >= 0) & (t > 0) & (s_ >= s0) & (s_ <= s1), t, np.inf)


def render(hide_box=False, hand=None):
    with np.errstate(divide="ignore", invalid="ignore"):
        t_tab = (a.table_z - O_w[2]) / D_w[:, 2]
        t_tab[t_tab <= 0] = np.inf
        c, s_ = np.cos(box[2]), np.sin(box[2])
        Rb = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
        ctr = np.array([box[0], box[1], a.table_z + H / 2])
        ob = Rb.T @ (O_w - ctr)
        db = D_w @ Rb
        h3 = np.array([hb[0], hb[1], H / 2])
        t1, t2 = (-h3 - ob) / db, (h3 - ob) / db
        tmin = np.nanmax(np.minimum(t1, t2), 1)
        tmax = np.nanmin(np.maximum(t1, t2), 1)
        t_box = np.where((tmax >= tmin) & (tmax > 0), np.maximum(tmin, 0), np.inf)
    t = t_tab if hide_box else np.minimum(t_tab, t_box)
    if hand is not None:                         # (fingertip centre, unit axis up the hand)
        t = np.minimum(t, np.minimum(ray_cyl(hand[0], hand[1], R_PUSH, 0.0, 0.10), ray_cyl(hand[0], hand[1], 0.05, 0.10, 0.25)))
    z = np.where(np.isfinite(t), t + rng.normal(0, a.noise, t.shape), 0.0)   # D_cam z = 1: ray parameter = depth
    return np.clip(z * 1000, 0, 65535).astype(np.uint16).reshape(ZH, ZW)


def push_box(pc):
    """quasi-static: resolve the pusher sphere's penetration into the box footprint (below the box top)."""
    if pc[2] - R_PUSH > a.table_z + H:
        return
    for _ in range(3):
        c, s_ = np.cos(box[2]), np.sin(box[2])
        R2 = np.array([[c, -s_], [s_, c]])
        d = R2.T @ (pc[:2] - box[:2])
        cp = np.clip(d, -hb, hb)
        if np.all(np.abs(d) < hb):          # centre inside: out through the nearest face
            i = int(np.argmin(hb - np.abs(d)))
            cp = d.copy()
            cp[i] = np.sign(d[i]) * hb[i]
            n = np.zeros(2)
            n[i] = np.sign(d[i])
            pen = R_PUSH + (hb[i] - abs(d[i]))
        else:
            dist = np.linalg.norm(d - cp)
            if dist >= R_PUSH:
                return
            n = (d - cp) / dist
            pen = R_PUSH - dist
        F = -n
        if a.mu_push > 0 and push_box.prev is not None:
            # friction: this step's pusher motion (box frame) = normal part (into the box) + tangential part; the contact
            # force tilts towards the tangential motion by min(mu, |tangential| / into) (sticking inside the cone,
            # sliding at its edge); only while pushing in
            dl = R2.T @ (pc[:2] - push_box.prev[:2])
            into = -float(dl @ n)
            tv = dl + into * n
            tn = float(np.linalg.norm(tv))
            if into > 1e-9 and tn > 1e-9:
                F = -n + min(a.mu_push, tn / into) * tv / tn
        m = cp[0] * F[1] - cp[1] * F[0]
        w = m / c2
        vc = F + w * np.array([-cp[1], cp[0]])      # contact point velocity per unit "twist"
        k = pen / max(float(vc @ -n), 1e-6)          # resolve the penetration along the normal
        box[:2] += R2 @ (k * F)
        box[2] += k * w


rclpy.init()
node = rclpy.create_node("fake_push_robot")
target = {"p": None, "R": None}
TIP_BIAS = np.array([float(v) for v in a.tip_bias.split(",")])


def on_cmd(m):
    o = m.pose.orientation
    target["p"] = np.array([m.pose.position.x, m.pose.position.y, m.pose.position.z])
    target["R"] = pin.Quaternion(o.w, o.x, o.y, o.z).toRotationMatrix()


node.create_subscription(MpcCommand, "/cartesian_impedance_controller/mpc_command", on_cmd, qos_profile_sensor_data)
pub_js = node.create_publisher(JointState, "/joint_states", 10)
pub_rs = node.create_publisher(FrankaRobotState, "/franka_robot_state_broadcaster/robot_state", 10)
qos_d = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
pub_d = node.create_publisher(Image, "/zed/depth/image_raw", qos_d)
pub_i = node.create_publisher(CameraInfo, "/zed/color/camera_info", 10)
ci = CameraInfo()
ci.width, ci.height, ci.distortion_model, ci.d = ZW, ZH, "plumb_bob", [0.0] * 5
ci.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
truth = open(a.truth, "w") if a.truth else None
pub_tr = None
if a.track:
    from nav_msgs.msg import Odometry
    pub_tr = node.create_publisher(Odometry, "/perception/tracks", 10)
    tn_pos, tn_yaw = (float(v) for v in a.track_noise.split(","))
t_track = 0.0
hist_tr = []
push_box.prev = None
print(f"fake_push_robot: box {box.round(3).tolist()} size {L}x{W}x{H}, table z {a.table_z}, joint offsets "
      f"{np.round(q_off * 1e3, 1).tolist()} mrad", flush=True)
t_next, t_zed, t_tr, n = time.monotonic(), 0.0, 0.0, 0
t_contact, blind_until, n_blind = None, 0.0, 0
side_prev = False
while rclpy.ok():
    for _ in range(20):
        rclpy.spin_once(node, timeout_sec=0.0)
    while time.monotonic() < t_next:
        rclpy.spin_once(node, timeout_sec=0.0005)
    t_next = max(t_next + 0.002, time.monotonic())
    if target["p"] is not None:   # the controller's model = nominal kinematics
        p_eq = target["p"] - np.r_[TIP_BIAS, 0.0]   # robot tip model: equilibrium short of the set-point + dead band
        for _ in range(3):
            M = fk(q)
            e_p = p_eq - M.translation
            n_p = float(np.linalg.norm(e_p))
            if a.tip_deadband > 0:
                e_p = e_p * max(0.0, 1.0 - a.tip_deadband / max(n_p, 1e-12))
            err = np.r_[e_p, pin.log3(target["R"] @ M.rotation.T)]
            pin.computeJointJacobians(model, data, q)
            J = pin.getFrameJacobian(model, data, fid, pin.LOCAL_WORLD_ALIGNED)
            Jp = J.T @ np.linalg.inv(J @ J.T + 1e-6 * np.eye(6))
            dq_ = Jp @ err + (np.eye(7) - Jp @ J) @ (0.05 * (Q0 - q))
            q = q + dq_ * min(1.0, 0.003 / max(np.abs(dq_).max(), 1e-9))   # <= 1.5 rad/s, direction kept
    Mt = fk(q + q_off)                              # the true arm
    pc = Mt.translation + Mt.rotation @ PUSH_OFF_V
    push_box(pc)
    push_box.prev = pc.copy()
    if a.blind_contact > 0 and n_blind < a.blind_max and time.monotonic() >= blind_until:
        if box_gap(pc) < 0.003:
            t_contact = t_contact or time.monotonic()
            if time.monotonic() - t_contact > 1.0:
                blind_until, t_contact, n_blind = time.monotonic() + a.blind_contact, None, n_blind + 1
                print(f"fake_push_robot: BLIND {n_blind}/{a.blind_max}: box hidden from the ZED for {a.blind_contact} s "
                      f"(pusher {np.round(pc, 3).tolist()})", flush=True)
        else:
            t_contact = None
    stamp = node.get_clock().now().to_msg()
    js = JointState()
    js.header.stamp, js.name, js.position = stamp, list(ARM), q.tolist()
    js.velocity, js.effort = [0.0] * 7, rng.normal(0, 0.01, 7).tolist()
    pub_js.publish(js)
    rs = FrankaRobotState()
    rs.header.stamp, rs.robot_mode = stamp, 2
    pub_rs.publish(rs)
    tn = time.monotonic()
    if tn >= t_zed:
        t_zed = tn + 1.0 / a.zed_rate
        img = Image()
        img.header.stamp, img.header.frame_id = stamp, "zed_left_optical"
        img.height, img.width, img.encoding, img.step = ZH, ZW, "16UC1", 2 * ZW
        side = False
        if a.blind_side > 0 and pc[2] < a.table_z + 0.15:
            to_cam = O_w[:2] - box[:2]
            side = (box_gap(np.r_[pc[:2], a.table_z + H / 2]) < a.blind_side and (pc[:2] - box[:2]) @ to_cam > 0)
            if side and not side_prev:
                print(f"fake_push_robot: BLIND-SIDE: pusher {np.round(pc, 3).tolist()} on the ZED side of the box", flush=True)
        side_prev = side
        img.data = render(hide_box=time.monotonic() < blind_until or side,
                          hand=(pc, -Mt.rotation[:, 2]) if a.occlude_hand else None).tobytes()
        ci.header = img.header
        pub_i.publish(ci)
        pub_d.publish(img)
    if pub_tr is not None:
        hist_tr.append((time.time(), box.copy()))           # (wall time, footprint pose) for --track-latency
        while hist_tr and hist_tr[0][0] < time.time() - a.track_latency - 0.5:
            hist_tr.pop(0)
    if pub_tr is not None and tn >= t_track:
        t_track = tn + 1.0 / a.track_rate
        t_cap = time.time() - a.track_latency
        b_cap = min(hist_tr, key=lambda h_: abs(h_[0] - t_cap))[1] if hist_tr else box
        com = b_cap[:2] + COM_OFF * np.array([np.cos(b_cap[2]), np.sin(b_cap[2])]) + rng.normal(0, tn_pos, 2)
        yw = b_cap[2] + np.radians(rng.normal(0, tn_yaw))
        od = Odometry()
        od.header.frame_id, od.child_frame_id = "base", "pin0"
        od.header.stamp.sec, od.header.stamp.nanosec = int(t_cap), int((t_cap % 1) * 1e9)
        od.pose.pose.position.x, od.pose.pose.position.y, od.pose.pose.position.z = float(com[0]), float(com[1]), a.table_z + H / 2
        od.pose.pose.orientation.z, od.pose.pose.orientation.w = float(np.sin(yw / 2)), float(np.cos(yw / 2))
        pub_tr.publish(od)
    if truth and tn >= t_tr:
        t_tr = tn + 0.1
        com = box[:2] + COM_OFF * np.array([np.cos(box[2]), np.sin(box[2])])
        truth.write(json.dumps(dict(t=time.time(), box=box.tolist(), com=com.tolist(), pusher=pc.tolist())) + "\n")
        truth.flush()
    n += 1
    if n % 5000 == 0:
        print(f"fake_push_robot: box {np.round(box, 4).tolist()}", flush=True)
