#!/usr/bin/env python3
# Real FR3, free space, no contact: known set-point trajectories streamed straight to the cartesian_impedance_controller
# (MpcCommand at --rate, no mpc_node), so every controller input is known. Two uses (next session, 2026-10-29 plan):
#   arm       data for the stage-B arm model (B2: Lambda(q) from pinocchio + known controller terms, friction / damping
#             fitted; src-f1): per axis x / y / z / rx / ry / rz a step out and back, then sines at several frequencies
#             (amplitude capped by --v-max / --w-max), each with a 0.5 s ramp in and out. Twist = the set-point
#             derivative (the controller damps twist - actual twist).
#   approach  false-trigger test of stage A's contact detection (peg_insert_demo.py --smooth-approach), mid-air: from
#             --z-top down to --depth below it with the same decelerating ramp (speed gap / 0.15 s, capped at --cap,
#             at least 2 mm/s), --reps times per cap. Detector as in the sim: tare = mean force over 0.25 s before the
#             descent, then 50 ms mean of (-F_ext) z minus the tare > 1 N = "contact". Evaluated offline for both the
#             controller observer and Franka's O_F_ext_hat_K (src-35: O_F_ext_hat_K reads ~1.7 N along v while moving).
#             The arm does not stop on a trigger (there is nothing to hit); triggers are counted.
#   touch     first real contact: a flat surface (book / box / table) 3-5 cm under the fingertips at home. Descend at
#             --touch-speed with the in-motion tare (--tare-after, default 10 mm) and the live detector (--threshold,
#             default 1.5 N); stop the set-point at the trigger (no contact within --touch-depth: back up, report).
#             Then set-point presses relative to the measured surface height: --press-forces N x K_z^-1 below it, 2 s
#             each with 0.3 s ramps, and back up. Integral off throughout (it would wind up against the surface).
#             Logged per hold: commanded K dz, -Fz of O_F_ext_hat_K and of the observer (minus the tare), first-touch
#             peak (50 ms mean, 0.5 s after the trigger). Any 50 ms -Fz above --force-abort: straight to the retract.
#   handeye   camera calibration data (stage A step 4a; wrist camera, checkerboard under home): glide through --he-poses
#             set-points around home (translations up to 6 cm, tilts up to 0.25 rad, rz 0.4 rad), at each: 1 s settle,
#             then the first --cam-topic frame received after it + q at that moment (arm static, so no time sync
#             needed). Saves <out>/handeye/img_NN.png, poses.json (q, base-T-EE of the --ee-profile frame, set-point),
#             camera_info.json. Calibrate offline with board_calib.py / kin_calib.py.
#             --cam-topic a,b (several cameras, e.g. both wrist Geminis): one image per camera per pose,
#             img_NN_<cam>.png + camera_info_<cam>.json (<cam> = first topic component), poses.json "cams" / "imgs".
#             --he-plan plan.json: absolute TCP set-points instead of the offsets about home (board_calib.py --plan;
#             boardcal preset); every set-point must lie within --box of home.
#   push      stage-2 pushing on the real arm (pusher_slider.PushingMpc): a red --cube-size cube on the table, gripper
#             closed (session script GRIPPER=1). Look: from home, red mask (compact blob) -> contour rays (factory
#             intrinsics, --handeye EE-T-cam, FK at the frame) cut with the plane table + cube size -> centre, yaw
#             (mod 90). Push: pre-contact --pre-contact behind the face (TCP --push-height above the table), creep in,
#             then the MPC along --push-dir for the remaining distance to the target (first look + --push-length). The
#             wrist camera cannot see the cube at push height, so the slider state in the push is kinematic: while
#             the flat finger face sticks, cube = finger face + a/2, yaw = the first look. Retreat, back home, look
#             again; another push for the rest if the error along the push is above --push-tol (--push-iters).
#             Safety: workspace box instead of --box, |F_ext| (50 ms, minus the tare at the start) > --force-abort.
#             --push-ctrl ci: CI-MPC instead (push_ci_mpc.PushCiMpc H 10 + plant observer from the measured TCP,
#             offline twin push_ci_offline.py ci_obs) in a solver process (push_ci_server.py, ~150-250 ms solves,
#             replans every 0.2 s); creeps until the model sees contact; set-point rate-limited to --ci-v-max, abort if it
#             leaves the push line by --ci-max-lat or a plan is 1 s old. Pin the solver off the sender's core
#             (--ci-cores): sharing a core cut the sender to 170 Hz in the fake-robot smoke test.
# Needs: franka_hardware + cartesian_impedance_controller active, arm at the libfranka home pose; session script
# mpc_free_space_session.sh armid | approach.
# Results: <out>/arm_id.json (segments with start/end times, approach trigger counts) and raw.npz:
#   cmd_*  every published command (monotonic time, pose xyz + quat wxyz, twist 6, K 6, D 6, integral flag)
#   rs_*   robot_state at its full rate: monotonic receive time, robot time, mode, q, dq, tau_J, tau_J_d, O_F_ext_hat_K
#   obs_*  the controller observer (~/external_wrench, base frame, Franka sign)
# (the session's background recorder writes robot_state.npz too; rs_robot_t aligns the two)
# Safety: as mpc_free_space_real.py: abort if the robot leaves Move mode, the state freezes for 0.3 s, the TCP is
# faster than --abort-speed or more than --abort-dev from the command, or leaves home by more than --box. Abort =
# stop publishing: after 50 ms the controller holds the pose it is at (mpc_timeout), so Ctrl-C is also safe.
import argparse
import gc
import json
import os
import signal
import sys
import time

import numpy as np
import pinocchio as pin
import rclpy
from ci_mpc_msgs.msg import MpcCommand
from franka_msgs.msg import FrankaRobotState
from geometry_msgs.msg import WrenchStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState

MODES = {0: "other", 1: "idle", 2: "move", 3: "guiding", 4: "reflex", 5: "user stopped", 6: "automatic error recovery"}
HERE = os.path.dirname(os.path.abspath(__file__))
AXES = {"x": 0, "y": 1, "z": 2, "rx": 3, "ry": 4, "rz": 5}

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("mode", choices=["arm", "approach", "touch", "handeye", "push"])
p.add_argument("--axes", default="x,y,z,rx,ry,rz", help="arm: axes to excite")
p.add_argument("--step", type=float, default=0.01, help="arm: translation step [m]")
p.add_argument("--rot-step", type=float, default=0.05, help="arm: rotation step [rad]")
p.add_argument("--freqs", default="0.3,0.7,1.5,3,5", help="arm: sine frequencies [Hz]")
p.add_argument("--cycles", type=float, default=4, help="arm: sine cycles per frequency (at least 3 s)")
p.add_argument("--chirp-axes", default="", help="arm: after the sines, a linear chirp on these axes (e.g. z: armid_1639's\n"
               "fit missed the z resonance at 3-5 Hz, arm_model_fit.py)")
p.add_argument("--chirp-band", default="2,6", help="arm: chirp f0,f1 [Hz]")
p.add_argument("--chirp-T", type=float, default=8.0, help="arm: chirp sweep time [s] (+ 0.5 s ramps)")
p.add_argument("--amp", type=float, default=0.02, help="arm: max translation amplitude [m]")
p.add_argument("--rot-amp", type=float, default=0.1, help="arm: max rotation amplitude [rad]")
p.add_argument("--v-max", type=float, default=0.08, help="arm: amplitude cap from the peak speed [m/s]")
p.add_argument("--w-max", type=float, default=0.4, help="arm: amplitude cap from the peak angular speed [rad/s]")
p.add_argument("--caps", default="0.02,0.01,0.005", help="approach: speed caps [m/s] (stage A uses 0.02)")
p.add_argument("--reps", type=int, default=5, help="approach: descents per cap")
p.add_argument("--depth", type=float, default=0.04, help="approach: descent [m]")
p.add_argument("--threshold", type=float, default=1.0, help="approach: detector threshold [N] (stage A: 1 N)")
p.add_argument("--tare-after", type=float, default=0.0,
               help="approach: tare in motion (50 ms mean) once the set-point has descended this far [m], and run the\n"
                    "detector live: a trigger stops the descent there (0 = tare before the descent, offline only)")
p.add_argument("--touch-speed", type=float, default=0.01, help="touch: descent speed [m/s]")
p.add_argument("--touch-depth", type=float, default=0.06, help="touch: give up below this descent [m]")
p.add_argument("--press-forces", default="0,1,2,3,0", help="touch: set-point presses [N] (K_z dz)")
p.add_argument("--force-abort", type=float, default=8.0, help="touch: retract above this 50 ms -Fz [N]")
p.add_argument("--cam-topic", default="/camera/color",
               help="handeye: <topic>/image_raw + <topic>/camera_info; comma-separated for several cameras (push: first)")
p.add_argument("--he-plan", default="",
               help="handeye: JSON with absolute set-points {poses: [{p, R}]} (board_calib.py), or auto[:N]: find the "
                    "board with the wrist cameras, plan N poses per camera over it (board_calib.plan), IK-check, run")
p.add_argument("--he-handeye", default="", help="handeye auto: saved EE-T-cam per serial (wrist_gemini_handeye.yaml): "
               "board found from one view, no rotation-finding moves")
p.add_argument("--he-serials", default="", help="handeye auto: file '<topic cam> <serial>' per line (session script)")
p.add_argument("--he-poses", type=int, default=0, help="handeye: use only the first N poses (0 = all)")
p.add_argument("--handeye", default=os.path.expanduser("~/ci_mpc_runs/real/mpc_free/handeye_1737/handeye/handeye.json"))
p.add_argument("--cube-size", type=float, default=0.05, help="push: cube edge [m]")
p.add_argument("--table-z", type=float, default=0.012, help="push: table height in base [m] (2026-10-29 depth + board)")
p.add_argument("--push-dir", default="0,1", help="push: direction (base xy)")
p.add_argument("--push-length", type=float, default=0.10, help="push: [m]")
p.add_argument("--push-speed", type=float, default=0.02, help="push: reference speed [m/s]")
p.add_argument("--push-height", type=float, default=0.013, help="push: TCP (fingertip end) above the table [m]")
p.add_argument("--pusher-half", type=float, default=0.010, help="push: TCP to the closed fingers' outer face [m]")
p.add_argument("--pre-contact", type=float, default=0.02, help="push: start this far behind the face [m]")
p.add_argument("--push-tol", type=float, default=0.003, help="push: push again if the error along the push is larger")
p.add_argument("--push-iters", type=int, default=2, help="push: max pushes")
p.add_argument("--push-ctrl", default="stage2", choices=["stage2", "ci"],
               help="push: stage2 = pusher_slider.PushingMpc on the kinematic state (push_1815); ci = push_ci_mpc.PushCiMpc\n"
                    "+ plant observer in its own process (push_ci_server.py; offline ci_obs, H 10)")
p.add_argument("--ci-H", type=int, default=10, help="push ci: MPC horizon (0.1 s steps)")
p.add_argument("--ci-max-lat", type=float, default=0.015, help="push ci: abort if the set-point leaves the push line by more [m]")
p.add_argument("--ci-cores", default="", help="push ci: pin the solver process to these cores (e.g. 3; keep it off the\n"
               "sender's core: sharing cut the sender to 170 Hz in the smoke test)")
p.add_argument("--ci-v-max", type=float, default=0.05, help="push ci: set-point speed limit [m/s] (no jumps at replans)")
p.add_argument("--integral", type=int, default=-1, help="integral_enabled (default: 0 for arm, 1 for approach)")
p.add_argument("--rate", type=float, default=500.0, help="command rate [Hz]")
p.add_argument("--abort-speed", type=float, default=0.2, help="[m/s]")
p.add_argument("--abort-dev", type=float, default=0.02, help="[m] TCP from the command")
p.add_argument("--box", type=float, default=0.08, help="[m] abort if the TCP is this far from home")
p.add_argument("--ee-profile", default=os.path.join(HERE, "desk_ee_hand_camera_mount_v0.1.endeffector-profile.json"))
p.add_argument("--mpc-config", default="", help="K / D from this mpc_node file (default: ci_mpc_planner mpc_real.yaml)")
p.add_argument("--urdf", default="/home/njohnson/ci_mpc_assets/fr3.urdf")
p.add_argument("--out", required=True)
args = p.parse_args()
integral = (args.mode == "approach") if args.integral < 0 else bool(args.integral)
if args.mode == "touch" and args.tare_after <= 0:
    args.tare_after = 0.01
if args.mode == "touch" and "--threshold" not in sys.argv:
    args.threshold = 1.5

# K / D: the same as the MPC sends on the robot (mpc_real.yaml)
from ament_index_python.packages import get_package_share_directory  # noqa: E402

cfg = args.mpc_config or os.path.join(get_package_share_directory("ci_mpc_planner"), "config", "mpc_real.yaml")
K = D = None
for line in open(cfg):
    s = line.strip()
    if s.startswith("stiffness:"):
        K = json.loads(s.split(":", 1)[1].split("#")[0])
    elif s.startswith("damping:"):
        D = json.loads(s.split(":", 1)[1].split("#")[0])
if K is None or D is None:
    sys.exit(f"stiffness / damping not found in {cfg}")

sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
from ci_mpc_planner.ee_model import ARM_JOINTS as ARM, EeModel  # noqa: E402

ee = EeModel(args.urdf, ee_profile=args.ee_profile)
Q_HOME = np.array([0.0, -np.pi / 4, 0.0, -3 * np.pi / 4, 0.0, np.pi / 2, np.pi / 4])


def fk(q):
    p_, R, _, _ = ee.update(q, np.zeros(7))
    return p_, R


P_HOME, R_HOME = fk(Q_HOME)

rclpy.init()
node = Node("arm_id_real")
state = {"q": None, "mode": None}
rs, obs, sent = [], [], []
seg = []  # (name, t0, t1, extra)


def on_js(m):
    if all(n in m.name for n in ARM):
        state["q"] = np.array([m.position[m.name.index(n)] for n in ARM])
        state["js_t"] = time.monotonic()


def on_rs(m):
    t = time.monotonic()
    js, jd, w = m.measured_joint_state, m.desired_joint_state, m.o_f_ext_hat_k.wrench
    if len(js.position) != 7 or len(js.effort) != 7 or len(jd.effort) != 7:
        return
    tau = tuple(js.effort)
    if tau != state.get("tau"):  # never bit-identical while running; frozen after a reflex
        state["tau"], state["tau_t"] = tau, t
    state["mode"] = m.robot_mode
    rs.append([t, m.time, m.robot_mode, *js.position, *js.velocity, *js.effort, *jd.effort,
               w.force.x, w.force.y, w.force.z, w.torque.x, w.torque.y, w.torque.z])


def on_obs(m):
    w = m.wrench
    obs.append([time.monotonic(), w.force.x, w.force.y, w.force.z, w.torque.x, w.torque.y, w.torque.z])


node.create_subscription(JointState, "/joint_states", on_js, qos_profile_sensor_data)
node.create_subscription(FrankaRobotState, "/franka_robot_state_broadcaster/robot_state", on_rs, 100)
node.create_subscription(WrenchStamped, "/cartesian_impedance_controller/external_wrench", on_obs, 100)
CAM_TOPICS = [t for t in args.cam_topic.split(",") if t]
MULTI = len(CAM_TOPICS) > 1
cams = {(t.strip("/").split("/")[0] if MULTI else "camera"): {"msg": None, "t": None, "info": None}
        for t in CAM_TOPICS}
cam = cams[next(iter(cams))]  # the first camera (push mode, single-camera handeye)
cam["shots"] = []  # (messages {cam: Image}, q, base-T-EE, set-point) per pose
if args.mode in ("handeye", "push"):
    from sensor_msgs.msg import CameraInfo, Image

    def subscribe(topic, c):
        def on_img(m):  # keep the message; decoding / PNG writing waits for finish() (the 500 Hz sender must not stall)
            c["msg"], c["t"] = m, time.monotonic()

        def on_info(m):
            if c["info"] is None:
                c["info"] = {"width": m.width, "height": m.height, "K": list(m.k), "D": list(m.d),
                             "distortion_model": m.distortion_model, "frame_id": m.header.frame_id}
        node.create_subscription(Image, topic + "/image_raw", on_img, qos_profile_sensor_data)
        node.create_subscription(CameraInfo, topic + "/camera_info", on_info, qos_profile_sensor_data)
    for topic, c in zip(CAM_TOPICS, cams.values()):
        subscribe(topic, c)
pub = node.create_publisher(MpcCommand, "/cartesian_impedance_controller/mpc_command", qos_profile_sensor_data)
out = {"mode": args.mode, "args": vars(args), "K": K, "D": D, "integral_enabled": integral, "config": cfg,
       "segments": []}
flags = {"sigint": False, "done": False}
signal.signal(signal.SIGINT, lambda *_: flags.__setitem__("sigint", True))


def finish(code):
    flags["done"] = True  # stop publishing: the controller holds the current pose after mpc_timeout
    if ci_srv.get("proc") is not None:
        ci_srv["proc"].kill()
    os.makedirs(args.out, exist_ok=True)
    out["segments"] = [{"name": n, "t0": t0, "t1": t1, **x} for n, t0, t1, x in seg]
    a = np.array(sent) if sent else np.zeros((0, 21))
    r = np.array(rs) if rs else np.zeros((0, 37))
    o = np.array(obs) if obs else np.zeros((0, 7))
    np.savez_compressed(os.path.join(args.out, "raw.npz"),
                        cmd_t=a[:, 0], cmd_pose=a[:, 1:8], cmd_twist=a[:, 8:14], cmd_K=np.array(K),
                        cmd_D=np.array(D), cmd_integral=integral,
                        rs_t=r[:, 0], rs_robot_t=r[:, 1], rs_mode=r[:, 2], rs_q=r[:, 3:10], rs_dq=r[:, 10:17],
                        rs_tau_J=r[:, 17:24], rs_tau_J_d=r[:, 24:31], rs_O_F_ext=r[:, 31:37],
                        obs_t=o[:, 0], obs_F=o[:, 1:7])
    if cam["shots"]:
        save_shots(os.path.join(args.out, "handeye"))
    json.dump(out, open(os.path.join(args.out, "arm_id.json"), "w"), indent=1)
    print(f"results: {args.out} ({len(a)} commands, {len(r)} robot states, {len(o)} observer samples)", flush=True)
    node.destroy_node()
    rclpy.try_shutdown()
    sys.exit(code)


def save_shots(d):
    import cv2
    os.makedirs(d, exist_ok=True)
    conv = {"rgb8": cv2.COLOR_RGB2BGR, "yuv422_yuy2": cv2.COLOR_YUV2BGR_YUY2, "yuv422": cv2.COLOR_YUV2BGR_UYVY}
    poses = []
    for i, (msgs, q, T, d6) in enumerate(cam["shots"]):
        files, stamps = {}, {}
        for name, m in msgs.items():
            ch = 1 if m.encoding in ("mono8", "8UC1") else (2 if m.encoding.startswith("yuv422") else 3)
            img = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :m.width * ch]
            img = img.reshape(m.height, m.width, ch) if ch > 1 else img
            if m.encoding in conv:
                img = cv2.cvtColor(img, conv[m.encoding])
            files[name] = f"img_{i:02d}_{name}.png" if MULTI else f"img_{i:02d}.png"
            stamps[name] = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
            cv2.imwrite(os.path.join(d, files[name]), img)
        pose = {"q": q.tolist(), "T_base_ee": T.tolist(), "setpoint_d6": list(d6)}
        if MULTI:
            pose.update(imgs=files, stamps=stamps)
        else:
            m = msgs["camera"]
            pose.update(img=files["camera"], stamp=stamps["camera"], encoding=m.encoding)
        poses.append(pose)
    meta = {"ee_profile": args.ee_profile, "poses": poses}
    if MULTI:
        meta["cams"] = list(cams)
        meta["cam_topics"] = CAM_TOPICS
    json.dump(meta, open(os.path.join(d, "poses.json"), "w"), indent=1)
    for name, c in cams.items():
        json.dump(c["info"], open(os.path.join(d, f"camera_info_{name}.json" if MULTI else "camera_info.json"), "w"),
                  indent=1)
    print(f"handeye: {len(poses)} images -> {d}", flush=True)


def abort(msg):
    print("ABORT: " + msg, flush=True)
    out["abort"] = msg
    finish(2)


def publish(pos, R, v, w):
    m = MpcCommand()
    m.header.stamp = node.get_clock().now().to_msg()
    m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, pos)
    qt = pin.Quaternion(R)
    m.pose.orientation.w, m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z = qt.w, qt.x, qt.y, qt.z
    m.twist.linear.x, m.twist.linear.y, m.twist.linear.z = map(float, v)
    m.twist.angular.x, m.twist.angular.y, m.twist.angular.z = map(float, w)
    m.stiffness = [float(k) for k in K]
    m.damping = [float(d) for d in D]
    m.integral_enabled = integral
    pub.publish(m)
    sent.append([time.monotonic(), *pos, qt.w, qt.x, qt.y, qt.z, *v, *w])


watch = {"prev": None}
guard = {"tare": None}  # push: O_F_ext force at the start (50 ms mean)
ci_srv = {}  # push ci: solver process, latest plan (reader thread)


def check(x_cmd):
    now = time.monotonic()
    if flags["sigint"]:
        abort("stopped by Ctrl-C")
    if now - state.get("tau_t", now) > 0.3 or now - state.get("js_t", now) > 0.3:
        abort("robot state frozen / no /joint_states for 0.3 s: the robot stopped (reflex? see launch.log)")
    if state["mode"] not in (None, 2):
        abort(f"robot left Move mode: {MODES.get(state['mode'], state['mode'])} (see launch.log)")
    x = fk(state["q"])[0]
    if args.mode == "push":
        lo, hi = np.array([0.25, -0.15, args.table_z + 0.006]), np.array([0.62, 0.30, 0.60])
        if (x < lo).any() or (x > hi).any():
            abort(f"TCP {np.round(x, 3).tolist()} outside the push workspace {lo.round(3).tolist()} - {hi.tolist()}")
        if guard["tare"] is not None:
            f = [row[31:34] for row in rs[-80:] if row[0] > now - 0.05]
            if f and np.linalg.norm(np.mean(f, 0) - guard["tare"]) > args.force_abort:
                abort(f"|F_ext| {np.linalg.norm(np.mean(f, 0) - guard['tare']):.1f} N > {args.force_abort} N")
    elif np.linalg.norm(x - P_HOME) > args.box:
        abort(f"TCP {np.round(x, 3).tolist()} is > {args.box * 1000:.0f} mm from home")
    if np.linalg.norm(x - x_cmd) > args.abort_dev:
        abort(f"TCP {np.linalg.norm(x - x_cmd) * 1000:.1f} mm from the command")
    if watch["prev"] is None or now - watch["prev"][0] >= 0.05:  # speed over >= 50 ms (joint_states jitter)
        if watch["prev"] is not None:
            v = float(np.linalg.norm(x - watch["prev"][1]) / (now - watch["prev"][0]))
            if v > args.abort_speed:
                abort(f"TCP speed {v:.3f} m/s")
        watch["prev"] = (now, x)


def run(name, T, f, until=None, **extra):
    """Stream f(t) -> (pos, R, v, w) for T seconds at --rate (or until until() is true); record the segment."""
    dt = 1.0 / args.rate
    t0 = time.monotonic()
    t_next = t0
    while True:
        now = time.monotonic()
        t = now - t0
        if t > T or (until is not None and until()):
            break
        if now >= t_next:
            pos, R, v, w = f(min(t, T))
            publish(pos, R, v, w)
            t_next += dt
            check(pos)
        rclpy.spin_once(node, timeout_sec=max(0.0, min(0.001, t_next - time.monotonic())))
    seg.append((name, t0, time.monotonic(), extra))


def offset(d6):
    """Set-point = home displaced by d6 (translation [m], rotation vector [rad] in the world frame)."""
    return P_HOME + d6[:3], pin.exp3(np.asarray(d6[3:], dtype=float)) @ R_HOME


def hold(T, name="hold", pos=None):
    pos = P_HOME if pos is None else pos
    run(name, T, lambda t: (pos, R_HOME, np.zeros(3), np.zeros(3)))


def smooth_step(name, ax, size, T=2.5, t_rise=0.0):
    # a step in the set-point (t_rise 0) excites the arm the most; the twist feed-forward is zero for a step
    def f(t):
        d = np.zeros(6)
        d[ax] = size
        pos, R = offset(d)
        return pos, R, np.zeros(3), np.zeros(3)
    run(name, T, f, axis=ax, size=size)


def sine(name, ax, amp, freq):
    T_sin = max(args.cycles / freq, 3.0)
    T = T_sin + 1.0  # 0.5 s ramp in + out (envelope), so the set-point and its rate start and end at zero

    def f(t):
        env, denv = 1.0, 0.0
        if t < 0.5:
            env, denv = 0.5 - 0.5 * np.cos(np.pi * t / 0.5), 0.5 * np.pi / 0.5 * np.sin(np.pi * t / 0.5)
        elif t > T - 0.5:
            s = T - t
            env, denv = 0.5 - 0.5 * np.cos(np.pi * s / 0.5), -0.5 * np.pi / 0.5 * np.sin(np.pi * s / 0.5)
        ph = 2 * np.pi * freq * t
        d = np.zeros(6)
        dd = np.zeros(6)
        d[ax] = amp * env * np.sin(ph)
        dd[ax] = amp * (denv * np.sin(ph) + env * 2 * np.pi * freq * np.cos(ph))
        pos, R = offset(d)
        return pos, R, dd[:3], dd[3:]
    run(name, T, f, axis=ax, amp=amp, freq=freq)


def chirp(name, ax, amp, f0, f1, T_sw):
    # linear sweep f0 -> f1 over T_sw, inside the same 0.5 s envelope as sine(); phase 2 pi (f0 s + (f1 - f0) s^2 / 2 T_sw)
    T = T_sw + 1.0

    def f(t):
        env, denv = 1.0, 0.0
        if t < 0.5:
            env, denv = 0.5 - 0.5 * np.cos(np.pi * t / 0.5), 0.5 * np.pi / 0.5 * np.sin(np.pi * t / 0.5)
        elif t > T - 0.5:
            s_ = T - t
            env, denv = 0.5 - 0.5 * np.cos(np.pi * s_ / 0.5), -0.5 * np.pi / 0.5 * np.sin(np.pi * s_ / 0.5)
        s = t - 0.5  # sweep time: f0 during the ramp in, f1 during the ramp out
        if s < 0:
            fi, cyc = f0, f0 * s
        elif s <= T_sw:
            fi, cyc = f0 + (f1 - f0) * s / T_sw, f0 * s + 0.5 * (f1 - f0) * s * s / T_sw
        else:
            fi, cyc = f1, 0.5 * (f0 + f1) * T_sw + f1 * (s - T_sw)
        ph = 2 * np.pi * cyc
        d = np.zeros(6)
        dd = np.zeros(6)
        d[ax] = amp * env * np.sin(ph)
        dd[ax] = amp * (denv * np.sin(ph) + env * 2 * np.pi * fi * np.cos(ph))
        pos, R = offset(d)
        return pos, R, dd[:3], dd[3:]
    run(name, T, f, axis=ax, amp=amp, f0=f0, f1=f1, T_sweep=T_sw)


if args.mode == "push":  # imported before streaming (110 ms import gap after hold_start in the smoke test)
    import cv2
    from ci_mpc_planner.pusher_slider import PusherSlider, PushingMpc, PushingMpcConfig, SliderParams, line_reference
    if args.push_ctrl == "ci":
        import subprocess
        import threading
        from ci_mpc_planner.push_ci_mpc import PushPlant, PushPlantParams
        from ci_mpc_planner.push_ci_server import recv_msg, send_msg
        # planner model as in the offline eval (scripts/queue_push_ci.sh BASE): eps 0.5 mm, skin 0.75 mm
        ci_srv["plant_kw"] = dict(a=args.cube_size, pusher_half=(args.pusher_half, args.pusher_half), eps=5e-4, skin=7.5e-4)
        ci_cores = {int(c) for c in args.ci_cores.split(",")} if args.ci_cores else None
        ci_srv["proc"] = subprocess.Popen([sys.executable, "-m", "ci_mpc_planner.push_ci_server"], stdin=subprocess.PIPE,
                                          preexec_fn=(lambda: os.sched_setaffinity(0, ci_cores)) if ci_cores else None,
                                          stdout=subprocess.PIPE,
                                          # one BLAS thread: a multi-threaded solve starved the 500 Hz sender (smoke test,
                                          # 80-100 ms command gaps)
                                          env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "OMP_NUM_THREADS": "1",
                                               "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
        ci_srv["plan"] = None
        send_msg(ci_srv["proc"].stdin.fileno(), ("init", ci_srv["plant_kw"],
                                                 dict(H=args.ci_H, push_dir=tuple(float(v) for v in args.push_dir.split(",")))))
        if recv_msg(ci_srv["proc"].stdout.fileno(), timeout=20.0) != ("ready",):
            print("push ci: solver process did not start")
            ci_srv["proc"].kill()
            sys.exit(1)

        def ci_reader():
            fd = ci_srv["proc"].stdout.fileno()
            try:
                while True:
                    ci_srv["plan"] = recv_msg(fd)
            except EOFError:
                ci_srv["dead"] = True
        threading.Thread(target=ci_reader, daemon=True).start()

# --- start
# no cyclic garbage here; the collector's full passes over the growing logs stalled the sender 23 -> 151 ms every ~37 s
# (armid_1639, 2026-10-29), and the controller holds after 50 ms without a command
gc.disable()
t_end = time.monotonic() + 10
while (state["q"] is None or state["mode"] is None) and time.monotonic() < t_end:
    rclpy.spin_once(node, timeout_sec=0.05)
if state["q"] is None or state["mode"] is None:
    print("no /joint_states or robot_state (is franka_hardware running, ROS_DOMAIN_ID?)")
    finish(1)
x0, R0 = fk(state["q"])
far, rot = np.linalg.norm(x0 - P_HOME), np.linalg.norm(pin.log3(R_HOME @ R0.T))
print(f"start TCP {np.round(x0, 4).tolist()}, {far * 1000:.1f} mm / {rot * 1000:.1f} mrad from home; K {K}; D {D}; "
      f"integral {integral}", flush=True)
if far > 0.01 or rot > 0.05:
    print("start is not at home: run it from the session script (move_to_start home first)")
    finish(1)
# glide the set-point from the measured pose to the exact home pose (move_to_start ends within ~1 mm), 2 s
dp, drot = P_HOME - x0, pin.log3(R_HOME @ R0.T)


def glide(t):
    s = min(t / 2.0, 1.0)
    a = 0.5 - 0.5 * np.cos(np.pi * s)
    da = 0.5 * np.pi / 2.0 * np.sin(np.pi * s) if s < 1 else 0.0
    return x0 + a * dp, pin.exp3(a * drot) @ R0, da * dp, da * drot


# frame check: the first commands are the measured pose; if the controller's EE frame differs the arm jumps
run("frame_check", 0.5, lambda t: (x0, R0, np.zeros(3), np.zeros(3)))
moved = np.linalg.norm(fk(state["q"])[0] - x0)
if moved > 0.002:
    abort(f"the arm moved {moved * 1000:.1f} mm on the first commands: EE frame mismatch (--ee-profile / Desk profile?)")
run("glide_home", 2.5, glide)
hold(3.0, "hold_start")

if args.mode == "arm":
    freqs = [float(v) for v in args.freqs.split(",")]
    for name in args.axes.split(","):
        ax = AXES[name]
        rotational = ax >= 3
        st, amp_max, vel_max = ((args.rot_step, args.rot_amp, args.w_max) if rotational
                                else (args.step, args.amp, args.v_max))
        print(f"{name}: steps +-{st}, sines {freqs} Hz", flush=True)
        for sgn in (1, -1):
            smooth_step(f"{name}_step{'+' if sgn > 0 else '-'}", ax, sgn * st)
            smooth_step(f"{name}_step{'+' if sgn > 0 else '-'}_back", ax, 0.0)
        for fr in freqs:
            amp = min(amp_max, vel_max / (2 * np.pi * fr))
            sine(f"{name}_sin{fr:g}", ax, amp, fr)
            hold(1.0, f"{name}_sin{fr:g}_settle")
    if args.chirp_axes:
        f0, f1 = (float(v) for v in args.chirp_band.split(","))
        for name in args.chirp_axes.split(","):
            ax = AXES[name]
            amp_max, vel_max = (args.rot_amp, args.w_max) if ax >= 3 else (args.amp, args.v_max)
            amp = min(amp_max, vel_max / (2 * np.pi * f1))
            print(f"{name}: chirp {f0:g}-{f1:g} Hz over {args.chirp_T:g} s, amplitude {amp:.4g}", flush=True)
            chirp(f"{name}_chirp{f0:g}-{f1:g}", ax, amp, f0, f1, args.chirp_T)
            hold(1.0, f"{name}_chirp_settle")
    print("RESULT DONE", flush=True)
    finish(0)

if args.mode == "push":
    T_ec = np.array(json.load(open(args.handeye))["T_ee_cam"])
    a = args.cube_size
    d_push = np.array([float(v) for v in args.push_dir.split(",")])
    d_push /= np.linalg.norm(d_push)
    z_push = args.table_z + args.push_height
    out["push"] = []

    def look(tag):
        """cube [x, y, yaw] from the next camera frame (arm static at home)."""
        hold(1.0, f"look_settle_{tag}")
        t_req = time.monotonic()
        run(f"look_{tag}", 2.0, lambda t: (P_HOME, R_HOME, np.zeros(3), np.zeros(3)),
            until=lambda: cam["t"] is not None and cam["t"] > t_req + 0.1)
        m, q = cam["msg"], state["q"].copy()
        if m is None or cam["t"] <= t_req + 0.1 or cam["info"] is None:
            abort("no camera frame / camera_info")
        img = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :m.width * 3]
        img = cv2.cvtColor(img.reshape(m.height, m.width, 3), cv2.COLOR_RGB2BGR)
        os.makedirs(args.out, exist_ok=True)
        cv2.imwrite(os.path.join(args.out, f"look_{tag}.png"), img)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = (((hsv[..., 0] < 8) | (hsv[..., 0] > 170)) & (hsv[..., 1] > 120) & (hsv[..., 2] > 60)).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
        best = None
        for i in range(1, n):  # compact square blob (the red ring at the table edge is long and hollow)
            if st[i, 4] < 300:
                continue
            cnt = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0]
            (_, _), (w, h), _ = cv2.minAreaRect(cnt)
            if st[i, 4] / (w * h) > 0.8 and min(w, h) / max(w, h) > 0.7 and (best is None or st[i, 4] > best[0]):
                best = (st[i, 4], cnt.reshape(-1, 2))
        if best is None:
            abort(f"look {tag}: no red cube in the image")
        pe, Re = fk(q)
        T_bc = np.eye(4)
        T_bc[:3, :3], T_bc[:3, 3] = Re, pe
        T_bc = T_bc @ T_ec
        K_ = np.array(cam["info"]["K"]).reshape(3, 3)
        ray = cv2.undistortPoints(best[1].astype(np.float64)[:, None], K_, np.array(cam["info"]["D"])).reshape(-1, 2)
        ray = (T_bc[:3, :3] @ np.c_[ray, np.ones(len(ray))].T).T
        z_top = args.table_z + a
        pts = T_bc[:3, 3] + ray * ((z_top - T_bc[2, 3]) / ray[:, 2])[:, None]  # top-face outline on its plane
        (cx, cy), (w, h), ang = cv2.minAreaRect(pts[:, :2].astype(np.float32))
        yaw = np.radians(ang)
        yaw = yaw - np.round(yaw / (np.pi / 2)) * np.pi / 2  # mod 90 deg, in [-45, 45)
        # side faces on the camera side widen the outline toward the camera (push_1805: 57.7 x 52 mm, centre 4 mm
        # off): the edges away from the camera are top-face edges -> centre = far edge - a/2 per box axis
        Rb = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        Lb = (pts[:, :2] - [cx, cy]) @ Rb
        cam_b = (T_bc[:2, 3] - [cx, cy]) @ Rb
        cL = np.array([Lb[:, j].max() - a / 2 if cam_b[j] < 0 else Lb[:, j].min() + a / 2 for j in range(2)])
        cx, cy = np.array([cx, cy]) + Rb @ cL
        print(f"look {tag}: cube centre ({cx:.4f}, {cy:.4f}), yaw {np.degrees(yaw):.1f} deg, top face "
              f"{w * 1000:.1f} x {h * 1000:.1f} mm ({best[0]} px)", flush=True)
        return np.array([cx, cy, yaw])

    def goto(name, p_to, speed=0.05):
        p_from = fk(state["q"])[0] if not sent else np.array(sent[-1][1:4])
        dp_ = p_to - p_from
        T = max(1.0, 1.875 * np.linalg.norm(dp_) / speed)  # min-jerk peak speed = speed

        def f(t):
            s_ = min(t / T, 1.0)
            h_ = 10 * s_ ** 3 - 15 * s_ ** 4 + 6 * s_ ** 5
            dh = (30 * s_ ** 2 - 60 * s_ ** 3 + 30 * s_ ** 4) / T if s_ < 1 else 0.0
            return p_from + h_ * dp_, R_HOME, dh * dp_, np.zeros(3)
        run(name, T + 0.3, f)

    def push_once(k, s0, length):
        """one push of `length` along d_push from the measured cube pose s0 (heading = d_push, line contact)."""
        heading = np.arctan2(d_push[1], d_push[0])
        # push along d itself, not along the face normal: the flat finger face (hand yaw fixed) turns a yawed cube flush
        # and pushes it along d (along the face normal, a 4 deg cube would end ~7 mm off the line over 10 cm)
        th = heading
        n_ = d_push.copy()
        off = a / 2 + args.pusher_half  # cube centre to TCP along n_ while in contact
        pre = s0[:2] - n_ * (off + args.pre_contact)
        goto(f"p{k}_above", np.array([*pre, z_push + 0.08]))
        goto(f"p{k}_down", np.array([*pre, z_push]), speed=0.03)
        hold(0.5, f"p{k}_settle", pos=np.array([*pre, z_push]))
        f0 = [row[31:34] for row in rs[-80:] if row[0] > time.monotonic() - 0.05]
        guard["tare"] = np.mean(f0, 0)
        # MPC: sticking line contact at p_y 0; slider state from the TCP while in contact. The flat finger face keeps
        # the cube's yaw (line contact), and the kinematic state cannot see a rotation, so v_t is pinned to ~0 and the
        # pusher keeps the first-look yaw: the MPC sets the push speed along the path (smoke test with the point-contact
        # v_t free: the predicted rotation fed back as 14 mm lateral drift).
        if args.push_ctrl == "ci":
            return push_ci(k, s0, length, pre, n_, off, heading)
        sp = SliderParams(a=a, c=0.56 * a, mu_p=0.3, f_max=0.5)  # c / a as fitted in Isaac (0.045 / 0.08)
        slider = PusherSlider(sp)
        cfg = PushingMpcConfig(v_n_max=0.04, v_t_max=1e-4, horizon=30)  # 30: 20-28 ms solves at 50
        mpc = PushingMpc(slider, cfg)
        s_start = np.array([*s0[:2], th])
        t_contact = args.pre_contact / args.push_speed  # creep at the push speed until the face is reached
        T_total = t_contact + length / args.push_speed + 1.0
        plan = {"t0": None, "U": None, "S": None, "t_solve": -1.0}
        log = []

        def f(t):
            if t < t_contact:  # free motion up to the face
                return np.array([*(pre + n_ * args.push_speed * t), z_push]), R_HOME, np.r_[n_ * args.push_speed, 0], np.zeros(3)
            tp = t - t_contact
            if tp - plan["t_solve"] >= 0.05:  # 20 Hz MPC
                tcp = fk(state["q"])[0][:2]
                # kinematic: cube = finger face + a/2 (sticking), progress along the push only; the lateral stays on
                # the reference line (push_1805: the measured lateral lag fed back, TCP drifted 7.3 mm, cube 4.8 mm)
                prog = (tcp + n_ * off - s_start[:2]) @ n_
                s_m = np.array([*(s_start[:2] + n_ * prog), th])
                s_ref, ds_ref = line_reference(s_start, n_, args.push_speed, length, tp, cfg.horizon, cfg.dt)
                u_ref = np.array([slider.nominal_input(s_ref[i], ds_ref[i], 0.0) for i in range(cfg.horizon)])
                U, S, status = mpc.solve(s_m, 0.0, s_ref, u_ref)
                if U is not None:
                    plan.update(t0=tp, U=U, S=S)
                plan["t_solve"] = tp
                log.append([tp, *s_m, *s_ref[0], *(U[0] if U is not None else [np.nan, np.nan])])
            if plan["U"] is None:
                return np.array([*(s_start[:2] - n_ * off), z_push]), R_HOME, np.zeros(3), np.zeros(3)
            tau = min(max(0.0, tp - plan["t0"]), cfg.dt * cfg.horizon - 1e-9)
            i = int(tau / cfg.dt)
            al = (tau - i * cfg.dt) / cfg.dt
            s_ = plan["S"][i] + al * (plan["S"][i + 1] - plan["S"][i])
            xy = s_[:2] - n_ * off
            return np.array([*xy, z_push]), R_HOME, np.r_[n_ * plan["U"][i][0], 0.0], np.zeros(3)
        run(f"p{k}_push", T_total, f, length=length)
        end = np.array(sent[-1][1:4])
        guard["tare"] = None
        goto(f"p{k}_back", np.array([*(end[:2] - n_ * args.pre_contact), z_push]), speed=0.02)
        goto(f"p{k}_up", np.array([*(end[:2] - n_ * args.pre_contact), z_push + 0.08]))
        goto(f"p{k}_home", P_HOME, speed=0.08)
        return np.array(log)

    def push_ci(k, s0, length, pre, n_, off, heading):
        """one CI-MPC push (offline twin: push_ci_offline.py ci_obs): creep along n_ at the push speed until the planner
        model sees contact (gap < 1 mm to the looked box), then the solver process tracks the box from the measured TCP
        (plant observer, 50 Hz samples) and replans every 0.2 s; the set-point follows the latest plan."""
        model = PushPlant(PushPlantParams(**ci_srv["plant_kw"]))
        th0 = heading - np.round(heading / (np.pi / 2)) * np.pi / 2  # box faces along / across the push (flush turn)
        s_est0 = np.array([*s0[:2], th0])
        target = s0[:2] + n_ * length
        perp = np.array([-n_[1], n_[0]])
        line0 = s0[:2] - n_ * off  # TCP line while pushing
        fd_in = ci_srv["proc"].stdin.fileno()
        dt_m, H = 0.1, args.ci_H
        t_max_creep = (args.pre_contact + 0.01) / args.push_speed
        st = {"t_c": None, "t_s": -1.0, "u": pre.copy(), "done": False}
        ci_srv["plan"] = None
        log = []

        def f(t):
            if st["t_c"] is None:
                tcp = fk(state["q"])[0][:2]
                if model.box_sdf(tcp + model.P, s_est0)[0].min() < 0.001:
                    st["t_c"] = t
                    send_msg(fd_in, ("start", s_est0, s_est0, target, args.push_speed))
                    send_msg(fd_in, ("p", 0.0, *tcp))
                    st["t_s"] = 0.0
                    print(f"push {k}: contact (model gap < 1 mm) at t {t:.2f} s", flush=True)
                elif t > t_max_creep:
                    abort(f"push ci: no contact after {t_max_creep:.1f} s of creep (cube not where it was looked?)")
                else:
                    st["u"] = pre + n_ * args.push_speed * t
                    return np.array([*st["u"], z_push]), R_HOME, np.r_[n_ * args.push_speed, 0.0], np.zeros(3)
            tp = t - st["t_c"]
            if tp - st["t_s"] >= 0.02:
                send_msg(fd_in, ("p", tp, *fk(state["q"])[0][:2]))
                st["t_s"] = tp
            if ci_srv.get("dead"):
                abort("push ci: solver process died")
            pl = ci_srv["plan"]
            if pl is None:  # first plan ~0.15 s after contact: keep creeping (a held set-point made the time-indexed
                if tp > 1.0:  # first plan jump 12 mm in the smoke test)
                    abort("push ci: no plan 1 s after contact")
                st["u"] = pre + n_ * args.push_speed * t
                return np.array([*st["u"], z_push]), R_HOME, np.r_[n_ * args.push_speed, 0.0], np.zeros(3)
            _, t_pl, p_pl, U, s_est, c0, c1, ms = pl
            if not log or log[-1][1] != t_pl:
                log.append([tp, t_pl, *s_est, *U[0], c0, c1, ms])
            if tp - t_pl > 1.0:
                abort(f"push ci: plan {tp - t_pl:.2f} s old")
            kk = min(int((tp - t_pl) / dt_m), H - 1)
            al = min((tp - t_pl - kk * dt_m) / dt_m, 1.0)
            a0 = p_pl if kk == 0 else U[kk - 1]
            du = a0 + al * (U[kk] - a0) - st["u"]
            du_max = args.ci_v_max / args.rate
            st["u"] = st["u"] + (du if np.linalg.norm(du) <= du_max else du * du_max / np.linalg.norm(du))
            if abs((st["u"] - line0) @ perp) > args.ci_max_lat:
                abort(f"push ci: set-point {abs((st['u'] - line0) @ perp) * 1000:.1f} mm off the push line")
            st["done"] = tp > length / args.push_speed + 2.0
            v = (U[kk] - a0) / dt_m if al < 1.0 else np.zeros(2)  # the plan's slope (differencing spikes at replans)
            return np.array([*st["u"], z_push]), R_HOME, np.r_[v, 0.0], np.zeros(3)
        run(f"p{k}_push", t_max_creep + length / args.push_speed + 3.0, f, until=lambda: st["done"], length=length,
            ctrl="ci")
        end = np.array(sent[-1][1:4])
        guard["tare"] = None
        goto(f"p{k}_back", np.array([*(end[:2] - n_ * args.pre_contact), z_push]), speed=0.02)
        goto(f"p{k}_up", np.array([*(end[:2] - n_ * args.pre_contact), z_push + 0.08]))
        goto(f"p{k}_home", P_HOME, speed=0.08)
        if log:
            ms = np.array(log)[:, -1]
            print(f"push {k}: {len(log)} plans, solve ms median {np.median(ms):.0f} max {ms.max():.0f}; last box estimate "
                  f"({log[-1][2]:.4f}, {log[-1][3]:.4f}, {np.degrees(log[-1][4]):.1f} deg)", flush=True)
        return np.array(log)

    s_first = look("0")
    target = s_first[:2] + d_push * args.push_length
    s_now, length = s_first, args.push_length
    for k in range(args.push_iters):
        print(f"push {k}: {length * 1000:.1f} mm along {d_push.round(3).tolist()} from ({s_now[0]:.4f}, {s_now[1]:.4f})",
              flush=True)
        lg = push_once(k, s_now, length)
        s_now = look(str(k + 1))
        e = s_now[:2] - target
        along, lateral = float(e @ d_push), float(e @ np.array([-d_push[1], d_push[0]]))
        moved = float((s_now[:2] - s_first[:2]) @ d_push)
        print(f"after push {k}: moved {moved * 1000:.1f} mm along the push (target {args.push_length * 1000:.0f}); "
              f"error along {along * 1000:.1f} mm, lateral {lateral * 1000:.1f} mm, yaw "
              f"{np.degrees(s_now[2] - s_first[2]):.1f} deg", flush=True)
        out["push"].append({"k": k, "length": length, "cube_after": s_now.tolist(), "target": target.tolist(), "err_along": along,
                            "err_lateral": lateral, "moved": moved, "mpc_log": lg.tolist() if len(lg) else []})
        if abs(along) <= args.push_tol or along > 0:  # never pull back (cannot); stop when within tolerance
            break
        length = -along
    out["cube_first"] = s_first.tolist()
    print("RESULT DONE", flush=True)
    finish(0)

def gray(m):
    import cv2
    conv = {"rgb8": cv2.COLOR_RGB2GRAY, "bgr8": cv2.COLOR_BGR2GRAY, "yuv422_yuy2": cv2.COLOR_YUV2GRAY_YUY2,
            "yuv422": cv2.COLOR_YUV2GRAY_UYVY}
    ch = 1 if m.encoding in ("mono8", "8UC1") else (2 if m.encoding.startswith("yuv422") else 3)
    img = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :m.width * ch]
    img = img.reshape(m.height, m.width, ch) if ch > 1 else img
    return cv2.cvtColor(img, conv[m.encoding]) if m.encoding in conv else img


he_at = {"p": None, "R": None}


def he_goto(p1, R1, name):
    """Cosine move from the current set-point (<= ~5 cm/s, 0.4 rad/s peak), then 1 s settle."""
    p0, R0_ = (he_at["p"], he_at["R"]) if he_at["p"] is not None else (P_HOME, R_HOME)
    dp_, dr_ = p1 - p0, pin.log3(R1 @ R0_.T)
    T = max(2.0, np.linalg.norm(dp_) / 0.03, np.linalg.norm(dr_) / 0.25)

    def move(t, p0=p0, R0_=R0_, dp_=dp_, dr_=dr_, T=T):
        s_ = min(t / T, 1.0)
        a_ = 0.5 - 0.5 * np.cos(np.pi * s_)
        da = 0.5 * np.pi / T * np.sin(np.pi * s_) if s_ < 1 else 0.0
        return p0 + a_ * dp_, pin.exp3(a_ * dr_) @ R0_, da * dp_, da * dr_
    run(f"{name}_move", T, move)
    run(f"{name}_settle", 1.0, lambda t: (p1, R1, np.zeros(3), np.zeros(3)))
    he_at["p"], he_at["R"] = p1, R1


def he_snap(name):
    """Fresh frame from every camera at the current (static) set-point -> ({cam: grey image}, base-T-EE measured)."""
    p1, R1 = he_at["p"], he_at["R"]
    t_req = time.monotonic()

    def fresh():
        return all(c["t"] is not None and c["t"] > t_req + 0.1 for c in cams.values())
    run(f"{name}_snap", 4.0, lambda t: (p1, R1, np.zeros(3), np.zeros(3)), until=fresh)
    if not fresh():
        abort(f"{name}: no camera frame within 4 s")
    pe, Re = fk(state["q"].copy())
    T_be = np.eye(4)
    T_be[:3, :3], T_be[:3, 3] = Re, pe
    return {n: gray(c["msg"]) for n, c in cams.items()}, T_be


def auto_plan(per_cam):
    """Find the board with the wrist cameras, plan per_cam poses per camera over it, IK-check; returns the plan file."""
    sys.path.insert(0, HERE)
    import board_calib as bc
    import plan_ik_check
    import cv2
    KD = {n: (np.array(c["info"]["K"]).reshape(3, 3), np.array(c["info"]["D"], float)) for n, c in cams.items()}
    nom = bc.nominal_mount()
    serials = dict(line.split()[:2] for line in open(args.he_serials) if line.strip()) if args.he_serials else {}
    fixed = bc.load_handeye(args.he_handeye, serials) if args.he_handeye else {}
    if args.he_handeye:
        print(f"auto: saved hand-eye for {sorted(fixed)} ({args.he_handeye})", flush=True)
    # 1. look for the board: home, then tilts / turns / a step forward
    LOOK = [(0, 0, 0, 0, 0, 0), (0, 0, 0, .3, 0, 0), (0, 0, 0, -.3, 0, 0), (0, 0, 0, 0, .3, 0), (0, 0, 0, 0, -.3, 0),
            (0, 0, 0, 0, 0, .6), (0, 0, 0, 0, 0, -.6), (.1, 0, -.05, 0, 0, 0), (.1, 0, -.05, 0, .3, 0)]
    seen = {}
    for k, d6 in enumerate(LOOK):
        p1, R1 = offset(np.array(d6, float))
        he_goto(p1, R1, f"look_{k}")
        imgs, T_be = he_snap(f"look_{k}")
        seen = {n: u for n, u in ((n, bc.detect(img)) for n, img in imgs.items()) if u is not None}
        print(f"auto look {k} {list(d6)}: board seen by {sorted(seen) or 'no camera'}", flush=True)
        if seen:
            break
    if not seen:
        abort("auto: no wrist camera sees the whole board from the look poses (board on the table near the arm, in "
              "full view of the ZED?); or give BOARD_XY")
    p_ref, R_ref = he_at["p"], he_at["R"]
    T_be0 = T_be
    T_ec = {}
    if all(n in fixed for n in seen):
        T_ec = {n: fixed[n] for n in seen}
    else:  # 2. camera rotations from three 3 cm EE translations (the CAD image orientation is a guess)
        tc = {n: [cv2.solvePnP(bc.OBJ, u, *KD[n])[2].ravel()] for n, u in seen.items()}
        Tb = {n: [T_be0] for n in seen}
        for j, dpos in enumerate(([0.03, 0, 0], [0, 0.03, 0], [0, 0, 0.03])):
            he_goto(p_ref + np.array(dpos), R_ref, f"rotfind_{j}")
            imgs, T_be = he_snap(f"rotfind_{j}")
            for n in seen:
                u = bc.detect(imgs[n])
                if u is not None:
                    tc[n].append(cv2.solvePnP(bc.OBJ, u, *KD[n])[2].ravel())
                    Tb[n].append(T_be)
        he_goto(p_ref, R_ref, "rotfind_back")
        for n in seen:
            if len(tc[n]) < 3:
                continue
            R_ec, fit = bc.cam_rotation_from_moves(Tb[n], tc[n])
            match = min(nom, key=lambda m: bc.rot_err(nom[m][:3, :3] @ R_ec.T))
            T_ec[n] = bc.Tmat(R_ec, nom[match][:3, 3])
            print(f"auto: {n} rotation from moves (fit {fit * 1000:.1f} mm): mount position {match}, "
                  f"{np.degrees(bc.rot_err(nom[match][:3, :3] @ R_ec.T)):.1f} deg from the CAD orientation", flush=True)
        if not T_ec:
            abort("auto: lost the board during the rotation-finding moves")
    # 3. board pose in base (mean over the cameras that see it)
    Ts = [bc.board_from_view(T_be0, T_ec[n], seen[n], *KD[n]) for n in T_ec]
    ctr = np.array([bc.tf(T, bc.BOARD_CENTRE[None])[0] for T in Ts])
    xy, z = ctr.mean(0)[:2], ctr.mean(0)[2]
    Rb = Ts[0][:3, :3]
    yaw = float(np.arctan2(Rb[1, 0], Rb[0, 0]))
    spread_ = float(np.linalg.norm(ctr - ctr.mean(0), axis=1).max()) if len(ctr) > 1 else 0.0
    print(f"auto: board centre ({xy[0]:.3f}, {xy[1]:.3f}, {z:.3f}) m, yaw {np.degrees(yaw):.0f} deg, normal z "
          f"{abs(Rb[2, 2]):.2f}" + (f", cameras agree within {spread_ * 1000:.0f} mm" if len(ctr) > 1 else ""), flush=True)
    if abs(z) > 0.08 or abs(Rb[2, 2]) < 0.9 or spread_ > 0.05:
        abort("auto: board estimate implausible (not flat on the table near z 0, or cameras disagree > 5 cm)")
    # 4. plan with the measured mount, IK check, write
    plan_cams = dict(T_ec)
    for n in cams:
        if n not in plan_cams:  # not seen: its CAD mount (the other position than the seen camera's)
            used = [min(nom, key=lambda m: np.linalg.norm(nom[m][:3, 3] - T[:3, 3])) for T in T_ec.values()]
            plan_cams[n] = fixed.get(n, nom[[m for m in sorted(nom) if m not in used][0]])
    pl = bc.plan(xy, per_cam, cams=plan_cams, board_yaw=yaw)
    pl["found"] = {"look": he_at["p"].tolist(), "board_centre": ctr.mean(0).tolist(), "yaw": yaw,
                   "T_ee_cam_est": {n: T.tolist() for n, T in T_ec.items()}}
    path = os.path.join(args.out, "plan.json")
    os.makedirs(args.out, exist_ok=True)
    json.dump(pl, open(path, "w"), indent=1)
    if not plan_ik_check.check(pl, 0.25, args.urdf, args.ee_profile):
        abort("auto: plan too close to the joint limits (plan.json kept)")
    he_goto(P_HOME, R_HOME, "auto_home")
    return path


if args.mode == "handeye":
    # (translation [m], world-frame rotation vector [rad]) about home; checkerboard ~0.55 m under the camera, so a 0.25 rad
    # tilt moves the view ~14 cm (board half-width 0.19 m, half field of view ~0.55 m). Rotations about 3 axes for AX=XB.
    HE = [(0, 0, 0, 0, 0, 0), (0, 0, .05, 0, 0, 0), (0, 0, -.03, 0, 0, 0),
          (.05, 0, 0, 0, 0, 0), (-.05, 0, 0, 0, 0, 0), (0, .05, 0, 0, 0, 0), (0, -.05, 0, 0, 0, 0),
          (0, 0, 0, .2, 0, 0), (0, 0, 0, -.2, 0, 0), (0, 0, 0, 0, .2, 0), (0, 0, 0, 0, -.2, 0),
          (0, 0, 0, 0, 0, .4), (0, 0, 0, 0, 0, -.4),
          (.04, .04, .03, .15, -.15, .3), (-.04, .04, .03, .15, .15, -.3),
          (.04, -.04, .03, -.15, -.15, -.3), (-.04, -.04, .03, -.15, .15, .3),
          (.03, 0, -.02, 0, .25, .2), (-.03, 0, -.02, 0, -.25, -.2),
          (0, .03, -.02, .25, 0, .2), (0, -.03, -.02, -.25, 0, -.2), (0, 0, 0, 0, 0, 0)]
    t_end = time.monotonic() + 8
    while any(c["msg"] is None or c["info"] is None for c in cams.values()) and time.monotonic() < t_end:
        hold(0.2, "wait_camera")
    missing = [n for n, c in cams.items() if c["msg"] is None or c["info"] is None]
    if missing:
        abort(f"no image / camera_info from {missing} ({args.cam_topic}; camera drivers running, ROS_DOMAIN_ID?)")
    if args.he_plan.startswith("auto"):
        args.he_plan = auto_plan(int(args.he_plan.split(":")[1]) if ":" in args.he_plan else 12)
    # target i -> (position, rotation, d6 for the log); --he-plan: absolute set-points (d6 = offset from home)
    if args.he_plan:
        TGT = []
        for ps in json.load(open(args.he_plan))["poses"]:
            p_, R_ = np.array(ps["p"], float), np.array(ps["R"], float)
            if np.linalg.norm(p_ - P_HOME) > args.box - 0.01:
                abort(f"--he-plan set-point {p_.round(3).tolist()} is > {args.box - 0.01:.2f} m from home (--box)")
            if abs(np.linalg.det(R_) - 1) > 1e-3 or np.abs(R_.T @ R_ - np.eye(3)).max() > 1e-3:
                abort(f"--he-plan rotation of {p_.round(3).tolist()} is not a rotation matrix")
            TGT.append((p_, R_, np.r_[p_ - P_HOME, pin.log3(R_ @ R_HOME.T)]))
    else:
        TGT = [(*offset(np.array(d6, float)), np.array(d6, float)) for d6 in HE]
    TGT = TGT[:args.he_poses] if args.he_poses > 0 else TGT
    p_prev, R_prev = (he_at["p"], he_at["R"]) if he_at["p"] is not None else (P_HOME, R_HOME)
    for i, (p1, R1, d6) in enumerate(TGT):
        p0, R0_ = p_prev, R_prev
        dp_, dr_ = p1 - p0, pin.log3(R1 @ R0_.T)
        T = max(2.0, np.linalg.norm(dp_) / 0.03, np.linalg.norm(dr_) / 0.25)  # <= ~5 cm/s, ~0.4 rad/s peak

        def move(t, p0=p0, R0_=R0_, dp_=dp_, dr_=dr_, T=T):
            s = min(t / T, 1.0)
            a = 0.5 - 0.5 * np.cos(np.pi * s)
            da = 0.5 * np.pi / T * np.sin(np.pi * s) if s < 1 else 0.0
            return p0 + a * dp_, pin.exp3(a * dr_) @ R0_, da * dp_, da * dr_
        run(f"he_move_{i}", T, move)
        run(f"he_settle_{i}", 1.0, lambda t: (p1, R1, np.zeros(3), np.zeros(3)))
        t_req = time.monotonic()

        def fresh(t_req=t_req):
            return all(c["t"] is not None and c["t"] > t_req + 0.1 for c in cams.values())
        run(f"he_capture_{i}", 4.0, lambda t: (p1, R1, np.zeros(3), np.zeros(3)), until=fresh)
        if not fresh():
            abort(f"pose {i}: no frame within 4 s from {[n for n, c in cams.items() if not c['t'] or c['t'] <= t_req + 0.1]}")
        q = state["q"].copy()
        dq = max(abs(np.array(rs[-1][10:17]))) if rs else float("nan")
        pe, Re = fk(q)
        T_be = np.eye(4)
        T_be[:3, :3], T_be[:3, 3] = Re, pe
        cam["shots"].append(({n: c["msg"] for n, c in cams.items()}, q, T_be, d6.tolist()))
        print(f"pose {i}: set-point {np.round(d6, 3).tolist()}, TCP off by "
              f"{np.linalg.norm(pe - p1) * 1000:.1f} mm, max |dq| {dq:.4f} rad/s", flush=True)
        p_prev, R_prev = p1, R1
    print("RESULT DONE", flush=True)
    finish(0)

def fz50(src="franka"):
    """live -Fz (force on the tool, up +) averaged over the last 50 ms"""
    now = time.monotonic()
    if src == "franka":
        v = [-row[33] for row in rs[-80:] if row[0] > now - 0.05]
    else:
        v = [-row[3] for row in obs[-80:] if row[0] > now - 0.05]
    return float(np.mean(v)) if v else float("nan")


def ramp_z(name, z_from, z_to, T):
    def f(t):
        s = min(t / T, 1.0)
        a = 0.5 - 0.5 * np.cos(np.pi * s)
        da = 0.5 * np.pi / T * np.sin(np.pi * s) if s < 1 else 0.0
        return (np.array([P_HOME[0], P_HOME[1], z_from + a * (z_to - z_from)]), R_HOME,
                np.array([0.0, 0.0, da * (z_to - z_from)]), np.zeros(3))
    run(name, T, f)


if args.mode == "touch":
    z_top = P_HOME[2]
    Kz = K[2]
    forces = [float(v) for v in args.press_forces.split(",")]
    out["touch"] = []
    for rep_ in range(args.reps):
        st = {"z": z_top, "t": None, "tare": None, "tare_obs": None, "hit": None, "over": False}

        def descend(t):
            if st["t"] is None:
                st["t"] = t
            dt, st["t"] = t - st["t"], t
            v = 0.0
            if st["hit"] is None and z_top - st["z"] < args.touch_depth:
                v = args.touch_speed
                st["z"] -= v * dt
            if st["hit"] is None and z_top - st["z"] >= args.tare_after:
                m50 = fz50()
                if st["tare"] is None:
                    st["tare"], st["tare_obs"] = m50, fz50("obs")
                elif m50 - st["tare"] > args.threshold:
                    st["hit"] = {"t": time.monotonic(), "z_cmd": st["z"], "fz50_N": round(m50 - st["tare"], 3),
                                 "descended_mm": round((z_top - st["z"]) * 1000, 2)}
                    v = 0.0
            return np.array([P_HOME[0], P_HOME[1], st["z"]]), R_HOME, np.array([0.0, 0.0, -v]), np.zeros(3)

        T = args.touch_depth / args.touch_speed + 1.0
        run(f"touch_descent_{rep_}", T, descend, until=lambda: st["hit"] is not None, rep=rep_)
        row = {"rep": rep_, "tare_N": st["tare"], "tare_obs_N": st["tare_obs"], "hit": st["hit"], "holds": []}
        out["touch"].append(row)
        if st["hit"] is None:
            print(f"touch {rep_}: no contact within {args.touch_depth * 1000:.0f} mm: backing up", flush=True)
            ramp_z(f"touch_up_{rep_}", st["z"], z_top, max((z_top - st["z"]) / args.touch_speed, 0.3))
            continue
        # settle at the stop set-point, then measure the surface height (TCP, FK)
        hold(1.0, f"touch_settle_{rep_}", pos=np.array([P_HOME[0], P_HOME[1], st["z"]]))
        z_surf = float(fk(state["q"])[0][2])
        row["z_surface"] = z_surf
        row["first_touch_peak_N"] = None  # filled offline below
        print(f"touch {rep_}: contact after {st['hit']['descended_mm']} mm (50 ms -Fz {st['hit']['fz50_N']} N over the "
              f"tare), surface z {z_surf:.4f}", flush=True)
        z_prev = st["z"]
        for F in forces:
            z_t = z_surf - F / Kz
            ramp_z(f"touch_ramp_{rep_}_{F:g}", z_prev, z_t, 0.3)
            t_h = time.monotonic()
            run(f"touch_press_{rep_}_{F:g}", 2.0,
                lambda t, z_t=z_t: (np.array([P_HOME[0], P_HOME[1], z_t]), R_HOME, np.zeros(3), np.zeros(3)),
                until=lambda: fz50() - st["tare"] > args.force_abort, force=F)
            m_f, m_o = fz50() - st["tare"], fz50("obs") - (st["tare_obs"] if st["tare_obs"] == st["tare_obs"] else 0)
            row["holds"].append({"F_cmd": F, "z_cmd": z_t, "t0": t_h, "t1": time.monotonic(),
                                 "franka_N": round(m_f, 3), "observer_N": round(m_o, 3),
                                 "z_tcp": float(fk(state["q"])[0][2])})
            print(f"   press {F:g} N (set-point {F / Kz * 1000:.2f} mm below): franka {m_f:+.2f} N, observer {m_o:+.2f} N, "
                  f"TCP {(fk(state['q'])[0][2] - z_surf) * 1000:+.2f} mm", flush=True)
            z_prev = z_t
            if m_f > args.force_abort:
                print(f"   force {m_f:.1f} N > {args.force_abort} N: retract", flush=True)
                row["over"] = True
                break
        ramp_z(f"touch_up_{rep_}", z_prev, z_top, max((z_top - z_prev) / args.touch_speed, 0.3))
        hold(1.0, f"touch_top_{rep_}")
    # first-touch peak: max 50 ms mean of -Fz minus the tare within 0.5 s after the trigger
    r = np.array(rs)
    for row in out["touch"]:
        if row["hit"] is None:
            continue
        th = row["hit"]["t"]
        m = (r[:, 0] > th - 0.05) & (r[:, 0] < th + 0.5)
        ts, fz = r[m, 0], -r[m, 33] - row["tare_N"]
        k = np.searchsorted(ts, ts - 0.05)
        c = np.concatenate([[0.0], np.cumsum(fz)])
        i = np.arange(len(ts))
        row["first_touch_peak_N"] = round(float(((c[i + 1] - c[k]) / np.maximum(i + 1 - k, 1)).max()), 3)
        row["first_touch_peak_1ms_N"] = round(float(fz.max()), 3)
        print(f"touch {row['rep']}: first-touch peak {row['first_touch_peak_N']} N (50 ms), "
              f"{row['first_touch_peak_1ms_N']} N (single sample)", flush=True)
    print("RESULT DONE", flush=True)
    finish(0)

# approach: decelerating descents in free air, same law as peg_insert_demo.py --smooth-approach
caps = [float(v) for v in args.caps.split(",")]
z_top = P_HOME[2]
z_bot = z_top - args.depth
res = out["approach"] = []
for cap in caps:
    for rep in range(args.reps):
        hold(0.6, f"tare_{cap:g}_{rep}")  # the detector tares over the last 0.25 s of this
        zc = {"z": z_top, "t": None, "tare": None, "stop": None}

        def descend(t):
            if zc["t"] is None:
                zc["t"] = t
            dt = t - zc["t"]
            zc["t"] = t
            v = min(cap, max(0.002, (zc["z"] - z_bot) / 0.15)) if zc["z"] > z_bot and zc["stop"] is None else 0.0
            zc["z"] = max(z_bot, zc["z"] - v * dt)
            if args.tare_after > 0 and zc["stop"] is None and z_top - zc["z"] >= args.tare_after:
                now = time.monotonic()
                f50 = [-row[33] for row in rs[-80:] if row[0] > now - 0.05]  # -Fz of O_F_ext_hat_K, last 50 ms
                if f50:
                    m50 = float(np.mean(f50))
                    if zc["tare"] is None:
                        zc["tare"] = m50
                    elif m50 - zc["tare"] > args.threshold:  # live trigger: stop the set-point where it is
                        zc["stop"] = {"z_stop": zc["z"], "fz50_N": round(m50 - zc["tare"], 3),
                                      "descended_mm": round((z_top - zc["z"]) * 1000, 2)}
                        v = 0.0
            return np.array([P_HOME[0], P_HOME[1], zc["z"]]), R_HOME, np.array([0.0, 0.0, -v]), np.zeros(3)

        T = args.depth / cap + 1.5
        run(f"descent_{cap:g}_{rep}", T, descend, cap=cap, rep=rep)
        if args.tare_after > 0:
            out.setdefault("live", []).append({"cap": cap, "rep": rep, "tare_N": zc["tare"], "stop": zc["stop"]})
            print(f"  {cap:g} m/s rep {rep}: live tare {zc['tare'] if zc['tare'] is None else round(zc['tare'], 2)} N, "
                  + (f"TRIGGER after {zc['stop']['descended_mm']} mm" if zc["stop"] else "no trigger"), flush=True)
        z_end = zc["z"]  # the bottom, or where a live trigger stopped it
        hold(1.0, f"bottom_{cap:g}_{rep}", pos=np.array([P_HOME[0], P_HOME[1], z_end]))  # (was P_HOME: a 4 cm jump)
        # back up at the cap speed (a smooth ramp; the detector is only evaluated on the way down)
        rise = z_top - z_end
        t_up = max(rise / cap, 0.2)

        def up(t):
            s = min(t / t_up, 1.0)
            a = 0.5 - 0.5 * np.cos(np.pi * s)
            da = 0.5 * np.pi / t_up * np.sin(np.pi * s) if s < 1 else 0.0
            return (np.array([P_HOME[0], P_HOME[1], z_end + a * rise]), R_HOME,
                    np.array([0.0, 0.0, da * rise]), np.zeros(3))
        run(f"up_{cap:g}_{rep}", t_up + 0.5, up)


cmd_arr = np.array(sent)


def detect(t, F, tare_win, win):
    """stage A detector on one descent: tare (mean -F z over the last 0.25 s before, or with --tare-after the 50 ms
    mean when the set-point has descended that far), then 50 ms means > threshold."""
    if args.tare_after > 0:
        cm = (cmd_arr[:, 0] >= win[0]) & (cmd_arr[:, 0] <= win[1])
        k = np.flatnonzero(cmd_arr[cm, 3] <= z_top - args.tare_after)
        if not len(k):
            return None
        t_tare = cmd_arr[cm, 0][k[0]]
        tt = (t > t_tare - 0.05) & (t <= t_tare)
        win = (t_tare, win[1])
    else:
        tt = (t >= tare_win[1] - 0.25) & (t <= tare_win[1])
    if not tt.any():
        return None
    tare = -F[tt, 2].mean()
    m = (t >= win[0]) & (t <= win[1])
    ts, fz = t[m], -F[m, 2] - tare
    if len(ts) < 5:
        return None
    k = np.searchsorted(ts, ts - 0.05)
    c = np.concatenate([[0.0], np.cumsum(fz)])
    idx = np.arange(len(ts))
    mean50 = (c[idx + 1] - c[k]) / np.maximum(idx + 1 - k, 1)
    hit = np.flatnonzero(mean50 > args.threshold)
    return {"tare_N": round(float(tare), 3), "fz50_max_N": round(float(mean50.max()), 3),
            "fz50_min_N": round(float(mean50.min()), 3), "fz50_p50_N": round(float(np.median(mean50)), 3),
            "trigger": bool(len(hit)), "t_trigger_s": round(float(ts[hit[0]] - win[0]), 3) if len(hit) else None}


r = np.array(rs)
o = np.array(obs) if obs else np.zeros((0, 7))
by_name = {n: (t0, t1) for n, t0, t1, _ in seg}
summary = {}
for cap in caps:
    for rep in range(args.reps):
        win, tare = by_name[f"descent_{cap:g}_{rep}"], by_name[f"tare_{cap:g}_{rep}"]
        row = {"cap": cap, "rep": rep,
               "franka": detect(r[:, 0], r[:, 31:37], tare, win),
               "observer": detect(o[:, 0], o[:, 1:7], tare, win) if len(o) else None}
        res.append(row)
        for src in ("franka", "observer"):
            if row[src] is not None:
                s = summary.setdefault(f"{src}_{cap:g}", {"n": 0, "triggers": 0, "fz50_max": []})
                s["n"] += 1
                s["triggers"] += int(row[src]["trigger"])
                s["fz50_max"].append(row[src]["fz50_max_N"])
for k, s in summary.items():
    s["fz50_max"] = [round(float(np.min(s["fz50_max"])), 2), round(float(np.median(s["fz50_max"])), 2),
                     round(float(np.max(s["fz50_max"])), 2)]  # min / median / max over the descents
    print(f"approach {k}: {s['triggers']}/{s['n']} false triggers (> {args.threshold} N); "
          f"peak 50 ms Fz min/median/max {s['fz50_max']} N", flush=True)
out["approach_summary"] = summary
print("RESULT DONE", flush=True)
finish(0)
