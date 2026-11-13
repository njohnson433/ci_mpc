#!/usr/bin/env python3
"""Smoke test for the boardcal preset without the robot: a fake FR3 + two fake wrist Geminis.

The fake arm follows /cartesian_impedance_controller/mpc_command with damped least-squares IK (pinocchio, Desk-profile
EE), publishes /joint_states + franka_robot_state (Move mode), and renders the 9x12 board at --board-xy into
/camera_1/color and /camera_2/color (nominal mount + a known perturbation, board_calib.render_board). Writes the truth
(EE-T-cam, base-T-board) to --truth so board_calib.py's answer can be checked. Use an isolated ROS_DOMAIN_ID.
  fake_boardcal_robot.py --board-xy 0.45,0.15 --truth truth.json
"""
import argparse
import json
import os
import sys
import threading
import time

import numpy as np
import pinocchio as pin
import rclpy
from ci_mpc_msgs.msg import MpcCommand
from franka_msgs.msg import FrankaRobotState
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, JointState

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
import board_calib as bc  # noqa: E402
from ci_mpc_planner.ee_model import ARM_JOINTS, EeModel  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--board-xy", default="0.45,0.15")
p.add_argument("--board-yaw", type=float, default=0.3)
p.add_argument("--truth", required=True)
p.add_argument("--urdf", default="/home/njohnson/ci_mpc_assets/fr3.urdf")
a = p.parse_args()

ee = EeModel(a.urdf, ee_profile=os.path.join(HERE, "desk_ee_hand_camera_mount_v0.1.endeffector-profile.json"))
q = np.array([0.0, -np.pi / 4, 0.0, -3 * np.pi / 4, 0.0, np.pi / 2, np.pi / 4])
Q0 = q.copy()
rng = np.random.default_rng(3)
true_ec = {c: T @ bc.vec2T(np.r_[rng.normal(0, 0.03, 3), rng.normal(0, 0.005, 3)])
           for c, T in bc.nominal_mount().items()}
bx, by = (float(v) for v in a.board_xy.split(","))
T_bb = bc.Tmat(bc.cv2.Rodrigues(np.array([0, 0, a.board_yaw]))[0] @ np.diag([1.0, -1, -1]), [bx, by, 0.0]) \
    @ bc.Tmat(np.eye(3), -bc.BOARD_CENTRE)
json.dump({"T_ee_cam": {c: T.tolist() for c, T in true_ec.items()}, "T_base_board": T_bb.tolist()},
          open(a.truth, "w"), indent=1)


def fk(qq):
    p_, R, _, _ = ee.update(qq, np.zeros(7))
    return p_, R


rclpy.init()
node = Node("fake_boardcal_robot")
target = {"p": None, "R": None}


def on_cmd(m):
    o = m.pose.orientation
    target["p"] = np.array([m.pose.position.x, m.pose.position.y, m.pose.position.z])
    target["R"] = pin.Quaternion(o.w, o.x, o.y, o.z).toRotationMatrix()


node.create_subscription(MpcCommand, "/cartesian_impedance_controller/mpc_command", on_cmd, qos_profile_sensor_data)
pub_js = node.create_publisher(JointState, "/joint_states", 10)
pub_rs = node.create_publisher(FrankaRobotState, "/franka_robot_state_broadcaster/robot_state", 10)
pub_img = {c: node.create_publisher(Image, f"/{c}/color/image_raw", qos_profile_sensor_data) for c in true_ec}
pub_info = {c: node.create_publisher(CameraInfo, f"/{c}/color/camera_info", qos_profile_sensor_data) for c in true_ec}
K = bc.NOM_K
shared = {"q": q.copy(), "imgs": None, "stop": False}


ee_r = EeModel(a.urdf, ee_profile=os.path.join(HERE, "desk_ee_hand_camera_mount_v0.1.endeffector-profile.json"))


def renderer():  # images at ~10 Hz in a thread (cv2 releases the GIL); own pinocchio data (not thread-safe)
    while not shared["stop"]:
        p_, R, _, _ = ee_r.update(shared["q"], np.zeros(7))
        T_be = bc.Tmat(R, p_)
        imgs = {}
        for c, T_ec in true_ec.items():
            T_cb = bc.inv(T_be @ T_ec) @ T_bb
            imgs[c] = bc.render_board(K, T_cb, bc.NOM_SIZE) if T_cb[2, 3] > 0.05 else np.full((800, 1280), 120, np.uint8)
        shared["imgs"] = imgs
        time.sleep(0.1)


threading.Thread(target=renderer, daemon=True).start()
print(f"fake robot up; board at {a.board_xy}, truth -> {a.truth}", flush=True)
t_next = time.monotonic()
n = 0
while rclpy.ok():
    for _ in range(20):  # drain incoming commands (always, also when behind schedule)
        rclpy.spin_once(node, timeout_sec=0.0)
    while time.monotonic() < t_next:
        rclpy.spin_once(node, timeout_sec=0.0005)
    t_next = max(t_next + 0.002, time.monotonic())  # 500 Hz state, no catch-up burst
    if target["p"] is not None:  # damped least-squares toward the set-point (rate-limited: <= 1.5 rad/s per joint)
        for _ in range(3):
            p_, R = fk(q)
            err = np.r_[target["p"] - p_, pin.log3(target["R"] @ R.T)]
            pin.computeJointJacobians(ee.model, ee.data, q)
            J = pin.getFrameJacobian(ee.model, ee.data, ee.ee, pin.LOCAL_WORLD_ALIGNED)
            Jp = J.T @ np.linalg.inv(J @ J.T + 1e-6 * np.eye(6))  # as plan_ik_check.py (posture pull to home)
            q = q + Jp @ err + (np.eye(7) - Jp @ J) @ (0.05 * (Q0 - q))
        shared["q"] = q.copy()
    stamp = node.get_clock().now().to_msg()
    js = JointState()
    js.header.stamp, js.name, js.position = stamp, list(ARM_JOINTS), q.tolist()
    pub_js.publish(js)
    rs = FrankaRobotState()
    rs.header.stamp = stamp
    rs.robot_mode = 2
    rs.measured_joint_state.position = q.tolist()
    rs.measured_joint_state.velocity = [0.0] * 7
    rs.measured_joint_state.effort = (rng.normal(0, 0.01, 7)).tolist()
    rs.desired_joint_state.effort = [0.0] * 7
    pub_rs.publish(rs)
    n += 1
    if n % 2500 == 0:
        print(f"state rate {2500 / (time.monotonic() - shared.get('t_rate', time.monotonic() - 5)):.0f} Hz", flush=True)
        shared["t_rate"] = time.monotonic()
    if n % 50 == 0 and shared["imgs"] is not None:  # 10 Hz
        imgs, shared["imgs"] = shared["imgs"], None
        for c, img in imgs.items():
            m = Image()
            m.header.stamp = stamp
            m.height, m.width, m.encoding, m.step = 800, 1280, "mono8", 1280
            m.data = img.tobytes()
            pub_img[c].publish(m)
            ci = CameraInfo()
            ci.header.stamp, ci.width, ci.height = stamp, 1280, 800
            ci.k, ci.d, ci.distortion_model = K.ravel().tolist(), [0.0] * 5, "plumb_bob"
            pub_info[c].publish(ci)
