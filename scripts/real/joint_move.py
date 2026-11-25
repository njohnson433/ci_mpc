#!/usr/bin/env python3
"""Joint-space move with OUR controller in llc_mode joint_position (2026-11-25, user: position control for everything, no
move_to_start / controller switching). Publishes the 7 target joints on /cartesian_impedance_controller/joint_target (the
controller moves its jerk-limited joint filter there, speed <= jp_joint_move_max_velocity), waits until the measured joints
are within --tol of the target and at rest (|dq| < 0.02 rad/s for 0.3 s), then publishes an empty array (the controller
holds the reached pose in Cartesian again). Exit 0 = reached, 3 = timeout, 4 = no joint states.

  joint_move.py --target q1,...,q7 [--tol 0.01] [--timeout 60] [--out move.npz]
Prints one line 'move: done ...' / 'move: TIMEOUT ...' (same prefix as move_monitor.py, which the callers parse).
"""
import argparse
import time

import numpy as np
import rclpy
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

p = argparse.ArgumentParser()
p.add_argument("--target", required=True, help="7 joint values, comma separated")
p.add_argument("--tol", type=float, default=0.01, help="[rad]")
p.add_argument("--timeout", type=float, default=60.0)
p.add_argument("--out", default="")
a = p.parse_args()
q_t = np.array([float(v) for v in a.target.split(",")])
assert len(q_t) == 7

rclpy.init()
node = rclpy.create_node("joint_move")
pub = node.create_publisher(Float64MultiArray, "/cartesian_impedance_controller/joint_target", 1)
st = {"q": None, "dq": None, "t": None}
rows = []


def on_js(m):
    if all(f"fr3_joint{i}" in m.name for i in range(1, 8)):
        idx = [m.name.index(f"fr3_joint{i}") for i in range(1, 8)]
        st["q"] = np.array([m.position[i] for i in idx])
        st["dq"] = np.array([m.velocity[i] for i in idx]) if len(m.velocity) == len(m.name) else np.zeros(7)
        st["t"] = time.monotonic()
        rows.append([st["t"], *st["q"], *st["dq"]])


node.create_subscription(JointState, "/joint_states", on_js, 10)
t0 = time.monotonic()
while st["q"] is None and time.monotonic() - t0 < 5.0:
    rclpy.spin_once(node, timeout_sec=0.05)
if st["q"] is None:
    print("move: FAILED no /joint_states", flush=True)
    raise SystemExit(4)
# wait for the subscriber (the controller) before publishing (a latched publisher is not used: one target per move)
t_sub = time.monotonic()
while pub.get_subscription_count() == 0 and time.monotonic() - t_sub < 5.0:
    rclpy.spin_once(node, timeout_sec=0.05)
q0 = st["q"].copy()
msg = Float64MultiArray()
msg.data = [float(v) for v in q_t]
pub.publish(msg)
t_rest, rc = None, 3
while time.monotonic() - t0 < a.timeout:
    rclpy.spin_once(node, timeout_sec=0.01)
    err = np.abs(st["q"] - q_t).max()
    if err < a.tol and np.abs(st["dq"]).max() < 0.02:
        t_rest = t_rest or time.monotonic()
        if time.monotonic() - t_rest >= 0.3:
            rc = 0
            break
    else:
        t_rest = None
pub.publish(Float64MultiArray())   # end of the joint move: hold here (Cartesian)
for _ in range(20):
    rclpy.spin_once(node, timeout_sec=0.01)
err = np.abs(st["q"] - q_t)
print(f"move: {'done' if rc == 0 else 'TIMEOUT'} in {time.monotonic() - t0:.1f} s; final joint error [rad] "
      f"{np.round(st['q'] - q_t, 3).tolist()} (max {err.max():.3f}); from {np.round(q0, 3).tolist()}", flush=True)
if a.out and rows:
    np.savez_compressed(a.out, rows=np.array(rows), target=q_t)
node.destroy_node()
rclpy.try_shutdown()
raise SystemExit(rc)
