#!/usr/bin/env python3
"""Isaac-vs-Isaac floor: replay a recorded MpcCommand stream (cmds.npz of a record_ref.py run) open loop through the
ros2_control Isaac pipeline (CHECKER for run_rec.sh, ROS python). Same bring-up as push_c3plus.py (controller manager,
joint_state_broadcaster, Isaac home_done, cartesian_impedance_controller), then every recorded command is published
when /clock reaches its recorded time shifted so the first command goes out 2 s after the controller is active (the
original also held the home pose between activation and its first command). No planner, no object state.

    record_ref.py --out ~/ci_mpc_runs/vec_env/floor --seeds 0 --tag _floor --checker scripts/vec_env/replay_cmds.py \
        --checker-args --cmds ~/ci_mpc_runs/vec_env/ref/PDGc3pR1844s04/s0/cmds.npz
(run_rec.sh adds --out <dir> and --sync-dir.)
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sync-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cmds", required=True)
    ap.add_argument("--lead", type=float, default=2.0, help="sim s between controller activation and the first command")
    ap.add_argument("--until", type=float, default=0.0, help="only the commands up to this recorded time [s] (0 = all)")
    a = ap.parse_args()
    C = np.load(a.cmds)["cmds"]
    if a.until > 0:
        C = C[C[:, 0] <= a.until]
    import rclpy
    from ci_mpc_msgs.msg import MpcCommand
    from controller_manager_msgs.srv import ListControllers
    from rclpy.parameter import Parameter

    rclpy.init()
    node = rclpy.create_node("replay_cmds", parameter_overrides=[Parameter("use_sim_time", value=True)])
    pub = node.create_publisher(MpcCommand, "/cartesian_impedance_controller/mpc_command", 10)

    def now():
        return node.get_clock().now().nanoseconds * 1e-9

    def ros2_control(name, tries=3):
        for k in range(tries):
            r = subprocess.run(["ros2", "control", "load_controller", "--set-state", "active", name],
                               capture_output=True, text=True, timeout=120)
            out = (r.stdout + r.stderr).strip()
            print(f"replay_cmds: load {name} (try {k + 1}): {out[-200:]}", flush=True)
            if r.returncode == 0 and "rror" not in out:
                return True
            t_ = time.time()
            while time.time() - t_ < 5.0:
                rclpy.spin_once(node, timeout_sec=0.1)
        return False

    subprocess.run(["ros2", "daemon", "stop"], capture_output=True, text=True, timeout=30)
    cli = node.create_client(ListControllers, "/controller_manager/list_controllers")
    if not cli.wait_for_service(timeout_sec=600) or not ros2_control("joint_state_broadcaster"):
        return 2
    t_w = time.time()
    while not os.path.exists(os.path.join(a.sync_dir, "home_done")) and time.time() - t_w < 300:
        rclpy.spin_once(node, timeout_sec=0.05)
    for _ in range(40):
        rclpy.spin_once(node, timeout_sec=0.05)
    if not ros2_control("cartesian_impedance_controller"):
        return 2
    t_act = now()
    shift = t_act + a.lead - C[0, 0]
    print(f"replay_cmds: controller active at {t_act:.3f}; {len(C)} commands, original t {C[0, 0]:.3f} .. "
          f"{C[-1, 0]:.3f}, shift {shift:+.3f} s", flush=True)
    i = 0
    while i < len(C):
        rclpy.spin_once(node, timeout_sec=0.0005)
        t = now()
        while i < len(C) and C[i, 0] + shift <= t:
            r = C[i]
            m = MpcCommand()
            m.header.stamp = node.get_clock().now().to_msg()
            m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in r[1:4])
            m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = (float(v) for v in r[4:8])
            m.twist.linear.x, m.twist.linear.y, m.twist.linear.z = (float(v) for v in r[8:11])
            m.twist.angular.x, m.twist.angular.y, m.twist.angular.z = (float(v) for v in r[11:14])
            m.wrench.force.x, m.wrench.force.y, m.wrench.force.z = (float(v) for v in r[14:17])
            m.wrench.torque.x, m.wrench.torque.y, m.wrench.torque.z = (float(v) for v in r[17:20])
            m.stiffness = [float(v) for v in r[20:26]]
            m.damping = [float(v) for v in r[26:32]]
            m.integral_enabled = bool(r[32] > 0.5)
            pub.publish(m)
            i += 1
    t_end = now() + 0.5
    while now() < t_end:
        rclpy.spin_once(node, timeout_sec=0.01)
    json.dump(dict(cmds=a.cmds, shift=shift, n=len(C)), open(os.path.join(a.out, "replay.json"), "w"))
    print("replay_cmds: done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
