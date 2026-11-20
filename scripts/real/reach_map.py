#!/usr/bin/env python3
"""Reach map for the declutter planner (2026-11-20, pinpush_1232: a push towards the robot (target x 0.336) folded the
elbow to 0.12 rad from joint 4's limit -> watchdog abort; a fixed planner x_min cost pins in the e2e sim).

For a grid of table points (x, y) with the pusher centre at push height, the best (over hand yaws) minimum joint margin
of the FR3 (IK from home, damped least squares, rows marched so neighbouring cells stay on the same branch). Saved as
a small npz the planner looks up without pinocchio (ci_mpc_planner/config/reach_map_pin.npz).

  reach_map.py --tool <tool_tip.yaml> [--z-push 0.008] [--table-z 0.0033]      (ROS env + ~/.local/ros_numpy1)
"""
import argparse
import math
import os
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool", required=True)
    ap.add_argument("--profile", default=os.path.join(HERE, "desk_ee_hand_2x_gemini_v2.endeffector-profile.json"))
    ap.add_argument("--z-push", type=float, default=0.008)
    ap.add_argument("--table-z", type=float, default=0.0033)
    ap.add_argument("--x", default="0.25,0.75")
    ap.add_argument("--y", default="-0.40,0.40")
    ap.add_argument("--step", type=float, default=0.01)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "..", "ci_mpc_planner", "config", "reach_map_pin.npz"))
    a = ap.parse_args()
    import hand_yaw as HY
    import plan_ik_check as pik
    arm = pik.Arm(pik.URDF, a.profile)
    yc0 = HY.YawChooser(arm, np.zeros(3), None, None, None, a.table_z)
    T_f_tcp = np.linalg.inv(yc0.T_flange(pik.Q_HOME)) @ HY._T_tcp(arm, pik.Q_HOME)
    tl = yaml.safe_load(open(a.tool))
    off = (np.linalg.inv(T_f_tcp) @ np.r_[np.array(tl["pusher_centre_flange"], float), 1.0])[:3]
    yc = HY.YawChooser(arm, off, None, None, None, a.table_z)
    xs = np.arange(float(a.x.split(",")[0]), float(a.x.split(",")[1]) + 1e-9, a.step)
    ys = np.arange(float(a.y.split(",")[0]), float(a.y.split(",")[1]) + 1e-9, a.step)
    yaws = np.radians(np.arange(-150, 151, 15))           # the runner's hand-yaw range (joint 7 room both ways)
    M = np.full((len(xs), len(ys)), -1.0)
    z = a.table_z + a.z_push
    q_row = pik.Q_HOME.copy()
    for ix, x in enumerate(xs):
        q_prev = {yw: q_row.copy() for yw in yaws}
        for iy, y in enumerate(ys):
            best = -1.0
            for yw in yaws:
                R = HY.R_yaw(yw)
                q, ep, er = yc.ik(q_prev[yw], np.r_[x, y, z] - R @ off, R, iters=40)
                if ep < 0.002 and er < 0.01:
                    q_prev[yw] = q
                    best = max(best, float(np.min(np.minimum(q - pik.LO, pik.HI - q))))
            M[ix, iy] = best
        q_row = q_prev[min(yaws, key=abs)]
        print(f"x {x:.2f}: margin min {M[ix].min():+.2f} max {M[ix].max():+.2f}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, xs=xs, ys=ys, margin=M, z_push=a.z_push, table_z=a.table_z, tool=a.tool, profile=a.profile)
    print(f"reach map -> {a.out} ({len(xs)} x {len(ys)})")


if __name__ == "__main__":
    main()
