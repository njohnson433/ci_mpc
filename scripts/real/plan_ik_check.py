#!/usr/bin/env python3
"""Joint targets for a boardcal plan + safety check before the robot moves.

joint_targets(): damped least-squares IK chained from home along the Cartesian path between set-points (so every
target is the configuration the arm reaches continuously, nullspace pulled to home). check(): joint-limit margin of
every target and along the JOINT-LINEAR path between them (what Franka's move_to_start drives), and the height of the
TCP and of both wrist cameras above the table along that path. Exit 1 if any joint gets closer than --margin to its
FR3 limit, the IK misses a set-point, or the hand / a camera comes lower than --clear above the table.
  plan_ik_check.py plan.json [--margin 0.25] [--clear 0.15]     (ROS env with ~/.local/ros_numpy1, for pinocchio)
"""
import argparse
import json
import os
import sys

import numpy as np
import pinocchio as pin

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
sys.path.insert(0, HERE)
from ci_mpc_planner.ee_model import EeModel  # noqa: E402

LO = np.array([-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159])  # FR3 position limits
HI = np.array([2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159])
Q_HOME = np.array([0.0, -np.pi / 4, 0.0, -3 * np.pi / 4, 0.0, np.pi / 2, np.pi / 4])
# must match the profile active in Desk (2026-11-13: hand removed, Desk default = TCP at the flange)
DEFAULT_PROFILE = os.path.join(HERE, "desk_ee_none_flange.endeffector-profile.json")
URDF = "/home/njohnson/ci_mpc_assets/fr3.urdf"


class Arm:
    def __init__(self, urdf=URDF, ee_profile=DEFAULT_PROFILE):
        self.ee = EeModel(urdf, ee_profile=ee_profile)

    def fk(self, q):
        p, R, _, _ = self.ee.update(q, np.zeros(7))
        return p, R

    def step(self, q, tp, tR, iters=4):
        ee = self.ee
        for _ in range(iters):
            p, R = self.fk(q)
            err = np.r_[tp - p, pin.log3(tR @ R.T)]
            pin.computeJointJacobians(ee.model, ee.data, q)
            J = pin.getFrameJacobian(ee.model, ee.data, ee.ee, pin.LOCAL_WORLD_ALIGNED)
            Jp = J.T @ np.linalg.inv(J @ J.T + 1e-6 * np.eye(6))
            q = q + Jp @ err + (np.eye(7) - Jp @ J) @ (0.05 * (Q_HOME - q))
        return q

    def follow(self, q, p0, R0, p1, R1):
        """IK along the cosine Cartesian path p0,R0 -> p1,R1 from q; returns the final q and the worst path error."""
        dp, dr = p1 - p0, pin.log3(R1 @ R0.T)
        n = int(max(2.0, np.linalg.norm(dp) / 0.03, np.linalg.norm(dr) / 0.25) * 50)
        for k in range(n + 1):
            a = 0.5 - 0.5 * np.cos(np.pi * k / n)
            q = self.step(q, p0 + a * dp, pin.exp3(a * dr) @ R0)
        for _ in range(10):
            q = self.step(q, p1, R1)
        p, R = self.fk(q)
        return q, float(np.linalg.norm(p - p1)), float(np.linalg.norm(pin.log3(R1 @ R.T)))


def joint_targets(arm, poses, q0=Q_HOME):
    """[q per set-point] chained from q0 (Cartesian path between set-points), plus the worst IK miss (m, rad)."""
    q, out, miss = q0.copy(), [], (0.0, 0.0)
    p_prev, R_prev = arm.fk(q0)
    for ps in poses:
        p1, R1 = np.array(ps["p"], float), np.array(ps["R"], float)
        q, ep, er = arm.follow(q, p_prev, R_prev, p1, R1)
        out.append(q.copy())
        miss = (max(miss[0], ep), max(miss[1], er))
        p_prev, R_prev = p1, R1
    return out, miss


def check(plan, margin=0.25, clear=0.15, arm=None, cams=None, table_z=None, q0=Q_HOME, verbose=True):
    """Joint targets + safety of the joint-linear moves between them. Returns (ok, [q per set-point])."""
    import board_calib as bc
    arm = arm or Arm()
    cams = cams or bc.nominal_mount(T_flange_ee=arm_T_flange_ee(arm))
    table_z = plan.get("table_z", 0.0) if table_z is None else table_z
    qs, miss = joint_targets(arm, plan["poses"], q0)
    T_ee_tip = bc.inv(arm_T_flange_ee(arm)) @ bc.Tmat(np.eye(3), [0, 0, 0.128])
    worst_m, worst_h, bad = 9.0, 9.0, []
    # per-joint margin needed: `margin`, except for a joint that already STARTS inside it (q0) - that joint may not get
    # any closer to its limit than it starts (moves away from a near-limit pose stay allowed). 2026-11-25 pinpush_1842:
    # pushing ended with joint 4 0.21 rad from its limit and the 0.25 rule refused every move, incl. home.
    m0 = np.minimum(np.asarray(q0) - LO, HI - np.asarray(q0))
    need = np.minimum(margin, np.maximum(m0, 0.0) - 1e-6)
    q_prev = q0
    for i, q in enumerate(qs):
        for a in np.linspace(0, 1, 41):  # joint-linear path (move_to_start)
            qq = q_prev + a * (q - q_prev)
            mj = np.minimum(qq - LO, HI - qq)
            m = float(mj.min())
            joint_bad = bool((mj < need).any())
            p, R = arm.fk(qq)
            T_be = bc.Tmat(R, p)
            tip = (T_be @ T_ee_tip)[2, 3]  # Franka Hand fingertips (if mounted): flange + 8 mm ring + 120 mm
            h = min([p[2], tip] + [(T_be @ T)[2, 3] for T in cams.values()]) - table_z
            worst_m, worst_h = min(worst_m, m), min(worst_h, h)
            if joint_bad or h < clear:
                bad.append((i, float(m), float(h)))
                break
        q_prev = q
    ok = not bad and miss[0] < 0.002 and miss[1] < 0.01
    if verbose:
        print(f"plan check ({len(qs)} set-points, joint-linear moves): min joint-limit margin {worst_m:.2f} rad "
              f"(need >= {margin}{'; joints starting inside it: no closer than at the start' if (m0 < margin).any() else ''}), lowest TCP / camera {worst_h * 100:.0f} cm above the table (need >= "
              f"{clear * 100:.0f}), IK miss {miss[0] * 1000:.2f} mm / {miss[1] * 1000:.1f} mrad -> "
              f"{'OK' if ok else 'FAIL'}  (TCP / fingertips / cameras)")
        for i, m, h in bad:
            print(f"  move to set-point {i} ({plan['poses'][i].get('for', '')}): margin {m:.2f} rad, "
                  f"height {h * 100:.0f} cm")
    return ok, qs


def arm_T_flange_ee(arm):
    """4x4 EE frame in the flange frame (fr3_link8) of the arm's EE profile."""
    pin.framesForwardKinematics(arm.ee.model, arm.ee.data, Q_HOME)
    T = arm.ee.data.oMf[arm.ee.model.getFrameId("fr3_link8")].inverse() * arm.ee.data.oMf[arm.ee.ee]
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = T.rotation, T.translation
    return out


def arm_tcp_z(arm):
    """TCP distance from the flange of the arm's EE frame (for the nominal camera mount)."""
    f = arm.ee.model.frames[arm.ee.model.getFrameId("fr3_link8")]
    del f
    q = Q_HOME
    pin.framesForwardKinematics(arm.ee.model, arm.ee.data, q)
    T8 = arm.ee.data.oMf[arm.ee.model.getFrameId("fr3_link8")]
    Te = arm.ee.data.oMf[arm.ee.ee]
    return float((T8.inverse() * Te).translation[2])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan")
    ap.add_argument("--margin", type=float, default=0.25)
    ap.add_argument("--clear", type=float, default=0.15)
    ap.add_argument("--urdf", default=URDF)
    ap.add_argument("--ee-profile", default=DEFAULT_PROFILE)
    a = ap.parse_args()
    ok, _ = check(json.load(open(a.plan)), a.margin, a.clear, Arm(a.urdf, a.ee_profile))
    sys.exit(0 if ok else 1)
