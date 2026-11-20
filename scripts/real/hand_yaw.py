#!/usr/bin/env python3
"""Hand-yaw choice by cost (2026-11-20, user: "less hard coded: a cost on joint motion; rotating may help perception").

The pusher is a round tool tip, so the hand yaw does not change the contact; it changes (a) how far the joints travel /
how close joint 7 gets to its limit (pinpush_0950 push 4: face_yaw turned the hand to -115 deg, joint 7 went 0.01 rad
past its limit -> joint_velocity_violation reflex) and (b) what the two wrist cameras see (pinpush_0944 push 2: the shaft
covered the pin in both views, the tracker's tool mask hid it). For a pusher-centre position p and candidate yaws psi:

  q(psi)      IK (damped least squares from the current q) for the Desk TCP pose R_yaw(psi) with the pusher at p
  joint       sum_i w_i (q_i - q_now_i)^2                                   joint travel [rad^2], w = 1 (joint 7: 0.5)
  limit       sum_i (max(0, LIM_SOFT - margin_i) / LIM_SOFT)^2, inf if margin_i < LIM_HARD
  vis         per camera: share of pin outline points inside the image AND outside the tool mask (robot_ignore_mask,
              the tracker's own mask); cost = 1 - best camera + 0.5 (1 - mean of both)
  turn        |psi - psi_now| [rad]
  cost = W_JOINT joint + W_LIMIT limit + W_VIS vis + W_TURN turn

  choose(...) -> (psi, table of every candidate).  Offline check: hand_yaw.py --run <pinpush dir> (ROS env + numpy1 shim)
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

LO = np.array([-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159])  # FR3 position limits
HI = np.array([2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159])
LIM_SOFT, LIM_HARD = 0.30, 0.08                    # [rad] barrier starts / infeasible (the reflex fired at -0.01)
W_JOINT, W_LIMIT, W_VIS, W_TURN = 1.0, 20.0, 4.0, 0.3
JW = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5])
CANDIDATES = np.radians(np.arange(-180, 180, 10))


# wrist Gemini colour intrinsics (fx, fy, cx, cy) and image (h, w) (pinsee shots 2026-11-20; fixed hardware / mode)
INTR_DEFAULT = {"camera_1": ([408.95, 408.94, 420.64, 264.96], (530, 848)),
                "camera_2": ([408.91, 408.80, 429.83, 265.11], (530, 848))}
HANDEYE = os.path.join(HERE, "..", "..", "ci_mpc_perception", "config", "wrist_gemini_handeye.yaml")


def load_handeye(path=HANDEYE):
    import yaml
    doc = yaml.safe_load(open(path))
    return {c["topic_name"]: np.array(c["T_ee_cam"], float) for c in doc["cameras"]}


def R_yaw(psi):
    """Hand pointing down, hand x = (cos psi, sin psi, 0) (= push_c3plus.R_yaw)."""
    x = np.array([np.cos(psi), np.sin(psi), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    return np.column_stack([x, np.cross(z, x), z])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def pin_points(pose, table_z):
    """3D sample points of the pin outline (head + shank corners and edge midpoints) for the visibility check."""
    import pin_detect_zed as PD
    P = []
    for part in (((0.006, 0.0), (0.010, 0.005, 0.005)), PD.SHANK):
        C = PD.box_corners(pose, part, table_z)
        P.append(C)
        P.append(0.5 * (C[:4] + C[4:]))
    P = np.vstack(P)
    return np.vstack([P, [[pose[0], pose[1], table_z + 0.005]]])


class YawChooser:
    def __init__(self, arm, off_tcp, tool, handeye, intr, table_z):
        """arm: plan_ik_check.Arm with the ACTIVE Desk profile (fk = TCP); off_tcp: pusher centre in the TCP frame;
        tool: (tip_f, ax_f, radius) in the flange frame; handeye: {cam: T_ee_cam (flange)}; intr: {cam: (K, (h, w))}."""
        import pinocchio as pin
        self.pin, self.arm, self.off = pin, arm, np.asarray(off_tcp, float)
        self.tool, self.he, self.intr, self.table_z = tool, handeye, intr, table_z
        self.fid = arm.ee.model.getFrameId("fr3_link8")

    def T_flange(self, q):
        self.arm.fk(q)                                   # updates data.oMf
        M = self.arm.ee.data.oMf[self.fid]
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = M.rotation, M.translation
        return T

    def ik(self, q0, p_tcp, R_tcp, iters=60):
        pin, arm = self.pin, self.arm
        q = np.array(q0, float)
        for _ in range(iters):
            p, R = arm.fk(q)
            err = np.r_[p_tcp - p, pin.log3(R_tcp @ R.T)]
            if np.linalg.norm(err[:3]) < 2e-4 and np.linalg.norm(err[3:]) < 2e-3:
                break
            pin.computeJointJacobians(arm.ee.model, arm.ee.data, q)
            J = pin.getFrameJacobian(arm.ee.model, arm.ee.data, arm.ee.ee, pin.LOCAL_WORLD_ALIGNED)
            step = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
            n = np.linalg.norm(step)
            q = q + (step if n < 0.2 else step * 0.2 / n)     # small steps: stay on the branch of q0 (continuous)
        p, R = arm.fk(q)
        return q, float(np.linalg.norm(p_tcp - p)), float(np.linalg.norm(pin.log3(R_tcp @ R.T)))

    def visibility(self, q, pin_pose):
        import pin_detect_zed as PD
        T_bf = self.T_flange(q)
        P = pin_points(pin_pose, self.table_z)
        out = {}
        for cam_n, T_ec in self.he.items():
            K, (h, w) = self.intr[cam_n]
            cam = PD.Cam.from_KT(K, T_bf @ T_ec)
            z = (P - cam.T[:3, 3]) @ cam.T[:3, 2]
            uv = cam.project(P)
            inside = (z > 0.02) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
            m = PD.robot_ignore_mask(cam, (h, w), T_bf, *self.tool)
            ok = inside.copy()
            iu = np.round(uv[inside]).astype(int)
            ok[np.where(inside)[0]] = ~m[iu[:, 1].clip(0, h - 1), iu[:, 0].clip(0, w - 1)]
            out[cam_n] = float(ok.mean())
        return out

    def evaluate(self, q_now, p_pusher, pin_pose, psi_now, candidates=CANDIDATES, tick=None):
        """tick: called after every candidate (the runner keeps streaming its hold set-point: the whole evaluation
        takes ~60 ms, longer than the controller's 50 ms 'no MPC command' timeout, pinpush_1106: 12 holds)."""
        rows = []
        for psi in candidates:
            if tick is not None:
                tick()
            R = R_yaw(psi)
            p_tcp = np.asarray(p_pusher, float) - R @ self.off
            q, ep, er = self.ik(q_now, p_tcp, R)
            margin = np.minimum(q - LO, HI - q)
            if ep > 0.002 or er > 0.01 or margin.min() < LIM_HARD:
                rows.append(dict(psi=float(psi), cost=math.inf, why="ik" if ep > 0.002 or er > 0.01 else "limit",
                                 margin=float(margin.min()), q=q))
                continue
            joint = float(np.sum(JW * (q - q_now) ** 2))
            limit = float(np.sum((np.maximum(0.0, LIM_SOFT - margin) / LIM_SOFT) ** 2))
            vis = self.visibility(q, pin_pose) if pin_pose is not None else {}
            v = list(vis.values())
            vc = (1.0 - max(v) + 0.5 * (1.0 - float(np.mean(v)))) if v else 0.0
            turn = abs(wrap(psi - psi_now))
            cost = W_JOINT * joint + W_LIMIT * limit + W_VIS * vc + W_TURN * turn
            rows.append(dict(psi=float(psi), cost=cost, joint=joint, limit=limit, vis=vis, vis_cost=vc, turn=turn,
                             margin=float(margin.min()), j7=float(q[6]), q=q, why=""))
        return rows

    def choose(self, q_now, p_pusher, pin_pose, psi_now, candidates=CANDIDATES, tick=None):
        rows = self.evaluate(q_now, p_pusher, pin_pose, psi_now, candidates, tick)
        best = min(rows, key=lambda r: r["cost"])
        return (best["psi"] if math.isfinite(best["cost"]) else None), rows


# ------------------------------------------------------------------------------------------------- offline check
def _offline(run):
    """Re-evaluate the hand yaw at every push's look pose and start pose of a real pinpush run."""
    import glob
    import json

    import yaml

    import plan_ik_check as pik
    S = json.load(open(glob.glob(os.path.join(run, "push_1", "summary.json"))[0]))
    args = S["args"]
    tl = yaml.safe_load(open(args["tool"]))
    prof = args.get("ee_profile") or "desk_ee_hand_2x_gemini_v2.endeffector-profile.json"
    arm = pik.Arm(pik.URDF, os.path.join(HERE, prof) if not os.path.isabs(prof) else prof)
    yc0 = YawChooser(arm, np.zeros(3), None, None, None, 0.0)
    T_f_tcp = np.linalg.inv(yc0.T_flange(pik.Q_HOME)) @ _T_tcp(arm, pik.Q_HOME)
    pcf = np.array(tl["pusher_centre_flange"], float)
    off = (np.linalg.inv(T_f_tcp) @ np.r_[pcf, 1.0])[:3]
    he_doc = yaml.safe_load(open(os.path.join(HERE, "..", "..", "ci_mpc_perception", "config",
                                              "wrist_gemini_handeye.yaml")))
    he = {c["topic_name"]: np.array(c["T_ee_cam"], float) for c in he_doc["cameras"]}
    shots = json.load(open(glob.glob(os.path.join(run, "scan_1", "pinsee", "shots.json"))[0]))["shots"]
    intr = {}
    for s_ in shots:
        if s_["cam"] not in intr:
            import cv2
            im = cv2.imread(os.path.join(run, "scan_1", "pinsee", s_["img"])) if not os.path.isabs(s_["img"]) \
                else cv2.imread(s_["img"])
            intr[s_["cam"]] = (s_["K"], im.shape[:2] if im is not None else (480, 848))
    table_z = float(args.get("table_z") or 0.0033)
    yc = YawChooser(arm, off, (np.array(tl["tip_flange"], float), np.array(tl["axis_flange"], float),
                               float(tl["radius"])), he, intr, table_z)
    prev = None                                          # (q, psi) where the previous push ended = where this one starts
    for d in sorted(glob.glob(os.path.join(run, "push_[0-9]*")), key=lambda x: int(x.rsplit("_", 1)[1])):
        S = json.load(open(os.path.join(d, "summary.json")))
        tj = os.path.join(d, "traj.npz")
        if not os.path.exists(tj) or "declutter" not in S:
            continue
        T = np.load(tj, allow_pickle=True)
        q0, psi0 = prev if prev is not None else (np.asarray(T["q"][0], float), float(T["psi"][0]))
        prev = (np.asarray(T["q"][-1], float), float(T["psi"][-1]))
        print(f"  (yaw the old rule used in this push: {math.degrees(float(T['psi'][0])):.0f} deg)")
        pick = [float(v) for v in S["args"]["pin_hint"].split(",")]
        pin_pose = (pick[0], pick[1], math.radians(pick[2]))
        tgt = np.asarray(S["declutter"]["target"][:2], float)
        dvec = tgt - pin_pose[:2]
        dvec /= max(np.linalg.norm(dvec), 1e-9)
        cases = [("look over the pin (old)", np.r_[pin_pose[:2], table_z + 0.06]),
                 ("look 3 cm behind (new)", np.r_[np.asarray(pin_pose[:2]) - 0.03 * dvec, table_z + 0.06]),
                 ("start pose", np.r_[np.asarray(pin_pose[:2]) - 0.04 * dvec, table_z + 0.033])]
        used = S.get("hand_yaw_deg")
        print(f"\n== {os.path.basename(d)}: pin ({pick[0]:.3f}, {pick[1]:.3f}, {pick[2]:.0f} deg), q7 now {q0[6]:+.3f}, "
              f"hand yaw at start {math.degrees(psi0):.0f} deg")
        for name, p in cases:
            best, rows = yc.choose(q0, p, pin_pose, psi0)
            fin = [r for r in rows if math.isfinite(r["cost"])]
            r_b = min(rows, key=lambda r: r["cost"])
            vis_b = r_b.get("vis", {})
            print(f"  {name:24s}: best yaw {math.degrees(best) if best is not None else float('nan'):5.0f} deg  cost "
                  f"{r_b['cost']:.2f}  vis {', '.join(f'{k} {v:.2f}' for k, v in vis_b.items())}  j7 "
                  f"{r_b.get('j7', float('nan')):+.2f}  margin {r_b['margin']:.2f} | feasible {len(fin)}/{len(rows)}")
            for want in (-115, psi0 * 180 / math.pi):
                r_w = min(rows, key=lambda r: abs(wrap(r["psi"] - math.radians(want))))
                print(f"      at {math.degrees(r_w['psi']):5.0f} deg: cost {r_w['cost']:.2f} "
                      f"{r_w['why'] or ''} margin {r_w['margin']:.2f} vis "
                      f"{', '.join(f'{k} {v:.2f}' for k, v in r_w.get('vis', {}).items())}")


def _T_tcp(arm, q):
    p, R = arm.fk(q)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    _offline(ap.parse_args().run)
