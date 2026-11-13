#!/usr/bin/env python3
"""Desk end-effector profile for the Franka Hand + 2x Gemini 305 wrist bracket (with its 8 mm ring) from the CAD.

Everything in the FLANGE frame (fr3_link8): mass, centre of mass, inertia about the centre of mass, TCP. Parts:
  hand      Franka Hand, Franka's published values (0.73 kg, CoM (-0.01, 0, 0.03), I diag(0.001, 0.0025, 0.0017)),
            moved +8 mm along z by the ring
  bracket   ci_mpc_perception/meshes/wrist_mount_2x_gemini.stl (frame M: hand-side face of the ring = flange + 8 mm,
            x along the hand x = flange yaw -45 deg), uniform density scaled to --bracket-mass
  cameras   2 x Gemini 305 as solid 42 x 42 x 23 mm boxes at the cradles (wrist_mount_2x_gemini_sim.yaml)
  extra     --extra-mass (cables, screws) as a point mass at --extra-at (flange frame)
TCP = Franka Hand TCP (103.4 mm) + 3 mm bracket plate = 106.4 mm, yaw -45 deg (between the fingertips).
The masses are estimates (bracket from volume x PETG density x infill; camera from the sim config): weigh the
bracket + cameras and pass --bracket-mass / --camera-mass. Import the JSON in Desk (end-effector settings), select it,
and use the same file as --ee-profile for the ROS scripts (arm_id_real.py, joint_calib_real.py, guided_capture.py).
  make_desk_ee_profile.py [--bracket-mass 0.077] [--camera-mass 0.068] [--extra-mass 0.03] [--out FILE]
"""
import argparse
import json
import os
import struct
import uuid

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
STL = os.path.join(ROOT, "ci_mpc_perception", "meshes", "wrist_mount_2x_gemini.stl")
CFG = os.path.join(ROOT, "ci_mpc_perception", "config", "wrist_mount_2x_gemini_sim.yaml")
SPACER = 0.003  # bracket plate between flange and hand: 3 mm (user, 2026-11-13; the sim config's 8 mm is wrong)
YAW = -np.pi / 4


def stl_props(path):
    """volume [m^3], centroid, inertia about the centroid for unit density (signed tetrahedra)."""
    b = open(path, "rb").read()
    n = struct.unpack("<I", b[80:84])[0]
    tri = np.frombuffer(b[84:], dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]), count=n)["v"]
    tri = tri.reshape(-1, 3, 3).astype(float)
    a, b_, c = tri[:, 0], tri[:, 1], tri[:, 2]
    vol = np.einsum("ij,ij->i", a, np.cross(b_, c)) / 6
    V = vol.sum()
    C = (vol[:, None] * (a + b_ + c) / 4).sum(0) / V
    s = a + b_ + c
    S = (np.einsum("i,ij,ik->jk", vol, a, a) + np.einsum("i,ij,ik->jk", vol, b_, b_) + np.einsum("i,ij,ik->jk", vol, c, c)
         + np.einsum("i,ij,ik->jk", vol, s, s)) / 20 - V * np.outer(C, C)
    return V, C, np.trace(S) * np.eye(3) - S


def box_I(m, dims):
    x, y, z = dims
    return m / 12 * np.diag([y * y + z * z, x * x + z * z, x * x + y * y])


def main():
    global SPACER
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bracket-mass", type=float, default=0.077, help="[kg] 101 cm^3 PETG x ~60 %% (estimate)")
    p.add_argument("--camera-mass", type=float, default=0.068, help="[kg] each (sim config; weigh it)")
    p.add_argument("--extra-mass", type=float, default=0.03, help="[kg] USB cables / screws on the hand (estimate)")
    p.add_argument("--extra-at", default="0,0,0.04", help="flange frame [m]")
    p.add_argument("--hand-mass", type=float, default=0.73, help="0 = no hand (bracket + cameras on the flange)")
    p.add_argument("--tcp-z", type=float, default=None, help="TCP from the flange [m] (default: hand TCP 103.4 mm + "
                   "8 mm ring; without the hand: the ring's outer face, 8 mm)")
    p.add_argument("--name", default="")
    p.add_argument("--spacer", type=float, default=SPACER, help="[m] bracket plate between flange and hand")
    p.add_argument("--out", default=os.path.join(HERE, "desk_ee_hand_2x_gemini_v1.endeffector-profile.json"))
    a = p.parse_args()
    SPACER = a.spacer

    Rz = np.array([[np.cos(YAW), -np.sin(YAW), 0], [np.sin(YAW), np.cos(YAW), 0], [0, 0, 1]])  # flange <- hand / M
    parts = []  # (name, mass, CoM in flange, inertia about CoM in flange)
    if a.hand_mass > 0:
        parts.append(("hand", a.hand_mass, np.array([-0.01, 0.0, 0.03 + SPACER]), np.diag([0.001, 0.0025, 0.0017])))
    V, C, Iu = stl_props(STL)
    rho = a.bracket_mass / abs(V)
    parts.append(("bracket", a.bracket_mass, Rz @ C + [0, 0, SPACER], Rz @ (Iu * rho * np.sign(V)) @ Rz.T))
    cfg = yaml.safe_load(open(CFG))
    for c in cfg["cameras"]:
        z, x = np.array(c["z_axis"], float), np.array(c["x_axis"], float)
        z /= np.linalg.norm(z)
        x -= z * (x @ z)
        x /= np.linalg.norm(x)
        Rc = Rz @ np.c_[x, np.cross(z, x), z]  # camera body axes in the flange frame
        bs = cfg["camera"]["body_size"]  # 42 x 42 x 23: x, y in the image plane, 23 mm along the view
        parts.append((c["name"], a.camera_mass, Rz @ np.array(c["body_centre"], float) + [0, 0, SPACER],
                      Rc @ box_I(a.camera_mass, bs) @ Rc.T))
    if a.extra_mass > 0:
        parts.append(("extra", a.extra_mass, np.array([float(v) for v in a.extra_at.split(",")]), np.zeros((3, 3))))
    M = sum(m for _, m, _, _ in parts)
    com = sum(m * c for _, m, c, _ in parts) / M
    I = np.zeros((3, 3))
    for _, m, c, Ic in parts:
        d = c - com
        I += Ic + m * (d @ d * np.eye(3) - np.outer(d, d))
    for name, m, c, _ in parts:
        print(f"  {name:9s} {m:.3f} kg at {np.round(c * 1000, 1).tolist()} mm")
    print(f"total {M:.3f} kg, CoM {np.round(com * 1000, 1).tolist()} mm (flange frame), inertia about CoM [kg m^2]:\n"
          f"{np.round(I, 5)}")
    tcp_z = a.tcp_z if a.tcp_z is not None else (0.1034 + SPACER if a.hand_mass > 0 else SPACER)
    prof = {"name": a.name or ("fr3_hand_2x_gemini_bracket_v2" if a.hand_mass > 0 else "fr3_2x_gemini_bracket_nohand_v1"),
            "inertial": {"mass": round(M, 4),
                         "centerOfMass": {"x": round(com[0], 5), "y": round(com[1], 5), "z": round(com[2], 5)},
                         "inertia": {"x11": round(I[0, 0], 6), "x12": round(I[0, 1], 6), "x13": round(I[0, 2], 6),
                                     "x22": round(I[1, 1], 6), "x23": round(I[1, 2], 6), "x33": round(I[2, 2], 6)}},
            "tcp": {"rotation": {"pitch": 0, "roll": 0, "yaw": YAW},
                    "translation": {"x": 0, "y": 0, "z": round(tcp_z, 4)}},
            "deviceId": "ee-gripper"}
    prof = {"id": str(uuid.uuid4()), **prof}  # same keys as a profile exported from Desk (it may reject unknown ones)
    json.dump(prof, open(a.out, "w"), separators=(",", ":"))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
