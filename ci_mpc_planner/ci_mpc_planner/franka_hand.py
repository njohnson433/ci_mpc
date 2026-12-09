"""Collision model of the open Franka Hand, free-floating, for grasp checks (2026-12-09).

Source: franka_description end_effectors/common/franka_hand.xacro (finger collision boxes, finger joint origin
z = 58.4 mm, travel 0 .. 40 mm per finger) and meshes/robot_ee/franka_hand_black/collision/hand.stl (palm; convex:
hull volume = mesh volume to 1e-4), copied to assets/franka_hand/hand_collision.stl.

Hand frame (URDF link "hand"): z along the approach direction (towards the fingertips), y = finger travel (closing)
direction. Fingertip bottom is TIP_Z = 112.9 mm from the hand origin; the pad's inner faces are at y = +-opening / 2.
A top-down grasp at table height z_tip (fingertip bottom above the table), xy = (x, y), closing direction yaw psi
(world angle of the hand y axis):   T = pose(x, y, z_tip, psi).
"""
from __future__ import annotations

import math
import os

import numpy as np

ASSET = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "franka_hand",
                                      "hand_collision.stl"))
FINGER_Z = 0.0584
MAX_OPEN = 0.080
# finger-frame collision boxes (centre xyz, size xyz, roll about x): screw mount, carriage sledge, diagonal, rubber tip
FINGER_BOXES = (((0.0, 0.0185, 0.011), (0.022, 0.015, 0.020), 0.0),
                ((0.0, 0.0068, 0.0022), (0.022, 0.0088, 0.0038), 0.0),
                ((0.0, 0.0159, 0.02835), (0.0175, 0.007, 0.0235), math.pi / 6),
                ((0.0, 0.00758, 0.04525), (0.0175, 0.0152, 0.0185), 0.0))
TIP_Z = FINGER_Z + 0.04525 + 0.00925          # 0.1129: fingertip bottom, from the hand origin
PAD_H = 0.0185                                # height of the rubber tip
PAD_W = 0.0175                                # width of the tip across the closing direction
PALM_Z = 0.0660                               # lowest point of the palm mesh (hand z), = free depth 46.9 mm above the tip bottom
FREE_DEPTH = TIP_Z - PALM_Z


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _T(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def palm_vertices():
    """(n, 3) vertices of the palm collision mesh (binary STL; convex), hand frame."""
    b = open(ASSET, "rb").read()
    n = int(np.frombuffer(b, "<u4", 1, 80)[0])
    rec = np.frombuffer(b, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), n, 84)
    return np.unique(rec["v"].reshape(-1, 3).astype(float), axis=0)


def parts(opening=MAX_OPEN):
    """[(name, kind, data, T_hand_part)]: kind "mesh" (data = path, convex) or "box" (data = full size xyz)."""
    out = [("palm", "mesh", ASSET, np.eye(4))]
    for side, yaw in (("left", 0.0), ("right", math.pi)):
        Tf = _T(_rz(yaw), (0, 0, FINGER_Z)) @ _T(np.eye(3), (0, opening / 2, 0))
        for i, (c, size, roll) in enumerate(FINGER_BOXES):
            r = roll if side == "left" else roll     # right finger: xacro rpy (-pi/6, 0, pi) == mirrored in its own frame
            out.append((f"{side}_{('mount', 'sledge', 'diag', 'tip')[i]}", "box", size, Tf @ _T(_rx(r), c)))
    return out


def pose(x, y, z_tip, psi):
    """World pose of the hand frame for a top-down grasp: fingertip bottom at height z_tip above the table (z = 0),
    hand y axis (closing direction) at world yaw psi, hand z pointing down."""
    R = _rz(psi - math.pi / 2) @ _rx(math.pi)      # Rx(pi): z down, y -> -y; then turn the closing axis to psi
    return _T(R, (x, y, z_tip + TIP_Z))
