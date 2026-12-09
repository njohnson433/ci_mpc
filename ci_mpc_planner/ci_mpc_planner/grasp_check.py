"""Graspability label: can the open Franka Hand be placed at the object's fixed grasp area without colliding?
(2026-12-09, S1 evaluation.)

A free-floating open hand (palm + both open fingers, franka_hand.py) is placed at every allowed grasp yaw of the object
(config/grasp_areas.yaml, FIXED) at the object's pose; a signed-distance query (coal; hppfcl as fallback, same API) runs
against the simulated collision model of every OTHER object. No arm, no IK, no approach motion. It is a pure geometric
query on poses: nothing in a simulation is touched or moved.

  graspable        at least one allowed yaw is collision-free (clearance > 0); None if the object has no grasp area
  per candidate    signed clearance [mm] (positive = free distance, negative = penetration depth), index of the closest
                   other object, table clearance [mm], collision flag
  table_contact    hand below the table at some candidate (must never happen with the approved heights)

Poses are planar (x, y, yaw), objects upright on the table (origin at mid height, object_set frame).
Needs coal / hppfcl (IsaacLab venv); the runner's ROS python has neither, so labels are computed from the logged poses.
"""
from __future__ import annotations

import math

import numpy as np

from . import franka_hand as FH
from .episode_rules import grasp_areas, object_name

_CACHE = {}
FAR = 0.05                   # clearances are reported up to this distance (50.0 mm = "at least 50 mm")


def _lib():
    if "lib" not in _CACHE:
        try:
            import coal as L
        except ImportError:
            import hppfcl as L
        _CACHE["lib"] = L
    return _CACHE["lib"]


def _convex(V):
    L = _lib()
    v = (L.StdVec_Vec3s if hasattr(L, "StdVec_Vec3s") else L.StdVec_Vec3f)()
    v.extend([np.asarray(p, float) for p in V])
    return L.Convex.convexHull(v, False, "")


def _tf(T):
    L = _lib()
    return (L.Transform3s if hasattr(L, "Transform3s") else L.Transform3f)(np.asarray(T[:3, :3], float), np.asarray(T[:3, 3], float))


def object_pieces(name: str):
    """simulated collision model of an object: [(coal shape, vertices (n, 3))] in the object frame (origin mid height).
    Mesh objects: their convex pieces; primitive objects: the planner boxes / cylinders (as the sim builds them)."""
    key = ("obj", name)
    if key not in _CACHE:
        from .c3plus import object_set as OS
        Vs = []
        cm = OS.collision_meshes(name) if name in OS.OBJECTS else None
        if cm:
            Vs = [np.asarray(V, float) for V, _ in cm]
        else:
            if name in OS.OBJECTS:
                parts = OS.spec(name).parts
            else:
                from .c3plus.objects import make_object
                parts = make_object(name, 0.05).parts
            for p in parts:
                if p.kind == "box":
                    hx, hy, hz = p.size
                    V = np.array([[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
                else:
                    r, hz = p.size[0], p.size[1]
                    a = np.linspace(0, 2 * math.pi, 48, endpoint=False)
                    V = np.array([[r * math.cos(t), r * math.sin(t), z] for t in a for z in (-hz, hz)])
                Vs.append(V + np.asarray(p.pos, float))
        _CACHE[key] = [(_convex(V), V) for V in Vs]
    return _CACHE[key]


def object_height(name: str) -> float:
    V = np.vstack([v for _, v in object_pieces(name)])
    return float(V[:, 2].max() - V[:, 2].min())


def hand_shapes(opening: float):
    """[(name, coal shape, T_hand_part, vertices in the part frame)] of the open hand."""
    key = ("hand", round(opening, 6))
    if key not in _CACHE:
        out = []
        for nm, kind, data, Tp in FH.parts(opening):
            if kind == "mesh":
                V = FH.palm_vertices()
            else:
                hx, hy, hz = (0.5 * d for d in data)
                V = np.array([[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
            out.append((nm, _convex(V), Tp, V))
        _CACHE[key] = out
    return _CACHE[key]


def _pose_T(pose, z):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    T[:3, 3] = [pose[0], pose[1], z]
    return T


def check(kind: str, pose, others, areas: dict | None = None) -> dict:
    """Hand check of object `kind` at planar pose (x, y, yaw) against `others` = [(kind, pose), ...] (every OTHER
    object; the object itself is not tested). Inputs are not modified."""
    L = _lib()
    cfg = areas or grasp_areas()
    name = object_name(kind)
    area = cfg["objects"].get(name)
    if not area or not area.get("closing_yaws_deg"):
        return dict(graspable=None, table_contact=False, candidates=[], min_clearance_mm=math.nan)
    opening = 1e-3 * cfg["hand"]["opening_mm"]
    hand = hand_shapes(opening)
    c, s = math.cos(pose[2]), math.sin(pose[2])
    gx, gy = (1e-3 * v for v in area["grasp_xy_mm"])
    wx, wy = pose[0] + c * gx - s * gy, pose[1] + s * gx + c * gy
    obst = []
    for j, (k2, p2) in enumerate(others):
        n2 = object_name(k2)
        To = _pose_T(p2, -min(float(v[:, 2].min()) for _, v in object_pieces(n2)))     # resting on the table
        for shp, V in object_pieces(n2):
            ctr = (To[:3, :3] @ V.mean(0)) + To[:3, 3]
            obst.append((j, shp, _tf(To), ctr, float(np.linalg.norm(V - V.mean(0), axis=1).max())))
    cands = []
    for yd in area["closing_yaws_deg"]:
        Th = FH.pose(wx, wy, 1e-3 * area["z_tip_mm"], pose[2] + math.radians(yd))
        best, who, zmin = math.inf, None, math.inf
        for nm, shp, Tp, V in hand:
            Tw = Th @ Tp
            W = V @ Tw[:3, :3].T + Tw[:3, 3]
            zmin = min(zmin, float(W[:, 2].min()))
            hc, hr = W.mean(0), float(np.linalg.norm(W - W.mean(0), axis=1).max())
            tw = _tf(Tw)
            for j, oshp, to, ctr, rad in obst:
                if np.linalg.norm(ctr - hc) - rad - hr > min(best, FAR):
                    continue                 # farther than the current best (or than FAR): cannot matter
                req, res = L.DistanceRequest(), L.DistanceResult()
                d = float(L.distance(shp, tw, oshp, to, req, res))
                if d < best:
                    best, who = d, j
        cands.append(dict(yaw_deg=float(yd), clearance_mm=1e3 * min(best, FAR),
                          closest=who, table_clearance_mm=1e3 * zmin, collision=bool(best <= 0.0),
                          table_contact=bool(zmin < 0.0)))
    free = [k for k in cands if not k["collision"]]
    return dict(graspable=bool(free), table_contact=any(k["table_contact"] for k in cands), candidates=cands,
                min_clearance_mm=min(k["clearance_mm"] for k in cands),
                best_clearance_mm=max(k["clearance_mm"] for k in cands))
