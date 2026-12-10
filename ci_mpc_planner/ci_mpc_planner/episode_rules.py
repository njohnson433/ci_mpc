"""Rules of one push attempt in the S1 evaluation (2026-12-09; the same rules the RL training will use later).

An ATTEMPT = one goal of the high-level planner (object + goal pose). It ends ONLY by
  success   position error <= POS_TOL AND |yaw error| <= YAW_TOL in the same step (yaw wrapped; smallest error over the
            object's symmetric orientations, config/grasp_areas.yaml goal_yaw_symmetry_deg), or
  timeout   T_LIMIT seconds of simulated time since the goal was set.
No reward, no gym interface: pure functions + the Attempt bookkeeping (margins, descriptors, 10 Hz time series).
Poses are planar (x, y, yaw) [m, rad] in the table frame. numpy + yaml only (runs in the runner's ROS python).
"""
from __future__ import annotations

import math
import os

import numpy as np

POS_TOL, YAW_TOL, T_LIMIT = 0.005, 0.1, 90.0
LEVELS = {"5mm_0.1rad": (0.005, 0.1), "5mm": (0.005, math.inf), "5mm_0.2rad": (0.005, 0.2), "10mm_0.2rad": (0.010, 0.2)}
NEAR = 0.030                 # "neighbours within 30 mm of the goal"
CONTACT_GAP = 0.001          # pusher-object gap below which the time series flags contact
AREAS_FILE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config", "grasp_areas.yaml"))
_AREAS = {}


def grasp_areas(path: str | None = None) -> dict:
    """config/grasp_areas.yaml (fixed, user-approved), cached."""
    path = path or AREAS_FILE
    if path not in _AREAS:
        import yaml
        _AREAS[path] = yaml.safe_load(open(path))
    return _AREAS[path]


def object_name(kind: str) -> str:
    """object-set name of a body kind ("os_pa_T" -> "pa_T"; "pin" stays)."""
    return kind[3:] if kind.startswith("os_") else kind


def yaw_symmetry(kind: str) -> float:
    """goal yaw symmetry [rad] of an object (0 = none), from the grasp-area config; unknown objects: 0."""
    o = grasp_areas()["objects"].get(object_name(kind))
    return math.radians(o["goal_yaw_symmetry_deg"]) if o else 0.0


def wrap(a):
    return (np.asarray(a) + math.pi) % (2 * math.pi) - math.pi


def yaw_error(yaw: float, goal: float, sym: float = 0.0) -> float:
    """|yaw - goal| wrapped to [0, pi]; with a symmetry angle sym > 0 the smallest over goal + k sym."""
    e = float(wrap(yaw - goal))
    if sym > 1e-9:
        e = (e + sym / 2) % sym - sym / 2
    return abs(e)


def pose_error(pose, goal, sym: float = 0.0):
    """(position error [m], |yaw error| [rad])."""
    return float(math.hypot(pose[0] - goal[0], pose[1] - goal[1])), yaw_error(pose[2], goal[2], sym)


def reached(pose, goal, sym: float = 0.0, pos_tol: float = POS_TOL, yaw_tol: float = YAW_TOL) -> bool:
    ep, ey = pose_error(pose, goal, sym)
    return ep <= pos_tol and ey <= yaw_tol


# ---------------------------------------------------------------- planar footprints (descriptors only, not the labels)
def rects(kind: str):
    """body-frame footprint rectangles [(cx, cy, hx, hy)] of a body kind (planner primitives)."""
    from .c3plus import object_set as OS
    n = object_name(kind)
    if n in OS.OBJECTS:
        return OS.footprint_rects(n)
    from .c3plus.objects import make_object
    return [(p.pos[0], p.pos[1], p.size[0], p.size[0] if p.kind == "cylinder" else p.size[1])
            for p in make_object(kind, 0.05).parts]


def _polys(kind, pose):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    R = np.array([[c, -s], [s, c]])
    out = []
    for cx, cy, hx, hy in rects(kind):
        q = np.array([[cx - hx, cy - hy], [cx + hx, cy - hy], [cx + hx, cy + hy], [cx - hx, cy + hy]])
        out.append(q @ R.T + np.asarray(pose[:2]))
    return out


def _seg_dist(p, a, b):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / max(float(np.dot(ab, ab)), 1e-18), 0.0, 1.0)
    return float(np.linalg.norm(p - (a + t * ab)))


def _inside(p, poly):
    s = 0
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        cr = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        if abs(cr) < 1e-15:
            continue
        if s == 0:
            s = 1 if cr > 0 else -1
        elif (cr > 0) != (s > 0):
            return False
    return True


def _poly_dist(A, B):
    """distance of two convex polygons (0 if they overlap)."""
    for P, Q in ((A, B), (B, A)):
        for i in range(len(P)):               # separating axis test on P's edge normals
            e = P[(i + 1) % len(P)] - P[i]
            n = np.array([e[1], -e[0]])
            if (Q @ n).min() > (P @ n).max() + 1e-12 or (Q @ n).max() < (P @ n).min() - 1e-12:
                break
        else:
            continue
        break
    else:
        return 0.0
    d = math.inf
    for P, Q in ((A, B), (B, A)):
        for p in P:
            for i in range(len(Q)):
                d = min(d, _seg_dist(p, Q[i], Q[(i + 1) % len(Q)]))
    return d


def body_distance(kind_a, pose_a, kind_b, pose_b) -> float:
    """footprint distance of two bodies [m] (0 = touching / overlapping)."""
    return min(_poly_dist(A, B) for A in _polys(kind_a, pose_a) for B in _polys(kind_b, pose_b))


_RAD = {}


def _body_radius(kind):
    """bounding-circle radius of a body's footprint about its origin (rotation invariant)."""
    if kind not in _RAD:
        _RAD[kind] = max(math.hypot(abs(cx) + hx, abs(cy) + hy) for cx, cy, hx, hy in rects(kind))
    return _RAD[kind]


def _rects_world(kind, pose):
    """[(polygon, centre xy, bounding radius)] per footprint rectangle; polygons are exactly _polys(kind, pose)."""
    c, s_ = math.cos(pose[2]), math.sin(pose[2])
    return [(P, (pose[0] + c * cx - s_ * cy, pose[1] + s_ * cx + c * cy), math.hypot(hx, hy))
            for P, (cx, cy, hx, hy) in zip(_polys(kind, pose), rects(kind))]


def nearest_neighbour(i, kinds, poses, pose_i=None, prune=True) -> float:
    """footprint distance from body i (optionally placed at pose_i) to its nearest other body [m] (inf if alone).
    prune (vec-env step() profile, user 2026-12-10, option d): exact branch and bound. Body pairs and then rectangle
    pairs are visited in increasing bounding-circle lower bound (centre distance - radii <= polygon distance) and skipped
    once that bound exceeds the best distance so far; every distance still comes from the same _poly_dist call on the
    same polygons, so the minimum is bit-identical to prune=False (test_nn_prune)."""
    pi = poses[i] if pose_i is None else pose_i
    if not prune:
        return min((body_distance(kinds[i], pi, kinds[j], poses[j]) for j in range(len(kinds)) if j != i),
                   default=math.inf)
    r_i = _body_radius(kinds[i])
    cand = sorted((math.hypot(poses[j][0] - pi[0], poses[j][1] - pi[1]) - r_i - _body_radius(kinds[j]), j)
                  for j in range(len(kinds)) if j != i)
    best = math.inf
    Ri = None
    for lb, j in cand:
        if lb - 1e-9 > best:
            break
        if Ri is None:
            Ri = _rects_world(kinds[i], pi)
        pairs = sorted(((math.hypot(cb[0] - ca[0], cb[1] - ca[1]) - ra - rb, k, A, B)
                        for k, ((A, ca, ra), (B, cb, rb)) in enumerate((a, b) for a in Ri
                                                                      for b in _rects_world(kinds[j], poses[j]))),
                       key=lambda e: (e[0], e[1]))
        for l, _k, A, B in pairs:
            if l - 1e-9 > best:
                break
            best = min(best, _poly_dist(A, B))
    return best


def pusher_gap(kind, pose, p_xy, radius) -> float:
    """gap between a vertical pusher rod (disc, radius) at p_xy and the body's footprint [m]; negative inside."""
    d = math.inf
    p = np.asarray(p_xy, float)
    for poly in _polys(kind, pose):
        if _inside(p, poly):
            return -radius
        d = min(d, min(_seg_dist(p, poly[k], poly[(k + 1) % 4]) for k in range(4)))
    return d - radius


# ---------------------------------------------------------------- one attempt
class Attempt:
    """Bookkeeping of one attempt. update() every control step with the TRUE poses; it returns None while running,
    "success" at the first step where both tolerances hold, "timeout" once t > t_limit. finish() gives the row."""

    def __init__(self, attempt_id, kinds, target, start_poses, goal, t_limit=T_LIMIT, ee_radius=0.0031, ts_rate=10.0,
                 ids=None):
        self.id, self.kinds, self.k = attempt_id, list(kinds), int(target)
        self.ids = list(ids) if ids is not None else list(range(len(kinds)))
        self.P0 = np.array(start_poses, float).reshape(-1, 3)
        self.goal = np.array(goal, float)
        self.sym = yaw_symmetry(self.kinds[self.k])
        self.t_limit, self.r_ee, self.ts_dt = float(t_limit), float(ee_radius), 1.0 / ts_rate
        self.first = {k: math.nan for k in LEVELS}
        self.min_pos, self.t_min_pos, self.min_yaw, self.t_min_yaw = math.inf, math.nan, math.inf, math.nan
        self.min_margin, self.t_min_margin = math.inf, math.nan
        self.disp = np.zeros(len(self.kinds))
        self.min_nn = math.inf
        self.series, self._next_ts = [], 0.0
        self.status, self.t_end, self.last = None, math.nan, None
        self.n_mode = {"c3": 0, "repos": 0}
        self.t_mode = {"c3": 0.0, "repos": 0.0}
        self._mode, self._t_prev = None, None
        s, g = self.P0[self.k], self.goal
        d = g[:2] - s[:2]
        c, sn = math.cos(s[2]), math.sin(s[2])
        self.desc = dict(
            goal_dist_mm=1e3 * float(np.linalg.norm(d)),
            goal_rot_rad=yaw_error(s[2], g[2], self.sym),
            push_dir_obj_rad=float(math.atan2(-sn * d[0] + c * d[1], c * d[0] + sn * d[1])) if np.linalg.norm(d) > 1e-9 else math.nan,
            nn_start_mm=1e3 * nearest_neighbour(self.k, self.kinds, self.P0),
            nn_goal_mm=1e3 * nearest_neighbour(self.k, self.kinds, self.P0, g),
            n_near_goal=int(sum(body_distance(self.kinds[self.k], g, self.kinds[j], self.P0[j]) <= NEAR
                                for j in range(len(self.kinds)) if j != self.k)))

    def update(self, t, poses, ee_xy=None, ee_low=True, mode=None):
        """t = simulated seconds since the goal was set; poses (n, 3) true poses of all bodies; ee_xy pusher centre;
        ee_low False while the pusher is above the object (no contact possible); mode "c3" / "repos" (optional)."""
        if self.status is not None:
            return self.status
        P = np.asarray(poses, float).reshape(-1, 3)
        ep, ey = pose_error(P[self.k], self.goal, self.sym)
        self.last = (float(t), ep, ey)
        if ep < self.min_pos:
            self.min_pos, self.t_min_pos = ep, float(t)
        if ey < self.min_yaw:
            self.min_yaw, self.t_min_yaw = ey, float(t)
        m = max(ep / POS_TOL, ey / YAW_TOL)
        if m < self.min_margin:
            self.min_margin, self.t_min_margin = m, float(t)
        for name, (pt, yt) in LEVELS.items():
            if math.isnan(self.first[name]) and ep <= pt and ey <= yt:
                self.first[name] = float(t)
        self.disp = np.maximum(self.disp, np.linalg.norm(P[:, :2] - self.P0[:, :2], axis=1))
        if mode in self.n_mode:
            if mode != self._mode:
                self.n_mode[mode] += 1
            if self._mode == mode and self._t_prev is not None:
                self.t_mode[mode] += float(t) - self._t_prev
            self._mode, self._t_prev = mode, float(t)
        if t >= self._next_ts:
            self._next_ts = max(self._next_ts + self.ts_dt, float(t) - 1e-9)
            nn = nearest_neighbour(self.k, self.kinds, P)
            self.min_nn = min(self.min_nn, nn)
            gap = pusher_gap(self.kinds[self.k], P[self.k], ee_xy, self.r_ee) if ee_xy is not None else math.nan
            self.series.append(dict(t=round(float(t), 3), pos_err_mm=round(1e3 * ep, 3), yaw_err_rad=round(ey, 4),
                                    gap_mm=round(1e3 * gap, 2) if not math.isnan(gap) else None,
                                    contact=bool(ee_low and gap <= CONTACT_GAP) if not math.isnan(gap) else None,
                                    mode=mode))
        if ep <= POS_TOL and ey <= YAW_TOL:
            self.status, self.t_end = "success", float(t)
        elif t > self.t_limit:
            self.status, self.t_end = "timeout", float(t)
        return self.status

    def finish(self, final_poses=None):
        """row of the attempt (labels that need the hand model are added by grasp_check / the collector).
        final_poses: poses of all bodies after the pusher retracted (default: the last update)."""
        t, ep, ey = self.last if self.last is not None else (math.nan,) * 3
        row = dict(attempt_id=self.id, object=object_name(self.kinds[self.k]), target=self.ids[self.k],
                   goal_success=self.status == "success", timeout=self.status == "timeout",
                   time_to_goal_s=self.t_end if self.status == "success" else math.nan, t_end_s=self.t_end,
                   goal_pose=self.goal.tolist(), start_pose=self.P0[self.k].tolist(), yaw_symmetry_rad=self.sym,
                   end_pos_err_mm=1e3 * ep, end_yaw_err_rad=ey,
                   min_pos_err_mm=1e3 * self.min_pos, t_min_pos_err_s=self.t_min_pos,
                   min_yaw_err_rad=self.min_yaw, t_min_yaw_err_s=self.t_min_yaw,
                   end_pos_margin=ep / POS_TOL, end_yaw_margin=ey / YAW_TOL,
                   min_pos_margin=self.min_pos / POS_TOL, min_yaw_margin=self.min_yaw / YAW_TOL,
                   min_joint_margin=self.min_margin, t_min_joint_margin_s=self.t_min_margin,
                   **{f"t_first_{k}_s": v for k, v in self.first.items()},
                   others_max_disp_mm=[1e3 * float(d) for j, d in enumerate(self.disp) if j != self.k],
                   max_other_disp_mm=1e3 * float(max((d for j, d in enumerate(self.disp) if j != self.k), default=0.0)),
                   min_nn_dist_mm=1e3 * self.min_nn,
                   n_pushes=self.n_mode["c3"], n_repos=self.n_mode["repos"], t_repos_s=self.t_mode["repos"],
                   t_c3_s=self.t_mode["c3"], kinds=[object_name(k) for k in self.kinds], ids=self.ids,
                   start_poses=self.P0.tolist(), **self.desc)
        if final_poses is not None:
            F = np.asarray(final_poses, float).reshape(-1, 3)
            fp, fy = pose_error(F[self.k], self.goal, self.sym)
            row.update(final_poses=F.tolist(), final_pose=F[self.k].tolist(), final_pos_err_mm=1e3 * fp,
                       final_yaw_err_rad=fy, final_pos_margin=fp / POS_TOL, final_yaw_margin=fy / YAW_TOL)
        return row
