"""Object-level router for clutter-aware C3+ (2026-11-09).

C3+ is local (0.5 s horizon): with an item across the straight path it pushes the object into the item and parks
(mujoco_push/diag/obstacle_lcs_test.py). The router plans the object's own path around the clutter in SE(2) and hands
C3+ intermediate goals (waypoints); C3+ still does all contact planning between them.

- Footprints: oriented rectangles (box parts) and discs (cylinder parts) of objects.make_object, exact distances.
- Search: A* over a grid (xy step, yaw bins), 8-connected moves + yaw steps; a state is free when the object's
  footprint keeps `clearance` from every item footprint (room for the pusher between object and item) and stays
  inside the workspace box. Cost = path length + w_yaw * |yaw change| (m per rad). Heuristic = xy distance.
- Waypoints: the grid path shortcut by line-of-sight (straight segments checked at `check_step`), yaw interpolated
  along the shortcut segment; then split so no segment is longer than `max_seg`.
- Start / goal poses off the grid: the search starts at the start's cell (first move checked from the exact start
  pose) and ends at any cell within end_cells of the goal with a free straight segment to the exact goal pose; the
  first move, the final segment and the direct start-goal check use end_clearance (5 mm: no touching) instead of
  clearance (2.5 cm, room for the pusher), else goals near an item (3 cm in the LCS test) have no free cell nearby.
"""
from __future__ import annotations

import heapq

import numpy as np

from .objects import ObjectSpec, make_object


def footprint(spec: ObjectSpec, x, y, yaw):
    """[("rect", centre, half, yaw) | ("disc", centre, r)] of spec at (x, y, yaw [rad])."""
    c, s_ = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s_], [s_, c]])
    out = []
    for p in spec.parts:
        ctr = np.array([x, y]) + R @ np.array(p.pos[:2])
        out.append(("rect", ctr, np.array(p.size[:2]), yaw) if p.kind == "box" else ("disc", ctr, p.size[0]))
    return out


def _rect_pts(ctr, half, yaw):
    c, s_ = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s_], [s_, c]])
    return np.array([ctr + R @ (half * np.array(sg)) for sg in ((1, 1), (-1, 1), (-1, -1), (1, -1))])


def _pt_rect_dist(p, ctr, half, yaw):
    c, s_ = np.cos(yaw), np.sin(yaw)
    q = np.array([[c, s_], [-s_, c]]) @ (p - ctr)
    return float(np.linalg.norm(np.maximum(np.abs(q) - half, 0.0)))


def _seg_seg_dist(a0, a1, b0, b1):
    def pt_seg(p, s0, s1):
        d = s1 - s0
        t = np.clip((p - s0) @ d / max(d @ d, 1e-12), 0, 1)
        return np.linalg.norm(p - (s0 + t * d))
    return min(pt_seg(a0, b0, b1), pt_seg(a1, b0, b1), pt_seg(b0, a0, a1), pt_seg(b1, a0, a1))


def shape_dist(a, b):
    """distance between two convex footprint shapes (0 when touching / overlapping)."""
    if a[0] == "disc" and b[0] == "disc":
        return max(0.0, float(np.linalg.norm(a[1] - b[1])) - a[2] - b[2])
    if a[0] == "disc":
        a, b = b, a
    if b[0] == "disc":
        return max(0.0, _pt_rect_dist(b[1], *a[1:]) - b[2])
    pa, pb = _rect_pts(*a[1:]), _rect_pts(*b[1:])
    axes = [np.array([np.cos(t), np.sin(t)]) for t in (a[3], a[3] + np.pi / 2, b[3], b[3] + np.pi / 2)]
    if all(max(pa @ n) >= min(pb @ n) and max(pb @ n) >= min(pa @ n) for n in axes):
        return 0.0
    return float(min(_seg_seg_dist(pa[i], pa[(i + 1) % 4], pb[j], pb[(j + 1) % 4])
                     for i in range(4) for j in range(4)))


def fp_dist(fa, fb):
    return min(shape_dist(a, b) for a in fa for b in fb)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Router:
    def __init__(self, spec: ObjectSpec, ws_lo=(0.25, -0.36), ws_hi=(0.75, 0.36), radius_lim=(0.28, 0.76),
                 step=0.02, n_yaw=8, clearance=0.025, w_yaw=0.05, max_seg=0.10, check_step=0.005,
                 max_expand=60000, end_clearance=0.005, end_cells=6):
        self.spec = spec
        self.ws_lo, self.ws_hi, self.radius_lim = np.array(ws_lo), np.array(ws_hi), radius_lim
        self.step, self.n_yaw, self.clearance, self.w_yaw = step, n_yaw, clearance, w_yaw
        self.max_seg, self.check_step, self.max_expand = max_seg, check_step, max_expand
        self.end_clearance, self.end_cells = end_clearance, end_cells   # final approach / first move: just no touch
        self.items = []          # item footprints
        self._free = {}
        # radius of the object's footprint about its origin (broad-phase)
        self.r_obj = max(np.linalg.norm(np.array(p.pos[:2])) + (np.linalg.norm(p.size[:2]) if p.kind == "box"
                         else p.size[0]) for p in spec.parts)

    def set_items(self, items):
        """items: [(kind, x, y, yaw)] clutter poses."""
        self.items = []
        for k, x, y, yaw in items:
            fp = footprint(make_object(k), x, y, yaw)
            r = max(np.linalg.norm(s[1] - np.array([x, y])) + (np.linalg.norm(s[2]) if s[0] == "rect" else s[2])
                    for s in fp)
            self.items.append((np.array([x, y]), r, fp))
        self._free = {}

    def free(self, x, y, yaw, clr=None):
        clr = self.clearance if clr is None else clr
        p = np.array([x, y])
        if not (self.ws_lo[0] <= x <= self.ws_hi[0] and self.ws_lo[1] <= y <= self.ws_hi[1]
                and self.radius_lim[0] <= np.linalg.norm(p) <= self.radius_lim[1]):
            return False
        fo = None
        for c, r, fp in self.items:
            if np.linalg.norm(p - c) > r + self.r_obj + clr:
                continue
            fo = fo or footprint(self.spec, x, y, yaw)
            if fp_dist(fo, fp) < clr:
                return False
        return True

    def _free_cell(self, i, j, k):
        key = (i, j, k)
        v = self._free.get(key)
        if v is None:
            v = self.free(i * self.step, j * self.step, k * 2 * np.pi / self.n_yaw)
            self._free[key] = v
        return v

    def _segment_free(self, a, b, clr=None):
        d = np.linalg.norm(b[:2] - a[:2])
        dy = wrap(b[2] - a[2])
        n = max(2, int(np.ceil(max(d / self.check_step, abs(dy) / 0.05))) + 1)
        for s in np.linspace(0, 1, n)[1:-1]:
            if not self.free(*(a[:2] + s * (b[:2] - a[:2])), a[2] + s * dy, clr=clr):
                return False
        return True

    def plan(self, start, goal):
        """start, goal: (x, y, yaw). Returns [(x, y, yaw)] waypoints ending at goal (start excluded), or None."""
        start, goal = np.asarray(start, float), np.asarray(goal, float)
        if self._segment_free(start, goal, clr=self.end_clearance):
            return self._split([start, goal])
        st = self.step
        ys = 2 * np.pi / self.n_yaw
        s = (int(round(start[0] / st)), int(round(start[1] / st)), int(round(start[2] / ys)) % self.n_yaw)
        g = (int(round(goal[0] / st)), int(round(goal[1] / st)), int(round(goal[2] / ys)) % self.n_yaw)
        moves = [(di, dj, 0) for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj] + [(0, 0, 1), (0, 0, -1)]

        def h(n):
            return st * np.hypot(n[0] - g[0], n[1] - g[1])
        openq = [(h(s), 0.0, s)]
        came, cost = {s: None}, {s: 0.0}
        found, n_exp = None, 0
        while openq and n_exp < self.max_expand:
            _, c, n = heapq.heappop(openq)
            if c > cost[n] + 1e-12:
                continue
            n_exp += 1
            if abs(n[0] - g[0]) <= self.end_cells and abs(n[1] - g[1]) <= self.end_cells and \
                    self._segment_free(np.array([n[0] * st, n[1] * st, n[2] * ys]), goal, clr=self.end_clearance):
                found = n                      # straight free segment from this cell to the exact goal pose
                break
            for di, dj, dk in moves:
                m = (n[0] + di, n[1] + dj, (n[2] + dk) % self.n_yaw)
                if not self._free_cell(*m):
                    continue
                if n == s and not self._segment_free(start, np.array([m[0] * st, m[1] * st, m[2] * ys]),
                                                     clr=self.end_clearance):
                    continue                   # first move from the exact start pose
                nc = c + (st * np.hypot(di, dj) if dk == 0 else self.w_yaw * ys)
                if nc < cost.get(m, np.inf) - 1e-12:
                    cost[m], came[m] = nc, n
                    heapq.heappush(openq, (nc + h(m), nc, m))
        if found is None:
            return None
        path = []
        n = found
        while n is not None:
            path.append(np.array([n[0] * st, n[1] * st, n[2] * ys]))
            n = came[n]
        path = path[::-1]
        path[0] = start
        path.append(goal)
        for i in range(1, len(path)):
            path[i][2] = path[i - 1][2] + wrap(path[i][2] - path[i - 1][2])
        # line-of-sight shortcut
        pts = [path[0]]
        i = 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1 and not self._segment_free(path[i], path[j]):
                j -= 1
            pts.append(path[j])
            i = j
        return self._split(pts)

    def _split(self, pts):
        out = []
        for a, b in zip(pts[:-1], pts[1:]):
            n = max(1, int(np.ceil(np.linalg.norm(b[:2] - a[:2]) / self.max_seg)))
            for s in np.linspace(0, 1, n + 1)[1:]:
                out.append((float(a[0] + s * (b[0] - a[0])), float(a[1] + s * (b[1] - a[1])),
                            float(wrap(a[2] + s * wrap(b[2] - a[2])))))
        return out
