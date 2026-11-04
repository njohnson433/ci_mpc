"""Exact convex decomposition of peg / hole parts for MuJoCo (native convex collision, no mesh SDF).

Why: MuJoCo collides only convex shapes. Approximate convex decomposition (CoACD / V-HACD) fills in the
clearance an assembly task depends on, and the Factory / IndustReal OBJs are not watertight, so the native
octree mesh-SDF lets the peg pass through the hole walls (tested 2026-11-04: 2-3 mm lateral drift and 8 mm
through the floor with 57 um radial clearance). Here the plate around a hole is cut into convex wedges, so the
union of pieces is exactly the plate minus the hole outline.

Outlines are 2D polygons (CCW, metres). Curves are replaced by polygons that circumscribe them, so a round
hole is never smaller than drawn; the error is at most `max_err` outward (keep it well below the clearance).

The wedge method needs the hole outline to be star-shaped w.r.t. the origin (every vertex visible from (0, 0)):
true for circles, rectangles, regular polygons, stars, crosses, i.e. all Factory / IndustReal / most FMB holes.
"""
from __future__ import annotations

import math

import numpy as np


def circle(radius: float, max_err: float = 5e-6, n_min: int = 16) -> np.ndarray:
    """Regular polygon whose inscribed circle has `radius` (apothem = radius), vertex error <= max_err."""
    n = max(n_min, math.ceil(math.pi / math.acos(radius / (radius + max_err))))
    r_vert = radius / math.cos(math.pi / n)
    a = 2 * math.pi * (np.arange(n) + 0.5) / n
    return np.stack([r_vert * np.cos(a), r_vert * np.sin(a)], 1)


def rect(width: float, depth: float) -> np.ndarray:
    w, d = width / 2, depth / 2
    return np.array([[-w, -d], [w, -d], [w, d], [-w, d]])


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def check_star_shaped(poly: np.ndarray) -> None:
    """Raise unless the polygon is CCW and star-shaped w.r.t. the origin (fan triangles all positive)."""
    n = len(poly)
    for i in range(n):
        if _cross(poly[i], poly[(i + 1) % n]) <= 0:
            raise ValueError(f"outline not CCW / not star-shaped from the origin at edge {i}")


def _ray_square(d: np.ndarray, half: float) -> np.ndarray:
    """Point where the ray from the origin along d leaves the square [-half, half]^2."""
    t = half / np.max(np.abs(d))
    return d * t


def plate_wedges(hole: np.ndarray, half: float) -> list[np.ndarray]:
    """Convex 2D pieces whose union is square(half) minus the hole outline.

    Piece i = cone(origin; v_i, v_{i+1}) ∩ square ∩ outside of edge (v_i, v_{i+1}). Convex because each of the
    three sets is convex; exact because inside the cone the hole is the triangle (0, v_i, v_{i+1}).
    """
    check_star_shaped(hole)
    if np.max(np.abs(hole)) >= half:
        raise ValueError("hole outline reaches the plate edge")
    corners = np.array([[half, half], [-half, half], [-half, -half], [half, -half]])
    ang_c = np.arctan2(corners[:, 1], corners[:, 0])
    out = []
    n = len(hole)
    for i in range(n):
        a, b = hole[i], hole[(i + 1) % n]
        pa, pb = _ray_square(a, half), _ray_square(b, half)
        th_a, th_b = math.atan2(a[1], a[0]), math.atan2(b[1], b[0])
        span = (th_b - th_a) % (2 * math.pi)
        mids = []
        for c, th in zip(corners, ang_c):
            dth = (th - th_a) % (2 * math.pi)
            if 0 < dth < span:
                mids.append((dth, c))
        mids.sort(key=lambda x: x[0])
        # CCW: a -> pa -> corners in angular order -> pb -> b
        piece = [a, pa] + [c for _, c in mids] + [pb, b]
        out.append(np.array(piece))
    return out


def fan_triangles(poly: np.ndarray) -> list[np.ndarray]:
    """Convex pieces (fan from the origin) for a star-shaped peg cross-section."""
    check_star_shaped(poly)
    n = len(poly)
    o = np.zeros(2)
    return [np.array([o, poly[i], poly[(i + 1) % n]]) for i in range(n)]


def prism_vertices(poly2d: np.ndarray, z0: float, z1: float) -> np.ndarray:
    """Vertex cloud of a vertical prism (MuJoCo takes the convex hull of a mesh's vertices)."""
    p = np.asarray(poly2d, float)
    lo = np.column_stack([p, np.full(len(p), z0)])
    hi = np.column_stack([p, np.full(len(p), z1)])
    return np.vstack([lo, hi])


def is_convex(poly: np.ndarray, tol: float = 1e-12) -> bool:
    n = len(poly)
    s = [_cross(poly[(i + 1) % n] - poly[i], poly[(i + 2) % n] - poly[(i + 1) % n]) for i in range(n)]
    return all(x >= -tol for x in s)


def union_area(pieces: list[np.ndarray]) -> float:
    def area(p):
        x, y = p[:, 0], p[:, 1]
        return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return sum(area(p) for p in pieces)


def polygon_area(p: np.ndarray) -> float:
    return union_area([p])
