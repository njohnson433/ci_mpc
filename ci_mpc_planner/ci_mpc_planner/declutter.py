"""Declutter planning for pins lying flat on the table (pin sorting task, 2026-11-17).

Goal (user): push pins apart until EVERY pin can be grasped with the standard Franka hand. Pure numpy, 2D (table plane).

Graspable: a top-down grasp across the head's 10 mm width (closing perpendicular to the pin axis) whose two finger
footprints, at the pre-grasp opening, keep `margin` from every other pin. Fingers (push_scene FINGER_TIP): pad width
17.6 mm along the pin axis, ~15.2 mm thick each in the closing direction; pre-grasp opening = head width + 2 * `gap`
(<= 80 mm; the hand only opens to ~22 mm for a head, not fully). The grasp centre may slide along the head (+-`slide`). Grasps are on the square HEAD only (user, 2026-11-18: the
pins can only be gripped at the square end); `Gripper.shank_grasp=True` re-enables the old shank fallback.

Goal picker (one push at a time, greedy one-step lookahead): for every pin that is not graspable OR blocks another pin,
sample target poses (same yaw, and yaw +-30 deg) on rings around it, inside the reach area; a target is valid when the
moved pin is graspable there, does not overlap others, and the screwdriver can get behind the pin (free strip of
`access` behind it, opposite the push direction). Score = pins left ungraspable (x100) + push distance [mm] + yaw cost.

Pose convention = objects.make_object("pin"): (x, y, yaw), +x towards the head, head centre +6 mm, shank centre
-13.5 mm (body frame).
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass

import numpy as np

NEAR = 0.075                                  # [m] pins farther apart than this cannot interact in the grasp check
HEAD_C, HEAD_H = 0.006, (0.010, 0.005)        # centre x, half extents (x along the axis, y)
SHANK_C, SHANK_H = -0.0135, (0.0095, 0.004)
# GENERIC FOOTPRINT (S1 object set, 2026-12-08, opt-in via set_shape / set_shape_object): None = the pin above, every
# function unchanged. Otherwise dict(rects=[(cx, cy, hx, hy)] body-frame rectangles, grasps=[(cx, cy, axis_yaw,
# half_width, slide)] (empty: "free" = every other object >= finger_t + gap + margin away), radii=plan_push rings).
# Pivots (pin-specific rotation about the head) are off for generic shapes; tool access = behind the whole outline.
SHAPE = None
_PIN_NEAR = 0.075
_PIN_RADII = (0.03, 0.05, 0.07, 0.10)


def set_shape(rects=None, grasps=(), near=None, radii=None):
    """rects None: back to the pin. near: centre distance beyond which objects cannot interact (default 2 R + 4 cm,
    R = footprint circumradius); radii: plan_push target rings (default the pin's rings 30-100 mm for every shape: user
    2026-12-11, uniform rule; the old default shifted them by R - R_pin, which made the T's shortest push 138 mm and the
    wrench's 152 mm)."""
    global SHAPE, NEAR
    if rects is None:
        SHAPE, NEAR = None, _PIN_NEAR
        return
    R = max(math.hypot(abs(cx) + hx, abs(cy) + hy) for cx, cy, hx, hy in rects)
    SHAPE = dict(rects=[tuple(map(float, r)) for r in rects], grasps=[tuple(map(float, gq)) for gq in grasps], R=R,
                 radii=tuple(radii) if radii is not None else tuple(_PIN_RADII))
    NEAR = near if near is not None else 2 * R + 0.04


def set_shape_object(kind):
    """footprint of an object_set kind ('os_<name>'); 'pin' / None = the pin (unchanged)."""
    if kind in (None, "", "pin", "os_pin"):
        set_shape(None)
        return
    from .c3plus import object_set as OSET
    n = OSET.name_of(kind)
    set_shape(OSET.footprint_rects(n), OSET.grasp_parts(n))


@dataclass
class Gripper:
    pad_half: float = 0.0088                  # half pad width (along the pin axis)
    finger_t: float = 0.0152                  # finger thickness in the closing direction
    max_open: float = 0.080
    gap: float = 0.006                        # pre-grasp clearance between pad and pin face, per side
    margin: float = 0.012                     # required free space around the finger footprints (perception error); 4 -> 8 mm (user, 2026-11-17: LCS held-out 6/6 vs 5/6); 8 -> 12 mm (user, 2026-11-18: 'too slim' after pinpush_1150)
    slide: float = 0.004                      # grasp centre may move +-slide along the head
    shank_grasp: bool = False                 # user 2026-11-18: grip the square head only (was: shank as fallback)


def rect(cx, cy, hx, hy, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    loc = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]])
    return np.stack([cx + c * loc[:, 0] - s * loc[:, 1], cy + s * loc[:, 0] + c * loc[:, 1]], 1)


def pin_polys(p):
    x, y, yaw = p
    c, s = math.cos(yaw), math.sin(yaw)
    if SHAPE is not None:
        return [rect(x + c * cx - s * cy, y + s * cx + c * cy, hx, hy, yaw) for cx, cy, hx, hy in SHAPE["rects"]]
    return [rect(x + c * HEAD_C, y + s * HEAD_C, *HEAD_H, yaw), rect(x + c * SHANK_C, y + s * SHANK_C, *SHANK_H, yaw)]


def point_outline_dist(pt, pose):
    """signed distance [m] from point pt to the pin outline at pose (negative = inside)."""
    best = 1e9
    for P in pin_polys(tuple(pose)):
        c = P.mean(0)
        ax, ay = P[1] - P[0], P[2] - P[1]
        hx, hy = np.linalg.norm(ax) / 2, np.linalg.norm(ay) / 2
        ux, uy = ax / np.linalg.norm(ax), ay / np.linalg.norm(ay)
        v = np.asarray(pt, float)[:2] - c
        px, py = abs(v @ ux) - hx, abs(v @ uy) - hy
        best = min(best, math.hypot(max(px, 0), max(py, 0)) + min(max(px, py), 0))
    return best


def pins_overlap(p, q, tol=0.002):
    """True if two pin poses interpenetrate by more than tol: a centreline point (head / shank centres, their midpoint)
    of one lies more than tol inside the other's outline. Pins touching side by side (centrelines >= 10 mm apart) do not
    overlap. min_pin_dist is 0, not negative, for overlapping outlines, so it cannot tell contact from overlap."""
    def pts(r):
        c = [P.mean(0) for P in pin_polys(tuple(r))]
        return c + [(c[0] + c[1]) / 2]
    return any(point_outline_dist(x, q) < -tol for x in pts(p)) or any(point_outline_dist(x, p) < -tol for x in pts(q))


def _seg_dist(p, a, b):
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-18), 0, 1)
    return np.linalg.norm(p - (a + t * ab))


def _overlap(A, B):
    """SAT on convex polygons."""
    for P in (A, B):
        for i in range(len(P)):
            e = P[(i + 1) % len(P)] - P[i]
            n = np.array([-e[1], e[0]])
            a, b = A @ n, B @ n
            if a.max() < b.min() or b.max() < a.min():
                return False
    return True


def poly_dist(A, B):
    """Distance between convex polygons (0 if they overlap)."""
    if _overlap(A, B):
        return 0.0
    d = np.inf
    for P, Q in ((A, B), (B, A)):
        for p in P:
            for i in range(len(Q)):
                d = min(d, _seg_dist(p, Q[i], Q[(i + 1) % len(Q)]))
    return d


def poly_dist_matrix(A, B):
    """Vectorised poly_dist for convex quads: A (M, 4, 2), B (K, 4, 2) -> (M, K) distances (0 where they overlap).
    Same result as poly_dist pairwise (SAT overlap test + min vertex-to-edge distance), ~100x faster in batches."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    if len(A) == 0 or len(B) == 0:
        return np.full((len(A), len(B)), np.inf)

    def normals(P):                                            # (N, 4, 2) edge normals
        e = np.roll(P, -1, axis=1) - P
        return np.stack([-e[..., 1], e[..., 0]], -1)
    # SAT: axes of A and of B; projections of both polygons on each axis
    sep = np.zeros((len(A), len(B)), bool)
    for P_, own in ((A, 0), (B, 1)):
        N = normals(P_)                                        # (n, 4, 2)
        for k in range(4):
            ax = N[:, k, :]                                    # (n, 2)
            if own == 0:
                pa = np.einsum("mvd,md->mv", A, ax)            # (M, 4)
                pb = np.einsum("kvd,md->mkv", B, ax)           # (M, K, 4)
                amin, amax = pa.min(-1)[:, None], pa.max(-1)[:, None]
                bmin, bmax = pb.min(-1), pb.max(-1)
            else:
                pb = np.einsum("kvd,kd->kv", B, ax)            # (K, 4)
                pa = np.einsum("mvd,kd->mkv", A, ax)           # (M, K, 4)
                bmin, bmax = pb.min(-1)[None, :], pb.max(-1)[None, :]
                amin, amax = pa.min(-1), pa.max(-1)
            sep |= (amax < bmin) | (bmax < amin)

    def vert_seg(P, Q):                                        # min distance vertices of P to edges of Q: (|P|, |Q|)
        a = Q[None, :, :, :]                                   # (1, K, 4, 2) segment starts
        b = np.roll(Q, -1, axis=1)[None]                       # (1, K, 4, 2) segment ends
        ab = b - a
        pv = P[:, None, :, None, :]                            # (M, 1, 4, 1, 2)
        t = np.clip(((pv - a[:, :, None]) * ab[:, :, None]).sum(-1) / np.maximum((ab * ab).sum(-1)[:, :, None], 1e-18),
                    0, 1)                                      # (M, K, 4v, 4e)
        proj = a[:, :, None] + t[..., None] * ab[:, :, None]
        return np.linalg.norm(pv - proj, axis=-1).min(axis=(2, 3))
    d = np.minimum(vert_seg(A, B), vert_seg(B, A).T)
    return np.where(sep, d, 0.0)


def _pin_quads(poses):
    """(2 n, 4, 2) head + shank quads of the poses (head first per pin)."""
    return np.array([q for p in poses for q in pin_polys(p)]) if len(poses) else np.zeros((0, 4, 2))


def finger_polys(p, part="head", slide=0.0, g: Gripper = Gripper()):
    """The two finger footprints of a grasp across `part`, centre shifted by `slide` along the pin axis."""
    x, y, yaw = p
    cx_b, (hx, hy) = (HEAD_C, HEAD_H) if part == "head" else (SHANK_C, SHANK_H)
    c, s = math.cos(yaw), math.sin(yaw)
    out = []
    for side in (-1, 1):
        d = hy + g.gap + g.finger_t / 2
        bx, by = cx_b + slide, side * d
        out.append(rect(x + c * bx - s * by, y + s * bx + c * by, g.pad_half, g.finger_t / 2, yaw))
    return out


def _near_quads(i, poses):
    pi = np.asarray(poses[i][:2])
    return _pin_quads([p for j, p in enumerate(poses) if j != i and np.linalg.norm(np.asarray(p[:2]) - pi) < NEAR])


def _generic_fingers(p, gq, slide, g):
    """finger footprints of grasp gq = (cx, cy, axis_yaw, half_width, slide_max) of pose p, centre shifted by slide."""
    x, y, yaw = p
    cx, cy, ax, hw, _ = gq
    c, s = math.cos(yaw), math.sin(yaw)
    gx, gy = x + c * cx - s * cy, y + s * cx + c * cy
    th = yaw + ax                                  # closing direction (world)
    u = np.array([math.cos(th), math.sin(th)])
    v = np.array([-u[1], u[0]])                    # along the pad
    d = hw + g.gap + g.finger_t / 2
    out = []
    for side in (-1, 1):
        q = np.array([gx, gy]) + side * d * u + slide * v
        out.append(rect(q[0], q[1], g.pad_half, g.finger_t / 2, th - math.pi / 2))
    return out


def _grasp_candidates(p, g):
    if SHAPE is not None:
        out = []
        for k, gq in enumerate(SHAPE["grasps"]):
            if 2 * (gq[3] + g.gap) > g.max_open:
                continue
            for sl in np.linspace(-gq[4], gq[4], 5) if gq[4] > 0 else [0.0]:
                out.append(((k, float(sl)), _generic_fingers(p, gq, float(sl), g)))
        return out
    out = []
    for part, sl_max in (("head", g.slide),) + ((("shank", 0.0),) if g.shank_grasp else ()):
        hy = HEAD_H[1] if part == "head" else SHANK_H[1]
        if 2 * (hy + g.gap) > g.max_open:
            continue
        for sl in np.linspace(-sl_max, sl_max, 5) if sl_max > 0 else [0.0]:
            out.append(((part, float(sl)), finger_polys(p, part, sl, g)))
    return out


def grasp_clearance(i, poses, g: Gripper = Gripper()):
    """Best (largest) clearance over grasp candidates of pin i to all other pins; returns (clearance, grasp)."""
    # only pins whose centre is within NEAR can touch a finger footprint (pin half-length 25 mm + finger reach ~30 mm)
    O = _near_quads(i, poses)
    cands = _grasp_candidates(poses[i], g)
    if SHAPE is not None and not SHAPE["grasps"]:
        # no grasp across any part (wider than the hand): "free" when every other object keeps finger_t + gap + margin
        return ((np.inf if len(O) == 0 else float(poly_dist_matrix(_pin_quads([poses[i]]), O).min())
                 - g.finger_t - g.gap), None)
    if not cands:
        return (-np.inf, None)
    if len(O) == 0:
        return (np.inf, cands[0][0])
    F = np.array([f for _, fs in cands for f in fs])           # (2 c, 4, 2)
    D = poly_dist_matrix(F, O).min(1).reshape(len(cands), -1).min(1)
    k = int(np.argmax(D))
    return (float(D[k]), cands[k][0])


def is_graspable(i, poses, g: Gripper = Gripper()):
    """grasp_clearance >= margin (planner hot path)."""
    return grasp_clearance(i, poses, g)[0] >= g.margin


def graspable(poses, g: Gripper = Gripper(), only=None, prev=None):
    """only: indices to recompute (the rest copied from prev) - a push changes only pins near the moved one."""
    if only is None:
        return [is_graspable(i, poses, g) for i in range(len(poses))]
    out = list(prev)
    for i in only:
        out[i] = is_graspable(i, poses, g)
    return out


def near(poses, xy_list, r=None):
    r = NEAR if r is None else r
    return [j for j, p in enumerate(poses) if any(np.linalg.norm(np.asarray(p[:2]) - np.asarray(xy)) < r for xy in xy_list)]


def min_pin_dist(i, poses):
    pi = np.asarray(poses[i][:2])
    O = _near_quads(i, poses)
    if len(O) == 0:
        return np.inf
    return float(poly_dist_matrix(_pin_quads([poses[i]]), O).min())


def close_start_ok(i, p, t, poses, close=None):
    """CLOSE_START rule: True unless pin i starts closer than `close` to another pin and the push p -> t does not open
    that gap within its first `close` of travel (min_pin_dist at that point must exceed the start gap)."""
    close = CLOSE_START if close is None else close
    if close <= 0:
        return True
    poses = [np.asarray(q, float) for q in poses]
    g0 = min_pin_dist(i, poses)
    if g0 >= close:
        return True
    p, t = np.asarray(p, float), np.asarray(t, float)
    L = float(np.linalg.norm(t[:2] - p[:2]))
    if L < 1e-9:
        return False
    q = p + (t - p) * min(1.0, close / L)
    return min_pin_dist(i, poses[:i] + [q] + poses[i + 1:]) > g0 + 1e-4


def path_clear(i, p, t, poses, clear=0.002, step=0.005):
    """The pushed pin's footprint swept along the straight path p -> t (yaw interpolated) keeps `clear` from every other
    pin: an end-pose-only check sent pin 3 through pin 4 on zed_snap_1055 (the push would shove / jam it)."""
    # pins that already touch must still be separable: the path may not come closer than min(clear, the start gap)
    # (minus 0.5 mm). A fixed 2 mm from the start blocked every push of two touching pins (blind declutter dead end).
    need = min(clear, min_pin_dist(i, poses)) - 0.0005
    n = max(2, int(np.linalg.norm(np.asarray(t[:2]) - np.asarray(p[:2])) / step) + 1)
    for a in np.linspace(0, 1, n)[1:]:
        q = (1 - a) * np.asarray(p) + a * np.asarray(t)
        if min_pin_dist(i, poses[:i] + [q] + poses[i + 1:]) < need:
            return False
    return True


def freed_by(pin_start, target, others, g: Gripper = Gripper()):
    """indices of `others` that are ungraspable with the pin at pin_start and graspable with it at target: what a
    BLOCKER push is for (the pushed pin itself may already be graspable; pinpush_1217 pushes 3 / 6 / 8 stopped after
    ~1 s because only the pushed pin was checked)."""
    A = [np.asarray(pin_start, float)] + [np.asarray(o, float) for o in others]
    B = [np.asarray(target, float)] + A[1:]
    return [k - 1 for k in range(1, len(A)) if not is_graspable(k, A, g) and is_graspable(k, B, g)]


def push_status(pin, others, g: Gripper = Gripper(), start_gap=None, stop_buffer=0.002, guard=0.0015, need=(),
                overlap_tol=None):
    """Runtime check of a declutter push (pinpush_1152, 2026-11-19): the pushed pin at `pin` (x, y, yaw) against the
    other pins `others` [(x, y, yaw)]. Returns (status, gap):
      "graspable" - the pin AND the pins it is meant to free (`need`, indices into others: freed_by) are graspable
                    with margin + stop_buffer -> the push is done (the goal from plan_push only
                    sets the direction; pinpush_1152 kept correcting a 5 mm goal tolerance for 100 s, spun the pin
                    145 -> 276 deg and wandered into the neighbours)
      "neighbour" - the pin's footprint came within `guard` of another pin (or within start_gap - 1 mm if it started
                    closer): contact with a neighbour, or the tracker slid onto that neighbour (pinpush_1152 t 106 s:
                    four 7 mm steps from pin 3 onto pin 6) -> stop, rescan. guard < path_clear's 2 mm so a planned
                    path never trips it.
      None        - keep pushing.
    overlap_tol (src-pa 2026-12-02, user: the gap guard stops every push of a pin that touches a neighbour, which Push
    Anything pushes routinely): if set, "neighbour" only when the pushed pin and another pin INTERPENETRATE by more than
    overlap_tol (pins_overlap). Real pins cannot overlap, so this is a tracker swap / track on the neighbour, not
    contact. min_pin_dist is 0 for touching and for overlapping outlines alike, so the gap guard cannot tell them apart."""
    others = [np.asarray(o, float) for o in others]
    pin = np.asarray(pin, float)
    poses = [pin] + others
    gap = min_pin_dist(0, poses)
    if overlap_tol is not None:
        if any(pins_overlap(pin, o, overlap_tol) for o in others):
            return "neighbour", gap
        lim = -np.inf
    else:
        lim = guard if start_gap is None else min(guard, start_gap - 0.001)
    if overlap_tol is None and GUARD_CLOSE > 0 and start_gap is not None and start_gap < guard + 0.001:
        lim = min(lim, GUARD_CLOSE)                  # close start: only LOWER the limit (never above start gap - 1 mm:
        #                                              touching starts stay untripped; 2026-11-20 bug min(guard, ...) set
        #                                              0.3 mm for them -> 61 instant stops in the e2e A/B)
    if gap < lim:
        return "neighbour", gap
    gs = Gripper(**{**g.__dict__, "margin": g.margin + stop_buffer})
    # the freed pins need the plain margin: with + stop_buffer a freed pin parked at 13.7 mm (graspable, < 14) and
    # pinpush_1345 push 2 drove the pushed pin ~100 mm on (it had been free since 8.5 s)
    if is_graspable(0, poses, gs) and all(is_graspable(k + 1, poses, g) for k in need):
        return "graspable", gap
    return None, gap


@dataclass
class Push:
    pin: int
    target: np.ndarray
    score: float
    n_left: int


# ---- pivot about the head (user 2026-11-25: rotating a pin should be an option when it is cheaper). The shank hangs 1 mm
# above the table and the head carries the pin, so a sideways push on the shank end swings the pin about the head; the
# tip travels ARM x |angle| (head centre -> shank end, 29 mm).
ARM = HEAD_C - (SHANK_C - SHANK_H[0])


def pivot_pose(p, dyaw):
    """pose of pin p rotated by dyaw about its head centre."""
    x, y, yaw = p
    c, s = math.cos(yaw), math.sin(yaw)
    hc = np.array([x + c * HEAD_C, y + s * HEAD_C])
    cr, sr = math.cos(dyaw), math.sin(dyaw)
    o = np.array([x, y]) - hc
    o = hc + np.array([cr * o[0] - sr * o[1], sr * o[0] + cr * o[1]])
    return np.array([o[0], o[1], yaw + dyaw])


def is_pivot(p, t, tol=0.003):
    """t is (close to) a pivot of p about its head: the head centre stays and the yaw changes > ~6 deg."""
    if SHAPE is not None:
        return False
    dyaw = math.atan2(math.sin(t[2] - p[2]), math.cos(t[2] - p[2]))
    return abs(dyaw) > 0.1 and np.linalg.norm(pivot_pose(p, dyaw)[:2] - np.asarray(t[:2])) < tol


def access_rot_ok(p, dyaw, poses, i, access=0.025, tool_r=0.004, side=0.002):
    """The pusher must reach the shank end from the side opposite the swing: a strip (length `access`, half width
    tool_r + side) beside the shank end, along the swing direction, free of other pins (same rule as access_ok)."""
    x, y, yaw = p
    c, s = math.cos(yaw), math.sin(yaw)
    e = np.array([x, y]) + (SHANK_C - SHANK_H[0] + tool_r) * np.array([c, s])   # tip centre near the shank end
    v = math.copysign(1.0, dyaw) * np.array([-s, c]) * (1 if ARM > 0 else -1)
    # the shank end moves along -axis x dyaw: its velocity is dyaw x r with r = shank end - head centre (along -axis)
    v = -v
    ctr = e - v * (SHANK_H[1] + tool_r + access / 2)
    strip = rect(ctr[0], ctr[1], access / 2, tool_r + side, math.atan2(v[1], v[0]))
    O = _pin_quads([pp for j, pp in enumerate(poses) if j != i and np.linalg.norm(np.asarray(pp[:2]) - ctr) < NEAR])
    return len(O) == 0 or bool((poly_dist_matrix(strip[None], O) > 0).all())


def rot_path_clear(i, p, dyaw, poses, clear=0.002, step=math.radians(5)):
    """the swept footprint of the pivot keeps min(clear, start gap) - 0.5 mm from every other pin (as path_clear)."""
    need = min(clear, min_pin_dist(i, poses)) - 0.0005
    n = max(2, int(abs(dyaw) / step) + 1)
    for a in np.linspace(0, 1, n)[1:]:
        if min_pin_dist(i, poses[:i] + [pivot_pose(p, a * dyaw)] + poses[i + 1:]) < need:
            return False
    return True


def leg_ok(i, p, t, poses, tool_r=0.004):
    """tool access + clear sweep for one leg: a pivot (is_pivot) or a straight push."""
    if is_pivot(p, t):
        dyaw = math.atan2(math.sin(t[2] - p[2]), math.cos(t[2] - p[2]))
        return access_rot_ok(p, dyaw, poses, i, tool_r=tool_r) and rot_path_clear(i, p, dyaw, poses)
    return access_ok(p, t, poses, i, tool_r=tool_r) and path_clear(i, p, t, poses) and close_start_ok(i, p, t, poses)


def access_ok(p, target, poses, i, access=0.025, tool_r=0.004, head_only=True, side=0.002):
    # tool_r: pusher tip radius from the tool calibration (tool_tip.yaml "radius"), not a fixed screwdriver value
    """The pusher must reach the side of pin i opposite the push direction: a strip of length `access` and width
    2 * (tool_r + side) behind the pin must be free of other pins (side 2 mm; 4 mm = the sampler's clearance left
    1-push plans with 4-5 pins blocked on 3 of 4 real scans although the robot did such pushes). head_only (default): behind the HEAD, with the pin's
    own shank also an obstacle - C3 may only touch the head (sample_parts=(0,), pinpush_1134); the whole-outline
    check let pinpush_1345 push 1 pick a push whose head side was blocked by a neighbour: C3 found no contact spot
    and waited 120 s."""
    d = np.asarray(target[:2]) - np.asarray(p[:2])
    n = np.linalg.norm(d)
    if n < 1e-6:
        return True
    d /= n
    yaw = math.atan2(d[1], d[0])
    if head_only and SHAPE is None:
        H, S = pin_polys(p)
        hc = H.mean(0)
        back = ((H - hc) @ (-d)).max()
        c = hc - d * (back + access / 2)
        own = [S]
    else:
        P = np.concatenate(pin_polys(p))
        back = (P - p[:2]) @ (-d)
        c = np.asarray(p[:2]) - d * (back.max() + access / 2)
        own = []
    strip = rect(c[0], c[1], access / 2, tool_r + side, yaw)
    O = _pin_quads([pp for j, pp in enumerate(poses) if j != i and np.linalg.norm(np.asarray(pp[:2]) - c) < NEAR])
    if own:
        O = np.concatenate([O.reshape(-1, 4, 2), np.array(own)]) if len(O) else np.array(own)
    return len(O) == 0 or bool((poly_dist_matrix(strip[None], O) > 0).all())


# kinematic reach (2026-11-20, pinpush_1232: a push towards the robot folded the elbow to 0.12 rad from joint 4's limit,
# watchdog abort; a fixed x_min cost pins in the e2e sim): scripts/real/reach_map.py precomputes the FR3's best joint
# margin (over hand yaws) with the pusher at push height on a table grid; a push target must have >= REACH_MARGIN or at
# least the margin of the pin's current spot (pins already in a tight spot may still be pushed out of it).
# DECLUTTER_REACH_MAP="" switches it off.
# close-start rule (src-f1, 2026-11-20, pinpush_1549: 5 of 14 pushes ended on the neighbour guard within 0.2-0.9 s, their
# pins STARTED 1.7-1.9 mm from a neighbour; the guard limit is min(1.5 mm, start gap - 1 mm)): a pin starting closer than
# CLOSE_START [m] to another pin may only be pushed if the push opens that gap within its first CLOSE_START of travel.
# 0 = off.
CLOSE_START = float(os.environ.get("DECLUTTER_CLOSE_START", "0"))
# neighbour guard for pins that START close (src-f1, 2026-11-20, pinpush_1549 pushes 4 / 7 / 10: start gap 1.7-1.9 mm,
# the planned push opened the gap, yet the guard (start gap - 1 mm = 0.7-0.9 mm) tripped within 0.2-0.5 s on ~1 mm tracker
# jitter / the first-touch rotation): for start gaps below guard + 1 mm trip only below GUARD_CLOSE [m] (near real
# contact; tracker swaps and contacts read ~0 mm and are still caught). 0 = off (start gap - 1 mm as before).
GUARD_CLOSE = float(os.environ.get("DECLUTTER_GUARD_CLOSE", "0"))
REACH_MARGIN = float(os.environ.get("DECLUTTER_REACH_MARGIN", "0.15"))   # e2e: off 125/125, 0.15 119, 0.20 118 (sim has no arm)
_REACH = {}


def reach_map_path(path=None):
    """the reach map file: explicit path (per object, s1_planner.PlanPushGoalSetter), else $DECLUTTER_REACH_MAP, else the
    pin map in config/; "" = no map."""
    if path is not None:
        return path
    return os.environ.get("DECLUTTER_REACH_MAP", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config",
                                                             "reach_map_pin.npz"))


def reach_margin(x, y, path=None):
    """bilinear lookup of the reach map [rad of joint margin]; +inf without a map. Cached per file path (several objects
    with their own maps in one process)."""
    f = reach_map_path(path)
    if f not in _REACH:
        if f and not os.path.exists(f):
            # 2026-12-10: a missing map used to switch the reach check off silently (Euler runs whose config set no
            # map: the default path was not synced); a configured map that is not there is now an error
            raise FileNotFoundError(f"reach map {f} does not exist (DECLUTTER_REACH_MAP= / path '' to run without)")
        _REACH[f] = None
        if f:
            d = np.load(f)
            _REACH[f] = dict(m=d["margin"], xs=d["xs"], ys=d["ys"])
    R = _REACH[f]
    if R is None:
        return math.inf
    M = R["m"]
    xs, ys = R["xs"], R["ys"]
    i = int(np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2))
    j = int(np.clip(np.searchsorted(ys, y) - 1, 0, len(ys) - 2))
    tx = float(np.clip((x - xs[i]) / (xs[i + 1] - xs[i]), 0, 1))
    ty = float(np.clip((y - ys[j]) / (ys[j + 1] - ys[j]), 0, 1))
    return float((1 - tx) * (1 - ty) * M[i, j] + tx * (1 - ty) * M[i + 1, j] + (1 - tx) * ty * M[i, j + 1]
                 + tx * ty * M[i + 1, j + 1])


REACH_START = float(os.environ.get("DECLUTTER_REACH_START", "0.15"))   # 0 = off


def reach_ok(p, t, path=None):
    """push target t (from pin pose p) kinematically fine: margin >= REACH_MARGIN or not worse than at p.
    2026-12-01 (pinpush_1829 push 7: a pin 0.33 m from the base pushed outward; the runner's start / look pose 25-30 mm
    behind it had joint-4 margin 0.08-0.10 rad and the watchdog aborted at 0.12 before C3 started): the tool must also
    reach the spot BEHIND the pin (its outline's back + the 25 mm access strip, along the push) with >= REACH_START."""
    mt = reach_margin(t[0], t[1], path)
    if not (mt >= REACH_MARGIN or mt >= reach_margin(p[0], p[1], path) - 1e-9):
        return False
    if REACH_START > 0:
        d = np.asarray(t[:2], float) - np.asarray(p[:2], float)
        n = float(np.linalg.norm(d))
        if n > 1e-6:
            d = d / n
            back = float(((np.concatenate(pin_polys(p)) - np.asarray(p[:2], float)) @ (-d)).max())
            st = np.asarray(p[:2], float) - d * (back + 0.025)
            if reach_margin(float(st[0]), float(st[1]), path) < REACH_START:
                return False
    return True


# a pin left blocked must cost more than the pushes that free it (2026-11-20: at 100 per pin "do nothing" (400) beat a
# 4-push greedy plan freeing all 4 pins (635): the planner stopped with pins blocked, e2e 3 of 12 runs)
W_LEFT = 1000.0
W_IN = float(os.environ.get("DECLUTTER_W_IN", "120"))   # inner-pin cost (user 2026-11-20): innermost pin = 3 extra pushes (c_push 40)


def inner_cost(poses, i, w_in=W_IN, target=None):
    """w_in * depth of pin i in the cluster: 0 for the outermost pin, w_in for a pin at the centroid
    (depth = 1 - r_i / r_max, r = distance to the centroid of all pins). User 2026-11-20: "a high cost on pushing pins
    on the inside first ... then potentially the pins on the inside become graspable because of that anyway" -
    soft, not a hard order (pinpush_1016: the centre pin pushed 10 cm through the pile failed twice)."""
    if w_in <= 0 or len(poses) < 2:
        return 0.0
    c = np.mean([np.asarray(p, float)[:2] for p in poses], 0)
    r = [float(np.linalg.norm(np.asarray(p, float)[:2] - c)) for p in poses]
    d = 1.0 - r[i] / max(max(r), 1e-6)
    if target is not None:
        # ... and pushing a pin INTO the pile costs like pushing a pin that sits there (pinpush_1244 push 5: an edge pin
        # pushed 5 cm back towards the centre, 64 -> 24 mm from the centroid; its outward pushes were all blocked)
        rt = float(np.linalg.norm(np.asarray(target, float)[:2] - c))
        d = max(d, 1.0 - min(rt, max(r)) / max(max(r), 1e-6))
    return w_in * d


# DECLUTTER_MAX_PUSH [m] (src-pa 2026-12-03, opt-in): longest planned push. Robot fit (pin_plan REALISTIC note): a pin
# covers a median 42 % of the planned distance; the 70-100 mm pushes through the cluster (pinpush_1114_2, 1138) are
# the ones that ended in neighbour contact / landings. Default: no cap (unchanged).
MAX_PUSH = float(os.environ.get("DECLUTTER_MAX_PUSH", "inf"))
# PUSH RISK (src-pa 2026-12-03; ANALYSIS only, e.g. plan_mode_eval.py): P(the robot push fails: neighbour stop /
# abort / no graspable stop) from a logistic model fitted on 508 robot pushes (scripts/real/push_risk_fit.py ->
# push_risk.json; held-out 12-03 AUC 0.97; strongest single feature the min gap to other pins ALONG the push path,
# AUC 0.99; fail 54-79 % below 4 mm vs 20 % above 15 mm; depth in the cluster alone AUC 0.59). As a planner cost
# (DECLUTTER_W_RISK) it changed few plans on 131 scans and was removed (user 2026-12-03).
_RISK = None


def push_risk_features(poses, i, t, step=0.004):
    """[gap mm, n10, depth, path mm, length mm, outward] as push_risk_fit.features."""
    p = np.asarray(poses[i], float)
    t = np.asarray(t, float)
    others = [j for j in range(len(poses)) if j != i]
    gaps = [min_pin_dist(0, [p, poses[j]]) for j in others] or [1.0]
    cen = np.mean([np.asarray(q, float)[:2] for q in poses], 0)
    r = [float(np.linalg.norm(np.asarray(q, float)[:2] - cen)) for q in poses]
    depth = 1.0 - r[i] / max(max(r), 1e-6)
    L = float(np.linalg.norm(t[:2] - p[:2]))
    path = 1.0
    for a in np.linspace(0, 1, max(2, int(L / step) + 1))[1:]:
        q = (1 - a) * p + a * t
        if others:
            path = min(path, min(min_pin_dist(0, [q, poses[j]]) for j in others))
    rad, d = p[:2] - cen, t[:2] - p[:2]
    outward = float(rad @ d / max(np.linalg.norm(rad) * np.linalg.norm(d), 1e-9))
    return np.array([min(40.0, 1e3 * min(gaps)), float(sum(1 for x in gaps if x < 0.010)), depth, min(40.0, 1e3 * path),
                     1e3 * L, outward])


def push_risk(poses, i, t):
    global _RISK
    if _RISK is None:
        import json as _json
        m = _json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "push_risk.json")))
        _RISK = (np.array(m["mu"]), np.array(m["sd"]), np.array(m["w"]), list(m.get("use", range(6))))
    mu, sd, w, use = _RISK
    z = (push_risk_features(poses, i, t)[use] - mu) / sd
    return float(1.0 / (1.0 + np.exp(-(w[0] + z @ w[1:]))))




def plan_push(poses, g: Gripper = Gripper(), reach=((0.30, 0.70), (-0.35, 0.35)), radii=(0.03, 0.05, 0.07, 0.10),
              n_dir=24, yaw_opts=(0.0, math.radians(30), -math.radians(30)), w_yaw=10.0, why=None, avoid=(),
              movable=None, tool_r=0.004, select="score", keep_free=False, w_out=0.5, w_dir=20.0, w_sep=0.0,
              r_cap=0.03, w_in=W_IN, landing=None, n_land=16, landing_yaw="target", collect=None, path_check=True,
              reach_map=None):
    """Best single push (greedy). Returns None when every pin is already graspable (done) or no valid push exists.
    reach_map: reach-map file for this object (None = $DECLUTTER_REACH_MAP / the pin map; "" = no map).
    why: a dict -> filled with rejection counts per reason (diagnose dead ends).
    avoid: [(pin, target_xy)] pushes that already failed (timed out without progress): targets within 15 mm of one
    are skipped for that pin, so the loop tries the next best push instead of repeating it (blind run: 3 x the same).
    movable: indices that may be pushed (None = all); the others are obstacles only (e.g. pins outside the robot's push
    region, 2026-11-17).
    tool_r: pusher tip radius [m] (from the tool calibration; the tool is swappable).
    select: "score" = every candidate pin, best score; "centroid" (user design 2026-11-17) = only the not-yet-graspable
    pin furthest from the cluster centroid (next furthest if it has no valid push).
    keep_free: reject targets that make an already graspable pin ungraspable (hard rule instead of the score).
    select "hybrid" (greedy + centroid, 2026-11-17): the greedy score plus two centroid terms that break near-ties without
    overriding "pins left" (100 per pin): w_out * (how much closer to the centroid than the outermost candidate) [per mm]
    = peel from the outside; w_dir * (1 - cos(push direction, outward radial)) = push away from the pile, not into it.
    w_sep (user's separation term, any select): subtract w_sep * sum_j min(gap(target, pin j), r_cap) [per mm] - reward
    for moving the pushed pin away from ALL others, capped at r_cap (spread until graspable, not infinitely).
    landing_yaw: "target" (default) = yaw residual relative to the target yaw; "progress" (src-f1 2026-11-27) = relative
    to start yaw + travelled fraction x planned yaw change (residual files with "yaw_mode": "progress").
    landing (opt-in, src-f1 2026-11-26): measured landing residuals [(along, across, dyaw)] of the pushed pin vs its
    target, in the push frame (Isaac declutter pushes: they stop ~2.7 mm short inside pos_tol, +-2 mm across, ~22 deg
    yaw). "Pins left" in the score becomes its EXPECTATION over n_land residuals (same draws for every candidate), so
    targets that are graspable only by a hair (62-69 % of the pushes that freed fewer pins than planned) lose to ones
    that stay graspable where the pin really lands.
    collect (opt-in, 2026-12-08 planner integration): a list -> every valid candidate that counts as progress is appended
    as a Push (the caller re-ranks them, declutter_rollout.plan_push_rollout). path_check=False drops the hard
    path_clear test (the rollout prices the path instead). Defaults: unchanged."""
    if SHAPE is not None and tuple(radii) == _PIN_RADII:
        radii = SHAPE["radii"]
    if select == "centroid":
        P = [np.asarray(p, float) for p in poses]
        ok0 = graspable(P, g)
        if all(ok0):
            return None
        cen = np.mean([p[:2] for p in P], 0)
        order = sorted((i for i in range(len(P)) if not ok0[i] and (movable is None or i in movable)),
                       key=lambda i: -np.linalg.norm(P[i][:2] - cen))
        for i in order:
            pu = plan_push(P, g, reach, radii, n_dir, yaw_opts, w_yaw, why, avoid, [i], tool_r, "score", keep_free,
                           w_out, w_dir, w_sep, r_cap, landing=landing, n_land=n_land, landing_yaw=landing_yaw)
            if pu is not None:
                return pu
        return None
    why = {} if why is None else why
    poses = [np.asarray(p, float) for p in poses]
    cen = np.mean([p[:2] for p in poses], 0)
    r_max = max(float(np.linalg.norm(p[:2] - cen)) for p in poses)
    ok = graspable(poses, g)
    if all(ok):
        return None
    n_bad0 = ok.count(False)
    best = None
    land = None
    if landing is not None and len(landing):
        L = np.asarray(landing, float)
        land = L[np.random.default_rng(0).integers(len(L), size=n_land)] if len(L) > n_land else L
    for i, p in enumerate(poses):
        if movable is not None and i not in movable:
            continue
        # candidates: ungraspable pins, and pins whose removal would free another pin (blockers)
        if ok[i]:
            rest = poses[:i] + poses[i + 1:]
            ok_rest = graspable(rest, g)
            freed = sum(1 for k, j in enumerate([j for j in range(len(poses)) if j != i]) if not ok[j] and ok_rest[k])
            if freed == 0:
                continue
        c_in = inner_cost(poses, i, w_in)
        for r in radii:
            if r > MAX_PUSH + 1e-9:
                continue
            for th in np.linspace(0, 2 * math.pi, n_dir, endpoint=False):
                for dy in yaw_opts:
                    t = np.array([p[0] + r * math.cos(th), p[1] + r * math.sin(th), p[2] + dy])
                    if any(j == i and np.linalg.norm(t[:2] - np.asarray(txy)) < 0.015 for j, txy in avoid):
                        why["failed before"] = why.get("failed before", 0) + 1
                        continue
                    if not (reach[0][0] <= t[0] <= reach[0][1] and reach[1][0] <= t[1] <= reach[1][1]):
                        why["reach"] = why.get("reach", 0) + 1
                        continue
                    if not reach_ok(p, t, reach_map):
                        why["joint margin"] = why.get("joint margin", 0) + 1
                        continue
                    new = poses[:i] + [t] + poses[i + 1:]
                    for name, bad in (("overlap", lambda: min_pin_dist(i, new) < g.margin),
                                      ("not graspable at target", lambda: not is_graspable(i, new, g)),
                                      ("no tool access", lambda: not access_ok(p, t, poses, i, tool_r=tool_r)),
                                      ("path blocked", lambda: path_check and not path_clear(i, p, t, poses)),
                                      ("close start", lambda: not close_start_ok(i, p, t, poses))):
                        if bad():
                            why[name] = why.get(name, 0) + 1
                            break
                    else:
                        name = None
                    if name is not None:
                        continue
                    ok_new = graspable(new, g, only=[j for j in near(new, [p[:2], t[:2]]) if j != i], prev=ok)
                    ok_new[i] = True
                    if keep_free and any(ok[j] and not ok_new[j] for j in range(len(poses))):
                        why["breaks a free pin"] = why.get("breaks a free pin", 0) + 1
                        continue
                    n_left = ok_new.count(False)
                    n_left_s = float(n_left)
                    if land is not None:
                        u = np.array([math.cos(th), math.sin(th)])
                        w = np.array([-u[1], u[0]])
                        acc = 0
                        dist = math.hypot(t[0] - p[0], t[1] - p[1])
                        for al, ac, dyl in land:
                            # a residual measured on a longer push can stop short by more than this push's length;
                            # the pin cannot end up behind its start (C3+ FIX misses: ~40 mm short, 16 % of pushes)
                            al = max(al, -dist)
                            if landing_yaw == "progress":
                                # yaw residual relative to the rotation DONE so far: a pin that stopped short has turned
                                # only that fraction of the planned yaw change (a miss does not rotate the pin in place)
                                sp = min(max((dist + al) / dist, 0.0), 1.0) if dist > 1e-9 else 1.0
                                yl = p[2] + sp * ((t[2] - p[2] + math.pi) % (2 * math.pi) - math.pi) + dyl
                            else:
                                yl = t[2] + dyl
                            tl = np.array([t[0] + al * u[0] + ac * w[0], t[1] + al * u[1] + ac * w[1], yl])
                            new_l = poses[:i] + [tl] + poses[i + 1:]
                            ok_l = graspable(new_l, g, only=near(new_l, [p[:2], tl[:2]]), prev=ok)
                            acc += ok_l.count(False)
                        n_left_s = acc / len(land)
                    score = 100.0 * n_left_s + 1e3 * r + w_yaw * abs(dy) + inner_cost(poses, i, w_in, target=t)
                    if select == "hybrid":
                        rad = p[:2] - cen
                        rn = float(np.linalg.norm(rad))
                        out_cos = float(np.cos(th) * rad[0] + np.sin(th) * rad[1]) / rn if rn > 1e-6 else 1.0
                        score += w_out * 1e3 * (r_max - rn) + w_dir * (1.0 - out_cos)
                    if w_sep > 0:
                        A_ = pin_polys(t)
                        score -= w_sep * 1e3 * sum(min(r_cap, min(poly_dist(a_, b_) for a_ in A_ for b_ in pin_polys(q_)))
                                                   for j_, q_ in enumerate(poses) if j_ != i)
                    why["valid"] = why.get("valid", 0) + 1
                    if n_left < n_bad0 or not ok[i]:
                        if collect is not None:
                            collect.append(Push(i, t, score, n_left))
                        if best is None or score < best.score:
                            best = Push(i, t, score, n_left)
    return best


def _replay(P0, steps):
    """poses after applying [(pin, target, cost)] steps to P0."""
    Q = list(P0)
    for i, t, _ in steps:
        Q[i] = t
    return Q


@dataclass
class SearchState:
    poses: list
    clr: np.ndarray                  # grasp clearance per pin [m]
    steps: list                      # [(pin, target, step cost)]
    g_cost: float                    # accumulated push cost


def _state_terms(clr, g):
    n_left = int((clr < g.margin).sum())
    deficit = float(np.clip(g.margin - clr, 0, g.margin).sum())
    return n_left, deficit


def plan_search(poses, g: Gripper = Gripper(), reach=((0.30, 0.70), (-0.35, 0.35)), movable=None, tool_r=0.004,
                radii=(0.015, 0.03, 0.05, 0.07), n_dir=16, yaw_opts=(0.0, math.radians(30), -math.radians(30)),
                c_push=40.0, w_len=1e3, w_yaw=10.0, w_left=W_LEFT, w_sep=1.0, r_cap=0.03, w_def=2.0,
                depth=6, beam=6, keep=40, loose_clear=0.002, time_budget=60.0, why=None, w_in=W_IN, avoid=(),
                c_cont=None, c_turn=None, cont_cos=0.7, rot_opts=()):
    """Multi-push declutter plan (user, 2026-11-19: "make it graspable with the most optimal solution according to our
    cost - perhaps 2 moves are better"). Beam search over push SEQUENCES; an intermediate push only has to be legal
    (target >= loose_clear from every pin or no closer than it already was, tool access, path clear), it does not have
    to make a pin graspable by itself (plan_push's one-move rule fails on dense cores, pinpush_1321: 4 pins blocked, 0
    valid single pushes).
      cost = sum over pushes (c_push + w_len * length [m] + w_yaw * |rotation| - w_sep * sum_j min(gap_j, r_cap) [mm])
             + w_left * pins not graspable at the end
    The beam is ranked by cost + w_def * clearance deficit [mm] (sum over pins of how far each is short of the margin):
    the deficit is the gradient that makes loosening pushes look like progress. Returns (steps [Push], cost, info)
    for the best sequence found (possibly empty), or ([], None, info) if nothing improves on doing nothing.
    Same-pin sequences (user 2026-11-25, pinpush_0931: two pushes of #0 with three other pins in between): c_push is the
    cost of a NEW approach (look pose, start, descent: ~16 s on the robot). A push of the pin the previous step pushed
    costs c_cont instead when its direction is within acos(cont_cos) of the previous one (the tip is already behind the
    pin), else c_turn (a local repositioning around the pin, no new approach). None = c_push (old behaviour)."""
    t_start = time.time()
    why = {} if why is None else why
    P0 = [np.asarray(p, float) for p in poses]
    n = len(P0)
    clr0 = np.array([grasp_clearance(i, P0, g)[0] for i in range(n)])
    n_left0, def0 = _state_terms(clr0, g)
    if n_left0 == 0:
        return [], 0.0, dict(n_left=0, expanded=0, t=0.0)

    def final_cost(st):
        return st.g_cost + w_left * _state_terms(st.clr, g)[0]

    def rank(st):
        nl, de = _state_terms(st.clr, g)
        return st.g_cost + w_left * nl + w_def * 1e3 * de

    root = SearchState(P0, clr0, [], 0.0)
    best, best_cost = root, final_cost(root)
    frontier, expanded = [root], 0
    for _ in range(depth):
        children = []
        for st in frontier:
            if time.time() - t_start > time_budget:
                why["time budget"] = why.get("time budget", 0) + 1
                break
            expanded += 1
            P, clr = st.poses, st.clr
            bad = [i for i in range(n) if clr[i] < g.margin]
            if not bad:
                continue
            cand_pins = sorted({i for i in range(n) if (movable is None or i in movable) and
                                (i in bad or any(np.linalg.norm(P[i][:2] - P[b][:2]) < NEAR for b in bad))})
            # stage 1: cheap checks + the pushed pin's own clearance as a quick score
            quick = []
            for i in cand_pins:
                gap0 = min_pin_dist(i, P)
                for r in radii:
                    if r > MAX_PUSH + 1e-9:
                        continue
                    for th in np.linspace(0, 2 * math.pi, n_dir, endpoint=False):
                        for dy in yaw_opts:
                            t = np.array([P[i][0] + r * math.cos(th), P[i][1] + r * math.sin(th), P[i][2] + dy])
                            if not (reach[0][0] <= t[0] <= reach[0][1] and reach[1][0] <= t[1] <= reach[1][1]):
                                why["reach"] = why.get("reach", 0) + 1
                                continue
                            if not reach_ok(P[i], t):
                                why["joint margin"] = why.get("joint margin", 0) + 1
                                continue
                            new = P[:i] + [t] + P[i + 1:]
                            if min_pin_dist(i, new) < min(loose_clear, gap0 - 0.0005):
                                why["overlap"] = why.get("overlap", 0) + 1
                                continue
                            quick.append((-grasp_clearance(i, new, g)[0] + 1e-3 * r, i, t, r, dy))
                for dy in rot_opts:                      # pivots about the head (tip travel ARM x |dy|)
                    t = pivot_pose(P[i], dy)
                    if not (reach[0][0] <= t[0] <= reach[0][1] and reach[1][0] <= t[1] <= reach[1][1]):
                        continue
                    new = P[:i] + [t] + P[i + 1:]
                    if min_pin_dist(i, new) < min(loose_clear, gap0 - 0.0005):
                        why["overlap"] = why.get("overlap", 0) + 1
                        continue
                    quick.append((-grasp_clearance(i, new, g)[0] + 1e-3 * ARM * abs(dy), i, t, None, dy))
            quick.sort(key=lambda q: q[0])
            # stage 2: the best `keep` (plus every candidate that frees its pin) get the full checks + all clearances
            for q_, i, t, r, dy in [q for k, q in enumerate(quick) if k < keep or -q[0] >= g.margin][:3 * keep]:
                if r is None:                            # pivot
                    if not access_rot_ok(P[i], dy, P, i, tool_r=tool_r):
                        why["no tool access (pivot)"] = why.get("no tool access (pivot)", 0) + 1
                        continue
                    if not rot_path_clear(i, P[i], dy, P):
                        why["pivot blocked"] = why.get("pivot blocked", 0) + 1
                        continue
                else:
                    if not access_ok(P[i], t, P, i, tool_r=tool_r):
                        why["no tool access"] = why.get("no tool access", 0) + 1
                        continue
                    if not path_clear(i, P[i], t, P):
                        why["path blocked"] = why.get("path blocked", 0) + 1
                        continue
                    if not close_start_ok(i, P[i], t, P):
                        why["close start"] = why.get("close start", 0) + 1
                        continue
                if any(j == i and np.linalg.norm(t[:2] - np.asarray(txy)) < 0.015 for j, txy in avoid):
                    why["failed before"] = why.get("failed before", 0) + 1     # same semantics as plan_push's avoid
                    continue
                new = P[:i] + [t] + P[i + 1:]
                clr_n = clr.copy()
                for j in near(new, [P[i][:2], t[:2]]):
                    clr_n[j] = grasp_clearance(j, new, g)[0]
                sep = 0.0
                if w_sep > 0:
                    A_ = _pin_quads([t])
                    O_ = [q for j, q in enumerate(new) if j != i]
                    if O_:
                        d_ = poly_dist_matrix(A_, _pin_quads(O_)).reshape(2, len(O_), 2).min(axis=(0, 2))
                        sep = float(np.minimum(d_, r_cap).sum())
                c0 = c_push
                if st.steps and st.steps[-1][0] == i and (c_cont is not None or c_turn is not None):
                    pi_, pt_ = st.poses[i], None
                    for k_ in range(len(st.steps) - 1, -1, -1):          # start of the previous leg of this pin
                        if st.steps[k_][0] != i:
                            break
                        pt_ = k_
                    prev_from = (P0 if pt_ == 0 else _replay(P0, st.steps[:pt_]))[i] if pt_ is not None else pi_
                    d1 = np.asarray(pi_[:2]) - np.asarray(prev_from[:2])
                    d2 = t[:2] - np.asarray(pi_[:2])
                    cs_ = float(d1 @ d2 / (np.linalg.norm(d1) * np.linalg.norm(d2) + 1e-12))
                    if r is None or is_pivot(prev_from, pi_):
                        cs_ = -1.0                       # pivot <-> push: the tip changes side (local repositioning)
                    c0 = (c_cont if c_cont is not None else c_push) if cs_ >= cont_cos else \
                        (c_turn if c_turn is not None else c_push)
                travel = (w_len * ARM * abs(dy)) if r is None else (w_len * r + w_yaw * abs(dy))
                c = c0 + travel - w_sep * 1e3 * sep + inner_cost(st.poses, i, w_in, target=t)
                ch = SearchState(new, clr_n, st.steps + [(i, t, c)], st.g_cost + c)
                children.append(ch)
                fc = final_cost(ch)
                if fc < best_cost - 1e-9:
                    best, best_cost = ch, fc
        if not children:
            break
        children.sort(key=rank)
        # diversity: at most 2 children per (first pin, pin of this step) so the beam is not one idea 6 times
        frontier, seen = [], {}
        for ch in children:
            key = (ch.steps[0][0], ch.steps[-1][0])
            if seen.get(key, 0) < 2:
                frontier.append(ch)
                seen[key] = seen.get(key, 0) + 1
            if len(frontier) >= beam:
                break
        if all(_state_terms(ch.clr, g)[0] == 0 for ch in frontier[:1]):
            break                                              # the best-ranked sequence already frees every pin
    nl, de = _state_terms(best.clr, g)
    steps = [Push(i, t, c, 0) for i, t, c in best.steps]
    # n_left after each step (for the logs / plan.json)
    Q = list(P0)
    for k, (i, t, c) in enumerate(best.steps):
        Q[i] = t
        steps[k].n_left = int(sum(not x for x in graspable(Q, g)))
    return steps, best_cost, dict(n_left=nl, deficit_mm=1e3 * de, expanded=expanded, t=time.time() - t_start,
                                  n_left0=n_left0)


def sequence_cost(poses, steps, g: Gripper = Gripper(), c_push=40.0, w_len=1e3, w_yaw=10.0, w_left=W_LEFT, w_sep=0.1,
                  r_cap=0.03, w_in=W_IN):
    """plan_search's total cost of a push sequence [(pin, target)] applied to poses (any planner's plan, so greedy and
    search plans compare on the same scale)."""
    Q = [np.asarray(p, float) for p in poses]
    c = 0.0
    for i, t in steps:
        t = np.asarray(t, float)
        r = float(np.linalg.norm(t[:2] - Q[i][:2]))
        dy = abs(math.atan2(math.sin(t[2] - Q[i][2]), math.cos(t[2] - Q[i][2])))
        c += inner_cost(Q, i, w_in, target=t)
        Q[i] = t
        sep = 0.0
        if w_sep > 0:
            O_ = [q for j, q in enumerate(Q) if j != i]
            if O_:
                d_ = poly_dist_matrix(_pin_quads([t]), _pin_quads(O_)).reshape(2, len(O_), 2).min(axis=(0, 2))
                sep = float(np.minimum(d_, r_cap).sum())
        c += c_push + w_len * r + w_yaw * dy - w_sep * 1e3 * sep
    return c + w_left * (len(Q) - sum(graspable(Q, g)))


def plan_sequence(poses, g: Gripper = Gripper(), max_pushes=20, **kw):
    """Greedy sequence assuming each push lands exactly (for planning / visualisation; the robot replans each time)."""
    poses = [np.asarray(p, float) for p in poses]
    seq = []
    for _ in range(max_pushes):
        pu = plan_push(poses, g, **kw)
        if pu is None:
            break
        seq.append(pu)
        poses[pu.pin] = pu.target
    return seq, poses, all(graspable(poses, g))
