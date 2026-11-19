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
from dataclasses import dataclass

import numpy as np

NEAR = 0.075                                  # [m] pins farther apart than this cannot interact in the grasp check
HEAD_C, HEAD_H = 0.006, (0.010, 0.005)        # centre x, half extents (x along the axis, y)
SHANK_C, SHANK_H = -0.0135, (0.0095, 0.004)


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
    return [rect(x + c * HEAD_C, y + s * HEAD_C, *HEAD_H, yaw), rect(x + c * SHANK_C, y + s * SHANK_C, *SHANK_H, yaw)]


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


def grasp_clearance(i, poses, g: Gripper = Gripper()):
    """Best (largest) clearance over grasp candidates of pin i to all other pins; returns (clearance, grasp)."""
    # only pins whose centre is within NEAR can touch a finger footprint (pin half-length 25 mm + finger reach ~30 mm)
    pi = np.asarray(poses[i][:2])
    others = [q for j, p in enumerate(poses) if j != i and np.linalg.norm(np.asarray(p[:2]) - pi) < NEAR
              for q in pin_polys(p)]
    best = (-np.inf, None)
    for part, sl_max in (("head", g.slide),) + ((("shank", 0.0),) if g.shank_grasp else ()):
        hy = HEAD_H[1] if part == "head" else SHANK_H[1]
        if 2 * (hy + g.gap) > g.max_open:
            continue
        for sl in np.linspace(-sl_max, sl_max, 5) if sl_max > 0 else [0.0]:
            F = finger_polys(poses[i], part, sl, g)
            c = min((poly_dist(f, o) for f in F for o in others), default=np.inf)
            if c > best[0]:
                best = (c, (part, float(sl)))
    return best


def is_graspable(i, poses, g: Gripper = Gripper()):
    """Boolean version of grasp_clearance >= margin with early exits (planner hot path)."""
    pi = np.asarray(poses[i][:2])
    others = [q for j, p in enumerate(poses) if j != i and np.linalg.norm(np.asarray(p[:2]) - pi) < NEAR
              for q in pin_polys(p)]
    for part, sl_max in (("head", g.slide),) + ((("shank", 0.0),) if g.shank_grasp else ()):
        hy = HEAD_H[1] if part == "head" else SHANK_H[1]
        if 2 * (hy + g.gap) > g.max_open:
            continue
        for sl in ((0.0, -sl_max, sl_max, -sl_max / 2, sl_max / 2) if sl_max > 0 else (0.0,)):
            F = finger_polys(poses[i], part, sl, g)
            if all(poly_dist(f, o) >= g.margin for f in F for o in others):
                return True
    return False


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
    A = pin_polys(poses[i])
    pi = np.asarray(poses[i][:2])
    return min((poly_dist(a, b) for j, p in enumerate(poses) if j != i and np.linalg.norm(np.asarray(p[:2]) - pi) < NEAR
                for a in A for b in pin_polys(p)), default=np.inf)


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


def push_status(pin, others, g: Gripper = Gripper(), start_gap=None, stop_buffer=0.002, guard=0.0015, need=()):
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
      None        - keep pushing."""
    others = [np.asarray(o, float) for o in others]
    pin = np.asarray(pin, float)
    poses = [pin] + others
    gap = min_pin_dist(0, poses)
    lim = guard if start_gap is None else min(guard, start_gap - 0.001)
    if gap < lim:
        return "neighbour", gap
    gs = Gripper(**{**g.__dict__, "margin": g.margin + stop_buffer})
    if is_graspable(0, poses, gs) and all(is_graspable(k + 1, poses, gs) for k in need):
        return "graspable", gap
    return None, gap


@dataclass
class Push:
    pin: int
    target: np.ndarray
    score: float
    n_left: int


def access_ok(p, target, poses, i, access=0.025, tool_r=0.004):
    # tool_r: pusher tip radius from the tool calibration (tool_tip.yaml "radius"), not a fixed screwdriver value
    """The pusher must reach the side of pin i opposite the push direction: a strip of length `access` and width
    2 * tool_r + 4 mm behind the pin's footprint must be free of other pins."""
    d = np.asarray(target[:2]) - np.asarray(p[:2])
    n = np.linalg.norm(d)
    if n < 1e-6:
        return True
    d /= n
    yaw = math.atan2(d[1], d[0])
    # pin extent along -d: project the pin's corners
    P = np.concatenate(pin_polys(p))
    back = (P - p[:2]) @ (-d)
    c = np.asarray(p[:2]) - d * (back.max() + access / 2)
    strip = rect(c[0], c[1], access / 2, tool_r + 0.002, yaw)
    return all(poly_dist(strip, q) > 0 for j, pp in enumerate(poses)
               if j != i and np.linalg.norm(np.asarray(pp[:2]) - c) < NEAR for q in pin_polys(pp))


def plan_push(poses, g: Gripper = Gripper(), reach=((0.30, 0.70), (-0.35, 0.35)), radii=(0.03, 0.05, 0.07, 0.10),
              n_dir=24, yaw_opts=(0.0, math.radians(30), -math.radians(30)), w_yaw=10.0, why=None, avoid=(),
              movable=None, tool_r=0.004, select="score", keep_free=False, w_out=0.5, w_dir=20.0, w_sep=0.0,
              r_cap=0.03):
    """Best single push (greedy). Returns None when every pin is already graspable (done) or no valid push exists.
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
    for moving the pushed pin away from ALL others, capped at r_cap (spread until graspable, not infinitely)."""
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
                           w_out, w_dir, w_sep, r_cap)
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
        for r in radii:
            for th in np.linspace(0, 2 * math.pi, n_dir, endpoint=False):
                for dy in yaw_opts:
                    t = np.array([p[0] + r * math.cos(th), p[1] + r * math.sin(th), p[2] + dy])
                    if any(j == i and np.linalg.norm(t[:2] - np.asarray(txy)) < 0.015 for j, txy in avoid):
                        why["failed before"] = why.get("failed before", 0) + 1
                        continue
                    if not (reach[0][0] <= t[0] <= reach[0][1] and reach[1][0] <= t[1] <= reach[1][1]):
                        why["reach"] = why.get("reach", 0) + 1
                        continue
                    new = poses[:i] + [t] + poses[i + 1:]
                    for name, bad in (("overlap", lambda: min_pin_dist(i, new) < g.margin),
                                      ("not graspable at target", lambda: not is_graspable(i, new, g)),
                                      ("no tool access", lambda: not access_ok(p, t, poses, i, tool_r=tool_r)),
                                      ("path blocked", lambda: not path_clear(i, p, t, poses))):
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
                    score = 100.0 * n_left + 1e3 * r + w_yaw * abs(dy)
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
                        if best is None or score < best.score:
                            best = Push(i, t, score, n_left)
    return best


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
