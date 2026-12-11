"""Runner-driven first contact of the real-robot runner, sim-agnostic (2026-12-10; user: mirror the robot in S1).

A line-by-line port of scripts/real/push_c3plus_real.py (pins, --first-contact runner, --start-side push, --flat-push
on): the start point behind the pin head face that best opposes the push (or the fallbacks), and the approach moves
(up to the start height, over to the start, straight down to push height; min-jerk set-point lines with the runner's
move_to timing). Positions: world x, y; z above the table (planner frame). No ROS, no state.

  start_point(...)        -> (start_xy, info)            (push_c3plus_real.py lines ~1299-1395)
  approach_moves(...)     -> [(p_end, T, settle), ...]   (the three move_to calls of the runner)
  minjerk(p0, p1, T, t)   -> (p, v)                      (move_to's set-point profile, move_ff velocity)
"""
from __future__ import annotations

import math

import numpy as np

from ci_mpc_planner import declutter as DC

# robot runner defaults for pins (push_c3plus_real: --start-back 0.12 -> 0.04 and --start-z -1 -> 0.03 for pins,
# --start-head 0.025, --move-speed 0.06, --reach 0.25,0.80, flat-push descent speed 0.03)
START_BACK, START_Z, START_HEAD = 0.04, 0.03, 0.025
# retry ladder behind a head face as fractions of the standoff (user 2026-12-10): 25 mm -> 25 / 20 / 15 mm = the robot
# runner's fixed (start_head, 0.020, 0.015) exactly; smaller standoffs get proportionally smaller retries
HEAD_LADDER = (1.0, 0.8, 0.6)
MOVE_SPEED, DESCENT_SPEED, MOVE_SETTLE = 0.06, 0.03, 0.8
REACH = (0.25, 0.80)
HEAD_FACES = [((0.016, 0.0), (1.0, 0.0)), ((0.006, 0.005), (0.0, 1.0)), ((0.006, -0.005), (0.0, -1.0))]
# travel height rule (user 2026-12-11, vec tipping analysis: the rod travelled at 30 mm tip centre over 40 mm cubes,
# landed on their top faces and dragged them over): every travel move stays at least TRAVEL_CLEARANCE above the
# tallest object top of the scene (rod bottom = tip centre - rod radius), never below the configured height
TRAVEL_CLEARANCE = 0.010
ROD_RADIUS = 0.003184


def travel_z(kinds, base_z, rod_r=ROD_RADIUS, clearance=TRAVEL_CLEARANCE):
    """tip-centre height [m above the table] for travel moves over a scene with these body kinds ("pin", "os_<name>"):
    max(base_z, tallest top + rod_r + clearance). Returns base_z ITSELF (same float) when the rule does not raise it,
    so pin scenes (top 10 mm -> 23.2 mm < 30 mm) stay bit-identical."""
    from ci_mpc_planner.c3plus import object_set as OS
    from ci_mpc_planner.episode_rules import object_name
    if not kinds:
        return base_z
    need = max(OS.height(object_name(k)) for k in set(kinds)) + rod_r + clearance
    return need if need > base_z else base_z


def poly_gap(pt, P):
    """distance from point pt (xy) to convex polygon P (4 x 2); 0 inside (push_c3plus_real._poly_gap)."""
    e = np.roll(P, -1, 0) - P
    cr = e[:, 0] * (pt[1] - P[:, 1]) - e[:, 1] * (pt[0] - P[:, 0])
    if np.all(cr >= 0) or np.all(cr <= 0):
        return 0.0
    tt = np.clip(((pt - P) * e).sum(1) / (e * e).sum(1), 0, 1)
    return float(np.min(np.linalg.norm(P + tt[:, None] * e - pt, axis=1)))


def push_faces(kind, sample_parts=(), ee_radius=0.003184):
    """generalized approach faces (user 2026-12-10): the EXPOSED edges of the footprint rectangles (episode_rules.rects)
    of the parts C3+ samples on (cp.sample_parts; () = all). Exposure is probed at 7 interior points of each edge
    (1/8 .. 7/8): the pusher centre touching there (one pusher radius out along the normal) must lie outside every
    other part of the same object. A fully exposed edge gives its exact centre; a partly covered one gives one face per
    exposed run (its mean point). [(centre_xy, outward normal)] in the body frame, per part in the order
    +x, +y, -y, -x. Pin with sample_parts (0,) = the head = HEAD_FACES exactly (the back edge touches the shank)."""
    from ci_mpc_planner import episode_rules as ER
    R = ER.rects(kind)
    polys = [np.array([[cx - hx, cy - hy], [cx + hx, cy - hy], [cx + hx, cy + hy], [cx - hx, cy + hy]]) for cx, cy, hx, hy in R]
    out = []
    for i in (sample_parts or range(len(R))):
        cx, cy, hx, hy = R[i]
        for c_, n_, half_ in (((cx + hx, cy), (1.0, 0.0), hy), ((cx, cy + hy), (0.0, 1.0), hx),
                              ((cx, cy - hy), (0.0, -1.0), hx), ((cx - hx, cy), (-1.0, 0.0), hy)):
            t_dir = np.array([-n_[1], n_[0]])
            pts = [np.asarray(c_) + (k / 4.0 - 1.0) * half_ * t_dir for k in range(1, 8)]     # 1/8 .. 7/8 of the edge
            ok = [all(poly_gap(p_ + ee_radius * np.asarray(n_), polys[j]) > 1e-9 for j in range(len(R)) if j != i)
                  for p_ in pts]
            if all(ok):
                out.append((c_, n_))                                   # fully exposed: the exact edge centre
                continue
            run = []                                                   # partly covered: one face per exposed run
            for p_, o_ in zip(pts + [None], ok + [False]):
                if o_:
                    run.append(p_)
                elif run:
                    m_ = np.mean(run, axis=0)
                    out.append(((float(m_[0]), float(m_[1])), n_))
                    run = []
    return out


def _polys(kind, pose):
    """footprint polygons of a body (pins: declutter.pin_polys, bit-identical to the robot runner's)."""
    from ci_mpc_planner import episode_rules as ER
    return DC.pin_polys(pose) if ER.object_name(kind) == "pin" else ER._polys(kind, pose)


def start_point(box_xy, box_yaw, goal_xy, others, ee_radius, sample_clearance, ws_lo, ws_hi, reach=REACH,
                start_back=START_BACK, start_head=START_HEAD, head_ladder=HEAD_LADDER, kind="pin", other_kinds=None,
                sample_parts=None):
    """start xy of the runner's approach for a body of `kind` (default pin) at (box_xy, box_yaw) pushed toward goal_xy;
    others = poses (x, y, yaw) of the other bodies (kinds other_kinds, default pins). Faces: push_faces(kind,
    sample_parts); pins default to the head (0,) as the robot runner forces. The fallback back-off is at least the
    body's bounding radius + clearance + 5 mm (pins: 40 mm unchanged). Returns (start_xy, info dict(rule, back, dang,
    face_score, face_dist, head_faces))."""
    from ci_mpc_planner import episode_rules as ER
    box_xy = np.asarray(box_xy, float)
    goal_xy = None if goal_xy is None else np.asarray(goal_xy, float)
    is_pin = ER.object_name(kind) == "pin"
    if sample_parts is None or (is_pin and not sample_parts):
        sample_parts = (0,) if is_pin else ()
    faces = HEAD_FACES if is_pin and tuple(sample_parts) == (0,) else push_faces(kind, sample_parts, ee_radius)
    other_kinds = other_kinds or ["pin"] * len(others or [])
    own_polys = _polys(kind, (box_xy[0], box_xy[1], box_yaw))
    other_polys = [poly for o_, k_ in zip(others or [], other_kinds) for poly in _polys(k_, o_)]
    clr = ee_radius + sample_clearance
    start_back = max(start_back, ER._body_radius(kind) + clr + 0.005)
    ws_lo, ws_hi = np.asarray(ws_lo, float), np.asarray(ws_hi, float)

    def start_clear(xy):
        if own_polys and min(poly_gap(np.asarray(xy), P_) for P_ in own_polys) <= clr:
            return False
        return not other_polys or min(poly_gap(np.asarray(xy), P_) for P_ in other_polys) > 0.015

    info = dict(rule="base", back=start_back, dang=0, face_score=None, face_dist=None)
    u_ = box_xy / max(np.linalg.norm(box_xy), 1e-6)
    back = start_back
    if goal_xy is not None and np.linalg.norm(goal_xy - box_xy) > 0.01:          # side_push (pins)
        u_p = (goal_xy - box_xy) / np.linalg.norm(goal_xy - box_xy)
        found = None
        for dang in (0, 20, -20, 45, -45, 70, -70, 90, -90):
            c_, s_ = math.cos(math.radians(dang)), math.sin(math.radians(dang))
            u_t = np.array([c_ * u_p[0] - s_ * u_p[1], s_ * u_p[0] + c_ * u_p[1]])
            for b_ in np.arange(start_back, min(start_back, 0.05) - 0.0249, -0.005):
                s_p = box_xy - b_ * u_t
                r_p = float(np.linalg.norm(s_p))
                if np.all(s_p > ws_lo + 0.01) and np.all(s_p < ws_hi - 0.01) and reach[0] + 0.01 < r_p < reach[1] - 0.01 \
                        and start_clear(s_p):
                    found = (u_t, b_, dang)
                    break
            if found:
                break
        if found:
            u_, back = found[0], found[1]
            info.update(rule="push side", back=float(back), dang=found[2])
    if not start_clear(box_xy - back * u_):                                  # base side blocked: any clear direction
        for dang in range(0, 360, 15):
            c_, s_ = math.cos(math.radians(dang)), math.sin(math.radians(dang))
            u_t = np.array([c_ * u_[0] - s_ * u_[1], s_ * u_[0] + c_ * u_[1]])
            if start_clear(box_xy - back * u_t):
                u_ = u_t
                info.update(rule="any clear", dang=dang)
                break
    start = box_xy - back * u_
    if start_head > 0 and goal_xy is not None:                                  # behind a HEAD face
        d_ = goal_xy - box_xy
        d_ = d_ / max(np.linalg.norm(d_), 1e-9)
        cy_, sy_ = math.cos(box_yaw), math.sin(box_yaw)
        Rb_ = np.array([[cy_, -sy_], [sy_, cy_]])
        best_ = None
        reject = []
        for (fc_, fn_) in faces:
            c_w = box_xy + Rb_ @ np.asarray(fc_)
            n_w = Rb_ @ np.asarray(fn_)
            score_ = -float(n_w @ d_)
            if score_ < 0.3:
                reject.append("misaligned")
                continue
            why_ = None
            for dist_ in [round(f_ * start_head, 9) for f_ in head_ladder]:
                sp_ = c_w + dist_ * n_w
                td_ok = not other_polys or min(poly_gap(sp_, P_) for P_ in other_polys) > clr
                path_ok = all(min(poly_gap(c_w + (ee_radius + k_ * (dist_ - ee_radius) / 8) * n_w, P_)
                                  for P_ in other_polys) > ee_radius + 0.002 for k_ in range(9)) if other_polys else True
                if td_ok and path_ok:
                    back_ = float(c_w @ d_)          # non-pins: equal alignment -> the face furthest back along the push
                    if best_ is None or score_ > best_[0] + (1e-9 if not is_pin else 0.0) or \
                            (not is_pin and abs(score_ - best_[0]) <= 1e-9 and back_ < best_[4]):
                        best_ = (score_, sp_, n_w, dist_, back_)
                    why_ = "ok" if dist_ == round(head_ladder[0] * start_head, 9) else "ok closer"
                    break
                why_ = why_ or ("touch-down" if not td_ok else "path")      # the reason at the full standoff
            reject.append(why_)
        info["head_faces"] = reject                  # per head face: ok / misaligned / touch-down / path (neighbour)
        if best_ is not None:
            start = best_[1]
            info.update(rule="head face", face_score=float(best_[0]), face_dist=float(best_[3]))
    return np.asarray(start, float), info


def approach_moves(p_now, start_xy, z_push, start_z=START_Z, move_speed=MOVE_SPEED, descent_speed=DESCENT_SPEED,
                   settle=MOVE_SETTLE, p_meas=None):
    """the runner's three move_to calls from the set-point p_now (planner frame): up to max(z, start z) above the
    MEASURED pusher p_meas (runner: ee(); default p_now), over to the start at start z, down to push height (--flat-push
    on). [(p_end, T, settle)] with T = max(1.5, d / speed * 1.875), d from the previous set-point."""
    p0 = np.asarray(p_now, float)
    pm = p0 if p_meas is None else np.asarray(p_meas, float)
    targets = [(np.r_[pm[:2], max(pm[2], start_z)], move_speed), (np.r_[start_xy, start_z], move_speed),
               (np.r_[start_xy, z_push], descent_speed)]
    out, p = [], p0
    for p1, sp in targets:
        if start_z <= z_push + 0.001 and sp == descent_speed:
            continue                                                    # runner: descend only if start z > z_push
        T = max(1.5, float(np.linalg.norm(p1 - p)) / sp * 1.875)
        out.append((p1, T, settle))
        p = p1
    return out


def minjerk(p0, p1, T, t):
    """move_to's set-point at time t of a move of duration T: position and the min-jerk velocity (move_ff)."""
    u = min(1.0, max(0.0, t / T))
    h = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
    hd = (30 * u ** 2 - 60 * u ** 3 + 30 * u ** 4) / T if u < 1.0 else 0.0
    d = np.asarray(p1, float) - np.asarray(p0, float)
    return np.asarray(p0, float) + d * h, d * hd
