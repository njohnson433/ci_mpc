"""Far-goal and clutter tasks for the Isaac C3+ rearrangement suite (2026-11-09).

Per seed: 8 box goals 25-32 cm from the start (0.5, 0) (combo_box: 18-27 cm, too short to fit an item between the
box start and a goal), any yaw, reset per goal (config D+far), and the same goals with free clutter bodies the planner
does not model (D+clutter; push_scene.add_objects clutter, PUSH_CLUTTER). Every clutter item sits on the straight
start -> goal path of some goal (fraction 0.45-0.75 along it, +-3 cm sideways), so it is in the way, but clear of the
box start pose, every goal footprint, the other items and the table edge, and inside the arm's reach (r <= 0.75). The planner sees only the box,
so the push either goes around / through the clutter or shoves it: the result is goal success plus how far the clutter
was moved (push_c3plus summary.json results[].clutter).

    python3 scripts/isaac/clutter_tasks.py 0 1 2     # print the layouts (PUSH_CLUTTER strings) and blocked goals
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "mujoco_push", "sweep"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "mujoco_push"))
from configs_combo import START  # noqa: E402
from objects import make_object  # noqa: E402

ITEMS = ("mug", "tool", "rect")       # objects.make_object kinds
RADIUS = {"mug": 0.035, "tool": 0.075, "rect": 0.089, "box": 0.071}   # circumscribed (table edge / reach checks)


def footprint(kind, x, y, yaw):
    """table footprint of make_object(kind) at (x, y, yaw [rad]): [("rect", centre, half, yaw) | ("disc", centre, r)]."""
    c, s_ = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s_], [s_, c]])
    out = []
    for p in make_object(kind).parts:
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


def _shape_dist(a, b):
    """lower bound-free distance between two convex footprint shapes (0 when touching / overlapping)."""
    if a[0] == "disc" and b[0] == "disc":
        return max(0.0, float(np.linalg.norm(a[1] - b[1])) - a[2] - b[2])
    if a[0] == "disc":
        a, b = b, a
    if b[0] == "disc":
        return max(0.0, _pt_rect_dist(b[1], *a[1:]) - b[2])
    pa, pb = _rect_pts(*a[1:]), _rect_pts(*b[1:])      # rect-rect: SAT overlap, else min vertex-rect distance
    axes = [np.array([np.cos(t), np.sin(t)]) for t in (a[3], a[3] + np.pi / 2, b[3], b[3] + np.pi / 2)]
    if all(max(pa @ n) >= min(pb @ n) and max(pb @ n) >= min(pa @ n) for n in axes):
        return 0.0
    return min(min(_pt_rect_dist(v, *b[1:]) for v in pa), min(_pt_rect_dist(v, *a[1:]) for v in pb))


def fp_dist(fa, fb):
    return min(_shape_dist(a, b) for a in fa for b in fb)
TABLE_X, TABLE_Y, EDGE = (0.2, 0.8), (-0.4, 0.4), 0.05
REACH = 0.75


def seg_dist(p, a, b):
    ab = b - a
    s = np.clip((p - a) @ ab / (ab @ ab), 0.0, 1.0)
    return float(np.linalg.norm(p - (a + s * ab)))


def far_goals(seed, n=8, dmin=0.25, dmax=0.32):
    """[(x, y, yaw)] box goals for this seed (deterministic; box footprint inside the table, r <= REACH - 0.02)."""
    rng = np.random.default_rng(4000 + seed)
    start, out = np.array(START), []
    while len(out) < n:
        g = np.array([rng.uniform(0.33, 0.70), rng.uniform(-0.32, 0.32)])
        if dmin <= np.linalg.norm(g - start) <= dmax and np.linalg.norm(g) <= REACH - 0.02 \
                and TABLE_Y[0] + RADIUS["box"] <= g[1] <= TABLE_Y[1] - RADIUS["box"]:
            out.append((round(float(g[0]), 4), round(float(g[1]), 4), round(float(rng.uniform(-np.pi, np.pi)), 4)))
    return out


def layout(seed, items=ITEMS, gap=0.01):
    """[(kind, x, y, yaw_deg)] for this seed (deterministic), around far_goals(seed)."""
    rng = np.random.default_rng(5000 + seed)
    start = np.array(START)
    goals = far_goals(seed)
    for _ in range(2000):
        out = []
        for kind in items:
            r = RADIUS[kind]
            for _ in range(200):
                g = np.array(goals[rng.integers(len(goals))][:2])
                d = g - start
                n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
                p = start + rng.uniform(0.4, 0.75) * d + rng.uniform(-0.03, 0.03) * n
                yaw = float(rng.uniform(-np.pi, np.pi))
                fp = footprint(kind, p[0], p[1], yaw)
                ok = (TABLE_X[0] + EDGE + r <= p[0] <= TABLE_X[1] - EDGE - r
                      and TABLE_Y[0] + EDGE + r <= p[1] <= TABLE_Y[1] - EDGE - r
                      and np.linalg.norm(p) <= REACH
                      and fp_dist(fp, footprint("box", *start, 0.0)) >= gap
                      and all(fp_dist(fp, footprint("box", *q)) >= gap for q in goals)
                      and all(fp_dist(fp, footprint(o[0], o[1], o[2], np.radians(o[3]))) >= gap for o in out))
                if ok:
                    out.append((kind, round(float(p[0]), 4), round(float(p[1]), 4), round(float(np.degrees(yaw)), 1)))
                    break
            else:
                break
        if len(out) == len(items):
            return out
    raise RuntimeError(f"no clutter layout for seed {seed}")


def blocked(lay, goals, margin=0.0):
    """per goal: indices of clutter items whose footprint meets the box's straight swept path start -> goal."""
    start = np.array(START)
    out = []
    for g in goals:
        pts = [start + s_ * (np.array(g[:2]) - start) for s_ in np.linspace(0, 1, 30)]   # box swept as its 5 cm disc
        out.append([i for i, (k, x, y, yaw) in enumerate(lay)
                    if min(fp_dist(footprint(k, x, y, np.radians(yaw)), [("disc", q, 0.05)]) for q in pts) <= margin])
    return out


def goal_args(goals):
    return ["--goal-seq"] + [str(v) for g in goals for v in g]


def env_string(lay):
    return ";".join(f"{k}:{x},{y},{yaw}" for k, x, y, yaw in lay)


if __name__ == "__main__":
    for s in [int(v) for v in sys.argv[1:]] or [0, 1, 2, 3, 4]:
        lay, goals = layout(s), far_goals(s)
        b = blocked(lay, goals)
        print(f"seed {s}: goals {goals}")
        print(f"seed {s}: PUSH_CLUTTER='{env_string(lay)}'")
        print(f"  goals blocked: {sum(bool(x) for x in b)}/{len(b)}  {b}")
