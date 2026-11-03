"""Draw the controller's internal plan into a MuJoCo scene (passive viewer user_scn or offscreen renderer scene).

    final goal          green flat footprint (scene body "goal")
    lookahead target    yellow ghost: what C3 is asked to reach this loop (<= 15 cm / 2 rad ahead of the object)
    C3 object plan      violet ghosts: the object poses C3 predicts over its N knots (from the current pusher spot)
    C3 pusher plan      magenta dots (scene mocap "plan_k"): the EE knots sent to the OSC
    samples             spheres at the candidate pusher spots, labelled with their rollout cost:
                        blue = current pusher spot, white = new / buffered sample, cyan = reposition target,
                        the cheapest non-current sample is drawn larger
"""
from __future__ import annotations

import mujoco
import numpy as np

from lcs import IPO, IQ
from scene import arrow_boxes

YELLOW = (0.95, 0.85, 0.1, 0.35)
PLAN = (0.55, 0.3, 1.0, 0.22)
BLUE = (0.2, 0.4, 1.0, 0.9)
WHITE = (0.9, 0.9, 0.9, 0.7)
CYAN = (0.1, 0.9, 0.9, 0.9)


def _add(scn, gtype, size, pos, mat, rgba, label=""):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, gtype, np.asarray(size, float), np.asarray(pos, float),
                        np.asarray(mat, float).reshape(9), np.asarray(rgba, np.float32))
    g.category = mujoco.mjtCatBit.mjCAT_DECOR
    if label:
        g.label = label
    scn.ngeom += 1


def _ghost(scn, obj, p, q, rgba, arrow=False):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float) / np.linalg.norm(q))
    R = R.reshape(3, 3)
    if arrow and getattr(obj, "arrow", False):
        for hs, c, yaw in arrow_boxes(0.07):
            Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
            pos = np.asarray(p) + R @ np.array([c[0], c[1], obj.half_height + 0.002])
            _add(scn, mujoco.mjtGeom.mjGEOM_BOX, [hs[0], hs[1], 0.0008], pos, R @ Rz, (0.6, 0.5, 0.0, 0.9))
    for part in obj.parts:
        pos = np.asarray(p) + R @ np.asarray(part.pos)
        if part.kind == "box":
            _add(scn, mujoco.mjtGeom.mjGEOM_BOX, part.size, pos, R, rgba)
        else:
            _add(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [part.size[0], part.size[1], 0], pos, R, rgba)


def draw_plan(scn, obj, info, mode, repos_target=None, append=False):
    """append=False clears scn first (viewer user_scn); True appends (renderer.scene after update_scene)."""
    if not append:
        scn.ngeom = 0
    if info is None:
        return
    eye = np.eye(3)
    xg = info.get("xg")
    if xg is not None:
        _ghost(scn, obj, xg[IPO], xg[IQ], YELLOW, arrow=True)
    plan = info.get("plan")
    if plan is not None and plan.get("X") is not None:
        X = np.asarray(plan["X"])
        a = PLAN if mode == "c3" else (0.6, 0.6, 0.6, 0.10)
        for k in range(1, len(X)):
            _ghost(scn, obj, X[k, IPO], X[k, IQ], a)
    cands, costs, tags = info.get("cands"), info.get("costs"), info.get("tags")
    if cands is not None and len(cands):
        others = [i for i in range(1, len(cands)) if np.isfinite(costs[i])]
        ib = min(others, key=lambda i: costs[i]) if others else None
        for i, (c, cost, tag) in enumerate(zip(cands, costs, tags)):
            col = BLUE if tag == "curr" else CYAN if tag == "target" else WHITE
            r = 0.012 if i == ib else 0.008
            lab = f"{cost:.0f}" if np.isfinite(cost) else "inf"
            _add(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [r, 0, 0], c, eye, col, lab)
    if mode == "repos" and repos_target is not None:
        _add(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.016, 0, 0], repos_target, eye, (0.1, 0.9, 0.9, 0.3))


def status_text(t, mode, info, ep, ea):
    reason = info.get("reason") or "" if info else ""
    left = "time\nmode\npos err\nyaw err\ncost curr\ncost best\nswitch"
    right = (f"{t:.2f} s\n{mode}\n{ep * 100:.1f} cm\n{ea:.2f} rad\n{info['curr']:.0f}\n{info['best']:.0f}\n{reason}"
             if info else "")
    return left, right
