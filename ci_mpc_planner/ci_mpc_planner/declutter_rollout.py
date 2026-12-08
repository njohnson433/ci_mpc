"""Rollout-scored declutter targets (planner integration, 2026-12-08; docs/PROGRESS.md steps A / B).

One push model for the high level: the honest quasi-static multi-pin LCS (quasi_dynamic + limit_surface, ls_v_nom 0.1,
mu_oo 0.3; every pin a free body), stepped with exact LCPs. Validated on 300 logged Isaac pushes replayed with their
executed tip paths: neighbour shoved > 3 mm AUC 0.98-0.99, pushed-pin end 4-5 mm (scripts/sim/multi_pin/
rollout_validate.py).

plan_push_rollout = declutter.plan_push's candidates (same validity checks, hard path_clear replaced by the rollout),
the best K by plan_push's own score rolled out as a straight push primitive (tip 1 mm behind the pin's outline opposite
the push direction, at push height, straight along it for the push length), re-scored on the PREDICTED end state:
    100 x pins left (predicted poses) + 1000 x push length [m] + w_yaw x |yaw change| + inner cost
    + w_shove x total predicted neighbour displacement [mm]
    + w_miss x max(0, predicted distance pushed pin -> target - miss_tol) [mm]
The miss term (2026-12-08): C3+ drives the pin to the TARGET, not to the rollout's end pose. Without it the score
credited pushes that glance off a neighbour and stop 41 mm short (median, 19 % of replayed decisions) as if the deflected
end pose were the outcome, while the controller would keep pushing through the neighbour.
Opt-in; nothing calls it by default.
"""
from __future__ import annotations

import math

import numpy as np

from . import declutter as D
from .c3plus.c3plus import solve_lcp
from .c3plus.lcs import IPE, NX, LCSFactory, ObjectGeometry, PlannerParams, body_slices, quat_yaw
from .c3plus.objects import make_object

DT, STEP, Z_PUSH = 0.05, 0.001, 0.008
_FACS = {}


def model(n_bodies, mass=0.0226, ee_radius=0.0031, mu_oo=0.3, ls_v_nom=0.1):
    """(LCSFactory, half height) of n pins; cached per n."""
    key = (n_bodies, mass, ee_radius, mu_oo, ls_v_nom)
    if key not in _FACS:
        pp = PlannerParams(m_obj=mass, inertia=None, mu_ee=0.2, mu_ground=0.46, ee_radius=ee_radius)
        pp.dt = DT
        pp.n_obstacle = 0
        pp.quasi_dynamic, pp.ground_model, pp.ls_v_nom = True, "limit_surface", ls_v_nom
        pp.mu_oo = mu_oo
        g = ObjectGeometry(make_object("pin", mass), pp.n_ground)
        f = LCSFactory(g, pp)
        f.extras = [ObjectGeometry(make_object("pin", mass), pp.n_ground) for _ in range(n_bodies - 1)]
        _FACS[key] = (f, g.h)
    return _FACS[key]


def rollout(fac, h, poses, tip):
    """poses (n, 3) x, y, yaw with body 0 = the pushed pin; tip (T, 3) commanded tip path -> (n, 3) end poses."""
    nb = len(fac.geoms())
    x = np.zeros(NX + 13 * (nb - 1))
    x[IPE] = tip[0]
    for b in range(nb):
        sq, sp = body_slices(b)[:2]
        x[sq] = quat_yaw(poses[b][2])
        x[sp] = [poses[b][0], poses[b][1], h]
    for k in range(len(tip) - 1):
        u = tip[k + 1] - x[IPE]
        L = fac.build(x)
        lam = solve_lcp(L.F, L.E @ x + L.H @ u + L.c)
        x = L.A @ x + L.B @ u + L.D @ lam + L.d
        for b in range(nb):
            sq = body_slices(b)[0]
            x[sq] /= np.linalg.norm(x[sq])
    out = []
    for b in range(nb):
        sq, sp = body_slices(b)[:2]
        q = x[sq]
        out.append([x[sp][0], x[sp][1], 2 * math.atan2(q[3], q[0])])
    return np.array(out)


def primitive(pose, target, tip_r=0.0031):
    """straight push tip path (T, 3) for the pin at `pose` toward `target`."""
    p, t = np.asarray(pose[:2], float), np.asarray(target[:2], float)
    L = float(np.linalg.norm(t - p))
    d = (t - p) / max(L, 1e-9)
    V = np.concatenate(D.pin_polys(tuple(pose)))
    back = float(((V - p) @ d).min())
    start = p + d * (back - tip_r - 0.001)
    n = max(2, int(round((L + 0.001) / STEP)) + 1)
    s = np.linspace(0.0, L + 0.001, n)
    return np.c_[start[0] + s * d[0], start[1] + s * d[1], np.full(n, Z_PUSH)]


def predict(poses, i, target, tip_r=0.0031):
    """predicted poses of every pin after pushing pin i straight toward target."""
    P = [np.asarray(q, float) for q in poses]
    order = [i] + [j for j in range(len(P)) if j != i]
    Pm = rollout(*model(len(P), ee_radius=tip_r), np.array([P[j] for j in order]), primitive(P[i], target, tip_r))
    out = [None] * len(P)
    for b, j in enumerate(order):
        out[j] = Pm[b]
    return out


def plan_push_rollout(poses, g=D.Gripper(), K=12, w_shove=10.0, w_miss=5.0, miss_tol=0.005, path_check=False, info=None,
                      **kw):
    """Best push by the rollout score among plan_push's top-K candidates. info: dict -> candidates with their terms."""
    cands = []
    kw = dict(kw, collect=cands, path_check=path_check, select="score")
    D.plan_push(poses, g, **kw)
    if not cands:
        return None
    cands.sort(key=lambda c: c.score)
    P = [np.asarray(q, float) for q in poses]
    best, rows = None, []
    for c in cands[:K]:
        Pp = predict(P, c.pin, c.target, kw.get("tool_r", 0.0031))
        left = sum(1 for ok in D.graspable(Pp, g) if not ok)
        shove = 1e3 * sum(float(np.linalg.norm(Pp[j][:2] - P[j][:2])) for j in range(len(P)) if j != c.pin)
        miss = 1e3 * max(0.0, float(np.linalg.norm(Pp[c.pin][:2] - np.asarray(c.target[:2]))) - miss_tol)
        sc = c.score + 100.0 * (left - c.n_left) + w_shove * shove + w_miss * miss
        rows.append(dict(pin=c.pin, target=np.asarray(c.target).tolist(), base=c.score, n_left_tele=c.n_left,
                         n_left_pred=left, shove_mm=shove, miss_mm=miss, score=sc))
        if best is None or sc < best[0]:
            best = (sc, D.Push(c.pin, np.asarray(c.target), sc, left))
    if info is not None:
        info["cands"] = rows
        info["n_valid"] = len(cands)
    return best[1]
