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


def _state(fac, h, poses, tip):
    nb = len(fac.geoms())
    x = np.zeros(NX + 13 * (nb - 1))
    x[IPE] = tip
    for b in range(nb):
        sq, sp = body_slices(b)[:2]
        x[sq] = quat_yaw(poses[b][2])
        x[sp] = [poses[b][0], poses[b][1], h]
    return x


def _poses(x, nb):
    out = []
    for b in range(nb):
        sq, sp = body_slices(b)[:2]
        q = x[sq]
        out.append([x[sp][0], x[sp][1], 2 * math.atan2(q[3], q[0])])
    return np.array(out)


def _behind(pose, target, tip_r):
    """tip position 1 mm behind the pin's outline, on the line pin centre -> target; and the push direction."""
    p, t = np.asarray(pose[:2], float), np.asarray(target[:2], float)
    d = (t - p) / max(float(np.linalg.norm(t - p)), 1e-9)
    V = np.concatenate(D.pin_polys(tuple(pose)))
    return p + d * (float(((V - p) @ d).min()) - tip_r - 0.001), d


def rollout_reaim(fac, h, poses, target, tip_r=0.0031, tol=0.005, max_steps=None, relift=0.003, max_lifts=10):
    """closed-loop push like C3+ does it: every step the tip moves onto the line pushed pin (body 0) centre -> target
    and advances 1 mm along it (same commanded depth as the straight primitive); if it is > relift off that line or
    has passed the pin centre (pin turned / slid off) it lifts and is re-placed 1 mm behind the pin's outline on the
    line (a lift-off; it pushes through anything in the way on the next steps).
    Runs until the pin is within tol of the target, or max_steps / max_lifts / no progress for 40 steps.
    -> (end poses (n, 3), dict(steps, lifts, reached))."""
    nb = len(fac.geoms())
    t = np.asarray(target[:2], float)
    L0 = float(np.linalg.norm(t - poses[0][:2]))
    max_steps = max_steps or int(2 * L0 / STEP) + 60
    b, _ = _behind(poses[0], t, tip_r)
    x = _state(fac, h, poses, [b[0], b[1], Z_PUSH])
    lifts, best, stall, k = 0, L0, 0, 0
    for k in range(max_steps):
        P0 = _poses(x, 1)[0]
        dist = float(np.linalg.norm(t - P0[:2]))
        if dist < tol:
            break
        if dist < best - 1e-4:
            best, stall = dist, 0
        else:
            stall += 1
            if stall > 40:
                break
        b, d = _behind(P0, t, tip_r)
        r = x[IPE][:2] - P0[:2]
        sd = float(r @ d)
        if float(np.linalg.norm(r - sd * d)) > relift or sd > -0.002:
            if lifts >= max_lifts:
                break
            lifts += 1
            x[IPE] = [b[0], b[1], Z_PUSH]
            sd = float((b - P0[:2]) @ d)
        goal = np.r_[P0[:2] + d * (sd + STEP), Z_PUSH]
        u = goal - x[IPE]
        n = float(np.linalg.norm(u[:2]))
        if n > 1.5 * STEP:
            u[:2] *= 1.5 * STEP / n
        L = fac.build(x)
        lam = solve_lcp(L.F, L.E @ x + L.H @ u + L.c)
        x = L.A @ x + L.B @ u + L.D @ lam + L.d
        for bb in range(nb):
            sq = body_slices(bb)[0]
            x[sq] /= np.linalg.norm(x[sq])
    Pe = _poses(x, nb)
    return Pe, dict(steps=k, lifts=lifts, reached=bool(np.linalg.norm(t - Pe[0][:2]) < tol))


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


def predict(poses, i, target, tip_r=0.0031, reaim=False, info=None):
    """predicted poses of every pin after pushing pin i toward target: straight primitive, or (reaim) the closed-loop
    re-aiming push of rollout_reaim (info dict <- steps, lifts, reached)."""
    P = [np.asarray(q, float) for q in poses]
    order = [i] + [j for j in range(len(P)) if j != i]
    fac, h = model(len(P), ee_radius=tip_r)
    Po = np.array([P[j] for j in order])
    if reaim:
        Pm, inf = rollout_reaim(fac, h, Po, target, tip_r)
        if info is not None:
            info.update(inf)
    else:
        Pm = rollout(fac, h, Po, primitive(P[i], target, tip_r))
    out = [None] * len(P)
    for b, j in enumerate(order):
        out[j] = Pm[b]
    return out


def plan_push_rollout(poses, g=D.Gripper(), K=12, w_shove=10.0, w_miss=5.0, miss_tol=0.005, path_check=False, info=None,
                      reaim=False, w_lift=0.0, **kw):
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
        ri = {}
        Pp = predict(P, c.pin, c.target, kw.get("tool_r", 0.0031), reaim=reaim, info=ri)
        left = sum(1 for ok in D.graspable(Pp, g) if not ok)
        shove = 1e3 * sum(float(np.linalg.norm(Pp[j][:2] - P[j][:2])) for j in range(len(P)) if j != c.pin)
        miss = 1e3 * max(0.0, float(np.linalg.norm(Pp[c.pin][:2] - np.asarray(c.target[:2]))) - miss_tol)
        sc = c.score + 100.0 * (left - c.n_left) + w_shove * shove + w_miss * miss + w_lift * ri.get("lifts", 0)
        rows.append(dict(pin=c.pin, target=np.asarray(c.target).tolist(), base=c.score, n_left_tele=c.n_left,
                         n_left_pred=left, shove_mm=shove, miss_mm=miss, score=sc, **ri))
        if best is None or sc < best[0]:
            best = (sc, D.Push(c.pin, np.asarray(c.target), sc, left))
    if info is not None:
        info["cands"] = rows
        info["n_valid"] = len(cands)
    return best[1]
