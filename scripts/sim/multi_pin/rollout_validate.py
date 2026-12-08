#!/usr/bin/env python3
"""Step A of the planner integration (2026-12-08): does a multi-pin push rollout predict what a push does to the pile?

For logged Isaac declutter pushes (traj.npz: ground-truth poses of every pin at 20 Hz, measured tip position), replay
each push in the model from the poses at its start with the tip path that was actually executed (u = measured tip
displacement per 50 ms step), and compare the predicted end poses with the logged ones:
  multi   honest quasi-static model (quasi_dynamic + limit_surface, ls_v_nom 0.1, mu_oo 0.3), every other pin a free body
  single  the same model, pushed pin only (neighbours cannot move; also cannot block)
  static  neighbours do not move (what declutter.plan_push assumes today)
Metrics per push: pushed pin end position / yaw error; per neighbour: actual vs predicted displacement; neighbour
"shoved" = actual displacement > 3 mm (rank AUC of the predicted displacement, false-negative share).

    python3 scripts/sim/multi_pin/rollout_validate.py --runs 'GLOB' [--max-pushes 200] [--out file.json]
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [os.path.join(R, "ci_mpc_planner")]
from ci_mpc_planner.c3plus.c3plus import solve_lcp  # noqa: E402
from ci_mpc_planner.c3plus.lcs import (IPE, IPO, IQ, NX, LCSFactory, ObjectGeometry, PlannerParams,  # noqa: E402
                                       body_slices, quat_yaw)
from ci_mpc_planner.c3plus.objects import make_object  # noqa: E402

DT = 0.05
SHOVE = 0.003


def model(n_bodies, mu_oo=0.3, ls_v_nom=0.1, oo_points=1):
    pp = PlannerParams(m_obj=0.0226, inertia=None, mu_ee=0.2, mu_ground=0.46, ee_radius=0.0031)
    pp.dt = DT
    pp.n_obstacle = 0
    pp.quasi_dynamic, pp.ground_model, pp.ls_v_nom = True, "limit_surface", ls_v_nom
    pp.mu_oo, pp.oo_points = mu_oo, oo_points
    g = ObjectGeometry(make_object("pin", 0.0226), pp.n_ground)
    f = LCSFactory(g, pp)
    f.extras = [ObjectGeometry(make_object("pin", 0.0226), pp.n_ground) for _ in range(n_bodies - 1)]
    return f, g.h


def yaw_of(q):
    return 2 * math.atan2(q[3], q[0])


def rollout(fac, h, poses, tip):
    """poses: (n, 3) x, y, yaw (0 = pushed pin); tip: (T, 3) measured tip path -> (n, 3) predicted end poses."""
    nb = len(fac.geoms())
    x = np.zeros(NX + 13 * (nb - 1))
    x[IPE] = tip[0]
    for b in range(nb):
        sq, sp = body_slices(b)[:2]
        x[sq] = quat_yaw(poses[b][2])
        x[sp] = [poses[b][0], poses[b][1], h]
    for k in range(len(tip) - 1):
        u = tip[k + 1] - x[IPE]          # track the measured path (lag in contact is part of the model)
        L = fac.build(x)
        lam = solve_lcp(L.F, L.E @ x + L.H @ u + L.c)
        x = L.A @ x + L.B @ u + L.D @ lam + L.d
        for b in range(nb):
            sq = body_slices(b)[0]
            x[sq] /= np.linalg.norm(x[sq])
    out = []
    for b in range(nb):
        sq, sp = body_slices(b)[:2]
        out.append([x[sp][0], x[sp][1], yaw_of(x[sq])])
    return np.array(out)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def segments(tr):
    """per goal: (start, end) indices of the push (goal constant), skipping the first goal index -1."""
    g = tr["goal"]
    out = []
    for gv in np.unique(g):
        if gv < 0:
            continue
        idx = np.flatnonzero(g == gv)
        if len(idx) > 5:
            out.append((idx[0], idx[-1]))
    return out


def auc(pos, neg):
    if not pos or not neg:
        return float("nan")
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="glob of run dirs with traj.npz")
    ap.add_argument("--max-pushes", type=int, default=200)
    ap.add_argument("--max-steps", type=int, default=1200, help="skip pushes longer than this (50 ms steps)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    runs = sorted(glob.glob(a.runs))
    rng = np.random.default_rng(a.seed)
    cand = []
    for r in runs:
        try:
            tr = np.load(os.path.join(r, "traj.npz"), allow_pickle=True)
        except (OSError, ValueError):
            continue
        for s, e in segments(tr):
            if e - s <= a.max_steps:
                cand.append((r, s, e))
    rng.shuffle(cand)
    cand = cand[:a.max_pushes]
    print(f"{len(runs)} runs, {len(cand)} pushes sampled")
    facs = {}
    res = []
    t0 = time.time()
    for n_, (r, s, e) in enumerate(cand):
        tr = np.load(os.path.join(r, "traj.npz"), allow_pickle=True)
        P0 = np.r_[[np.r_[tr["obj"][s][:2], tr["yaw"][s]]], tr["clutter"][s]]
        P1 = np.r_[[np.r_[tr["obj"][e][:2], tr["yaw"][e]]], tr["clutter"][e]]
        tip = tr["ee"][s:e + 1].astype(float)
        n = len(P0)
        if n not in facs:
            facs[n] = model(n)
        if 1 not in facs:
            facs[1] = model(1)
        tm = time.time()
        Pm = rollout(*facs[n], P0, tip)
        tm = time.time() - tm
        Ps = rollout(*facs[1], P0[:1], tip)
        act = np.linalg.norm(P1[1:, :2] - P0[1:, :2], axis=1)
        prd = np.linalg.norm(Pm[1:, :2] - P0[1:, :2], axis=1)
        res.append(dict(run=r, s=int(s), e=int(e), steps=int(e - s), ms_per_step=1e3 * tm / max(1, e - s),
                        moved=float(np.linalg.norm(P1[0, :2] - P0[0, :2])),
                        err_multi=float(np.linalg.norm(Pm[0, :2] - P1[0, :2])),
                        err_single=float(np.linalg.norm(Ps[0, :2] - P1[0, :2])),
                        err_static=float(np.linalg.norm(P0[0, :2] - P1[0, :2])),
                        yaw_multi=float(abs(wrap(Pm[0, 2] - P1[0, 2]))), yaw_single=float(abs(wrap(Ps[0, 2] - P1[0, 2]))),
                        nb_act=act.tolist(), nb_pred=prd.tolist()))
        if (n_ + 1) % 20 == 0:
            print(f"  {n_ + 1}/{len(cand)}  {(time.time() - t0) / 60:.1f} min", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"))
    mv = np.array([x["moved"] for x in res])
    print(f"\npushes {len(res)}; pushed pin moved median {1e3 * np.median(mv):.1f} mm; model {np.median([x['ms_per_step'] for x in res]):.1f} ms/step")
    for k in ("multi", "single", "static"):
        e_ = np.array([x["err_" + k] for x in res])
        print(f"  pushed pin end error {k:6s}: median {1e3 * np.median(e_):5.1f} mm  p75 {1e3 * np.percentile(e_, 75):5.1f}"
              + (f"  yaw median {math.degrees(np.median([x['yaw_' + k] for x in res])):.0f} deg" if k != "static" else ""))
    A = np.concatenate([x["nb_act"] for x in res])
    Pr = np.concatenate([x["nb_pred"] for x in res])
    pos, neg = Pr[A > SHOVE], Pr[A <= SHOVE]
    print(f"  neighbours {len(A)}, shoved > 3 mm {int((A > SHOVE).sum())} ({(A > SHOVE).mean():.2f}); actual displacement "
          f"of shoved median {1e3 * np.median(A[A > SHOVE]) if (A > SHOVE).any() else float('nan'):.1f} mm")
    print(f"  multi: AUC(predicted displacement -> shoved) {auc(list(pos), list(neg)):.2f}; shoved predicted > 1 mm "
          f"{(pos > 0.001).mean() if len(pos) else float('nan'):.2f}; not shoved predicted > 3 mm {(neg > SHOVE).mean():.2f}; "
          f"corr(actual, predicted) {np.corrcoef(A, Pr)[0, 1]:.2f}")
    print("  static/single: predict 0 for every neighbour (AUC 0.50 by construction)")


if __name__ == "__main__":
    main()
