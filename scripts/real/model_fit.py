#!/usr/bin/env python3
"""(src-pa 2026-12-03) Offline fit of the planner's contact model to robot data (user decision 12-03: fix the
prediction, not the cost; step 1 before online adaptation a la Huang, Aydinoglu, Jin, Posa 2024, arXiv 2310.09893).

Data: traj.npz of real pinpush runs (20 Hz: tracked pin pose, measured tip, mode). Windows: every C3 sample (mode 0)
with the tip at push height (z < 15 mm), a fresh track (age < 0.15 s) and no track jump (<= 12 mm per 50 ms) in the
next W seconds. Per window the planner's LCS (the R1844 model: PA weights, pin 22.6 g, Anitescu cones, nearest
neighbour from the push's scan as a second free body, static) is rolled forward with the pusher PD-tracking the
MEASURED tip path (gains = the controller's kp_roll / kd_roll, as its spot-ranking rollout), LCS rebuilt at every
data step (4 sub-steps), pin starting at rest. Prediction error = real minus predicted pin motion over the window
(xy in mm, yaw as arc length at the pin's half length 19.5 mm).

Physical parameters fitted by grid search (the planner's own values in [brackets]):
  dr     tip-pin gap offset = the model tip radius minus the real one [0]: > 0 = contact starts earlier than modelled
         (calibration / tracker / geometry bias)
  mu_g   pin-table friction [0.46]
  mu_e   tip-pin friction [0.2]
  dx, dy (--offset-grid) a constant world-frame offset of the measured tip relative to the pin [0, 0]: tool
         calibration / tracker bias is a vector, which an isotropic radius change cannot represent
Output: the loss per grid point overall, per run and per push (constant vs drift), plus the classification of
"pin moved >= 2 mm in the window" against reality.

    model_fit.py OUT.json RUN_DIR [RUN_DIR ...] [--W 0.3] [--every 2] [--workers 12]
"""
import argparse
import glob
import itertools
import json
import math
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
from ci_mpc_planner.c3plus.c3plus import solve_lcp  # noqa: E402
from ci_mpc_planner.c3plus.lcs import (G, IPE, IPO, IQ, IVE, NX, LCSFactory, ObjectGeometry, PlannerParams,  # noqa: E402
                                       quat_yaw, yaw_of)
from ci_mpc_planner.c3plus.objects import make_object  # noqa: E402

R0 = 0.00306
DR = [-0.004, -0.002, 0.0, 0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.008]
MU_G = [0.15, 0.25, 0.35, 0.46, 0.6, 0.8]
MU_E = [0.1, 0.2, 0.4]
KP, KD = np.array([100.0, 100.0, 50.0]), np.array([0.5, 0.5, 0.5])
SUB = 4
HALF = 0.0195


def windows(pd, W, every):
    z = np.load(os.path.join(pd, "traj.npz"), allow_pickle=True)
    s = json.load(open(os.path.join(pd, "summary.json")))
    others = np.array(s.get("others") or [[9, 9, 0]], float)
    t, O, Y, E, M, A = z["t"], z["obj"], np.unwrap(z["yaw"]), z["ee"], z["mode"], z["track_age"]
    n = int(round(W / 0.05))
    out = []
    for i in range(0, len(t) - n, every):
        j = i + n
        if not (np.all(M[i:j + 1] == 0) and np.all(E[i:j + 1, 2] < 0.015) and np.all(A[i:j + 1] < 0.15)):
            continue
        if np.any(np.linalg.norm(np.diff(O[i:j + 1, :2], axis=0), axis=1) > 0.012):
            continue
        if abs(t[j] - t[i] - W) > 0.04:
            continue
        o = np.array([O[i, 0], O[i, 1], Y[i]])
        nb = others[np.argmin(np.linalg.norm(others[:, :2] - o[:2], axis=1))]
        if np.linalg.norm(nb[:2] - o[:2]) < 0.004:          # the scan entry of the pushed pin itself
            nb = np.array([9.0, 9.0, 0.0])
        out.append(dict(pd=pd, i=i, t=t[i:j + 1] - t[i], tip=E[i:j + 1].tolist(), o=o.tolist(), nb=nb.tolist(),
                        real=[float(O[j, 0] - O[i, 0]), float(O[j, 1] - O[i, 1]), float(Y[j] - Y[i])]))
    return out


def predict(w, dr, mu_g, mu_e, dx=0.0, dy=0.0):
    pp = PlannerParams(m_obj=0.0226, inertia=None, mu_ee=mu_e, mu_ground=mu_g, ee_radius=R0 + dr)
    pp.n_obstacle = 0
    pp.mu_oo = 0.3
    pp.dt = 0.05 / SUB
    geo = ObjectGeometry(make_object("pin", pp.m_obj), pp.n_ground, pp.ground_support)
    fac = LCSFactory(geo, pp)
    fac.extras = [geo]
    tip = np.array(w["tip"]) + np.array([dx, dy, 0.0])     # constant tip-vs-pin offset (world frame)
    o, nb = w["o"], w["nb"]
    x = np.zeros(NX + 13)
    x[IQ] = quat_yaw(o[2])
    x[IPO] = [o[0], o[1], geo.h]
    x[IPE] = tip[0]
    x[IVE] = (tip[1] - tip[0]) / 0.05
    x[NX:NX + 4] = quat_yaw(nb[2])
    x[NX + 4:NX + 7] = [nb[0], nb[1], geo.h]
    ff = np.array([0.0, 0.0, pp.m_ee * G])
    for k in range(len(tip) - 1):
        L = fac.build(x)
        for s_ in range(SUB):
            a = (s_ + 1) / SUB
            ref = tip[k] + a * (tip[k + 1] - tip[k])
            vref = (tip[k + 1] - tip[k]) / 0.05
            u = KP * (ref - x[IPE]) + KD * (vref - x[IVE]) + ff
            lam = solve_lcp(L.F, L.E @ x + L.H @ u + L.c)
            x = L.A @ x + L.B @ u + L.D @ lam + L.d
            q = x[IQ]
            x[IQ] = q / np.linalg.norm(q)
    return [float(x[IPO][0] - o[0]), float(x[IPO][1] - o[1]), float(yaw_of(x[IQ]) - o[2])]


def run_window(args):
    w, grid = args
    res = []
    for g in grid:
        try:
            p = predict(w, *g)
        except Exception:  # noqa: BLE001
            p = [float("nan")] * 3
        res.append(p)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--W", type=float, default=0.3)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--offset-grid", action="store_true",
                    help="grid over a constant world-frame tip offset (dx, dy) in -8..8 mm, dr 0, planner mu")
    ap.add_argument("--max", type=int, default=0, help="cap the number of windows (smoke test)")
    a = ap.parse_args()
    pds = [p for r in a.runs for p in sorted(glob.glob(os.path.join(r, "push_*")))
           if re.search(r"push_\d+$", p) and os.path.exists(os.path.join(p, "traj.npz"))
           and os.path.exists(os.path.join(p, "summary.json"))]
    W = [w for pd in pds for w in windows(pd, a.W, a.every)]
    if a.max:
        W = W[::max(1, len(W) // a.max)][:a.max]
    grid = list(itertools.product(DR, MU_G, MU_E))
    if a.offset_grid:
        o_ = [-0.008, -0.006, -0.004, -0.002, 0.0, 0.002, 0.004, 0.006, 0.008]
        grid = [(0.0, 0.46, 0.2, dx, dy) for dx in o_ for dy in o_]
    print(f"{len(W)} windows from {len(pds)} pushes x {len(grid)} parameter sets", flush=True)
    P = []
    with ProcessPoolExecutor(a.workers) as ex:
        for n, r in enumerate(ex.map(run_window, [(w, grid) for w in W], chunksize=4)):
            P.append(r)
            if n % 200 == 0:
                print(f"  {n} / {len(W)}", flush=True)
    for w in W:
        w.pop("t")
        w.pop("tip")
    json.dump(dict(grid=grid, windows=W, pred=P, W=a.W), open(a.out, "w"))
    print("->", a.out)


if __name__ == "__main__":
    main()
