#!/usr/bin/env python3
"""Check that SamplingC3 with a candidate process pool (ControllerParams.eval_workers > 0) gives the same plans as the
serial planner, bit for bit, and compare their step times. States come from a push run's traj.npz (object pose, EE
position; velocities 0), replayed through step() so both C3 and reposition modes occur.
  python3 scripts/real/c3_pool_check.py <run_dir>/traj.npz [--stride 6] [--workers 4]
src-59, 2026-11-16: fake runs cp5 / cp6 (145 / 105 steps): bit-identical; real-robot planner settings
(N 7, admm 3, 4 samples) step median 105-110 ms serial -> 37-43 ms with 4 workers (p90 44-51, max 62-72 ms)."""
import argparse
import os
import sys
import time

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "isaac"))
import numpy as np  # noqa: E402
import push_c3plus as pc  # noqa: E402,F401  (sys.path for ci_mpc_planner)
from c3plus import C3Options  # noqa: E402
from controller import ControllerParams, SamplingC3  # noqa: E402
from lcs import IPE, IPO, IQ, NX, ObjectGeometry, PlannerParams  # noqa: E402
from objects import make_object  # noqa: E402


def make(workers):
    pp = PlannerParams(m_obj=0.05, inertia=None, mu_ee=0.42, mu_ground=0.46, ee_radius=pc.PAD_HALF)
    geom = ObjectGeometry(make_object("box:0.05x0.05x0.05", 0.05), pp.n_ground, pp.ground_support)
    c = SamplingC3(geom, pp, C3Options(N=7, admm_iter=3),
                   ControllerParams(n_samples_c3=4, seed=0, g_scale=0.1, eval_workers=workers))
    c.reset_goal(np.array([0.475, -0.004]), np.radians(-7))
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traj")
    ap.add_argument("--stride", type=int, default=6)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    z = np.load(a.traj)
    X = []
    for i in range(0, len(z["t"]), a.stride):
        x = np.zeros(NX)
        x[IPO], x[IPE] = z["obj"][i], z["ee"][i]
        x[IQ] = [np.cos(z["yaw"][i] / 2), 0, 0, np.sin(z["yaw"][i] / 2)]
        X.append((z["t"][i], x))
    out = {}
    for w in (0, a.workers):
        c, res, W = make(w), [], []
        for t, x in X:
            t0 = time.perf_counter()
            cmd = c.step(x, t)
            W.append(time.perf_counter() - t0)
            res.append((cmd.mode, np.array(cmd.t), np.array(cmd.p), np.array(cmd.f)))
        if c.pool is not None:
            c.pool.shutdown()
        out[w] = res
        print(f"workers {w}: {len(X)} steps, ms/step median {np.median(W) * 1e3:.0f} p90 {np.percentile(W, 90) * 1e3:.0f} "
              f"max {max(W) * 1e3:.0f}", flush=True)
    same = all(p[0] == q[0] and all(np.array_equal(u, v) for u, v in zip(p[1:], q[1:]))
               for p, q in zip(out[0], out[a.workers]))
    modes = [m for m, *_ in out[0]]
    print(f"modes c3 {modes.count('c3')} repos {modes.count('repos')}; pool plans bit-identical to serial: {same}")
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
