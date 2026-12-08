#!/usr/bin/env python3
"""Offline planner smoke of an S1 object-set config (no Isaac, but it IS an MPC run: only when the real FR3 is idle):
the push_c3plus solver worker (w_init / w_cycle, the Isaac code path) on the planner's own LCS as the plant (dt 0.01,
pusher PD-tracks the plan), arranging layout `seed`. Checks that the planner model builds and plans for the object;
NOT a benchmark (the plant is the planner's own model).

    python3 scripts/objset/planner_smoke.py OS_arrB_pa_book [--seed 0] [--T 20]
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts", "isaac"))
sys.path.insert(0, os.path.join(ROOT, "ci_mpc_planner"))
import c3plus_batch as B  # noqa: E402
import push_c3plus as W  # noqa: E402
from ci_mpc_planner.c3plus.c3plus import solve_lcp  # noqa: E402
from ci_mpc_planner.c3plus.lcs import IPE, IPO, IQ, IVE, NX, LCSFactory, ObjectGeometry, PlannerParams, quat_yaw  # noqa: E402
from ci_mpc_planner.c3plus.objects import make_object  # noqa: E402


def parse_cfg(argv):
    """push_c3plus.main's argument parsing and cfg construction (its source up to the solver pool), without ROS."""
    src = open(W.__file__).read()
    body = src[src.index("def main():"):src.index("    pool = cf.ProcessPoolExecutor")]
    body = body.replace("def main():", "def _parse(argv):\n    sys.argv = ['push_c3plus'] + argv") + \
        "    return a, cfg, over\n"
    ns = dict(W.__dict__)
    exec(body, ns)
    return ns["_parse"](argv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--T", type=float, default=20.0)
    a_ = ap.parse_args()
    xargs, xenv = B.seed_extra(a_.config, a_.seed)
    argv = ["--out", "/tmp/planner_smoke_unused", "--sync-dir", "/tmp/planner_smoke_unused"] + B.COMMON[2:] + B.CONFIGS[a_.config] + xargs
    a, cfg, over = parse_cfg(argv)
    cfg["over"]["cp"].pop("reach_min", None)          # the reach-map sample check needs Isaac's arm state; off here
    W.w_init(cfg)
    gx, gy, gyaw = (float(v) for v in a.goal_seq[:3])
    W.w_reset_goal([gx, gy], gyaw)
    sx, sy = (float(v) for v in xenv["PUSH_XY"].split(","))
    syaw = np.radians(float(xenv["PUSH_YAW"]))
    pp = W._C["ctrl"].pp
    plant_geom = ObjectGeometry(make_object(a.object, a.mass), 3)
    plant = LCSFactory(plant_geom, PlannerParams(**{**pp.__dict__, "dt": 0.01, "m_obj": a.mass, "inertia": None}))
    x = np.zeros(NX)
    x[IPE] = [0.38, 0.0, 0.03]
    x[IQ] = quat_yaw(syaw)
    x[IPO] = [sx, sy, plant_geom.h]
    t, next_plan, cmd, K = 0.0, 0.0, None, 300.0
    Dd = 2 * np.sqrt(K * pp.m_ee)
    w0, n_plan, modes = time.time(), 0, {}
    err0 = np.hypot(sx - gx, sy - gy)
    while t < a_.T:
        if t >= next_plan:
            r = W.w_cycle(x, t, None)
            if r["at_goal"]:
                break
            cmd = r
            n_plan += 1
            modes[r["mode"]] = modes.get(r["mode"], 0) + 1
            next_plan = t + 0.1
        tk = np.asarray(cmd["t"])
        i = int(np.clip(np.searchsorted(tk, t, side="right") - 1, 0, len(tk) - 1))
        pd, ff = np.asarray(cmd["p"])[i], np.asarray(cmd["f"])[min(i, len(cmd["f"]) - 1)]
        u = K * (pd - x[IPE]) - Dd * x[IVE] + ff
        L = plant.build(x)
        lam = solve_lcp(L.F, L.E @ x + L.H @ u + L.c)
        x = L.A @ x + L.B @ u + L.D @ lam + L.d
        x[IQ] /= np.linalg.norm(x[IQ])
        t += 0.01
    ep, ea, done = W._final_err(x)
    print(f"{a_.config} s{a_.seed}: {'AT GOAL' if done else 'not at goal'} t {t:.1f} s, err {err0 * 1e3:.0f} -> "
          f"{ep * 1e3:.1f} mm / {ea:.2f} rad, plans {n_plan} {modes}, wall {time.time() - w0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
