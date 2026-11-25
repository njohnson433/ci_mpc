#!/usr/bin/env python3
"""push_env throughput vs worker count (src-f1, 2026-11-25): the same honest-stack episodes (CMA job settings) at each
worker count; reports episodes / min and simulated s per wall s. Usage: bench_push_env.py [--workers 8,16,24,32]
[--n 48] [--t-lim 15]. Run alone (other load distorts the numbers)."""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cma_exec as C      # noqa: E402
import cma_policy as CP   # noqa: E402
import push_env as E      # noqa: E402


def honest_jobs(n, t_lim, seed=0):
    P = C.logged_pushes(C.TRAIN_RUNS + ["pinpush_1757", "pinpush_1809"])
    rng = np.random.default_rng(seed)
    fixed = dict(CP.STACKS["honest"]["fixed"], repos_eval_contact=0.001)
    jobs = []
    for i in range(n):
        Pi = P[int(rng.integers(len(P)))]
        r_ = dict(E.sample_rand(rng), **CP.IDEAL_TIP, plan_lat=0.045, restitution=1.0,
                  mu_ee_plant=float(rng.uniform(0.2, 0.7)))
        jobs.append(dict(scene=Pi["scene"], theta=dict(fixed, ffa=None), rand=r_, seed=int(rng.integers(1 << 30)),
                         t_lim=t_lim, start_tip=Pi["start_tip"], landing=True, planner=dict(CP.HONEST_PLANNER),
                         plan_period=0.07))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", default="8,16,24,32")
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--t-lim", type=float, default=15.0)
    a = ap.parse_args()
    jobs = honest_jobs(a.n, a.t_lim)
    for w in [int(s) for s in a.workers.split(",")]:
        t0 = time.time()
        res = E.run_batch(jobs, w)
        wall = time.time() - t0
        sim = sum(r.get("t", 0.0) for r in res)
        err = sum(r.get("stop") == "error" for r in res)
        print(f"workers {w:3d}: {len(res)} eps in {wall:6.1f} s = {60 * len(res) / wall:6.1f} eps/min, "
              f"{sim / wall:5.1f} sim s / wall s, {sim / wall / w:4.2f} per worker, errors {err}", flush=True)


if __name__ == "__main__":
    main()
