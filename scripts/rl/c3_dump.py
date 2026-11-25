#!/usr/bin/env python3
"""P0 of docs/DESIGN_batched_c3plus.md: regression set of real C3Plus.solve calls (src-f1, 2026-11-25).

Runs push_env episodes (honest stack, CMA job settings) with C3Plus.solve wrapped: per call it stores the inputs (LCS,
x0, Q, R, QN, xg, slab, warm, the C3Options), every LCS the x_from_rollout rollouts re-linearize with (c3.relin calls
during the solve, in order), the outputs (X, U, Lam, X_full, U_full, Lam_full, cost, viol, warm, qp_status, ok) and
the replan grouping (episode, replan index, sample index) with the sample's rollout cost (cost_roll, what the sampling
layer ranks). One pickle per episode in --out.
    c3_dump.py [--n 24] [--t-lim 8] [--workers 4] [--out ~/ci_mpc_runs/c3gpu/regset]
"""
import argparse
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

LCS_KEYS = ("A", "B", "D", "d", "E", "F", "H", "c")


def _lcs(L):
    out = {k: np.array(getattr(L, k), float) for k in LCS_KEYS}
    for k in ("phi", "kinds"):
        v = getattr(L, k, None)
        out[k] = None if v is None else (list(v) if k == "kinds" else np.array(v, float))
    return out


def dump_episode(job):
    import push_env as E
    from ci_mpc_planner.c3plus import c3plus as C3
    from ci_mpc_planner.c3plus import controller as CT
    rec, state = [], dict(replan=-1, sample=0, cur=None)
    orig_solve, orig_step, orig_eval = C3.C3Plus.solve, CT.SamplingC3.step, CT.SamplingC3._evaluate

    def solve(self, lcs, x0, Q, R, QN, xg, slab=None, warm=None, final_eq=None):
        relin_log = []
        relin0 = self.relin
        if relin0 is not None:
            def relin(x, _f=relin0):
                L = _f(x)
                relin_log.append(dict(x=np.array(x, float), lcs=_lcs(L)))
                return L
            self.relin = relin
        try:
            out = orig_solve(self, lcs, x0, Q, R, QN, xg, slab=slab, warm=warm, final_eq=final_eq)
        finally:
            self.relin = relin0
        r = dict(replan=state["replan"], sample=state["sample"], lcs=_lcs(lcs), x0=np.array(x0, float),
                 Q=np.array(Q, float), R=np.array(R, float), QN=np.array(QN, float), xg=np.array(xg, float),
                 slab=slab, warm=warm, final_eq=final_eq, opts=self.o, relin=relin_log,
                 out={k: out[k] for k in ("ok", "X", "U", "Lam", "Eta", "X_full", "U_full", "Lam_full", "cost", "viol",
                                          "warm", "comp", "scale", "time") if k in out},
                 qp_status=list(self.qp_status), cost_roll=None)
        rec.append(r)
        state["cur"] = r
        state["sample"] += 1
        return out

    def step(self, x, t, *a, **k):
        state["replan"] += 1
        state["sample"] = 0
        return orig_step(self, x, t, *a, **k)

    def evaluate(self, x, Q, R, xg):
        cost, plan = orig_eval(self, x, Q, R, xg)
        if state["cur"] is not None:
            state["cur"]["cost_roll"] = float(cost)
        return cost, plan

    C3.C3Plus.solve, CT.SamplingC3.step, CT.SamplingC3._evaluate = solve, step, evaluate
    try:
        res = E.episode(**job["job"])
    finally:
        C3.C3Plus.solve, CT.SamplingC3.step, CT.SamplingC3._evaluate = orig_solve, orig_step, orig_eval
    path = os.path.join(job["out"], f"ep_{job['i']:03d}.pkl")
    with open(path, "wb") as fh:
        pickle.dump(dict(job=job["job"], result=res, solves=rec), fh, protocol=4)
    return len(rec)


def main():
    import bench_push_env as B
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--t-lim", type=float, default=8.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default=os.path.expanduser("~/ci_mpc_runs/c3gpu/regset"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [dict(job=j, out=a.out, i=i) for i, j in enumerate(B.honest_jobs(a.n, a.t_lim, seed=a.seed))]
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(a.workers) as pool:
        counts = pool.map(dump_episode, jobs, chunksize=1)
    print(f"{len(jobs)} episodes, {sum(counts)} solves -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
