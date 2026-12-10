#!/usr/bin/env python3
"""Offline replans of a stop-and-go diagnostic run (2026-12-10; push_c3plus --sg-diag -> diag_requests.pkl).

    replan_diag.py RUN_DIR/diag_requests.pkl --cycles 13-18 [--speeds 0.03 0.05] [--attempt s0_a0]

Replays the attempt's PlanRequests in order through a fresh s1_planner.C3Planner with the run's planner settings
(serial candidate evaluation; the replay is checked against the logged plans, max |dp|), so the planner's internal state
(mode, buffer) at each cycle is the run's. At the chosen cycles it branches (deep copy of the planner) and replans the
SAME state with the pusher velocity set to <speed> toward the target, and reports planned pusher / pin displacement over
K = 1, 2, 4, 8 knot intervals and the full horizon (K beyond the horizon: n/a).
"""
import os as _os  # noqa: E402  (environment check before numpy is imported)
import sys as _sys  # noqa: E402
if __name__ == "__main__":
    _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "ci_mpc_planner"))
    from ci_mpc_planner import run_env as _run_env
    _run_env.require(_os.path.basename(__file__))
import argparse
import copy
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
from ci_mpc_planner import s1_planner as SP  # noqa: E402


def disp(plan, K):
    n = len(plan.p) - 1
    if K > n:
        return None, None
    dp = 1e3 * float(np.linalg.norm(plan.p[K] - plan.p[0]))
    do = None if plan.pred_obj is None else 1e3 * float(np.linalg.norm(plan.pred_obj[K][:2] - plan.pred_obj[0][:2]))
    return dp, do


def row(tag, plan):
    n = len(plan.p) - 1
    cells = []
    for K in (1, 2, 4, 8, n):
        dp, do = disp(plan, K)
        lab = f"K={K}" if K != n or K in (1, 2, 4, 8) else f"full({n})"
        cells.append(f"{lab}: n/a" if dp is None else f"{lab}: pusher {dp:5.1f} pin " + ("  -  " if do is None else f"{do:4.1f}"))
    return f"  {tag:18s} {plan.mode:5s} | " + " | ".join(cells)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pkl")
    ap.add_argument("--cycles", default="")
    ap.add_argument("--attempt", default="")
    ap.add_argument("--speeds", nargs="+", type=float, default=[0.03])
    a = ap.parse_args()
    D = pickle.load(open(a.pkl, "rb"))
    cfg = copy.deepcopy(D["planner_cfg"])
    cfg["over"]["cp"]["eval_workers"] = 0                 # serial: deep-copyable planner, same candidate results
    cyc = D["cycles"]
    att = a.attempt or cyc[0]["req"].attempt_id
    cyc = [c for c in cyc if c["req"].attempt_id == att]
    want = set()
    for part in a.cycles.split(","):
        if part:
            lo, _, hi = part.partition("-")
            want |= set(range(int(lo), int(hi or lo) + 1))
    pl = SP.C3Planner(cfg, kinds=D["kinds"], masses=D["masses"])
    print(f"{a.pkl}: attempt {att}, {len(cyc)} cycles, K run = {D['K']}")
    for c in cyc:
        req = c["req"]
        if req.cycle in want:
            s = req.state
            k = req.target
            u = np.r_[s.pos[k][:2] - s.pusher[:2], 0.0]
            u = u / max(np.linalg.norm(u), 1e-9)
            print(f"cycle {req.cycle}: gap-free pusher {np.round(1e3 * s.pusher, 1).tolist()} mm, logged pusher v "
                  f"{1e3 * np.linalg.norm(s.pusher_vel):.1f} mm/s")
            for v in [None] + list(a.speeds):
                b = copy.deepcopy(pl)
                r2 = copy.deepcopy(req)
                tag = "as logged"
                if v is not None:
                    r2.state.pusher_vel = u * v
                    tag = f"v {1e3 * v:.0f} mm/s to pin"
                print(row(tag, b.plan(r2)))
        p = pl.plan(req)
        dev = float(np.abs(p.p - c["plan"].p).max()) if p.p.shape == c["plan"].p.shape else float("inf")
        if dev > 1e-9:
            print(f"  cycle {req.cycle}: replay differs from the run by {1e3 * dev:.3g} mm (planner state not reproduced)")


if __name__ == "__main__":
    main()
