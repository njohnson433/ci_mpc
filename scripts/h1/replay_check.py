"""Replay logged planner calls (push_c3plus --sg-diag -> diag_requests.pkl) and compare every decision with the log.
    replay_check.py PKL [--mode seq|restore|both] [--eval-workers N] [--solver osqp|hpipm] [--max N]
seq: one fresh planner, all calls in order. restore: per call, restore the logged pre-call snapshot (needs logs written
after 2026-12-10 'state'), then plan. Decision = mode, knots, repos target, switch reason, previous mode, curr / best cost.
"""
import os as _os  # noqa: E402  (environment check before numpy is imported)
import sys as _sys  # noqa: E402
if __name__ == "__main__":
    _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "ci_mpc_planner"))
    from ci_mpc_planner import run_env as _run_env
    _run_env.require(_os.path.basename(__file__))
import argparse  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402

import numpy as np  # noqa: E402

from ci_mpc_planner import s1_planner as SP  # noqa: E402


def decision(p):
    return dict(mode=p.mode, p=np.asarray(p.p), repos=None if p.repos_target is None else np.asarray(p.repos_target),
                reason=p.solve.get("reason"), mode_prev=p.solve.get("mode_prev"), curr=p.solve.get("curr_cost"),
                best=p.solve.get("best_cost"))


def diff(a, b):
    out = []
    for k in a:
        x, y = a[k], b.get(k)
        if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
            if x is None or y is None or np.shape(x) != np.shape(y) or not np.array_equal(x, y):
                d = None if x is None or y is None or np.shape(x) != np.shape(y) else float(np.max(np.abs(x - y)))
                out.append(f"{k} (max |d| {d})")
        elif x != y and not (x is None and y is None):
            out.append(f"{k}: {x!r} vs {y!r}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pkl")
    ap.add_argument("--mode", default="both", choices=("seq", "restore", "both"))
    ap.add_argument("--eval-workers", type=int, default=None, help="default: as logged")
    ap.add_argument("--solver", default=None)
    ap.add_argument("--max", type=int, default=0)
    a = ap.parse_args()
    D = pickle.load(open(a.pkl, "rb"))
    cyc = D["cycles"][:a.max or None]
    cfg = copy.deepcopy(D["planner_cfg"])
    if a.eval_workers is not None:
        cfg["over"]["cp"]["eval_workers"] = a.eval_workers
    if a.solver:
        cfg["over"]["c3"]["qp_solver"] = a.solver
    res = {}
    for mode in (("seq", "restore") if a.mode == "both" else (a.mode,)):
        if mode == "restore" and cyc and cyc[0].get("state") is None:
            res[mode] = "no snapshots in this log"
            continue
        pl = SP.C3Planner(cfg, kinds=D["kinds"], masses=D["masses"])
        n_bad, first = 0, None
        for i, c in enumerate(cyc):
            if mode == "restore":
                pl.restore(c["state"])
            d = diff(decision(c["plan"]), decision(pl.plan(c["req"])))
            if d:
                n_bad += 1
                first = first or dict(call=i, attempt=c["req"].attempt_id, cycle=c["req"].cycle, fields=d)
        res[mode] = dict(calls=len(cyc), differing=n_bad, first=first)
        print(mode, json.dumps(res[mode], default=str), flush=True)
    print("RESULT", json.dumps(dict(file=a.pkl, **res), default=str), flush=True)


if __name__ == "__main__":
    main()
