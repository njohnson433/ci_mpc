"""Replay logged planner calls (diag_requests.pkl) and count C3-mode cycles whose CURRENT candidate cost is inf
(failed C3 solve), with and without cp.switch_on_infeasible (2026-12-10). Open loop: the controller's own mode evolves.
    infcurr_replay.py PKL {0|1} [EVAL_WORKERS]
"""
import os as _os  # noqa: E402  (environment check before numpy is imported)
import sys as _sys  # noqa: E402
if __name__ == "__main__":
    _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "ci_mpc_planner"))
    from ci_mpc_planner import run_env as _run_env
    _run_env.require(_os.path.basename(__file__))
import collections  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402

from ci_mpc_planner import s1_planner as SP  # noqa: E402


def main():
    D = pickle.load(open(sys.argv[1], "rb"))
    fix = bool(int(sys.argv[2]))
    cfg = copy.deepcopy(D["planner_cfg"])
    cfg["over"]["cp"]["eval_workers"] = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    cfg["over"]["cp"]["switch_on_infeasible"] = fix
    pl = SP.C3Planner(cfg, kinds=D["kinds"], masses=D["masses"])
    got = {}
    orig = pl.ctrl.step

    def step(x, t):
        cmd = orig(x, t)
        got["i"] = cmd.info
        return cmd
    pl.ctrl.step = step
    C = collections.Counter()
    for n, c in enumerate(D["cycles"]):
        pre = pl.ctrl.mode
        pl.plan(c["req"])
        i = got["i"]
        curr, best = i.get("curr"), i.get("best")
        C["cycles"] += 1
        if curr is None:
            continue
        C["mode " + pre] += 1
        if not np.isfinite(curr):
            C[pre + ", curr inf"] += 1
            if np.isfinite(best):
                C[pre + ", curr inf, best finite"] += 1
            C[pre + ", curr inf -> " + pl.ctrl.mode] += 1
        if n % 100 == 0:
            print(n, dict(C), flush=True)
    print("RESULT", json.dumps(dict(file=sys.argv[1], switch_on_infeasible=fix, counts=dict(C))), flush=True)


if __name__ == "__main__":
    main()
