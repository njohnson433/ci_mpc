#!/usr/bin/env python3
"""(src-88 2026-12-03) Fake-robot dry run of --planner-depen on the real runner (same harness and robot setting as
gated_fake_check.py: R1619 = pinpush_1619_2 setting, fake_push_robot.py --pin with measured track noise): off vs on vs
on + --gated-tracker on, same 4 scenes. Checks the CODE PATH (no crash / abort, logs complete, how often the planner
input is shifted, shift sizes), NOT performance: the fake pin is kinematic and its tracker noise is white.

    depen_fake_check.py [--out ~/ci_mpc_runs/depen_fake] [--domains 87 88 89]
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gated_fake_check as GF  # noqa: E402  (registers R1619 / R1619G in pin_sweep.CONFIGS)
import pin_sweep as PS  # noqa: E402

PS.CONFIGS["R1619D"] = GF.R1619 + ["--planner-depen", "on"]
PS.CONFIGS["R1619GD"] = GF.R1619 + ["--gated-tracker", "on", "--planner-depen", "on"]
CFGS = ("R1619", "R1619D", "R1619GD")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/ci_mpc_runs/depen_fake"))
    ap.add_argument("--domains", type=int, nargs="+", default=[87, 88, 89])
    ap.add_argument("--cfgs", nargs="+", default=list(CFGS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    scenes = [dict(pin=(0.45, 0.0, yaw), goal=g, seed=seed) for yaw in (0.0, 60.0) for g in ((0.03, 0.0), (0.0, -0.03))
              for seed in a.seeds]

    def run(c, dom):
        res = []
        for sc in scenes:
            r = PS.run_job(c, sc, dom, a.out)
            d = os.path.join(a.out, "runs", PS.key(c, sc).replace("|", "_").replace(" ", "").replace("(", "")
                             .replace(")", "").replace(",", "_"), "run")
            try:
                z = np.load(os.path.join(d, "traj.npz"), allow_pickle=True)
                sh = np.linalg.norm(z["depen_shift"], axis=1) * 1e3
                c3 = z["mode"] == 0
                r["depen_share_c3"] = float(np.mean(sh[c3] > 0.1)) if c3.any() else 0.0    # > 0.1 mm (not numerical dust)
                r["t_repos_s"] = float(0.05 * np.sum(z["mode"] == 1))
                r["depen_shift_max_mm"] = float(sh.max()) if len(sh) else 0.0
                r["depen_gap_min_mm"] = float(np.nanmin(z["depen_gap"]) * 1e3) if np.isfinite(z["depen_gap"]).any() else None
                r["obj_step_p99_mm"] = float(1e3 * np.percentile(np.linalg.norm(np.diff(z["obj"][:, :2], axis=0), axis=1), 99))
            except Exception as e:  # noqa: BLE001
                r["traj_error"] = str(e)
            res.append(r)
            print(json.dumps(r, default=float), flush=True)
        return res

    cfgs = a.cfgs
    with ThreadPoolExecutor(len(cfgs)) as ex:
        out = list(ex.map(run, cfgs, a.domains[:len(cfgs)]))
    with open(os.path.join(a.out, "jobs.jsonl"), "w") as f:
        for rs in out:
            for r in rs:
                f.write(json.dumps(r, default=float) + "\n")
    for c, rs in zip(cfgs, out):
        print(f"{c:8s}: reached {sum(bool(r.get('reached')) for r in rs)}/{len(rs)}, aborts "
              f"{[r.get('aborted') for r in rs if r.get('aborted')]}, rc {[r['rc'] for r in rs]}, true err med "
              f"{np.median([r.get('true_err_mm', np.nan) for r in rs]):.1f} mm, time med {np.median([r.get('t', np.nan) for r in rs]):.1f} s "
              f"(repos med {np.median([r.get('t_repos_s', np.nan) for r in rs]):.1f} s), depen share in C3 "
              f"{[round(r.get('depen_share_c3') or 0, 2) for r in rs]}, max shift "
              f"{max((r.get('depen_shift_max_mm') or 0) for r in rs):.1f} mm, pusher min z "
              f"{min(r.get('pusher_min_z_mm', 99) for r in rs):.1f} mm")


if __name__ == "__main__":
    main()
