#!/usr/bin/env python3
"""(src-pa 2026-12-03) Fake-robot dry run of --gated-tracker on the real runner: push_c3plus_real.py against
fake_push_robot.py --pin (measured track noise 0.7 mm / 9 Hz / 50 ms latency, pin_sweep.REAL_FAKE), with the robot
setting of pinpush_1619_2 (R1844 + s 0.13 + dissipative + lam_off_gap + lam_nonneg + eval_workers 4 + predict clamp +
repos_height 0.03), gated filter off vs on, same scenes. Checks the CODE PATH (no crash / abort, filtered pose follows
the fake pin, logs complete), NOT performance: the fake pin is kinematic and its track noise is white (no tool
occlusion), so the gate has little to remove here.

    gated_fake_check.py [--out ~/ci_mpc_runs/gated_fake] [--domains 87 88]
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pin_sweep as PS  # noqa: E402

PS.TOOL = os.path.expanduser("~/ci_mpc_runs/real/mpc_free/tool_1404/tipcal/tool_tip.yaml")
SETS = ["cp.w_Q=80.0", "cp.w_Q_pos=50.0", "cp.progress_drop=0.5", "cp.progress_loops=16", "cp.buffer_distance=0.008",
        "cp.sample_clearance=0.0075", "cp.repos_height=0.03", "cp.sample_parts=()", "cp.obstacle_clearance=-1.0",
        "c3.seed_oo=True", "cp.policy_s=(1.26,0.0,0.0)", "cp.reach_min=0.15", "cp.c3_vertical_first=0.002",
        "c3.scale_fixed=0.13", "c3.lam_off_gap=0.010", "c3.ground_dissipative=True", "cp.eval_workers=4",
        "cp.predict_clamp_dt=0.025", "c3.lam_nonneg=True", "pp.mu_oo=0.3", "cp.sample_objects=primary",
        "c3.rho_scale=3.0", "cp.extra_stay=1.0"]
R1619 = list(PS.V6) + ["--admm", "3", "--N", "7", "--ee-radius", "0.003164"] + [x for s_ in SETS for x in ("--set", s_)]
PS.CONFIGS["R1619"] = R1619
PS.CONFIGS["R1619G"] = R1619 + ["--gated-tracker", "on"]
PS.CONFIGS["R1619GC"] = PS.CONFIGS["R1619G"] + ["--set", "cp.close_gap=True"]   # + gap closing (12-03)
PS.CONFIGS["R1619GCQ"] = PS.CONFIGS["R1619GC"] + ["--set", "cp.rank_rollout=qs", "--set", "cp.rank_cost=position"]   # + honest position ranking (12-03)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/ci_mpc_runs/gated_fake"))
    ap.add_argument("--domains", type=int, nargs=2, default=[87, 88])
    ap.add_argument("--configs", nargs=2, default=["R1619", "R1619G"])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    scenes = [dict(pin=(0.45, 0.0, yaw), goal=g, seed=0) for yaw in (0.0, 60.0) for g in ((0.03, 0.0), (0.0, -0.03))]

    def run(c, dom):
        res = []
        for sc in scenes:
            r = PS.run_job(c, sc, dom, a.out)
            d = os.path.join(a.out, "runs", PS.key(c, sc).replace("|", "_").replace(" ", "").replace("(", "")
                             .replace(")", "").replace(",", "_"), "run")
            try:
                z = np.load(os.path.join(d, "traj.npz"), allow_pickle=True)
                o, raw = z["obj"][:, :2], z["obj_raw"][:, :2]
                ok = ~np.isnan(raw).any(1)
                r["filt_vs_raw_p50_mm"] = float(1e3 * np.median(np.linalg.norm(o[ok] - raw[ok], axis=1))) if ok.any() else None
                r["contact_share"] = float(np.mean(z["gpf_contact"]))
                r["b_end_mm"] = (1e3 * z["gpf_b"][-1]).round(2).tolist()
                st = np.linalg.norm(np.diff(o, axis=0), axis=1)
                r["obj_step_p99_mm"] = float(1e3 * np.percentile(st, 99))
            except Exception as e:  # noqa: BLE001
                r["traj_error"] = str(e)
            res.append(r)
            print(json.dumps(r, default=float), flush=True)
        return res

    with ThreadPoolExecutor(2) as ex:
        out = list(ex.map(run, a.configs, a.domains))
    with open(os.path.join(a.out, "jobs.jsonl"), "w") as f:
        for rs in out:
            for r in rs:
                f.write(json.dumps(r, default=float) + "\n")
    for c, rs in zip(a.configs, out):
        print(f"{c:7s}: reached {sum(bool(r.get('reached')) for r in rs)}/{len(rs)}, aborts "
              f"{[r.get('aborted') for r in rs if r.get('aborted')]}, rc {[r['rc'] for r in rs]}, true err med "
              f"{np.median([r.get('true_err_mm', np.nan) for r in rs]):.1f} mm, filt-raw p50 "
              f"{[round(r.get('filt_vs_raw_p50_mm') or 0, 2) for r in rs]}, pusher min z "
              f"{min(r.get('pusher_min_z_mm', 99) for r in rs):.1f} mm")


if __name__ == "__main__":
    main()
