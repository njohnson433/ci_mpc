#!/usr/bin/env python3
"""Calibrate the abstract push env (push_env.py) against the real robot BEFORE any training
(docs/research/rl_switching_env.md, validation ladder step 1).

Runs the first planned push of every real scan with the nominal actuator / perception model, force adaptation off
and on, and prints the env statistics next to the robot's (2026-11-20 runs; measured from traj.npz the same way):
    near-pin static share (tip <= 6 mm from the pin outline in C3, pin < 3 mm net in 3 s)
      robot: 64-71 % without ff-adapt (1257 71 %, 1335 64 %), 54 % with (1549)
    push time (s, pushes that reached / stopped graspable): robot median ~13-21 s, long tail to 120 s
    repositions per push: robot ~1-2
    landing error vs the planned target: robot 13-39 mm (pins stop early on "graspable")
Override actuator parameters with --set k=v (keys of push_env.DEFAULT_RAND, e.g. f_s=1.0 k_c=3e4 m_ee=2.0).

    calibrate_env.py --workers 32 [--seeds 2] [--set f_s=0.8]
"""
import argparse
import ast
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import push_env as E  # noqa: E402

ROBOT = dict(static_off=(0.64, 0.71), static_on=0.54, time_median=(13.0, 21.0), repos=(1.0, 2.0), land_mm=(13.0, 39.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--t-lim", type=float, default=60.0)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--tool-off", type=float, default=0.0, help="per-episode tool-tip offset of this radius [m], random "
                    "direction (tool calibration error; the real tool varies 3-7 mm between calibrations)")
    ap.add_argument("--scans", default=os.path.expanduser("~/ci_mpc_runs/real/mpc_free/pinpush_1*/scan_1/pinsee/pins.json"))
    ap.add_argument("--out", default=os.path.expanduser("~/ci_mpc_runs/rl/calib.json"))
    a = ap.parse_args()
    rand = dict(E.DEFAULT_RAND)
    for kv in a.set:
        k_, v_ = kv.split("=", 1)
        rand[k_] = ast.literal_eval(v_)
    scenes = E.scenes_from_scans(sorted(glob.glob(a.scans)))
    jobs, tags = [], []
    rng = np.random.default_rng(7)
    for ffa in (None, {}):
        for s in scenes:
            for sd in range(a.seeds):
                rr = dict(rand)
                if a.tool_off > 0:
                    ang = rng.uniform(0, 2 * np.pi)
                    rr["tool_off"] = (a.tool_off * np.cos(ang), a.tool_off * np.sin(ang))
                jobs.append(dict(scene=s, theta=dict(ffa=ffa), rand=rr, seed=sd, t_lim=a.t_lim))
                tags.append(("on" if ffa is not None else "off", s["src"], sd))
    t0 = time.time()
    res = E.run_batch(jobs, a.workers)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(dict(rand=rand, tags=tags, res=res), open(a.out, "w"), indent=1, default=float)
    print(f"calibrate_env: {len(res)} episodes, {len(scenes)} scenes x {a.seeds} seeds x ffa off/on, {time.time() - t0:.0f} s wall; "
          f"actuator {json.dumps({k: rand[k] for k in ('f_s', 'k_imp', 'd_imp', 'm_ee', 'k_c', 'mu_g', 'm_pin')})}")
    for mode in ("off", "on"):
        R = [r for r, tg in zip(res, tags) if tg[0] == mode]
        err = sum(r.get("stop") == "error" for r in R)
        ok = [r for r in R if r.get("stop") != "error"]
        st = [r["near_static_share"] for r in ok if r.get("near_t", 0) > 1.0]
        tt = [r["t"] for r in ok if r["success"]]
        print(f"  ffa {mode:3s}: success {np.mean([r['success'] for r in ok]):.0%} | near-pin static median {np.median(st) if st else float('nan'):.0%} "
              f"| push time (success) median {np.median(tt) if tt else float('nan'):.1f} s | repos/push {np.mean([r['n_repos'] for r in ok]):.1f} "
              f"| landing err median {np.median([r['land_err_mm'] for r in ok]):.0f} mm | stops {dict((s_, sum(r['stop'] == s_ for r in ok)) for s_ in set(r['stop'] for r in ok))}"
              f"{' | ERRORS ' + str(err) if err else ''}")
    print(f"  robot     : near-pin static {ROBOT['static_off'][0]:.0%}-{ROBOT['static_off'][1]:.0%} (off), {ROBOT['static_on']:.0%} (on) | "
          f"push time median {ROBOT['time_median'][0]:.0f}-{ROBOT['time_median'][1]:.0f} s | repos/push {ROBOT['repos'][0]:.0f}-{ROBOT['repos'][1]:.0f} | "
          f"landing err {ROBOT['land_mm'][0]:.0f}-{ROBOT['land_mm'][1]:.0f} mm")


if __name__ == "__main__":
    main()
