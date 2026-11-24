#!/usr/bin/env python3
"""Closed-loop check of the robot line-executor port (2026-11-24, user-approved REFERENCE baseline; C3+ stays) on logged
robot push starts: the same pushes (scene, start tip) replayed in push_env with (a) the C3+ settings the robot ran
(robot_replay_calib.replay jobs) and (b) push_c3plus_real --executor line with its robot defaults (lead 2 mm, standoff
clearance 2 mm, 0.07 s period, no solve latency). Same randomisation (fitted robot tracker, 2 mm tool offset, launch e).
Metrics as robot_replay_calib: success (graspable / at goal), neighbour stops, landings, repositions, time.
CAVEAT: push_env fails the robot calibration (success 22-40 points pessimistic for C3+, PROGRESS 11-24 08:45): compare
the two executors with each other, not with the robot.

  line_check.py [--seeds 4] [--workers 8] [--runs pinpush_1549 ...]
"""
import argparse
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import push_env as E  # noqa: E402
import robot_replay_calib as RC  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--runs", nargs="*", default=RC.FIT_RUNS + RC.HELD_RUNS)
    ap.add_argument("--e", type=float, default=1.0, help="impact restitution (robot_replay_calib best: 1.0)")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    import json
    P = RC.load(a.runs)
    if a.limit:
        P = P[:a.limit]
    tm = json.load(open(os.path.expanduser("~/ci_mpc_runs/rl/tracker_model.json")))
    trk = dict(trk_near=1e-3 * tm["near"]["xy_std_mm"], trk_near_yaw=math.radians(tm["near"]["yaw_std_deg"]),
               trk_jump_rate=tm["near"]["jumps_per_s"], trk_pos=1e-3 * tm["far"]["xy_std_mm"],
               trk_yaw=math.radians(tm["far"]["yaw_std_deg"]), latency=tm["latency_s"], trk_rate=tm["update_hz"])
    jobs, meta = [], []
    for pi, p in enumerate(P):
        for sd in range(a.seeds):
            rng = np.random.default_rng(1000 * pi + sd)
            ang = rng.uniform(0, 2 * math.pi)
            base = dict(E.DEFAULT_RAND, f_s=1.4, restitution=a.e, tool_off=(0.002 * math.cos(ang), 0.002 * math.sin(ang)),
                        **trk)
            t_lim = min(max(p["robot"]["t"], 20.0), 120.0)
            pl_c3 = dict(admm=p["admm"], multi=p["multi"]) if p["multi"] else dict(admm=p["admm"])
            jobs.append(dict(scene=p["scene"], theta=dict(p["theta"]), rand=dict(base, plan_lat=0.17), seed=sd, t_lim=t_lim,
                             start_tip=p["start_tip"], landing=True, planner=pl_c3))
            meta.append((pi, "c3 (robot settings)"))
            th = {k: v for k, v in p["theta"].items() if k != "ffa"}
            jobs.append(dict(scene=p["scene"], theta=dict(th, ffa=None), rand=dict(base, plan_lat=0.0), seed=sd, t_lim=t_lim,
                             start_tip=p["start_tip"], landing=True, plan_period=0.07,
                             planner=dict(admm=p["admm"], executor="line", line_lead=0.002, line_clear=0.002, line_fixdir=True)))
            meta.append((pi, "line (robot port)"))
    print(f"line_check: {len(P)} robot pushes x {a.seeds} seeds x 2 executors = {len(jobs)} episodes", flush=True)
    res = E.run_batch(jobs, a.workers)
    rob = dict(succ=np.mean([p["robot"]["succ"] for p in P]), nb=np.mean([p["robot"]["nb"] for p in P]),
               land=np.mean([p["robot"]["land"] for p in P]), repos=np.mean([p["robot"]["repos"] for p in P]),
               t=np.median([p["robot"]["t"] for p in P]))
    print(f"{'robot (logged, C3+)':22s} success {rob['succ']:.0%} | neighbour {rob['nb']:.0%} | landing {rob['land']:.0%} | "
          f"repos/push {rob['repos']:.1f} | t median {rob['t']:.0f} s | n {len(P)}")
    for ex in ("c3 (robot settings)", "line (robot port)"):
        R = [r for (pi, m), r in zip(meta, res) if m == ex and r.get("stop") != "error"]
        err = sum(1 for (pi, m), r in zip(meta, res) if m == ex and r.get("stop") == "error")
        print(f"{ex:22s} success {np.mean([r['success'] for r in R]):.0%} | neighbour "
              f"{np.mean([r['stop'] == 'neighbour' for r in R]):.0%} | landing {np.mean([r['stop'] == 'landing' for r in R]):.0%}"
              f" | repos/push {np.mean([r.get('n_repos', 0) for r in R]):.1f} | t median {np.median([r['t'] for r in R]):.0f} s"
              f" | timeouts {np.mean([r['stop'] in (None, 'timeout') for r in R]):.0%} | n {len(R)} (errors {err})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
