#!/usr/bin/env python3
"""Problem 1 closed loop in push_env (2026-11-24): does removing the propulsion artefact at its source let C3+ push
without the force integrator? (docs/research/propulsion_artifact_proof.md, prediction P1.)

Logged robot push starts (robot_replay_calib FIT + HELD runs), each with its run's controller settings (theta) and the
fitted tracker / tool-offset randomisation, as line_check.py. 2 x 2 levers:
  planner  S  = the robot stack (dynamic model, ground friction cones, ADMM as run)
           SL = quasi_dynamic + ground_model limit_surface + ls_v_nom 0.1 + x_from_rollout, ADMM 8 (no ground
                complementarity: lemmas L1-L3 cannot occur; plan states = exact rollout of its inputs)
  ForceAdapt off / on (gap 1.5 mm, normal_dir, up 2.5 N/s, v_hi 25 mm/s: the PDGffa-style integrator outside the plan)
Prediction from the proof: S needs ForceAdapt (S-off << S-on); SL pushes without it (SL-off ~ SL-on, SL-off >> S-off).
CAVEAT: push_env is pessimistic vs the robot for C3+ (calibration FAIL, PROGRESS 11-24 08:45): compare variants with
each other only.

  honest_check.py [--seeds 2] [--workers 6] [--limit 0]
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import push_env as E  # noqa: E402
import robot_replay_calib as RC  # noqa: E402

FFA = dict(up=2.5, v_hi=0.025, gap=0.0015, normal_dir=1.0)
LS = dict(qd=True, ground_model="limit_surface", ls_v_nom=0.1, x_rollout=True, admm=8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--runs", nargs="*", default=RC.FIT_RUNS + RC.HELD_RUNS)
    a = ap.parse_args()
    P = RC.load(a.runs)
    if a.limit:
        P = P[:a.limit]
    tm = json.load(open(os.path.expanduser("~/ci_mpc_runs/rl/tracker_model.json")))
    trk = dict(trk_near=1e-3 * tm["near"]["xy_std_mm"], trk_near_yaw=math.radians(tm["near"]["yaw_std_deg"]),
               trk_jump_rate=tm["near"]["jumps_per_s"], trk_pos=1e-3 * tm["far"]["xy_std_mm"],
               trk_yaw=math.radians(tm["far"]["yaw_std_deg"]), latency=tm["latency_s"], trk_rate=tm["update_hz"])
    V = ["S  robot model, ffa off", "S  robot model, ffa on", "SL limit surface + rollout, ffa off", "SL limit surface + rollout, ffa on"]
    jobs, meta = [], []
    for pi, p in enumerate(P):
        for sd in range(a.seeds):
            rng = np.random.default_rng(1000 * pi + sd)
            ang = rng.uniform(0, 2 * math.pi)
            rand = dict(E.DEFAULT_RAND, f_s=1.4, restitution=1.0, plan_lat=0.17,
                        tool_off=(0.002 * math.cos(ang), 0.002 * math.sin(ang)), **trk)
            t_lim = min(max(p["robot"]["t"], 20.0), 120.0)
            th = {k: v for k, v in p["theta"].items() if k != "ffa"}
            for vn in V:
                pl = dict(LS) if vn.startswith("SL") else dict(admm=p["admm"])
                jobs.append(dict(scene=p["scene"], theta=dict(th, ffa=dict(FFA) if vn.endswith("on") else None),
                                 rand=dict(rand), seed=sd, t_lim=t_lim, start_tip=p["start_tip"], landing=True, planner=pl))
                meta.append((pi, vn))
    print(f"honest_check: {len(P)} robot pushes x {a.seeds} seeds x {len(V)} variants = {len(jobs)} episodes", flush=True)
    res = E.run_batch(jobs, a.workers)
    held = {pi for pi, p in enumerate(P) if any(h in p.get("dir", "") for h in RC.HELD_RUNS)}
    for vn in V:
        R = [r for (pi, m), r in zip(meta, res) if m == vn and r.get("stop") != "error"]
        err = sum(1 for (pi, m), r in zip(meta, res) if m == vn and r.get("stop") == "error")
        ts = [r["t"] for r in R if r["success"]]
        st = sum(r.get("near_static_share", 0) * r.get("near_t", 0) for r in R) / max(sum(r.get("near_t", 0) for r in R), 1e-9)
        print(f"{vn:36s} success {np.mean([r['success'] for r in R]):.0%} | t succ median "
              f"{np.median(ts) if ts else float('nan'):5.1f} s | stall near pin {st:.0%} | neighbour "
              f"{np.mean([r['stop'] == 'neighbour' for r in R]):.0%} | landing {np.mean([r['stop'] == 'landing' for r in R]):.0%} | "
              f"repos/push {np.mean([r.get('n_repos', 0) for r in R]):.1f} | timeouts "
              f"{np.mean([r['stop'] in (None, 'timeout') for r in R]):.0%} | n {len(R)} (errors {err})", flush=True)
    out = os.path.expanduser("~/ci_mpc_runs/rl/honest_check.json")
    json.dump([dict(pi=pi, v=m, **{k: v for k, v in r.items() if isinstance(v, (int, float, str, bool, type(None)))})
               for (pi, m), r in zip(meta, res)], open(out, "w"))
    print(f"per-episode results: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
