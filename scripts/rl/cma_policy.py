#!/usr/bin/env python3
"""RL level 2 (src-f1, 2026-11-23 night): CMA-ES over the LEARNED DECISION RULE of C3+ (controller cp.policy_c /
cp.policy_r: linear scores over observed features instead of the fixed switching rules), started exactly at the hand
rules (checked: identical episodes). Same driver as cma_exec.py (logged robot push starts, 16 per candidate, held-out
pinpush_1749 at the end), plant = robot-log-recalibrated push_env when --recal is given (tracker model + impact e +
landing), else the Isaac-calibrated plant.

--stack exec: today's robot stack (executor, C3+ first contact, ForceAdapt gap 1.5 mm / normal, cma2-free defaults);
--stack lean: force adaptation only (PDGffa-like: runner start, ForceAdapt defaults, no executor).
Weights searched in [-4, 4]; 16 parameters.

    cma_policy.py --out ~/ci_mpc_runs/rl/pol1 --stack exec [--recal ~/ci_mpc_runs/rl/robot_replay_calib.json]
"""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cma_exec as C  # noqa: E402
import push_env as E  # noqa: E402

FC = ["bias", "rule_cheaper", "rule_progress", "rule_infeasible", "cost_margin", "progress_ratio", "push_cos", "gap",
      "t_mode", "pin_speed"]
FR = ["bias", "rule_rc3", "push_cos", "margin", "gap", "t_mode"]
INIT_C = [-1, 2, 2, 2, 0, 0, 0, 0, 0, 0]
INIT_R = [-1, 2, 0, 0, 0, 0]
STACKS = {
    "exec": dict(fixed=dict(C.FIXED, c3_to_repos_frac=0.9, repos_to_repos_frac_pos=0.9, progress_loops=48),
                 ffa=dict(C.FFA_FIXED, up=2.5, v_hi=0.025)),
    "lean": dict(fixed=dict(buffer_distance=0.010, sample_clearance=0.008, c3_min_clearance=0.003, progress_loops=64),
                 ffa=dict()),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stack", choices=list(STACKS), default="exec")
    ap.add_argument("--recal", default="", help="robot_replay_calib.json: use its best plant config (e, tracker model)")
    ap.add_argument("--gens", type=int, default=40)
    ap.add_argument("--lam", type=int, default=12)
    ap.add_argument("--scenes", type=int, default=16)
    ap.add_argument("--workers", type=int, default=14)
    a, rest = ap.parse_known_args()
    st = STACKS[a.stack]
    C.PARAMS = ([(f"c_{n}", float(v), -4.0, 4.0, False, "pol_c") for n, v in zip(FC, INIT_C)] +
                [(f"r_{n}", float(v), -4.0, 4.0, False, "pol_r") for n, v in zip(FR, INIT_R)])

    def theta_of(vals, plan_period=0.2):
        th = dict(st["fixed"])
        th["policy_c"] = tuple(float(v) for v in vals[:len(FC)])
        th["policy_r"] = tuple(float(v) for v in vals[len(FC):])
        th["ffa"] = dict(st["ffa"])
        return th
    C.theta_of = theta_of
    if a.recal:      # plant: tracker model + restitution of the replay calibration's best config, landing on
        best = json.load(open(a.recal))["best"]["cfg"]
        tm = json.load(open(os.path.expanduser("~/ci_mpc_runs/rl/tracker_model.json")))
        extra = dict(restitution=best["e"])
        if best.get("trk", True):
            extra.update(trk_near=1e-3 * tm["near"]["xy_std_mm"], trk_near_yaw=math.radians(tm["near"]["yaw_std_deg"]),
                         trk_jump_rate=tm["near"]["jumps_per_s"], trk_pos=1e-3 * tm["far"]["xy_std_mm"],
                         trk_yaw=math.radians(tm["far"]["yaw_std_deg"]), latency=tm["latency_s"], trk_rate=tm["update_hz"])
        E.DEFAULT_RAND.update(extra)
        orig = C.jobs_for

        def jobs_for(theta, pushes, rands, seeds):
            js = orig(theta, pushes, rands, seeds)
            for j in js:
                j["rand"] = dict(j["rand"], **extra)
                j["landing"] = True
            return js
        C.jobs_for = jobs_for
        print(f"cma_policy: recalibrated plant {extra if 'trk_near' not in extra else dict(restitution=extra['restitution'], tracker='robot model')}", flush=True)
    print(f"cma_policy: stack {a.stack}, {len(C.PARAMS)} policy weights (init = the hand rules)", flush=True)
    sys.argv = [sys.argv[0], "--out", a.out, "--gens", str(a.gens), "--lam", str(a.lam), "--scenes", str(a.scenes),
                "--workers", str(a.workers)] + rest
    C.main()


if __name__ == "__main__":
    main()
