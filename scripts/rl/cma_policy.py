#!/usr/bin/env python3
"""RL level 2 (src-f1, 2026-11-23 night): CMA-ES over the LEARNED DECISION RULE of C3+ (controller cp.policy_c /
cp.policy_r: linear scores over observed features instead of the fixed switching rules), started exactly at the hand
rules (checked: identical episodes). Same driver as cma_exec.py (logged robot push starts, 16 per candidate, held-out
pinpush_1749 at the end), plant = robot-log-recalibrated push_env when --recal is given (tracker model + impact e +
landing), else the Isaac-calibrated plant.

--stack exec: today's robot stack (executor, C3+ first contact, ForceAdapt gap 1.5 mm / normal, cma2-free defaults);
--stack lean: force adaptation only (PDGffa-like: runner start, ForceAdapt defaults, no executor).
Weights searched in [-4, 4]; 16 parameters.
--stack honest (2026-11-24 night): the honest planner (quasi_dynamic + limit_surface + ls_v_nom 0.1 + x_from_rollout,
ADMM 8) with the robot's honest hand settings (1757 / 1809 / 1905), ForceAdapt off, IDEAL tip (user: position control is
the robot plan -> tip tracks its set-point: f_s 0.6 N at K 2500 = 0.24 mm band, no offset), plus 3 weights of the learned
candidate SELECTION cp.policy_s (init 0 = the sampler's own ranking); 19 parameters. Plant from --recal-honest
(honest_replay_calib.json: restitution e of its best config; robot tracker model). Training scenes = all logged push
starts (old runs + 1757 + 1809), held out 1749 + 1754 + 1905.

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
import numpy as np  # noqa: E402

FC = ["bias", "rule_cheaper", "rule_progress", "rule_infeasible", "cost_margin", "progress_ratio", "push_cos", "gap",
      "t_mode", "pin_speed"]
FR = ["bias", "rule_rc3", "push_cos", "margin", "gap", "t_mode"]
FS = ["side_cos", "gap", "travel"]
INIT_C = [-1, 2, 2, 2, 0, 0, 0, 0, 0, 0]
INIT_R = [-1, 2, 0, 0, 0, 0]
INIT_S = [0, 0, 0]
HONEST_PLANNER = dict(qd=True, ground_model="limit_surface", ls_v_nom=0.1, x_rollout=True, admm=8)
IDEAL_TIP = dict(f_s=0.6, tip_bias=(0.0, 0.0))
STACKS = {
    "exec": dict(fixed=dict(C.FIXED, c3_to_repos_frac=0.9, repos_to_repos_frac_pos=0.9, progress_loops=48),
                 ffa=dict(C.FFA_FIXED, up=2.5, v_hi=0.025)),
    "lean": dict(fixed=dict(buffer_distance=0.010, sample_clearance=0.008, c3_min_clearance=0.003, progress_loops=64),
                 ffa=dict()),
    "honest": dict(fixed=dict(w_Q=8000.0, w_Q_pos=5000.0, repos_height=0.04, progress_loops=64, buffer_distance=0.010,
                              sample_clearance=0.008, ang_tol=0.2, progress_drop=0.1, c3_vertical_first=0.002,
                              repos_vertical_descent=True),
                   ffa=None),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stack", choices=list(STACKS), default="exec")
    ap.add_argument("--recal", default="", help="robot_replay_calib.json: use its best plant config (e, tracker model)")
    ap.add_argument("--recal-honest", default="", help="honest_replay_calib.json (with --stack honest): e of its best config")
    ap.add_argument("--set", action="append", default=[], help="extra fixed cp KEY=VAL (e.g. repos_eval_contact=0.001)")
    ap.add_argument("--gens", type=int, default=40)
    ap.add_argument("--lam", type=int, default=12)
    ap.add_argument("--scenes", type=int, default=16)
    ap.add_argument("--workers", type=int, default=14)
    a, rest = ap.parse_known_args()
    st = STACKS[a.stack]
    honest = a.stack == "honest"
    import ast
    for kv in a.set:
        k_, v_ = kv.split("=", 1)
        st["fixed"][k_] = ast.literal_eval(v_)
    C.PARAMS = ([(f"c_{n}", float(v), -4.0, 4.0, False, "pol_c") for n, v in zip(FC, INIT_C)] +
                [(f"r_{n}", float(v), -4.0, 4.0, False, "pol_r") for n, v in zip(FR, INIT_R)] +
                ([(f"s_{n}", float(v), -4.0, 4.0, False, "pol_s") for n, v in zip(FS, INIT_S)] if honest else []))

    def theta_of(vals, plan_period=0.2):
        th = dict(st["fixed"])
        th["policy_c"] = tuple(float(v) for v in vals[:len(FC)])
        th["policy_r"] = tuple(float(v) for v in vals[len(FC):len(FC) + len(FR)])
        if honest:
            th["policy_s"] = tuple(float(v) for v in vals[len(FC) + len(FR):])
        th["ffa"] = dict(st["ffa"]) if st["ffa"] is not None else None
        return th
    C.theta_of = theta_of
    if honest:
        import robot_replay_calib as RC
        C.TRAIN_RUNS = list(C.TRAIN_RUNS) + ["pinpush_1757", "pinpush_1809"]
        C.HELD_RUNS = ["pinpush_1749", "pinpush_1754", "pinpush_1905"]
        tm = json.load(open(os.path.expanduser("~/ci_mpc_runs/rl/tracker_model.json")))
        extra = dict(IDEAL_TIP, trk_near=1e-3 * tm["near"]["xy_std_mm"], trk_near_yaw=math.radians(tm["near"]["yaw_std_deg"]),
                     trk_jump_rate=tm["near"]["jumps_per_s"], trk_pos=1e-3 * tm["far"]["xy_std_mm"],
                     trk_yaw=math.radians(tm["far"]["yaw_std_deg"]), latency=tm["latency_s"], trk_rate=tm["update_hz"],
                     plan_lat=0.045)                                   # honest robot runs: solve median 40-47 ms
        E.RAND_RANGES["tool_off"] = (0.0007, 0.0008)    # measured tipcal spread 0.73 mm, random direction (sample_rand)
        if a.recal_honest:
            extra["restitution"] = float(json.load(open(a.recal_honest))["best"]["cfg"]["e"])
        orig_h = C.jobs_for

        def jobs_for_h(theta, pushes, rands, seeds):
            js = orig_h(theta, pushes, rands, seeds)
            for j in js:
                j["rand"] = dict(j["rand"], **extra)       # after sample_rand: the ideal tip / tracker model win
                # plant tip-pin friction is NOT calibrated (honest_replay_calib pass 3: 0.2 / 0.42 / 0.7 all fail the
                # static share) -> randomised per episode so the search cannot exploit one value
                j["rand"]["mu_ee_plant"] = float(np.random.default_rng(int(j["seed"]) % (1 << 31)).uniform(0.2, 0.7))
                j["landing"] = True
                j["planner"] = dict(HONEST_PLANNER)
                j["plan_period"] = 0.07                                   # runner --period (robot)
            return js
        C.jobs_for = jobs_for_h
        print(f"cma_policy: honest planner {HONEST_PLANNER}, ideal tip {IDEAL_TIP}, restitution "
              f"{extra.get('restitution', 'env default')}, fixed {st['fixed']}", flush=True)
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
