#!/usr/bin/env python3
"""Fake-robot dry run of the robot STOP-AND-GO mode (push_c3plus_real.py --stop-and-go, 2026-12-10; prepared, not
deployed): the robot's planner configuration of the s 0.13 hardware runs (pinpush_1706 summary args) + the H1 rules
(stop-and-go K 4, 12 mm standoff, HPIPM, final_zero_tol 0, the velocity fix, hand-yaw input logging) against
fake_push_robot.py --pin (measured track noise / rate / latency), one pin, 3 cm goals. Checks the CODE PATH (no crash, no
abort, settle -> plan -> K knots -> settle cycles, HPIPM solves, goal rule), NOT performance (kinematic fake pin).
Reference config "r1706" = the same planner without stop-and-go (the runner as deployed).

    sg_fake_check.py [--out ~/ci_mpc_runs/sg_fake] [--configs sg r1706] [--domain 88]
"""
import argparse
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pin_sweep as PS  # noqa: E402

PS.TOOL = os.path.expanduser("~/ci_mpc_runs/real/mpc_free/tool_1040/tipcal/tool_tip.yaml")   # the 12-02/03 tool
# pinpush_1706 push_3 summary.json args (planner sets in order; the later value of a key wins)
R1706_SETS = ["cp.w_Q=80.0", "cp.w_Q_pos=50.0", "cp.extra_stay=1.0", "pp.mu_oo=0.3", "cp.sample_objects=primary",
              "c3.rho_scale=3.0", "cp.progress_drop=0.5", "cp.progress_loops=16", "cp.buffer_distance=0.008",
              "cp.sample_clearance=0.0075", "cp.repos_height=0.03", "cp.sample_parts=()", "cp.obstacle_clearance=-1.0",
              "c3.seed_oo=True", "cp.policy_s=(1.26,0.0,0.0)", "cp.reach_min=0.15", "cp.c3_vertical_first=0.002",
              "c3.scale_fixed=0.13", "c3.lam_off_gap=0.010", "c3.ground_dissipative=True", "cp.eval_workers=4",
              "cp.predict_clamp_dt=0.025", "c3.lam_nonneg=True", "cp.close_gap=True", "cp.rank_rollout=qs",
              "cp.rank_cost=position"]
R1706 = ["--object", "pin", "--mass", "0.0226", "--mu-ee", "0.2", "--tracker", "external", "--gripper-max-width", "-1",
         "--z-push", "0.008", "--z-floor", "0.006", "--table-guard", "0.004", "--max-speed", "0.10", "--max-force", "8.0",
         "--look-z", "0", "--N", "7", "--admm", "3", "--g-scale", "1.0", "--samples", "4", "--repos-speed", "0.1",
         "--first-contact", "runner", "--hand-yaw", "cost", "--flat-push", "on", "--start-z", "0.03",
         "--start-back", "0.04", "--timeout", "120", "--set", "cp.ang_tol=0.2"] + \
    [x for s_ in R1706_SETS for x in ("--set", s_)]
# H1 rules + robot stop-and-go (user 2026-12-10, item 5)
SG = R1706 + ["--stop-and-go", "--sg-k", "4", "--set", "cp.use_predicted_x0=False", "--set", "cp.progress_window_s=5.1",
              "--no-stop-graspable", "--neighbour-guard", "0", "--timeout", "90", "--set", "cp.ang_tol=0.1",
              "--start-head", "0.012", "--set", "c3.qp_solver=hpipm", "--set", "c3.final_zero_tol=0.0",
              "--set", "cp.switch_on_infeasible=True", "--fix-ee-velocity", "--log-yaw-inputs"]
PS.CONFIGS["r1706"] = R1706
PS.CONFIGS["sg"] = SG
# robot preset h1_pin_best (user 2026-12-15; robot_preset.py): the H1 test-stage pin winner in real time (no stop-and-go):
# the code path of the robot launch (preset load, progress window on the real-time clock, HPIPM, --fix-ee-velocity)
PS.CONFIGS["h1pb"] = R1706 + ["--preset", "h1_pin_best"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/ci_mpc_runs/sg_fake"))
    ap.add_argument("--configs", nargs="+", default=["sg", "r1706"])
    ap.add_argument("--domain", type=int, default=88)
    ap.add_argument("--goals", default="0.03,0;0,0.03;-0.03,0;0,-0.03")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = []
    for c in a.configs:
        for g in a.goals.split(";"):
            gx, gy = (float(v) for v in g.split(","))
            sc = dict(pin=(0.45, 0.0, 30.0), goal=(gx, gy), seed=0)
            r = PS.run_job(c, sc, a.domain, a.out)
            d = os.path.join(a.out, "runs", PS.key(c, sc).replace("|", "_").replace(" ", "").replace("(", "")
                             .replace(")", "").replace(",", "_"), "run")
            try:                                   # stop-and-go cycles: settle times, cap hits
                L = [json.loads(l_) for l_ in open(os.path.join(d, "sg_cycles.jsonl"))]
                r.update(sg_cycles=len(L), sg_settle_med_s=sorted(x["settle_s"] for x in L)[len(L) // 2] if L else None,
                         sg_cap_hits=sum(x["cap"] for x in L))
            except OSError:
                pass
            try:
                lg = [json.loads(l_) for l_ in open(os.path.join(d, "log.jsonl"))]
                ms = sorted(x["wall_ms"] for x in lg if x.get("mode") == "c3" and x.get("wall_ms"))
                r.update(c3_solves=len(ms), c3_ms_med=ms[len(ms) // 2] if ms else None,
                         modes=dict(collections.Counter(x.get("mode") for x in lg)))
            except OSError:
                pass
            res.append(r)
            with open(os.path.join(a.out, "jobs.jsonl"), "a") as f:
                f.write(json.dumps(r) + "\n")
            print(json.dumps({k: r.get(k) for k in ("key", "rc", "reached", "t", "err_mm", "true_err_mm", "moved_mm",
                                                    "pusher_min_z_mm", "aborted", "sg_cycles", "sg_settle_med_s",
                                                    "sg_cap_hits", "c3_solves", "c3_ms_med", "modes", "error")}), flush=True)


if __name__ == "__main__":
    main()
