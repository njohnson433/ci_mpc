#!/usr/bin/env python3
"""Fake-robot dry run of the HONEST C3+ stack on the real runner (2026-11-24, before the first robot test): push_c3plus_real.py
against fake_push_robot.py --pin (measured track noise / rate / latency), one pin, 3 cm goals in 4 directions x 2 pin yaws,
sequential on ROS domain 87. Checks the code path (no crash, no abort, set-points / descent sane, solve time), NOT
performance: the fake pin is kinematic (no stiction), so it cannot stall.

  honest_fake_check.py [--out ~/ci_mpc_runs/honest_fake] [--configs honest robot]
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pin_sweep as PS  # noqa: E402

TOOL = os.path.expanduser("~/ci_mpc_runs/real/mpc_free/tool_0845/tipcal/tool_tip.yaml")
BASE = ["--admm", "8", "--N", "12", "--set", "c3.rho_scale=1.73", "--declutter-cost", "position"]
LS = ["--set", "pp.quasi_dynamic=True", "--set", "pp.ground_model=limit_surface", "--set", "pp.ls_v_nom=0.1",
      "--set", "c3.x_from_rollout=True"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/ci_mpc_runs/honest_fake"))
    ap.add_argument("--configs", nargs="+", default=["honest", "robot"])
    ap.add_argument("--domain", type=int, default=87)
    ap.add_argument("--robot-tip", action="store_true", help="fake robot with the robot's tip model (src-f1 fit 11-24: "
                    "equilibrium 2.3 mm short in +x, -0.5 mm y, 1 mm dead band)")
    a = ap.parse_args()
    PS.TOOL = TOOL
    if a.robot_tip:
        PS.REAL_FAKE = list(PS.REAL_FAKE) + ["--tip-bias", "0.0023,-0.0005", "--tip-deadband", "0.001"]
    PS.CONFIGS["honest"] = list(PS.V6) + BASE + LS + ["--ff-adapt", "off"]
    PS.CONFIGS["robot"] = list(PS.V6) + BASE + ["--ff-adapt", "on"]
    # honest + designed approach with the ROBOT derivation (src-f1 11-24, approach.py: tracker near 0.9 mm, tool 0.73 mm,
    # period 0.17 s)
    PS.CONFIGS["honest_app"] = PS.CONFIGS["honest"] + [
        "--set", "cp.start_repos=True", "--set", "cp.approach_designed=True", "--set", "cp.repos_vertical_descent=True",
        "--set", "cp.standoff_clear=0.00439", "--set", "cp.standoff_dist=0.00439", "--set", "cp.approach_gap=0.00146",
        "--set", "cp.approach_speed=0.0066", "--set", "cp.approach_cone=0.0"]
    # honest + runner set-point bias compensation (ci-mpc-45 11-24), clip 4 mm
    PS.CONFIGS["honest_bc"] = PS.CONFIGS["honest"] + ["--sp-bias-comp", "0.004"]
    os.makedirs(a.out, exist_ok=True)
    res = []
    for c in a.configs:
        for yaw in (0.0, 60.0):
            for gx, gy in ((0.03, 0.0), (0.0, 0.03), (-0.03, 0.0), (0.0, -0.03)):
                sc = dict(pin=(0.45, 0.0, yaw), goal=(gx, gy), seed=0)
                r = PS.run_job(c, sc, a.domain, a.out)
                d = os.path.join(a.out, "runs", PS.key(c, sc).replace("|", "_").replace(" ", "").replace("(", "")
                                 .replace(")", "").replace(",", "_"), "run")
                ms = []
                try:
                    for l_ in open(os.path.join(d, "dash.jsonl")):
                        m_ = re.search(r'"plan_ms": ([0-9.]+)', l_)
                        if m_ and '"mode": "c3"' in l_:
                            ms.append(float(m_.group(1)))
                except OSError:
                    pass
                r["plan_ms_med"] = sorted(ms)[len(ms) // 2] if ms else None
                try:     # approach phases (designed approach): how they ended
                    L_ = [json.loads(l_) for l_ in open(os.path.join(d, "dash.jsonl"))]
                    ph = [x["data"] for x in L_ if x["type"] == "plan"]
                    r["n_approach"] = sum(1 for x in ph if "approach" in str(x.get("reason", "")) or x.get("phase") == "approach")
                    r["reasons"] = sorted({str(x.get("reason")) for x in ph if x.get("reason")})
                except OSError:
                    pass
                res.append(r)
                with open(os.path.join(a.out, "jobs.jsonl"), "a") as f:
                    f.write(json.dumps(r) + "\n")
                print(json.dumps({k: r.get(k) for k in ("key", "rc", "reached", "t", "err_mm", "true_err_mm", "moved_mm",
                                                        "pusher_min_z_mm", "aborted", "plan_ms_med", "n_approach", "reasons", "error")}), flush=True)
    for c in a.configs:
        R = [r for r in res if r["config"] == c]
        ok = [r for r in R if r.get("reached")]
        ms = [r["plan_ms_med"] for r in R if r.get("plan_ms_med")]
        print(f"{c}: reached {len(ok)}/{len(R)}; aborts {sum(1 for r in R if r.get('aborted'))}; non-zero rc "
              f"{sum(1 for r in R if r.get('rc'))}; min pusher z {min((r.get('pusher_min_z_mm') or 99) for r in R):.1f} mm; "
              f"plan ms median {sorted(ms)[len(ms) // 2] if ms else None}", flush=True)


if __name__ == "__main__":
    main()
