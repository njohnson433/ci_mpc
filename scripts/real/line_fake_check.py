#!/usr/bin/env python3
"""Fake-robot check of push_c3plus_real.py --executor line (2026-11-24): the real runner (start, safety aborts, stop
rules, set-point publishing) against fake_push_robot.py --pin (pusher-pin friction, measured track noise / rate / latency),
one pin, 3 cm goals in 4 directions x 2 pin yaws, sequential on ROS domain 87. Uses pin_sweep.run_job's harness.

  line_fake_check.py --out ~/ci_mpc_runs/line_fake
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pin_sweep as PS  # noqa: E402

TOOL = os.path.expanduser("~/ci_mpc_runs/real/mpc_free/tool_0845/tipcal/tool_tip.yaml")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/ci_mpc_runs/line_fake"))
    a = ap.parse_args()
    PS.TOOL = TOOL
    PS.CONFIGS["line"] = list(PS.V6) + ["--executor", "line"]
    res = []
    for yaw in (0.0, 60.0):
        for gx, gy in ((0.03, 0.0), (0.0, 0.03), (-0.03, 0.0), (0.0, -0.03)):
            sc = dict(pin=(0.45, 0.0, yaw), goal=(gx, gy), seed=0)
            r = PS.run_job("line", sc, 87, a.out)
            res.append(r)
            print(json.dumps({k: r.get(k) for k in ("key", "rc", "reached", "t", "err_mm", "true_err_mm", "moved_mm",
                                                    "pusher_min_z_mm", "aborted", "error")}), flush=True)
    n = sum(1 for r in res if r.get("reached"))
    print(f"line_fake_check: reached {n}/{len(res)}; aborts {sum(1 for r in res if r.get('aborted'))}; "
          f"min pusher z {min((r.get('pusher_min_z_mm') or 99) for r in res):.1f} mm", flush=True)


if __name__ == "__main__":
    main()
