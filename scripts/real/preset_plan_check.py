#!/usr/bin/env python3
"""Dry run of a robot preset's PLANNER on a recorded robot state (user 2026-12-15): no ROS, no robot, no motion.

Takes the effective planner cfg the runner would use (push_c3plus_real.py --dump-planner-cfg) and the first logged
state of a recorded pin push (dash.jsonl: tracked pin pose, pusher, goal; summary.json: table height, the scanned
other pins), builds the runner's state vector and clutter list exactly as push_c3plus_real.py does, and calls the
runner's own planner functions (push_c3plus.w_init / w_reset_goal / w_cycle) for --cycles replans of the frozen state,
with the real-time progress clock the runner passes for cp.progress_window_s. Prints per cycle: mode (c3 / repos), solve
wall time, costs, and which QP solver answered (HPIPM balance / robust / OSQP fallback) in this process.

    python3 scripts/real/preset_plan_check.py --dump DUMP.json --push ~/ci_mpc_runs/real/mpc_free/pinpush_1706/push_1
Exit 0 = every cycle returned a plan (c3 or repos) with finite cost; 1 otherwise.
"""
import argparse
import collections
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import push_c3plus_real  # noqa: E402,F401  (sys.path setup of the runner: push_c3plus, ci_mpc_planner)
import push_c3plus as pc  # noqa: E402
from ci_mpc_planner.c3plus import c3plus_hpipm as CH  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--push", required=True, help="recorded push dir (dash.jsonl, summary.json)")
    ap.add_argument("--cycles", type=int, default=6)
    a = ap.parse_args()
    d = json.load(open(a.dump))
    cfg, args = d["planner_cfg"], d["args"]
    summ = json.load(open(os.path.join(a.push, "summary.json")))
    st = next(json.loads(ln)["data"] for ln in open(os.path.join(a.push, "dash.jsonl"))
              if json.loads(ln).get("type") == "state")
    table_z = float(summ["table_z"])
    cfg = dict(cfg, table_z=table_z)
    others = summ.get("others") or []
    # state vector as push_c3plus_real.state(): pusher, pin quat, pin pos (above the table), velocities 0 (frozen)
    bx, by, byaw = st["box"]
    x = np.zeros(19)
    x[0:3] = np.asarray(st["ee"], float) - [0, 0, table_z]
    x[3:7] = [math.cos(byaw / 2), 0.0, 0.0, math.sin(byaw / 2)]
    x[7:10] = [bx, by, 0.005]
    clutter = [dict(kind="pin", pos=[o[0], o[1], table_z + 0.005 if int(args["multi"]) > 0 else 0.0],
                    quat_wxyz=[math.cos(o[2] / 2), 0.0, 0.0, math.sin(o[2] / 2)], lin_vel=[0.0, 0.0, 0.0],
                    ang_vel=[0.0, 0.0, 0.0], mass=float(args["mass"])) for o in others] or None
    used = collections.Counter()
    _orig = CH.solve_hpipm

    def counted(*aa, **kw):
        out = _orig(*aa, **kw)
        used.update(out.get("qp_solver_used", []) if isinstance(out, dict) else ["?"])
        return out
    CH.solve_hpipm = counted
    print(f"preset_plan_check: {os.path.basename(os.path.dirname(a.push.rstrip('/')))}/{os.path.basename(a.push)} "
          f"state t {st['t']:.1f} s: pin ({bx:.4f}, {by:.4f}, {math.degrees(byaw):.1f} deg), pusher "
          f"{np.round(np.asarray(st['ee']) * 1e3, 1).tolist()} mm, goal {np.round(st['goal'][:2], 4).tolist()} "
          f"{math.degrees(st['goal'][2]):.1f} deg, {len(others)} other pins, table z {table_z * 1e3:.1f} mm", flush=True)
    t0 = time.perf_counter()
    pc.w_init(cfg)
    ctrl = pc._C["ctrl"]
    o, c = ctrl.c3o, ctrl.cp
    print(f"preset_plan_check: planner built in {time.perf_counter() - t0:.1f} s: qp_solver {o.qp_solver}, "
          f"final_zero_tol {getattr(o, 'final_zero_tol', 0.0)}, scale_fixed {o.scale_fixed}, N {o.N}, admm "
          f"{o.admm_iter}, switch_on_infeasible {c.switch_on_infeasible}, use_predicted_x0 {c.use_predicted_x0}, "
          f"progress_window_s {c.progress_window_s}, eval_workers {c.eval_workers}", flush=True)
    pc.w_reset_goal(np.asarray(st["goal"][:2], float), float(st["goal"][2]))
    ok, last = True, None
    period = float(args["period"])
    for k in range(a.cycles):
        t = 1.0 + k * period
        w0 = time.perf_counter()
        r = pc.w_cycle(x, t, last, None, clutter, k * period if c.progress_window_s > 0 else None)
        last = time.perf_counter() - w0
        cost = r.get("best", r.get("curr"))
        good = r.get("mode") in ("c3", "repos") and r.get("p") is not None and np.all(np.isfinite(np.asarray(r["p"])))
        ok &= bool(good)
        p_ = np.asarray(r["p"]) if r.get("p") is not None else None
        print(f"  cycle {k}: mode {r.get('mode')}, solve {1e3 * last:.0f} ms, knots "
              f"{0 if p_ is None else len(p_)}, first set-point "
              f"{None if p_ is None else np.round((p_[0] + [0, 0, table_z]) * 1e3, 1).tolist()} mm, "
              f"pos err {1e3 * r.get('pos_err', float('nan')):.1f} mm, cost curr {r.get('curr')} best {cost}"
              + ("" if good else "  <-- NO VALID PLAN"), flush=True)
    print(f"preset_plan_check: QP answers in this process (candidates run in {c.eval_workers} workers): "
          f"{dict(used) or 'none recorded'}; {'OK' if ok else 'FAILED'}", flush=True)
    if getattr(ctrl, "pool", None) is not None:
        ctrl.pool.shutdown(wait=False, cancel_futures=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
