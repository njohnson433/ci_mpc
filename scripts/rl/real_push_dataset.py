#!/usr/bin/env python3
"""Phase 0.1 of docs/PLAN_principled_2026-11-26.md: one dataset of every logged real pinpush push.

Per push: the run's settings (controller llc_mode, ff-adapt, push-integral, qd_k_ee, multi, planner stack via
robot_replay_calib.run_theta) and statistics computed from the robot logs. The push-level statistics reuse
honest_replay_calib.shape_metrics (the function the simulator side is measured with), so robot and simulator stay
comparable. Added for the subsystem models (0.2 controller, 0.3 perception, 0.4 contact):
  stalls        lengths [s] of C3 episodes with the tip < 25 mm from the pin centre and the pin < 2 mm/s (traj rate)
  track_err     |set-point - tip| xy [mm] in C3 (median / p90) and while stalled (median)
  lead_static   set-point lead toward the pin while stalled [mm] (median)
  gap           perceived tip-pin gap in C3 from log.jsonl ee_gap [mm] (median / p10 / p90)
  cams          share of pin-track messages near the tip (< 40 mm) with ONE camera; two-camera disagreement [mm]
  jumps         track steps > 5 mm within 0.1 s while the tip is > 40 mm away (perception jumps, pin not pushed)
Output: JSON lines, one push per line.
    real_push_dataset.py [--out ~/ci_mpc_runs/rl/real_push_dataset.jsonl] [--runs pinpush_1546,...]
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import honest_replay_calib as HC  # noqa: E402
import robot_replay_calib as RC  # noqa: E402


def run_settings(run_dir):
    """controller and runner options of a run (params.yaml = the controller PARAMS file copied by the session)."""
    out = dict(llc="impedance")
    p = os.path.join(run_dir, "params.yaml")
    if os.path.exists(p) and re.search(r"^\s*llc_mode:\s*joint_position", open(p).read(), re.M):
        out["llc"] = "joint_position"
    return out


def push_extras(d):
    z = np.load(d + "/traj.npz", allow_pickle=True)
    s = json.load(open(d + "/summary.json"))
    a = s.get("args") or {}
    act = np.where(z["mode"] != -1)[0]
    i0 = act[0]
    t, ee, sp, obj, mode = z["t"][i0:], z["ee"][i0:, :2], z["sp"][i0:, :2], z["obj"][i0:, :2], z["mode"][i0:]
    c3 = mode == 0
    d_tp = np.linalg.norm(obj - ee, axis=1)
    u = (obj - ee) / np.maximum(d_tp[:, None], 1e-6)
    v = np.r_[0.0, np.linalg.norm(np.diff(obj, axis=0), axis=1) / np.maximum(np.diff(t), 1e-3)]
    stall = c3 & (d_tp < 0.025) & (v < 0.002)
    lens, cur = [], 0.0
    dt = np.r_[np.diff(t), 0.0]
    for k in range(len(t)):
        if stall[k]:
            cur += dt[k]
        elif cur > 0:
            lens.append(cur)
            cur = 0.0
    if cur > 0:
        lens.append(cur)
    err = np.linalg.norm(sp - ee, axis=1) * 1e3
    lead = ((sp - ee) * u).sum(1) * 1e3
    q = lambda x, p: float(np.percentile(x, p)) if len(x) else float("nan")
    out = dict(settings=dict(push_integral=a.get("push_integral", "off"), ff_adapt=a.get("ff_adapt", "off"),
                             qd_k_ee=next((float(v.split("=")[1]) for v in (a.get("set") or []) if v.startswith("pp.qd_k_ee=")), None),
                             multi=int(a.get("multi") or 0)),
               stalls=[round(x, 3) for x in lens if x >= 0.2],
               track_err=dict(c3_med=q(err[c3], 50), c3_p90=q(err[c3], 90), stall_med=q(err[stall], 50)),
               lead_static=q(lead[stall], 50))
    L = [json.loads(l) for l in open(d + "/log.jsonl") if l.strip()]
    g = np.array([r["ee_gap"] for r in L if r.get("mode") == "c3" and r.get("ee_gap") is not None]) * 1e3
    out["gap"] = dict(med=q(g, 50), p10=q(g, 10), p90=q(g, 90), n=int(len(g)))
    # perception: pin_tracks (wall clock) vs the tip (traj time + the dash.jsonl wall offset)
    try:
        st = next(json.loads(l)["data"] for l in open(d + "/dash.jsonl") if '"type": "state"' in l)
        off = st["wall"] - st["t"]
        T = [json.loads(l) for l in open(d + "/pin_tracks.jsonl") if l.strip()]
    except (OSError, StopIteration, KeyError):
        T = []
    if T:
        tw = np.array([r["t"] for r in T]) - off
        xy = np.array([r["xy"] for r in T])
        tip_at = np.array([np.interp(tw, z["t"], z["ee"][:, k]) for k in range(2)]).T
        near = np.linalg.norm(xy - tip_at, axis=1) < 0.04
        one = np.array([r.get("n_cams") == 1 for r in T])
        dis = [np.linalg.norm(np.subtract(r["per"][0][:2], r["per"][1][:2])) * 1e3 for r in T if len(r.get("per") or []) >= 2]
        j = np.searchsorted(tw, tw - 0.1)
        stp = np.linalg.norm(xy - xy[j], axis=1)
        far = ~near
        out["cams"] = dict(one_cam_near=float(one[near].mean()) if near.any() else float("nan"),
                           disagree_med=q(np.array(dis), 50), disagree_p90=q(np.array(dis), 90), n=len(T))
        out["jumps"] = int(np.sum((stp > 0.005) & far & (np.r_[0, np.diff(tw)] > 0)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/ci_mpc_runs/rl/real_push_dataset.jsonl"))
    ap.add_argument("--runs", default="", help="comma list (default: every pinpush_* run)")
    a = ap.parse_args()
    runs = a.runs.split(",") if a.runs else sorted(os.path.basename(p) for p in glob.glob(RC.RUNS + "/pinpush_*"))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    n_ok, n_bad = 0, 0
    with open(a.out, "w") as f:
        for run in runs:
            rs = run_settings(os.path.join(RC.RUNS, run))
            for P in RC.load([run]):
                d = os.path.join(RC.RUNS, P["src"])
                try:
                    P["robot"].update(HC.robot_shape(P["src"]))
                    P.update(push_extras(d))
                except Exception as e:  # incomplete / aborted pushes
                    n_bad += 1
                    print(f"skip {P['src']}: {type(e).__name__}: {e}", file=sys.stderr)
                    continue
                P["run"], P["settings"]["llc"] = run, rs["llc"]
                f.write(json.dumps(P, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
                n_ok += 1
    print(f"{n_ok} pushes written ({n_bad} skipped) from {len(runs)} runs -> {a.out}")


if __name__ == "__main__":
    main()
