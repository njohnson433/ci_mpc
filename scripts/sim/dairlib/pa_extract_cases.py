#!/usr/bin/env python3
"""Extract solver cases from a DAIRLab sim log for the offline pyc3 replay (pa_replay.py).

Per C3_DEBUG_CURR message (the plan solved at the current EE location) in C3 mode with planned object travel >= 2 mm:
  x0 = X[:, 0] (exactly the state the solver started from, incl. their predicted-x0 logic), logged X / U / lambda,
  x_des = latest C3_TARGET (lcmt_c3_state, the sub-goal the solve used), pose-tracking flag (SAMPLING_C3_DEBUG),
  and the actual object xy over the next horizon from sim truth.

  ~/ext/pa_venv/bin/python pa_extract_cases.py <run dir> [--max 200]  -> <run dir>/cases.npz
"""
import argparse
import bisect
import json
import os
import sys

import lcm
import numpy as np

sys.path.insert(0, os.path.expanduser("~/ext/pa_lcmtypes"))
from c3 import lcmt_output  # noqa: E402
from dairlib import lcmt_c3_state, lcmt_object_state, lcmt_sampling_c3_debug  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--max", type=int, default=200)
ap.add_argument("--min-plan-mm", type=float, default=2.0)
args = ap.parse_args()
meta = json.load(open(os.path.join(args.run, "meta.json")))
obj_ch = meta["channels"][0]

plans, targets, dbg, obj = [], [], [], []
for ev in lcm.EventLog(os.path.join(args.run, "run.lcmlog"), "r"):
    if ev.channel == "C3_DEBUG_CURR":
        s = lcmt_output.decode(ev.data).solution
        plans.append((s.time_vec[0], np.array(s.x_sol), np.array(s.u_sol), np.array(s.lambda_sol), len(targets)))
    elif ev.channel == "C3_TARGET":
        targets.append(np.array(lcmt_c3_state.decode(ev.data).state))
    elif ev.channel == "SAMPLING_C3_DEBUG":
        m = lcmt_sampling_c3_debug.decode(ev.data)
        dbg.append((m.utime * 1e-6, m.is_c3_mode, m.in_pose_tracking_mode))
    elif ev.channel == obj_ch:
        m = lcmt_object_state.decode(ev.data)
        obj.append((m.utime * 1e-6, m.position[4], m.position[5]))
obj = np.array(obj)
dbg_t = [d[0] for d in dbg]

cases = []
for t0, X, U, L, ntgt in plans:
    if ntgt == 0:
        continue
    k = bisect.bisect_right(dbg_t, t0) - 1
    if k < 0 or not dbg[k][1]:
        continue
    plan_mm = 1e3 * np.linalg.norm(X[7:9, -1] - X[7:9, 0])
    if plan_mm < args.min_plan_mm:
        continue
    t1 = t0 + 0.075 * (X.shape[1] - 1)
    if t1 > obj[-1, 0]:
        continue
    a0 = np.array([np.interp(t0, obj[:, 0], obj[:, 1]), np.interp(t0, obj[:, 0], obj[:, 2])])
    a1 = np.array([np.interp(t1, obj[:, 0], obj[:, 1]), np.interp(t1, obj[:, 0], obj[:, 2])])
    cases.append(dict(t=t0, X=X, U=U, L=L, xdes=targets[ntgt - 1], pose=bool(dbg[k][2]), act=a1 - a0))
idx = np.linspace(0, len(cases) - 1, min(args.max, len(cases))).astype(int) if cases else []
sel = [cases[i] for i in idx]
out = os.path.join(args.run, "cases.npz")
np.savez(out, t=np.array([c["t"] for c in sel]), X=np.array([c["X"] for c in sel]),
         U=np.array([c["U"] for c in sel]), L=np.array([c["L"] for c in sel]),
         xdes=np.array([c["xdes"] for c in sel]), pose=np.array([c["pose"] for c in sel]),
         act=np.array([c["act"] for c in sel]))
print(f"{len(cases)} C3-mode cases with planned travel >= {args.min_plan_mm} mm; saved {len(sel)} -> {out} "
      f"(pose-mode {int(sum(c['pose'] for c in sel))})")
