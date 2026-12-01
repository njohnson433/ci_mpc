#!/usr/bin/env python3
"""S7 (docs/research/sim_validation_plan_2026-12-01.md): how large are the C3+ forecast jumps in DAIRLab's own exact
simulation, relative to the object, and do larger relative jumps go with plans that do not move the object?

Per C3-mode plan (C3_DEBUG_CURR) of object --obj: knot-1 forecast jump |p_obj[1] - p_obj[0]|, horizon travel
|p_obj[N] - p_obj[0]|, the EE - object-centre distance at the solve (OSC end_effector_target y vs sim truth), and the
ACTUAL object travel over the horizon (sim truth). Jumps are also given in units of the object's half width w (the
contact face the pusher must stay on: push-T bar 40 mm -> w 20 mm; our pin 10 mm -> w 5 mm).

  ~/ext/pa_venv/bin/python pa_forecast_size.py <run dir> --half-width 0.020 [--obj 0]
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
from dairlib import lcmt_object_state, lcmt_osc_output, lcmt_sampling_c3_debug  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--obj", type=int, default=0)
ap.add_argument("--half-width", type=float, required=True, help="[m] object half width (contact-face scale)")
ap.add_argument("--dt", type=float, default=0.075, help="[s] planner knot spacing")
ap.add_argument("--near", type=float, default=0.0, help="[m] only plans with the EE this close to the object centre "
                "(0 = all; the letters: 4 objects, most plans are for an object that is not being pushed)")
ap.add_argument("--t-range", default="", help="lo,hi [s sim time]: only plans solved in this window")
a = ap.parse_args()
t_lo, t_hi = (float(v) for v in a.t_range.split(",")) if a.t_range else (-1e9, 1e9)
meta = json.load(open(os.path.join(a.run, "meta.json")))
chans = meta["channels"]
nobj = len(chans)
o = a.obj
plans, dbg, ee, obj = [], [], [], []
n_osc = 0
for ev in lcm.EventLog(os.path.join(a.run, "run.lcmlog"), "r"):
    ch = ev.channel
    if ch == "C3_DEBUG_CURR":
        s = lcmt_output.decode(ev.data).solution
        plans.append((s.time_vec[0], np.array(s.x_sol)))
    elif ch == "SAMPLING_C3_DEBUG":
        m = lcmt_sampling_c3_debug.decode(ev.data)
        dbg.append((m.utime * 1e-6, m.is_c3_mode))
    elif ch == chans[o]:
        m = lcmt_object_state.decode(ev.data)
        obj.append((m.utime * 1e-6, m.position[4], m.position[5]))
    elif ch == "OSC_DEBUG_FRANKA":
        n_osc += 1
        if n_osc % 10:
            continue
        m = lcmt_osc_output.decode(ev.data)
        for td in m.tracking_data:
            if td.name == "end_effector_target":
                ee.append((m.utime * 1e-6, td.y[0], td.y[1]))
                break
ee, obj = np.array(ee), np.array(obj)
dbg_t = [d[0] for d in dbg]


def at(arr, t):
    if t < arr[0, 0] or t > arr[-1, 0]:
        return None
    return np.array([np.interp(t, arr[:, 0], arr[:, c]) for c in (1, 2)])


io = 3 + 7 * o + 4
R = []
for t0, X in plans:
    if not t_lo <= t0 <= t_hi:
        continue
    k = bisect.bisect_right(dbg_t, t0) - 1
    if k < 0 or not dbg[k][1]:
        continue
    p = X[io:io + 2, :]
    t1 = t0 + a.dt * (X.shape[1] - 1)
    a0, a1, e0 = at(obj, t0), at(obj, t1), at(ee, t0)
    if a0 is None or a1 is None or e0 is None:
        continue
    R.append((1e3 * np.linalg.norm(p[:, 1] - p[:, 0]), 1e3 * np.linalg.norm(p[:, -1] - p[:, 0]),
              1e3 * np.linalg.norm(a1 - a0), 1e3 * np.linalg.norm(e0 - a0)))
R = np.array(R)
if a.near > 0:
    R = R[R[:, 3] < 1e3 * a.near]
w = 1e3 * a.half_width
jump, hor, act, dist = R.T
print(f"{a.run}: object {o} ({chans[o]}), {len(R)} C3 plans, half width w = {w:.0f} mm")
print(f"  knot-1 forecast jump  p25 / p50 / p75 / p90: " + " / ".join(f"{np.percentile(jump, q):.1f}" for q in (25, 50, 75, 90))
      + f" mm  =  {np.percentile(jump, 50) / w:.2f} w (median), {np.percentile(jump, 90) / w:.2f} w (p90)")
print(f"  horizon forecast travel p50 / p90: {np.median(hor):.1f} / {np.percentile(hor, 90):.1f} mm = "
      f"{np.median(hor) / w:.2f} / {np.percentile(hor, 90) / w:.2f} w;  actual object travel p50 {np.median(act):.1f} mm")
print(f"  EE - object centre at the solve p50 {np.median(dist):.0f} mm")
print("  by knot-1 jump (in w): share of plans whose object then moves < 1 mm over the horizon (phantom) and actual travel p50")
for lo, hi in ((0, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 1e9)):
    m = (jump / w >= lo) & (jump / w < hi)
    if m.sum() >= 10:
        print(f"    {lo:4.2f}-{hi if hi < 1e8 else 'inf':>4} w: {m.sum():5d} plans, still {100 * np.mean(act[m] < 1.0):3.0f} %, "
              f"actual p50 {np.median(act[m]):5.1f} mm")
json.dump(dict(jump=jump.tolist(), hor=hor.tolist(), act=act.tolist(), dist=dist.tolist(), w_mm=w),
          open(os.path.join(a.run, f"forecast_size_obj{o}.json"), "w"))
