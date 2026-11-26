#!/usr/bin/env python3
"""Why does DAIRLab's loop make progress despite propulsion-artefact plans? (exact sim log, run_pa_sim.py --lcmlog)

Per C3-mode plan (C3_DEBUG_CURR, object 0 = the pushed one for push_t), over the plan's horizon window in sim time:
  planned object travel, planned pusher travel along the planned push direction d;
  ACTUAL object travel along d (sim truth) and ACTUAL EE travel along d (OSC end_effector_target y);
  classify: phantom (plan >= 2 mm, actual < 1 mm) vs moving; geometric-push signature = actual object travel tracks
  the actual EE travel (ratio) while in contact.
Mode budget from SAMPLING_C3_DEBUG: share of time in C3 vs reposition, mode_switch_reason counts, and the object
progress (actual travel toward the final goal) made in each mode.
  ~/ext/pa_venv/bin/python pa_mechanism.py <run dir> [--obj 0]
"""
import argparse
import bisect
import collections
import json
import os
import sys

import lcm
import numpy as np

sys.path.insert(0, os.path.expanduser("~/ext/pa_lcmtypes"))
from c3 import lcmt_output  # noqa: E402
from dairlib import lcmt_c3_state, lcmt_object_state, lcmt_osc_output, lcmt_sampling_c3_debug  # noqa: E402

REASONS = {0: "none", 1: "to C3: lower cost", 2: "to C3: reached repos target", 3: "to repos: lower-cost sample",
           4: "to repos: unproductive in C3", 5: "to C3: forced"}

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--obj", type=int, default=0)
ap.add_argument("--every", type=int, default=1, help="use every k-th plan")
ap.add_argument("--max-dist", type=float, default=1e9, help="only plans with EE-object centre distance < this [mm]")
args = ap.parse_args()
meta = json.load(open(os.path.join(args.run, "meta.json")))
chans = meta["channels"]
nobj = len(chans)
o = args.obj

plans, dbg, ee, objs, goal = [], [], [], {c: [] for c in chans}, []
n_osc = 0
for ev in lcm.EventLog(os.path.join(args.run, "run.lcmlog"), "r"):
    ch = ev.channel
    if ch == "C3_DEBUG_CURR":
        s = lcmt_output.decode(ev.data).solution
        plans.append((s.time_vec[0], np.array(s.x_sol)))
    elif ch == "SAMPLING_C3_DEBUG":
        m = lcmt_sampling_c3_debug.decode(ev.data)
        dbg.append((m.utime * 1e-6, m.is_c3_mode, m.mode_switch_reason, m.in_pose_tracking_mode))
    elif ch in objs:
        m = lcmt_object_state.decode(ev.data)
        objs[ch].append((m.utime * 1e-6, m.position[4], m.position[5]))
    elif ch == "C3_FINAL_TARGET":
        m = lcmt_c3_state.decode(ev.data)
        goal.append((m.utime * 1e-6, [m.state[3 + 7 * i + 4: 3 + 7 * i + 6] for i in range(nobj)]))
    elif ch == "OSC_DEBUG_FRANKA":
        n_osc += 1
        if n_osc % 10:
            continue
        m = lcmt_osc_output.decode(ev.data)
        for td in m.tracking_data:
            if td.name == "end_effector_target":
                ee.append((m.utime * 1e-6, td.y[0], td.y[1], td.y_des[0], td.y_des[1]))
                break
ee = np.array(ee)
objs = {c: np.array(v) for c, v in objs.items()}
dbg_t = [d[0] for d in dbg]


def at(arr, t, cols=(1, 2)):
    if t < arr[0, 0] or t > arr[-1, 0]:
        return None
    return np.array([np.interp(t, arr[:, 0], arr[:, c]) for c in cols])


rows = []
nq = 3 + 7 * nobj
for t0, X in plans[::args.every]:
    k = bisect.bisect_right(dbg_t, t0) - 1
    if k < 0 or not dbg[k][1]:
        continue
    disp = X[3 + 7 * o + 4: 3 + 7 * o + 6, -1] - X[3 + 7 * o + 4: 3 + 7 * o + 6, 0]
    plan = np.linalg.norm(disp)
    if plan < 2e-3:
        continue
    d = disp / plan
    t1 = t0 + 0.075 * (X.shape[1] - 1)
    a0, a1 = at(objs[chans[o]], t0), at(objs[chans[o]], t1)
    e0, e1 = at(ee, t0), at(ee, t1)
    if a0 is None or a1 is None or e0 is None or e1 is None:
        continue
    # distance EE -> object centre at t0 (contact proxy)
    rows.append(dict(t=t0, plan=1e3 * plan, plan_ee=1e3 * float((X[0:2, -1] - X[0:2, 0]) @ d),
                     act=1e3 * float((a1 - a0) @ d), act_abs=1e3 * float(np.linalg.norm(a1 - a0)),
                     act_ee=1e3 * float((e1 - e0) @ d), dist=1e3 * float(np.linalg.norm(e0 - a0)),
                     v_ee1=float(X[nq: nq + 2, 1] @ d)))

rows = [r for r in rows if r["dist"] < args.max_dist]
g = lambda sel, k: np.array([r[k] for r in sel])  # noqa: E731
ph = [r for r in rows if r["act_abs"] < 1.0]
mv = [r for r in rows if r["act_abs"] >= 1.0]
print(f"C3-mode plans with planned travel >= 2 mm: {len(rows)}; phantom {len(ph)} ({100 * len(ph) / max(1, len(rows)):.0f} %)")
print(f"{'':10s} {'plan obj':>9s} {'plan EE':>9s} {'act obj':>9s} {'act EE':>9s} {'EE-obj dist':>11s} {'v_ee1 plan':>10s}   (mm over horizon, along planned push; medians)")
for name, sel in (("all", rows), ("phantom", ph), ("moving", mv)):
    if sel:
        print(f"{name:10s} {np.median(g(sel, 'plan')):9.1f} {np.median(g(sel, 'plan_ee')):9.1f} {np.median(g(sel, 'act')):9.1f} "
              f"{np.median(g(sel, 'act_ee')):9.1f} {np.median(g(sel, 'dist')):11.1f} {1e3 * np.median(g(sel, 'v_ee1')):10.1f}")
if mv:
    r = g(mv, "act") / np.maximum(g(mv, "act_ee"), 1e-6)
    print(f"moving plans: actual object travel / actual EE travel along d: median {np.median(r):.2f} "
          f"(1.0 = object carried by the pusher's own path); corr(act obj, act EE) "
          f"{np.corrcoef(g(mv, 'act'), g(mv, 'act_ee'))[0, 1]:.2f}; corr(act obj, plan obj) "
          f"{np.corrcoef(g(mv, 'act'), g(mv, 'plan'))[0, 1]:.2f}")
    print(f"plans whose planned EE travel along d > 5 mm: {100 * np.mean(g(rows, 'plan_ee') > 5):.0f} %; of those phantom "
          f"{100 * np.mean([r['act_abs'] < 1 for r in rows if r['plan_ee'] > 5]):.0f} %; plans with planned EE travel <= 0: "
          f"phantom {100 * np.mean([r['act_abs'] < 1 for r in rows if r['plan_ee'] <= 0] or [0]):.0f} %")

# mode budget
dt = np.diff([d[0] for d in dbg] + [dbg[-1][0]])
c3_time = sum(t for t, d in zip(dt, dbg) if d[1])
reasons = collections.Counter(d[2] for d in dbg if d[2] != 0)
print(f"\nmode budget: C3 {100 * c3_time / max(dt.sum(), 1e-9):.0f} % of {dt.sum():.0f} s; switches: " +
      ", ".join(f"{REASONS.get(k, k)} {v}" for k, v in sorted(reasons.items())))
# progress toward the final goal by mode (object o), 0.5 s bins
gt = [x[0] for x in goal]
prog = {True: 0.0, False: 0.0}
arr = objs[chans[o]]
for i in range(len(arr) - 1):
    tm = arr[i, 0]
    k = bisect.bisect_right(dbg_t, tm) - 1
    j = bisect.bisect_right(gt, tm) - 1
    if k < 0 or j < 0:
        continue
    gxy = np.array(goal[j][1][o])
    before = np.linalg.norm(arr[i, 1:3] - gxy)
    after = np.linalg.norm(arr[i + 1, 1:3] - gxy)
    prog[bool(dbg[k][1])] += before - after
print(f"object {o} progress toward the goal (sum of distance decrease, m): in C3 {prog[True]:.3f}, while repositioning "
      f"{prog[False]:.3f}")
json.dump(rows, open(os.path.join(args.run, f"mechanism_rows_obj{o}.json"), "w"))
