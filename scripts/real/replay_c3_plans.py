#!/usr/bin/env python3
"""Offline replay of a real pin push's planner states: does the C3 plan predict pin motion the real geometry cannot give?

pinpush_1214 (2026-11-18): in the logged plans the model's linearized pusher-pin gap closed to 0-2 mm while the real gap
opened to 10-17 mm: the contact plane, frozen at the current state for the whole horizon, extends past the pin's
10-20 mm faces, so the plan "pushes" the pin from beyond a face end. This replays every logged C3 state (pin pose + tip
position from dash.jsonl) through the planner's local C3 solve from the CURRENT tip position, with model options
switched, and measures:
  phantom  = predicted pin travel in horizon steps whose real-geometry tip gap (both ends of the step) is > 2 mm
  contact  = predicted pin travel in steps with real gap <= 2 mm (pushes the real pin could follow)
  any      = share of plans predicting > 1 mm pin travel at all

  replay_c3_plans.py --push <push dir with dash.jsonl> --summary <a summary.json with planner_sets> [--every 3]
Runs in the ROS python (pinocchio not needed); single-threaded.
"""
import argparse
import ast
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "isaac"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
sys.path.insert(0, HERE)
import push_c3plus as PC  # noqa: E402
from ci_mpc_planner import declutter as DC  # noqa: E402
import pin_update as PU  # noqa: E402
from ci_mpc_planner.c3plus.c3plus import solve_lcp  # noqa: E402


def real_gap(e, pose, r):
    return min(PU.poly_gap_pt(np.asarray(e[:2]), B) for B in DC.pin_polys(pose)) - r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--push", required=True)
    ap.add_argument("--summary", required=True, help="summary.json whose args / planner_sets configure the planner")
    ap.add_argument("--every", type=int, default=3, help="use every n-th logged C3 state")
    ap.add_argument("--variants", default="base,slab", help="comma list: base, slab, slab1 (1 mm margin)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    S = json.load(open(a.summary))
    A = S["args"]
    over = {"cp": {}, "c3": {}, "pp": {}}
    for kv in S["planner_sets"]:
        k, v = kv.split("=", 1)
        g, f = k.split(".")
        try:
            over[g][f] = ast.literal_eval(v)
        except Exception:                                      # noqa: BLE001
            over[g][f] = v
    over["cp"]["sample_parts"] = (0,)
    over["cp"]["eval_workers"] = 0
    cfg = dict(object="pin", mass=A["mass"], mu_ee=A["mu_ee"], mu_ground=A["mu_ground"], ee_radius=A["ee_radius"],
               N=A["N"], admm=A["admm"], samples=A["samples"], seed=0, g_scale=A["g_scale"], over=over, aware=False,
               route=False, route_mode="pose", multi=0, table_z=0.0032)
    PC.w_init(cfg)
    c = PC._C["ctrl"]
    rho0 = c.c3.o.rho_scale
    print(f"planner: admm_iter {c.c3.o.admm_iter}, rho_scale {rho0}, N {c.c3.o.N}")
    r_ee = A["ee_radius"]
    D = [json.loads(l) for l in open(os.path.join(a.push, "dash.jsonl"))]
    states = [d["data"] for d in D if d["type"] == "state"]
    plans = [d for d in D if d["type"] == "plan" and d["data"]["mode"] == "c3"]
    st_ts = np.array([d["ts"] for d in D if d["type"] == "state"])
    goal = states[0]["goal"]
    c.reset_goal(np.array(goal[:2]), float(goal[2]))
    tz = states[0]["table_z"]
    res = {v: dict(phantom=[], contact=[], any=[], ms=[]) for v in a.variants.split(",")}
    for pl in plans[::a.every]:
        k = int(np.searchsorted(st_ts, pl["ts"]) - 1)
        if k < 0:
            continue
        sd = states[k]
        bx, ee = sd["box"], sd["ee"]
        x = np.zeros(19)
        x[0:3] = [ee[0], ee[1], ee[2] - tz]
        x[3:7] = [math.cos(bx[2] / 2), 0, 0, math.sin(bx[2] / 2)]
        x[7:10] = [bx[0], bx[1], 0.005]
        xg = c._goal_state(x)
        Q, R = c._costs(x, xg)
        for v in res:
            c.c3.o.face_slab = v.startswith("slab")
            c.c3.o.face_slab_margin = 0.001 if v == "slab1" else 0.0
            c.c3.o.admm_iter, c.c3.o.rho_scale = A.get("admm", 3), rho0
            if v.startswith("admm"):                          # admm<N>[r<rho_scale>]
                n_, _, r_ = v[4:].partition("r")
                c.c3.o.admm_iter = int(n_)
                if r_:
                    c.c3.o.rho_scale = float(r_)
            t0 = time.perf_counter()
            _, plan = c._evaluate(x, Q, R, xg)
            res[v]["ms"].append(1e3 * (time.perf_counter() - t0))
            if not plan.get("ok"):
                continue
            X = np.asarray(plan["X"])
            # propulsion check: step-0 object velocity of the plan vs the EXACT LCP with the same input
            Lk = c.fac.build(x)
            u0 = np.asarray(plan["U"])[0]
            lam_t = solve_lcp(Lk.F, Lk.E @ x + Lk.H @ u0 + Lk.c)
            if lam_t is not None:
                v_true = (Lk.A @ x + Lk.B @ u0 + Lk.D @ lam_t + Lk.d)[16:18]
                res[v].setdefault("prop", []).append(float(np.linalg.norm(X[1, 16:18] - v_true)))
            po = X[:, 7:9]
            yw = [2 * math.atan2(q[3], q[0]) for q in X[:, 3:7]]
            pe = X[:, 0:2]
            gaps = [real_gap(pe[j], (po[j][0], po[j][1], yw[j]), r_ee) for j in range(len(X))]
            ph = ct = 0.0
            for j in range(len(X) - 1):
                mv = float(np.linalg.norm(po[j + 1] - po[j]))
                if gaps[j] > 0.002 and gaps[j + 1] > 0.002:
                    ph += mv
                else:
                    ct += mv
            res[v]["phantom"].append(ph)
            res[v]["contact"].append(ct)
            res[v]["any"].append(float(np.linalg.norm(po[-1] - po[0]) > 0.001))
    print(f"replayed {len(plans[::a.every])} logged C3 states of {a.push}")
    for v, r in res.items():
        ph, ct = np.array(r["phantom"]), np.array(r["contact"])
        print(f"  {v:6s}: phantom pin travel median {1e3 * np.median(ph):5.1f} mm, p90 {1e3 * np.percentile(ph, 90):5.1f} | "
              f"travel in real contact median {1e3 * np.median(ct):5.1f} mm | plans with phantom > 2 mm "
              f"{100 * np.mean(ph > 0.002):4.0f}% | plans predicting motion {100 * np.mean(r['any']):4.0f}% | solve "
              f"{np.median(r['ms']):.0f} ms | step-0 object-velocity error vs exact LCP median "
              f"{1e3 * np.median(r.get('prop', [np.nan])):.0f} mm/s")
    if a.out:
        json.dump({v: {k: list(map(float, x)) for k, x in r.items()} for v, r in res.items()}, open(a.out, "w"))


if __name__ == "__main__":
    main()
