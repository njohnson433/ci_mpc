#!/usr/bin/env python3
"""Export one robot pin push for the propulsion-artefact replay page (2026-11-24).

Per logged C3 plan (dash.jsonl "plan", mode c3): the plan's pin poses and pusher xy per knot (what C3+ believed), plus
the EXACT physics of the plan's own inputs: the logged state is replayed through the run's planner (as
propulsion_budget.py; reproduces the logged plans to ~0.1 mm of pin travel) and its inputs U are rolled out with the
exact LCP through the same frozen LCS. States (tracked pin, measured tip, set-point) are thinned to 20 Hz.

  propulsion_replay_export.py PUSH_DIR OUT.json [--every 1] [--no-physics]
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "sim", "multi_pin"))
import propulsion_budget as PB  # noqa: E402
from ci_mpc_planner.c3plus.c3plus import solve_lcp  # noqa: E402


def yaw_q(q):
    return math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("push")
    ap.add_argument("out")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--no-physics", action="store_true")
    a = ap.parse_args()
    S = json.load(open(os.path.join(a.push, "summary.json")))
    A = S["args"]
    D = [json.loads(l) for l in open(os.path.join(a.push, "dash.jsonl"))]
    states = [d for d in D if d["type"] == "state" and d["data"].get("box") and d["data"].get("ee")]
    t0 = states[0]["ts"]
    goal = states[0]["data"]["goal"]
    tz = states[0]["data"]["table_z"]
    st_out, last = [], -1.0
    for d in states:
        if d["ts"] - last < 0.05:
            continue
        last = d["ts"]
        s = d["data"]
        sp = s.get("sp") or s["ee"]
        st_out.append([round(d["ts"] - t0, 3), *[round(v, 5) for v in s["box"][:3]], round(s["ee"][0], 5), round(s["ee"][1], 5),
                       round(s["ee"][2] - tz, 5), round(sp[0], 5), round(sp[1], 5), round(float(s.get("fn", 0.0)), 3),
                       s.get("cmd_mode", "")])
    st_ts = np.array([d["ts"] for d in states])
    c = None
    if not a.no_physics:
        c, _ = PB.setup(os.path.join(a.push, "summary.json"))
        c.reset_goal(np.array(goal[:2]), float(goal[2]))
    plans = [d for d in D if d["type"] == "plan" and d["data"].get("mode") == "c3" and d["data"].get("obj")]
    pl_out = []
    for i, pl in enumerate(plans[::a.every]):
        obj = [[round(v, 5) for v in o[:3]] for o in pl["data"]["obj"]]
        ee = [[round(v, 5) for v in e[:2]] for e in pl["data"]["ee"]]
        phys = None
        if c is not None:
            k = int(np.searchsorted(st_ts, pl["ts"]) - 1)
            if k >= 0:
                sd = states[k]["data"]
                bx, e = sd["box"], sd["ee"]
                x = np.zeros(19)
                x[0:3] = [e[0], e[1], e[2] - tz]
                x[3:7] = [math.cos(bx[2] / 2), 0, 0, math.sin(bx[2] / 2)]
                x[7:10] = [bx[0], bx[1], 0.005]
                try:
                    xg = c._goal_state(x)
                    Q, R = c._costs(x, xg)
                    _, plan = c._evaluate(x, Q, R, xg)
                    if plan.get("ok"):
                        L = c.fac.build(x)
                        xr, phys = x.copy(), [[round(x[7], 5), round(x[8], 5), round(yaw_q(x[3:7]), 4)]]
                        for u in np.asarray(plan["U"]):
                            lt = solve_lcp(L.F, L.E @ xr + L.H @ u + L.c)
                            xr = L.A @ xr + L.B @ u + L.D @ lt + L.d
                            phys.append([round(xr[7], 5), round(xr[8], 5), round(yaw_q(xr[3:7] / np.linalg.norm(xr[3:7])), 4)])
                except Exception as ex:                          # noqa: BLE001
                    print("replay failed:", ex)
        pl_out.append(dict(t=round(pl["ts"] - t0, 3), obj=obj, ee=ee, phys=phys))
        if i % 50 == 0:
            print(f"{i}/{len(plans[::a.every])}", flush=True)
    res = (S.get("results") or [{}])[0]
    stop = S.get("stop") or {}
    meta = dict(run=os.path.basename(os.path.dirname(os.path.abspath(a.push))), push=os.path.basename(a.push),
                goal=goal[:3], half=states[0]["data"].get("half", [0.0195, 0.005, 0.005])[:2],
                tip_r=float(A.get("ee_radius", 0.003)), dt=0.075, ffa=A.get("ff_adapt", "off"), admm=A.get("admm"),
                success=bool(res.get("success")), stop=stop.get("reason") if isinstance(stop, dict) else None,
                duration=round(st_out[-1][0], 2))
    json.dump(dict(meta=meta, states=st_out, plans=pl_out), open(a.out, "w"), separators=(",", ":"))
    print(f"wrote {a.out}: {len(st_out)} states, {len(pl_out)} plans, {os.path.getsize(a.out) / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
