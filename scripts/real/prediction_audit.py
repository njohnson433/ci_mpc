#!/usr/bin/env python3
"""(src-pa 2026-12-03) Does the planner's prediction match the real pin? Step 1 of fitting the planner's model to
robot data (user decision 12-03: fix the prediction, not the cost).

For every logged C3 plan of the given runs, re-solve it from the logged state with the run's own C3 settings
(phantom_annotate.make + the run's --set c3.* overrides, ADMM 3) and record
  forecast  the plan's pin knots (what C3 believes, propulsion artefact included)
  honest    the pin knots when the plan's pusher motion is simulated through the exact LCS (the controller's own
            _rollout_cost, which ranks spots)
  cost      the honest rollout's cost split: pin position, pin yaw, pusher (+ inputs)
and the REAL pin over the same horizon (7 knots x 0.075 s = 0.525 s; pin track = the logged plan states obj[0],
interpolated in time). Output: one JSON line per plan in OUT (default prediction_audit.jsonl in the scratch dir).

    prediction_audit.py OUT RUN_DIR [RUN_DIR ...] [--stride 1] [--workers 8]
"""
import argparse
import ast
import glob
import json
import math
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import phantom_annotate as PA  # noqa: E402
from ci_mpc_planner.c3plus.lcs import IPE, IPO, IQ, NX, quat_yaw  # noqa: E402
from ci_mpc_planner import declutter as DC  # noqa: E402

H_T = 7 * 0.075


def yaw_of(x):
    return math.atan2(2 * x[IQ][0] * x[IQ][3], 1 - 2 * x[IQ][3] ** 2)


def cost_parts(X, U, Q, R, xg):
    """Honest-rollout cost split: pin position (rows 7:10 + 16:19), pin orientation (3:7 + 13:16), pusher + R."""
    n = Q.shape[0]
    pos = np.zeros(n, bool)
    pos[7:10] = pos[16:19] = True
    rot = np.zeros(n, bool)
    rot[3:7] = rot[13:16] = True
    oth = ~(pos | rot)
    out = [0.0, 0.0, 0.0]
    for k in range(len(X)):
        e = X[k][:n] - xg[:n]
        for j, m in enumerate((pos, rot, oth)):
            out[j] += float(e[m] @ Q[np.ix_(m, m)] @ e[m])
    for u in U:
        out[2] += float(u @ R @ u)
    return out


def do_push(pd, stride):
    D = [json.loads(l) for l in open(os.path.join(pd, "dash.jsonl"))]
    s = json.load(open(os.path.join(pd, "summary.json")))
    g = np.array([float(v) for v in s["args"]["goal"][0].split(",")])
    g[2] = math.radians(g[2])
    others = np.array(s.get("others") or [[9, 9, 0]], float)
    sets = (s.get("args") or {}).get("set") or []
    P = [m["data"] for m in D if m["type"] == "plan" and m["data"].get("obj")]
    T = np.array([d["t"] for d in P])
    O = np.array([d["obj"][0] for d in P], float)
    O[:, 2] = np.unwrap(O[:, 2])
    c, geo = PA.make(3)
    for kv in sets:                       # the run's own overrides, in order (later wins); pp.* (mu_oo 0.3) = make()'s
        k_, v_ = kv.split("=", 1)
        try:
            v_ = ast.literal_eval(v_)
        except (ValueError, SyntaxError):
            pass
        if k_.startswith("c3.") and k_[3:] != "admm_iter":
            setattr(c.c3.o, k_[3:], v_)
        elif k_.startswith("cp.") and hasattr(c.cp, k_[3:]):
            setattr(c.cp, k_[3:], tuple(v_) if isinstance(v_, list) else v_)
    c.reset_goal(g[:2], g[2])
    out = []
    prev_mode = None
    for i, d in enumerate(P):
        start = d["mode"] == "c3" and prev_mode != "c3"
        prev_mode = d["mode"]
        if d["mode"] != "c3" or (i % stride and not start):
            continue
        if T[i] + H_T > T[-1]:
            continue
        o, e = O[i], np.array(d["ee"][0], float)
        nb = others[np.argmin(np.linalg.norm(others[:, :2] - o[:2], axis=1))]
        x = np.zeros(NX + 13)
        x[IQ] = quat_yaw(o[2])
        x[IPO] = [o[0], o[1], geo.h]
        x[IPE] = [e[0], e[1], 0.008]
        x[NX:NX + 4] = quat_yaw(nb[2])
        x[NX + 4:NX + 7] = [nb[0], nb[1], geo.h]
        c.set_extras([geo])
        xg = c._goal_state(x)
        Q, Rm = c._costs(x, xg)
        try:
            cost, plan = c._evaluate(x, Q, Rm, xg)
        except Exception as ex:  # noqa: BLE001
            out.append(dict(pd=pd, t=T[i], fail=str(ex)[:80]))
            continue
        if not plan.get("ok"):
            out.append(dict(pd=pd, t=T[i], fail="qp"))
            continue
        X, U = np.asarray(plan["X_full"]), np.asarray(plan["U_full"])
        Hk = PA.honest_knots(c, x, plan)
        tk = T[i] + 0.075 * np.arange(len(X))
        real = np.stack([np.interp(tk, T, O[:, j]) for j in range(3)], 1)
        gap = DC.point_outline_dist(e[:2], (float(o[0]), float(o[1]), float(o[2]))) - 0.00306
        out.append(dict(
            pd=pd, t=float(T[i]), start=bool(start), goal=g.tolist(), gap=float(gap), tip=e[:2].tolist(),
            nb_dist=float(np.linalg.norm(nb[:2] - o[:2])), sets=sets,
            forecast=[[float(xx[IPO][0]), float(xx[IPO][1]), yaw_of(xx)] for xx in X],
            honest=[[float(xx[IPO][0]), float(xx[IPO][1]), yaw_of(xx)] for xx in Hk],
            tipk=[[float(xx[IPE][0]), float(xx[IPE][1])] for xx in X],
            real=real.tolist(), logged=[list(map(float, q)) for q in d["obj"]],
            cost_honest=cost_parts(Hk, U, Q, Rm, xg), cost_plan=cost_parts(X, U, Q, Rm, xg),
            cost_logged_curr=next((cc[3] for cc in (d.get("cands") or []) if cc[2] == "curr"), None)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    pds = [p for r in a.runs for p in sorted(glob.glob(os.path.join(r, "push_*")))
           if re.search(r"push_\d+$", p) and os.path.exists(os.path.join(p, "dash.jsonl"))
           and os.path.exists(os.path.join(p, "summary.json"))]
    n = 0
    with open(a.out, "w") as f, ProcessPoolExecutor(a.workers) as ex:
        for pd, recs in zip(pds, ex.map(do_push, pds, [a.stride] * len(pds))):
            for r in recs:
                f.write(json.dumps(r) + "\n")
            n += len(recs)
            print(f"{pd}: {len(recs)} plans (total {n})", flush=True)


if __name__ == "__main__":
    main()
