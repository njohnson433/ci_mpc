#!/usr/bin/env python3
"""Offline annotation of a pinpush run for run_replay.py (2026-12-02): for every logged C3 plan, re-solve it from the
logged state with the R1844 planner settings and write push_N/phantom.json with

  forecast   the re-solved plan's pin knots (what C3 believes; compare with the logged horizon, 'match_mm')
  honest     the pin knots when the plan's pusher motion is simulated through the exact LCS (LCP solved every fine
             step, PD tracking of the planned pusher path = PA's traj_eval SimulatePDControlWithLCS, our
             SamplingC3._rollout_cost), i.e. where the planner's own contact model says the pin really goes
  cost       C3's objective of the plan split into pin (Q on the object states) and pusher (Q on the pusher states +
             R on the inputs), and the pin term re-evaluated on the honest knots
  admm8      the same state re-solved with 8 ADMM iterations (fewer non-complementary forces): pin / pusher knots, cost

Logged plans keep only pin and pusher knots, not the inputs, so this re-solves (warm start differs; 'match_mm' = last
knot pin distance between the re-solved and the logged forecast). R1844 = PA weights, ADMM 3, rho 3, w_G x1, s 0.043,
seed_oo, our clearances; the nearest neighbour is modelled (--multi 1).

    phantom_annotate.py RUN_DIR [--push N ...]   then   run_replay.py RUN_DIR
"""
import argparse
import glob
import json
import math
import os
import re
import sys

import numpy as np

R_ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(R_, "ci_mpc_planner"))
from ci_mpc_planner.c3plus.c3plus import C3Options, solve_lcp  # noqa: E402
from ci_mpc_planner.c3plus.controller import ControllerParams, SamplingC3  # noqa: E402
from ci_mpc_planner.c3plus.lcs import IPE, IPO, IQ, IVE, IVO, NX, ObjectGeometry, PlannerParams, quat_yaw  # noqa: E402
from ci_mpc_planner.c3plus.objects import make_object  # noqa: E402


def make(admm, N=7):
    cp = dict(n_samples_c3=4, g_scale=1.0, radius_lim=(0.28, 0.78), pos_tol=0.005, ang_tol=0.2, repos_speed=0.1,
              yaw_symmetry=2 * math.pi, w_Q=80.0, w_Q_pos=50.0, repos_height=0.1064, progress_loops=16,
              buffer_distance=0.008, sample_clearance=0.0075, obstacle_clearance=-1.0, sample_parts=(), z_push=0.008,
              seed=1, extra_stay=1.0)
    pp = PlannerParams(m_obj=0.0226, inertia=None, mu_ee=0.2, mu_ground=0.46, ee_radius=0.00306)
    pp.n_obstacle = 0
    pp.mu_oo = 0.3
    geo = ObjectGeometry(make_object("pin", pp.m_obj), pp.n_ground, pp.ground_support)
    c = SamplingC3(geo, pp, C3Options(N=N, admm_iter=admm, rho_scale=3.0, scale_fixed=0.043, seed_oo=True),
                   ControllerParams(**cp))
    return c, geo


def honest_knots(c, x0, plan):
    """_rollout_cost's simulation, returning the state at each coarse knot."""
    cp = c.cp
    L = c.fac_fine.build(x0)
    Xp, Up = plan["X_full"], plan["U_full"]
    kp, kd = np.array(cp.kp_roll), np.array(cp.kd_roll)
    x = Xp[0].copy()
    out = [x.copy()]
    for i in range(len(Up)):
        for _ in range(cp.roll_resolution):
            u = kp * (Xp[i][IPE] - x[IPE]) + kd * (Xp[i][IVE] - x[IVE]) + Up[i]
            lam = solve_lcp(L.F, L.E @ x + L.H @ u + L.c)
            x = L.A @ x + L.B @ u + L.D @ lam + L.d
        out.append(x.copy())
    return np.array(out)


def split_cost(X, U, Q, R, xg):
    """C3 objective sum (x - xg)' Q (x - xg) + u' R u, split: pin (object rows / cols of Q) vs pusher (rest + R)."""
    n = Q.shape[0]
    obj = np.zeros(n, bool)
    obj[3:10] = True                      # object quaternion + position
    obj[13:19] = True                     # object angular + linear velocity
    pin = push = 0.0
    for k in range(len(X)):
        e = X[k][:n] - xg[:n]
        pin += e[obj] @ Q[np.ix_(obj, obj)] @ e[obj]
        push += e[~obj] @ Q[np.ix_(~obj, ~obj)] @ e[~obj]
    for u in U:
        push += u @ R @ u
    return float(pin), float(push)


def source_split(c, x, plan):
    """Split the forecast pin path (QP knots) by cause: with v_{k+1} = (A x_k + B u_k + d)_v + sum_contacts D_c lam_c and
    p_{k+1} = p_k + dt v_{k+1} (the LCS's own discretisation), each contact group's force moves the pin by
    dt sum_k (sum_{j <= k} D_c lam_c,j). Groups: 'tip' (pusher-pin), 'table' (pin-ground), 'neighbour' (pin-pin);
    'rest' = everything else (initial velocity, gravity / A terms) = forecast minus the three."""
    L = c.fac.build(x)
    cts = c.fac.contacts(x)
    X, Lam = np.asarray(plan["X"]), np.asarray(plan["Lam"])
    N = len(Lam)
    grp = {"ee": "tip", "ground": "table", "oo": "neighbour"}
    v = {g: np.zeros(2) for g in ("tip", "table", "neighbour")}
    path = {g: [np.zeros(2)] for g in v}
    rows = slice(IVO.start, IVO.start + 2)
    for k in range(N):
        for i, ct in enumerate(cts):
            g = grp.get(ct[4])
            if g is None:
                continue
            v[g] = v[g] + L.D[rows, 4 * i:4 * i + 4] @ Lam[k][4 * i:4 * i + 4]
        for g in v:
            path[g].append(path[g][-1] + L.dt * v[g])
    tot = X[:, IPO][:, :2] - X[0, IPO][:2]
    out = {g: [[round(float(q[0]), 5), round(float(q[1]), 5)] for q in path[g]] for g in path}
    rest = tot - sum(np.array(path[g]) for g in path)
    out["rest"] = [[round(float(q[0]), 5), round(float(q[1]), 5)] for q in rest]
    return out


def pin_xy_yaw(X):
    return [[round(float(x[IPO][0]), 5), round(float(x[IPO][1]), 5),
             round(math.atan2(2 * x[IQ][0] * x[IQ][3], 1 - 2 * x[IQ][3] ** 2), 4)] for x in X]


def annotate(pd):
    D = [json.loads(l) for l in open(os.path.join(pd, "dash.jsonl"))]
    s = json.load(open(os.path.join(pd, "summary.json")))
    g = np.array([float(v) for v in s["args"]["goal"][0].split(",")])
    g[2] = math.radians(g[2])
    others = np.array(s.get("others") or [[9, 9, 0]], float)
    out = []
    plans = [m for m in D if m["type"] == "plan" and m["data"]["mode"] == "c3"]
    for n_, m in enumerate(plans):
        d = m["data"]
        O = np.array(d["obj"], float)
        E = np.array(d["ee"], float)
        o, e = O[0], E[0]
        nb = others[np.argmin(np.linalg.norm(others[:, :2] - o[:2], axis=1))]
        rec = dict(ts=m["ts"])
        for admm in (3, 8):
            c, geo = make(admm)
            for kv in (s.get("args") or {}).get("set") or []:     # the run's own C3Options overrides (--set c3.*)
                k_, v_ = kv.split("=", 1)
                if k_.startswith("c3.") and k_[3:] != "admm_iter":
                    import ast
                    try:
                        v_ = ast.literal_eval(v_)
                    except (ValueError, SyntaxError):
                        pass
                    setattr(c.c3.o, k_[3:], v_)
            c.reset_goal(g[:2], g[2])
            x = np.zeros(NX + 13)
            x[IQ] = quat_yaw(o[2])
            x[IPO] = [o[0], o[1], geo.h]
            x[IPE] = [e[0], e[1], 0.008]
            x[NX:NX + 4] = quat_yaw(nb[2])
            x[NX + 4:NX + 7] = [nb[0], nb[1], geo.h]
            c.set_extras([geo])
            xg = c._goal_state(x)
            Q, Rm = c._costs(x, xg)
            cost, plan = c._evaluate(x, Q, Rm, xg)
            if not plan.get("ok"):
                rec["fail" + str(admm)] = True
                continue
            X, U = np.asarray(plan["X_full"]), np.asarray(plan["U_full"])
            pin_c, push_c = split_cost(X, U, Q, Rm, xg)
            if admm == 3:
                H = honest_knots(c, x, plan)
                pin_h, _ = split_cost(H, U, Q, Rm, xg)
                rec.update(forecast=pin_xy_yaw(X), honest=pin_xy_yaw(H),
                           tip=[[round(float(v), 5) for v in xx[IPE][:2]] for xx in X],
                           cost=dict(pin=round(pin_c, 3), pusher=round(push_c, 3), pin_honest=round(pin_h, 3)),
                           match_mm=round(1e3 * float(np.linalg.norm(X[-1][IPO][:2] - O[-1, :2])), 1),
                           source=source_split(c, x, plan))
            else:
                rec["admm8"] = dict(pin=pin_xy_yaw(X), tip=[[round(float(v), 5) for v in xx[IPE][:2]] for xx in X],
                                    cost=dict(pin=round(pin_c, 3), pusher=round(push_c, 3)))
        out.append(rec)
        if n_ % 20 == 0:
            print(f"  {os.path.basename(pd)}: {n_ + 1} / {len(plans)} C3 plans", flush=True)
    json.dump(out, open(os.path.join(pd, "phantom.json"), "w"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--push", type=int, nargs="*", help="push numbers (default: all)")
    a = ap.parse_args()
    dirs = sorted((p for p in glob.glob(os.path.join(a.run, "push_*")) if re.search(r"push_\d+$", p)),
                  key=lambda p: int(re.findall(r"\d+$", p)[0]))
    if a.push:
        dirs = [p for p in dirs if int(re.findall(r"\d+$", p)[0]) in a.push]
    for pd in dirs:
        if not os.path.exists(os.path.join(pd, "dash.jsonl")):
            continue
        out = annotate(pd)
        ok = [r for r in out if "forecast" in r]
        if ok:
            f = np.array([np.linalg.norm(np.subtract(r["forecast"][-1][:2], r["forecast"][0][:2])) for r in ok]) * 1e3
            h = np.array([np.linalg.norm(np.subtract(r["honest"][-1][:2], r["honest"][0][:2])) for r in ok]) * 1e3
            mm = np.array([r["match_mm"] for r in ok])
            print(f"{pd}: {len(ok)} C3 plans; forecast pin travel p50 {np.median(f):.1f} mm, honest p50 {np.median(h):.1f} mm; "
                  f"re-solve vs logged last knot p50 {np.median(mm):.1f} mm -> phantom.json")


if __name__ == "__main__":
    main()
