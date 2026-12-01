#!/usr/bin/env python3
"""Quantify C3+'s "propulsion artefact" (2026-11-23): which contact forces move the pin in a plan?

The planner's LCS (frozen at the solve state) gives, per knot k,
    x_{k+1} = A x_k + B u_k + D lam_k + d,       lam = [lam_pusher (4 cone edges) | lam_ground (3 pts x 4) | ...]
so the pin's planar velocity change splits exactly into
    dv_k = [(A - I) x_k + B u_k + d]_v  +  D_v,pusher lam_pusher,k  +  D_v,ground lam_ground,k
and the force each contact group puts on the pin is F = m dv / dt (D already holds M^-1 dt).
Physics (maximum dissipation): table friction only opposes sliding; it can never drive the pin forward, so
    F_ground . v_pin <= 0  and  F_ground . u_goal <= the pusher's force along u_goal.
The "propulsion" is the ground force along the goal direction (and along the planned pin velocity) in the plan,
compared with the same quantity from the EXACT LCP with the plan's own first input (the physics of the same model).

Replays logged robot states (dash.jsonl) through the planner configured from summary.json (as replay_c3_plans.py),
from the CURRENT tip (the executed candidate), with the final-QP lam the plan's states were built with.

  propulsion_budget.py PUSH_DIR [PUSH_DIR ...] [--every 4] [--max 60]
"""
import argparse
import ast
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "isaac"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
sys.path.insert(0, HERE)
import push_c3plus as PC  # noqa: E402
from ci_mpc_planner.c3plus.c3plus import solve_lcp  # noqa: E402

IV = slice(16, 18)           # pin planar velocity in x
MU_EE = 0.0                  # > 0: override the run's pusher-pin friction (--mu-ee)


def setup(summary, mass=0.0, sets=()):
    S = json.load(open(summary))
    A = dict(S["args"])
    if mass > 0:
        A["mass"] = mass
    if MU_EE > 0:
        A["mu_ee"] = MU_EE
    sets = list(sets)
    for kv in list(sets):                       # admm=, N= go to the runner args, the rest are group.field=
        k, v = kv.split("=", 1)
        if k in ("admm", "N"):
            A[k] = int(v)
            sets.remove(kv)
    over = {"cp": {}, "c3": {}, "pp": {}}
    for kv in list(S["planner_sets"]) + sets:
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
    return PC._C["ctrl"], A


def _tip_phi(c, x):
    return min(ct[0] for ct in c.fac.contacts(x) if ct[4] == "ee")


def _onto_push_line(c, x, u_g):
    """tip behind the pin on the line through its centre along u_g, at the logged tip gap (bisection on the offset)"""
    phi0 = max(_tip_phi(c, x), 0.0)
    lo, hi = 0.0, 0.1
    for _ in range(40):
        r = 0.5 * (lo + hi)
        y = x.copy()
        y[0:2] = x[7:9] - r * u_g
        if _tip_phi(c, y) < phi0:
            lo = r
        else:
            hi = r
    y = x.copy()
    y[0:2] = x[7:9] - hi * u_g
    return y


def _slip(xa, xb, n, pt):
    """planned tip velocity relative to the pin's contact point (knot mean): (normal into the pin, |tangential|) [m/s]"""
    xm = 0.5 * (xa + xb)
    vp = xm[16:19] + np.cross(xm[13:16], pt - xm[7:10])
    vr = xm[10:13] - vp
    vn = float(vr @ n)
    vt = vr - vn * n
    vt[2] = 0.0
    return vn, float(np.linalg.norm(vt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("push", nargs="+")
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--max", type=int, default=60)
    ap.add_argument("--t-range", nargs=2, type=float, default=None,
                    help="only plans with log time t (log.jsonl 't', s since the push start) in [t0, t1]")
    ap.add_argument("--set", nargs="*", action="extend", default=[], help="planner overrides: cp.w_Q=80 c3.rho_scale=3 admm=3 N=7")
    ap.add_argument("--dump", default="", help="save per-knot force / velocity arrays of every plan (npz)")
    ap.add_argument("--mass", type=float, default=0.0, help="override the object mass [kg] (mass test); 0 = the run's")
    ap.add_argument("--line-contact", action="store_true",
                    help="move the tip onto the line through the pin centre along the goal direction, same gap")
    ap.add_argument("--no-yaw", action="store_true", help="zero the orientation / angular-velocity state cost")
    ap.add_argument("--keep-spin", action="store_true", help="with --no-yaw: keep the angular-velocity cost")
    ap.add_argument("--mu-ee", type=float, default=0.0, help="override the pusher-pin friction mu_ee; 0 = the run's")
    a = ap.parse_args()
    global MU_EE
    MU_EE = a.mu_ee
    rows = []
    for pdir in a.push:
        c, A = setup(os.path.join(pdir, "summary.json"), a.mass, a.set)
        m = float(A["mass"])
        D_ = [json.loads(l) for l in open(os.path.join(pdir, "dash.jsonl"))]
        states = [d for d in D_ if d["type"] == "state"]
        st_ts = np.array([d["ts"] for d in states])
        plans = [d for d in D_ if d["type"] == "plan" and d["data"]["mode"] == "c3"]
        goal = states[0]["data"]["goal"]
        c.reset_goal(np.array(goal[:2]), float(goal[2]))
        tz = states[0]["data"]["table_z"]
        n_done = 0
        if a.t_range is not None:                   # log.jsonl t = plan time - push start; align on the first c3 plan
            lg = [json.loads(l) for l in open(os.path.join(pdir, "log.jsonl"))]
            t_c3 = [l["t"] for l in lg if l.get("mode") == "c3"]
            off = t_c3[0] - plans[0]["ts"] if t_c3 and plans else 0.0
            plans = [pl for pl in plans if a.t_range[0] <= pl["ts"] + off <= a.t_range[1]]
        for pl in plans[::a.every]:
            if n_done >= a.max:
                break
            k = int(np.searchsorted(st_ts, pl["ts"]) - 1)
            if k < 0:
                continue
            sd = states[k]["data"]
            bx, ee = sd["box"], sd["ee"]
            x = np.zeros(19)
            x[0:3] = [ee[0], ee[1], ee[2] - tz]
            x[3:7] = [math.cos(bx[2] / 2), 0, 0, math.sin(bx[2] / 2)]
            x[7:10] = [bx[0], bx[1], 0.005]
            u_g = np.array(goal[:2]) - np.array(bx[:2])
            if np.linalg.norm(u_g) < 1e-3:
                continue
            u_g /= np.linalg.norm(u_g)
            if a.line_contact:
                x = _onto_push_line(c, x, u_g)
            xg = c._goal_state(x)
            Q, R = c._costs(x, xg)
            yaw_w = float(np.abs(Q[3:7, 3:7]).max())
            if a.no_yaw:                                 # no orientation / spin cost (11-30 slide test)
                Q = Q.copy()
                Q[3:7, :] = 0.0
                Q[:, 3:7] = 0.0
                if not a.keep_spin:
                    Q[13:16, :] = 0.0
                    Q[:, 13:16] = 0.0
            c.c3.debug = True
            _, plan = c._evaluate(x, Q, R, xg)
            PRE = np.asarray(c.c3.dbg_pre[-1]) if getattr(c.c3, "dbg_pre", None) else None   # last ADMM round (N, 2, nl)
            if not plan.get("ok") or plan.get("Lam") is None:
                continue
            L = c.fac.build(x)
            kinds = [ct[4] for ct in c.fac.contacts(x) for _ in range(4)]
            if len(kinds) != L.D.shape[1]:
                continue
            X, U, Lam = np.asarray(plan["X"]), np.asarray(plan["U"]), np.asarray(plan["Lam"])
            dt = float(c.pp.dt)
            ie = [i for i, kd in enumerate(kinds) if kd == "ee"]
            ig = [i for i, kd in enumerate(kinds) if kd == "ground"]
            Fe, Fg, Ff, res, Pg, fric, Nrat = [], [], [], [], [], [], []
            for j in range(len(U)):
                free = (L.A @ X[j] + L.B @ U[j] + L.d)[IV] - X[j][IV]
                dve = L.D[IV][:, ie] @ Lam[j][ie]
                dvg = L.D[IV][:, ig] @ Lam[j][ig]
                res.append(float(np.linalg.norm(X[j + 1][IV] - X[j][IV] - free - dve - dvg)))
                Fe.append(m * dve / dt)
                Fg.append(m * dvg / dt)
                Ff.append(m * free / dt)
                vmid = 0.5 * (X[j][IV] + X[j + 1][IV])
                Pg.append(float(m * dvg / dt @ vmid))        # power of the ground force on the pin [W]
                # sliding knots: table friction along -v must be mu * (table normal) (kinetic friction)
                if np.linalg.norm(vmid) > 1e-3:
                    Nn = float(np.sum(Lam[j][ig]))               # polyhedral cone: normal = sum of edge forces
                    Nrat.append(Nn / (m * 9.81))
                    fric.append(float(-(m * dvg / dt) @ (vmid / np.linalg.norm(vmid))) / (c.pp.mu_ground * m * 9.81))
            Fe, Fg, Ff = np.array(Fe), np.array(Fg), np.array(Ff)
            # per-knot along the planned pin motion direction (unit vector of the knot velocity, else the goal dir)
            ser = []
            xr = x.copy()
            # final-QP tip state per knot (2026-11-30): projection delta of the tip edges (Lam_full = delta_lam * s);
            # released = every tip edge has delta_lam == 0 -> the final QP weights lam_tip x1000 (c3_plus.cc lock)
            LF = np.asarray(plan.get("Lam_full", Lam))
            # tip contact frame at the solve state (first pusher pair): planned tip-vs-pin relative velocity per knot
            cte = [ct for ct in c.fac.contacts(x) if ct[4] == "ee"][0]
            n_t, p_t = np.asarray(cte[2], float), np.asarray(cte[1], float)
            for j in range(len(U)):
                vm = 0.5 * (X[j][IV] + X[j + 1][IV])
                vh = vm / np.linalg.norm(vm) if np.linalg.norm(vm) > 1e-4 else u_g
                lt = solve_lcp(L.F, L.E @ xr + L.H @ U[j] + L.c)
                xr = L.A @ xr + L.B @ U[j] + (L.D @ lt if lt is not None else 0) + L.d
                ser.append([float(Fe[j] @ vh), float(Fg[j] @ vh), float(np.linalg.norm(vm)),
                            float(c.pp.mu_ground * m * 9.81) if np.linalg.norm(vm) > 1e-3 else 0.0,
                            float(X[j + 1][IV] @ u_g), float(xr[IV] @ u_g),
                            float(np.mean(LF[j][ie] == 0)), float(np.sum(Lam[j][ie])),
                            float(np.linalg.norm(X[j + 1, 7:9] - X[j, 7:9])),
                            # the projection's forces (delta, physical) on the pin along the same direction (11-30)
                            float(m * (L.D[IV][:, ie] @ LF[j][ie]) / dt @ vh),
                            float(m * (L.D[IV][:, ig] @ LF[j][ig]) / dt @ vh),
                            *_slip(X[j], X[j + 1], n_t, p_t),
                            # last-round pre-projection (w + z) of the 4 tip edges, scaled units: lam x4, eta x4 (11-30)
                            *(list(PRE[j, 0, ie[:4]]) + list(PRE[j, 1, ie[:4]]) if PRE is not None else [np.nan] * 8),
                            # forces along the GOAL direction [N] (cols 21-23): pusher, table, rest of the dynamics
                            float(Fe[j] @ u_g), float(Fg[j] @ u_g), float(Ff[j] @ u_g),
                            float((X[j + 1, 0:2] - X[j, 0:2]) @ u_g / dt)])          # col 24: planned tip velocity
            # the same model's physics for the plan's first input: exact LCP
            lam_t = solve_lcp(L.F, L.E @ x + L.H @ U[0] + L.c)
            fg_true = fe_true = np.nan
            v_true = np.full(2, np.nan)
            if lam_t is not None:
                fg_true = float(m * (L.D[IV][:, ig] @ lam_t[ig]) / dt @ u_g)
                fe_true = float(m * (L.D[IV][:, ie] @ lam_t[ie]) / dt @ u_g)
                v_true = (L.A @ x + L.B @ U[0] + L.D @ lam_t + L.d)[IV]
            # reproduction check against the logged plan (pin travel over the horizon)
            obj = np.asarray(pl["data"]["obj"], float)
            # actual pin motion over the plan horizon after the solve (logged states), along the goal direction
            k2 = int(np.searchsorted(st_ts, pl["ts"] + len(U) * dt) - 1)
            act_g = float((np.array(states[k2]["data"]["box"][:2]) - np.array(bx[:2])) @ u_g) if k2 > k else np.nan
            rows.append(dict(act_g=act_g, ser=np.array(ser), push=os.path.basename(os.path.dirname(pdir)) + "/" + os.path.basename(pdir),
                             yaw_w=yaw_w, fe0=float(Fe[0] @ u_g), fg0=float(Fg[0] @ u_g), fe=float(np.mean(Fe @ u_g)),
                             fg=float(np.mean(Fg @ u_g)), pg_pos=float(np.mean(np.array(Pg) > 1e-9)),
                             v0=float(X[1][IV] @ u_g), ve0=float((X[1, 0:2] - X[0, 0:2]) @ u_g / dt), v_true=float(v_true @ u_g), fg_true=fg_true, fe_true=fe_true,
                             res=float(max(res)), fric=float(np.median(fric)) if fric else np.nan,
                             nrat=float(np.median(Nrat)) if Nrat else np.nan, trav=float((X[-1, 7:9] - X[0, 7:9]) @ u_g),
                             trav_log=float((obj[-1, :2] - obj[0, :2]) @ u_g), mumg=float(c.pp.mu_ground * m * 9.81)))
            n_done += 1
        print(f"{pdir}: {n_done} plans", flush=True)
    if not rows:
        print("no plans")
        return
    if a.dump:
        np.savez(a.dump, ser=np.array([r["ser"] for r in rows], dtype=object), push=[r["push"] for r in rows],
                 fric=[r["fric"] for r in rows], fe0=[r["fe0"] for r in rows], mumg=rows[0]["mumg"], mass=a.mass, act_g=[r["act_g"] for r in rows],
                 dt=float(c.pp.dt))
    g = lambda k: np.array([r[k] for r in rows])  # noqa: E731
    q = lambda v: f"med {np.nanmedian(v):+.3f}  (p10 {np.nanpercentile(v, 10):+.3f}, p90 {np.nanpercentile(v, 90):+.3f})"  # noqa: E731
    print(f"\n{len(rows)} replayed C3 plans; forces on the pin along the goal direction [N] "
          f"(table friction limit mu m g = {rows[0]['mumg']:.3f} N):")
    print(f"  reproduction: replayed pin travel over the horizon {q(1e3 * g('trav'))} mm vs logged {q(1e3 * g('trav_log'))} mm")
    print(f"  dynamics residual of the final QP (max over knots) {np.max(g('res')):.1e} m/s (decomposition is exact)")
    print(f"  PLAN, first knot:   pusher {q(g('fe0'))}   table {q(g('fg0'))}")
    print(f"  PLAN, horizon mean: pusher {q(g('fe'))}   table {q(g('fg'))}")
    print(f"  EXACT LCP, same first input: pusher {q(g('fe_true'))}   table {q(g('fg_true'))}")
    print(f"  pusher velocity, first knot (plan): {q(1e3 * g('ve0'))} mm/s; pusher force / mu m g (first knot): "
          f"{q(g('fe0') / rows[0]['mumg'])}")
    print(f"  pin velocity after the first knot: plan {q(1e3 * g('v0'))} mm/s vs exact {q(1e3 * g('v_true'))} mm/s")
    print(f"  share of plans whose table force points TOWARD the goal (propulsive): {np.mean(g('fg0') > 1e-4):.0%}; "
          f"knots with positive table power (friction doing positive work): median share {np.median(g('pg_pos')):.0%}")
    print(f"  sliding knots (|v_pin| > 1 mm/s): table friction opposing the motion, as a fraction of mu m g: "
          f"{q(g('fric'))}  (physics: 1.0)")
    print(f"  table normal force / m g on those knots: {q(g('nrat'))}  (physics: 1.0)")
    share = g('fg0') / np.maximum(g('fe0') + g('fg0'), 1e-9)
    ok = (g('fe0') + g('fg0')) > 1e-4
    print(f"  plans with a nonzero orientation cost (pose phase): {np.mean(g('yaw_w') > 0):.0%}")
    print(f"  share of the plan's forward force supplied by the table (first knot, plans with net forward force): "
          f"median {np.median(share[ok]):.0%}")


if __name__ == "__main__":
    main()
