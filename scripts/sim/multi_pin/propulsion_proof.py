#!/usr/bin/env python3
"""Numerical check of each step of the propulsion-artefact proof (docs/research/propulsion_artifact_proof.md, 2026-11-24).

Logged robot C3 states are replayed through the run's planner (as propulsion_budget.py does). For each plan, every
knot and each ground support point, the table friction pair along x and along y (edges n + mu d and n - mu d) is read
from the final QP:
  - the slip of the support point along d, from the QP's own eta (eta_+ - eta_- = 2 mu v_d, exact for an Anitescu pair),
  - delta: the projection decision of the last ADMM round for both edges (lam branch = edge "in contact", eta := 0),
  - r = eta sqrt(U_eta) / (lam sqrt(U_lam)) on the edge whose force would push ALONG the slip (physics: lam = 0 there).
    The projection releases it only if r > 1 (lemma 2 of the proof),
  - net friction along the slip vs mu x (normal force of the pair).
Claims checked:
  L1 balanced mode: on sliding knots both edges of the pair stay in the lam branch,
  L2 threshold: r << 1 (the release speed v* = sqrt(U_lam / U_eta) lam / (2 mu) is far above any planned speed),
  L3 the QP enforces eta = 0 only through G: residual slip is what the soft penalty buys,
  T2 at many ADMM rounds (converged): the slip -> 0 and the pin stops in the plan (stick fixed point, u has no lever),
  PA drag: the pusher's planned velocity along the contact normal vs the object's (final-QP pinning of eta_ee = 0).

  propulsion_proof.py PUSH_DIR [...] [--every 6] [--max 20] [--admm 8 16 32] [--mass 0 1.0]
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "real"))
import propulsion_budget as PB  # noqa: E402  (sets the other sys.path entries)
from ci_mpc_planner.c3plus.c3plus import solve_lcp  # noqa: E402


def states_of(pdir, every, mx):
    D_ = [json.loads(l) for l in open(os.path.join(pdir, "dash.jsonl"))]
    states = [d for d in D_ if d["type"] == "state"]
    st_ts = np.array([d["ts"] for d in states])
    plans = [d for d in D_ if d["type"] == "plan" and d["data"]["mode"] == "c3"]
    out = []
    for pl in plans[::every]:
        k = int(np.searchsorted(st_ts, pl["ts"]) - 1)
        if k >= 0:
            out.append(states[k]["data"])
        if len(out) >= mx:
            break
    return states[0]["data"], out


def x_of(sd):
    bx, ee, tz = sd["box"], sd["ee"], sd["table_z"]
    x = np.zeros(19)
    x[0:3] = [ee[0], ee[1], ee[2] - tz]
    x[3:7] = [math.cos(bx[2] / 2), 0, 0, math.sin(bx[2] / 2)]
    x[7:10] = [bx[0], bx[1], 0.005]
    return x


def analyse(c, x, goal_dir):
    xg = c._goal_state(x)
    Q, R = c._costs(x, xg)
    _, plan = c._evaluate(x, Q, R, xg)
    if not plan.get("ok") or plan.get("Lam") is None:
        return None
    o = c.c3.o
    L = c.fac.build(x)
    kinds = list(L.kinds)
    nl = L.D.shape[1]
    if 4 * len(kinds) != nl:
        return None
    N = len(plan["U"])
    s = float(plan["scale"])
    Lam = np.asarray(plan["Lam"])                 # unscaled [N]
    s_e = float(plan.get("scale_eta", s))         # two-scale rule (c3.scale_eta)
    Eta = np.asarray(plan["Eta"]) * s_e           # unscaled [m/s]
    dl = np.asarray(plan["warm"][0]).reshape(N, 2, nl)
    kap = math.sqrt(o.u_lam / o.u_eta) * s_e / s   # physical projection threshold (uncompensated two-scale rule)
    X = np.asarray(plan["X"])
    mu = c.pp.mu_ground
    slide = []                                    # rows: |v_slip|, both_lam, r, fric_ratio
    for k in range(N):
        for i, kd in enumerate(kinds):
            if kd != "ground":
                continue
            for a in (0, 2):                      # pairs (t1, -t1), (t2, -t2) = (+x, -x), (+y, -y)
                jp, jm = 4 * i + a, 4 * i + a + 1
                ep, em = Eta[k, jp], Eta[k, jm]
                lp, lm = Lam[k, jp], Lam[k, jm]
                v = (ep - em) / (2 * mu)          # slip of the support point along +d
                both = dl[k, 0, jp] > 0 and dl[k, 0, jm] > 0
                # the edge whose force points along the slip: +d edge when v > 0 (its eta = phi/dt + v_z + mu v)
                je, ee_, le = (jp, ep, lp) if v > 0 else (jm, em, lm)
                r = (ee_ / (kap * le)) if le > 1e-12 else np.inf
                ntot = lp + lm                     # normal carried by this pair
                fric = mu * (lm - lp) * np.sign(v) if v != 0 else 0.0   # friction opposing the slip
                slide.append([abs(v), both, r, fric / (mu * ntot) if ntot > 1e-9 else np.nan, le, ntot])
    slide = np.array(slide, float)
    # pin travel: plan vs exact rollout of the plan's own inputs
    U = np.asarray(plan["U"])
    xr = x.copy()
    for k in range(N):
        lt = solve_lcp(L.F, L.E @ xr + L.H @ U[k] + L.c)
        xr = L.A @ xr + L.B @ U[k] + L.D @ lt + L.d
    trav = float((X[-1, 7:9] - X[0, 7:9]) @ goal_dir)
    trav_true = float((xr[7:9] - x[7:9]) @ goal_dir)
    # pusher vs object velocity along the pusher contact normal (eta_ee pinning drags the pusher with the object)
    ie = [i for i, kd in enumerate(kinds) if kd == "ee"][0]
    qd = bool(getattr(c.pp, "quasi_dynamic", False))
    # pusher / pin travel along the goal over the horizon, and (quasi-dynamic) the planned press u - actual displacement
    ptip = float((X[-1, 0:2] - X[0, 0:2]) @ goal_dir)
    n = L.normals[ie][:2] / max(np.linalg.norm(L.normals[ie][:2]), 1e-9)
    press = float(np.median([(U[k, :2] - (X[k + 1, 0:2] - X[k, 0:2])) @ n for k in range(N)])) if qd else np.nan
    ee_on = float(np.mean(dl[:, 0, 4 * ie:4 * ie + 4].max(axis=1) > 0))
    vpush = float(np.mean([(X[k + 1, 0:2] - X[k, 0:2]) @ n / L.dt for k in range(N)]))
    vobj = float(np.mean([(X[k + 1, 7:9] - X[k, 7:9]) @ n / L.dt for k in range(N)]))
    fpush = float(np.mean([np.sum(Lam[k, 4 * ie:4 * ie + 4]) for k in range(N)]))
    return dict(slide=slide, trav=trav, trav_true=trav_true, viol=plan["viol"][-1] if plan["viol"] else np.nan,
                ee_on=ee_on, ptip=ptip, press=press, vpush=vpush, vobj=vobj, fpush=fpush, gap=float(L.phi[ie]), s=s, kap=kap, mu=mu,
                g_final=o.g_eta * o.rho_scale ** o.admm_iter)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("push", nargs="+")
    ap.add_argument("--every", type=int, default=6)
    ap.add_argument("--max", type=int, default=20)
    ap.add_argument("--admm", type=int, nargs="+", default=[8])
    ap.add_argument("--mass", type=float, nargs="+", default=[0.0])
    ap.add_argument("--set", nargs="*", default=[], help="planner overrides, e.g. pp.quasi_dynamic=True")
    ap.add_argument("--vslide", type=float, default=1e-3, help="sliding knot: |slip| > this [m/s]")
    a = ap.parse_args()
    for mass in a.mass:
        for admm in a.admm:
            R = []
            for pdir in a.push:
                c, A = PB.setup(os.path.join(pdir, "summary.json"), mass, [f"admm={admm}"] + a.set)
                s0, sts = states_of(pdir, a.every, a.max)
                goal = s0["goal"]
                c.reset_goal(np.array(goal[:2]), float(goal[2]))
                for sd in sts:
                    x = x_of(sd)
                    g = np.array(goal[:2]) - x[7:9]
                    if np.linalg.norm(g) < 1e-3:
                        continue
                    r = analyse(c, x, g / np.linalg.norm(g))
                    if r is not None:
                        R.append(r)
            if not R:
                print("no plans")
                continue
            S = np.vstack([r["slide"] for r in R if len(r["slide"])] or [np.zeros((0, 6))])
            sl = S[:, 0] > a.vslide
            med = lambda v: f"{np.nanmedian(v):.3g} (p10 {np.nanpercentile(v, 10):.3g}, p90 {np.nanpercentile(v, 90):.3g})"  # noqa: E731
            g = lambda k: np.array([r[k] for r in R])  # noqa: E731
            m_ = mass if mass > 0 else float(A["mass"])
            print(f"\n=== mass {m_:.4f} kg, ADMM {admm}: {len(R)} plans, {len(S)} ground pair-knots, "
                  f"{sl.sum()} sliding (|slip| > {1e3 * a.vslide:.0f} mm/s); kappa = sqrt(U_lam/U_eta) = {R[0]['kap']:.1f}, "
                  f"LCS scale s {med(g('s'))}, final G_eta {R[0]['g_final']:.3g}")
            if sl.any():
                print(f"  L1 both edges in the lam branch on sliding pair-knots: {np.mean(S[sl, 1] > 0):.0%}")
                print(f"  L2 release ratio r on the edge that must release (r > 1 releases): {med(S[sl, 2])}; "
                      f"share r > 1: {np.mean(S[sl, 2] > 1):.0%}")
                print(f"     lam on that edge {med(1e3 * S[sl, 4])} mN -> release speed v* = kappa lam / (2 mu): "
                      f"{med(R[0]['kap'] * S[sl, 4] / (2 * R[0]['mu']))} m/s")
                print(f"  L3 slip on sliding pair-knots {med(1e3 * S[sl, 0])} mm/s; friction opposing it / (mu N): "
                      f"{med(S[sl, 3])} (Coulomb: 1)")
            print(f"  share of pair-knots sliding: {sl.mean():.0%}; all pair-knots both-lam: {np.mean(S[:, 1] > 0):.0%}")
            print(f"  pin travel over the horizon: plan {med(1e3 * g('trav'))} mm vs exact rollout of its inputs "
                  f"{med(1e3 * g('trav_true'))} mm; last-round violation {med(g('viol'))}")
            print(f"  pusher travel over the horizon along the goal {med(1e3 * g('ptip'))} mm; pin/pusher travel > 1 in "
                  f"{np.mean(g('trav') > g('ptip') + 1e-4):.0%} of plans; qd press (u - actual displacement) {med(1e6 * g('press'))} um")
            print(f"  pusher pair in contact (delta) share of knots {med(g('ee_on'))}; gap {med(1e3 * g('gap'))} mm; "
                  f"along the normal: pusher v {med(1e3 * g('vpush'))} mm/s, object v {med(1e3 * g('vobj'))} mm/s; "
                  f"pusher normal force {med(1e3 * g('fpush'))} mN (mu m g = {1e3 * R[0]['mu'] * m_ * 9.81:.0f} mN)")


if __name__ == "__main__":
    main()
