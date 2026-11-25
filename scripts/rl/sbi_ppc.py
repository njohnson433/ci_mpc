#!/usr/bin/env python3
"""Phase 0.5 of docs/PLAN_principled_2026-11-26.md: posterior predictive + held-out acceptance of the calibrated push_env.

Uses the contact posterior of sbi_calib.py (posterior.npy). Each push is replayed with ITS run's settings (cp.* via
run_theta, planner via planner_of, timing per run) at K posterior samples, over the first T_CAP s, and compared with the
robot's statistics over the same window (sbi_calib.robot_x_capped / sim_x):
  fit       the 136 impedance fit pushes (in-sample predictive check)
  held_int  pinpush_1842 + 1848 (impedance + --push-integral on: int_gain 350, int_cap 2.5 N)
  held_jp   pinpush_1819 (joint position LLC; APPROXIMATED - push_env has no joint-position plant: identified jointpos
            tip bias (0.18, -0.03) mm and a stiff tip k_imp 2e4, d_imp 2 sqrt(k m))
  (pinpush_1834_2 excluded: its planner setting pp.qd_k_ee is not supported by push_env's planner dict.)
ACCEPTANCE (plan 0.5, fixed before running): pooled static within 10 points, repositions / push ratio 0.6-1.6,
neighbour-stop rate within 10 points, per group; and the integral effect (held_int vs fit) with the robot's sign and
>= half its size on static share and repositions.
    sbi_ppc.py --build [--k 5]  ->  push_env_dist run / merge  ->  sbi_ppc.py --score
"""
import argparse
import json
import math
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sbi_calib as S  # noqa: E402

WORK = os.path.expanduser("~/ci_mpc_runs/rl/sbi_contact/ppc")
GROUPS = dict(held_int=["pinpush_1842", "pinpush_1848"], held_jp=["pinpush_1819"])


def build(k, seed=0):
    import honest_replay_calib as HC
    import push_env as E
    import push_env_dist as PD
    post = np.load(os.path.join(os.path.dirname(WORK), "posterior.npy"))
    rng = np.random.default_rng(seed)
    TH = post[rng.choice(len(post), k, replace=False)]
    sets = dict(fit=S.fit_pushes(os.path.expanduser("~/ci_mpc_runs/rl/real_push_dataset.jsonl")))
    for g, runs in GROUPS.items():
        sets[g] = HC.load(runs)
    jobs, meta, real = [], [], {}
    for g, P in sets.items():
        real[g] = [S.robot_x_capped(p).tolist() for p in P]
        for pi, p in enumerate(P):
            for ti, th in enumerate(TH):
                rand = dict(E.DEFAULT_RAND, **S.FIXED, plan_lat=p["plan_lat"], mu_g=float(th[0]),
                            qd_k_plant=float(np.exp(th[1])), restitution=float(th[2]), mu_ee_plant=float(th[3]),
                            perc_bias_mu=float(th[4]), perc_bias_sd=float(th[5]))
                if g == "held_int":
                    rand.update(int_gain=350.0, int_cap=2.5)
                if g == "held_jp":
                    rand.update(tip_bias=(0.00018, -0.00003), k_imp=2.0e4, d_imp=2.0 * math.sqrt(2.0e4 * 1.5))
                ang = rng.uniform(0, 2 * math.pi)
                rand["tool_off"] = (0.00073 * math.cos(ang), 0.00073 * math.sin(ang))
                jobs.append(dict(scene=p["scene"], theta=dict(p["theta"]), rand=rand, seed=1000 * pi + ti, landing=True,
                                 t_lim=float(min(max(p["robot"]["t"], 10.0), S.T_CAP)), start_tip=p["start_tip"],
                                 planner=dict(p["planner"]), record=True, plan_period=p["plan_period"]))
                meta.append(dict(group=g, push=pi, target=p["scene"]["target"]))
    os.makedirs(WORK, exist_ok=True)
    PD.save_jobs(jobs, os.path.join(WORK, "jobs.pkl"))
    json.dump(dict(meta=meta, real=real, theta=TH.tolist()), open(os.path.join(WORK, "meta.json"), "w"))
    print(f"{len(jobs)} jobs: " + ", ".join(f"{g} {len(P)} pushes" for g, P in sets.items()) + f" x {k} posterior samples")


def pooled(X):
    X = np.array([x for x in X if x is not None and np.isfinite(x[:4]).all()])
    return dict(n=len(X), succ=X[:, 0].mean(), nb=X[:, 1].mean(), land=X[:, 2].mean(), repos=X[:, 3].mean(),
                static=np.nanmean(X[:, 4]), behind=np.nanmean(X[:, 5]))


def score():
    M = json.load(open(os.path.join(WORK, "meta.json")))
    res = pickle.load(open(os.path.join(WORK, "out", "results.pkl"), "rb"))
    sim = {}
    for m, r in zip(M["meta"], res):
        sim.setdefault(m["group"], []).append(S.sim_x(r, m["target"]))
    rob = {g: pooled([np.array(x) for x in X]) for g, X in M["real"].items()}
    out, ok_all = {}, True
    print(f"{'group':9s} {'side':5s} {'n':>4} {'succ':>5} {'nb':>5} {'land':>5} {'repos':>5} {'static':>6} {'behind':>6}  checks")
    for g in rob:
        s_, r_ = pooled(sim[g]), rob[g]
        checks = dict(static=abs(s_["static"] - r_["static"]) <= 0.10, nb=abs(s_["nb"] - r_["nb"]) <= 0.10,
                      repos=0.6 <= s_["repos"] / max(r_["repos"], 1e-6) <= 1.6)
        ok_all &= all(checks.values())
        for side, d in (("robot", r_), ("sim", s_)):
            print(f"{g:9s} {side:5s} {d['n']:4d} {d['succ']:5.2f} {d['nb']:5.2f} {d['land']:5.2f} {d['repos']:5.2f} "
                  f"{d['static']:6.2f} {d['behind']:6.2f}" + (("  " + " ".join(f"{k}={'ok' if v else 'FAIL'}" for k, v in checks.items())) if side == "sim" else ""))
        out[g] = dict(sim=s_, robot=r_, checks=checks)
    if "held_int" in out:
        eff = {}
        for k_ in ("static", "repos"):
            dr = out["held_int"]["robot"][k_] - out["fit"]["robot"][k_]
            ds = out["held_int"]["sim"][k_] - out["fit"]["sim"][k_]
            eff[k_] = (dr, ds, np.sign(dr) == np.sign(ds) and abs(ds) >= 0.5 * abs(dr))
            print(f"integral effect on {k_}: robot {dr:+.2f}, sim {ds:+.2f} -> {'ok' if eff[k_][2] else 'FAIL'}")
        ok_all &= all(v[2] for v in eff.values())
    print("ACCEPTANCE:", "PASS" if ok_all else "FAIL")
    json.dump(out, open(os.path.join(WORK, "score.json"), "w"), indent=1, default=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--k", type=int, default=5)
    a = ap.parse_args()
    if a.build:
        build(a.k)
    if a.score:
        score()


if __name__ == "__main__":
    main()
