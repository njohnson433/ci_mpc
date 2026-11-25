#!/usr/bin/env python3
"""Phase 1.4 of docs/PLAN_principled_2026-11-26.md: Bayesian optimisation of push settings on the CALIBRATED push_env.

Run only after sbi_ppc.py --score passes (plan 0.5). Tuned (impedance robot stack):
    int_gain   controller push-integral gain [N/(m s)] (robot today 350; 0 = off)   log-uniform 50..5000
    int_cap    integral cap xy [N] (robot 2.5)                                      1..8
    w_Q        C3 pose weight (robot 8000)                                          log 2000..32000
    w_Q_pos    C3 position weight (robot 5000)                                      log 1250..20000
    progress_loops  C3 cycles without progress before repositioning (robot 64)     32..128
Evaluation: N_PUSH fixed pushes (fit set, seeded draw) x N_THETA fixed posterior samples, common random numbers (same
scenes / seeds for every candidate), first T_CAP s. Metrics kept per candidate (success, neighbour, landing, time,
repositions, static); scalar objective J = success - 0.5 neighbour - 0.01 time[s] (re-weightable from the log).
Optimiser: 10 Sobol points, then GP (Matern 2.5) expected improvement, one candidate at a time; resumable (bo_log.jsonl).
    ~/venvs/sbi/bin/python bo_tune.py [--iters 30] [--workers 24]
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sbi_calib as S  # noqa: E402

WORK = os.path.expanduser("~/ci_mpc_runs/rl/bo_push")
NAMES = ["log_int_gain", "int_cap", "log_w_Q", "log_w_Q_pos", "progress_loops"]
LOW = np.array([math.log(50.0), 1.0, math.log(2000.0), math.log(1250.0), 32.0])
HIGH = np.array([math.log(5000.0), 8.0, math.log(32000.0), math.log(20000.0), 128.0])
ROBOT = np.array([math.log(350.0), 2.5, math.log(8000.0), math.log(5000.0), 64.0])
N_PUSH, N_THETA = 40, 2


def setup(seed=0):
    rng = np.random.default_rng(seed)
    P = S.fit_pushes(os.path.expanduser("~/ci_mpc_runs/rl/real_push_dataset.jsonl"))
    P = [P[i] for i in rng.choice(len(P), N_PUSH, replace=False)]
    post = np.load(os.path.expanduser("~/ci_mpc_runs/rl/sbi_contact/posterior.npy"))
    TH = post[rng.choice(len(post), N_THETA, replace=False)]
    return P, TH


def jobs_for(x, P, TH):
    import push_env as E
    g, cap, wq, wqp, pl = float(np.exp(x[0])), float(x[1]), float(np.exp(x[2])), float(np.exp(x[3])), int(round(x[4]))
    jobs, meta = [], []
    for pi, p in enumerate(P):
        for ti, th in enumerate(TH):
            ang = 2 * math.pi * ((pi * 7 + ti * 3) % 16) / 16
            rand = dict(E.DEFAULT_RAND, **S.FIXED, plan_lat=p["plan_lat"], mu_g=float(th[0]), qd_k_plant=float(np.exp(th[1])),
                        restitution=float(th[2]), mu_ee_plant=float(th[3]), perc_bias_mu=float(th[4]),
                        perc_bias_sd=float(th[5]), int_gain=g, int_cap=cap,
                        tool_off=(0.00073 * math.cos(ang), 0.00073 * math.sin(ang)))
            theta = dict(p["theta"], w_Q=wq, w_Q_pos=wqp, progress_loops=pl)
            jobs.append(dict(scene=p["scene"], theta=theta, rand=rand, seed=1000 * pi + ti, landing=True,
                             t_lim=float(min(max(p["robot"]["t"], 10.0), S.T_CAP)), start_tip=p["start_tip"],
                             planner=dict(p["planner"]), record=True, plan_period=p["plan_period"]))
            meta.append(p["scene"]["target"])
    return jobs, meta


def evaluate(x, P, TH, workers):
    import push_env as E
    jobs, meta = jobs_for(x, P, TH)
    res = E.run_batch(jobs, workers)
    X = [S.sim_x(r, t) for r, t in zip(res, meta)]
    X = np.array([v for v in X if v is not None])
    T = np.array([r.get("t", np.nan) for r in res if r.get("stop") != "error"])
    m = dict(succ=float(X[:, 0].mean()), nb=float(X[:, 1].mean()), land=float(X[:, 2].mean()), repos=float(X[:, 3].mean()),
             static=float(np.nanmean(X[:, 4])), time=float(np.nanmean(T)), n=int(len(X)))
    m["J"] = m["succ"] - 0.5 * m["nb"] - 0.01 * m["time"]
    return m


def propose(Xs, Js, rng, n_cand=4000):
    from scipy.stats import norm
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    Z = (np.array(Xs) - LOW) / (HIGH - LOW)
    y = np.array(Js)
    gp = GaussianProcessRegressor(ConstantKernel(1.0) * Matern(length_scale=np.full(len(NAMES), 0.3), nu=2.5)
                                  + WhiteKernel(1e-3), normalize_y=True, n_restarts_optimizer=3).fit(Z, y)
    C = rng.random((n_cand, len(NAMES)))
    mu, sd = gp.predict(C, return_std=True)
    best = y.max()
    imp = mu - best - 0.01
    z = imp / np.maximum(sd, 1e-9)
    ei = imp * norm.cdf(z) + sd * norm.pdf(z)
    return LOW + C[int(np.argmax(ei))] * (HIGH - LOW)


def main():
    from scipy.stats import qmc
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    os.makedirs(WORK, exist_ok=True)
    logf = os.path.join(WORK, "bo_log.jsonl")
    done = [json.loads(l) for l in open(logf)] if os.path.exists(logf) else []
    P, TH = setup()
    rng = np.random.default_rng(len(done))
    init = [ROBOT] + list(LOW + qmc.Sobol(len(NAMES), seed=0).random(9) * (HIGH - LOW))   # robot settings first
    for it in range(len(done), a.iters):
        x = init[it] if it < len(init) else propose([d["x"] for d in done], [d["m"]["J"] for d in done], rng)
        m = evaluate(x, P, TH, a.workers)
        rec = dict(it=it, x=list(map(float, x)), m=m,
                   params=dict(int_gain=float(np.exp(x[0])), int_cap=float(x[1]), w_Q=float(np.exp(x[2])),
                               w_Q_pos=float(np.exp(x[3])), progress_loops=int(round(x[4]))))
        done.append(rec)
        with open(logf, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"it {it:2d} J {m['J']:+.3f} succ {m['succ']:.2f} nb {m['nb']:.2f} time {m['time']:.1f} s repos {m['repos']:.2f} "
              f"static {m['static']:.2f} | " + " ".join(f"{k} {v:.4g}" for k, v in rec["params"].items()), flush=True)
    b = max(done, key=lambda d: d["m"]["J"])
    print("best:", b["params"], b["m"])


if __name__ == "__main__":
    main()
