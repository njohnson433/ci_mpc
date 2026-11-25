#!/usr/bin/env python3
"""Night RL run 2026-11-23 (src-f1): CMA-ES over the decision parameters of TODAY's robot stack, in the
Isaac-calibrated push_env (LCS pin plant, tracked tip height, arm stiction centred on the calibration f_s 1.4 N).

Lessons from cma1 (11-23 morning) built in:
- training scenes = LOGGED ROBOT PUSH STARTS (scene, pushed pin, target, the runner's start point at hover height:
  C3+ picks the first contact), incl. the hard ones; held out: the newest run (pinpush_1749) -> evaluated at the end;
- 16 episodes per candidate (cma1's 8 gave +-20 noise between generations), common random numbers per generation;
- clearances FIXED robot-safe (buffer 10 / sample 8 mm; cma1 drove them to the 3 mm bound);
- fixed stack: start_repos, exec_pin_motion (+ candidate filter, descent guards), ForceAdapt on believed contact along
  the normal (gap 1.5 mm, normal_dir), 5 N ceiling, robot stop rules, clutter-aware sampling.
Searched (15): the 6 switching fractions, progress drop / window, exec push cone / infeasible count / approach speed /
max speed / press, ForceAdapt up / v_hi.
Objective per episode: t (capped) + 60 x fail + 2 x neighbour contacts (as cma1). Resumable (state.json).
At the end: paired held-out evaluation (default vs final mean vs best 3 per-generation candidates, 8 seeds each).

    cma_exec.py --out ~/ci_mpc_runs/rl/cma2 [--gens 40 --lam 12 --scenes 16 --workers 14]
"""
import argparse
import glob
import json
import math
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import push_env as E  # noqa: E402
from cma_theta import CMA  # noqa: E402

RUNS = os.path.expanduser("~/ci_mpc_runs/real/mpc_free")
TRAIN_RUNS = ["pinpush_1216", "pinpush_1257", "pinpush_1335", "pinpush_1549", "pinpush_1607", "pinpush_1619",
              "pinpush_1640_2", "pinpush_1658", "pinpush_1724"]
HELD_RUNS = ["pinpush_1749"]
T_LIM, T_FAIL, W_NB = 40.0, 60.0, 2.0
FIXED = dict(start_repos=True, exec_pin_motion=True, c3_min_clearance=0.003, buffer_distance=0.010,
             sample_clearance=0.008, c3_vertical_first=0.002, repos_target_check=True,
             repos_vertical_descent=True)          # descent guards opt-in since 2026-11-23 21:50
FFA_FIXED = dict(gap=0.0015, normal_dir=1.0)
# name, default (today's robot command), lo, hi, log-scale?, kind
PARAMS = [
    ("c3_to_repos_frac", 0.9, 0.3, 0.97, False, "cp"),
    ("c3_to_repos_frac_pos", 0.7, 0.3, 0.97, False, "cp"),
    ("repos_to_c3_frac", 0.9, 0.3, 0.99, False, "cp"),
    ("repos_to_c3_frac_pos", 0.5, 0.2, 0.95, False, "cp"),
    ("repos_to_repos_frac", 0.7, 0.3, 0.97, False, "cp"),
    ("repos_to_repos_frac_pos", 0.9, 0.3, 0.97, False, "cp"),
    ("progress_drop", 0.1, 0.02, 0.5, True, "cp"),
    ("progress_window_s", 9.6, 3.0, 20.0, True, "cp"),       # -> progress_loops at the env's 0.2 s replanning
    ("exec_push_cone_deg", 40.0, 15.0, 75.0, False, "cp"),
    ("exec_infeasible_n", 3.0, 1.0, 8.0, False, "cp_int"),
    ("exec_approach_speed", 0.008, 0.003, 0.025, True, "cp"),
    ("exec_max_speed", 0.025, 0.010, 0.060, True, "cp"),
    ("exec_press", 0.001, 0.0003, 0.003, True, "cp"),
    ("up", 2.5, 0.3, 4.0, True, "ffa"),
    ("v_hi", 0.025, 0.005, 0.040, True, "ffa"),
]


def to_unit(vals):
    return np.array([(math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo)) if lg else (v - lo) / (hi - lo)
                     for (n, d, lo, hi, lg, _), v in zip(PARAMS, vals)])


def from_unit(u):
    return [math.exp(math.log(lo) + x * (math.log(hi) - math.log(lo))) if lg else lo + x * (hi - lo)
            for (n, d, lo, hi, lg, _), x in zip(PARAMS, np.clip(u, 0.0, 1.0))]


def theta_of(vals, plan_period=0.2):
    th, ffa = dict(FIXED), dict(FFA_FIXED)
    for (n, _d, _lo, _hi, _lg, kind), v in zip(PARAMS, vals):
        if n == "progress_window_s":
            th["progress_loops"] = max(4, int(round(v / plan_period)))
        elif kind == "cp":
            th[n] = float(v)
        elif kind == "cp_int":
            th[n] = int(round(v))
        else:
            ffa[n] = float(v)
    th["ffa"] = ffa
    return th


def logged_pushes(runs):
    # PUSH_SCENES (opt-in, 2026-11-25): a JSON cache of these push starts (export_scenes) for machines without the
    # robot logs (Euler); same dicts, same order as reading the logs
    cache = os.environ.get("PUSH_SCENES")
    if cache:
        allp = json.load(open(cache))
        return [p for run in runs for p in allp if p["src"].split("/")[0] == run]
    out = []
    for run in runs:
        for d in sorted([d for d in glob.glob(f"{RUNS}/{run}/push_*") if re.search(r"push_\d+$", d)],
                        key=lambda p: int(p.rsplit("_", 1)[1])):
            try:
                s = json.load(open(d + "/summary.json"))
                z = np.load(d + "/traj.npz", allow_pickle=True)
            except Exception:
                continue
            if not (s.get("declutter") and s.get("others") is not None and s["args"].get("pin_hint")):
                continue
            act = np.where(z["mode"] != -1)[0]
            if len(act) == 0:
                continue
            h = [float(v) for v in s["args"]["pin_hint"].split(",")]
            pins = [list(map(float, o)) for o in s["others"]] + [[h[0], h[1], math.radians(h[2])]]
            tip = z["ee"][act[0]]
            out.append(dict(src=f"{run}/{os.path.basename(d)}", scene=dict(pins=pins, pin=len(pins) - 1,
                                                                             target=[float(v) for v in s["declutter"]["target"]]),
                            start_tip=[float(tip[0]), float(tip[1]), 0.04]))
    return out


def ep_cost(r):
    if r.get("stop") == "error":
        return T_FAIL + T_LIM
    return min(r["t"], T_LIM) + T_FAIL * (not r["success"]) + W_NB * r.get("nb_contacts", 0)


def jobs_for(theta, pushes, rands, seeds):
    return [dict(scene=P["scene"], theta=theta, rand=rr, seed=sd, t_lim=T_LIM, start_tip=P["start_tip"])
            for P, rr, sd in zip(pushes, rands, seeds)]


def final_eval(a, log, held):
    names = [p[0] for p in PARAMS]
    thetas = {"default": [p[1] for p in PARAMS], "final mean": [log[-1]["mean_theta"][n] for n in names]}
    for rec in sorted(log, key=lambda r: r["f_best"] - r["f_default"])[:3]:
        thetas[f"best of gen {rec['gen']}"] = [rec["best_theta"][n] for n in names]
    rng = np.random.default_rng(7)
    eps = [(P, E.sample_rand(rng), int(rng.integers(1 << 30))) for P in held for _ in range(8)]
    jobs, meta = [], []
    for tn, vals in thetas.items():
        th = theta_of(vals)
        jobs += jobs_for(th, [e[0] for e in eps], [e[1] for e in eps], [e[2] for e in eps])
        meta += [tn] * len(eps)
    res = E.run_batch(jobs, a.workers)
    by = {tn: [r for m, r in zip(meta, res) if m == tn] for tn in thetas}
    base = np.array([ep_cost(r) for r in by["default"]])
    print(f"\n== held-out ({', '.join(HELD_RUNS)}: {len(held)} pushes x 8 seeds)", flush=True)
    rep = {}
    for tn, R in by.items():
        c = np.array([ep_cost(r) for r in R]); d = c - base
        bs = np.random.default_rng(0).choice(d, (2000, len(d))).mean(axis=1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        succ = float(np.mean([r.get("success", False) for r in R]))
        nrep = float(np.mean([r.get("n_repos", 0) for r in R]))
        rep[tn] = dict(cost=float(c.mean()), d=float(d.mean()), ci=(float(lo), float(hi)), succ=succ, repos=nrep,
                       theta=dict(zip(names, map(float, thetas[tn]))))
        print(f"  {tn:20s} cost {c.mean():6.1f} | vs default {d.mean():+6.1f} [{lo:+.1f}, {hi:+.1f}] | success {succ:.0%} | "
              f"repos/push {nrep:.1f}", flush=True)
    json.dump(rep, open(os.path.join(a.out, "eval_heldout.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gens", type=int, default=40)
    ap.add_argument("--lam", type=int, default=12)
    ap.add_argument("--scenes", type=int, default=16)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--sigma", type=float, default=0.15)
    ap.add_argument("--calib", default=os.path.expanduser("~/ci_mpc_runs/rl/isaac_calib.json"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    best = json.load(open(a.calib))["best"]["cfg"]
    E.DEFAULT_RAND.update(best)
    E.RAND_RANGES["f_s"] = (max(0.2, best["f_s"] - 0.4), best["f_s"] + 0.4)
    train, held = logged_pushes(TRAIN_RUNS), logged_pushes(HELD_RUNS)
    print(f"cma_exec: plant {best}; {len(train)} training push starts, {len(held)} held out", flush=True)
    x0 = to_unit([p[1] for p in PARAMS])
    es = CMA(x0, a.sigma, a.lam)
    sp = os.path.join(a.out, "state.json")
    log = []
    if os.path.exists(sp):
        st = json.load(open(sp)); es.load(st["cma"]); log = st["log"]
        print(f"cma_exec: resumed at generation {es.gen}", flush=True)
    names = [p[0] for p in PARAMS]
    while es.gen < a.gens:
        g_rng = np.random.default_rng(1000 + es.gen)
        idx = g_rng.choice(len(train), a.scenes, replace=len(train) < a.scenes)
        pushes = [train[i] for i in idx]
        rands = [E.sample_rand(g_rng) for _ in idx]
        seeds = [int(g_rng.integers(1 << 30)) for _ in idx]
        X = es.ask()
        cands = [x0] + list(X)
        jobs = []
        for x in cands:
            jobs += jobs_for(theta_of(from_unit(x)), pushes, rands, seeds)
        t0 = time.time()
        res = E.run_batch(jobs, a.workers)
        C = np.array([ep_cost(r) for r in res]).reshape(len(cands), a.scenes)
        f = C.mean(axis=1)
        es.tell(X, f[1:])
        b = int(np.argmin(f[1:])) + 1
        succ = np.array([r.get("success", False) for r in res]).reshape(len(cands), a.scenes).mean(axis=1)
        rec = dict(gen=es.gen, wall_s=time.time() - t0, f_default=float(f[0]), f_best=float(f[b]), f_mean=float(f[1:].mean()),
                   succ_default=float(succ[0]), succ_best=float(succ[b]), sigma=es.sigma,
                   best_theta=dict(zip(names, map(float, from_unit(cands[b])))),
                   mean_theta=dict(zip(names, map(float, from_unit(es.m)))),
                   errors=int(sum(r.get("stop") == "error" for r in res)))
        log.append(rec)
        json.dump(dict(cma=es.state(), log=log, args=vars(a)), open(sp, "w"), indent=1)
        print(f"gen {es.gen}: default {rec['f_default']:.1f} (succ {rec['succ_default']:.2f}) | best {rec['f_best']:.1f} "
              f"(succ {rec['succ_best']:.2f}) | mean {rec['f_mean']:.1f} (mean-default {rec['f_mean'] - rec['f_default']:+.1f}) | "
              f"sigma {es.sigma:.3f} | {rec['wall_s']:.0f} s{' | ERRORS ' + str(rec['errors']) if rec['errors'] else ''}", flush=True)
    final_eval(a, log, held)


if __name__ == "__main__":
    main()
