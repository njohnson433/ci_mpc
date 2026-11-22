#!/usr/bin/env python3
"""Level-1 policy search (docs/research/rl_switching_env.md): CMA-ES over C3+'s decision-rule parameters theta, evaluated
in the abstract push env (push_env.py) with domain randomization. Self-contained numpy CMA-ES (no `cma` package in the
system Python; Hansen's standard (mu/mu_w, lambda) update).

Each generation: lambda candidates x n_scenes episodes, the SAME scenes and randomization seeds for every candidate
(common random numbers -> a fair comparison); objective = mean episode cost (lower is better):
    cost = t (s, capped at t_lim) + T_FAIL * (not success) + W_NB * neighbour contacts
Parameters are searched in a normalized space (log for scales, linear for fractions) within bounds; the default
(current hand-tuned) theta is the start mean and is re-evaluated each generation as the reference.

    cma_theta.py --out ~/ci_mpc_runs/rl/cma1 --gens 30 --lam 16 --scenes 8 --workers 32 [--held-out]
Resumable: state.json in --out after each generation.
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import push_env as E  # noqa: E402

T_FAIL, W_NB = 60.0, 2.0
# name, default, lo, hi, log-scale?, kind ("cp" = ControllerParams, "ffa" = ForceAdapt kwarg)
PARAMS = [
    ("c3_to_repos_frac", 0.6, 0.2, 0.95, False, "cp"),
    ("c3_to_repos_frac_pos", 0.7, 0.2, 0.95, False, "cp"),
    ("repos_to_c3_frac", 0.9, 0.3, 0.99, False, "cp"),
    ("repos_to_c3_frac_pos", 0.5, 0.2, 0.95, False, "cp"),
    ("repos_to_repos_frac", 0.7, 0.3, 0.95, False, "cp"),
    ("repos_to_repos_frac_pos", 0.7, 0.3, 0.95, False, "cp"),
    ("progress_drop", 0.1, 0.02, 0.5, True, "cp"),
    ("progress_window_s", 12.8, 2.0, 30.0, True, "cp"),      # -> progress_loops = window / plan_period
    ("buffer_distance", 0.010, 0.003, 0.03, True, "cp"),
    ("sample_clearance", 0.008, 0.003, 0.02, True, "cp"),
    ("repos_height", 0.04, 0.015, 0.08, True, "cp"),
    ("up", 0.5, 0.1, 3.0, True, "ffa"),
    ("tau", 0.2, 0.05, 1.0, True, "ffa"),
    ("v_lo", 0.001, 0.0003, 0.005, True, "ffa"),
    ("v_hi", 0.010, 0.004, 0.03, True, "ffa"),
]


def to_unit(vals):
    u = []
    for (n, d, lo, hi, lg, _), v in zip(PARAMS, vals):
        u.append((math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo)) if lg else (v - lo) / (hi - lo))
    return np.array(u)


def from_unit(u):
    out = []
    for (n, d, lo, hi, lg, _), x in zip(PARAMS, np.clip(u, 0.0, 1.0)):
        out.append(math.exp(math.log(lo) + x * (math.log(hi) - math.log(lo))) if lg else lo + x * (hi - lo))
    return out


def theta_of(vals, plan_period=0.2, ffa_on=True):
    th, ffa = {}, {}
    for (n, *_rest), v in zip(PARAMS, vals):
        kind = _rest[-1]
        if n == "progress_window_s":
            th["progress_loops"] = max(4, int(round(v / plan_period)))
        elif kind == "cp":
            th[n] = float(v)
        else:
            ffa[n] = float(v)
    th["ffa"] = ffa if ffa_on else None
    return th


def ep_cost(r, t_lim):
    if r.get("stop") == "error":
        return T_FAIL + t_lim
    return min(r["t"], t_lim) + T_FAIL * (not r["success"]) + W_NB * r.get("nb_contacts", 0)


class CMA:
    def __init__(self, x0, sigma0, lam=None, seed=0):
        self.n = len(x0)
        self.lam = lam or 4 + int(3 * math.log(self.n))
        self.mu = self.lam // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1.0 / np.sum(self.w ** 2)
        n = self.n
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0, math.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.chin = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.m, self.sigma = np.asarray(x0, float), float(sigma0)
        self.C, self.pc, self.ps = np.eye(n), np.zeros(n), np.zeros(n)
        self.gen, self.rng = 0, np.random.default_rng(seed)

    def ask(self):
        D2, B = np.linalg.eigh(self.C)
        D = np.sqrt(np.maximum(D2, 1e-20))
        self._B, self._D = B, D
        Z = self.rng.standard_normal((self.lam, self.n))
        return self.m + self.sigma * (Z * D) @ B.T

    def tell(self, X, f):
        idx = np.argsort(f)
        Xs = X[idx[: self.mu]]
        m_old = self.m
        self.m = self.w @ Xs
        y = (self.m - m_old) / self.sigma
        Cinvsqrt = self._B @ np.diag(1 / self._D) @ self._B.T
        self.ps = (1 - self.cs) * self.ps + math.sqrt(self.cs * (2 - self.cs) * self.mueff) * Cinvsqrt @ y
        hsig = np.linalg.norm(self.ps) / math.sqrt(1 - (1 - self.cs) ** (2 * (self.gen + 1))) / self.chin < 1.4 + 2 / (self.n + 1)
        self.pc = (1 - self.cc) * self.pc + hsig * math.sqrt(self.cc * (2 - self.cc) * self.mueff) * y
        Y = (Xs - m_old) / self.sigma
        self.C = ((1 - self.c1 - self.cmu) * self.C + self.c1 * (np.outer(self.pc, self.pc) + (1 - hsig) * self.cc * (2 - self.cc) * self.C)
                  + self.cmu * (Y.T * self.w) @ Y)
        self.sigma *= math.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chin - 1))
        self.gen += 1

    def state(self):
        return dict(m=self.m.tolist(), sigma=self.sigma, C=self.C.tolist(), pc=self.pc.tolist(), ps=self.ps.tolist(),
                    gen=self.gen, lam=self.lam)

    def load(self, s):
        self.m, self.sigma, self.C = np.array(s["m"]), s["sigma"], np.array(s["C"])
        self.pc, self.ps, self.gen = np.array(s["pc"]), np.array(s["ps"]), s["gen"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gens", type=int, default=30)
    ap.add_argument("--lam", type=int, default=16)
    ap.add_argument("--scenes", type=int, default=8, help="episodes per candidate (scene x randomization)")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--sigma", type=float, default=0.15, help="initial step in the unit box")
    ap.add_argument("--t-lim", type=float, default=60.0)
    ap.add_argument("--no-ffa", action="store_true", help="force adaptation off (baseline env)")
    ap.add_argument("--no-rand", action="store_true")
    ap.add_argument("--scans", default=os.path.expanduser("~/ci_mpc_runs/real/mpc_free/pinpush_1*/scan_1/pinsee/pins.json"))
    ap.add_argument("--held-out", default="1549,1335", help="scan run ids kept out of training (evaluation only)")
    ap.add_argument("--calib", default="", help="isaac_calib.py json: centre the plant randomization on its best config")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.calib:      # rand dicts are built here (parent) and passed whole to the workers, so updating them here suffices
        best = json.load(open(a.calib))["best"]["cfg"]
        E.DEFAULT_RAND.update(best)
        if "f_s" in best:
            E.RAND_RANGES["f_s"] = (max(0.2, best["f_s"] - 0.4), best["f_s"] + 0.4)
        print(f"cma_theta: plant centred on the Isaac calibration {best}", flush=True)
    held = {f"pinpush_{h}" for h in a.held_out.split(",") if h}
    scans = sorted(glob.glob(a.scans))
    train_paths = [p for p in scans if not any(h in p for h in held)]
    rng0 = np.random.default_rng(0)
    pool_scenes = E.scenes_from_scans(train_paths, rng0, jitter=(0.002, math.radians(5)))
    print(f"cma_theta: {len(pool_scenes)} training scenes from {len(train_paths)} scans; held out {sorted(held)}", flush=True)
    x0 = to_unit([p[1] for p in PARAMS])
    es = CMA(x0, a.sigma, a.lam)
    sp = os.path.join(a.out, "state.json")
    log = []
    if os.path.exists(sp):
        st = json.load(open(sp))
        es.load(st["cma"])
        log = st["log"]
        print(f"cma_theta: resumed at generation {es.gen}", flush=True)
    while es.gen < a.gens:
        g_rng = np.random.default_rng(1000 + es.gen)
        idx = g_rng.choice(len(pool_scenes), a.scenes, replace=len(pool_scenes) < a.scenes)
        rands = [dict(E.DEFAULT_RAND) if a.no_rand else E.sample_rand(g_rng) for _ in idx]
        seeds = [int(g_rng.integers(1 << 30)) for _ in idx]
        X = es.ask()
        cands = [x0] + list(X)                       # candidate 0 = the default theta (reference)
        jobs = []
        for x in cands:
            th = theta_of(from_unit(x), ffa_on=not a.no_ffa)
            jobs += [dict(scene=pool_scenes[i], theta=th, rand=rr, seed=sd, t_lim=a.t_lim) for i, rr, sd in zip(idx, rands, seeds)]
        t0 = time.time()
        res = E.run_batch(jobs, a.workers)
        C = np.array([ep_cost(r, a.t_lim) for r in res]).reshape(len(cands), a.scenes)
        f = C.mean(axis=1)
        es.tell(X, f[1:])
        best = int(np.argmin(f[1:])) + 1
        succ = np.array([r.get("success", False) for r in res]).reshape(len(cands), a.scenes).mean(axis=1)
        rec = dict(gen=es.gen, wall_s=time.time() - t0, f_default=float(f[0]), f_best=float(f[best]), f_mean=float(f[1:].mean()),
                   succ_default=float(succ[0]), succ_best=float(succ[best]), sigma=es.sigma,
                   best_theta=dict(zip([p[0] for p in PARAMS], map(float, from_unit(cands[best])))),
                   mean_theta=dict(zip([p[0] for p in PARAMS], map(float, from_unit(es.m)))),
                   errors=int(sum(r.get("stop") == "error" for r in res)))
        log.append(rec)
        json.dump(dict(cma=es.state(), log=log, args=vars(a)), open(sp, "w"), indent=1)
        print(f"gen {es.gen}: default {rec['f_default']:.1f} (succ {rec['succ_default']:.2f}) | best {rec['f_best']:.1f} "
              f"(succ {rec['succ_best']:.2f}) | mean {rec['f_mean']:.1f} | sigma {es.sigma:.3f} | {rec['wall_s']:.0f} s"
              f"{' | ERRORS ' + str(rec['errors']) if rec['errors'] else ''}", flush=True)
    print("cma_theta: done; mean theta:", json.dumps(log[-1]["mean_theta"], indent=1) if log else "-", flush=True)


if __name__ == "__main__":
    main()
