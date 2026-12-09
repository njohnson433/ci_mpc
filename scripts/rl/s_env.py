#!/usr/bin/env python3
"""Environment for LEARNING the complementarity scale s of C3+ (paper H1 / H3; 2026-12-09).

One episode = one declutter push with the R1844 planner (released Push Anything weights, 3 ADMM rounds, our sampling:
the arm family of the S1 s sweep, c3plus_batch PDGc3pR1844*), closed loop in the abstract push_env plant. The agent
sets ONLY the scale rule; everything else is the R1844 setting.

  context / observation   o = [log10 m]                     (true part mass; planner model = plant, as in S1)
  action                  a in [-1, 1]^k, mapped to log10 s in [LOG_S_LO, LOG_S_HI]
        mode "fixed"      k = 1: s for lam and eta                       (c3.scale_fixed = s)
        mode "two"        k = 1: eta scale s_eta, lam per part           (c3.scale_fixed = 0, c3.scale_eta = s_eta)
        mode "both"       k = 2: s_lam and s_eta                         (c3.scale_fixed = s_lam, c3.scale_eta = s_eta)
  reference rules (no action): "per_part" (s = ||A|| / ||D||, the released rule), "fixed04" (0.4), "two04"
  reward                  r = success - W_T * t / t_lim - W_NB * (stopped by the neighbour guard)
  episode                 contextual bandit: one action per push (the scale is constant within a push)

Limits (state them with any result): the plant is push_env (pin geometry only, quasi-static pin, impedance pusher),
whose calibrations against the robot failed structurally (PROGRESS 11-26). GATE before any training: `gate` below must
reproduce the Isaac S1 ranking at 22.6 g (per-part 0.17, s 0.005 0.27, 0.043 0.58, 0.13 0.67, 0.4 0.71, 1.49 0.58 goals
per push; two-scale 0.55 vs fixed 0.64 in its batch). If it does not, s must be learned with Isaac as the backend.

    s_env.py smoke                                   one episode per reference rule, local, 1 worker
    s_env.py gate --out DIR [--scenes 24 --seeds 2]  writes DIR/jobs.pkl (+ meta.json) for scripts/rl/euler/submit.sh
    s_env.py table --dir DIR                         after fetch.sh: goals per push per mass x rule
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import push_env as E  # noqa: E402

LOG_S_LO, LOG_S_HI = -3.5, 0.7          # s 3.2e-4 .. 5.0 (per-part values of the object set: 1.2e-4 .. 0.24; sweep top 4.47)
W_T, W_NB, T_LIM = 0.2, 0.5, 60.0
MASSES = (0.00596, 0.0226, 0.05, 1.0)   # nut, pin, the 50 g objects, box (object_set.py)

# R1844 in push_env terms (c3plus_batch PDGc3pR1844s04 minus the Isaac / declutter-loop flags): cp overrides
R1844_CP = dict(g_scale=1.0, w_Q=80.0, w_Q_pos=50.0, progress_drop=0.5, progress_loops=16, buffer_distance=0.008,
                sample_clearance=0.0075, repos_height=0.1064, repos_speed=0.18, repos_eval_contact=-1.0,
                policy_c=(), policy_r=(), policy_s=(1.26, 0.0, 0.0), sample_parts=(), extra_stay=1.0,
                sample_objects="primary", obstacle_clearance=-1.0, c3_vertical_first=0.002, ang_tol=0.2)
R1844_PL = dict(qd=False, admm=3, rho=3.0, N=7, declutter_cost="", multi=1, pp=dict(mu_oo=0.3))
R1844_RAND = dict(trk_pos=0.0007, trk_yaw=0.0175, trk_rate=9.0, latency=0.05, plan_lat=0.30)   # --obs-* / --min-plan-latency

RULES = {"per_part": dict(scale_fixed=0.0), "fixed04": dict(scale_fixed=0.4),
         "two04": dict(scale_fixed=0.0, scale_eta=0.4)}


def to_s(a):
    """[-1, 1] -> s (log-uniform over [10^LOG_S_LO, 10^LOG_S_HI])."""
    return 10.0 ** (LOG_S_LO + 0.5 * (float(np.clip(a, -1.0, 1.0)) + 1.0) * (LOG_S_HI - LOG_S_LO))


def from_s(s):
    return 2.0 * (math.log10(s) - LOG_S_LO) / (LOG_S_HI - LOG_S_LO) - 1.0


def scale_opts(mode, action):
    """C3Options overrides for an action (or a reference rule name)."""
    if isinstance(action, str):
        return dict(RULES[action])
    a = np.atleast_1d(np.asarray(action, float))
    if mode == "fixed":
        return dict(scale_fixed=to_s(a[0]))
    if mode == "two":
        return dict(scale_fixed=0.0, scale_eta=to_s(a[0]))
    if mode == "both":
        return dict(scale_fixed=to_s(a[0]), scale_eta=to_s(a[1]))
    raise ValueError(mode)


def job(scene, mass, c3, seed, t_lim=T_LIM):
    """push_env.episode kwargs: R1844 planner with the C3Options overrides c3, true mass `mass` in plant and model."""
    pl = dict(R1844_PL, mass=float(mass), c3=dict(seed_oo=True, **c3))
    return dict(scene=scene, theta=dict(R1844_CP, ffa=None), rand=dict(E.DEFAULT_RAND, m_pin=float(mass), **R1844_RAND),
                seed=int(seed), t_lim=t_lim, planner=pl)


def reward(m):
    if m.get("stop") == "error":
        return float("nan")
    return float(bool(m["success"])) - W_T * min(m["t"], T_LIM) / T_LIM - W_NB * float(m.get("stop") == "neighbour")


def obs(mass):
    return np.array([math.log10(mass)], np.float32)


def scenes(n=0, scans="~/ci_mpc_runs/real/mpc_free/pinpush_1*/scan_1/pinsee/pins.json"):
    sc = E.scenes_from_scans(sorted(glob.glob(os.path.expanduser(scans))))
    return sc[:n] if n else sc


class SEnv:
    """Vectorized contextual bandit over the scale rule. reset() draws (scene, mass) per env; step(actions) runs one
    push per env in a process pool and returns (obs_next, reward, done = True, info). Same interface as a
    gymnasium VectorEnv restricted to one-step episodes; a common-random-number seed per (scene, mass) draw."""

    def __init__(self, scene_list, n_envs=32, mode="fixed", masses=None, mass_range=(0.005, 1.0), workers=32, seed=0):
        self.sc, self.n, self.mode, self.workers = scene_list, n_envs, mode, workers
        self.masses, self.mass_range = masses, mass_range
        self.rng = np.random.default_rng(seed)
        self.n_act = 2 if mode == "both" else 1
        self._ctx = None

    def reset(self):
        lo, hi = (math.log(v) for v in self.mass_range)
        m = (self.rng.choice(self.masses, self.n) if self.masses else np.exp(self.rng.uniform(lo, hi, self.n)))
        self._ctx = [(int(self.rng.integers(len(self.sc))), float(mi), int(self.rng.integers(1 << 30))) for mi in m]
        return np.stack([obs(c[1]) for c in self._ctx])

    def step(self, actions):
        jobs = [job(self.sc[i], m, scale_opts(self.mode, a), sd) for (i, m, sd), a in zip(self._ctx, actions)]
        res = E.run_batch(jobs, self.workers)
        r = np.array([reward(x) for x in res], np.float32)
        info = [dict(scene=c[0], mass=c[1], **{k: v for k, v in x.items() if k != "rec"}) for c, x in zip(self._ctx, res)]
        return self.reset(), r, np.ones(self.n, bool), info


GATE_ARMS = [("per_part", dict(scale_fixed=0.0))] + \
    [(f"s{v:g}", dict(scale_fixed=v)) for v in (0.005, 0.043, 0.13, 0.4, 1.49)] + \
    [(f"two{v:g}", dict(scale_fixed=0.0, scale_eta=v)) for v in (0.13, 0.4, 1.49)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["smoke", "gate", "table"])
    ap.add_argument("--out")
    ap.add_argument("--dir")
    ap.add_argument("--scenes", type=int, default=24)
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    if a.cmd == "smoke":
        sc = scenes(1)
        for name, c3 in GATE_ARMS[:1] + GATE_ARMS[4:5] + GATE_ARMS[7:8]:
            m = E._run_one(job(sc[0], 0.0226, c3, 0, t_lim=20.0))
            print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items() if k != "rec"}, "r", reward(m))
    elif a.cmd == "gate":
        import push_env_dist as D
        sc = scenes()
        idx = np.random.default_rng(0).permutation(len(sc))[: a.scenes]
        jobs, meta = [], []
        for mass in MASSES:
            for name, c3 in GATE_ARMS:
                for i in idx:
                    for sd in range(a.seeds):
                        jobs.append(job(sc[int(i)], mass, c3, 1000 * int(i) + sd))    # same seeds for every arm (CRN)
                        meta.append(dict(mass=mass, arm=name, scene=int(i), seed=sd))
        os.makedirs(a.out, exist_ok=True)
        D.save_jobs(jobs, os.path.join(a.out, "jobs.pkl"))
        json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"))
        print(f"{len(jobs)} episodes ({len(MASSES)} masses x {len(GATE_ARMS)} arms x {len(idx)} scenes x {a.seeds} seeds) -> {a.out}/jobs.pkl")
    else:
        import pickle
        meta = json.load(open(os.path.join(a.dir, "meta.json")))
        f = [p for p in glob.glob(os.path.join(a.dir, "out", "*merged*")) + glob.glob(os.path.join(a.dir, "out", "results*"))]
        res = pickle.load(open(f[0], "rb")) if f[0].endswith(".pkl") else json.load(open(f[0]))
        arms = [n for n, _ in GATE_ARMS]
        print("goals per push (n) [median s of successes]; reward mean\n| mass | " + " | ".join(arms) + " |\n|---|" + "---|" * len(arms))
        for mass in MASSES:
            row = []
            for n in arms:
                R = [r for m_, r in zip(meta, res) if m_["mass"] == mass and m_["arm"] == n and r.get("stop") != "error"]
                ok = [r for r in R if r["success"]]
                row.append(f"{len(ok)}/{len(R)} = {len(ok) / max(len(R), 1):.2f} [{np.median([r['t'] for r in ok]) if ok else float('nan'):.0f} s]; "
                           f"{np.mean([reward(r) for r in R]) if R else float('nan'):+.2f}")
            print(f"| {1e3 * mass:g} g | " + " | ".join(row) + " |")
        err = sum(r.get("stop") == "error" for r in res)
        print(f"errors: {err}/{len(res)}", [r.get("error") for r in res if r.get("stop") == "error"][:3])


if __name__ == "__main__":
    main()
