#!/usr/bin/env python3
"""Robust C3+ hyperparameter tuning for the pin push on a cheap randomised sim (src-e2, 2026-11-17).

Episode = one pin push (as the declutter loop issues them): random pin pose in the push region, goal 2-6 cm away in a
random direction, goal yaw = start +-30 deg. Closed loop, no ROS:
  - controller: SamplingC3 (pin object, the real runner's V6 settings as the base), replans every 70 ms (lockstep);
  - pusher: impedance point mass (K, D randomised = arm lag) following the plan, set-point rate-limited (max speed);
  - plant: quasi-static pin (scripts/real/pin_qs_plant.QSPin, fitted to the real pinpush logs), randomised around the fit;
  - perception: tracker at rate f with latency L and noise (pos / yaw), all randomised; the planner also gets a tool-tip
    calibration error (constant pusher offset the planner does not know).
Score per episode = sim time to reach (pos_tol 5 mm, ang_tol 0.2 rad), or T_MAX + 2 * err_mm + 0.5 * yaw_err_deg if not
reached. A config's score = mean of its WORST 25 % episodes (CVaR 0.25, + 0.2 * mean as tie-break) - robust, not average-case. Common random numbers: every config of a
generation sees the same episodes.

Search: CMA-ES (own minimal implementation) over log/linear-scaled parameters (PARAMS), popsize LAMBDA, EPS episodes per
config, process pool of --workers. Resumable: every evaluated config appends to <out>/evals.jsonl.

    pin_tune.py --out ~/ci_mpc_runs/pin_tune --workers 12 --gens 30
    pin_tune.py --out ... --eval-only "V6"        # just score the base config (sanity / baseline)
    pin_tune.py --report ~/ci_mpc_runs/pin_tune
"""
import argparse
import json
import math
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(ROOT, "ci_mpc_planner"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "real"))

# ---------------------------------------------------------------------------------------------------- search space
# name: (base = real runner V6, lo, hi, scale) ; cp.* = ControllerParams field, run.* = harness / runner setting
PARAMS = {
    "cp.w_Q": (8000.0, 1000.0, 40000.0, "log"),
    "cp.w_Q_pos": (5000.0, 1000.0, 40000.0, "log"),
    "cp.progress_loops": (48, 8, 96, "log"),
    "cp.buffer_distance": (0.015, 0.006, 0.035, "lin"),
    "cp.sample_clearance": (0.012, 0.005, 0.027, "lin"),
    "cp.repos_height": (0.04, 0.02, 0.08, "lin"),
    "cp.c3_to_repos_frac_pos": (0.7, 0.3, 0.95, "lin"),
    "cp.z_push": (0.008, 0.005, 0.010, "lin"),
    "run.max_speed": (0.10, 0.04, 0.20, "log"),
}
INT_PARAMS = {"cp.progress_loops"}
# --space decl (2026-11-19): around Isaac's winner PDGc8 (admm 8 + declutter cost, N 12, loops 32). From the admm-3 / -8
# runs: z_push no effect (dropped), max_speed time-only (fixed 0.10, robot-safe), w_Q unused (position-only cost);
# buffer_distance hit its 35 mm bound and c3_to_repos_frac_pos its 0.3 bound -> widened.
DECL_PARAMS = {
    "cp.w_Q_pos": (5000.0, 1000.0, 40000.0, "log"),
    "cp.progress_loops": (32, 6, 96, "log"),
    "cp.buffer_distance": (0.015, 0.006, 0.050, "lin"),
    "cp.sample_clearance": (0.012, 0.005, 0.027, "lin"),
    "cp.repos_height": (0.04, 0.02, 0.08, "lin"),
    "cp.c3_to_repos_frac_pos": (0.7, 0.15, 0.95, "lin"),
}
FIXED = {}   # merged into every evaluated config (--space decl: c3.admm 8, decl 1)
BASE_CP = dict(n_samples_c3=4, g_scale=0.1, radius_lim=(0.28, 0.78), pos_tol=0.005, ang_tol=0.2, repos_speed=0.1,
               yaw_symmetry=2 * math.pi)

# ---------------------------------------------------------------------------------------------------- randomisation
# plant ranges: centred on the pin_qs_plant fit (FIT, updated after the fit), +- the spread
# pin_qs_plant fit on pinpush_1620/1643/1646 (2026-11-17): NOT identifiable - best grid point 2.92 mm vs pin-does-not-move
# 3.21 mm per 1 s window; while the pin moves, the logged pusher sits a median 1.5-3 mm OUTSIDE the logged pin footprint
# (p20 -1.4 mm inside): the pusher-vs-pin geometry error (tool calib + tracker offset + latency) is ~ +-3 mm and swamps
# the contact parameters. So: plant parameters wide (whole plausible range), relative geometry error +-3 mm.
FIT = dict(c_scale=1.0, mu_push=0.2, r_extra=0.0)
RAND = dict(c_scale=(0.5, 3.0), mu_push=(-0.2, 0.4), r_extra=(-0.001, 0.001), track_pos=(0.0003, 0.0015),
            track_yaw_deg=(0.5, 2.5), track_rate=(6.0, 12.0), track_lat=(0.03, 0.15), tool_xy=0.002, tool_z=0.001,
            K=(150.0, 400.0))
T_MAX = 60.0
REGION = ((0.38, 0.62), (-0.18, 0.18))


ADMM = [3]   # C3 ADMM iterations (--admm); 3 left ground complementarity unconverged (PROGRESS 11-18 15:40)


def scenario(seed):
    r = np.random.default_rng(seed)
    p0 = np.array([r.uniform(*REGION[0]), r.uniform(*REGION[1]), r.uniform(-math.pi, math.pi)])
    th, d = r.uniform(0, 2 * math.pi), r.uniform(0.02, 0.06)
    goal = np.array([p0[0] + d * math.cos(th), p0[1] + d * math.sin(th), p0[2] + math.radians(r.uniform(-30, 30))])
    u = lambda k: r.uniform(*RAND[k])  # noqa: E731
    env = dict(c_scale=FIT["c_scale"] * u("c_scale"), mu_push=max(0.0, FIT["mu_push"] + u("mu_push")),
               r_extra=FIT["r_extra"] + u("r_extra"), track_pos=u("track_pos"),
               track_yaw=math.radians(u("track_yaw_deg")), track_rate=u("track_rate"), track_lat=u("track_lat"),
               tool_off=np.r_[np.clip(r.normal(0, RAND["tool_xy"], 2), -0.003, 0.003),
                              r.uniform(-RAND["tool_z"], RAND["tool_z"])], K=u("K"), seed=int(seed))
    # pusher start: above the pin, 8 cm back towards the robot (as after the clear pose / look move)
    start = np.array([p0[0] - 0.08, p0[1], 0.04])
    return p0, goal, start, env


def episode(cfg, seed):
    """cfg: {param: value}; returns dict(score, reached, t, err_mm, yaw_err_deg)."""
    from ci_mpc_planner.c3plus.c3plus import C3Options
    from ci_mpc_planner.c3plus.controller import ControllerParams, SamplingC3
    from ci_mpc_planner.c3plus.lcs import IPE, IPO, IQ, IVE, NX, ObjectGeometry, PlannerParams, quat_yaw
    from ci_mpc_planner.c3plus.objects import make_object
    from pin_qs_plant import QSPin
    sys.path.insert(0, os.path.join(ROOT, "mujoco_push", "diag"))
    from multi_lcs_test import interp

    p0, goal, start, env = scenario(seed)
    rng = np.random.default_rng(seed + 7919)
    cp = dict(BASE_CP)
    # per-config planner variant (the Isaac ladder's rungs): c3.admm, decl = declutter cost (DECLUTTER_CP + N 12)
    admm = int(cfg.get("c3.admm", ADMM[0]))
    decl = bool(cfg.get("decl", 0))
    if decl:
        sys.path.insert(0, os.path.join(ROOT, "scripts", "isaac"))
        from push_c3plus import DECLUTTER_CP, DECLUTTER_N
        cp.update(DECLUTTER_CP)
    N = int(cfg.get("c3.N", DECLUTTER_N if decl else 7))
    for k, v in cfg.items():
        if k.startswith("cp."):
            cp[k[3:]] = int(round(v)) if k in INT_PARAMS else float(v)
    cp["seed"] = int(seed)
    vmax = float(cfg.get("run.max_speed", 0.10))
    mass, r_tool = 0.0226, 0.0031
    pp = PlannerParams(m_obj=mass, inertia=None, mu_ee=0.2, mu_ground=0.46, ee_radius=r_tool)
    geom = ObjectGeometry(make_object("pin", mass), 3)
    ctrl = SamplingC3(geom, pp, C3Options(N=N, admm_iter=admm, rho_scale=1.73), ControllerParams(**cp))
    ctrl.reset_goal(goal[:2], goal[2])
    plant = QSPin(r=r_tool + env["r_extra"], c_scale=env["c_scale"], mu_push=env["mu_push"])
    h = geom.h

    pin = p0.copy()
    pe, ve = start.copy(), np.zeros(3)            # true pusher centre
    sp = start.copy()                             # rate-limited set point
    K = env["K"]
    D = 2 * math.sqrt(K * pp.m_ee)
    dt, t, next_plan, cmd = 0.01, 0.0, 0.0, None
    hist = []                                     # (t, noisy pin pose) tracker samples
    next_track = 0.0
    trk = None
    reached = False
    while t < T_MAX:
        if t >= next_track:
            hist.append((t, pin + np.r_[rng.normal(0, env["track_pos"], 2), rng.normal(0, env["track_yaw"])]))
            next_track = t + 1.0 / env["track_rate"]
        avail = [s for s in hist if s[0] <= t - env["track_lat"]]
        if avail:
            trk = avail[-1][1]
        if t >= next_plan and trk is not None:
            x = np.zeros(NX)
            x[IPE] = pe - env["tool_off"]          # planner's belief: calibration error unknown to it
            x[IVE] = ve
            x[IQ] = quat_yaw(trk[2])
            x[IPO] = [trk[0], trk[1], h]
            if ctrl.at_goal(x):
                # confirm on the true pose (the real runner also judges on the track; truth reported separately)
                reached = True
                break
            cmd = ctrl.step(x, t)
            next_plan = t + 0.07
        if cmd is not None:
            pd, ff = interp(cmd, t)
            pd = pd + env["tool_off"]              # the command lands where the real tool is
            step = pd - sp
            n = float(np.linalg.norm(step[:2]))
            if n > vmax * dt:
                step[:2] *= vmax * dt / n
            step[2] = float(np.clip(step[2], -0.05 * dt, 0.05 * dt))
            sp = sp + step
            a_ = K * (sp - pe) - D * ve
            ve = ve + a_ * dt
            pe = pe + ve * dt
            pe[2] = max(pe[2], r_tool + 0.0005)    # table
        plant.step(pin, pe, 0.0)
        t += dt
    err = float(np.linalg.norm(pin[:2] - goal[:2]))
    yerr = abs((pin[2] - goal[2] + math.pi) % (2 * math.pi) - math.pi)
    # failures are graded by how far they got (a flat 1.5 * T_MAX saturated the CVaR: gen 0 of the first run had every
    # config's worst 20 % = all timeouts -> no signal for CMA)
    # declutter cost = position-only goal (yaw is not part of the task): no yaw penalty
    score = t if reached else T_MAX + 2.0 * err * 1e3 + (0.0 if decl else 0.5 * math.degrees(yerr))
    d0 = float(np.linalg.norm(goal[:2] - p0[:2]))
    # progress = share of the commanded distance covered (declutter needs the pin moved away, not an exact pose; the
    # Isaac ladder's PDGc8 decluttered 17/22 scenes with only 12/70 pushes "reached")
    return dict(score=score, reached=reached, t=t, err_mm=err * 1e3, yaw_err_deg=math.degrees(yerr), seed=int(seed),
                progress=float(1.0 - err / max(d0, 1e-6)), moved_mm=float(np.linalg.norm(pin[:2] - p0[:2]) * 1e3))


# ---------------------------------------------------------------------------------------------------- CMA-ES
def to_z(cfg):
    z = []
    for k, (b, lo, hi, sc) in PARAMS.items():
        v = cfg.get(k, b)
        z.append((math.log(v / lo) / math.log(hi / lo)) if sc == "log" else (v - lo) / (hi - lo))
    return np.array(z)


def from_z(z):
    out = {}
    for zi, (k, (b, lo, hi, sc)) in zip(np.clip(z, 0, 1), PARAMS.items()):
        v = lo * (hi / lo) ** zi if sc == "log" else lo + zi * (hi - lo)
        out[k] = int(round(v)) if k in INT_PARAMS else float(v)
    return out


class CMA:
    """Minimal (mu/mu_w, lambda)-CMA-ES (Hansen's tutorial), box [0,1]^n by clipping + quadratic boundary penalty."""

    def __init__(self, x0, sigma, lam):
        n = len(x0)
        self.n, self.lam, self.m, self.sigma = n, lam, np.array(x0, float), sigma
        self.mu = lam // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1 / np.sum(self.w ** 2)
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.ds = 1 + 2 * max(0, math.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.pc, self.ps, self.C = np.zeros(n), np.zeros(n), np.eye(n)
        self.chin = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.gen = 0

    def ask(self, rng):
        evals, B = np.linalg.eigh(self.C)
        self.B, self.Dg = B, np.sqrt(np.maximum(evals, 1e-20))
        self.Z = rng.standard_normal((self.lam, self.n))
        self.Y = self.Z * self.Dg @ self.B.T
        return self.m + self.sigma * self.Y

    def tell(self, X, f):
        idx = np.argsort(f)[: self.mu]
        y = self.Y[idx]
        yw = self.w @ y
        self.m = self.m + self.sigma * yw
        Cinvh = self.B @ np.diag(1 / self.Dg) @ self.B.T
        self.ps = (1 - self.cs) * self.ps + math.sqrt(self.cs * (2 - self.cs) * self.mueff) * Cinvh @ yw
        hs = np.linalg.norm(self.ps) / math.sqrt(1 - (1 - self.cs) ** (2 * (self.gen + 1))) < (1.4 + 2 / (self.n + 1)) * self.chin
        self.pc = (1 - self.cc) * self.pc + hs * math.sqrt(self.cc * (2 - self.cc) * self.mueff) * yw
        self.C = ((1 - self.c1 - self.cmu) * self.C + self.c1 * (np.outer(self.pc, self.pc) +
                  (1 - hs) * self.cc * (2 - self.cc) * self.C) + self.cmu * (y.T * self.w) @ y)
        self.sigma *= math.exp((self.cs / self.ds) * (np.linalg.norm(self.ps) / self.chin - 1))
        self.gen += 1


def cvar(scores, q=0.25):
    s = np.sort(scores)[::-1]
    return float(np.mean(s[: max(1, int(math.ceil(q * len(s))))]))


def _job(args):
    cfg, seed = args
    cfg = {**FIXED, **cfg}
    t0 = time.time()
    try:
        r = episode(cfg, seed)
    except Exception as e:  # a crashing config is a bad config, not a crashed sweep
        r = dict(score=T_MAX + 200.0, reached=False, t=T_MAX, err_mm=float("nan"), yaw_err_deg=float("nan"), seed=int(seed),
                 error=repr(e)[:200])
    r["wall"] = time.time() - t0
    return r


def evaluate(pool, cfgs, seeds):
    jobs = [(c, s) for c in cfgs for s in seeds]
    res = pool.map(_job, jobs, chunksize=1)
    out = []
    for i, c in enumerate(cfgs):
        rs = res[i * len(seeds):(i + 1) * len(seeds)]
        sc = np.array([r["score"] for r in rs])
        out.append(dict(cfg=c, cvar=cvar(sc), mean=float(sc.mean()), reached=int(sum(r["reached"] for r in rs)),
                        n=len(rs), t_med=float(np.median([r["t"] for r in rs if r["reached"]] or [np.nan])),
                        wall=float(sum(r["wall"] for r in rs)), episodes=rs))
    return out


def report(out):
    E = [json.loads(l) for l in open(os.path.join(out, "evals.jsonl"))]
    print(f"{len(E)} configs evaluated")
    for tag in ("base", "heldout"):
        for e in [e for e in E if e.get("tag") == tag]:
            print(f"{tag:8s} cvar {e['cvar']:6.1f} mean {e['mean']:6.1f} reached {e['reached']}/{e['n']} t_med "
                  f"{e['t_med']:5.1f}  {e.get('name', '')}")
    G = [e for e in E if e.get("tag") == "cma"]
    gens = sorted({e["gen"] for e in G})
    for g in gens:
        eg = [e for e in G if e["gen"] == g]
        b = min(eg, key=lambda e: e["cvar"])
        print(f"gen {g:3d}: best cvar {b['cvar']:6.1f} (reached {b['reached']}/{b['n']}), median cvar "
              f"{np.median([e['cvar'] for e in eg]):6.1f}")
    if G:
        b = min(G, key=lambda e: e["cvar"])
        print("best config:", json.dumps(b["cfg"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.expanduser("~/ci_mpc_runs/pin_tune"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--gens", type=int, default=30)
    ap.add_argument("--lam", type=int, default=12)
    ap.add_argument("--eps", type=int, default=24, help="tuning episodes per config (fresh each generation)")
    ap.add_argument("--heldout", type=int, default=96, help="held-out episodes for base vs best at the end")
    ap.add_argument("--sigma", type=float, default=0.2)
    ap.add_argument("--fit", default="", help="pin_qs_plant fit json (centres the plant randomisation)")
    ap.add_argument("--eval-only", default="", help="score only the base config on --eps episodes")
    ap.add_argument("--report", default="")
    ap.add_argument("--space", default="v6", choices=["v6", "decl"], help="search space (decl = around PDGc8)")
    ap.add_argument("--admm", type=int, default=3, help="C3 admm_iter of the planner (real runs use 8 since 11-18)")
    ap.add_argument("--eval-cfgs", default="", help='json {name: cfg} scored on the held-out seeds (--heldout), no tuning')
    a = ap.parse_args()
    ADMM[0] = a.admm
    if a.space == "decl":
        PARAMS.clear()
        PARAMS.update(DECL_PARAMS)
        # the dropped knobs must stay at the V6 / ladder-PDGc8 values: without cp.z_push the ControllerParams default
        # 0.031 m (box height) puts the pusher 18 mm above the 10 mm pin and nothing is ever touched (11-19 run, 0 mm moved)
        FIXED.update({"c3.admm": 8, "decl": 1, "cp.z_push": 0.008, "cp.w_Q": 8000.0, "run.max_speed": 0.10})
    if a.report:
        return report(a.report)
    if a.fit:
        b = json.load(open(a.fit))["best"]
        FIT.update(c_scale=b["c_scale"], mu_push=b["mu"], r_extra=b["r_extra"])
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "evals.jsonl"), "a")
    import multiprocessing as mp
    pool = mp.get_context("fork").Pool(a.workers)
    base = {k: v[0] for k, v in PARAMS.items()}
    HELD = list(range(10 ** 6, 10 ** 6 + a.heldout))      # held-out seeds: never used in tuning
    if a.eval_cfgs:
        C = json.load(open(a.eval_cfgs))
        C = {n: base | c for n, c in C.items()}
        R = evaluate(pool, list(C.values()), HELD)
        for (name, c), r in zip(C.items(), R):
            r.update(tag="evalcfg", name=name, admm=a.admm)
            log.write(json.dumps(r) + "\n")
            print(f"admm {a.admm} {name:12s}: cvar {r['cvar']:.1f} mean {r['mean']:.1f} reached {r['reached']}/{r['n']} "
                  f"t_med {r['t_med']:.1f}", flush=True)
        log.flush()
        return
    if a.eval_only:
        r = evaluate(pool, [base], list(range(a.eps)))[0]
        r.update(tag="base", name="V6", fit=dict(FIT))
        log.write(json.dumps(r) + "\n")
        log.flush()
        print(f"V6: cvar {r['cvar']:.1f} mean {r['mean']:.1f} reached {r['reached']}/{r['n']} t_med {r['t_med']:.1f} "
              f"wall {r['wall']:.0f} s total")
        return
    es = CMA(to_z(base), a.sigma, a.lam)
    rng = np.random.default_rng(0)
    for g in range(a.gens):
        Z = es.ask(rng)
        cfgs = [from_z(z) for z in Z]
        seeds = list(range(g * 1000, g * 1000 + a.eps))     # fresh episodes per generation, shared by all configs
        t0 = time.time()
        R = evaluate(pool, cfgs + [base], seeds)
        f = []
        for z, r in zip(Z, R[:-1]):
            pen = 50.0 * float(np.sum((z - np.clip(z, 0, 1)) ** 2))
            f.append(r["cvar"] + 0.2 * r["mean"] + pen)
            r.update(tag="cma", gen=g)
            log.write(json.dumps({k: v for k, v in r.items() if k != "episodes"} | {"episodes": r["episodes"]}) + "\n")
        R[-1].update(tag="base_gen", gen=g)
        log.write(json.dumps(R[-1]) + "\n")
        log.flush()
        if all(e.get("moved_mm", 1.0) == 0.0 for r in R for e in r["episodes"]):
            raise RuntimeError(f"gen {g}: the pin never moved in any episode - planner/plant setup broken (z_push?)")
        es.tell(Z, np.array(f))
        b = int(np.argmin(f))
        print(f"gen {g:3d}: best cvar {R[b]['cvar']:6.1f} reached {R[b]['reached']}/{a.eps} | base cvar "
              f"{R[-1]['cvar']:6.1f} reached {R[-1]['reached']}/{a.eps} | sigma {es.sigma:.3f} | {time.time() - t0:.0f} s",
              flush=True)
    # held-out: base vs the mean of the final distribution vs the best single evaluated config
    E = [json.loads(l) for l in open(os.path.join(a.out, "evals.jsonl"))]
    best = min((e for e in E if e.get("tag") == "cma"), key=lambda e: e["cvar"])["cfg"]
    cands = {("PDGc8" if FIXED else "V6"): base, "cma_mean": from_z(es.m), "cma_best": best}
    R = evaluate(pool, list(cands.values()), HELD)
    for (name, c), r in zip(cands.items(), R):
        r.update(tag="heldout", name=name)
        log.write(json.dumps(r) + "\n")
        print(f"HELD-OUT {name:9s}: cvar {r['cvar']:.1f} mean {r['mean']:.1f} reached {r['reached']}/{r['n']} t_med "
              f"{r['t_med']:.1f}  {json.dumps(c)}", flush=True)
    log.flush()


if __name__ == "__main__":
    main()
