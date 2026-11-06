"""Combination sweep of the robust one-at-a-time winners on the box (2026-11-06).

    SWEEP_CONFIGS=configs_combo ~/venvs/mjc3/bin/python sweep/launch.py --out runs/combo_box --parallel 28
    SWEEP_CONFIGS=configs_combo ~/venvs/mjc3/bin/python sweep/analyze.py --out runs/combo_box

Why: in runs/sweep_box{,_reset,_far} every winner reached 9/9 at 1 cm, so that benchmark is saturated and seed
noise (~±2 of 9 goals) can't rank them. Changes against configs.py:
- stricter success: 5 mm / 0.05 rad (analyze.py still reports the old 1 cm / 0.1 rad metric as succ_1cm / t_1cm);
- 10 random far goals (18-27 cm from the start, any yaw, fixed rng) x 5 seeds = 50 goals per config;
- configurations: baseline, each winner alone, every pair, and two 4-way stacks.

Hypothesis tested: admm_iter 1, rho_scale 1, g_ratio 20, w_G x0.1 and g_scale 0.01 all weaken the ADMM pull
toward lambda = 0 (zero contact force) and so fix the same near-goal stall. If so, pairs don't add up.
w_G x0.1 and g_scale 0.01 both scale the pose-phase G, so they are never combined. N 14 (518 ms/loop, not real
time) appears alone only.
"""
import itertools

import numpy as np

START = (0.50, 0.0)


def _goals(n=10, seed=2026, dmin=0.18, dmax=0.27):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        g = np.array([rng.uniform(0.40, 0.62), rng.uniform(-0.25, 0.25)])
        if dmin <= np.linalg.norm(g - START) <= dmax:
            out.append((round(float(g[0]), 4), round(float(g[1]), 4), float(rng.uniform(-np.pi, np.pi))))
    return out


GOALS = _goals()
SEEDS = (0, 1, 2, 3, 4)
TIMEOUT = 60.0
TRAJ_DT = 0.05

BASE_ARGS = ["--preset", "box", "--g-scale", "0.1", "--timeout", str(TIMEOUT), "--traj-dt", str(TRAJ_DT),
             "--quiet", "--set", "cp.pos_tol=0.005", "--set", "cp.ang_tol=0.05", "--reset-per-goal",
             "--goal-seq", *[f"{v:.6f}" for g in GOALS for v in g]]

# key -> (label, [--set overrides])
LEVERS = {
    "A": ("admm_iter 1", ["c3.admm_iter=1"]),
    "R": ("rho_scale 1", ["c3.rho_scale=1.0"]),
    "Q": ("g_ratio 20", ["cp.g_ratio=20.0"]),
    "W": ("w_G x0.1 (pose)", ["cp.w_G=0.02"]),
    "S": ("g_scale 0.01", ["cp.g_scale=0.01"]),
}
EXCLUSIVE = {frozenset("WS")}


def _combos():
    keys = list(LEVERS)
    out = [(k,) for k in keys]
    out += [p for p in itertools.combinations(keys, 2) if frozenset(p) not in EXCLUSIVE]
    out += [tuple("ARQW"), tuple("ARQS")]
    return out


def configs():
    """[(cfg_name, meta, extra_args)] with the baseline first."""
    out = [("baseline", dict(group="baseline", param="baseline", level="base", value="-"), [])]
    for c in _combos():
        sets = [s for k in c for s in LEVERS[k][1]]
        group = {1: "single", 2: "pair"}.get(len(c), "stack")
        out.append(("+".join(c), dict(group=group, param="+".join(c), level="high",
                                      value=" + ".join(LEVERS[k][0] for k in c), base="-", sets=sets),
                    [a for s in sets for a in ("--set", s)]))
    out.append(("N14", dict(group="single", param="N14", level="high", value="N 14", base="7",
                            sets=["c3.N=14"]), ["--set", "c3.N=14"]))
    return out


def jobs():
    """Seed-major so every configuration gets one seed early; N14 (slow) first within a seed to shorten the tail."""
    cf = configs()
    cf = [c for c in cf if c[0] == "N14"] + [c for c in cf if c[0] != "N14"]
    return [(name, meta, extra, s) for s in SEEDS for name, meta, extra in cf]


if __name__ == "__main__":
    cf = configs()
    print(f"{len(cf)} configurations x {len(SEEDS)} seeds = {len(cf) * len(SEEDS)} runs, {len(GOALS)} goals each")
    for g in GOALS:
        print(f"  goal ({g[0]:.3f}, {g[1]:+.3f}, {np.degrees(g[2]):+6.1f} deg)  "
              f"d {np.hypot(g[0] - START[0], g[1] - START[1]) * 100:.1f} cm")
    for name, meta, extra in cf:
        print(f"  {name:10s} {meta['group']:8s} {meta['value']:40s} {' '.join(extra)}")
