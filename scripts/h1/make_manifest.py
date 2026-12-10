#!/usr/bin/env python3
"""Sweep manifest (2026-12-10): a fixed, recorded split of the runs (config x seed) between executors.

    make_manifest.py OUT.json --configs C1 C2 ... --seeds S1 S2 ... --local-scenes N [--perm-seed 0]

Whole SCENES go to one executor (every config of a scene on the same machine: within-scene pairs never mix the local
GPU with Euler's). The N local scenes = the first N of a seeded permutation of the seed list; the rest -> euler.
c3plus_batch.py --manifest OUT.json --executor local|euler runs only its share; the file is copied into the result dir.
"""
import os as _os  # noqa: E402  (environment check before numpy is imported)
import sys as _sys  # noqa: E402
if __name__ == "__main__":
    _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "ci_mpc_planner"))
    from ci_mpc_planner import run_env as _run_env
    _run_env.require(_os.path.basename(__file__))
import argparse
import json

import numpy as np


# measured wall minutes per run on Euler (12-10 smokes, pin, 6 CPUs): osqp part scale 33, hpipm part scale 9-15,
# hpipm s 0.13 9-10, osqp s 0.13 8-10. Other objects / s values: not measured yet (assumed as the pin's).
WALL_MIN = dict(pO=33.0, pH=15.0, s013Q=12.0, s=12.0, e=15.0)


def h1_coarse(a):
    """the H1 coarse pass (ci_mpc_planner/h1_coarse.py): exact run list in a seeded random order (Euler array tasks
    then get configs independent of their position), executor euler; prints the count and the compute estimate."""
    import collections

    from ci_mpc_planner import h1_coarse as H1C
    R = H1C.runs()
    perm = np.random.default_rng(a.perm_seed).permutation(len(R))
    runs = [dict(config=H1C.config_name(R[i]["object"], R[i]["mass_g"], R[i]["variant"], R[i]["rep"]),
                 seed=int(R[i]["scene"]), executor="euler", **R[i]) for i in perm]
    mins = [WALL_MIN.get(r["variant"], WALL_MIN.get(r["variant"][0], 15.0)) for r in runs]
    gpu_h = sum(mins) / 60.0
    per_unit = collections.Counter((r["object"], r["mass_g"]) for r in runs)
    json.dump(dict(rule=f"H1 coarse pass, all euler, order = permutation(seed {a.perm_seed})",
                   configs=sorted({r["config"] for r in runs}), seeds=sorted({r["seed"] for r in runs}),
                   n_runs=len(runs), gpu_hours_est=gpu_h, runs=runs), open(a.out, "w"), indent=0)
    print(f"H1 coarse pass: {len(runs)} runs ({len({r['config'] for r in runs})} configs) -> {a.out}")
    for (o, g), n in per_unit.items():
        print(f"  {o}{'' if g is None else f' at {g:g} g'}: {n}")
    for conc in (30, 38):
        print(f"  ~{gpu_h:.0f} GPU-h -> ~{gpu_h / conc:.0f} h wall at {conc} concurrent runs")


def h1_ablation(a):
    """the ablation chain (ci_mpc_planner/h1_ablation.py), same rules as h1_coarse; prepared, not launched."""
    from ci_mpc_planner import h1_ablation as H1A
    R = H1A.runs()
    perm = np.random.default_rng(a.perm_seed).permutation(len(R))
    runs = [dict(config=f"ABL_{R[i]['step']}_{R[i]['scale']}", seed=int(R[i]["scene"]), executor="euler", **R[i])
            for i in perm]
    mins = [WALL_MIN["pH"] if r["scale"] == "p" else WALL_MIN["s"] for r in runs]   # hpipm timings (pin, PDS2)
    gpu_h = sum(mins) / 60.0
    json.dump(dict(rule=f"H1 ablation chain, all euler, order = permutation(seed {a.perm_seed})",
                   best_s_placeholder=H1A.BEST_S_IS_PLACEHOLDER, best_s=H1A.BEST_S,
                   configs=sorted({r["config"] for r in runs}), seeds=sorted({r["seed"] for r in runs}),
                   n_runs=len(runs), gpu_hours_est=gpu_h, runs=runs), open(a.out, "w"), indent=0)
    print(f"H1 ablation chain: {len(runs)} runs ({len({r['config'] for r in runs})} configs; {len(H1A.STEPS)} steps x "
          f"{len(H1A.scales())} scales x {len(H1A.scenes())} scenes x {H1A.N_REPS} rep) -> {a.out}"
          + ("  [best s = PLACEHOLDER]" if H1A.BEST_S_IS_PLACEHOLDER else ""))
    for conc in (30, 38):
        print(f"  ~{gpu_h:.0f} GPU-h -> ~{gpu_h / conc:.0f} h wall at {conc} concurrent runs (single-env Euler)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--h1-coarse", action="store_true", help="the H1 coarse pass from ci_mpc_planner/h1_coarse.py")
    ap.add_argument("--h1-ablation", action="store_true", help="the ablation chain from ci_mpc_planner/h1_ablation.py")
    ap.add_argument("--configs", nargs="+")
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--local-scenes", type=int, default=0)
    ap.add_argument("--perm-seed", type=int, default=0)
    a = ap.parse_args()
    if a.h1_coarse:
        return h1_coarse(a)
    if a.h1_ablation:
        return h1_ablation(a)
    assert a.configs and a.seeds, "--configs and --seeds (or --h1-coarse)"
    perm = list(np.random.default_rng(a.perm_seed).permutation(a.seeds))
    local = set(int(s) for s in perm[:a.local_scenes])
    runs = [dict(config=c, seed=int(s), executor="local" if int(s) in local else "euler")
            for s in a.seeds for c in a.configs]
    json.dump(dict(rule=f"whole scenes; local = first {a.local_scenes} of permutation(seed {a.perm_seed}) of the seeds",
                   configs=a.configs, seeds=a.seeds, local_seeds=sorted(local), runs=runs), open(a.out, "w"), indent=0)
    print(f"{len(runs)} runs: local {sum(r['executor'] == 'local' for r in runs)}, "
          f"euler {sum(r['executor'] == 'euler' for r in runs)} -> {a.out}")


if __name__ == "__main__":
    main()
