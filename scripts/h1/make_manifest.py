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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--local-scenes", type=int, default=0)
    ap.add_argument("--perm-seed", type=int, default=0)
    a = ap.parse_args()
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
