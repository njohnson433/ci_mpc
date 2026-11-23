#!/usr/bin/env python3
"""Held-out evaluation of a CMA-ES run (src-f1, 2026-11-23): default theta vs the final search mean vs the best
per-generation candidates, on (a) the held-out scans (1549 / 1335) and (b) all training scans, many seeds each, the SAME
scenes / jitter / plant randomization / seeds for every theta (paired), plant centred on the Isaac calibration.
Also the final mean with the sample clearances reset to robot-safe defaults (buffer 10 mm / clearance 8 mm).
Reports per theta: mean cost, success, time, neighbour contacts, and the paired cost difference to the default with a
bootstrap 95 % CI (positive = worse than default).

    eval_theta.py --run ~/ci_mpc_runs/rl/cma1 [--seeds-held 32 --seeds-train 4]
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
import cma_theta as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.expanduser("~/ci_mpc_runs/rl/cma1"))
    ap.add_argument("--seeds-held", type=int, default=32)
    ap.add_argument("--seeds-train", type=int, default=4)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--top", type=int, default=3, help="best per-generation candidates (lowest training cost) to include")
    a = ap.parse_args()
    st = json.load(open(os.path.join(a.run, "state.json")))
    args = st["args"]
    if args.get("calib"):
        best = json.load(open(args["calib"]))["best"]["cfg"]
        E.DEFAULT_RAND.update(best)
        if "f_s" in best:
            E.RAND_RANGES["f_s"] = (max(0.2, best["f_s"] - 0.4), best["f_s"] + 0.4)
    names = [p[0] for p in C.PARAMS]
    thetas = {"default": {p[0]: p[1] for p in C.PARAMS}, "final mean": st["log"][-1]["mean_theta"]}
    safe = dict(st["log"][-1]["mean_theta"], buffer_distance=0.010, sample_clearance=0.008)
    thetas["final mean, safe clearances"] = safe
    for i, rec in enumerate(sorted(st["log"], key=lambda r: r["f_best"] - r["f_default"])[:a.top]):
        thetas[f"best of gen {rec['gen']}"] = rec["best_theta"]
    held = {f"pinpush_{h}" for h in args["held_out"].split(",") if h}
    scans = sorted(glob.glob(args["scans"]))
    sets = {"held-out": [p for p in scans if any(h in p for h in held)],
            "train": [p for p in scans if not any(h in p for h in held)]}
    jobs, meta = [], []
    for sname, paths in sets.items():
        rng = np.random.default_rng(7)
        scenes = E.scenes_from_scans(paths, rng, jitter=(0.0, 0.0))
        n_seeds = a.seeds_held if sname == "held-out" else a.seeds_train
        eps = []
        for si, sc in enumerate(scenes):
            for k in range(n_seeds):
                r_ = np.random.default_rng(10_000 * si + k)
                # per-episode jitter of the scene (as training) + plant randomization, shared by all thetas
                jit = dict(sc, pins=[[p[0] + r_.normal(0, 0.002), p[1] + r_.normal(0, 0.002), p[2] + r_.normal(0, math.radians(5))]
                                     for p in sc["pins"]])
                eps.append((jit, E.sample_rand(r_), int(r_.integers(1 << 30))))
        for tn, th in thetas.items():
            tt = C.theta_of([th[n] for n in names])
            for ei, (sc, rr, sd) in enumerate(eps):
                jobs.append(dict(scene=sc, theta=tt, rand=rr, seed=sd, t_lim=args["t_lim"]))
                meta.append((sname, tn, ei))
    print(f"eval_theta: {len(thetas)} thetas, held-out {len(sets['held-out'])} scans x {a.seeds_held} seeds, train "
          f"{len(sets['train'])} scans x {a.seeds_train} seeds -> {len(jobs)} episodes", flush=True)
    res = E.run_batch(jobs, a.workers)
    out = {}
    for (sname, tn, ei), r in zip(meta, res):
        out.setdefault(sname, {}).setdefault(tn, {})[ei] = r
    report = {}
    for sname in sets:
        print(f"\n== {sname}")
        base = out[sname]["default"]
        for tn in thetas:
            R = out[sname][tn]
            ks = sorted(R)
            cost = np.array([C.ep_cost(R[k], args["t_lim"]) for k in ks])
            d = cost - np.array([C.ep_cost(base[k], args["t_lim"]) for k in ks])
            bs = np.random.default_rng(0).choice(d, (2000, len(d))).mean(axis=1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            succ = np.mean([R[k].get("success", False) for k in ks])
            ts = [R[k]["t"] for k in ks if R[k].get("success")]
            nb = np.mean([R[k].get("nb_contacts", 0) for k in ks])
            err = sum(R[k].get("stop") == "error" for k in ks)
            report.setdefault(sname, {})[tn] = dict(cost=float(cost.mean()), d=float(d.mean()), ci=(float(lo), float(hi)),
                                                    succ=float(succ), t=float(np.median(ts)) if ts else None, nb=float(nb), err=err)
            print(f"  {tn:30s} cost {cost.mean():6.1f} | vs default {d.mean():+6.1f} [{lo:+.1f}, {hi:+.1f}] | success {succ:.0%} | "
                  f"t succ median {np.median(ts) if ts else float('nan'):5.1f} s | nb contacts {nb:.1f}{' | errors ' + str(err) if err else ''}", flush=True)
    json.dump(dict(thetas=thetas, report=report), open(os.path.join(a.run, "eval.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
