#!/usr/bin/env python3
"""Run push_env episodes on many machines (src-f1, 2026-11-25): a job list (push_env.episode kwargs) is split into
interleaved shards; each shard runs on one machine's cores (push_env.run_batch) and writes its results; merge restores
the original order. Same code locally and on a cluster (Euler Slurm array: scripts/rl/euler/).

  save:   push_env_dist.save_jobs(jobs, "jobs.pkl")              (from any script that builds episode jobs)
  run:    push_env_dist.py run   --jobs jobs.pkl --shard I --nshards N --out DIR [--workers W]
  merge:  push_env_dist.py merge --jobs jobs.pkl --out DIR        -> DIR/results.pkl (list in job order; missing = None)
  status: push_env_dist.py status --jobs jobs.pkl --out DIR
  scenes: push_env_dist.py scenes --out scenes.json   (every logged robot push start, for cma_exec PUSH_SCENES)

Shard I holds jobs I, I+N, I+2N, ... (interleaved, so long and short episodes spread evenly). A shard whose result file
exists is skipped (re-submitting the array only re-runs failed / timed-out shards). Results are written atomically.
Workers default to the CPUs this process may use (Slurm's --cpus-per-task)."""
import argparse
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def save_jobs(jobs, path):
    with open(path, "wb") as fh:
        pickle.dump(list(jobs), fh, protocol=4)


def load_jobs(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def shard_path(out, i):
    return os.path.join(out, f"shard_{i:05d}.pkl")


def run_shard(jobs, shard, nshards, out, workers):
    import push_env as E
    p = shard_path(out, shard)
    if os.path.exists(p):
        print(f"shard {shard}: done already ({p})", flush=True)
        return
    idx = list(range(shard, len(jobs), nshards))
    t0 = time.time()
    res = E.run_batch([jobs[i] for i in idx], workers)
    tmp = p + f".tmp{os.getpid()}"
    with open(tmp, "wb") as fh:
        pickle.dump(dict(idx=idx, res=res, wall=time.time() - t0, workers=workers, host=os.uname().nodename), fh, protocol=4)
    os.replace(tmp, p)
    sim = sum(r.get("t", 0.0) for r in res)
    err = sum(r.get("stop") == "error" for r in res)
    print(f"shard {shard}/{nshards}: {len(idx)} eps, {time.time() - t0:.0f} s wall, {sim / max(time.time() - t0, 1e-9):.1f} "
          f"sim s / wall s on {workers} workers, errors {err}", flush=True)


def collect(jobs, out):
    res = [None] * len(jobs)
    shards = sorted(f for f in os.listdir(out) if f.startswith("shard_") and f.endswith(".pkl"))
    for f in shards:
        with open(os.path.join(out, f), "rb") as fh:
            d = pickle.load(fh)
        for i, r in zip(d["idx"], d["res"]):
            res[i] = r
    return res, len(shards)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "merge", "status", "scenes"])
    ap.add_argument("--jobs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=0, help="0 = CPUs available to this process")
    a = ap.parse_args()
    if a.cmd == "scenes":
        import glob
        import json
        import cma_exec as C
        os.environ.pop("PUSH_SCENES", None)
        runs = sorted(os.path.basename(d) for d in glob.glob(os.path.join(C.RUNS, "pinpush_*")))
        P = C.logged_pushes(runs)
        json.dump(P, open(a.out, "w"))
        print(f"{len(P)} push starts from {len(runs)} runs -> {a.out}")
        return
    jobs = load_jobs(a.jobs)
    os.makedirs(a.out, exist_ok=True)
    if a.cmd == "run":
        w = a.workers or len(os.sched_getaffinity(0))
        run_shard(jobs, a.shard, a.nshards, a.out, w)
        return
    res, ns = collect(jobs, a.out)
    miss = [i for i, r in enumerate(res) if r is None]
    err = sum(1 for r in res if r is not None and r.get("stop") == "error")
    print(f"{len(jobs)} jobs, {ns} shard files, {len(jobs) - len(miss)} results, {len(miss)} missing, {err} errors", flush=True)
    if a.cmd == "merge":
        with open(os.path.join(a.out, "results.pkl"), "wb") as fh:
            pickle.dump(res, fh, protocol=4)
        print("->", os.path.join(a.out, "results.pkl"))


if __name__ == "__main__":
    main()
