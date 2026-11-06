#!/usr/bin/env python3
"""Run the sweep in configs.py as parallel headless run.py processes.

    ~/venvs/mjc3/bin/python sweep/launch.py --out runs/sweep_box [--parallel 16]

- Parallelism is re-read from <out>/max_parallel before every job start: `echo 30 > <out>/max_parallel` raises it
  mid-sweep (lowering it lets running jobs finish).
- Finished runs (summary.json present) are skipped, so a restart resumes.
- Each run is single-threaded (OMP / BLAS threads = 1). Lockstep sim: results do not depend on machine load.
- Writes <out>/jobs.json (config metadata), <out>/launch.log; prints "FAIL <run>" on a non-zero exit.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib  # noqa: E402
# SWEEP_CONFIGS selects the config module (default configs.py; e.g. configs_combo)
_cfg = importlib.import_module(os.environ.get("SWEEP_CONFIGS", "configs"))
BASE_ARGS = _cfg.BASE_ARGS
GOALS = _cfg.GOALS
TIMEOUT = _cfg.TIMEOUT
configs = _cfg.configs
jobs = _cfg.jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "sweep_box"))
    ap.add_argument("--parallel", type=int, default=16)
    ap.add_argument("--python", default=os.path.expanduser("~/venvs/mjc3/bin/python"))
    ap.add_argument("--job-timeout", type=float, default=3600.0, help="wall seconds per run")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    mp_file = os.path.join(out, "max_parallel")
    if not os.path.exists(mp_file):
        with open(mp_file, "w") as fh:
            fh.write(f"{a.parallel}\n")
    with open(os.path.join(out, "goals.json"), "w") as fh:
        json.dump(dict(goals=[list(g) for g in GOALS], timeout=TIMEOUT), fh)
    with open(os.path.join(out, "jobs.json"), "w") as fh:
        json.dump({n: dict(meta, args=BASE_ARGS + extra) for n, meta, extra in configs()}, fh, indent=1)

    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               MUJOCO_GL="egl")
    todo = [j for j in jobs() if not os.path.exists(os.path.join(out, j[0], f"s{j[3]}", "summary.json"))]
    total = len(jobs())
    print(f"[launch] {total} runs, {total - len(todo)} already done, {len(todo)} to go -> {out}", flush=True)
    running = {}
    n_ok = n_fail = 0
    t0 = time.time()

    def max_par():
        try:
            with open(mp_file) as fh:
                return max(1, int(fh.read().strip()))
        except (OSError, ValueError):
            return a.parallel

    while todo or running:
        for key, (p, t_start, fh) in list(running.items()):
            rc = p.poll()
            if rc is None and time.time() - t_start > a.job_timeout:
                p.kill()
                rc = -9
            if rc is not None:
                fh.close()
                del running[key]
                if rc == 0:
                    n_ok += 1
                else:
                    n_fail += 1
                    print(f"FAIL {key} rc={rc} (see {key}/run.log)", flush=True)
                done = total - len(todo) - len(running)
                print(f"[launch] {time.strftime('%H:%M:%S')} done {key} rc={rc}  ({done}/{total}, ok {n_ok}, "
                      f"fail {n_fail}, running {len(running)}, {(time.time() - t0) / 60:.1f} min)", flush=True)
        while todo and len(running) < max_par():
            name, meta, extra, seed = todo.pop(0)
            rd = os.path.join(out, name, f"s{seed}")
            os.makedirs(rd, exist_ok=True)
            cmd = [a.python, os.path.join(HERE, "run.py"), *BASE_ARGS, *extra, "--seed", str(seed), "--out", rd]
            fh = open(os.path.join(rd, "run.log"), "w")
            fh.write(" ".join(cmd) + "\n")
            fh.flush()
            p = subprocess.Popen(cmd, cwd=HERE, stdout=fh, stderr=subprocess.STDOUT, env=env)
            running[f"{name}/s{seed}"] = (p, time.time(), fh)
        time.sleep(2.0)
    print(f"[launch] ALL DONE ok {n_ok} fail {n_fail} in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
