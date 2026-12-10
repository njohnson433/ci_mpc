#!/usr/bin/env python3
"""Reference runs of the CURRENT ros2_control Isaac pipeline with full logs, for the vec_env replay spike.

Same command line and environment as scripts/isaac/c3plus_batch.py builds for <config> / seed (read from it, not
changed), but through the vec_env copies: run_rec.sh -> rec_sim.py (+ step_logger.py: per-physics-step state, applied
torques, rod-pin contacts, physics settings) and push_c3plus_rec.py (+ every published MpcCommand -> cmds.npz).

    scripts/vec_env/record_ref.py --out ~/ci_mpc_runs/vec_env/ref --config PDGc3pR1844s04 --seeds 0 1 2 --scene 0
--scene picks the declutter layout (c3plus_batch.declutter_scene); --seeds the planner seeds (C3+ sampling).
--checker replaces push_c3plus_rec.py (e.g. replay_cmds.py for the Isaac-vs-Isaac floor, extra args via --checker-args).
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts", "isaac"))
import c3plus_batch as CB  # noqa: E402  (read only)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="PDGc3pR1844s04")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--scene", type=int, default=0)
    ap.add_argument("--domain-base", type=int, default=81)
    ap.add_argument("--checker", default=os.path.join(HERE, "push_c3plus_rec.py"))
    ap.add_argument("--checker-args", nargs=argparse.REMAINDER, default=None,
                    help="replace the pipeline args (e.g. for replay_cmds.py)")
    ap.add_argument("--tag", default="", help="run dir suffix")
    ap.add_argument("--env-override", default="{}", help="json: PUSH_* keys set after the config's env (layout swap for "
                    "the per-object open-loop check; replay_vec reads the same json from VEC_ENV_OVERRIDE)")
    a = ap.parse_args()
    c = a.config
    procs = []
    for k, s in enumerate(a.seeds):
        rd = os.path.join(os.path.expanduser(a.out), c, f"s{s}{a.tag}")
        os.makedirs(rd, exist_ok=True)
        xargs, xenv = CB.seed_extra(c, a.scene)      # declutter layout of --scene (seed_extra keys it by seed)
        common = CB.COMMON[2:] if xargs else CB.COMMON
        env = {**os.environ, **CB.ENV, **CB.CONFIG_ENV.get(c, {}), **xenv, **json.loads(a.env_override),
               "ROS_DOMAIN_ID": str(a.domain_base + k), "LOG": os.path.join(rd, "isaac.log"), "CHECKER": a.checker,
               "VEC_STEP_LOG": rd, "PUSH_CONTACT_LOG": os.path.join(rd, "contact_log")}
        args = ["--seed", str(s), *common, *CB.CONFIGS[c], *xargs] if a.checker_args is None else a.checker_args
        cmd = [os.path.join(HERE, "run_rec.sh"), "--out", rd, *args]
        fh = open(os.path.join(rd, "run.log"), "w")
        fh.write(" ".join(cmd) + "\n")
        fh.write("ENV " + " ".join(f"{k_}={v}" for k_, v in sorted({**CB.ENV, **CB.CONFIG_ENV.get(c, {}), **xenv, **json.loads(a.env_override)}.items()))
                 + "\n")
        fh.flush()
        procs.append((rd, subprocess.Popen(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=env)))
        print(f"[rec] started {rd} (pid {procs[-1][1].pid})", flush=True)
        time.sleep(20)
    for rd, p in procs:
        rc = p.wait()
        print(f"[rec] {rd} rc={rc} summary={os.path.exists(os.path.join(rd, 'summary.json'))} "
              f"steps={os.path.exists(os.path.join(rd, 'steps.npz'))}", flush=True)


if __name__ == "__main__":
    main()
