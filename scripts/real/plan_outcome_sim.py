#!/usr/bin/env python3
"""Declutter planner A/B against ROBOT push outcomes (2026-11-24, DECLUTTER_REALISTIC): the real pin_plan.py loop
(plan, keep / replan after every push, as declutter_loop.sh) on the robot's first scans (pinpush_*/scan_1), where each
push's outcome is drawn from the 130 logged robot pushes (push_outcome_fit.py): the pin moves along its line to the
first-graspable point PLUS a bootstrapped robot residual (along-line fraction, sideways mm), then pin-pin overlaps are
resolved (declutter_e2e.shove_pins). Perception is perfect (the planner sees the true poses), so the A/B isolates the
planner's outcome model. Metrics per run: pushes to all-graspable (cap), replans, final graspable, all-graspable.

  plan_outcome_sim.py [--modes base realistic] [--seeds 2] [--cap 12] [--workers 8]
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "sim"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
from ci_mpc_planner import declutter as DC  # noqa: E402
import push_outcome_fit as POF  # noqa: E402

MODES = {"base": {}, "lookahead": {"DECLUTTER_LOOKAHEAD": "1"}, "realistic": {"DECLUTTER_REALISTIC": "1"},
         "commit": {"DECLUTTER_COMMIT": "1"}, "realistic_commit": {"DECLUTTER_REALISTIC": "1", "DECLUTTER_COMMIT": "1"}}


def run(job):
    from declutter_e2e import shove_pins
    scene, mode, seed, cap, resid, d = job
    rng = np.random.default_rng(seed * 7919 + zlib.crc32(scene.encode()) % 1000)   # not hash(): per-process salt broke pairing
    g = DC.Gripper(margin=0.012)
    W = [np.asarray(p["pose"], float) for p in json.load(open(scene))["pins"]]
    env = dict(os.environ, OMP_NUM_THREADS="1", **{"DECLUTTER_PLAN_WORKERS": os.environ.get("DECLUTTER_PLAN_WORKERS", "1")}, **MODES[mode])
    prev, pins_prev, out = None, None, dict(scene=scene, mode=mode, seed=seed, pushes=0, replans=0, plan_s=0.0)
    for k in range(cap + 1):
        pf = os.path.join(d, f"pins_{k}.json")
        json.dump(dict(pins=[dict(pose=w.tolist()) for w in W], **({"from_pins": pins_prev} if pins_prev else {})),
                  open(pf, "w"))
        of = os.path.join(d, f"plan_{k}.json")
        cmd = [sys.executable, os.path.join(HERE, "pin_plan.py"), "--pins", pf, "--out", of]
        if prev:
            cmd += ["--prev", prev, "--done"]
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            out["error"] = r.stderr[-300:]
            break
        pl = json.load(open(of))
        out["plan_s"] += pl.get("plan_s", 0.0)
        out.setdefault("trace", []).append(dict(k=k, graspable=int(sum(DC.graspable(W, g))), why=pl.get("replanned"),
                                                steps=[s_["id"] for s_ in pl["steps"]], final_left=pl.get("final_left")))
        if "replanned" in pl.get("replanned", "") and k > 0:
            out["replans"] += 1
        if all(DC.graspable(W, g)) or not pl["steps"] or k == cap:
            break
        st = pl["steps"][0]
        i, t = int(st["pin"]), np.asarray(st["target"], float)
        p0 = W[i].copy()
        # the runner: loosen steps and blocker steps (pin already graspable) run to the target; free steps stop at the
        # first graspable state
        if st.get("kind") == "loosen" or DC.is_graspable(i, W, g):
            fp = 1.0
        else:
            _, fp = POF.first_graspable(W, i, t, g)
        ra, rs = resid[rng.integers(len(resid))]
        f = float(np.clip(fp + ra, 0.0, 1.3))
        u = t[:2] - p0[:2]
        L = float(np.linalg.norm(u))
        u = u / max(L, 1e-9)
        dyaw = (t[2] - p0[2] + np.pi) % (2 * np.pi) - np.pi
        W[i] = np.r_[p0[:2] + f * L * u + 1e-3 * rs * np.array([-u[1], u[0]]), p0[2] + min(f, 1.0) * dyaw]
        shove_pins(W, pusher=i)
        out["pushes"] += 1
        prev, pins_prev = of, pf
    out["graspable"] = int(sum(DC.graspable(W, g)))
    out["n_pins"] = len(W)
    out["all"] = out["graspable"] == len(W)
    return out


def _run(job):
    with tempfile.TemporaryDirectory() as d:
        try:
            return run(job[:5] + (d,))
        except Exception as e:  # noqa: BLE001
            return dict(scene=job[0], mode=job[1], seed=job[2], error=repr(e))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modes", nargs="*", default=["base", "realistic"])
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--cap", type=int, default=12)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--outcomes", default=os.path.expanduser("~/ci_mpc_runs/real/push_outcomes.json"))
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    R = json.load(open(a.outcomes))
    resid = [(r["along"] - r["pred_along"], r["side_mm"]) for r in R]
    scenes = sorted(s for s in glob.glob(os.path.expanduser("~/ci_mpc_runs/real/mpc_free/pinpush_*/scan_1/pinsee/pins.json")))
    scenes = [s for s in scenes if len(json.load(open(s))["pins"]) >= 4]
    jobs = [(s, m, sd, a.cap, resid) for s in scenes for sd in range(a.seeds) for m in a.modes]
    print(f"plan_outcome_sim: {len(scenes)} robot scans x {a.seeds} seeds x {len(a.modes)} planners = {len(jobs)} runs "
          f"({len(resid)} robot outcomes)", flush=True)
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(_run, jobs, chunksize=1)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    for m in a.modes:
        X = [r for r in res if r["mode"] == m and "error" not in r]
        e = sum(1 for r in res if r["mode"] == m and "error" in r)
        print(f"{m:10s} all graspable {np.mean([r['all'] for r in X]):.0%} | graspable {sum(r['graspable'] for r in X)}/"
              f"{sum(r['n_pins'] for r in X)} | pushes {np.mean([r['pushes'] for r in X]):.1f} | replans/run "
              f"{np.mean([r['replans'] for r in X]):.2f} (per push {sum(r['replans'] for r in X) / max(1, sum(r['pushes'] for r in X)):.2f})"
              f" | plan time/run {np.mean([r['plan_s'] for r in X]):.0f} s | n {len(X)} (errors {e})", flush=True)
    # paired: same scene + seed
    if len(a.modes) == 2:
        key = lambda r: (r["scene"], r["seed"])  # noqa: E731
        A = {key(r): r for r in res if r["mode"] == a.modes[0] and "error" not in r}
        B = {key(r): r for r in res if r["mode"] == a.modes[1] and "error" not in r}
        ks = sorted(set(A) & set(B))
        dg = [B[k]["graspable"] - A[k]["graspable"] for k in ks]
        dr = [B[k]["replans"] - A[k]["replans"] for k in ks]
        dp = [B[k]["pushes"] - A[k]["pushes"] for k in ks]
        rng = np.random.default_rng(0)
        ci = lambda v: np.percentile([np.mean(rng.choice(v, len(v))) for _ in range(2000)], [2.5, 97.5])  # noqa: E731
        print(f"paired {a.modes[1]} - {a.modes[0]} (n {len(ks)}): graspable {np.mean(dg):+.2f} {np.round(ci(dg), 2)} | "
              f"replans {np.mean(dr):+.2f} {np.round(ci(dr), 2)} | pushes {np.mean(dp):+.2f} {np.round(ci(dp), 2)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
