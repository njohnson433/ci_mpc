#!/usr/bin/env python3
"""Step 3 of the 2026-11-23 night pipeline (src-f1): calibrate push_env against LOGGED ROBOT PUSHES, each replayed with
the settings THAT run used (parsed from its summary args: cp.* --set values, --first-contact, --ff-adapt / --ffa /
--ff-max, --admm), from the same scene, pushed pin, target and start (hover above the runner start when C3+ picked the
first contact, else the first C3 sample).

Plant = Isaac-calibrated push_env (LCS pin, tracked tip height, f_s centred 1.4 N) + the robot tracker model
(tracker_model.json) + impact launch (restitution e, grid) + landing stop.

Robot-side metrics per push (logs): success (stop graspable / at goal), duration, repositions (repos entries in
log.jsonl), neighbour stop, landing (f_z < -4 N with the tip above 9.5 mm) or force abort.
ACCEPTANCE (pooled over pushes, fixed before running):
    |success env - robot| <= 15 points; |neighbour-stop rate| <= 10 points; repositions per push within x0.6..x1.6;
    landing / abort rate within 10 points.
Fit on runs before 1749, held-out: pinpush_1749 + pinpush_1826 (+ any newer run given with --held).

    robot_replay_calib.py [--workers 14] [--seeds 2]
"""
import argparse
import ast
import collections
import glob
import json
import math
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import push_env as E  # noqa: E402

RUNS = os.path.expanduser("~/ci_mpc_runs/real/mpc_free")
FIT_RUNS = ["pinpush_1549", "pinpush_1607", "pinpush_1619", "pinpush_1640_2", "pinpush_1658"]
HELD_RUNS = ["pinpush_1749", "pinpush_1826"]
THRESH = dict(succ=0.15, nb=0.10, repos_lo=0.6, repos_hi=1.6, land=0.10)
CP_KEYS = set()


def run_theta(args):
    """theta (cp overrides + ffa) and flags from a run's logged args."""
    from ci_mpc_planner.c3plus.controller import ControllerParams
    global CP_KEYS
    CP_KEYS = CP_KEYS or set(ControllerParams.__dataclass_fields__)
    th = {}
    for kv in args.get("set") or []:
        k, v = kv.split("=", 1)
        grp, key = k.split(".", 1)
        if grp != "cp" or key not in CP_KEYS or key in ("eval_workers", "seed"):   # runner-only (no pools in workers)
            continue
        try:
            v = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            pass
        th[key] = v
    if args.get("first_contact") == "c3plus":
        th["start_repos"] = True
    ffa = None
    if args.get("ff_adapt") == "on":
        ffa = {k: float(v) for k, v in (kv.split("=", 1) for kv in (args.get("ffa") or []))}
        ffa["kmax"] = float(args.get("ff_max") or 5.0)
    th["ffa"] = ffa
    return th, int(args.get("admm") or 8)


def robot_push(d):
    try:
        s = json.load(open(d + "/summary.json"))
        z = np.load(d + "/traj.npz", allow_pickle=True)
        L = [json.loads(l) for l in open(d + "/log.jsonl") if l.strip()]
    except Exception:
        return None
    a = s.get("args") or {}
    if not (s.get("declutter") and s.get("others") is not None and a.get("pin_hint")) or z["obj"].ndim != 2:
        return None
    act = np.where(z["mode"] != -1)[0]
    if len(act) == 0:
        return None
    h = [float(v) for v in a["pin_hint"].split(",")]
    pins = [list(map(float, o)) for o in s["others"]] + [[h[0], h[1], math.radians(h[2])]]
    tip = z["ee"][act[0]]
    th, admm = run_theta(a)
    start = [float(tip[0]), float(tip[1]), 0.04 if th.get("start_repos") else float(tip[2])]
    stop = (s.get("stop") or {}).get("reason")
    res = (s.get("results") or [{}])[0]
    fe, ee = z["f_ext"], z["ee"]
    landed = bool(np.any((fe[:, 2] < -4.0) & (ee[:, 2] > 0.0095))) or "external force" in str(s.get("aborted"))
    n_rep = sum(1 for i in range(1, len(L)) if L[i].get("mode") == "repos" and L[i - 1].get("mode") == "c3")
    n_rep += int(bool(L) and L[0].get("mode") == "repos")
    return dict(src=d.replace(RUNS + "/", ""), scene=dict(pins=pins, pin=len(pins) - 1, target=[float(v) for v in s["declutter"]["target"]]),
                start_tip=start, theta=th, admm=admm, multi=int(a.get("multi") or 0),
                robot=dict(succ=stop in ("graspable", "at_goal") or bool(res.get("success")), nb=stop == "neighbour",
                           land=landed, repos=n_rep, t=float(z["t"][-1] - z["t"][act[0]])))


def load(runs):
    out = []
    for run in runs:
        for d in sorted([d for d in glob.glob(f"{RUNS}/{run}/push_*") if re.search(r"push_\d+$", d)],
                        key=lambda p: int(p.rsplit("_", 1)[1])):
            P = robot_push(d)
            if P:
                out.append(P)
    return out


def replay(pushes, cfg, seeds, workers):
    tm = json.load(open(os.path.expanduser("~/ci_mpc_runs/rl/tracker_model.json")))
    trk = dict(trk_near=1e-3 * tm["near"]["xy_std_mm"], trk_near_yaw=math.radians(tm["near"]["yaw_std_deg"]),
               trk_jump_rate=tm["near"]["jumps_per_s"], trk_pos=1e-3 * tm["far"]["xy_std_mm"],
               trk_yaw=math.radians(tm["far"]["yaw_std_deg"]), latency=tm["latency_s"], trk_rate=tm["update_hz"])
    jobs, meta = [], []
    for pi, P in enumerate(pushes):
        for sd in range(seeds):
            rng = np.random.default_rng(1000 * pi + sd)
            ang = rng.uniform(0, 2 * math.pi)
            rand = dict(E.DEFAULT_RAND, f_s=cfg.get("f_s", 1.4), restitution=cfg["e"],
                        tool_off=(0.002 * math.cos(ang), 0.002 * math.sin(ang)), plan_lat=0.17)
            if cfg.get("trk", True):
                rand.update(trk)
            jobs.append(dict(scene=P["scene"], theta=dict(P["theta"]), rand=rand, seed=sd, t_lim=min(max(P["robot"]["t"], 20.0), 120.0),
                             start_tip=P["start_tip"], landing=True, planner=dict(admm=P["admm"], multi=P["multi"]) if P["multi"] else dict(admm=P["admm"])))
            meta.append(pi)
    res = E.run_batch(jobs, workers)
    per = collections.defaultdict(list)
    for pi, r in zip(meta, res):
        if r.get("stop") != "error":
            per[pi].append(dict(succ=bool(r["success"]), nb=r["stop"] == "neighbour", land=r["stop"] == "landing",
                                repos=r.get("n_repos", 0)))
    return per


def score(pushes, per):
    ix = [i for i in range(len(pushes)) if per.get(i)]
    env = {k: float(np.mean([np.mean([e[k] for e in per[i]]) for i in ix])) for k in ("succ", "nb", "land", "repos")}
    rob = {k: float(np.mean([pushes[i]["robot"][k] for i in ix])) for k in ("succ", "nb", "land", "repos")}
    ratio = env["repos"] / max(rob["repos"], 1e-6)
    ok = (abs(env["succ"] - rob["succ"]) <= THRESH["succ"] and abs(env["nb"] - rob["nb"]) <= THRESH["nb"]
          and THRESH["repos_lo"] <= ratio <= THRESH["repos_hi"] and abs(env["land"] - rob["land"]) <= THRESH["land"])
    loss = abs(env["succ"] - rob["succ"]) + abs(env["nb"] - rob["nb"]) + abs(math.log(max(ratio, 1e-3))) / 2 + abs(env["land"] - rob["land"])
    return env, rob, bool(ok), float(loss), len(ix)


def fmt(env, rob):
    return " | ".join(f"{k} {env[k]:.2f}/{rob[k]:.2f}" for k in ("succ", "nb", "land", "repos"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--held", default="", help="extra held-out runs, comma-separated")
    ap.add_argument("--out", default=os.path.expanduser("~/ci_mpc_runs/rl/robot_replay_calib.json"))
    a = ap.parse_args()
    fit, held = load(FIT_RUNS), load(HELD_RUNS + [h for h in a.held.split(",") if h])
    print(f"robot_replay_calib: {len(fit)} fit pushes ({', '.join(FIT_RUNS)}), {len(held)} held-out", flush=True)
    grid = [dict(e=e, trk=tk) for e in (0.0, 0.5, 1.0) for tk in (True, False)]
    results = []
    for cfg in grid:
        t0 = time.time()
        env, rob, ok, loss, n = score(fit, replay(fit, cfg, a.seeds, a.workers))
        results.append(dict(cfg=cfg, env=env, robot=rob, ok=ok, loss=loss, n=n))
        print(f"  {cfg}: env/robot {fmt(env, rob)} | {'PASS' if ok else 'fail'} loss {loss:.2f} | {n} pushes | {time.time() - t0:.0f} s", flush=True)
        json.dump(results, open(a.out, "w"), indent=1)
    best = min(results, key=lambda r: r["loss"])
    env, rob, ok, loss, n = score(held, replay(held, best["cfg"], a.seeds, a.workers))
    print(f"best {best['cfg']} (fit {'PASS' if best['ok'] else 'fail'}, loss {best['loss']:.2f}) -> held-out env/robot {fmt(env, rob)} | "
          f"{'PASS' if ok else 'fail'} | {n} pushes", flush=True)
    json.dump(dict(grid=results, best=best, held=dict(env=env, robot=rob, ok=ok, loss=loss, n=n)), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
