#!/usr/bin/env python3
"""Replay calibration of the abstract push env (push_env.py) against logged robot pushes (2026-11-21, src-f1).

Each logged robot push (summary.json + traj.npz) is replayed in the env from the SAME scene (scanned others + the
pushed pin's start pose), the SAME believed tip start (first C3 sample) and target, the robot's settings (ff-adapt on
with the 3 N ceiling it had in pinpush_1549, else off), for the robot's own duration (capped). Per push, env vs robot:
    near-pin static share (tip <= 6 mm from the pin outline in C3, pin < 3 mm net over a trailing 3 s window),
    progress toward the target [mm], graspable / at-goal stop.
A grid over the actuator / perception parameters (arm stiction f_s, tool-offset radius, C3+ solve latency) is scored
against ACCEPTANCE THRESHOLDS fixed before running:
    |POOLED static share env - robot| <= 10 points (ff off and ff on separately)
    |median progress env - robot| <= 5 mm, |graspable-stop rate env - robot| <= 15 points
Static share is POOLED and time-weighted (sum of static time / sum of near-pin time over all pushes), as the run-level
robot analysis: a per-push median was dominated by short pushes (< 1.5 s history -> 0 %) and swung 0 % (fit) vs
64 % (held-out) on the robot side alone (2026-11-21 smoke).
Held-out check: the best config is re-run on the pushes NOT used for scoring (every 3rd push WITHIN each run, so every
run and both ff settings appear in fit and held-out).

    replay_calib.py --workers 32 [--runs 1216,1257,1335,1549] [--quick]
"""
import argparse
import glob
import itertools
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

RUNS_DIR = os.path.expanduser("~/ci_mpc_runs/real/mpc_free")
THRESH = dict(static=0.10, progress_mm=5.0, succ=0.15)


def robot_push(d):
    """-> dict(scene, start_tip, ffa, t, robot metrics) or None."""
    from ci_mpc_planner import declutter as DC
    try:
        s = json.load(open(d + "/summary.json"))
        z = np.load(d + "/traj.npz", allow_pickle=True)
    except Exception:
        return None
    if not (s.get("declutter") and s.get("others") is not None and s["args"].get("pin_hint") and s.get("results")):
        return None
    h = [float(v) for v in s["args"]["pin_hint"].split(",")]
    pin0 = [h[0], h[1], math.radians(h[2])]
    others = [list(map(float, o)) for o in s["others"]]
    target = [float(v) for v in s["declutter"]["target"]]
    t, o, yw, ee, m, age = z["t_goal"], z["obj"], z["yaw"], z["ee"], z["mode"], z["track_age"]
    c3 = np.where(m == 0)[0]
    if len(c3) == 0 or len(t) < 5:
        return None
    start_tip = ee[c3[0], :2].tolist()
    # robot metrics, same definitions as the env (trailing 3 s window, >= 1.5 s history)
    near = static = 0.0
    dt = np.r_[np.diff(t), 0.0]
    for i in c3:
        if age[i] > 0.5 or ee[i, 2] > 0.02:
            continue
        gap = min(DC.poly_dist(ee[i, :2][None] + 1e-6 * np.eye(2), q) for q in DC.pin_polys((o[i, 0], o[i, 1], yw[i]))) - 0.00296
        if gap > 0.006:
            continue
        near += dt[i]
        lo = np.searchsorted(t, t[i] - 3.0)
        if t[i] - t[lo] > 1.5 and np.linalg.norm(o[i, :2] - o[lo, :2]) < 0.003:
            static += dt[i]
    tg = np.array(target[:2])
    prog = 1e3 * (np.linalg.norm(np.array(pin0[:2]) - tg) - np.linalg.norm(o[-1, :2] - tg))
    stop = (s.get("stop") or {}).get("reason") or ("at_goal" if s["results"][0].get("success") else "timeout")
    ffa = s["args"].get("ff_adapt") == "on"
    return dict(src=d.replace(RUNS_DIR + "/", ""), scene=dict(pins=others + [pin0], pin=len(others), target=target),
                start_tip=start_tip, ffa=ffa, t=float(min(t[-1], 60.0)),
                robot=dict(static=static / near if near > 1.0 else None, static_t=float(static), near_t=float(near),
                           progress_mm=float(prog),
                           succ=stop in ("graspable", "at_goal"), stop=stop))


def env_progress(scene, res):
    return None if res.get("stop") == "error" else res.get("progress_mm")


def run_config(pushes, cfg, seeds, workers):
    jobs, meta = [], []
    for pi, P in enumerate(pushes):
        for sd in range(seeds):
            rng = np.random.default_rng(1000 * pi + sd)
            ang = rng.uniform(0, 2 * math.pi)
            rand = dict(E.DEFAULT_RAND, f_s=cfg["f_s"], plan_lat=cfg["plan_lat"],
                        tool_off=(cfg["tool"] * math.cos(ang), cfg["tool"] * math.sin(ang)))
            jobs.append(dict(scene=P["scene"], theta=dict(ffa=dict(kmax=3.0) if P["ffa"] else None), rand=rand, seed=sd,
                             t_lim=P["t"], start_tip=P["start_tip"], record=True))
            meta.append(pi)
    res = E.run_batch(jobs, workers)
    per = {}
    for pi, r in zip(meta, res):
        P = pushes[pi]
        if r.get("stop") == "error":
            continue
        tg = np.array(P["scene"]["target"][:2]); p0 = np.array(P["scene"]["pins"][P["scene"]["pin"]][:2])
        end = np.array(r["rec"][-1][1][:2]) if r.get("rec") else p0
        prog = 1e3 * (np.linalg.norm(p0 - tg) - np.linalg.norm(end - tg))
        per.setdefault(pi, []).append(dict(static=r["near_static_share"] if r.get("near_t", 0) > 1.0 else None,
                                           near_t=float(r.get("near_t", 0.0)),
                                           static_t=float(r.get("near_static_share", 0.0) * r.get("near_t", 0.0)),
                                           progress_mm=prog, succ=bool(r["success"]), stop=r["stop"]))
    return per


def score(pushes, per):
    out = {}
    for mode in (False, True):
        idx = [i for i, P in enumerate(pushes) if P["ffa"] == mode and i in per]
        # pooled, time-weighted; env seeds averaged per push so each push weighs as on the robot
        r_st = sum(pushes[i]["robot"]["static_t"] for i in idx); r_nt = sum(pushes[i]["robot"]["near_t"] for i in idx)
        e_st = sum(np.mean([e["static_t"] for e in per[i]]) for i in idx)
        e_nt = sum(np.mean([e["near_t"] for e in per[i]]) for i in idx)
        out[f"static_{'on' if mode else 'off'}"] = (e_st / e_nt if e_nt > 0 else float("nan"), r_st / r_nt if r_nt > 0 else float("nan"))
    idx = [i for i in range(len(pushes)) if i in per]
    out["progress_mm"] = (float(np.median([np.mean([e["progress_mm"] for e in per[i]]) for i in idx])),
                          float(np.median([pushes[i]["robot"]["progress_mm"] for i in idx])))
    out["succ"] = (float(np.mean([np.mean([e["succ"] for e in per[i]]) for i in idx])),
                   float(np.mean([pushes[i]["robot"]["succ"] for i in idx])))
    ok = (abs(out["static_off"][0] - out["static_off"][1]) <= THRESH["static"] and
          abs(out["static_on"][0] - out["static_on"][1]) <= THRESH["static"] and
          abs(out["progress_mm"][0] - out["progress_mm"][1]) <= THRESH["progress_mm"] and
          abs(out["succ"][0] - out["succ"][1]) <= THRESH["succ"])
    loss = (abs(out["static_off"][0] - out["static_off"][1]) + abs(out["static_on"][0] - out["static_on"][1]) +
            abs(out["progress_mm"][0] - out["progress_mm"][1]) / 10.0 + abs(out["succ"][0] - out["succ"][1]))
    return out, ok, loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--runs", default="1216,1257,1335,1549")
    ap.add_argument("--quick", action="store_true", help="3-config smoke instead of the full grid")
    ap.add_argument("--out", default=os.path.expanduser("~/ci_mpc_runs/rl/replay_calib.json"))
    a = ap.parse_args()
    pushes, fit, held = [], [], []
    for rid in a.runs.split(","):
        run = []
        for d in sorted([d for d in glob.glob(f"{RUNS_DIR}/pinpush_{rid}/push_*") if re.search(r"push_\d+$", d)],
                        key=lambda p: int(p.rsplit("_", 1)[1])):
            P = robot_push(d)
            if P:
                run.append(P)
        pushes += run
        fit += [P for i, P in enumerate(run) if i % 3 != 2]          # stratified by run
        held += [P for i, P in enumerate(run) if i % 3 == 2]
    print(f"replay_calib: {len(pushes)} pushes ({sum(P['ffa'] for P in pushes)} with ff-adapt); fit {len(fit)}, held out {len(held)}", flush=True)
    grid = ([dict(f_s=1.4, tool=0.007, plan_lat=0.2), dict(f_s=1.0, tool=0.005, plan_lat=0.2), dict(f_s=1.8, tool=0.005, plan_lat=0.1)]
            if a.quick else [dict(f_s=f, tool=tl, plan_lat=pl) for f, tl, pl in itertools.product((1.0, 1.4, 1.8), (0.003, 0.005, 0.007), (0.1, 0.2))])
    results = []
    for cfg in grid:
        t0 = time.time()
        per = run_config(fit, cfg, a.seeds, a.workers)
        sc, ok, loss = score(fit, per)
        results.append(dict(cfg=cfg, score=sc, ok=ok, loss=loss))
        print(f"  {cfg}: static off env/robot {sc['static_off'][0]:.0%}/{sc['static_off'][1]:.0%} | on {sc['static_on'][0]:.0%}/{sc['static_on'][1]:.0%} "
              f"| progress {sc['progress_mm'][0]:.0f}/{sc['progress_mm'][1]:.0f} mm | succ {sc['succ'][0]:.0%}/{sc['succ'][1]:.0%} | "
              f"{'PASS' if ok else 'fail'} loss {loss:.2f} | {time.time() - t0:.0f} s", flush=True)
        json.dump(results, open(a.out, "w"), indent=1, default=float)
    best = min(results, key=lambda r: r["loss"])
    per = run_config(held, best["cfg"], a.seeds, a.workers)
    sc, ok, loss = score(held, per)
    print(f"best {best['cfg']} (fit loss {best['loss']:.2f}, {'PASS' if best['ok'] else 'fail'}) -> held-out: static off "
          f"{sc['static_off'][0]:.0%}/{sc['static_off'][1]:.0%} | on {sc['static_on'][0]:.0%}/{sc['static_on'][1]:.0%} | progress "
          f"{sc['progress_mm'][0]:.0f}/{sc['progress_mm'][1]:.0f} mm | succ {sc['succ'][0]:.0%}/{sc['succ'][1]:.0%} | {'PASS' if ok else 'fail'}", flush=True)
    json.dump(dict(grid=results, best=best, held_out=dict(score=sc, ok=ok, loss=loss)), open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
