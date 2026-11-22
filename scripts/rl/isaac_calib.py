#!/usr/bin/env python3
"""Calibrate the abstract push env (push_env.py) against Isaac pushes (src-f1, 2026-11-22).

Why Isaac and not the robot: Isaac (real controller + identified joint friction) reproduces the robot's stall and
shows the force-adaptation gain in two A/Bs (ffa1, qd2), and has 121 pushes with exact ground truth, no tool offset.
Source: ~/ci_mpc_runs/isaac_c3plus/qd2, PDGc8d1p64 (ff off) and PDGffa (ff-adapt on, 5 N).

Each Isaac push is replayed in the env from the SAME pin poses (declutter state before the push), pushed pin, target and
true tip start (first C3 sample), with Isaac's settings: per-push rule = target (5 mm / 0.2 rad) or 90 s, no graspable /
neighbour stop, no clutter-aware sampling, buffer 15 mm / sample clearance 12 mm, all faces sampled, perception
0.7 mm / 1 deg / 50 ms / 9 Hz, replanning 0.1 s with 0.08 s solve latency, no tool offset.

Metrics (pooled over pushes, per ff setting), same definitions on both sides:
    stall share  = sum(static time) / sum(near-pin time); near = C3 mode, tip <= 6 mm from the pin outline;
                   static = pin < 3 mm net over a trailing 3 s window (>= 1.5 s history)
    reached rate = share of pushes reaching the target within 90 s
    progress     = median (start - end distance to the target) [mm]
ACCEPTANCE (fixed before running): |stall env - Isaac| <= 10 points and |reached env - Isaac| <= 15 points for BOTH ff
settings, |median progress| <= 5 mm, AND the env must reproduce the ff effect: sign and >= half the size of Isaac's
reached-rate gain (Isaac: 56 % -> 84 %).
Fit on scenes 0-7, check the best config on held-out scenes 8-10.

    isaac_calib.py [--workers 32] [--quick]
"""
import argparse
import glob
import itertools
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import push_env as E  # noqa: E402

ISAAC = os.path.expanduser("~/ci_mpc_runs/isaac_c3plus/qd2")
RT = 0.0031
ISAAC_CP = dict(buffer_distance=0.015, sample_clearance=0.012, sample_parts=(), progress_loops=64, progress_drop=0.1)
ISAAC_RAND = dict(trk_pos=0.0007, trk_yaw=0.0175, trk_rate=9.0, latency=0.05, tool_off=(0.0, 0.0), plan_lat=0.08)
THRESH = dict(static=0.10, reached=0.15, progress_mm=5.0)


def stall_times(t, o, yw, ee, mode):
    from ci_mpc_planner import declutter as DC
    near = static = 0.0
    dt = np.r_[np.diff(t), 0.0]
    for i in np.where(mode == 0)[0]:
        if ee[i, 2] > 0.02:
            continue
        gap = min(DC.poly_dist(ee[i, :2][None] + 1e-6 * np.eye(2), q) for q in DC.pin_polys((o[i, 0], o[i, 1], yw[i]))) - RT
        if gap > 0.006:
            continue
        near += dt[i]
        lo = np.searchsorted(t, t[i] - 3.0)
        if t[i] - t[lo] > 1.5 and np.linalg.norm(o[i, :2] - o[lo, :2]) < 0.003:
            static += dt[i]
    return near, static


def isaac_pushes():
    out = []
    for cfg, ffa in (("PDGc8d1p64", False), ("PDGffa", True)):
        for d in sorted(glob.glob(f"{ISAAC}/{cfg}/s*"), key=lambda p: int(p.rsplit("s", 1)[1])):
            try:
                s = json.load(open(d + "/summary.json"))
                z = np.load(d + "/traj.npz", allow_pickle=True)
            except Exception:
                continue
            dec = s["declutter"]
            scene_id = int(d.rsplit("s", 1)[1])
            for gi, (st, pu) in enumerate(zip(dec["states"], dec["pushes"])):
                idx = np.where(z["goal"] == gi)[0]
                c3 = idx[z["mode"][idx] == 0]
                if len(c3) == 0:
                    continue
                t, o, yw, ee, m = z["t"][idx], z["obj"][idx], z["yaw"][idx], z["ee"][idx], z["mode"][idx]
                near, static = stall_times(t, o, yw, ee, m)
                pins = [list(map(float, p)) for p in st["poses"]]
                tg = np.array(pu["target"][:2]); p0 = np.array(pins[pu["pin"]][:2])
                out.append(dict(cfg=cfg, ffa=ffa, scene=scene_id, src=f"{cfg}/s{scene_id}/push{gi}",
                                env_scene=dict(pins=pins, pin=int(pu["pin"]), target=list(map(float, pu["target"]))),
                                start_tip=z["ee"][idx[0]].tolist(),     # tip (x, y, z) at the push start
                                isaac=dict(near_t=near, static_t=static, reached=bool(pu["success"]),
                                           progress_mm=float(1e3 * (np.linalg.norm(p0 - tg) - np.linalg.norm(o[-1, :2] - tg))),
                                           t=float(pu["time"]))))
    return out


def run_config(pushes, cfg, workers):
    jobs = []
    for P in pushes:
        rand = dict(E.DEFAULT_RAND, **ISAAC_RAND, **{k: v for k, v in cfg.items() if k in E.DEFAULT_RAND})
        jobs.append(dict(scene=P["env_scene"], theta=dict(ISAAC_CP, ffa=dict(kmax=5.0) if P["ffa"] else None), rand=rand,
                         seed=P["scene"], t_lim=90.0, plan_period=0.1, start_tip=P["start_tip"], record=True,
                         stop_rules=False, clutter_aware=False))
    res = E.run_batch(jobs, workers)
    per = []
    for P, r in zip(pushes, res):
        if r.get("stop") == "error":
            per.append(None)
            continue
        tg = np.array(P["env_scene"]["target"][:2]); p0 = np.array(P["env_scene"]["pins"][P["env_scene"]["pin"]][:2])
        end = np.array(r["rec"][-1][1][:2]) if r.get("rec") else p0
        per.append(dict(near_t=r["near_t"], static_t=r["near_static_share"] * r["near_t"], reached=r["stop"] == "at_goal",
                        progress_mm=float(1e3 * (np.linalg.norm(p0 - tg) - np.linalg.norm(end - tg))), t=r["t"]))
    return per


def score(pushes, per):
    out = {}
    for ffa in (False, True):
        ix = [i for i, P in enumerate(pushes) if P["ffa"] == ffa and per[i] is not None]
        if not ix:
            continue
        side = lambda f: (f([per[i] for i in ix]), f([pushes[i]["isaac"] for i in ix]))  # noqa: E731
        k = "on" if ffa else "off"
        out[f"stall_{k}"] = side(lambda L: sum(x["static_t"] for x in L) / max(sum(x["near_t"] for x in L), 1e-9))
        out[f"reached_{k}"] = side(lambda L: float(np.mean([x["reached"] for x in L])))
        out[f"progress_{k}"] = side(lambda L: float(np.median([x["progress_mm"] for x in L])))
    d = lambda k: abs(out[k][0] - out[k][1])  # noqa: E731
    gain_env = out["reached_on"][0] - out["reached_off"][0]
    gain_isaac = out["reached_on"][1] - out["reached_off"][1]
    ok = all(d(f"stall_{k}") <= THRESH["static"] and d(f"reached_{k}") <= THRESH["reached"] and
             d(f"progress_{k}") <= THRESH["progress_mm"] for k in ("off", "on")) and \
        (np.sign(gain_env) == np.sign(gain_isaac) and abs(gain_env) >= 0.5 * abs(gain_isaac))
    loss = sum(d(f"stall_{k}") + d(f"reached_{k}") + d(f"progress_{k}") / 10.0 for k in ("off", "on")) + abs(gain_env - gain_isaac)
    out["ff_gain"] = (gain_env, gain_isaac)
    return out, bool(ok), float(loss)


def fmt(sc):
    return " | ".join(f"{k} {v[0]:.2f}/{v[1]:.2f}" if "progress" not in k else f"{k} {v[0]:.0f}/{v[1]:.0f} mm" for k, v in sc.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--fs-only", action="store_true", help="grid over arm stiction only (m_ee 1.5 kg)")
    ap.add_argument("--grid", default="", help='JSON list of configs, e.g. [{"f_s": 1.2, "m_ee": 1.5}]')
    ap.add_argument("--prev", default="", help="earlier isaac_calib json whose grid results are merged before picking the best")
    ap.add_argument("--out", default=os.path.expanduser("~/ci_mpc_runs/rl/isaac_calib.json"))
    a = ap.parse_args()
    pushes = isaac_pushes()
    fit = [P for P in pushes if P["scene"] <= 7]
    held = [P for P in pushes if P["scene"] >= 8]
    print(f"isaac_calib: {len(pushes)} Isaac pushes ({sum(P['ffa'] for P in pushes)} ff-on); fit {len(fit)} (scenes 0-7), "
          f"held out {len(held)} (8-10)", flush=True)
    grid = ([dict(f_s=1.4, m_ee=1.5)] if a.quick else
            [dict(f_s=f, m_ee=m) for f, m in itertools.product((0.8, 1.4, 2.0), (1.5,) if a.fs_only else (1.5, 3.0))])
    if a.grid:
        grid = json.loads(a.grid)
    results = json.load(open(a.prev))["grid"] if a.prev else []
    for cfg in grid:
        t0 = time.time()
        sc, ok, loss = score(fit, run_config(fit, cfg, a.workers))
        results.append(dict(cfg=cfg, score=sc, ok=ok, loss=loss))
        print(f"  {cfg}: env/Isaac {fmt(sc)} | {'PASS' if ok else 'fail'} loss {loss:.2f} | {time.time() - t0:.0f} s", flush=True)
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(results, open(a.out, "w"), indent=1, default=float)
    best = min(results, key=lambda r: r["loss"])
    sc, ok, loss = score(held, run_config(held, best["cfg"], a.workers))
    print(f"best {best['cfg']} (fit {'PASS' if best['ok'] else 'fail'}, loss {best['loss']:.2f}) -> held-out env/Isaac {fmt(sc)} | "
          f"{'PASS' if ok else 'fail'}", flush=True)
    json.dump(dict(grid=results, best=best, held_out=dict(score=sc, ok=ok, loss=loss)), open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
