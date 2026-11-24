#!/usr/bin/env python3
"""Calibrate push_env against the HONEST-stack robot runs (src-f1, 2026-11-24 night; plan agreed with ci-mpc-45).

Each logged push is replayed with the settings THAT run used: cp.* (as robot_replay_calib) AND the planner stack from its
pp.* / c3.* --set values (quasi_dynamic, ground_model, ls_v_nom, x_from_rollout; robot_replay_calib dropped them), from the
same scene, pin, target and start. Plant = push_env LCS pin + robot tracker model (tracker_model.json) + impact launch e +
landing stop, optionally the ROBOT TIP (fit on 1757/1809 free-space samples: impedance equilibrium offset tip_bias
(2.3, -0.5) mm in base x/y + Coulomb f_s 2.5 N at K 2500; env as before: no offset, f_s 1.4 N).

Metrics, computed by ONE function on robot traj.npz and env recordings alike (tip = believed / measured tip):
  succ / nb / land / repos   as robot_replay_calib
  static     share of push time with the tip < 25 mm from the pin centre and the pin < 1 mm/s over 1 s (ci-mpc-45 def.)
  behind     share of near-pin (< 25 mm) C3 samples with the tip behind the pin: cos(pin->tip, target->pin) > 0.7
  front      ... < -0.3 (beside = the rest)
  land_behind  share of repos -> C3 handovers with cos > 0.3 (src-f1 step-back: honest robot 26 %, old stack 76 %)
ACCEPTANCE (pooled over pushes, FIXED BEFORE RUNNING, 2026-11-24 ~19:30):
  |succ| <= 15 pts, |nb| <= 10 pts, repos ratio 0.6..1.6, |land| <= 10 pts   (as robot_replay_calib)
  |static| <= 10 pts, |behind| <= 10 pts, |land_behind| <= 15 pts
Fit on pinpush_1757 + pinpush_1809, held out pinpush_1754 + pinpush_1905. Grid (pass 3): robot tip off/on x plant tip-pin friction mu_ee_plant 0.2 / 0.42 / 0.7, e 1 (passes 1-2: e 0 / 1). Timing = each run's measured plan period + median solve latency.
No CMA on the honest stack unless the best fit config also passes held-out.

    honest_replay_calib.py [--workers 12] [--seeds 2]
"""
import argparse
import collections
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.expanduser("~/franka_ros2_ws/src/ci_mpc/ci_mpc_planner"))
import push_env as E  # noqa: E402
import robot_replay_calib as RC  # noqa: E402

FIT_RUNS = ["pinpush_1757", "pinpush_1809"]
HELD_RUNS = ["pinpush_1754", "pinpush_1905"]
THRESH = dict(RC.THRESH, static=0.10, behind=0.10, land_behind=0.15)
ROBOT_TIP = dict(tip_bias=(0.0023, -0.0005), f_s=2.5)
KEYS = ("succ", "nb", "land", "repos", "static", "behind", "front", "land_behind")


def planner_of(args, admm):
    """the run's planner stack from its pp.* / c3.* --set values -> push_env planner dict."""
    pl = dict(admm=admm)
    for kv in args.get("set") or []:
        k, v = kv.split("=", 1)
        if k == "pp.quasi_dynamic":
            pl["qd"] = v == "True"
        elif k == "pp.ground_model":
            pl["ground_model"] = v
        elif k == "pp.ls_v_nom":
            pl["ls_v_nom"] = float(v)
        elif k == "c3.x_from_rollout":
            pl["x_rollout"] = v == "True"
    if int(args.get("multi") or 0):
        pl["multi"] = int(args["multi"])
    return pl


def shape_metrics(t, tip, pin, mode, target):
    """t [n], tip [n,2], pin [n,2], mode [n] in {'c3','repos',other}, target [2] -> static / side / landing shares."""
    t, tip, pin = np.asarray(t, float), np.asarray(tip, float), np.asarray(pin, float)
    tg = np.asarray(target[:2], float)
    out = {}
    T = max(t[-1] - t[0], 1e-6)
    d = np.linalg.norm(tip - pin, axis=1)
    # pin speed over 1 s
    j = np.searchsorted(t, t - 1.0)
    v1 = np.linalg.norm(pin - pin[j], axis=1) / np.maximum(t - t[j], 1e-3)
    dt = np.r_[np.diff(t), 0.0]
    stat = (d < 0.025) & (v1 < 0.001) & (t - t[0] >= 1.0)
    out["static"] = float(dt[stat].sum() / T)
    a_ = tip - pin
    b_ = pin - tg
    cs = np.einsum("ij,ij->i", a_, b_) / (np.linalg.norm(a_, axis=1) * np.linalg.norm(b_, axis=1) + 1e-9)
    near = (d < 0.025) & (mode == "c3")
    out["behind"] = float(np.mean(cs[near] > 0.7)) if near.any() else float("nan")
    out["front"] = float(np.mean(cs[near] < -0.3)) if near.any() else float("nan")
    hand = [i for i in range(1, len(t)) if mode[i] == "c3" and mode[i - 1] == "repos"]
    out["land_behind"] = float(np.mean([cs[i] > 0.3 for i in hand])) if hand else float("nan")
    out["n_hand"] = len(hand)
    return out


def robot_shape(src):
    d = os.path.join(RC.RUNS, src)
    z = np.load(d + "/traj.npz", allow_pickle=True)
    s = json.load(open(d + "/summary.json"))
    act = np.where(z["mode"] != -1)[0]
    i0 = act[0]
    mode = np.array(["c3" if m == 0 else "repos" if m == 1 else "hold" for m in z["mode"][i0:]])
    return shape_metrics(z["t"][i0:], z["ee"][i0:, :2], z["obj"][i0:, :2], mode, s["declutter"]["target"])


def env_shape(rec, target):
    if not rec or len(rec) < 5:
        return {}
    t = [q[0] for q in rec]
    pin = [q[1][:2] for q in rec]
    tip = [q[2] for q in rec]
    mode = np.array([q[6] or "none" for q in rec])
    return shape_metrics(t, tip, pin, mode, target)


def load(runs):
    P = RC.load(runs)
    for p in P:
        a = json.load(open(os.path.join(RC.RUNS, p["src"], "summary.json"))).get("args") or {}
        p["planner"] = planner_of(a, p["admm"])
        # MEASURED timing of that run (runner --period, median solve latency from log.jsonl). First pass used push_env's
        # defaults (plan 0.2 s, latency 0.17 s): progress window 64 x 0.2 = 12.8 s vs the robot's 64 x 0.07 = 4.5 s ->
        # env repos 0.6 vs robot 2.6 per push, static 0.38 vs 0.16
        L = [json.loads(l) for l in open(os.path.join(RC.RUNS, p["src"], "log.jsonl")) if l.strip()]
        sv = [x["solve"] for x in L if x.get("solve")]
        p["plan_period"] = float(a.get("period") or 0.07)
        p["plan_lat"] = float(np.median(sv)) if sv else 0.045
        p["robot"].update(robot_shape(p["src"]))
    return P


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
            rand = dict(E.DEFAULT_RAND, f_s=1.4, restitution=cfg["e"], plan_lat=P["plan_lat"],
                        tool_off=(0.00073 * math.cos(ang), 0.00073 * math.sin(ang)), **trk)
            if cfg["tip"]:
                rand.update(ROBOT_TIP)
            rand["mu_ee_plant"] = cfg.get("mu", 0.2)
            jobs.append(dict(scene=P["scene"], theta=dict(P["theta"]), rand=rand, seed=sd,
                             t_lim=min(max(P["robot"]["t"], 20.0), 120.0), start_tip=P["start_tip"], landing=True,
                             planner=dict(P["planner"]), record=True, plan_period=P["plan_period"]))
            meta.append(pi)
    res = E.run_batch(jobs, workers)
    per = collections.defaultdict(list)
    for pi, r in zip(meta, res):
        if r.get("stop") == "error":
            continue
        e = dict(succ=bool(r["success"]), nb=r["stop"] == "neighbour", land=r["stop"] == "landing", repos=r.get("n_repos", 0))
        e.update(env_shape(r.get("rec"), pushes[pi]["scene"]["target"]))
        per[pi].append(e)
    return per


def _mean(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(v)) if v else float("nan")


def score(pushes, per):
    ix = [i for i in range(len(pushes)) if per.get(i)]
    env = {k: _mean([_mean([e.get(k) for e in per[i]]) for i in ix]) for k in KEYS}
    rob = {k: _mean([pushes[i]["robot"].get(k) for i in ix]) for k in KEYS}
    ratio = env["repos"] / max(rob["repos"], 1e-6)
    checks = dict(succ=abs(env["succ"] - rob["succ"]) <= THRESH["succ"], nb=abs(env["nb"] - rob["nb"]) <= THRESH["nb"],
                  repos=THRESH["repos_lo"] <= ratio <= THRESH["repos_hi"], land=abs(env["land"] - rob["land"]) <= THRESH["land"],
                  static=abs(env["static"] - rob["static"]) <= THRESH["static"],
                  behind=abs(env["behind"] - rob["behind"]) <= THRESH["behind"],
                  land_behind=abs(env["land_behind"] - rob["land_behind"]) <= THRESH["land_behind"])
    loss = (abs(env["succ"] - rob["succ"]) + abs(env["nb"] - rob["nb"]) + abs(math.log(max(ratio, 1e-3))) / 2
            + abs(env["land"] - rob["land"]) + abs(env["static"] - rob["static"]) + abs(env["behind"] - rob["behind"])
            + abs(env["land_behind"] - rob["land_behind"]) / 2)
    return env, rob, checks, float(loss), len(ix)


def per_push(pushes, per):
    """per-push env (seed mean) vs robot, for diagnosing where a pooled mismatch comes from."""
    rows = []
    for i, P in enumerate(pushes):
        if per.get(i):
            rows.append(dict(src=P["src"], robot={k: P["robot"].get(k) for k in KEYS + ("t",)},
                             env={k: _mean([e.get(k) for e in per[i]]) for k in KEYS}))
    return rows


def fmt(env, rob, checks):
    return " | ".join(f"{k} {env[k]:.2f}/{rob[k]:.2f}{'' if checks.get(k, True) else '!'}" for k in KEYS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--out", default=os.path.expanduser("~/ci_mpc_runs/rl/honest_replay_calib.json"))
    ap.add_argument("--only", default="", help="diagnose ONE config 'tip,e' (e.g. 0,1.0): per-push table, no held-out")
    a = ap.parse_args()
    if a.only:
        tp, e = a.only.split(",")
        fit = load(FIT_RUNS)
        mu = float(os.environ.get("MU", "0.2"))
        per = replay(fit, dict(tip=bool(int(tp)), e=float(e), mu=mu), a.seeds, a.workers)
        for r in per_push(fit, per):
            print(f"  {r['src']:22s} t {r['robot']['t']:5.1f} | " + " | ".join(
                f"{k} {r['env'][k]:.2f}/{r['robot'][k] if r['robot'][k] is not None else float('nan'):.2f}"
                for k in ("succ", "repos", "static", "behind", "land_behind")), flush=True)
        return
    fit, held = load(FIT_RUNS), load(HELD_RUNS)
    print(f"honest_replay_calib: {len(fit)} fit pushes ({', '.join(FIT_RUNS)}), {len(held)} held-out ({', '.join(HELD_RUNS)})", flush=True)
    print("  planners:", sorted({json.dumps(p['planner'], sort_keys=True) for p in fit + held}), flush=True)
    print("  env/robot per metric ('!' = outside the acceptance band):", flush=True)
    results = []
    # pass 3: e hardly mattered in passes 1-2 (fixed at 1.0, the robot fit); the plant tip-pin friction is gridded instead
    for cfg in [dict(tip=tp, e=1.0, mu=mu) for tp in (False, True) for mu in (0.2, 0.42, 0.7)]:
        t0 = time.time()
        env, rob, ch, loss, n = score(fit, replay(fit, cfg, a.seeds, a.workers))
        ok = all(ch.values())
        results.append(dict(cfg=cfg, env=env, robot=rob, checks=ch, ok=ok, loss=loss, n=n))
        print(f"  {cfg}: {fmt(env, rob, ch)} || {'PASS' if ok else 'fail'} loss {loss:.2f} | {n} pushes | {time.time() - t0:.0f} s", flush=True)
        json.dump(results, open(a.out, "w"), indent=1)
    best = min(results, key=lambda r: r["loss"])
    env, rob, ch, loss, n = score(held, replay(held, best["cfg"], a.seeds, a.workers))
    ok = all(ch.values())
    print(f"best {best['cfg']} (fit {'PASS' if best['ok'] else 'fail'}, loss {best['loss']:.2f}) -> HELD-OUT {fmt(env, rob, ch)} || "
          f"{'PASS' if ok else 'fail'} loss {loss:.2f} | {n} pushes", flush=True)
    json.dump(dict(grid=results, best=best, held=dict(env=env, robot=rob, checks=ch, ok=ok, loss=loss, n=n)), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
