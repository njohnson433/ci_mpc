#!/usr/bin/env python3
"""What would the rollout-scored high level plan? (planner integration, 2026-12-08)

Replays logged Isaac declutter decisions (summary.json declutter.states[k]: every pin at decision time; the failed
pushes before it as the avoid list, as push_c3plus.declutter_plan builds them) through
  old  declutter.plan_push (as run; checked against the logged choice)
  new  declutter_rollout.plan_push_rollout (top-K of the same candidates, hard path_clear off, re-scored on the
       multi-pin rollout's predicted end state + w_shove per mm of predicted neighbour displacement)
and reports per decision: same choice?, straight path through another pin?, min sweep gap, push length, and for BOTH
choices the rollout's predicted pins left and neighbour displacement (same model, so the comparison is fair to old).
--seq: from each run's FIRST state, plan a whole sequence with each planner, applying the rollout's predicted end
state after every push (<= 10 pushes): pushes, predicted final graspable, total predicted shove.

    DECLUTTER_REACH_MAP=ci_mpc_planner/config/reach_map_pin.npz \\
    python3 scripts/sim/multi_pin/plan_replay.py --runs 'GLOB' [--max 200] [--seed 0] [--K 12] [--w-shove 10] [--seq] [--reaim]
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(R, "ci_mpc_planner"))
from ci_mpc_planner import declutter as D  # noqa: E402
from ci_mpc_planner import declutter_rollout as DR  # noqa: E402

G = D.Gripper(margin=0.012)
REG = (0.30, 0.70, -0.30, 0.30)
TABLE_Z = 0.2
TIP_R = 0.0031


def sweep_gap(i, P, t, step=0.002):
    n = max(2, int(np.linalg.norm(np.asarray(t[:2]) - P[i][:2]) / step) + 1)
    return min(D.min_pin_dist(i, P[:i] + [(1 - a) * P[i] + a * np.asarray(t)] + P[i + 1:]) for a in np.linspace(0, 1, n)[1:])


def kw_for(P, Z, avoid):
    movable = [i for i, p in enumerate(P) if REG[0] <= p[0] <= REG[1] and REG[2] <= p[1] <= REG[3]
               and (Z is None or Z[i] - TABLE_Z > -0.01)]
    return dict(reach=((REG[0], REG[1]), (REG[2], REG[3])), movable=movable, tool_r=TIP_R, avoid=avoid)


REAIM = False


def judge(P, pu):
    """same-model outcome of a chosen push: predicted pins left, predicted neighbour shove, path facts."""
    ri = {}
    Pp = DR.predict(P, pu.pin, pu.target, TIP_R, reaim=REAIM, info=ri)
    left = sum(1 for ok in D.graspable(Pp, G) if not ok)
    shove = 1e3 * sum(float(np.linalg.norm(Pp[j][:2] - P[j][:2])) for j in range(len(P)) if j != pu.pin)
    gap = sweep_gap(pu.pin, P, pu.target)
    miss = 1e3 * float(np.linalg.norm(Pp[pu.pin][:2] - np.asarray(pu.target[:2])))
    return dict(pin=pu.pin, target=np.asarray(pu.target).tolist(), left=left, shove=shove, gap=gap, cross=gap <= 1e-6, miss=miss,
                L=float(np.linalg.norm(np.asarray(pu.target[:2]) - P[pu.pin][:2])), lifts=ri.get("lifts", 0)), Pp


def decisions(a):
    cand = []
    for f in sorted(glob.glob(os.path.join(a.runs, "summary.json"))):
        try:
            S = json.load(open(f))["declutter"]
        except (OSError, ValueError, KeyError):
            continue
        for k, p in enumerate(S.get("pushes", [])):
            if k < len(S.get("states", [])) and "poses" in S["states"][k]:
                cand.append((f, k))
    np.random.default_rng(a.seed).shuffle(cand)
    return cand[:a.max]


def run_decisions(a):
    rows, t0 = [], time.time()
    for n_, (f, k) in enumerate(decisions(a)):
        S = json.load(open(f))["declutter"]
        st, pu = S["states"][k], S["pushes"]
        P = [np.array(x, float) for x in st["poses"]]
        avoid = [(e["pin"], e["target"][:2]) for e in pu[:k] if not e.get("success")]
        kw = kw_for(P, st.get("z"), avoid)
        old = D.plan_push(P, G, **kw)
        info = {}
        new = DR.plan_push_rollout(P, G, K=a.K, w_shove=a.w_shove, w_miss=a.w_miss, info=info, reaim=a.reaim, w_lift=a.w_lift, **kw)
        if old is None or new is None:
            continue
        jo, _ = judge(P, old)
        jn, _ = judge(P, new)
        logged = pu[k]
        rows.append(dict(f=f, k=k, logged_match=bool(old.pin == logged["pin"] and np.allclose(old.target[:2], logged["target"][:2], atol=1e-6)),
                         same=bool(old.pin == new.pin and np.allclose(old.target[:2], new.target[:2], atol=1e-6)),
                         old=jo, new=jn, n_valid=info.get("n_valid")))
        if (n_ + 1) % 25 == 0:
            print(f"  {n_ + 1}  {(time.time() - t0) / 60:.1f} min", flush=True)
    return rows


def report_decisions(rows):
    n = len(rows)
    print(f"\ndecisions {n}; old planner reproduces the logged choice in {np.mean([r['logged_match'] for r in rows]):.2f}")
    print(f"new planner picks a different push in {1 - np.mean([r['same'] for r in rows]):.2f}")
    for k in ("old", "new"):
        X = [r[k] for r in rows]
        print(f"  {k}: path through a pin {np.mean([x['cross'] for x in X]):.2f}; sweep gap < 4 mm {np.mean([x['gap'] < 0.004 for x in X]):.2f}; "
              f"length median {1e3 * np.median([x['L'] for x in X]):.0f} mm; predicted pins left mean {np.mean([x['left'] for x in X]):.2f}; "
              f"predicted neighbour shove mean {np.mean([x['shove'] for x in X]):.1f} mm (median {np.median([x['shove'] for x in X]):.1f}, "
              f"> 3 mm {np.mean([x['shove'] > 3 for x in X]):.2f}); predicted miss of target median {np.median([x['miss'] for x in X]):.1f} mm, "
              f"> 10 mm {np.mean([x['miss'] > 10 for x in X]):.2f}; lifts mean {np.mean([x.get('lifts', 0) for x in X]):.2f}")


def run_seq(a):
    seen, rows = set(), []
    for f, _ in decisions(argparse.Namespace(**{**vars(a), "max": 10 ** 9})):
        if f in seen:
            continue
        seen.add(f)
        S = json.load(open(f))["declutter"]
        P0 = [np.array(x, float) for x in S["states"][0]["poses"]]
        res = {}
        for name in ("old", "new"):
            P, n_p, shove, gap_min, cross = list(P0), 0, 0.0, np.inf, 0
            while n_p < 10:
                kw = kw_for(P, None, [])
                pu = D.plan_push(P, G, **kw) if name == "old" else DR.plan_push_rollout(P, G, K=a.K, w_shove=a.w_shove, w_miss=a.w_miss, reaim=a.reaim, w_lift=a.w_lift, **kw)
                if pu is None:
                    break
                j, Pp = judge(P, pu)
                shove += j["shove"]
                gap_min = min(gap_min, j["gap"])
                cross += j["cross"]
                P = Pp
                n_p += 1
            res[name] = dict(pushes=n_p, graspable=sum(D.graspable(P, G)), n=len(P), shove=shove, cross=cross)
        rows.append(dict(f=f, **res))
        print(f"  {len(rows)} {os.path.basename(os.path.dirname(os.path.dirname(f)))}/{os.path.basename(os.path.dirname(f))}: "
              f"old {res['old']['pushes']} pushes {res['old']['graspable']}/{res['old']['n']} shove {res['old']['shove']:.0f} mm | "
              f"new {res['new']['pushes']} pushes {res['new']['graspable']}/{res['new']['n']} shove {res['new']['shove']:.0f} mm", flush=True)
        if len(rows) >= a.max:
            break
    return rows


def report_seq(rows):
    print(f"\nscenes {len(rows)} (sequences from the first state, predicted end states applied)")
    for k in ("old", "new"):
        X = [r[k] for r in rows]
        print(f"  {k}: pushes mean {np.mean([x['pushes'] for x in X]):.2f}; all graspable (predicted) {np.mean([x['graspable'] == x['n'] for x in X]):.2f}; "
              f"graspable mean {np.mean([x['graspable'] for x in X]):.2f}; crossing pushes / scene {np.mean([x['cross'] for x in X]):.2f}; "
              f"total predicted shove mean {np.mean([x['shove'] for x in X]):.0f} mm")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--max", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--w-shove", type=float, default=10.0)
    ap.add_argument("--w-miss", type=float, default=5.0)
    ap.add_argument("--seq", action="store_true")
    ap.add_argument("--reaim", action="store_true", help="closed-loop re-aiming push (rollout_reaim) for scoring AND judging")
    ap.add_argument("--w-lift", type=float, default=0.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    global REAIM
    REAIM = a.reaim
    rows = run_seq(a) if a.seq else run_decisions(a)
    if a.out:
        json.dump(rows, open(a.out, "w"), default=float)
    (report_seq if a.seq else report_decisions)(rows)


if __name__ == "__main__":
    main()
