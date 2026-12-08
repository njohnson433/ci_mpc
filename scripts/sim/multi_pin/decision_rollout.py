#!/usr/bin/env python3
"""Step B of the planner integration (2026-12-08): does a multi-pin rollout of the PLANNED push predict its outcome?

For logged Isaac declutter decisions (summary.json declutter.states[k].poses = every pin at decision time,
pushes[k] = chosen pin + target), roll out the primitive the plan implies in the multi-pin model of step A
(rollout_validate.py): tip starts 1 mm behind the pushed pin's outline opposite the push direction, at push height,
then moves straight along the push direction for the push length (+ the back offset) at 1 mm / 50 ms. Actual outcome =
the poses at the next decision (states[k + 1]): neighbour displacement, graspable count, pushed pin end pose.
Predictors of "a neighbour was shoved > 3 mm":
  rollout   max predicted neighbour displacement
  geometry  minus the min footprint gap along the straight sweep (declutter.min_pin_dist; what path_clear sees)
Also: predicted vs actual graspable change; reached (pushes[k].success) vs predicted pushed-pin end error.

    python3 scripts/sim/multi_pin/decision_rollout.py --runs 'GLOB' [--max 300] [--seed 0] [--out f.json]
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rollout_validate as RV  # noqa: E402
from ci_mpc_planner import declutter as D  # noqa: E402
from ci_mpc_planner import declutter_rollout as DR  # noqa: E402

Z_PUSH, TIP_R, STEP = 0.008, 0.0031, 0.001


def primitive(pose, target):
    """planned tip path (T, 3) for pushing the pin at `pose` straight to `target`."""
    p, t = np.asarray(pose[:2]), np.asarray(target[:2])
    L = float(np.linalg.norm(t - p))
    d = (t - p) / max(L, 1e-9)
    V = np.concatenate(D.pin_polys(tuple(pose)))
    back = float(((V - p) @ d).min())                     # <= 0: the outline's extent behind the centre
    start = p + d * (back - TIP_R - 0.001)
    n = max(2, int(round((L + 0.001) / STEP)) + 1)
    s = np.linspace(0.0, L + 0.001, n)
    return np.c_[start[0] + s * d[0], start[1] + s * d[1], np.full(n, Z_PUSH)]


def sweep_gap(i, P, t, step=0.002):
    n = max(2, int(np.linalg.norm(np.asarray(t[:2]) - P[i][:2]) / step) + 1)
    return min(D.min_pin_dist(i, P[:i] + [(1 - a) * P[i] + a * np.asarray(t)] + P[i + 1:]) for a in np.linspace(0, 1, n)[1:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--max", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--reaim", action="store_true", help="predict with declutter_rollout.rollout_reaim (closed-loop re-aiming push)")
    a = ap.parse_args()
    cand = []
    for f in sorted(glob.glob(os.path.join(a.runs, "summary.json"))):
        try:
            S = json.load(open(f))["declutter"]
        except (OSError, ValueError, KeyError):
            continue
        st, pu = S.get("states", []), S.get("pushes", [])
        for k, p in enumerate(pu):
            if k + 1 < len(st) and "poses" in st[k] and "poses" in st[k + 1] and len(st[k]["poses"]) == len(st[k + 1]["poses"]):
                cand.append((f, k))
    np.random.default_rng(a.seed).shuffle(cand)
    cand = cand[:a.max]
    print(f"{len(cand)} decisions")
    g = D.Gripper(margin=0.012)
    facs, res, t0 = {}, [], time.time()
    for n_, (f, k) in enumerate(cand):
        S = json.load(open(f))["declutter"]
        P0 = [np.array(x, float) for x in S["states"][k]["poses"]]
        P1 = [np.array(x, float) for x in S["states"][k + 1]["poses"]]
        pu = S["pushes"][k]
        i, t = pu["pin"], np.array(pu["target"], float)
        order = [i] + [j for j in range(len(P0)) if j != i]          # pushed pin = body 0 of the model
        n = len(P0)
        if n not in facs:
            facs[n] = RV.model(n)
        ri = {}
        if a.reaim:
            Ppred = DR.predict(P0, i, t, reaim=True, info=ri)
        else:
            tip = primitive(P0[i], t)
            Pm = RV.rollout(*facs[n], np.array([P0[j] for j in order]), tip)
            Ppred = [None] * n
            for b, j in enumerate(order):
                Ppred[j] = Pm[b]
        nb = [j for j in range(n) if j != i]
        act = [float(np.linalg.norm(P1[j][:2] - P0[j][:2])) for j in nb]
        prd = [float(np.linalg.norm(Ppred[j][:2] - P0[j][:2])) for j in nb]
        teleport = P0[:i] + [t] + P0[i + 1:]
        res.append(dict(f=f, k=k, L=float(np.linalg.norm(t[:2] - P0[i][:2])), success=bool(pu.get("success")),
                        nb_act=act, nb_pred=prd, gap=float(sweep_gap(i, P0, t)),
                        gr0=int(sum(D.graspable(P0, g))), gr1=int(sum(D.graspable(P1, g))),
                        gr_pred=int(sum(D.graspable(Ppred, g))), gr_tele=int(sum(D.graspable(teleport, g))),
                        end_err_pred=float(np.linalg.norm(Ppred[i][:2] - t[:2])),
                        end_err_act=float(np.linalg.norm(P1[i][:2] - t[:2])),
                        pred_vs_act=float(np.linalg.norm(Ppred[i][:2] - P1[i][:2])), lifts=ri.get("lifts", 0),
                        reached_pred=ri.get("reached")))
        if (n_ + 1) % 50 == 0:
            print(f"  {n_ + 1}/{len(cand)}  {(time.time() - t0) / 60:.1f} min", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"))
    report(res)


def report(res):
    shv = np.array([max(x["nb_act"]) > RV.SHOVE for x in res])
    roll = np.array([max(x["nb_pred"]) for x in res])
    geo = -np.array([x["gap"] for x in res])
    L = np.array([x["L"] for x in res])
    print(f"\ndecisions {len(res)}; with a neighbour shoved > 3 mm: {shv.sum()} ({shv.mean():.2f})")
    for name, sc in (("rollout max nb displacement", roll), ("geometry -sweep gap", geo), ("push length", L)):
        print(f"  AUC {name:28s} {RV.auc(list(sc[shv]), list(sc[~shv])):.2f}")
    A = np.concatenate([x["nb_act"] for x in res])
    Pr = np.concatenate([x["nb_pred"] for x in res])
    print(f"  per neighbour: corr(actual, predicted) {np.corrcoef(A, Pr)[0, 1]:.2f}; AUC {RV.auc(list(Pr[A > RV.SHOVE]), list(Pr[A <= RV.SHOVE])):.2f}")
    d_act = np.array([x["gr1"] - x["gr0"] for x in res])
    d_pred = np.array([x["gr_pred"] - x["gr0"] for x in res])
    d_tele = np.array([x["gr_tele"] - x["gr0"] for x in res])
    print(f"  graspable change: actual mean {d_act.mean():+.2f}; rollout predicted {d_pred.mean():+.2f} (exact match "
          f"{(d_pred == d_act).mean():.2f}, corr {np.corrcoef(d_act, d_pred)[0, 1]:.2f}); teleport {d_tele.mean():+.2f} "
          f"(exact {(d_tele == d_act).mean():.2f}, corr {np.corrcoef(d_act, d_tele)[0, 1]:.2f})")
    print(f"  pins lost (actual change < 0): {(d_act < 0).sum()}; rollout predicted a loss in {((d_pred < 0) & (d_act < 0)).sum()}, "
          f"teleport in {((d_tele < 0) & (d_act < 0)).sum()}")
    s = np.array([x["success"] for x in res])
    e = np.array([x["end_err_pred"] for x in res])
    print(f"  reached {s.mean():.2f}; AUC(predicted end error -> NOT reached) {RV.auc(list(e[~s]), list(e[s])):.2f}; "
          f"pushed pin end pose predicted vs actual median {1e3 * np.median([x['pred_vs_act'] for x in res]):.1f} mm")


if __name__ == "__main__":
    main()
