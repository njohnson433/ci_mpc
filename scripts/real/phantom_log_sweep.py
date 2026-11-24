#!/usr/bin/env python3
"""When do C3+ plans claim pin motion that does not happen? Sweep over all robot pin pushes (2026-11-24).

Uses plan_vs_actual.load / compare (every logged C3 plan's 0.9 s horizon vs the tracked pin and measured tip at the
same times). Per plan, along pin -> goal:
  phantom  = planned pin travel > 2 mm and actual < 1 mm
  honest   = planned > 2 mm and actual >= 1 mm
  idle     = planned <= 2 mm
Breakdowns: gap tip - pin outline, side of the tip (cos of pin->tip vs goal->pin: +1 = directly behind), ForceAdapt
on / off, time since the push started, ADMM count, executor; plus, per push, how the stall ended (if it did).

  phantom_log_sweep.py [RUN_DIR ...]    (default: every ~/ci_mpc_runs/real/mpc_free/pinpush_*)
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan_vs_actual as PVA  # noqa: E402


def cfg(pdir):
    try:
        A = json.load(open(os.path.join(pdir, "summary.json")))["args"]
    except Exception:                                            # noqa: BLE001
        return None
    return dict(admm=A.get("admm"), ffa=A.get("ff_adapt", "off"), ff=A.get("ff_force", "off"),
                exe=A.get("executor", "c3plus"), N=A.get("N"), mass=A.get("mass"))


def main():
    runs = sys.argv[1:] or sorted(glob.glob(os.path.expanduser("~/ci_mpc_runs/real/mpc_free/pinpush_*")))
    rows, pushes = [], []
    for run in runs:
        for pdir in sorted(glob.glob(os.path.join(run, "push_*"))):
            if not os.path.exists(os.path.join(pdir, "dash.jsonl")):
                continue
            C = cfg(pdir)
            if C is None or C["mass"] is None:
                continue
            try:
                S, P, goal = PVA.load(pdir)
            except Exception:                                    # noqa: BLE001
                continue
            if len(S) < 20 or not P or goal is None:
                continue
            t0 = S[0, 0]
            R = PVA.compare(S, P, goal)
            for r in R:
                a0 = PVA.at(S, r["t"])
                v = a0[3:5] - a0[:2]
                side = float(-v @ r["u"] / (np.linalg.norm(v) + 1e-9))      # +1: tip behind the pin w.r.t. the goal
                pp, ap = 1e3 * r["plan_pin"] @ r["u"], 1e3 * r["act_pin"] @ r["u"]
                rows.append(dict(run=os.path.basename(run), push=pdir, t=r["t"] - t0, gap=1e3 * r["gap"], side=side,
                                 pp=pp, ap=ap, pt=1e3 * r["plan_tip"] @ r["u"], at=1e3 * r["act_tip"] @ r["u"], **C))
            if R:
                pin_net = 1e3 * float(np.linalg.norm(S[-1, 1:3] - S[0, 1:3]))
                pushes.append(dict(push=pdir, n=len(R), pin_net=pin_net, dur=S[-1, 0] - t0, **C))
    if not rows:
        print("no plans")
        return
    g = lambda k, M=None: np.array([r[k] for r in rows])[M if M is not None else slice(None)]  # noqa: E731
    pp, ap = g("pp"), g("ap")
    ph = (pp > 2) & (ap < 1)
    ho = (pp > 2) & (ap >= 1)
    idle = pp <= 2
    runs_ = sorted(set(g("run")))
    print(f"{len(rows)} C3 plans, {len(pushes)} pushes, {len(runs_)} runs ({runs_[0]} .. {runs_[-1]})")
    print(f"all plans: phantom {ph.mean():.0%} | honest {ho.mean():.0%} | idle (planned <= 2 mm) {idle.mean():.0%}; "
          f"planned pin travel median {np.median(pp):.2f} mm, actual {np.median(ap):.2f} mm")

    def table(name, keyf, bins):
        print(f"\n{name}: n | phantom | honest | idle | planned pin | actual pin | planned tip | actual tip  (medians, mm / 0.9 s)")
        for lab, f in bins:
            M = np.array([f(keyf(r)) for r in rows])
            if M.sum() < 20:
                continue
            print(f"  {lab:>22} {M.sum():6d} | {ph[M].mean():5.0%} | {ho[M].mean():5.0%} | {idle[M].mean():5.0%} | "
                  f"{np.median(pp[M]):5.2f} | {np.median(ap[M]):5.2f} | {np.median(g('pt', M)):5.2f} | {np.median(g('at', M)):5.2f}")

    table("by gap tip - pin outline [mm]", lambda r: r["gap"],
          [("< -1 (overlap)", lambda v: v < -1), ("-1 .. 1 (contact)", lambda v: -1 <= v < 1), ("1 .. 3", lambda v: 1 <= v < 3),
           ("3 .. 6", lambda v: 3 <= v < 6), ("6 .. 15", lambda v: 6 <= v < 15), (">= 15", lambda v: v >= 15)])
    near = lambda r: r["gap"] < 6                              # noqa: E731
    table("near the pin (gap < 6 mm), by side (cos)", lambda r: (near(r), r["side"]),
          [("behind (> 0.7)", lambda v: v[0] and v[1] > 0.7), ("oblique (0.3 .. 0.7)", lambda v: v[0] and 0.3 <= v[1] <= 0.7),
           ("beside (-0.3 .. 0.3)", lambda v: v[0] and -0.3 <= v[1] < 0.3), ("in front (< -0.3)", lambda v: v[0] and v[1] < -0.3)])
    table("near + behind, by ForceAdapt", lambda r: (near(r) and r["side"] > 0.7, r["ffa"]),
          [("ffa off", lambda v: v[0] and v[1] != "on"), ("ffa on", lambda v: v[0] and v[1] == "on")])
    table("near + behind, by ADMM rounds", lambda r: (near(r) and r["side"] > 0.7, r["admm"]),
          [(f"admm {k}", (lambda k: lambda v: v[0] and v[1] == k)(k)) for k in sorted(set(g("admm")) - {None})])
    table("near + behind, by time since push start [s]", lambda r: (near(r) and r["side"] > 0.7, r["t"]),
          [("< 5", lambda v: v[0] and v[1] < 5), ("5 .. 15", lambda v: v[0] and 5 <= v[1] < 15),
           ("15 .. 30", lambda v: v[0] and 15 <= v[1] < 30), (">= 30", lambda v: v[0] and v[1] >= 30)])
    # what does the plan do with its pusher when it claims pin motion? (near + behind + phantom)
    M = np.array([near(r) and r["side"] > 0.7 for r in rows]) & ph
    if M.sum():
        pt_, pp_ = g("pt", M), pp[M]
        print(f"\nphantom plans near + behind the pin (n={M.sum()}): planned tip / planned pin travel median "
              f"{np.median(pt_ / pp_):.2f}; planned tip travel < 1 mm in {np.mean(pt_ < 1):.0%}, backwards in "
              f"{np.mean(pt_ < 0):.0%}; planned pin travel > planned tip travel in {np.mean(pp_ > pt_):.0%}")
        print("  (a pusher in contact can only push the pin as far as it moves itself: pin > tip is impossible "
              "without another force)")
    per = {}
    for r, f in zip(rows, ph):
        per.setdefault(r["run"], []).append(f)
    print("\nphantom share per run: " + ", ".join(f"{k} {np.mean(v):.0%} ({len(v)})" for k, v in sorted(per.items())))


if __name__ == "__main__":
    main()
