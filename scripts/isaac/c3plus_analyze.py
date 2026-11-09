#!/usr/bin/env python3
"""Summarize an Isaac C3+ batch (scripts/isaac/c3plus_batch.py output dir).

    python3 scripts/isaac/c3plus_analyze.py ~/ci_mpc_runs/isaac_c3plus/val_aq

Per config (all seeds x goals): success, mean time (timeouts count as the timeout), how failures end (final position /
yaw error: "stall" = yaw done (< 0.05 rad) but position > 5 mm), repositions and C3 share per goal, plan latency in sim
time (solve_sim), and, where logged (dec_contact), the ADMM projection decision per round: mean share of horizon
knots projected to pusher contact, and the rate at which the knot-0 decision flips between round 1 and the last round,
split by distance to the goal (< 3 cm = endgame).
Clutter runs (results[].clutter, D+clutter): per goal the largest clutter displacement; share of goals that moved any
item > 1 cm / > 5 cm, median and max displacement, success with vs without a > 1 cm shove.
Writes <dir>/analysis.md.
"""
import json
import os
import sys

import numpy as np


def main(d):
    d = os.path.expanduser(d)
    jobs = json.load(open(os.path.join(d, "jobs.json")))
    lines = []

    def out(s=""):
        print(s)
        lines.append(s)

    out(f"# {d}\n")
    out("| config | runs | success | mean time s | fail: stall / other | fail pos err mm (med) | repos/goal | c3 share | "
        "latency ms med (p90) |")
    out("|---|---|---|---|---|---|---|---|---|")
    dec_rows, clutter_rows = [], []
    for c in jobs:
        res, L, nrun = [], [], 0
        for sd in sorted(os.listdir(os.path.join(d, c))) if os.path.isdir(os.path.join(d, c)) else []:
            rd = os.path.join(d, c, sd)
            if not os.path.exists(os.path.join(rd, "summary.json")):
                continue
            nrun += 1
            res += json.load(open(os.path.join(rd, "summary.json")))["results"]
            L += [json.loads(x) for x in open(os.path.join(rd, "log.jsonl"))]
        if not res:
            continue
        succ = np.array([r["success"] for r in res], float)
        tm = np.array([r["time"] for r in res])
        fails = [r for r in res if not r["success"]]
        stall = sum(r["ang_err"] < 0.05 and r["pos_err"] > 0.005 for r in fails)
        fpe = np.median([r["pos_err"] for r in fails]) * 1e3 if fails else np.nan
        modes = {}
        for x in L:
            modes.setdefault(x["goal"], []).append(x["mode"])
        # repositions per (run, goal) are not separable without the run id: use transitions in the run order
        rep = sum(a == "c3" and b == "repos" for a, b in zip([x["mode"] for x in L][:-1], [x["mode"] for x in L][1:]))
        c3s = np.mean([x["mode"] == "c3" for x in L])
        lat = np.array([x["solve_sim"] for x in L if x.get("solve_sim")]) * 1e3
        out(f"| {c} | {nrun} | {succ.mean():.2f} ({int(succ.sum())}/{len(succ)}) | {tm.mean():.1f} | {stall} / "
            f"{len(fails) - stall} | {fpe:.1f} | {rep / len(res):.1f} | {c3s:.2f} | {np.median(lat):.0f} "
            f"({np.percentile(lat, 90):.0f}) |")
        cl = [r for r in res if r.get("clutter")]
        if cl:
            dm = np.array([max(c["d"] for c in r["clutter"]) for r in cl]) * 1e3
            mv = dm > 10
            s_mv = np.mean([r["success"] for r, m in zip(cl, mv) if m]) if mv.any() else np.nan
            s_st = np.mean([r["success"] for r, m in zip(cl, mv) if not m]) if (~mv).any() else np.nan
            clutter_rows.append(f"| {c} | {len(cl)} | {mv.mean():.2f} | {(dm > 50).mean():.2f} | {np.median(dm):.0f} | "
                                f"{dm.max():.0f} | {s_mv:.2f} ({int(mv.sum())}) | {s_st:.2f} ({int((~mv).sum())}) |")
        D = [x for x in L if x.get("dec_contact") and x["mode"] == "c3"]
        for name, sel in (("all", D), ("endgame <3cm", [x for x in D if x["pos_err"] < 0.03]),
                          ("far >=3cm", [x for x in D if x["pos_err"] >= 0.03])):
            if not sel:
                continue
            dc = np.array([x["dec_contact"] for x in sel])
            k0 = np.array([x["dec_k0"] for x in sel])
            flip = np.mean(k0[:, 0] != k0[:, -1]) if k0.shape[1] > 1 else np.nan
            c2n = np.mean(k0[:, 0] & ~k0[:, -1]) if k0.shape[1] > 1 else np.nan
            dec_rows.append(f"| {c} | {name} | {len(sel)} | {' / '.join(f'{v:.2f}' for v in dc.mean(0))} | "
                            f"{' / '.join(f'{v:.2f}' for v in k0.mean(0))} | {flip:.2f} | {c2n:.2f} |")
    if clutter_rows:
        out("\nClutter disturbance (largest item displacement per goal, mm):\n")
        out("| config | goals | moved >1 cm | moved >5 cm | median | max | success if moved (n) | success if not (n) |")
        out("|---|---|---|---|---|---|---|---|")
        for r in clutter_rows:
            out(r)
    if dec_rows:
        out("\nADMM projection decision per round (C3 mode replans with logging):\n")
        out("| config | subset | replans | contact share of knots per round | knot-0 contact per round | "
            "knot-0 flip r1->last | of which contact->no |")
        out("|---|---|---|---|---|---|---|")
        for r in dec_rows:
            out(r)
    open(os.path.join(d, "analysis.md"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
