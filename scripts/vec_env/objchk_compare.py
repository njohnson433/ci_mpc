#!/usr/bin/env python3
"""Per-object closed-loop check: vec runs vs the owner's single-env runs of the same (config, layout).

    python objchk_compare.py --single DIR [DIR ...] --vec DIR [--out report.md]

DIR/<config>/s<layout>/attempts.csv (single-env: push_c3plus h1 stop-and-go; vec: sg_vec h1 layout). Per object:
goals reached / attempted (Wilson 95 %), first goal per layout (paired), time per reached goal, final position error,
and tip events per phase (s1_episode tip_events: first tilt > 0.3 rad per body and attempt, with its phase).
"""
import argparse
import collections
import csv
import glob
import json
import math
import os
import statistics as st


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load(dirs):
    R = {}
    for d in dirs:
        for f in glob.glob(os.path.join(os.path.expanduser(d), "*", "s*", "attempts.csv")):
            cfg, lay = f.split(os.sep)[-3], f.split(os.sep)[-2]
            R[(cfg, lay)] = list(csv.DictReader(open(f)))
    return R


def obj_of(cfg):
    return cfg.split("_", 2)[2] if cfg.startswith("OS_") else cfg


def summary(rows_by_run):
    att = [r for rows in rows_by_run.values() for r in rows]
    k = sum(r["success"] == "True" for r in att)
    first = {lay: next((r["success"] == "True" for r in rows if r["first_goal"] == "True"), None)
             for (_, lay), rows in rows_by_run.items()}
    t = [float(r["clock_end"]) for r in att if r["success"] == "True"]
    pe = [float(r["pos_err_final"]) for r in att]                 # mm in both (s1_episode attempt rows)
    tips = collections.Counter()
    tips_t = collections.Counter()
    for r in att:
        for e in json.loads(r.get("tip_events") or "[]"):
            tips[e["phase"]] += 1
            tips_t["target" if e.get("target") else "other"] += 1
    return dict(n=len(att), k=k, first=first, t_med=st.median(t) if t else float("nan"),
                pe_med=st.median(pe) if pe else float("nan"), tips=tips, tips_t=tips_t, runs=len(rows_by_run))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", nargs="+", required=True)
    ap.add_argument("--vec", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    S, V = load(a.single), load([a.vec])
    out = []
    keys = sorted(set(S) & set(V))
    objs = sorted({obj_of(c) for c, _ in keys})
    out.append(f"paired runs (config, layout) in both: {len(keys)}; single only {sorted(set(S) - set(V))}; "
               f"vec only {sorted(set(V) - set(S))}\n")
    out.append("| object | runs | goals reached: single | vec | first goal (paired layouts) single / vec / disagree | "
               "time per reached goal median single / vec | pos_err_final median single / vec |")
    out.append("|---|---|---|---|---|---|---|")
    tiprows = []
    for o in objs:
        ks = [k for k in keys if obj_of(k[0]) == o]
        s, v = summary({k: S[k] for k in ks}), summary({k: V[k] for k in ks})
        ls, hs = wilson(s["k"], s["n"])
        lv, hv = wilson(v["k"], v["n"])
        lays = sorted(set(s["first"]) & set(v["first"]))
        fs = sum(bool(s["first"][x]) for x in lays)
        fv = sum(bool(v["first"][x]) for x in lays)
        dis = sum(bool(s["first"][x]) != bool(v["first"][x]) for x in lays)
        out.append(f"| {o} | {len(ks)} | {s['k']}/{s['n']} = {s['k'] / max(s['n'], 1):.0%} [{ls:.0%}, {hs:.0%}] | "
                   f"{v['k']}/{v['n']} = {v['k'] / max(v['n'], 1):.0%} [{lv:.0%}, {hv:.0%}] | {fs}/{len(lays)} / "
                   f"{fv}/{len(lays)} / {dis} | {s['t_med']:.1f} / {v['t_med']:.1f} s | {s['pe_med']:.2f} / "
                   f"{v['pe_med']:.2f} mm |")
        ph = sorted(set(s["tips"]) | set(v["tips"]))
        tiprows.append(f"| {o} | {sum(s['tips'].values())} ({s['tips_t']['target']} target) | "
                       f"{sum(v['tips'].values())} ({v['tips_t']['target']} target) | "
                       + ", ".join(f"{p} {s['tips'][p]}/{v['tips'][p]}" for p in ph) + " |")
    out.append("\nTip events (s1_episode tip_events: first tilt > 0.3 rad per body and attempt), single-env / vec:\n")
    out.append("| object | single-env | vec | per phase single/vec |")
    out.append("|---|---|---|---|")
    out += tiprows
    txt = "\n".join(out)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
