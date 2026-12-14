"""H1 test-stage sizing, user rule 12-12 (revised condition 3):
  exact McNemar on first goals, alpha 0.05, power 0.8, psi = the observed pair-disagreement rate (final coarse pass);
  smallest difference d = 0.20, EXCEPT the O-G comparison (best per-object s vs best global s) where O != G: d = the
  difference observed in the coarse pass (first-goal success, paired, the test's own metric; the all-goal difference is
  reported next to it); per unit N = max over its comparisons, clamped to [50, 150]; paired scenes, 1 replicate;
  arms pH / G / O / E, duplicate variants run once. Uses power_h1.n_required (simulated exact power).

    python3 sizing_h1.py CAMPAIGN... --sel selection.json [--out sizing.json]
"""
import argparse
import csv
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.expanduser("~/wt_vecenv")
sys.path.insert(0, os.path.join(ROOT, "scripts", "h1"))
sys.path.insert(0, os.path.join(ROOT, "ci_mpc_planner"))
import power_h1 as PW  # noqa: E402
import select_h1 as SEL  # noqa: E402
from ci_mpc_planner import h1_coarse as H1C  # noqa: E402

D_DEFAULT, N_MIN, N_MAX = 0.20, 50, 150


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("campaigns", nargs="+")
    ap.add_argument("--sel", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    sel = json.load(open(a.sel))
    seen = {}
    for camp in a.campaigns:
        rules = SEL.void_rules(camp)
        for f in glob.glob(os.path.join(camp, "runs", "*", "s*", "attempts.csv")):
            cfg, sd = f.split(os.sep)[-3], f.split(os.sep)[-2]
            u = SEL.unit_of(cfg)
            if u is None or any(r.search(cfg) for r in rules) or int(sd[1:]) not in SEL.tuning_seeds(u[0]):
                continue
            seen[(cfg, sd)] = f
    first = defaultdict(dict)
    allg = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for (cfg, sd), f in seen.items():
        o, g, v = SEL.unit_of(cfg)
        rep = re.search(r"r(\d)_", cfg).group(1) if cfg.startswith("OS_") else "0"
        for row in csv.DictReader(open(f)):
            s = row["success"] == "True"
            allg[(o, g)][v][0] += s
            allg[(o, g)][v][1] += 1
            if row["first_goal"] == "True":
                first[(o, g)].setdefault(v, {})[(sd, rep)] = s
    G, E = sel["global_fixed_s"]["best"], sel["two_scale"]["best"]
    tag = lambda p, x: None if x is None else p + H1C._tag(x)  # noqa: E731
    units, total = [], 0
    for lab, d in sel["per_unit"].items():
        key = (d["object"], d["mass_g"])
        arms = dict(pH="pH", G=tag("s", G), O=d["variant"], E=tag("e", E))
        u = dict(unit=lab, arms=arms, comps=[])
        for x, y in (("O", "G"), ("G", "pH"), ("E", "G")):
            vx, vy = arms[x], arms[y]
            if not vx or not vy or vx == vy:
                u["comps"].append(dict(pair=f"{x}-{y}", note="same variant: dropped" if vx and vx == vy else "arm missing"))
                continue
            A, B = first[key].get(vx, {}), first[key].get(vy, {})
            k = sorted(set(A) & set(B))
            if len(k) < 10:
                u["comps"].append(dict(pair=f"{x}-{y}", variants=f"{vx}-{vy}", note=f"{len(k)} paired first goals"))
                continue
            xa, yb = np.array([A[i] for i in k]), np.array([B[i] for i in k])
            psi = float(np.mean(xa != yb))
            d_first = abs(float(xa.mean() - yb.mean()))
            ga, gb = allg[key][vx], allg[key][vy]
            d_all = abs(ga[0] / ga[1] - gb[0] / gb[1])
            core = (x, y) == ("O", "G")
            dd = d_first if core else D_DEFAULT
            if dd < 1e-9:
                n = None                          # no observed difference: not detectable at any N -> the cap
            else:
                n = PW.n_required(max(psi, dd + 1e-6), 0.05, d=dd) if dd >= 0.02 else 10 ** 6
            u["comps"].append(dict(pair=f"{x}-{y}", variants=f"{vx}-{vy}", n_pairs=len(k), psi=psi, delta=dd,
                                   delta_rule="observed first-goal difference (core O-G)" if core else "20 pp",
                                   first_succ=(float(xa.mean()), float(yb.mean())), d_first=d_first, d_all_goals=d_all,
                                   n_required=n))
        req = [c["n_required"] if c["n_required"] is not None else N_MAX for c in u["comps"] if "n_required" in c]
        u["N_raw"] = max(req) if req else None
        u["N"] = None if u["N_raw"] is None else int(min(N_MAX, max(N_MIN, u["N_raw"])))
        u["n_arms"] = len({v for v in arms.values() if v})
        u["runs"] = (u["N"] or 0) * u["n_arms"]
        total += u["runs"]
        units.append(u)
    res = dict(rule="user 12-12: d 0.20 (core O-G: observed), power 0.8, alpha 0.05, exact McNemar first goals, "
                    "psi observed, N per unit = max, clamp [50, 150]", global_s=G, two_scale=E,
               provisional=sel.get("provisional"), units=units, total_runs=total)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    print(f"global s {G}, two-scale {E}{' (PROVISIONAL)' if sel.get('provisional') else ''}")
    for u in units:
        cs = "; ".join(f"{c['pair']} {c.get('variants', '')} " + (f"psi {c['psi']:.2f} d {c['delta']:.3f} (first "
                       f"{c['d_first']:.3f}, all {c['d_all_goals']:.3f}) -> {c['n_required']}" if "psi" in c else c["note"])
                       for c in u["comps"])
        print(f"{u['unit']:12s} arms {u['n_arms']} N {u['N']} (raw {u['N_raw']}) runs {u['runs']} | {cs}")
    print(f"total runs {total}")


if __name__ == "__main__":
    main()
