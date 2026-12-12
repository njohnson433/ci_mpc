#!/usr/bin/env python3
"""H1 test-stage power calculation (user 12-12): McNemar (exact, two-sided) on first-goal success, paired by scene,
alpha 0.05, power 0.8, smallest difference 15 percentage points; discordant-pair share psi of each contender pair
estimated from the coarse pass (first goals, paired by (scene, replicate)).

    python3 scripts/h1/power_h1.py CAMPAIGN... --sel sel.json [--out power.json]

sel.json = scripts/h1/select_h1.py --out. Contenders per unit (object / cube mass): pH (part scale), G (best global
fixed s), O (best per-object s), E (best two-scale). Comparisons per unit (fixed here, before the test stage):
  O vs G (does the best s depend on the object), G vs pH (fixed s vs part scale), E vs G (two-scale vs fixed s);
a comparison whose two arms are the same variant is dropped (nothing to test, arm run once). N per unit = the largest
required N over its comparisons; with --bonferroni the per-unit alpha is split over its comparisons.
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import binom

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
import select_h1 as SEL  # noqa: E402
from ci_mpc_planner import h1_coarse as H1C  # noqa: E402

DELTA, POWER = 0.15, 0.8


def power_exact(n, psi, d, alpha, sims=20000, seed=0):
    p10, p01 = (psi + d) / 2, (psi - d) / 2
    x = np.random.default_rng(seed).multinomial(n, [p10, p01, 1 - psi], size=sims)
    b, c = x[:, 0], x[:, 1]
    m = b + c
    p = np.minimum(1, 2 * binom.cdf(np.minimum(b, c), np.maximum(m, 1), 0.5))
    p[m == 0] = 1
    return float(np.mean(p < alpha))


def n_required(psi, alpha, d=DELTA):
    """smallest n (step 1 after a Connor start) with simulated exact-McNemar power >= 0.8."""
    if psi <= d:
        psi = d + 1e-6                        # a 15 pp difference needs at least 15 % discordant scenes
    from scipy.stats import norm
    za, zb = norm.ppf(1 - alpha / 2), norm.ppf(POWER)
    n = max(10, math.ceil((za * math.sqrt(psi) + zb * math.sqrt(psi - d * d)) ** 2 / d ** 2) - 10)
    while power_exact(n, psi, d, alpha) < POWER:
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("campaigns", nargs="+")
    ap.add_argument("--sel", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    sel = json.load(open(a.sel))
    first = defaultdict(dict)                 # (object, mass) -> variant -> {(seed, rep): success}
    seen = {}
    for camp in a.campaigns:
        rules = SEL.void_rules(camp)
        for f in glob.glob(os.path.join(camp, "runs", "*", "s*", "attempts.csv")):
            cfg, sd = f.split(os.sep)[-3], f.split(os.sep)[-2]
            u = SEL.unit_of(cfg)
            if u is None or any(r.search(cfg) for r in rules) or int(sd[1:]) not in SEL.tuning_seeds(u[0]):
                continue
            seen[(cfg, sd)] = f                   # later campaigns replace earlier runs
    for (cfg, sd), f in seen.items():
        o, g, v = SEL.unit_of(cfg)
        rep = re.search(r"r(\d)_", cfg).group(1) if cfg.startswith("OS_") else "0"
        for row in csv.DictReader(open(f)):
            if row["first_goal"] == "True":
                first[(o, g)].setdefault(v, {})[(sd, rep)] = row["success"] == "True"
    G = sel["global_fixed_s"]["best"]
    E = sel["two_scale"]["best"]
    tag = lambda p, x: None if x is None else p + H1C._tag(x)  # noqa: E731
    rows, total_runs, total_runs_b, tot15, tot15b = [], 0, 0, 0, 0
    for lab, d in sel["per_unit"].items():
        key = (d["object"], d["mass_g"])
        arms = dict(pH="pH", G=tag("s", G), O=d["variant"], E=tag("e", E))
        comps = [("O", "G"), ("G", "pH"), ("E", "G")]
        out = dict(unit=lab, arms=arms, comps=[])
        live = [c for c in comps if arms[c[0]] and arms[c[1]] and arms[c[0]] != arms[c[1]]]
        alpha_b = 0.05 / max(1, len(live))
        for x, y in comps:
            vx, vy = arms[x], arms[y]
            if not vx or not vy:
                out["comps"].append(dict(pair=f"{x}-{y}", note="arm not selected yet"))
                continue
            if vx == vy:
                out["comps"].append(dict(pair=f"{x}-{y}", note=f"same variant {vx}: dropped"))
                continue
            A, B = first[key].get(vx, {}), first[key].get(vy, {})
            k = sorted(set(A) & set(B))
            if len(k) < 10:
                out["comps"].append(dict(pair=f"{x}-{y}", note=f"{len(k)} paired first goals: too few"))
                continue
            xa = np.array([A[i] for i in k])
            yb = np.array([B[i] for i in k])
            psi = float(np.mean(xa != yb))
            # psi at the design difference: keep the opposite-direction discordance min(b, c), shrink the rest to 15 pp
            b_, c_ = float(np.mean(xa & ~yb)), float(np.mean(~xa & yb))
            psi15 = min(psi, 2 * min(b_, c_) + DELTA)
            out["comps"].append(dict(pair=f"{x}-{y}", variants=f"{vx}-{vy}", n_pairs=len(k), psi=psi, psi15=psi15,
                                     succ=(float(xa.mean()), float(yb.mean())), n=n_required(psi, 0.05),
                                     n_bonf=n_required(psi, alpha_b), n15=n_required(psi15, 0.05),
                                     n15_bonf=n_required(psi15, alpha_b)))
        ns = [c["n"] for c in out["comps"] if "n" in c]
        nb = [c["n_bonf"] for c in out["comps"] if "n_bonf" in c]
        out["N"] = max(ns) if ns else None
        n15 = [c["n15"] for c in out["comps"] if "n15" in c]
        n15b = [c["n15_bonf"] for c in out["comps"] if "n15_bonf" in c]
        out["N15"], out["N15_bonf"] = (max(n15), max(n15b)) if n15 else (None, None)
        out["N_bonf"] = max(nb) if nb else None
        n_arms = len({v for v in arms.values() if v})
        out["n_arms"] = n_arms
        if out["N"]:
            total_runs += n_arms * out["N"]
            total_runs_b += n_arms * out["N_bonf"]
            tot15 += n_arms * out["N15"]
            tot15b += n_arms * out["N15_bonf"]
        rows.append(out)
    res = dict(delta=DELTA, power=POWER, alpha=0.05, global_s=G, two_scale=E, provisional=sel.get("provisional"),
               units=rows, total_runs=total_runs, total_runs_bonf=total_runs_b, total_runs_psi15=tot15,
               total_runs_psi15_bonf=tot15b)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    print(f"global s {G}, two-scale c_eta {E}{' (PROVISIONAL selection)' if sel.get('provisional') else ''}")
    for r in rows:
        cs = "; ".join(f"{c['pair']} {c.get('variants', '')} psi {c['psi']:.2f} (n {c['n_pairs']}, "
                       f"{c['succ'][0]:.2f} vs {c['succ'][1]:.2f}) -> {c['n']} / {c['n_bonf']}; psi15 {c['psi15']:.2f} -> "
                       f"{c['n15']} / {c['n15_bonf']}" if "psi" in c
                       else f"{c['pair']} {c['note']}" for c in r["comps"])
        print(f"{r['unit']:12s} arms {r['n_arms']} N {r['N']} (Bonf {r['N_bonf']}) | psi15 N {r['N15']} "
              f"(Bonf {r['N15_bonf']}): {cs}")
    print(f"runs: observed psi {total_runs} (Bonferroni {total_runs_b}); psi at 15 pp {tot15} (Bonferroni {tot15b})")


if __name__ == "__main__":
    main()
