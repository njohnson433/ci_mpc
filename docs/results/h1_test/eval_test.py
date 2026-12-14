"""H1 test-stage evaluation (user 12-12 / 12-13).

1. Validation: every one of the manifest's runs (3840) must exist with an outcome: summary.json, attempts.csv with a
   first-goal attempt (success / end_reason set). A launch's rc is never taken as proof. Missing / incomplete -> listed.
2. off_table (off_table.py json): an attempt with any body falling > 50 mm counts as a failure (success forced False),
   reported per unit and arm next to success, with the coarse-pass rates (same classifier on the coarse copies).
3. Per unit: the pre-registered comparisons O-G (best per-unit s vs global s), G-pH (global s vs part scale), E-G
   (two-scale vs global s); arms that are the same variant are not compared. Exact McNemar (two-sided, binomial on the
   discordant pairs) on first-goal success, paired by scene; difference with an exact conditional CI (Clopper-Pearson
   on b / (b + c), mapped to the paired difference with the observed discordant share); achieved power at the design
   difference (sizing_final) and the observed psi (power_h1.power_exact). Units at the 150 cap are marked capped.

    python3 eval_test.py --manifest h1t_manifest.json --runs RUNS --offtable ot.json --coarse-offtable ot_coarse.json
        --sizing sizing_final.json [--out eval.json]
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import beta, binom

sys.path.insert(0, os.path.expanduser("~/wt_vecenv/scripts/h1"))
sys.path.insert(0, os.path.expanduser("~/wt_vecenv/ci_mpc_planner"))
import power_h1 as PW  # noqa: E402

ALPHA = 0.05


def cp(k, n, a=ALPHA):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return lo, hi


def mcnemar(x, y):
    """x, y: paired 0/1 arrays. -> diff, exact p, conditional exact CI, b, c, n"""
    b, c, n = int(np.sum((x == 1) & (y == 0))), int(np.sum((x == 0) & (y == 1))), len(x)
    m = b + c
    p = 1.0 if m == 0 else float(min(1.0, 2 * binom.cdf(min(b, c), m, 0.5)))
    if m == 0:
        return 0.0, p, (0.0, 0.0), b, c, n
    lo, hi = cp(b, m)
    s = m / n
    return (b - c) / n, p, (s * (2 * lo - 1), s * (2 * hi - 1)), b, c, n


def coarse_table(f):
    """coarse-pass off_table per (unit|variant) over exactly the runs the selection used: VOID.md rules of each
    campaign and the object's tuning seeds applied (select_h1), from off_table.py --json rows."""
    import select_h1 as SEL
    t = defaultdict(lambda: dict(attempts=0, off_table=0))
    rules = {}
    for r in json.load(open(f))["rows"]:
        run = r["run"].rstrip("/")
        cfg, sd = run.split("/")[-2], run.split("/")[-1]
        camp = run.split("/runs/")[0]
        if camp not in rules:
            rules[camp] = SEL.void_rules(camp)
        u = SEL.unit_of(cfg)
        if u is None or any(x.search(cfg) for x in rules[camp]) or int(sd[1:]) not in SEL.tuning_seeds(u[0]):
            continue
        k = f"{u[0] if u[1] is None else u[0] + ' ' + format(u[1], 'g') + ' g'}|{u[2]}"
        t[k]["attempts"] += 1
        t[k]["off_table"] += bool(r["off_table"])
    return dict(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--offtable", required=True)
    ap.add_argument("--coarse-offtable", default="")
    ap.add_argument("--sizing", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    M = json.load(open(a.manifest))
    OT = json.load(open(a.offtable))
    off = {(r["run"].rstrip("/").split("/")[-2], r["run"].rstrip("/").split("/")[-1], r["attempt_id"]): r for r in OT["rows"]}
    COT = coarse_table(a.coarse_offtable) if a.coarse_offtable else {}
    SZ = {u["unit"]: u for u in json.load(open(a.sizing))["units"]}

    # 1. validation
    missing, incomplete = [], []
    nogoal = defaultdict(dict)          # unit -> variant -> {scene} (0 attempts: nothing to push in that scene)
    first = defaultdict(lambda: defaultdict(dict))   # unit -> variant -> {scene: 0/1}
    allg = defaultdict(lambda: [0, 0])  # (unit, variant) -> succ, attempts
    offc = defaultdict(lambda: [0, 0])  # (unit, variant) -> off_table, attempts
    unit_of = {}
    for lab, u in M["units"].items():
        for v in u["variants"]:
            unit_of[(u["object"], u["mass_g"], v)] = lab
    seen = set()
    for r in M["runs"]:
        lab = unit_of[(r["object"], r["mass_g"], r["variant"])]
        key = (r["config"], r["seed"])
        if key in seen:
            continue
        seen.add(key)
        d = os.path.join(a.runs, r["config"], f"s{r['seed']}")
        if not os.path.exists(os.path.join(d, "summary.json")) or not os.path.exists(os.path.join(d, "attempts.csv")):
            missing.append(f"{r['config']}/s{r['seed']}")
            continue
        A = list(csv.DictReader(open(os.path.join(d, "attempts.csv"))))
        fg = [x for x in A if x["first_goal"] == "True"]
        if not A and json.load(open(os.path.join(d, "summary.json"))).get("n_attempts") == 0:
            nogoal[lab].setdefault(r["variant"], set()).add(r["seed"])   # scene needs no push: valid outcome, no pair
            continue
        if len(fg) != 1 or fg[0]["success"] not in ("True", "False") or not fg[0]["end_reason"]:
            incomplete.append(f"{r['config']}/s{r['seed']} attempts {len(A)} first {len(fg)}")
            continue
        v = r["variant"]
        for x in A:
            o = off.get((r["config"], f"s{r['seed']}", x["attempt_id"]))
            ot = bool(o and o["off_table"])
            s = x["success"] == "True" and not ot
            allg[(lab, v)][0] += s
            allg[(lab, v)][1] += 1
            offc[(lab, v)][0] += ot
            offc[(lab, v)][1] += 1
            if x["first_goal"] == "True":
                first[lab][v][r["seed"]] = int(s)
    n_planned = len(seen)
    n_ng = sum(len(x) for u in nogoal.values() for x in u.values())
    unpaired = {lab: {v: sorted(x) for v, x in d.items()} for lab, d in nogoal.items()
                if len({frozenset(x) for x in d.values()}) > 1 or len(d) != len(M["units"][lab]["variants"])}
    print(f"VALIDATION: {n_planned} planned runs, {n_planned - len(missing) - len(incomplete)} with an outcome "
          f"({n_ng} of them 'no goal': 0 attempts, nothing to push), {len(missing)} missing, {len(incomplete)} "
          f"incomplete -> {'PASS' if not missing and not incomplete else 'FAIL'}")
    print(f"  no-goal scenes per unit: { {lab: len(next(iter(d.values()))) for lab, d in nogoal.items()} }"
          f"{'  NOT IDENTICAL ACROSS ARMS: ' + str(unpaired) if unpaired else ' (identical across arms)'}")
    for x in (missing + incomplete)[:30]:
        print("   ", x)

    # 2. success + off_table per unit / arm
    print(f"\n{'unit':12s} {'arm':6s} {'N':>4s}  first-goal succ  all-goal succ   off_table (attempts)   coarse off_table")
    res = dict(validation=dict(planned=n_planned, missing=missing, incomplete=incomplete,
                               no_goal={lab: {v: sorted(x) for v, x in d.items()} for lab, d in nogoal.items()},
                               no_goal_unpaired=unpaired), units={})
    obj_of = {lab: u["object"] for lab, u in M["units"].items()}
    for lab, u in M["units"].items():
        ur = res["units"][lab] = dict(N=u["N"], capped=SZ.get(lab, {}).get("N_raw", 0) > 150, arms={}, comps=[])
        for v in u["variants"]:
            f = first[lab].get(v, {})
            fs = np.mean(list(f.values())) if f else float("nan")
            g, o = allg[(lab, v)], offc[(lab, v)]
            ck = f"{obj_of[lab] if u['mass_g'] is None else obj_of[lab] + ' ' + format(u['mass_g'], 'g') + ' g'}|{v}"
            co = COT.get(ck)
            roles = [k for k, x in u["arms"].items() if x == v]
            ur["arms"][v] = dict(roles=roles, n_first=len(f), first_succ=fs, all_succ=g[0] / max(g[1], 1),
                                 attempts=g[1], off_table=o[0], off_rate=o[0] / max(o[1], 1),
                                 coarse_off=(co["off_table"], co["attempts"]) if co else None)
            cs = f"{co['off_table']}/{co['attempts']} ({co['off_table'] / max(co['attempts'], 1):.1%})" if co else "n/a"
            print(f"{lab:12s} {v:6s} {len(f):4d}  {fs:6.3f}           {g[0] / max(g[1], 1):6.3f}          "
                  f"{o[0]:3d}/{o[1]:4d} ({o[0] / max(o[1], 1):5.1%})     {cs}   [{','.join(roles)}]")

    # 3. comparisons
    print(f"\n{'unit':12s} comp  variants        n   first-goal diff [95% exact CI]   b/c     McNemar p  "
          f"design d  achieved power")
    for lab, u in M["units"].items():
        sz = {c["pair"]: c for c in SZ.get(lab, {}).get("comps", [])}
        for x, y in (("O", "G"), ("G", "pH"), ("E", "G")):
            vx, vy = u["arms"][x], u["arms"][y]
            if vx == vy:
                continue
            k = sorted(set(first[lab].get(vx, {})) & set(first[lab].get(vy, {})))
            if not k:
                continue
            X = np.array([first[lab][vx][i] for i in k])
            Y = np.array([first[lab][vy][i] for i in k])
            diff, p, ci, b, c, n = mcnemar(X, Y)
            dd = sz.get(f"{x}-{y}", {}).get("delta", 0.20)
            psi = (b + c) / n
            pw = PW.power_exact(n, max(psi, dd + 1e-6), dd, ALPHA) if dd > 0 else float("nan")
            cap = res["units"][lab]["capped"] and (x, y) == ("O", "G")
            res["units"][lab]["comps"].append(dict(pair=f"{x}-{y}", variants=f"{vx}-{vy}", n=n, diff=diff, ci=ci,
                                                   b=b, c=c, p=p, design_d=dd, psi=psi, power=pw, capped=cap))
            print(f"{lab:12s} {x}-{y:3s} {vx:>6s}-{vy:6s} {n:4d}   {diff:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"
                  f"        {b:3d}/{c:<3d}  {p:8.4f}   {dd:.3f}    {pw:.2f}{'   CAPPED (N 150)' if cap else ''}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
