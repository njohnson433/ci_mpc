#!/usr/bin/env python3
"""H1 selection from the coarse pass: the PRE-REGISTERED rule (docs/PROGRESS.md 2026-12-11 17:50, user 12-12) as code.

    python3 scripts/h1/select_h1.py ROOT/h1c1 ROOT/h1c2 ... [--out sel.json] [--min-runs-share 0.95]

Each argument is one campaign directory with runs/<config>/s<seed>/attempts.csv (+ optional runs/VOID.md); campaigns are
read in the given order and a later campaign's run of the same (config, seed) replaces an earlier one (reruns). Runs
whose config matches a VOID rule of their campaign (a `regex` in backticks at the start of a VOID.md list item) are
excluded, and so are runs on seeds outside the object's current tuning scenes (h1_coarse.scenes; 12-12: pa_T 320-339,
its old layouts 0-19 are void).

Rule:
- goal success of a unit (object / cube mass) and variant = goals reached / goals attempted, pooled over every valid run
  (all layouts x replicates; pin: the 62 tuning scenes); success = the attempts.csv success column (5 mm, 0.1 rad);
- best global fixed s: the S_COARSE value with the highest mean goal success over the objects pin, nut_m8, cube, pa_T,
  ycb_wrench, each weighted equally; the cube = the mean of its 6 masses (5 / 22.6 / 50 / 200 / 500 / 1000 g);
- best two-scale: the same over CETA_COARSE (variants e<c>);
- best per-object s: per unit (5 objects, cube per mass) its own best S_COARSE value;
- ties within 2 percentage points: among the values within 0.02 of the best, the one closest (log distance) to the grid's
  geometric centre.
pO, pH and the pin's s013Q are not candidates. Completeness: a unit x variant cell with fewer valid runs than
--min-runs-share of the planned runs (h1_coarse.runs) is flagged INCOMPLETE and the selection is marked provisional.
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
from ci_mpc_planner import h1_coarse as H1C  # noqa: E402

TIE = 0.02
OBJ_LABEL = {"pin": "pin", "nut_m8": "nut", "cube_wood": "cube", "pa_T": "T", "ycb_wrench": "wrench"}


def unit_of(cfg):
    """config -> (object, mass_g or None, variant) or None."""
    m = re.match(r"PDS2H1_(\w+)$", cfg)
    if m:
        return "pin", None, m.group(1)
    m = re.match(r"OS_decH1(\w+?)r(\d)_(\w+?)(?:__m([\d.]+))?$", cfg)
    if not m:
        return None
    return m.group(3), (float(m.group(4)) if m.group(4) else None), m.group(1)


def tuning_seeds(obj, _cache={}):
    """the object's current tuning seeds (h1_coarse.scenes): runs on other seeds do not count."""
    if obj not in _cache:
        _cache[obj] = set(H1C.scenes(obj))
    return _cache[obj]


def void_rules(camp):
    f = os.path.join(camp, "runs", "VOID.md")
    if not os.path.exists(f):
        return []
    return [re.compile(m.group(1)) for m in re.finditer(r"^- `([^`]+)`", open(f).read(), re.M)]


def ordered(values, centre):
    """values sorted by log distance to the geometric centre (the tie-break preference order)."""
    return sorted(values, key=lambda v: abs(math.log(v) - math.log(centre)))


def pick(scores, values):
    """scores {value: success}; best value with the 2 pp tie rule (closest to the geometric centre)."""
    vals = [v for v in values if v in scores and scores[v] is not None]
    if not vals:
        return None, []
    best = max(scores[v] for v in vals)
    tied = [v for v in vals if scores[v] >= best - TIE - 1e-12]
    centre = math.exp(sum(math.log(v) for v in values) / len(values))
    return ordered(tied, centre)[0], tied


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("campaigns", nargs="+")
    ap.add_argument("--out", default="")
    ap.add_argument("--min-runs-share", type=float, default=0.95)
    ap.add_argument("--preview", action="store_true", help="global / two-scale over the objects WITH data only "
                    "(provisional preview while the coarse pass runs; never the pre-registered selection)")
    a = ap.parse_args()
    runs = {}                                                   # (config, seed) -> (campaign, rows)
    n_void = 0
    for camp in a.campaigns:
        rules = void_rules(camp)
        for f in glob.glob(os.path.join(camp, "runs", "*", "s*", "attempts.csv")):
            cfg, sd = f.split(os.sep)[-3], f.split(os.sep)[-2]
            if unit_of(cfg) is None:
                continue
            if int(sd[1:]) not in tuning_seeds(unit_of(cfg)[0]):     # e.g. the void T layouts 0-19 (12-12)
                n_void += 1
                continue
            if any(r.search(cfg) for r in rules):
                n_void += 1
                continue
            runs[(cfg, sd)] = (camp, list(csv.DictReader(open(f))))
    cell = defaultdict(lambda: dict(k=0, n=0, k1=0, n1=0, runs=0))
    for (cfg, _), (_, rows) in runs.items():
        o, g, v = unit_of(cfg)
        c = cell[(o, g, v)]
        c["runs"] += 1
        for r in rows:
            s = r["success"] == "True"
            c["k"] += s
            c["n"] += 1
            if r["first_goal"] == "True":
                c["k1"] += s
                c["n1"] += 1
    planned = defaultdict(int)
    for r in H1C.runs():
        planned[(r["object"], None if r["mass_g"] is None else float(r["mass_g"]), r["variant"])] += 1
    S = list(H1C.S_COARSE)
    E = list(H1C.CETA_COARSE)
    stag = {s: "s" + H1C._tag(s) for s in S}
    etag = {e: "e" + H1C._tag(e) for e in E}
    units = [(o, None if g is None else float(g)) for o, g in H1C.units()]
    cube_units = [u for u in units if u[0] == H1C.MASS_SWEEP_OBJECT]

    def succ(u, tag):
        c = cell.get((u[0], u[1], tag))
        return None if not c or c["n"] == 0 else c["k"] / c["n"]

    incomplete = []
    for u in units:
        for tag in list(stag.values()) + list(etag.values()):
            p = planned[(u[0], u[1], tag)]
            got = cell.get((u[0], u[1], tag), {}).get("runs", 0)
            if p and got < a.min_runs_share * p:
                incomplete.append(f"{u[0]}{'' if u[1] is None else f' {u[1]:g} g'} {tag}: {got}/{p} runs")

    def obj_score(tagmap, val):
        per = []
        for o in H1C.OBJECTS:
            us = cube_units if o == H1C.MASS_SWEEP_OBJECT else [(o, None)]
            xs = [succ(u, tagmap[val]) for u in us]
            if any(x is None for x in xs):
                if a.preview:
                    continue
                return None, None
            per.append(sum(xs) / len(xs))
        return (sum(per) / len(per), per) if per else (None, None)

    glob_s = {s: obj_score(stag, s)[0] for s in S}
    glob_e = {e: obj_score(etag, e)[0] for e in E}
    best_s, tied_s = pick(glob_s, S)
    best_e, tied_e = pick(glob_e, E)
    per_unit = {}
    for u in units:
        sc = {s: succ(u, stag[s]) for s in S}
        b, t = pick(sc, S)
        lab = OBJ_LABEL[u[0]] + ("" if u[1] is None else f" {u[1]:g} g")
        if u[0] == H1C.MASS_SWEEP_OBJECT and u[1] is None:
            lab = "cube 50 g"
        per_unit[lab] = dict(object=u[0], mass_g=u[1], best_s=b, tied=t, success={str(s): sc[s] for s in S},
                             variant=None if b is None else stag[b],
                             runs={str(s): cell.get((u[0], u[1], stag[s]), {}).get("runs", 0) for s in S})
    out = dict(rule="docs/PROGRESS.md 2026-12-11 17:50 (pre-registered)", campaigns=a.campaigns, runs_used=len(runs),
               runs_void=n_void, provisional=bool(incomplete) or a.preview, preview=a.preview, incomplete=incomplete,
               global_fixed_s=dict(best=best_s, tied=tied_s, mean_success={str(s): glob_s[s] for s in S}),
               two_scale=dict(best=best_e, tied=tied_e, mean_success={str(e): glob_e[e] for e in E}),
               per_unit=per_unit)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    f = lambda x: "  -  " if x is None else f"{x:.3f}"  # noqa: E731
    print(f"runs used {len(runs)}, void {n_void}; {'PROVISIONAL: ' + str(len(incomplete)) + ' incomplete cells' if incomplete else 'complete'}")
    print("global fixed s:", "  ".join(f"{s:g} {f(glob_s[s])}" for s in S), "->", best_s, "tied", tied_s)
    print("two-scale c_eta:", "  ".join(f"{e:g} {f(glob_e[e])}" for e in E), "->", best_e, "tied", tied_e)
    for lab, d in per_unit.items():
        print(f"  {lab:14s} best s {d['best_s']}  " + "  ".join(f"{s:g} {f(d['success'][str(s)])}" for s in S))
    for x in incomplete[:40]:
        print("  INCOMPLETE", x)


if __name__ == "__main__":
    main()
