#!/usr/bin/env python3
"""H1 test-stage manifest (user rule 12-12): per unit (pin, nut, T, wrench, cube at 6 masses) N scenes = the
first N seeds of the unit's list in scripts/h1/scenes/test_seeds.json (cube masses share cube_wood's list), N from
sizing_h1.py (power rule, clamp [50, 150]); arms pH / best global fixed s / best per-unit s / best two-scale from
select_h1.py; an arm equal to another runs once; every arm on the same scenes (paired), 1 replicate (r0).

    python3 scripts/vec_env/h1_test_manifest.py --sel selection.json --sizing sizing.json --out manifest.json
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(ROOT, "ci_mpc_planner"))
from ci_mpc_planner import h1_coarse as H1C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sel", required=True)
    ap.add_argument("--sizing", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--executor", default="euler")
    a = ap.parse_args()
    sel, siz = json.load(open(a.sel)), json.load(open(a.sizing))
    seeds = json.load(open(os.path.join(ROOT, "scripts", "h1", "scenes", "test_seeds.json")))["seeds"]
    tuning = {o: set(H1C.scenes(o)) for o in seeds}
    N = {u["unit"]: u["N"] for u in siz["units"]}
    G, E = sel["global_fixed_s"]["best"], sel["two_scale"]["best"]
    assert G is not None and E is not None, "global fixed s / two-scale not selected"
    runs, units = [], {}
    for lab, d in sel["per_unit"].items():
        o, g = d["object"], d["mass_g"]
        n = N[lab]
        assert n, f"{lab}: no N from the sizing"
        sc = seeds[o][:n]
        assert len(sc) == n and not set(sc) & tuning[o], f"{lab}: test seeds short or overlapping tuning"
        arms = dict(pH="pH", G="s" + H1C._tag(G), O=d["variant"], E="e" + H1C._tag(E))
        vs = list(dict.fromkeys(arms.values()))              # distinct variants, order pH, G, O, E
        units[lab] = dict(object=o, mass_g=g, N=n, arms=arms, variants=vs, seeds=[sc[0], sc[-1]], runs=n * len(vs))
        for v in vs:
            for s in sc:
                runs.append(dict(config=H1C.config_name(o, g, v, 0), seed=int(s), executor=a.executor, object=o,
                                 mass_g=g, variant=v, scene=int(s), rep=0,
                                 roles=[k for k, x in arms.items() if x == v]))
    json.dump(dict(rule="H1 test stage (user 12-12): first N test seeds per unit, paired arms pH/G/O/E, duplicates once, "
                        "1 replicate; N from sizing_h1.py", global_fixed_s=G, two_scale=E,
                   selection_provisional=sel.get("provisional"), units=units, n_runs=len(runs), runs=runs),
              open(a.out, "w"), indent=1)
    for lab, u in units.items():
        print(f"{lab:12s} N {u['N']:3d} x {len(u['variants'])} arms {u['variants']} -> {u['runs']}")
    print(f"total {len(runs)} runs")


if __name__ == "__main__":
    main()
