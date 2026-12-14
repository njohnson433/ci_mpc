"""H1 coarse-pass evaluation (vec, user 2026-12-12), on the hard-linked working copies of the verified backups.

Per unit (pin; cube at 5 / 22.6 / 50 / 200 / 500 / 1000 g; T; nut / wrench when present) and planner variant (pO, pH,
s0005..s447, e0043..e149; pin also s013Q):
  - goal success = goals reached / attempted over every valid run (attempts.csv success: 5 mm / 0.1 rad final), Wilson 95 %
  - first-goal success (first_goal rows only), Wilson 95 %
  - time to goal (ours): clock_end of successful attempts, median
  - Push Anything post hoc (first hit within 90 s of the attempt clock, from series.csv at 10 Hz):
    tight 20 mm / 0.1 rad, loose 50 mm / 0.4 rad: share of attempts that hit, median time to the first hit.
Runs count only on their unit's tuning scenes (select_h1.tuning_seeds: pa_T = kept layouts 0, 8, 9, 10, 16 + replacements
320..; the void T layouts drop out). Output: tables (md + csv + json) and the success-vs-s figure.

    python3 eval_coarse.py CAMPAIGN_DIR ... [--out DIR]
"""
import argparse
import csv
import glob
import json
import math
import os
import sys
from collections import defaultdict

ROOT = os.path.expanduser("~/wt_vecenv")
sys.path.insert(0, os.path.join(ROOT, "scripts", "h1"))
sys.path.insert(0, os.path.join(ROOT, "ci_mpc_planner"))
import select_h1 as SEL  # noqa: E402
from ci_mpc_planner import h1_coarse as H1C  # noqa: E402

PA = dict(tight=(20.0, 0.1), loose=(50.0, 0.4))
T_LIMIT = 90.0


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def median(xs):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else 0.5 * (xs[m - 1] + xs[m])


def pa_hits(series_f):
    """{attempt_id: {tight: t or None, loose: t or None}} from series.csv (first hit within T_LIMIT)."""
    out = defaultdict(lambda: {k: None for k in PA})
    if not os.path.exists(series_f):
        return out
    for r in csv.DictReader(open(series_f)):
        try:
            t, pe, ye = float(r["clock"]), float(r["pos_err"]), abs(float(r["yaw_err"]))
        except (ValueError, KeyError):
            continue
        if t > T_LIMIT:
            continue
        o = out[r["attempt_id"]]
        for k, (tp, ty) in PA.items():
            if o[k] is None and pe <= tp and ye <= ty:
                o[k] = t
    return out


def unit_label(o, g):
    if o == H1C.MASS_SWEEP_OBJECT:
        return f"cube {50 if g is None else g:g} g"
    return SEL.OBJ_LABEL[o]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("campaigns", nargs="+")
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    a = ap.parse_args()
    runs = {}
    n_void = 0
    for camp in a.campaigns:
        rules = SEL.void_rules(camp)
        for f in glob.glob(os.path.join(camp, "runs", "*", "s*", "attempts.csv")):
            cfg, sd = f.split(os.sep)[-3], f.split(os.sep)[-2]
            u = SEL.unit_of(cfg)
            if u is None:
                continue
            if int(sd[1:]) not in SEL.tuning_seeds(u[0]) or any(r.search(cfg) for r in rules):
                n_void += 1
                continue
            runs[(cfg, sd)] = os.path.dirname(f)
    cell = defaultdict(lambda: dict(runs=0, k=0, n=0, k1=0, n1=0, t=[], pa={k: [0, []] for k in PA},
                                    pa1={k: 0 for k in PA}, layouts=set()))
    for (cfg, sd), d in sorted(runs.items()):
        o, g, v = SEL.unit_of(cfg)
        c = cell[(o, g, v)]
        c["runs"] += 1
        c["layouts"].add(int(sd[1:]))
        hits = pa_hits(os.path.join(d, "series.csv"))
        for r in csv.DictReader(open(os.path.join(d, "attempts.csv"))):
            s = r["success"] == "True"
            c["k"] += s
            c["n"] += 1
            if s:
                c["t"].append(float(r["clock_end"]))
            fg = r["first_goal"] == "True"
            if fg:
                c["k1"] += s
                c["n1"] += 1
            h = hits[r["attempt_id"]]
            for k in PA:
                if h[k] is not None:
                    c["pa"][k][0] += 1
                    c["pa"][k][1].append(h[k])
                    c["pa1"][k] += fg
    # ---- tables
    order = [v for v, _, _ in H1C.variants("pin")]
    sval = {"s" + H1C._tag(s): s for s in H1C.S_COARSE}
    eval_ = {"e" + H1C._tag(e): e for e in H1C.CETA_COARSE}
    units = sorted({(o, g) for o, g, _ in cell}, key=lambda u: (H1C.OBJECTS.index(u[0]), u[1] or 50))
    rows = []
    for o, g in units:
        for v in order:
            c = cell.get((o, g, v))
            if not c or c["n"] == 0:
                continue
            lo, hi = wilson(c["k"], c["n"])
            lo1, hi1 = wilson(c["k1"], c["n1"])
            r = dict(unit=unit_label(o, g), object=o, mass_g=g, variant=v, s=sval.get(v), c_eta=eval_.get(v),
                     runs=c["runs"], layouts=len(c["layouts"]), goals=c["n"], reached=c["k"], success=c["k"] / c["n"],
                     ci_lo=lo, ci_hi=hi, first_n=c["n1"], first_k=c["k1"],
                     first_success=c["k1"] / c["n1"] if c["n1"] else float("nan"), first_ci_lo=lo1, first_ci_hi=hi1,
                     t_goal_med=median(c["t"]))
            for k in PA:
                r[f"pa_{k}"] = c["pa"][k][0] / c["n"]
                r[f"pa_{k}_t_med"] = median(c["pa"][k][1])
                r[f"pa_{k}_first"] = c["pa1"][k] / c["n1"] if c["n1"] else float("nan")
            rows.append(r)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "success_by_variant.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    json.dump(dict(campaigns=a.campaigns, runs_used=len(runs), runs_void=n_void, rows=rows),
              open(os.path.join(a.out, "success_by_variant.json"), "w"), indent=1, default=float)
    f3 = lambda x: "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"  # noqa: E731
    f1 = lambda x: "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.1f}"  # noqa: E731
    md = [f"# H1 coarse pass (vec): goal success per unit and variant\n",
          f"Runs used {len(runs)}, excluded (void layouts / VOID rules) {n_void}. Success = 5 mm / 0.1 rad final "
          f"(attempts.csv); 95 % Wilson intervals; first goal = each run's first attempt. Push Anything (post hoc, "
          f"first hit within {T_LIMIT:g} s): tight 20 mm / 0.1 rad, loose 50 mm / 0.4 rad.\n"]
    for o, g in units:
        lab = unit_label(o, g)
        md.append(f"\n## {lab}\n")
        if o == "pa_T":
            md.append("**T: PROVISIONAL, kept layouts 0, 8, 9, 10, 16 only (the other 15 started from overlapping "
                      "layouts, displaced at spawn; replacements 320-334 pending).**\n")
        md.append("| variant | runs | goals | success [95 % CI] | first goal [95 % CI] | t goal med s | PA tight | "
                  "PA tight t s | PA loose | PA loose t s |\n|---|---|---|---|---|---|---|---|---|---|")
        for r in [r for r in rows if r["object"] == o and r["mass_g"] == g]:
            md.append(f"| {r['variant']} | {r['runs']} | {r['reached']}/{r['goals']} | {f3(r['success'])} "
                      f"[{f3(r['ci_lo'])}, {f3(r['ci_hi'])}] | {r['first_k']}/{r['first_n']} = {f3(r['first_success'])} "
                      f"[{f3(r['first_ci_lo'])}, {f3(r['first_ci_hi'])}] | {f1(r['t_goal_med'])} | {f3(r['pa_tight'])} | "
                      f"{f1(r['pa_tight_t_med'])} | {f3(r['pa_loose'])} | {f1(r['pa_loose_t_med'])} |")
    open(os.path.join(a.out, "tables.md"), "w").write("\n".join(md) + "\n")
    print(f"runs used {len(runs)}, void {n_void}, rows {len(rows)} -> {a.out}")


if __name__ == "__main__":
    main()
