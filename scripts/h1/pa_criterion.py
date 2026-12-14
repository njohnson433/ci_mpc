"""H1 test stage under the Push Anything (PA) success criterion (2026-12-14).

Same runs, same attempts and the same statistics as the 5 mm result (summary_h1.py), only the tolerance changes:
goal reached = target within 20 mm and 0.1 rad of the goal pose at some point within the attempt's 90 s (no dwell),
from the logged target trajectory (traj.npz) on each attempt's sim-time window; an attempt with an off_table part
counts as a failure.
- all goals: pooled fraction with a run-cluster bootstrap 95 % CI (B 4000, rng 0)
- first goals: fraction with Clopper-Pearson 95 % CI
- paired comparisons X - s 0.13 on first goals: exact McNemar, exact conditional CI, Holm over the same 22 comparisons
Output: docs/results/h1_test/PA_CRITERION.md (+ pa_criterion.json).

    ~/venvs/mjc3/bin/python scripts/h1/pa_criterion.py [--procs 4]
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

TE = os.path.expanduser("~/ci_mpc_runs/vec_env/h1/test_eval")
sys.path.insert(0, TE)
import eval_test as ET  # noqa: E402
import summary_h1 as S  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = f"{REPO}/docs/results/h1_test"
NAME = {"pH": "part scale", "E": "two-scale (c_eta 0.043)", "O": "own best s"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    M = json.load(open(S.MANIFEST))
    off = {}
    for r in json.load(open(S.OT))["rows"]:
        c, s = r["run"].rstrip("/").split("/")[-2:]
        off[(c, int(s[1:]), r["attempt_id"])] = bool(r["off_table"])
    unit_of = {(u["object"], u["mass_g"], v): lab for lab, u in M["units"].items() for v in u["variants"]}
    jobs, meta = [], {}
    for r in M["runs"]:
        k = (r["config"], r["seed"])
        if k not in meta:
            meta[k] = (unit_of[(r["object"], r["mass_g"], r["variant"])], r["variant"])
            jobs.append(k)
    with Pool(a.procs) as pool:
        res = pool.map(S.one_run, jobs, chunksize=8)
    per = defaultdict(list)
    for cfg, seed, _, att in res:
        if not att:
            continue
        lab, v = meta[(cfg, seed)]
        k5 = kp = 0
        f5 = fp = None
        for x in att:
            ot = off.get((cfg, seed, x["a"]), False)
            s5, sp = x["succ"] and not ot, x["pa"] is not None and not ot
            k5, kp = k5 + s5, kp + sp
            if x["fg"]:
                f5, fp = int(s5), int(sp)
        per[(lab, v)].append(dict(seed=seed, k5=k5, kp=kp, n=len(att), f5=f5, fp=fp))

    # cross-check against the published 5 mm / PA numbers (summary_data.json of the final summary)
    ref = json.load(open(f"{OUT}/summary_data.json"))["units"]
    rng = np.random.default_rng(0)
    units, bad = {}, []
    for lab, u in M["units"].items():
        arms = {}
        for v in u["variants"]:
            R = per[(lab, v)]
            s5, _ = S.boot_ci([(x["k5"], x["n"]) for x in R], rng=rng)      # same draw order as summary_h1
            sp, cip = S.boot_ci([(x["kp"], x["n"]) for x in R], rng=rng)
            fp = [x["fp"] for x in R]
            f5 = [x["f5"] for x in R]
            arms[v] = dict(roles=[k for k, x in u["arms"].items() if x == v], runs=len(R),
                           attempts=sum(x["n"] for x in R), all5=s5, first5=float(np.mean(f5)),
                           allpa=sp, allpa_ci=cip, firstpa=float(np.mean(fp)), firstpa_k=int(sum(fp)),
                           firstpa_ci=ET.cp(int(sum(fp)), len(fp)))
            r0 = ref[lab]["arms"][v]
            for key in ("all5", "first5", "allpa", "firstpa"):
                if abs(arms[v][key] - r0[key]) > 1e-9:
                    bad.append(f"{lab} {v} {key}: {arms[v][key]} vs {r0[key]}")
            if any(abs(p - q) > 1e-9 for p, q in zip(cip, r0["allpa_ci"])):
                bad.append(f"{lab} {v} allpa_ci")
        units[lab] = dict(N=u["N"], arms=arms, G=u["arms"]["G"])

    comps = []
    for lab, u in M["units"].items():
        G = u["arms"]["G"]
        for role in ("pH", "E", "O"):
            v = u["arms"][role]
            if v == G:
                continue
            row = dict(unit=lab, comp=f"{NAME[role]} - s 0.13", variants=f"{v} - {G}")
            for crit, key in (("5mm", "f5"), ("pa", "fp")):
                fx = {x["seed"]: x[key] for x in per[(lab, v)]}
                fy = {x["seed"]: x[key] for x in per[(lab, G)]}
                k = sorted(set(fx) & set(fy))
                d, p, ci, b, c, n = ET.mcnemar(np.array([fx[i] for i in k]), np.array([fy[i] for i in k]))
                row[crit] = dict(diff=d, ci=ci, b=b, c=c, n=n, p=p)
            comps.append(row)
    for crit in ("5mm", "pa"):
        for row, ph in zip(comps, S.holm(np.array([x[crit]["p"] for x in comps]))):
            row[crit]["p_holm"] = float(ph)

    json.dump(dict(units=units, comps=comps), open(f"{OUT}/pa_criterion.json", "w"), indent=1, default=float)
    write_md(units, comps)
    print(f"check vs summary_data.json: {'all match' if not bad else bad}")
    print(f"written {OUT}/PA_CRITERION.md")
    if bad:
        sys.exit(1)


# hand-written reading of the tables below (2026-12-14); re-check it if the data change
RESULT = """## Result

Under PA, **s matters much less.** Of the 10 comparisons significant at 5 mm, 3 stay significant under PA: part
scale - s 0.13 on the pin (-48 pp), nut (-46 pp) and 5 g cube (-27 pp), all Holm p < 1e-9. The other 7 lose
significance and shrink to |diff| <= 11 pp: part scale on the T, 22.6 g and 50 g cubes, two-scale on the pin, T and
1 kg cube, and own best s = 0.4 on the 1 kg cube (+9.5 pp at 5 mm, -0.7 pp under PA). No comparison is significant
under PA only. First-goal success under PA is 84-100 % for s = 0.13 on every unit.

So most of the measured effect of s is on the **last 15 mm**: with a poor scale C3+ still gets the object most of the
way (goals are 30-70 mm away), but it fails to place it within 5 mm in 90 s. Only on the lightest parts (pin, nut,
5 g cube) does part scale also fail to bring the object near the goal at all. The 5 mm criterion is the one H1 was
pre-registered with; PA is reported as a secondary criterion for comparability with Push Anything.

"""


def pct(x):
    return f"{100 * x:.1f}"


def pv(p):
    return f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"


def write_md(units, comps):
    L = ["# H1 test stage under the Push Anything success criterion", "",
         "Generated by `scripts/h1/pa_criterion.py` from the per-run test-stage results; it checks its 5 mm and PA "
         "values against `summary_data.json` of the final summary. How success is measured: `SUCCESS_METRIC.md`.", "",
         "**Criterion.** PA (Push Anything): the target is counted as reached if it comes within **20 mm and 0.1 rad** "
         "of the goal pose at any moment within the 90 s of the attempt (no dwell). Ours: **5 mm and 0.1 rad**, "
         "otherwise identical. Same runs, attempts, off_table rule (an attempt in which any part leaves the table "
         "fails) and statistics; only the position tolerance changes. Computed from the logged target trajectory "
         "(traj.npz, 100 Hz) on each attempt's window; the same code at 5 mm reproduces the logged success on 14582 / "
         "14583 attempts (one float32 boundary case).", "",
         RESULT.rstrip("\n"), "",
         "## Goal success per unit x arm, PA vs 5 mm", "",
         "All goals: pooled fraction with a 95 % run-cluster bootstrap CI (runs resampled within unit x arm, B 4000). "
         "First goal: Clopper-Pearson 95 % CI. In %.", "",
         "| unit | arm | runs | attempts | all goals 5 mm | **all goals PA** [95 % CI] | first goal 5 mm | "
         "**first goal PA** [95 % CI] |", "|---|---|---|---|---|---|---|---|"]
    arm_name = {"pH": "part scale", "s013": "s = 0.13", "e0043": "two-scale", "s0043": "own best s = 0.043",
                "s04": "own best s = 0.4"}
    for lab, u in units.items():
        for v, x in u["arms"].items():
            L.append(f"| {lab} | {arm_name.get(v, v)} | {x['runs']} | {x['attempts']} | {pct(x['all5'])} | "
                     f"**{pct(x['allpa'])}** [{pct(x['allpa_ci'][0])}, {pct(x['allpa_ci'][1])}] | {pct(x['first5'])} | "
                     f"**{pct(x['firstpa'])}** [{pct(x['firstpa_ci'][0])}, {pct(x['firstpa_ci'][1])}] |")
    L += ["", f"## Paired comparisons, first goal, X - s 0.13 (exact McNemar, Holm over all {len(comps)})", "",
          "Difference in percentage points with exact conditional 95 % CI; b / c = discordant pairs (X only / s 0.13 "
          "only); significant = Holm p < 0.05.", "",
          "| unit | comparison | n | 5 mm: diff [CI] | p Holm | **PA: diff [CI]** | b / c | **p Holm** | verdict PA vs 5 mm |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in comps:
        a5, ap_ = r["5mm"], r["pa"]
        s5, sp = a5["p_holm"] < 0.05, ap_["p_holm"] < 0.05
        verd = ("same (sig.)" if s5 and sp else "same (n.s.)" if not s5 and not sp
                else "sig. at 5 mm only" if s5 else "sig. under PA only")
        L.append(f"| {r['unit']} | {r['comp']} | {ap_['n']} | {100 * a5['diff']:+.1f} [{100 * a5['ci'][0]:+.1f}, "
                 f"{100 * a5['ci'][1]:+.1f}] | {pv(a5['p_holm'])} | **{100 * ap_['diff']:+.1f}** "
                 f"[{100 * ap_['ci'][0]:+.1f}, {100 * ap_['ci'][1]:+.1f}] | {ap_['b']} / {ap_['c']} | "
                 f"**{pv(ap_['p_holm'])}** | {verd} |")
    open(f"{OUT}/PA_CRITERION.md", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
