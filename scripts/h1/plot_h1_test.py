"""H1 test stage: paper figures A-C from the per-run results.

Reads every run of the test-stage manifest (attempts.csv, cycles.csv, traj.npz), classifies off_table attempts from
the trajectories (same rule as docs/results/h1_test/off_table.py: any body > 50 mm below its start height inside the
attempt's sim-time window counts the attempt as a failure), recomputes the numbers of docs/results/h1_test/SUMMARY.md,
asserts that they match it (prints every mismatch), and writes:

  Fig. A  fig_h1_success.{pdf,png}      goal success per unit x arm (all goals, run-cluster bootstrap 95 % CI)
  Fig. B  fig_h1_contrasts.{pdf,png}    paired first-goal difference vs s 0.13 (exact McNemar, exact 95 % CI,
                                        Holm over all 22 comparisons)
  Fig. C  fig_h1_mass_sweep.{pdf,png}   cube mass sweep, goal success vs mass

    python3 scripts/h1/plot_h1_test.py [--runs DIR] [--manifest JSON] [--out DIR] [--procs 8] [--no-check]

Statistics are the ones of summary_h1.py (SUMMARY.md): all-goal success pooled over attempts with a bootstrap over
runs (B 4000, numpy default_rng(0), same draw order as summary_h1.py so the CIs reproduce exactly); first-goal
comparisons with the exact McNemar test and the exact conditional CI (Clopper-Pearson on b / (b + c), scaled by the
discordant share); Holm over all comparisons.
"""
import argparse
import csv
import json
import os
import re
import sys
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
from scipy.stats import beta, binom

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(REPO, "docs", "results", "h1_test")
H1 = os.path.expanduser("~/ci_mpc_runs/vec_env/h1")
DROP = 0.05          # m: off_table drop below the start height
B = 4000
ALPHA = 0.05
ORDER = ["pin", "nut", "T", "wrench", "cube 5 g", "cube 22.6 g", "cube 50 g", "cube 200 g", "cube 500 g", "cube 1000 g"]
XLAB = {"cube 1000 g": "cube\n1 kg", "cube 5 g": "cube\n5 g", "cube 22.6 g": "cube\n22.6 g", "cube 50 g": "cube\n50 g",
        "cube 200 g": "cube\n200 g", "cube 500 g": "cube\n500 g"}
YLAB = {"cube 1000 g": "cube 1 kg"}
# one colour per arm in all figures (validated categorical slots 1-4: adjacent CVD dE >= 11.8, normal >= 23.8)
COL = {"pH": "#f47230", "G": "#257de0", "E": "#00b894", "O": "#f2a600"}
MRK = {"pH": "s", "G": "o", "E": "^", "O": "D"}
NAME = {"pH": "part scale", "G": "s = 0.13", "E": "two-scale ($c_\\eta$ = 0.043)", "O": "own best s"}
INK, INK2, GRID = "#191919", "#555555", "#e3e3e3"


# ---------------------------------------------------------------- per-run data
def one_run(d):
    A = sorted(csv.DictReader(open(os.path.join(d, "attempts.csv"))), key=lambda r: int(r["attempt_idx"]))
    if not A:
        return []
    start = {}
    for r in csv.DictReader(open(os.path.join(d, "cycles.csv"))):
        start.setdefault(r["attempt_id"], float(r["sim_t_plan"]) - float(r["clock_start"]))
    z = np.load(os.path.join(d, "traj.npz"))
    t, P = z["t"], z["pins"]
    zz = np.where(np.isnan(P[:, :, 2]), np.inf, P[:, :, 2])
    dz = zz - P[0, :, 2]
    first = {}
    for b in range(P.shape[1]):
        k = np.nonzero(dz[:, b] < -DROP)[0]
        if len(k):
            first[b] = float(t[k[0]])
    out, prev = [], -1.0
    for r in A:
        s = start.get(r["attempt_id"])
        end = s + float(r["clock_end"]) if s is not None else (float(t[-1]) if r is A[-1] else None)
        if end is None:
            end = prev
        off = any(prev < tb <= end for tb in first.values())
        out.append(dict(fg=r["first_goal"] == "True", succ=(r["success"] == "True") and not off, off=off))
        prev = end
    return out


def load(runs, manifest, procs):
    M = json.load(open(manifest))
    unit_of = {(u["object"], u["mass_g"], v): lab for lab, u in M["units"].items() for v in u["variants"]}
    jobs, keys, seen = [], [], set()
    for r in M["runs"]:
        k = (r["config"], r["seed"])
        if k in seen:
            continue
        seen.add(k)
        d = os.path.join(runs, r["config"], f"s{r['seed']}")
        if not os.path.exists(os.path.join(d, "summary.json")):
            sys.exit(f"MISSING run {d}")
        jobs.append(d)
        keys.append((unit_of[(r["object"], r["mass_g"], r["variant"])], r["variant"], r["seed"]))
    with Pool(procs) as p:
        res = p.map(one_run, jobs, chunksize=8)
    per = defaultdict(list)                   # (unit, variant) -> [(seed, k, n, first)] in manifest order
    for (lab, v, seed), att in zip(keys, res):
        if not att:
            continue                          # no-goal scene: nothing to push
        fg = [x["succ"] for x in att if x["fg"]]
        if len(fg) != 1:
            sys.exit(f"run {lab} {v} s{seed}: {len(fg)} first-goal attempts")
        per[(lab, v)].append((seed, sum(x["succ"] for x in att), len(att), int(fg[0])))
    return M, per, len(seen)


# ---------------------------------------------------------------- statistics (= summary_h1.py / eval_test.py)
def cp(k, n, a=ALPHA):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return lo, hi


def mcnemar(x, y):
    b, c, n = int(np.sum((x == 1) & (y == 0))), int(np.sum((x == 0) & (y == 1))), len(x)
    m = b + c
    p = 1.0 if m == 0 else float(min(1.0, 2 * binom.cdf(min(b, c), m, 0.5)))
    if m == 0:
        return 0.0, p, (0.0, 0.0), b, c, n
    lo, hi = cp(b, m)
    s = m / n
    return (b - c) / n, p, (s * (2 * lo - 1), s * (2 * hi - 1)), b, c, n


def holm(ps):
    o = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        adj[j] = run
    return adj


def stats(M, per):
    rng = np.random.default_rng(0)
    arms = {}
    for lab, u in M["units"].items():
        for v in u["variants"]:
            R = per[(lab, v)]
            k = np.array([x[1] for x in R], float)
            n = np.array([x[2] for x in R], float)
            idx = rng.integers(0, len(k), (B, len(k)))
            r = k[idx].sum(1) / np.maximum(n[idx].sum(1), 1)
            rng.integers(0, len(k), (B, len(k)))     # summary_h1.py draws a second bootstrap (PA tight) here
            f = [x[3] for x in R]
            arms[(lab, v)] = dict(all=k.sum() / n.sum(), ci=(np.percentile(r, 2.5), np.percentile(r, 97.5)),
                                  first=float(np.mean(f)), first_ci=cp(int(sum(f)), len(f)), runs=len(R),
                                  attempts=int(n.sum()),
                                  roles=[x for x, vv in u["arms"].items() if vv == v])
    comps = []
    for lab, u in M["units"].items():
        G = u["arms"]["G"]
        for role in ("pH", "E", "O"):
            v = u["arms"][role]
            if v == G:
                continue
            fx = {x[0]: x[3] for x in per[(lab, v)]}
            fy = {x[0]: x[3] for x in per[(lab, G)]}
            s = sorted(set(fx) & set(fy))
            diff, p, ci, b, c, n = mcnemar(np.array([fx[i] for i in s]), np.array([fy[i] for i in s]))
            comps.append(dict(unit=lab, role=role, v=v, g=G, diff=diff, ci=ci, p=p, b=b, c=c, n=n))
    for c, ph in zip(comps, holm(np.array([c["p"] for c in comps]))):
        c["p_holm"] = float(ph)
    return arms, comps


# ---------------------------------------------------------------- check against SUMMARY.md
def check(arms, comps, summary):
    txt = open(summary).read()
    bad, n_ok = [], 0
    row = re.compile(r"^\| (.+?) \| (\S+) \((.+?)\) \| (\d+) \| (\d+) \| ([\d.]+) \[([\d.]+), ([\d.]+)\] \| "
                     r"([\d.]+) \[([\d.]+), ([\d.]+)\] \|$", re.M)
    for m in row.finditer(txt):
        lab, v = m.group(1), m.group(2)
        a = arms.get((lab, v))
        if a is None:
            bad.append(f"{lab} {v}: in SUMMARY.md, not recomputed")
            continue
        mine = [str(a["runs"]), str(a["attempts"])] + [f"{x:.3f}" for x in (a["all"], *a["ci"], a["first"], *a["first_ci"])]
        theirs = [m.group(i) for i in (4, 5, 6, 7, 8, 9, 10, 11)]
        for name, x, y in zip(("runs", "attempts", "all", "all lo", "all hi", "first", "first lo", "first hi"), mine, theirs):
            if x != y:
                bad.append(f"{lab} {v} {name}: recomputed {x}, SUMMARY.md {y}")
            else:
                n_ok += 1
    crow = re.compile(r"^\| (.+?) \| .+? \((\S+) - (\S+)\) \| (\d+) \| ([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\] \| "
                      r"(\d+) / (\d+) \| (\S+) \| (\S+) \|", re.M)
    idx = {(c["unit"], c["v"], c["g"]): c for c in comps}
    seen = 0
    for m in crow.finditer(txt):
        c = idx.get((m.group(1), m.group(2), m.group(3)))
        if c is None:
            bad.append(f"comparison {m.group(1)} {m.group(2)}-{m.group(3)}: in SUMMARY.md, not recomputed")
            continue
        seen += 1
        mine = [str(c["n"]), f"{c['diff']:+.3f}", f"{c['ci'][0]:+.3f}", f"{c['ci'][1]:+.3f}", str(c["b"]), str(c["c"]),
                f"{c['p']:.2g}", f"{c['p_holm']:.2g}"]
        theirs = [m.group(i) for i in (4, 5, 6, 7, 8, 9, 10, 11)]
        for name, x, y in zip(("n", "diff", "lo", "hi", "b", "c", "p", "p Holm"), mine, theirs):
            if x != y:
                bad.append(f"{m.group(1)} {m.group(2)}-{m.group(3)} {name}: recomputed {x}, SUMMARY.md {y}")
            else:
                n_ok += 1
    n_rows = len(row.findall(txt))
    if n_rows != len(arms):
        bad.append(f"SUMMARY.md has {n_rows} unit x arm rows, recomputed {len(arms)}")
    if seen != len(comps):
        bad.append(f"SUMMARY.md has {seen} comparisons, recomputed {len(comps)}")
    for b in bad:
        print("MISMATCH", b)
    print(f"check vs SUMMARY.md: {n_ok} values match, {len(bad)} mismatches")
    assert not bad, "recomputed numbers differ from SUMMARY.md"


# ---------------------------------------------------------------- figures
def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42, "axes.edgecolor": INK2,
        "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "lines.linewidth": 1.2,
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
    return plt


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))


def role_of(roles):
    return next(r for r in ("G", "O", "E", "pH") if r in roles)


def fig_a(plt, M, arms, out):
    fig, ax = plt.subplots(figsize=(7.16, 2.5))
    w = 0.26
    off = {"pH": -w, "G": 0.0, "E": w}
    for i, lab in enumerate(ORDER):
        u = M["units"][lab]
        for role in ("pH", "G", "E"):
            a = arms[(lab, u["arms"][role])]
            x = i + off[role]
            ax.bar(x, a["all"], w * 0.92, color=COL[role], edgecolor="white", linewidth=0.5, zorder=2)
            ax.errorbar(x, a["all"], yerr=[[a["all"] - a["ci"][0]], [a["ci"][1] - a["all"]]], fmt="none",
                        ecolor=INK, elinewidth=0.8, capsize=1.6, capthick=0.8, zorder=3)
        if u["arms"]["O"] != u["arms"]["G"]:
            a = arms[(lab, u["arms"]["O"])]
            x = i + off["G"]
            ax.errorbar(x, a["all"], yerr=[[a["all"] - a["ci"][0]], [a["ci"][1] - a["all"]]], fmt=MRK["O"], ms=5,
                        mfc=COL["O"], mec=INK, mew=0.6, ecolor=INK, elinewidth=0.8, capsize=1.6, zorder=4)
            sval = u["arms"]["O"][1:]
            ax.annotate(f"s = {float(sval[0] + '.' + sval[1:]):g}", (x, a["ci"][1]), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=8, color=INK)
        else:   # own best s = 0.13: the s = 0.13 bar is also the own-best-s result
            a = arms[(lab, u["arms"]["G"])]
            ax.plot(i + off["G"], a["all"], MRK["O"], ms=5, mfc=COL["O"], mec=INK, mew=0.6, zorder=4)
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels([XLAB.get(x, x) for x in ORDER])
    ax.set_ylim(0, 1.12)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("goal success (fraction of goals)")
    ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    h = [plt.Rectangle((0, 0), 1, 1, color=COL[r], label=NAME[r]) for r in ("pH", "G", "E")]
    h.append(plt.Line2D([], [], marker=MRK["O"], ls="none", mfc=COL["O"], mec=INK, mew=0.6, ms=5,
                           label="own best s (= 0.13 unless labelled)"))
    ax.legend(handles=h, ncol=4, loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False, handlelength=1.2,
              columnspacing=1.2, borderaxespad=0.2)
    save(fig, out, "fig_h1_success")
    plt.close(fig)


def fig_b(plt, M, comps, out, capped):
    fig, ax = plt.subplots(figsize=(3.5, 4.1))
    off = {"pH": 0.22, "E": 0.0, "O": -0.22}
    for c in comps:
        y = len(ORDER) - 1 - ORDER.index(c["unit"]) + off[c["role"]]
        r = c["role"]
        sig = c["p_holm"] < 0.05
        ax.plot([100 * c["ci"][0], 100 * c["ci"][1]], [y, y], color=COL[r], lw=1.4, solid_capstyle="butt", zorder=2)
        ax.plot(100 * c["diff"], y, MRK[r], ms=5, mec=COL[r] if r != "O" else INK, mew=0.9,
                mfc=COL[r] if sig else "white", zorder=3)
        if r == "O" and c["unit"] in capped:
            ax.annotate("capped", (100 * c["ci"][1], y), xytext=(4, 0), textcoords="offset points", va="center",
                        fontsize=8, color=INK2)
    ax.axvline(0, color=INK, lw=0.8, zorder=1)
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels([YLAB.get(x, x) for x in ORDER[::-1]])
    ax.set_ylim(-0.6, len(ORDER) - 0.4)
    ax.set_xlim(-75, 25)
    ax.set_xlabel("first-goal success difference vs s = 0.13 (pp)")
    ax.xaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    h = [plt.Line2D([], [], marker=MRK[r], color=COL[r], mec=COL[r] if r != "O" else INK, mew=0.9, ms=5, lw=1.4,
                    label=f"{NAME[r]} $-$ s = 0.13") for r in ("pH", "E", "O")]
    h += [plt.Line2D([], [], marker="o", ls="none", mfc=INK2, mec=INK2, ms=5, label="Holm p < 0.05"),
          plt.Line2D([], [], marker="o", ls="none", mfc="white", mec=INK2, ms=5, label="n.s.")]
    ax.legend(handles=h, ncol=2, loc="upper left", bbox_to_anchor=(-0.32, -0.13), frameon=False, handlelength=1.6,
              columnspacing=0.8)
    save(fig, out, "fig_h1_contrasts")
    plt.close(fig)


def fig_c(plt, M, arms, out):
    units = [x for x in ORDER if x.startswith("cube")]
    mass = [M["units"][x]["mass_g"] or float(x.split()[1]) for x in units]   # default cube (50 g): mass_g None
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    dx = {"pH": 0.955, "G": 0.985, "E": 1.015, "O": 1.045}       # small multiplicative dodge on the log axis
    for role in ("pH", "G", "E", "O"):
        vs = [M["units"][x]["arms"][role] for x in units]
        a = [arms[(x, v)] for x, v in zip(units, vs)]
        y = np.array([z["all"] for z in a])
        lo = np.array([z["ci"][0] for z in a])
        hi = np.array([z["ci"][1] for z in a])
        xm = np.array(mass) * dx[role]
        ax.fill_between(mass, lo, hi, color=COL[role], alpha=0.12, lw=0, zorder=1)
        if role == "O":   # hollow + dashed: where the best s is 0.13 it coincides with the s = 0.13 point below it
            ax.errorbar(xm, y, yerr=[y - lo, hi - y], color=COL[role], marker=MRK[role], ms=6.5, mfc="none",
                        mec=INK, mew=0.8, elinewidth=0.8, capsize=1.5, lw=1.2, ls=(0, (3, 1.5)),
                        label="best s per mass", zorder=4)
        else:
            ax.errorbar(xm, y, yerr=[y - lo, hi - y], color=COL[role], marker=MRK[role], ms=4.5, mec=COL[role],
                        mew=0.6, elinewidth=0.8, capsize=1.5, lw=1.2, label=NAME[role], zorder=3)
        if role == "O":
            for xx, yy, v in zip(xm, hi, vs):
                ax.annotate(f"{float(v[1] + '.' + v[2:]):g}", (xx, yy), xytext=(0, 2), textcoords="offset points",
                            ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_xscale("log")
    ax.set_xticks(mass)
    ax.set_xticklabels([f"{m:g}" for m in mass])
    ax.minorticks_off()
    ax.set_xlim(4, 1300)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("cube mass (g)")
    ax.set_ylabel("goal success (fraction of goals)")
    ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.legend(loc="lower left", bbox_to_anchor=(0.28, 0.02), frameon=False, handlelength=2.0, borderaxespad=0.2)
    save(fig, out, "fig_h1_mass_sweep")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=f"{H1}/h1t/runs")
    ap.add_argument("--manifest", default=os.path.expanduser("~/ci_mpc_runs/vec_env/h1t_manifest.json"))
    ap.add_argument("--summary", default=os.path.join(RES, "SUMMARY.md"))
    ap.add_argument("--sizing", default=os.path.join(REPO, "docs", "results", "h1_coarse", "sizing_final.json"))
    ap.add_argument("--out", default=os.path.join(RES, "figs"))
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--no-check", action="store_true")
    a = ap.parse_args()
    M, per, n_runs = load(a.runs, a.manifest, a.procs)
    print(f"{n_runs} runs read, {sum(len(x) for x in per.values())} with goals")
    arms, comps = stats(M, per)
    if not a.no_check:
        check(arms, comps, a.summary)
    capped = {u["unit"] for u in json.load(open(a.sizing))["units"] if u.get("N_raw", 0) > 150}
    os.makedirs(a.out, exist_ok=True)
    plt = style()
    fig_a(plt, M, arms, a.out)
    fig_b(plt, M, comps, a.out, capped)
    fig_c(plt, M, arms, a.out)
    print("written:", ", ".join(f"fig_h1_{x}.pdf/png" for x in ("success", "contrasts", "mass_sweep")), "in", a.out)


if __name__ == "__main__":
    main()
