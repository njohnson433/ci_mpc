"""H1 test stage: goal success vs graspability of the final pose, per unit x arm (2026-12-14).

Reads the per-attempt v2 hand-check labels (owner session, label_sg.py --hand v2 --off-table:
~/ci_mpc_runs/h1_labels_v2/h1t/runs/<config>/s<seed>/attempts_labeled_v2.csv) of the test-stage runs:
  success            goal reached (5 mm / 0.1 rad within 90 s; the 38 off_table attempts are all failures)
  hand_graspable_v2  the target's pose at the end of the attempt can be grasped by the hand (v2 check: the hand opens
                     to object width + 16 mm, closing sweep collision-free against the neighbours; a target that left
                     the table counts as not graspable)
Bars: success & graspable (solid) + success & not graspable (light); tick: final pose graspable whatever the outcome.
95 % run-cluster bootstrap CIs (B 4000, rng 0). Checks every fraction against summary_data.json (all5, sg_v2,
grasp_v2). Output: docs/results/h1_test/figs/fig_h1_success_graspable.(pdf|png) + SUCCESS_GRASPABLE.md.

    ~/venvs/mjc3/bin/python scripts/h1/plot_success_graspable.py
"""
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_h1_test as PT  # noqa: E402

LAB = os.path.expanduser("~/ci_mpc_runs/h1_labels_v2/h1t/runs")
MANIFEST = os.path.expanduser("~/ci_mpc_runs/vec_env/h1t_manifest.json")
OUT = PT.RES


def boot(k, n, rng, B=4000):
    k, n = np.asarray(k, float), np.asarray(n, float)
    i = rng.integers(0, len(k), (B, len(k)))
    r = k[i].sum(1) / np.maximum(n[i].sum(1), 1)
    return float(k.sum() / n.sum()), (float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5)))


CRIT = "5mm"          # "5mm" (ours, primary) or "pa" (Push Anything tight: 20 mm / 0.1 rad), --criterion
SUF = {"5mm": "", "pa": "_pa"}
TOLTXT = {"5mm": "5 mm / 0.1 rad within 90 s", "pa": "PA tight criterion, 20 mm / 0.1 rad within 90 s"}
PA_CACHE = os.path.expanduser("~/ci_mpc_runs/vec_env/h1/test_eval/pa_attempts.json")


def pa_attempts(procs=4):
    """{(config, seed, attempt_id): first time [s] the target is within 20 mm / 0.1 rad in the attempt, or None};
    summary_h1.one_run on traj.npz (the code behind PA_CRITERION.md), cached."""
    if os.path.exists(PA_CACHE):
        return {tuple(k.split("|"))[:2] + (k.split("|")[2],): v for k, v in json.load(open(PA_CACHE)).items()}
    from multiprocessing import Pool
    sys.path.insert(0, os.path.expanduser("~/ci_mpc_runs/vec_env/h1/test_eval"))
    import summary_h1 as S
    M = json.load(open(MANIFEST))
    jobs = sorted({(r["config"], r["seed"]) for r in M["runs"]})
    with Pool(procs) as p:
        res = p.map(S.one_run, jobs, chunksize=8)
    out = {f"{c}|{sd}|{x['a']}": x["pa"] for c, sd, _, att in res for x in att}
    json.dump(out, open(PA_CACHE, "w"))
    return {tuple(k.split("|"))[:2] + (k.split("|")[2],): v for k, v in out.items()}


def main():
    global CRIT
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--criterion", choices=["5mm", "pa"], default="5mm")
    ap.add_argument("--procs", type=int, default=4)
    CRIT = ap.parse_args().criterion
    PA = OFF = None
    if CRIT == "pa":
        PA = pa_attempts(ap.parse_args().procs)
        OFF = {}
        for r in json.load(open(os.path.expanduser("~/ci_mpc_runs/vec_env/h1/test_eval/off_table_h1t_final.json")))["rows"]:
            c, sd = r["run"].rstrip("/").split("/")[-2:]
            OFF[(c, sd[1:], r["attempt_id"])] = bool(r["off_table"])
    M = json.load(open(MANIFEST))
    ref = json.load(open(f"{OUT}/summary_data.json"))["units"]
    unit_of = {(u["object"], u["mass_g"], v): lab for lab, u in M["units"].items() for v in u["variants"]}
    per = defaultdict(list)
    seen = set()
    for r in M["runs"]:
        k = (r["config"], r["seed"])
        if k in seen:
            continue
        seen.add(k)
        f = f"{LAB}/{r['config']}/s{r['seed']}/attempts_labeled_v2.csv"
        A = list(csv.DictReader(open(f))) if os.path.exists(f) else []
        if not A:
            continue
        g = [x["hand_graspable_v2"] == "True" for x in A]
        if CRIT == "pa":
            key = [(r["config"], str(r["seed"]), x["attempt_id"]) for x in A]
            pt = [PA.get(k) for k in key]
            s = [p is not None and not OFF.get(k, False) for p, k in zip(pt, key)]
            T = [p for p, ok in zip(pt, s) if ok]
        else:
            s = [x["success"] == "True" for x in A]
            T = [float(x["t_first_5mm_0.1rad"]) for x in A if x["success"] == "True"]
        per[(unit_of[(r["object"], r["mass_g"], r["variant"])], r["variant"])].append(
            (sum(a and b for a, b in zip(s, g)), sum(a and not b for a, b in zip(s, g)), sum(g), sum(s), len(A), T))
    rng = np.random.default_rng(0)
    arms, bad = {}, []
    for (u, v), R in per.items():
        n = [x[4] for x in R]
        sg, sg_ci = boot([x[0] for x in R], n, rng)
        sn, _ = boot([x[1] for x in R], n, rng)
        gr, gr_ci = boot([x[2] for x in R], n, rng)
        su, su_ci = boot([x[3] for x in R], n, rng)
        T = np.array([t for x in R for t in x[5]])
        # run-cluster bootstrap CI of the mean time to goal (successful attempts)
        sums = np.array([sum(x[5]) for x in R])
        cnt = np.array([len(x[5]) for x in R])
        ii = rng.integers(0, len(R), (4000, len(R)))
        mb = sums[ii].sum(1) / np.maximum(cnt[ii].sum(1), 1)
        arms[(u, v)] = dict(sg=sg, sg_ci=sg_ci, s_not_g=sn, grasp=gr, grasp_ci=gr_ci, success=su, success_ci=su_ci,
                            attempts=sum(n), runs=len(R), t_mean=float(T.mean()), t_sd=float(T.std(ddof=1)),
                            t_mean_ci=(float(np.percentile(mb, 2.5)), float(np.percentile(mb, 97.5))),
                            t_med=float(np.median(T)), n_succ=len(T))
        r0 = ref[u]["arms"][v]
        if CRIT == "pa":
            for key, k0 in (("success", "allpa"), ("grasp", "grasp_v2")):
                if abs(arms[(u, v)][key] - r0[k0]) > 1e-9:
                    bad.append(f"{u} {v} {key} {arms[(u, v)][key]:.6f} vs summary {r0[k0]:.6f}")
            continue
        if abs(arms[(u, v)]["t_med"] - r0["t_med"]) > 1e-6:
            bad.append(f"{u} {v} t_med {arms[(u, v)]['t_med']:.3f} vs summary {r0['t_med']:.3f}")
        for key, k0 in (("sg", "sg_v2"), ("grasp", "grasp_v2"), ("success", "all5")):
            if abs(arms[(u, v)][key] - r0[k0]) > 1e-9:
                bad.append(f"{u} {v} {key} {arms[(u, v)][key]:.6f} vs summary {r0[k0]:.6f}")
    print(f"check vs summary_data.json: {'all match' if not bad else bad}")
    write_md(M, arms)
    figure(M, arms)
    table_images(M, arms)
    if bad:
        sys.exit(1)


def write_md(M, arms):
    L = ["# H1 test stage: goal success vs graspable final pose" + (" (PA success criterion)" if CRIT == "pa" else ""), "",
         "Generated by `scripts/h1/plot_success_graspable.py` from the per-attempt v2 hand-check labels; every fraction "
         "is checked against `summary_data.json`. Fractions of all attempts (goals) per unit x arm, 95 % run-cluster "
         "bootstrap CIs. **Graspable** = the target's pose at the end of the attempt passes the v2 hand check (hand "
         "opens to object width + 16 mm, closing sweep free of the neighbours; a target that left the table is not "
         "graspable). Success = " + TOLTXT[CRIT] + " (off_table = failure)." + (
             " The attempts are the same as for the 5 mm criterion (`SUCCESS_GRASPABLE.md`): an attempt runs until the "
             "target is within 5 mm / 0.1 rad or 90 s, so the graspable pose is the pose at that end, not at the moment "
             "the 20 mm box is first reached. PA success is evaluated on the logged trajectory (as in "
             "`PA_CRITERION.md`)." if CRIT == "pa" else ""), "",
         "| unit | arm | attempts | success | **success & graspable** [95 % CI] | success, not graspable | "
         "final pose graspable (any outcome) [95 % CI] | graspable given success |", "|---|---|---|---|---|---|---|---|"]
    nm = {"pH": "part scale", "s013": "s = 0.13", "e0043": "two-scale", "s0043": "own best s = 0.043",
          "s04": "own best s = 0.4"}
    for u in PT.ORDER:
        for v in M["units"][u]["variants"]:
            a = arms[(u, v)]
            gs = a["sg"] / a["success"] if a["success"] else float("nan")
            L.append(f"| {u} | {nm.get(v, v)} | {a['attempts']} | {100 * a['success']:.1f} | **{100 * a['sg']:.1f}** "
                     f"[{100 * a['sg_ci'][0]:.1f}, {100 * a['sg_ci'][1]:.1f}] | {100 * a['s_not_g']:.1f} | "
                     f"{100 * a['grasp']:.1f} [{100 * a['grasp_ci'][0]:.1f}, {100 * a['grasp_ci'][1]:.1f}] | "
                     f"{100 * gs:.1f} |")
    L += ["", "## Scenes and time to reach the goal", "",
          "Scenes: test-stage scenes per object (new seeds, disjoint from the coarse-pass tuning scenes); every arm "
          "ran the same scenes. Scenes with goals: the goal setter found at least one push (the others had nothing to "
          "push, identical in every arm). Time to goal: simulated time from the start of the attempt (C3+ pushing; "
          "approach / retract excluded) until the target is first within " + ("20" if CRIT == "pa" else "5") + " mm and 0.1 rad, over the attempts that "
          "reached their goal; mean with 95 % run-bootstrap CI, SD and median.", "",
          "| unit | scenes | scenes with goals | arm | goals (attempts) | goals per scene | goals reached | "
          "**mean time to goal s** [95 % CI] | SD s | median s |", "|---|---|---|---|---|---|---|---|---|---|"]
    for u in PT.ORDER:
        U = M["units"][u]
        for j, v in enumerate(U["variants"]):
            a = arms[(u, v)]
            sc = f"{U['N']} | {a['runs']}" if j == 0 else " | "
            L.append(f"| {u if j == 0 else ''} | {sc} | {nm.get(v, v)} | {a['attempts']} | "
                     f"{a['attempts'] / a['runs']:.1f} | {a['n_succ']} | **{a['t_mean']:.1f}** "
                     f"[{a['t_mean_ci'][0]:.1f}, {a['t_mean_ci'][1]:.1f}] | {a['t_sd']:.1f} | {a['t_med']:.1f} |")
    tot_sc = sum(M["units"][u]["N"] for u in PT.ORDER)
    tot_g = sum(arms[(u, M["units"][u]["variants"][0])]["runs"] for u in PT.ORDER)
    L += ["", f"Total: {tot_sc} scenes, {tot_g} with goals; {sum(a['attempts'] for a in arms.values())} attempts in "
          f"{sum(a['runs'] for a in arms.values())} runs."]
    open(f"{OUT}/SUCCESS_GRASPABLE{SUF[CRIT].upper()}.md", "w").write("\n".join(L) + "\n")


def figure(M, arms):
    plt = PT.style()
    import matplotlib
    fig, ax = plt.subplots(figsize=(7.16, 2.7))
    w = 0.26
    off = {"pH": -w, "G": 0.0, "E": w}
    for i, lab in enumerate(PT.ORDER):
        u = M["units"][lab]
        for role in ("pH", "G", "E"):
            a = arms[(lab, u["arms"][role])]
            x = i + off[role]
            ax.bar(x, a["sg"], w * 0.92, color=PT.COL[role], edgecolor="white", linewidth=0.5, zorder=2)
            ax.bar(x, a["s_not_g"], w * 0.92, bottom=a["sg"], color=PT.COL[role], alpha=0.35, edgecolor="white",
                   linewidth=0.5, zorder=2)
            ax.errorbar(x, a["sg"], yerr=[[a["sg"] - a["sg_ci"][0]], [a["sg_ci"][1] - a["sg"]]], fmt="none",
                        ecolor=PT.INK, elinewidth=0.8, capsize=1.6, capthick=0.8, zorder=3)
            ax.plot([x - w * 0.42, x + w * 0.42], [a["grasp"]] * 2, color=PT.INK, lw=1.3, zorder=4,
                    solid_capstyle="butt")
        if u["arms"]["O"] != u["arms"]["G"]:
            a = arms[(lab, u["arms"]["O"])]
            ax.errorbar(i, a["sg"], yerr=[[a["sg"] - a["sg_ci"][0]], [a["sg_ci"][1] - a["sg"]]], fmt=PT.MRK["O"],
                        ms=5, mfc=PT.COL["O"], mec=PT.INK, mew=0.6, ecolor=PT.INK, elinewidth=0.8, capsize=1.6,
                        zorder=5)
            sval = u["arms"]["O"][1:]
            ax.annotate(f"s = {float(sval[0] + '.' + sval[1:]):g}", (i, max(a["sg_ci"][1], a["grasp"])),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8,
                        color=PT.INK)
    ax.set_xticks(range(len(PT.ORDER)))
    ax.set_xticklabels([PT.XLAB.get(x, x) for x in PT.ORDER])
    ax.set_ylim(0, 1.12)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("fraction of goals" + ("\n(PA: 20 mm / 0.1 rad)" if CRIT == "pa" else ""))
    ax.yaxis.grid(True, color=PT.GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    h = [matplotlib.patches.Patch(color=PT.COL[r], label=PT.NAME[r]) for r in ("pH", "G", "E")]
    h += [matplotlib.patches.Patch(facecolor="#9a9a9a", label="success & graspable"),
          matplotlib.patches.Patch(facecolor="#9a9a9a", alpha=0.35, label="success, not graspable"),
          plt.Line2D([], [], color=PT.INK, lw=1.3, label="graspable at end (any outcome)"),
          plt.Line2D([], [], marker=PT.MRK["O"], ls="none", mfc=PT.COL["O"], mec=PT.INK, mew=0.6, ms=5,
                     label="own best s (succ. & grasp.)")]
    ax.legend(handles=h, ncol=4, loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False, handlelength=1.2,
              columnspacing=1.0, borderaxespad=0.2)
    PT.save(fig, os.path.join(OUT, "figs"), "fig_h1_success_graspable" + SUF[CRIT])


NM = {"pH": "part scale", "s013": "s = 0.13", "e0043": "two-scale", "s0043": "own best s = 0.043",
      "s04": "own best s = 0.4"}


def _table_png(plt, header, rows, groups, widths, name, bold_col):
    """rows: list of cell lists; groups: index of the first row of each object (for shading / rules)."""
    n = len(rows)
    fig_h = 0.30 + 0.205 * (n + 1)
    fig, ax = plt.subplots(figsize=(7.16, fig_h))
    ax.axis("off")
    tb = ax.table(cellText=rows, colLabels=header, colWidths=widths, loc="upper center", cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(8)
    tb.auto_set_column_width(list(range(len(header))))      # columns sized to their content (no clipping)
    tb.scale(1.0, 1.25)
    shade = set()
    for gi, g0 in enumerate(groups):
        g1 = groups[gi + 1] if gi + 1 < len(groups) else n
        if gi % 2:
            shade.update(range(g0, g1))
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_linewidth(0.0)
        cell.PAD = 0.03
        if r == 0:
            cell.set_facecolor("#404040")
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
            cell.set_height(cell.get_height() * 2.6)
            continue
        cell.set_facecolor("#f0f0f0" if (r - 1) in shade else "white")
        if c == 0:
            cell.get_text().set_fontweight("bold")
        if c == bold_col:
            cell.get_text().set_fontweight("bold")
    PT.save(fig, os.path.join(OUT, "figs"), name)


def table_images(M, arms):
    plt = PT.style()
    # 1) success vs graspable
    P_ = "PA " if CRIT == "pa" else ""
    head = ["object", "arm", "goals", P_ + "success\n%", P_ + "success &\ngraspable %\n[95 % CI]", P_ + "success,\nnot\ngraspable %",
            "graspable\nat end (any\noutcome) %", "graspable\ngiven\n" + P_ + "success %"]
    rows, groups = [], []
    for u in PT.ORDER:
        groups.append(len(rows))
        for j, v in enumerate(M["units"][u]["variants"]):
            a = arms[(u, v)]
            rows.append([PT.YLAB.get(u, u) if j == 0 else "", NM.get(v, v), f"{a['attempts']}",
                         f"{100 * a['success']:.1f}",
                         f"{100 * a['sg']:.1f} [{100 * a['sg_ci'][0]:.1f}, {100 * a['sg_ci'][1]:.1f}]",
                         f"{100 * a['s_not_g']:.1f}", f"{100 * a['grasp']:.1f}",
                         f"{100 * a['sg'] / a['success']:.1f}"])
    _table_png(plt, head, rows, groups, [0.11, 0.16, 0.07, 0.08, 0.17, 0.13, 0.15, 0.13], "table_h1_success_graspable" + SUF[CRIT], 4)
    # 2) scenes and time to goal
    head = ["object", "scenes\n(with\ngoals)", "arm", "goals", "goals\nper\nscene", ("goals\nreached\n(PA)" if CRIT == "pa" else "goals\nreached"),
            ("mean time to\n20 mm / 0.1 rad s\n[95 % CI]" if CRIT == "pa" else "mean time\nto goal s\n[95 % CI]"), "SD\ns", "median\ns"]
    rows, groups = [], []
    for u in PT.ORDER:
        U = M["units"][u]
        groups.append(len(rows))
        for j, v in enumerate(U["variants"]):
            a = arms[(u, v)]
            rows.append([PT.YLAB.get(u, u) if j == 0 else "", f"{U['N']} ({a['runs']})" if j == 0 else "", NM.get(v, v),
                         f"{a['attempts']}", f"{a['attempts'] / a['runs']:.1f}", f"{a['n_succ']}",
                         f"{a['t_mean']:.1f} [{a['t_mean_ci'][0]:.1f}, {a['t_mean_ci'][1]:.1f}]",
                         f"{a['t_sd']:.1f}", f"{a['t_med']:.1f}"])
    _table_png(plt, head, rows, groups, [0.11, 0.11, 0.16, 0.07, 0.09, 0.08, 0.18, 0.06, 0.08], "table_h1_time_to_goal" + SUF[CRIT], 6)


if __name__ == "__main__":
    main()
