#!/usr/bin/env python3
"""H1 / S1 report from attempts.csv (scripts/h1/collect.py), 2026-12-09.

    report.py summary BATCH [BATCH ...] [--out DIR]     per-config table, success-vs-s plot, report.md
    report.py power   BATCH [...] --a PDH1p --b PDH1s04 [--delta 0.15]     McNemar sample size from tuning first goals
    report.py test    BATCH [...] --part PDH1p --fixed PDH1sX --two PDH1eY  paired tests (test stage)

Definitions
  goal success     true pose within 5 mm AND 0.1 rad at some step within 90 s (episode_rules); Wilson 95 % interval
  looser levels    first time the level was met is not NaN (5 mm only, 5 mm + 0.2 rad, 10 mm + 0.2 rad)
  hand_graspable   3-D open-hand check at the final pose; planner_graspable = plan_push's 2-D rule at the final pose
  first goals      attempt 0 of each scene: the only attempts paired across configs (later goals depend on the config)
  per-scene        goals reached / goals attempted; full declutter = the planner's final state has every pin graspable
Tests (test stage): exact McNemar on first goals; scene bootstrap (10,000 resamples, paired scenes) of the difference in
per-scene reach rate and in the full-declutter rate; Holm over the two contrasts part vs fixed, part vs two-scale.
"""
import os as _os  # noqa: E402  (environment check before numpy is imported)
import sys as _sys  # noqa: E402
if __name__ == "__main__":
    _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "ci_mpc_planner"))
    from ci_mpc_planner import run_env as _run_env
    _run_env.require(_os.path.basename(__file__))
import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd

LEVEL_COLS = {"5 mm + 0.1 rad": "t_first_5mm_0.1rad_s", "5 mm": "t_first_5mm_s", "5 mm + 0.2 rad": "t_first_5mm_0.2rad_s",
              "10 mm + 0.2 rad": "t_first_10mm_0.2rad_s"}


def load(batches):
    D = pd.concat([pd.read_csv(os.path.join(os.path.expanduser(b), "attempts.csv")) for b in batches], ignore_index=True)
    for c in ("goal_success", "hand_graspable", "planner_graspable", "goal_pose_graspable", "first_goal", "timeout"):
        if c in D:
            D[c] = D[c].map(lambda v: {"True": True, "False": False, True: True, False: False}.get(v, np.nan))
    return D.drop_duplicates(["config", "scene", "attempt"], keep="last")


def wilson(k, n, z=1.96):
    if n == 0:
        return (math.nan, math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def fmt(k, n):
    p, lo, hi = wilson(k, n)
    return f"{k}/{n} = {p:.2f} [{lo:.2f}, {hi:.2f}]" if n else "-"


def label(cfg, g):
    m = g["s_mode"].iloc[0]
    return {"part": "part scale", "fixed": f"fixed s {g['s'].iloc[0]:g}", "two_scale": f"two-scale c_eta {g['c_eta'].iloc[0]:g}"}.get(m, cfg)


def config_rows(D):
    out = []
    for cfg, g in D.groupby("config", sort=False):
        n = len(g)
        gs = g["goal_success"] == True                                   # noqa: E712
        hg = g["hand_graspable"]
        has = hg.notna()
        f = g[g["first_goal"] == True]                                   # noqa: E712
        per = g.groupby("scene").agg(reached=("goal_success", "sum"), tried=("goal_success", "size"),
                                     full=("scene_all_planner_graspable", "last"))
        r = dict(config=cfg, label=label(cfg, g), s_mode=g["s_mode"].iloc[0], s=g["s"].iloc[0], c_eta=g["c_eta"].iloc[0],
                 scenes=g["scene"].nunique(), attempts=n, success=int(gs.sum()),
                 first_n=len(f), first_success=int((f["goal_success"] == True).sum()),      # noqa: E712
                 levels={k: int(g[c].notna().sum()) for k, c in LEVEL_COLS.items()},
                 hand_n=int(has.sum()), hand_ok=int((hg == True).sum()),                    # noqa: E712
                 combos={f"goal{int(a)}_hand{int(b)}": int(((gs == a) & (hg == b)).sum()) for a in (True, False) for b in (True, False)},
                 hand_given_success=(int(((hg == True) & gs).sum()), int((has & gs).sum())),     # noqa: E712
                 hand_given_fail=(int(((hg == True) & ~gs).sum()), int((has & ~gs).sum())),      # noqa: E712
                 hand_vs_planner_disagree=(int((has & (hg != g["planner_graspable"])).sum()), int(has.sum())),
                 goal_pose_ok=(int((g["goal_pose_graspable"] == True).sum()), int(g["goal_pose_graspable"].notna().sum())),   # noqa: E712
                 t_median=float(g.loc[gs, "time_to_goal_s"].median()) if gs.any() else math.nan,
                 art_mm=float(g["artifact_mm_mean"].mean()) if "artifact_mm_mean" in g else math.nan,
                 art_share=float(g["artifact_share"].mean()) if "artifact_share" in g else math.nan,
                 phantom=float(g["phantom_share"].mean()) if "phantom_share" in g else math.nan,
                 scene_rate=float((per["reached"] / per["tried"]).mean()),
                 full_declutter=(int((per["full"] == True).sum()), len(per)),              # noqa: E712
                 table_contact=int((g.get("hand_table_contact") == True).sum()) if "hand_table_contact" in g else 0)   # noqa: E712
        out.append(r)
    key = {"part": 0, "fixed": 1, "two_scale": 2}
    return sorted(out, key=lambda r: (key.get(r["s_mode"], 3), r["s"] if r["s"] == r["s"] else 0, r["c_eta"] if r["c_eta"] == r["c_eta"] else 0))


def table_md(R):
    L = ["| config | scenes | goal success (all attempts) | first goals | 5 mm | 5 mm + 0.2 rad | 10 mm + 0.2 rad | hand-graspable | "
         "goal+ hand+ | goal+ hand- | goal- hand+ | goal- hand- | hand != planner | goal pose graspable | median t [s] | "
         "artifact [mm] | phantom share | per-scene reach | full declutter |", "|" + "---|" * 19]
    for r in R:
        c = r["combos"]
        L.append(f"| {r['label']} | {r['scenes']} | {fmt(r['success'], r['attempts'])} | {fmt(r['first_success'], r['first_n'])} | "
                 f"{r['levels']['5 mm'] / r['attempts']:.2f} | {r['levels']['5 mm + 0.2 rad'] / r['attempts']:.2f} | "
                 f"{r['levels']['10 mm + 0.2 rad'] / r['attempts']:.2f} | {fmt(r['hand_ok'], r['hand_n'])} | "
                 f"{c['goal1_hand1']} | {c['goal1_hand0']} | {c['goal0_hand1']} | {c['goal0_hand0']} | "
                 f"{r['hand_vs_planner_disagree'][0]}/{r['hand_vs_planner_disagree'][1]} | "
                 f"{r['goal_pose_ok'][0]}/{r['goal_pose_ok'][1]} | {r['t_median']:.0f} | {r['art_mm']:.1f} | {r['phantom']:.2f} | "
                 f"{r['scene_rate']:.2f} | {r['full_declutter'][0]}/{r['full_declutter'][1]} |")
    return "\n".join(L)


def plot(R, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    F = [r for r in R if r["s_mode"] == "fixed"]
    if F:
        s = np.array([r["s"] for r in F])
        for key_k, key_n, col, lab in (("success", "attempts", "tab:blue", "goal success, fixed s"),
                                       ("hand_ok", "hand_n", "tab:orange", "hand-graspable, fixed s")):
            W = np.array([wilson(r[key_k], r[key_n]) for r in F])
            ax.errorbar(s, W[:, 0], yerr=[W[:, 0] - W[:, 1], W[:, 2] - W[:, 0]], marker="o", color=col, capsize=3, label=lab)
    for r in R:
        if r["s_mode"] == "part":
            for key_k, key_n, col, ls in (("success", "attempts", "tab:blue", "--"), ("hand_ok", "hand_n", "tab:orange", "--")):
                p, lo, hi = wilson(r[key_k], r[key_n])
                ax.axhline(p, color=col, ls=ls, lw=1.2)
                ax.axhspan(lo, hi, color=col, alpha=0.08)
            ax.plot([], [], color="0.3", ls="--", label="part scale (dashed, band = 95 % interval)")
    T = [r for r in R if r["s_mode"] == "two_scale"]
    if T:
        ce = np.array([r["c_eta"] for r in T])
        for key_k, key_n, col, lab in (("success", "attempts", "tab:blue", "goal success, two-scale (x = c_eta)"),
                                       ("hand_ok", "hand_n", "tab:orange", "hand-graspable, two-scale")):
            W = np.array([wilson(r[key_k], r[key_n]) for r in T])
            ax.errorbar(ce * 1.04, W[:, 0], yerr=[W[:, 0] - W[:, 1], W[:, 2] - W[:, 0]], marker="s", mfc="white", ls=":",
                        color=col, capsize=3, label=lab)
    ax.set_xscale("log")
    ax.set_xlabel("s (fixed)  /  c_eta (two-scale)")
    ax.set_ylabel("rate over attempts")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)


def first_pairs(D, a, b):
    """paired first goals (scene-matched): arrays of success for configs a, b."""
    f = D[D["first_goal"] == True]                                       # noqa: E712
    A = f[f["config"] == a].set_index("scene")
    B = f[f["config"] == b].set_index("scene")
    sc = sorted(set(A.index) & set(B.index))
    return sc, A.loc[sc], B.loc[sc]


def mcnemar(xa, xb):
    """exact two-sided McNemar: (b01 = a fail & b ok, b10 = a ok & b fail, p)."""
    xa, xb = np.asarray(xa, bool), np.asarray(xb, bool)
    n01, n10 = int((~xa & xb).sum()), int((xa & ~xb).sum())
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    from math import comb
    k = min(n01, n10)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return n01, n10, p


def boot(D, a, b, col, n=10000, seed=0):
    """scene bootstrap of mean_b - mean_a of a per-scene quantity `col` ("rate" or "full")."""
    def per(cfg):
        g = D[D["config"] == cfg].groupby("scene").agg(reached=("goal_success", "sum"), tried=("goal_success", "size"),
                                                       full=("scene_all_planner_graspable", "last"),
                                                       hand=("hand_graspable", lambda v: float(np.mean(v == True))))     # noqa: E712
        g["rate"] = g["reached"] / g["tried"]
        g["full"] = (g["full"] == True).astype(float)                    # noqa: E712
        return g
    A, B = per(a), per(b)
    sc = sorted(set(A.index) & set(B.index))
    d = (B.loc[sc, col] - A.loc[sc, col]).to_numpy(float)
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(len(d), size=(n, len(d)))].mean(1)
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float(p), len(sc)


def holm(ps):
    o = np.argsort(ps)
    adj, m, run = np.zeros(len(ps)), len(ps), 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def n_mcnemar(p_disc, delta, alpha=0.05, power=0.8):
    """pairs needed for McNemar (Connor 1987): discordant share p_disc, difference delta."""
    from statistics import NormalDist
    za, zb = NormalDist().inv_cdf(1 - alpha / 2), NormalDist().inv_cdf(power)
    return math.ceil((za * math.sqrt(p_disc) + zb * math.sqrt(max(p_disc - delta ** 2, 0.0))) ** 2 / delta ** 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["summary", "power", "test"])
    ap.add_argument("batches", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--a")
    ap.add_argument("--b", nargs="*")
    ap.add_argument("--delta", type=float, default=0.15)
    ap.add_argument("--part")
    ap.add_argument("--fixed")
    ap.add_argument("--two")
    a = ap.parse_args()
    D = load(a.batches)
    out = os.path.expanduser(a.out or a.batches[0])
    if a.cmd == "summary":
        R = config_rows(D)
        md = table_md(R)
        plot(R, os.path.join(out, "success_vs_s.png"))
        json.dump(R, open(os.path.join(out, "summary.json"), "w"), indent=1, default=float)
        open(os.path.join(out, "report.md"), "w").write(
            "# H1 / S1 summary\n\nGoal success = true pose within 5 mm AND 0.1 rad within 90 s; [..] = Wilson 95 %.\n\n" + md + "\n")
        print(md)
    elif a.cmd == "power":
        for b in a.b:
            sc, A, B = first_pairs(D, a.a, b)
            xa, xb = A["goal_success"] == True, B["goal_success"] == True      # noqa: E712
            n01, n10, p = mcnemar(xa, xb)
            pd_ = (n01 + n10) / max(len(sc), 1)
            dl = abs(xb.mean() - xa.mean())
            print(f"{a.a} vs {b}: {len(sc)} paired first goals, success {xa.mean():.2f} vs {xb.mean():.2f}, discordant "
                  f"{n01}+{n10} ({pd_:.2f}); observed diff {dl:.2f}")
            for al, tag in ((0.05, "alpha 0.05"), (0.025, "alpha 0.025 (Holm, 2 contrasts)")):
                lo = n_mcnemar(max(pd_, a.delta), a.delta, al)
                hi = n_mcnemar(min(1.0, xa.mean() * (1 - xb.mean()) + xb.mean() * (1 - xa.mean())), a.delta, al)
                print(f"   scenes for delta {a.delta:.2f}, power 0.8, {tag}: {lo} (observed discordance) .. {hi} (independent arms)")
    else:
        res = []
        for b, tag in ((a.fixed, "part vs best fixed s"), (a.two, "part vs two-scale")):
            for col, name in (("goal_success", "goal success"), ("hand_graspable", "hand-graspable")):
                sc, A, B = first_pairs(D, a.part, b)
                n01, n10, p = mcnemar(A[col] == True, B[col] == True)          # noqa: E712
                res.append(dict(contrast=tag, label=name, test="McNemar, first goals", n=len(sc), a=float((A[col] == True).mean()),     # noqa: E712
                                b=float((B[col] == True).mean()), n01=n01, n10=n10, p=p))                                      # noqa: E712
            for col, name in (("rate", "per-scene goals reached / attempted"), ("full", "full declutter"), ("hand", "per-scene hand-graspable share")):
                d, lo, hi, p, n = boot(D, a.part, b, col)
                res.append(dict(contrast=tag, label=name, test="scene bootstrap", n=n, diff=d, lo=lo, hi=hi, p=p))
        for lab in sorted({r["label"] for r in res}):
            idx = [i for i, r in enumerate(res) if r["label"] == lab]
            for i, pa in zip(idx, holm([res[i]["p"] for i in idx])):
                res[i]["p_holm"] = pa
        json.dump(res, open(os.path.join(out, "tests.json"), "w"), indent=1)
        for r in res:
            print(json.dumps(r))


if __name__ == "__main__":
    main()
