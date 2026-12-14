"""H1 test stage: final summary numbers + figures (vec session, 2026-12-14).

Reads the validated test-stage runs and writes tables.md, summary_data.json and figs/*.png next to this file.
- Goal success (5 mm / 0.1 rad within 90 s, off_table attempts = failures), per unit x arm: all goals with a
  run-cluster bootstrap 95 % CI (runs resampled within unit x arm, B 4000), first goals with Clopper-Pearson.
- Paired comparisons X - s013 (X = part scale pH, two-scale e0043, own best s for cube 22.6 g / 1 kg): exact McNemar
  on first goals, exact conditional 95 % CI (eval_test.mcnemar), Holm over all comparisons of the family, achieved
  power at the design d (sizing_final, power_h1.power_exact). Capped units marked.
- Secondary: time per goal (t_first_5mm_0.1rad of successful attempts), off_table (eval_final.json, with coarse),
  graspability v1 / v2 (owner's summary_h1t.json), PA tight criterion (2 cm / 0.1 rad within 90 s, from traj.npz on
  each attempt's sim-time window; the same code at 5 mm / 0.1 rad is checked against attempts.csv success on every
  attempt), GPU model per run (run_config.json "gpu").

    python3 summary_h1.py [--procs 8]
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.expanduser("~/wt_vecenv/scripts/h1"))
sys.path.insert(0, os.path.expanduser("~/wt_vecenv/ci_mpc_planner"))
import eval_test as ET  # noqa: E402
import power_h1 as PW  # noqa: E402

H1 = os.path.expanduser("~/ci_mpc_runs/vec_env/h1")
RUNS = f"{H1}/h1t/runs"
MANIFEST = os.path.expanduser("~/ci_mpc_runs/vec_env/h1t_manifest.json")
OT = f"{HERE}/off_table_h1t_final.json"
EVAL = f"{HERE}/eval_final.json"
SIZING = f"{H1}/coarse_eval/sizing_final.json"
LABELS = os.path.expanduser("~/ci_mpc_runs/h1_labels_v2/summary_h1t.json")
PA_POS, PA_YAW = 20.0, 0.1          # mm, rad (Push Anything tight tolerance)


def yaw(q):
    """heading of the body x axis projected on the table (quaternion x y z w); = 2 atan2(z, w) for an upright body,
    and still defined for a body lying upside down (nut / pin flipped at the start of an attempt)."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2 * (x * y + z * w), 1 - 2 * (y * y + z * z))


def first_hit(t, s, e, p, r, pos_tol, yaw_tol):
    m = (t > s) & (t <= e + 1e-9)
    q, tt = p[m], t[m]
    pe = np.hypot(q[:, 0] * 1e3 - float(r["goal_x"]), q[:, 1] * 1e3 - float(r["goal_y"]))
    sym = float(r["yaw_symmetry"])
    sym = sym if sym > 0 else 2 * np.pi       # 0 = no symmetry
    dy = np.mod(yaw(q[:, 3:7]) - float(r["goal_yaw"]), sym)
    ok = (pe < pos_tol) & (np.minimum(dy, sym - dy) < yaw_tol)
    return float(tt[ok][0] - s) if ok.any() else None


def one_run(job):
    cfg, seed = job
    d = f"{RUNS}/{cfg}/s{seed}"
    gpu = json.load(open(f"{d}/run_config.json")).get("exec_env", {}).get("gpu")
    A = sorted(csv.DictReader(open(f"{d}/attempts.csv")), key=lambda r: int(r["attempt_idx"]))
    if not A:
        return cfg, seed, gpu, []
    start = {}
    for r in csv.DictReader(open(f"{d}/cycles.csv")):
        start.setdefault(r["attempt_id"], float(r["sim_t_plan"]) - float(r["clock_start"]))
    z = np.load(f"{d}/traj.npz")
    t, P = z["t"], z["pins"]
    out = []
    for r in A:
        s = start.get(r["attempt_id"])
        tsucc = float(r["t_first_5mm_0.1rad"]) if r["success"] == "True" else None
        if s is None:
            out.append(dict(a=r["attempt_id"], fg=r["first_goal"] == "True", succ=r["success"] == "True",
                            t_succ=tsucc, pa=None, chk=None))
            continue
        e = s + min(float(r["clock_end"]), float(r["t_limit"]))
        b = int(r["target_id"])
        h5 = first_hit(t, s, e, P[:, b], r, float(r["pos_tol"]) * 1e3, float(r["yaw_tol"]))
        hp = first_hit(t, s, e, P[:, b], r, PA_POS, PA_YAW)
        out.append(dict(a=r["attempt_id"], fg=r["first_goal"] == "True", succ=r["success"] == "True",
                        t_succ=tsucc, pa=hp, chk=(h5 is not None) == (r["success"] == "True")))
    return cfg, seed, gpu, out


def boot_ci(per_run, B=4000, rng=None):
    """per_run: list of (k, n) per run -> pooled k/n with run-cluster bootstrap percentile 95 % CI."""
    k = np.array([x[0] for x in per_run], float)
    n = np.array([x[1] for x in per_run], float)
    if n.sum() == 0:
        return float("nan"), (float("nan"), float("nan"))
    idx = rng.integers(0, len(k), (B, len(k)))
    r = k[idx].sum(1) / np.maximum(n[idx].sum(1), 1)
    return float(k.sum() / n.sum()), (float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5)))


def holm(ps):
    o = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (m - i) * ps[j]))
        adj[j] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    M = json.load(open(MANIFEST))
    off = {}
    for r in json.load(open(OT))["rows"]:
        c, s = r["run"].rstrip("/").split("/")[-2:]
        off[(c, int(s[1:]), r["attempt_id"])] = bool(r["off_table"])
    EV = json.load(open(EVAL))
    SZ = {u["unit"]: u for u in json.load(open(SIZING))["units"]}
    LB = json.load(open(LABELS))
    unit_of = {}
    for lab, u in M["units"].items():
        for v in u["variants"]:
            unit_of[(u["object"], u["mass_g"], v)] = lab
    jobs, meta = [], {}
    for r in M["runs"]:
        k = (r["config"], r["seed"])
        if k not in meta:
            meta[k] = (unit_of[(r["object"], r["mass_g"], r["variant"])], r["variant"])
            jobs.append(k)
    with Pool(a.procs) as pool:
        res = pool.map(one_run, jobs, chunksize=8)

    gpus = Counter()
    chk = Counter()
    bad = []
    per = defaultdict(list)       # (unit, variant) -> per-run dicts
    for cfg, seed, gpu, att in res:
        gpus[gpu or "MISSING"] += 1
        lab, v = meta[(cfg, seed)]
        if not att:
            continue
        ks = kp = 0
        fg5 = fgp = None
        ts = []
        for x in att:
            ot = off.get((cfg, seed, x["a"]), False)
            s5 = x["succ"] and not ot
            sp = x["pa"] is not None and not ot
            chk[x["chk"]] += 1
            if x["chk"] is False:
                bad.append(f"{cfg}/s{seed} {x['a']} logged success {x['succ']}")
            ks += s5
            kp += sp
            if s5:
                ts.append(x["t_succ"])
            if x["fg"]:
                fg5, fgp = int(s5), int(sp)
        per[(lab, v)].append(dict(seed=seed, k5=ks, kp=kp, n=len(att), fg5=fg5, fgp=fgp, t=ts))

    rng = np.random.default_rng(0)
    units = {}
    for lab, u in M["units"].items():
        arms = {}
        for v in u["variants"]:
            R = per[(lab, v)]
            s5, ci5 = boot_ci([(x["k5"], x["n"]) for x in R], rng=rng)
            sp, cip = boot_ci([(x["kp"], x["n"]) for x in R], rng=rng)
            f = [x["fg5"] for x in R]
            fp = [x["fgp"] for x in R]
            T = np.array([t for x in R for t in x["t"]])
            e = EV["units"][lab]["arms"][v]
            lb = LB.get(f"{lab}|{v}", {})
            arms[v] = dict(
                roles=[k for k, x in u["arms"].items() if x == v], n_runs=len(R), attempts=sum(x["n"] for x in R),
                all5=s5, all5_ci=ci5, first5=float(np.mean(f)), first5_ci=ET.cp(int(sum(f)), len(f)), first_k=int(sum(f)),
                allpa=sp, allpa_ci=cip, firstpa=float(np.mean(fp)),
                t_med=float(np.median(T)) if len(T) else None,
                t_iqr=(float(np.percentile(T, 25)), float(np.percentile(T, 75))) if len(T) else None, n_goals=len(T),
                off=e["off_table"], off_rate=e["off_rate"], coarse_off=e["coarse_off"],
                grasp_v1=lb.get("hand_graspable"), grasp_v2=lb.get("hand_graspable_v2"),
                sg_v1=lb.get("sg1"), sg_v2=lb.get("sg2"))
        units[lab] = dict(N=u["N"], capped=EV["units"][lab]["capped"], arms=arms, variants=u["arms"])

    comps = []
    for lab, u in M["units"].items():
        G = u["arms"]["G"]
        fg = {v: {x["seed"]: x["fg5"] for x in per[(lab, v)]} for v in u["variants"]}
        sz = {c["pair"]: c for c in SZ.get(lab, {}).get("comps", [])}
        for role, name in (("pH", "part scale"), ("E", "two-scale"), ("O", "own best s")):
            v = u["arms"][role]
            if v == G:
                continue
            k = sorted(set(fg[v]) & set(fg[G]))
            X = np.array([fg[v][i] for i in k])
            Y = np.array([fg[G][i] for i in k])
            diff, p, ci, b, c, n = ET.mcnemar(X, Y)
            key = {"pH": "G-pH", "E": "E-G", "O": "O-G"}[role]
            dd = sz.get(key, {}).get("delta") or 0.20
            psi = (b + c) / n
            pw = PW.power_exact(n, max(psi, dd + 1e-6), dd, ET.ALPHA)
            comps.append(dict(unit=lab, comp=f"{name} - s 0.13", variants=f"{v} - {G}", n=n, diff=diff, ci=ci,
                              b=b, c=c, p=p, design_d=dd, power=pw,
                              capped=units[lab]["capped"] and role == "O"))
    for cmp_, ph in zip(comps, holm(np.array([x["p"] for x in comps]))):
        cmp_["p_holm"] = float(ph)

    out = dict(units=units, comps=comps, gpus=dict(gpus), check_5mm_vs_logged=dict(agree=chk[True],
               disagree=chk[False], no_window=chk[None], disagree_list=bad), validation=EV["validation"]["planned"],
               missing=len(EV["validation"]["missing"]), incomplete=len(EV["validation"]["incomplete"]))
    json.dump(out, open(f"{HERE}/summary_data.json", "w"), indent=1, default=float)
    write_tables(out)
    figures(out)
    print(f"5 mm recompute vs logged success: {dict(chk)}; GPU per run: {dict(gpus)}")
    for x in bad:
        print("  disagree:", x)


def f3(x):
    return "-" if x is None else f"{x:.3f}"


def write_tables(o):
    L = ["### Goal success per unit x arm (5 mm / 0.1 rad within 90 s; off_table = failure)", "",
         "| unit | arm | runs w/ goals | attempts | all goals [95 % CI] | first goal [95 % CI] |", "|---|---|---|---|---|---|"]
    for lab, u in o["units"].items():
        for v, a in u["arms"].items():
            L.append(f"| {lab} | {v} ({','.join(a['roles'])}) | {a['n_runs']} | {a['attempts']} | {a['all5']:.3f} "
                     f"[{a['all5_ci'][0]:.3f}, {a['all5_ci'][1]:.3f}] | {a['first5']:.3f} [{a['first5_ci'][0]:.3f}, "
                     f"{a['first5_ci'][1]:.3f}] |")
    L += ["", "### Paired comparisons (first goal, X - s 0.13; exact McNemar, Holm over all "
          f"{len(o['comps'])} comparisons)", "",
          "| unit | comparison | n | diff [95 % exact CI] | b / c | p | p Holm | design d | achieved power | |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for c in o["comps"]:
        L.append(f"| {c['unit']} | {c['comp']} ({c['variants']}) | {c['n']} | {c['diff']:+.3f} [{c['ci'][0]:+.3f}, "
                 f"{c['ci'][1]:+.3f}] | {c['b']} / {c['c']} | {c['p']:.2g} | {c['p_holm']:.2g} | {c['design_d']:.3f} | "
                 f"{c['power']:.2f} | {'**CAPPED** (N 150)' if c['capped'] else ''} |")
    L += ["", "### Secondary per unit x arm", "",
          "| unit | arm | time per goal s, median [IQR] (successful attempts only) | off_table test | off_table coarse | graspable v1 / v2 | "
          "success & graspable v1 / v2 | PA tight all / first |", "|---|---|---|---|---|---|---|---|"]
    for lab, u in o["units"].items():
        for v, a in u["arms"].items():
            co = a["coarse_off"]
            cs = f"{co[0]}/{co[1]} ({co[0] / max(co[1], 1):.1%})" if co else "n/a"
            tm = f"{a['t_med']:.1f} [{a['t_iqr'][0]:.1f}, {a['t_iqr'][1]:.1f}]" if a["t_med"] is not None else "-"
            L.append(f"| {lab} | {v} | {tm} | {a['off']}/{a['attempts']} ({a['off_rate']:.1%}) | {cs} | "
                     f"{f3(a['grasp_v1'])} / {f3(a['grasp_v2'])} | {f3(a['sg_v1'])} / {f3(a['sg_v2'])} | "
                     f"{a['allpa']:.3f} / {a['firstpa']:.3f} |")
    open(f"{HERE}/tables.md", "w").write("\n".join(L) + "\n")


COL = {"pH": "#f47230", "G": "#257de0", "E": "#00b894", "O": "#f2a600"}
MRK = {"pH": "s", "G": "o", "E": "^", "O": "D"}
NAME = {"pH": "part scale (pH)", "G": "s 0.13 (s013)", "E": "two-scale c_eta 0.043 (e0043)", "O": "own best s"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK, length=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def role_of(a):
    for r in ("G", "O", "E", "pH"):
        if r in a["roles"]:
            return r
    return a["roles"][0]


def figures(o):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(f"{HERE}/figs", exist_ok=True)
    labs = list(o["units"])
    off = {"pH": 0.27, "G": 0.09, "O": -0.09, "E": -0.27}

    fig, axs = plt.subplots(1, 2, figsize=(11, 7), sharey=True)
    for ax, key, cik, ttl in ((axs[0], "all5", "all5_ci", "All goals (run-cluster bootstrap 95 % CI)"),
                              (axs[1], "first5", "first5_ci", "First goal (Clopper-Pearson 95 % CI)")):
        for i, lab in enumerate(labs):
            for v, a in o["units"][lab]["arms"].items():
                r = role_of(a)
                y = len(labs) - 1 - i + off[r]
                ax.plot(a[cik], [y, y], color=COL[r], lw=2, solid_capstyle="round")
                ax.plot(a[key], y, MRK[r], color=COL[r], ms=8, mec="white", mew=1.5)
        style(ax)
        ax.set_xlim(0, 1.02)
        ax.set_title(ttl, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("goal success (5 mm / 0.1 rad within 90 s; off_table = failure)", color=INK2)
    axs[0].set_yticks(range(len(labs)))
    axs[0].set_yticklabels(labs[::-1])
    h = [plt.Line2D([], [], marker=MRK[r], color=COL[r], lw=2, ms=8, mec="white", label=NAME[r]) for r in ("G", "O", "E", "pH")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.01, 0.955), ncol=4, frameon=False, fontsize=10)
    fig.suptitle("H1 test stage: goal success per unit and arm", x=0.01, ha="left", color=INK, fontsize=13, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(f"{HERE}/figs/fig1_success.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 7.6))
    roles = {"part scale - s 0.13": "pH", "two-scale - s 0.13": "E", "own best s - s 0.13": "O"}
    offc = {"pH": 0.2, "E": 0.0, "O": -0.2}
    for c in o["comps"]:
        r = roles[c["comp"]]
        y = len(labs) - 1 - labs.index(c["unit"]) + offc[r]
        sig = c["p_holm"] < 0.05
        ax.plot(c["ci"], [y, y], color=COL[r], lw=2, solid_capstyle="round")
        ax.plot(c["diff"], y, MRK[r], color=COL[r], ms=9, mec=COL[r], mfc=COL[r] if sig else "white", mew=1.8)
        if c["capped"]:
            ax.annotate("capped", (c["ci"][1], y), xytext=(6, -3), textcoords="offset points", color=INK2, fontsize=8)
    ax.axvline(0, color=INK2, lw=1)
    style(ax)
    ax.set_yticks(range(len(labs)))
    ax.set_yticklabels(labs[::-1])
    ax.set_xlabel("first-goal success difference vs s 0.13 (exact 95 % CI)", color=INK2)
    h = [plt.Line2D([], [], marker=MRK[roles[k]], color=COL[roles[k]], lw=2, ms=8, label=k) for k in roles]
    h += [plt.Line2D([], [], marker="o", color=INK2, lw=0, ms=8, label="filled: Holm p < 0.05"),
          plt.Line2D([], [], marker="o", color=INK2, mfc="white", lw=0, ms=8, label="open: n.s.")]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.45, -0.08), ncol=3, frameon=False, fontsize=9)
    ax.set_title("H1 test stage: paired first-goal contrasts vs s 0.13", color=INK, fontsize=13, loc="left")
    fig.tight_layout()
    fig.savefig(f"{HERE}/figs/fig2_contrasts.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
