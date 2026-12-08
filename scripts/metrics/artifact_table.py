#!/usr/bin/env python3
"""(2026-12-08) Artifact travel per configuration over the runs behind the paper's numbers (artifact_travel.py per run,
cached), the phantom-plan share next to it, the separation test and the bias of the path rollout.

  artifact_table.py compute [--workers 4]     per-run rows -> ~/ci_mpc_runs/artifact_travel/cache/*.npz (skips cached)
  artifact_table.py table                     one table: configuration, pushes ok, phantom share, artifact mm / share
  artifact_table.py bias                      path rollout vs the tracked part motion (upward bias of the artifact)

Configurations:
  S1 (Isaac, 22 scenes x 3 passes, ~/ci_mpc_runs/isaac_euler): pas_p1-3 arms PASR ... RSOCL (released settings + one
     change at a time, s 0.043), s1_p1-3 arms R1844 (s 0.043) and R1844s<X> (scale sweep 0.005 ... 1.49), FIX as reference.
  HW (robot, ~/ci_mpc_runs/real/mpc_free/pinpush_*/push_*): grouped as the 12-04 recount (final c3.scale_fixed, admm,
     w_Q, LS sets): our weights 8 rounds s from the model (plain C3+); released weights 3 rounds s 0.043; s 0.13 split
     by the candidate ranking (lcs / qs path rollout).
"""
import argparse
import glob
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import artifact_travel as ATR  # noqa: E402

EUL = os.path.expanduser("~/ci_mpc_runs/isaac_euler")
REAL = os.path.expanduser("~/ci_mpc_runs/real/mpc_free")
CACHE = os.path.expanduser("~/ci_mpc_runs/artifact_travel/cache")
S1 = [("pas", "PDGc3pPASR", "released settings, s 0.043 (PASR)"),
      ("pas", "PDGc3pPASM1R", "+ 1 kg model -> true-mass model (PASM1R)"),
      ("pas", "PDGc3pPASM1RS", "+ policy_s (RS)"),
      ("pas", "PDGc3pPASM1RSO", "+ seed_oo (RSO)"),
      ("pas", "PDGc3pPASM1RSOC", "+ sample clearance 7.5 mm (RSOC)"),
      ("pas", "PDGc3pPASM1RSOCL", "+ buffer distance 8 mm (RSOCL)"),
      ("s1", "PDGc3pR1844", "+ reach map, vertical-first (R1844), s 0.043"),
      ("s1", "PDGc3pR1844s0005", "R1844, s 0.005"),
      ("s1", "PDGc3pR1844s0015", "R1844, s 0.015"),
      ("s1", "PDGc3pR1844s013", "R1844, s 0.13"),
      ("s1", "PDGc3pR1844s04", "R1844, s 0.4"),
      ("s1", "PDGc3pR1844s149", "R1844, s 1.49"),
      ("pas", "PDGc3pN7A16FIX", "ref: our weights, 16 rounds, s 0.043 (FIX)")]


def s1_runs():
    out = []
    for batch, arm, label in S1:
        for p in (1, 2, 3):
            for d in sorted(glob.glob(os.path.join(EUL, f"{batch}_p{p}", arm, "s*"))):
                if os.path.exists(os.path.join(d, "summary.json")):
                    out.append((label, d))
    return out


def hw_label(cfg):
    pa = cfg["w_Q"] == 80.0 and cfg["g_scale"] in (1.0, None)
    if cfg["ls"]:              # plan states taken from a rollout (x_from_rollout): reference with little artifact by design
        return "HW ref: LS stack (plan states from a rollout), 8 rounds, s from the model" if cfg["admm"] == 8 and not pa else None
    if not pa and cfg["admm"] == 8 and cfg["scale_fixed"] is None and cfg["w_Q"] == 8000.0 and abs(cfg["m_model"] - 0.0226) < 1e-6:
        return "HW our weights, 8 rounds, s from the 22.6 g model"
    if pa and cfg["admm"] == 3 and cfg["scale_fixed"] == 0.043:
        return "HW released weights, 3 rounds, s 0.043"
    if pa and cfg["admm"] == 3 and cfg["scale_fixed"] == 0.13:
        return "HW released weights, 3 rounds, s 0.13, " + ("ranked by the path rollout" if cfg["rank"] == "qs" else "ranked by the LCS rollout")
    return None


def hw_pushes():
    return sorted(os.path.dirname(p) for p in glob.glob(os.path.join(REAL, "pinpush_*", "push_*", "summary.json")))


def cache_file(d):
    return os.path.join(CACHE, hashlib.md5(d.encode()).hexdigest() + ".npz")


def compute_one(d):
    f = cache_file(d)
    if os.path.exists(f):
        return d, True
    try:
        A = ATR.analyse(d)
    except Exception as e:  # noqa: BLE001
        return d, f"{type(e).__name__}: {e}"
    if A["kind"] is None:
        return d, "unreadable"
    C = ATR.columns(A["rows"])
    np.savez_compressed(f + ".tmp.npz", cfg=json.dumps(A["cfg"]), kind=A["kind"], run=d, **{k: v.astype(np.float32) if k != "t" else v for k, v in C.items()})
    os.replace(f + ".tmp.npz", f)
    return d, True


def load(d):
    f = cache_file(d)
    if not os.path.exists(f):
        return None
    z = np.load(f, allow_pickle=False)
    return dict(cfg=json.loads(str(z["cfg"])), kind=str(z["kind"]), run=d, C={k: z[k].astype(float) for k in ATR.COLS})


def groups():
    """label -> list of loaded runs (S1: run dirs; HW: push dirs), in table order."""
    G = {}
    for label, d in s1_runs():
        L = load(d)
        if L is not None:
            G.setdefault("S1 " + label, []).append(L)
    H = {}
    for d in hw_pushes():
        L = load(d)
        if L is None:
            continue
        lab = hw_label(L["cfg"])
        if lab is not None:
            H.setdefault(lab, []).append(L)
    for lab in sorted(H):
        G[lab] = H[lab]
    return G


def unit_of(L):
    """clustering unit for the intervals: S1 = scene (seed dir s<N>), HW = run (pinpush_*)."""
    return os.path.basename(L["run"]) if L["kind"] == "isaac" else os.path.basename(os.path.dirname(L["run"]))


def stats(runs, at_height=False):
    """pooled statistics of one configuration + a cluster bootstrap interval of the mean artifact travel."""
    per = []
    for L in runs:
        C = L["C"]
        m = np.isfinite(C["plan"])
        if at_height:
            m &= np.isfinite(C["z0"]) & (np.abs(C["z0"] - L["cfg"]["z_push"]) <= ATR.HEIGHT_TOL)
        tr = m & np.isfinite(C["plan_g"]) & np.isfinite(C["act_g"])
        per.append(dict(unit=unit_of(L), plan=C["plan"][m], roll=C["roll"][m], art=C["art"][m],
                        ph=((C["plan_g"][tr] > 2) & (C["act_g"][tr] < 1)), pushes=L["cfg"]["pushes"], reached=L["cfg"]["reached"]))
    cat = lambda k: np.concatenate([p[k] for p in per]) if per else np.zeros(0)  # noqa: E731
    plan, roll, art, ph = cat("plan"), cat("roll"), cat("art"), cat("ph")
    out = dict(runs=len(per), pushes=sum(p["pushes"] for p in per), reached=sum(p["reached"] for p in per), n=len(art))
    if not len(art):
        return out
    mv = plan > 2.0
    out.update(plan_mean=plan.mean(), roll_mean=roll.mean(), art_mean=art.mean(), art_median=np.median(art),
               art_p25=np.percentile(art, 25), art_p75=np.percentile(art, 75), share=art.sum() / plan.sum(),
               share_median=np.median(art[mv] / plan[mv]) if mv.any() else np.nan,
               phantom=ph.mean() if len(ph) else np.nan, n_tracked=len(ph), art_gt2=np.mean(art > 2))
    # per-run means (each run one value): the run-level distribution and success
    out["run_art"] = np.array([p["art"].mean() if len(p["art"]) else np.nan for p in per])
    out["run_share"] = np.array([p["art"].sum() / p["plan"].sum() if p["plan"].sum() > 0 else np.nan for p in per])
    out["run_ph"] = np.array([p["ph"].mean() if len(p["ph"]) else np.nan for p in per])
    out["run_rate"] = np.array([p["reached"] / p["pushes"] if p["pushes"] else np.nan for p in per])
    units = sorted(set(p["unit"] for p in per))
    U = {u: [p for p in per if p["unit"] == u] for u in units}
    sa = np.array([sum(p["art"].sum() for p in U[u]) for u in units])
    sp = np.array([sum(p["plan"].sum() for p in U[u]) for u in units])
    sn = np.array([sum(len(p["art"]) for p in U[u]) for u in units])
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(units), (4000, len(units)))
    bm, bs = sa[idx].sum(1) / np.maximum(sn[idx].sum(1), 1), sa[idx].sum(1) / np.maximum(sp[idx].sum(1), 1e-12)
    out.update(units=len(units), art_ci=np.percentile(bm, [2.5, 97.5]), share_ci=np.percentile(bs, [2.5, 97.5]))
    return out


def auc(x, y):
    """P(x_i > y_j) + 0.5 P(=)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    if not len(x) or not len(y):
        return np.nan
    return float(((x[:, None] > y[None]).sum() + 0.5 * (x[:, None] == y[None]).sum()) / (len(x) * len(y)))


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return np.nan
    ra, rb = np.argsort(np.argsort(a[m])), np.argsort(np.argsort(b[m]))
    return float(np.corrcoef(ra, rb)[0, 1])


def cmd_compute(a):
    os.makedirs(CACHE, exist_ok=True)
    todo = [d for _, d in s1_runs()] + hw_pushes()
    todo = [d for d in todo if not os.path.exists(cache_file(d))]
    print(f"{len(todo)} runs / pushes to compute", flush=True)
    bad = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, (d, ok) in enumerate(ex.map(compute_one, todo, chunksize=1)):
            if ok is not True:
                bad += 1
                print(f"  skip {d}: {ok}", flush=True)
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(todo)}", flush=True)
    print(f"done, {bad} skipped", flush=True)


def cmd_table(a):
    G = groups()
    T = {lab: stats(runs, a.at_height) for lab, runs in G.items()}
    pc = lambda v: "-" if v is None or not np.isfinite(v) else f"{100 * v:.0f} %"  # noqa: E731
    print("| configuration | runs | pushes ok | C3 plans | phantom plans | planned mm | path rollout mm | artifact mm: mean "
          "[95 % CI] / median [p25, p75] | artifact share of planned (sum) [95 % CI] | median share (plan > 2 mm) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for lab, t in T.items():
        if not t["n"]:
            print(f"| {lab} | {t['runs']} | {t['reached']}/{t['pushes']} | 0 | | | | | | |")
            continue
        print(f"| {lab} | {t['runs']} | {t['reached']}/{t['pushes']} = {t['reached'] / max(t['pushes'], 1):.2f} | {t['n']} | "
              f"{pc(t['phantom'])} | {t['plan_mean']:.1f} | {t['roll_mean']:.1f} | {t['art_mean']:.1f} "
              f"[{t['art_ci'][0]:.1f}, {t['art_ci'][1]:.1f}] / {t['art_median']:.1f} [{t['art_p25']:.1f}, {t['art_p75']:.1f}] | "
              f"{pc(t['share'])} [{100 * t['share_ci'][0]:.0f}, {100 * t['share_ci'][1]:.0f}] | {pc(t['share_median'])} |")
    # ---- separation: does a measure order configurations / runs by success?
    for fam, labs in (("S1 (13 configurations)", [k for k in T if k.startswith("S1")]),
                      ("HW (4 configurations)", [k for k in T if k.startswith("HW")])):
        labs = [k for k in labs if T[k]["n"]]
        if len(labs) < 3:
            continue
        rate = [T[k]["reached"] / max(T[k]["pushes"], 1) for k in labs]
        print(f"\n{fam}: Spearman of the configuration's success rate with its "
              + ", ".join(f"{nm} {spearman(rate, [T[k][key] for k in labs]):+.2f}"
                          for nm, key in (("phantom share", "phantom"), ("mean artifact mm", "art_mean"), ("artifact share", "share"),
                                          ("median artifact mm", "art_median"), ("mean planned mm", "plan_mean"),
                                          ("mean path-rollout mm", "roll_mean"))))
        thr = 0.5 if fam.startswith("S1") else None
        if thr is not None:
            W, F = [k for k, r in zip(labs, rate) if r >= thr], [k for k, r in zip(labs, rate) if r < thr]
            print(f"  working (>= {thr:.2f} goals per push: {len(W)}) vs failing ({len(F)}) configurations, AUC = P(failing > working): "
                  + ", ".join(f"{nm} {auc([T[k][key] for k in F], [T[k][key] for k in W]):.2f}"
                              for nm, key in (("phantom share", "phantom"), ("mean artifact mm", "art_mean"), ("artifact share", "share"),
                                              ("mean path-rollout mm", "roll_mean"))))
            rw = lambda key, S: np.concatenate([T[k][key] for k in S])  # noqa: E731
            print("  run level (each run one value; runs of working vs failing configurations), AUC = P(failing > working): "
                  + ", ".join(f"{nm} {auc(rw(key, F), rw(key, W)):.2f}" for nm, key in (("phantom share", "run_ph"), ("mean artifact mm", "run_art"), ("artifact share", "run_share"))))
            allk = lambda key: np.concatenate([T[k][key] for k in labs])  # noqa: E731
            print("  run level, Spearman with the run's own goals per push (outcome dependence): "
                  + ", ".join(f"{nm} {spearman(allk('run_rate'), allk(key)):+.2f}" for nm, key in (("phantom share", "run_ph"), ("mean artifact mm", "run_art"), ("artifact share", "run_share"))))
            for k in labs:      # within one configuration: is the measure tied to the run's outcome?
                t = T[k]
                print(f"    within {k}: Spearman(run goals per push, phantom) {spearman(t['run_rate'], t['run_ph']):+.2f}, "
                      f"(.., mean artifact mm) {spearman(t['run_rate'], t['run_art']):+.2f}")


def cmd_bias(a):
    """Path rollout of the PLANNED tip path vs the tracked part over the same horizon. Along part -> goal (signed), as
    the tracked pose is noisy (S1: 0.7 mm observation noise per sample, which a net length would count as travel)."""
    G = groups()
    print("| configuration | plans tracked | planned | path rollout | tracked | artifact (plan - rollout) | plan - tracked | "
          "bias = tracked - rollout | bias / artifact | moving plans (tracked >= 2 mm) | rollout < 1 mm among them | "
          "their tracked / rollout |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for lab, runs in G.items():
        C = {k: np.concatenate([L["C"][k] for L in runs]) if runs else np.zeros(0) for k in ("plan_g", "roll_g", "act_g")}
        m = np.isfinite(C["act_g"]) & np.isfinite(C["plan_g"])
        if not m.sum():
            continue
        pl, ro, ac = C["plan_g"][m], C["roll_g"][m], C["act_g"][m]
        mv = ac >= 2.0
        art, bias = (pl - ro).mean(), (ac - ro).mean()
        print(f"| {lab} | {m.sum()} | {pl.mean():.2f} | {ro.mean():.2f} | {ac.mean():.2f} | {art:.2f} | {(pl - ac).mean():.2f} | "
              f"{bias:+.2f} | {100 * bias / art if abs(art) > 1e-9 else float('nan'):+.0f} % | {mv.sum()} ({100 * mv.mean():.0f} %) | "
              f"{'-' if not mv.any() else f'{100 * np.mean(ro[mv] < 1):.0f} %'} | "
              f"{'-' if not mv.any() else f'{ac[mv].mean():.1f} / {ro[mv].mean():.1f}'} |")
    print("all values mean mm along part -> goal over the C3 plans with a tracked horizon")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["compute", "table", "bias"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--at-height", action="store_true", help="only plans whose measured tip starts within 3 mm of cp.z_push")
    a = ap.parse_args()
    dict(compute=cmd_compute, table=cmd_table, bias=cmd_bias)[a.cmd](a)


if __name__ == "__main__":
    main()
