#!/usr/bin/env python3
"""Closed-loop fidelity check (docs/VEC_ENV.md "PROPOSED closed-loop fidelity thresholds", agreed before any data):
vec runs vs the owner's single-env pipeline runs, same config / scenes, F1-F6.

    ~/IsaacLab/.venv/bin/python scripts/vec_env/fidelity.py --ref <dir with <config>/s<scene>/> --vec <same layout> \
        [--ref2 <second pipeline set = R>] [--out fidelity.json]

Both sides are labelled with the owner's label_sg.py first (in a COPY of the reference: its run dirs stay untouched).
Without --ref2 there is no measured pipeline spread R: the absolute thresholds apply and F1 is diagnostic.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
THREAD_ENV = {"OPENBLAS_CORETYPE": "Haswell", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
ROOT = os.path.dirname(os.path.dirname(HERE))


def runs(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "*", "s*", "attempts.csv"))):
        rd = os.path.dirname(f)
        if not open(f).read().strip():               # 0 attempts (layout with no goals): no attempt-level data
            ZERO.add((os.path.basename(os.path.dirname(rd)), int(os.path.basename(rd)[1:])))
            continue
        out[(os.path.basename(os.path.dirname(rd)), int(os.path.basename(rd)[1:]))] = rd
    return out


ZERO = set()                                         # (config, scene) runs skipped for 0 attempts (reported)


def labelled(d, work):
    """copy of d with attempts_labeled.csv in every run dir (label_sg.py, the owner's hand check)."""
    dst = os.path.join(work, os.path.basename(os.path.normpath(d)))
    if not os.path.exists(dst):
        shutil.copytree(d, dst, ignore=shutil.ignore_patterns("series", "*.jsonl", "traj.npz", "pauses.npz"))
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "h1", "label_sg.py"), dst], check=True,
                   capture_output=True, env={**os.environ, **THREAD_ENV})
    return dst


def load(rd):
    a = pd.read_csv(os.path.join(rd, "attempts_labeled.csv" if os.path.exists(os.path.join(rd, "attempts_labeled.csv"))
                                 else "attempts.csv"))
    c = pd.read_csv(os.path.join(rd, "cycles.csv"))
    s = pd.read_csv(os.path.join(rd, "series.csv"))
    return a, c, s


def truthy(x):
    return x.map(lambda v: str(v).lower() in ("true", "1", "1.0"))


def f1(sr, sv, ar, av, tol_mm=1.0):
    """episode time (sum of per-attempt clocks) until the target object or the pusher first differs by > 1 mm (10 Hz
    series, mm; matched on the per-attempt clock, attempts in order); a different target at the same attempt index
    ends it at that attempt's start."""
    t0 = 0.0
    ids_r = list(dict.fromkeys(sr.attempt_id))
    ids_v = list(dict.fromkeys(sv.attempt_id))
    for k, (ir, iv) in enumerate(zip(ids_r, ids_v)):
        if k >= len(ar) or k >= len(av) or int(ar.target_id.iloc[k]) != int(av.target_id.iloc[k]):
            return t0
        r = sr[sr.attempt_id == ir].sort_values("clock", kind="stable").drop_duplicates("clock", keep="last")
        v = sv[sv.attempt_id == iv].sort_values("clock", kind="stable").drop_duplicates("clock", keep="last")
        m = pd.merge_asof(r, v, on="clock", suffixes=("_r", "_v"), direction="nearest", tolerance=0.051)
        m = m.dropna(subset=["obj_x_v"])
        if m.empty:
            return t0
        d = np.maximum(np.hypot(m.obj_x_r - m.obj_x_v, m.obj_y_r - m.obj_y_v),
                       np.hypot(m.pusher_x_r - m.pusher_x_v, m.pusher_y_r - m.pusher_y_v))
        bad = d > tol_mm
        if bad.any():
            return t0 + float(m.clock[bad].iloc[0])
        t0 += float(r.clock.max())
    return t0


def boot_diff(rate_r, rate_v, n_r, n_v, B=20000, seed=0):
    """paired-by-scene bootstrap of the pooled success-rate difference (vec - ref): 95 % interval."""
    rng = np.random.default_rng(seed)
    k = len(rate_r)
    sr, sv = rate_r * n_r, rate_v * n_v
    idx = rng.integers(0, k, (B, k))
    d = sv[idx].sum(1) / np.maximum(n_v[idx].sum(1), 1) - sr[idx].sum(1) / np.maximum(n_r[idx].sum(1), 1)
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--vec", required=True)
    ap.add_argument("--ref2", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--work", default=os.path.expanduser("~/ci_mpc_runs/vec_env/fidelity_work"))
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    R, V = runs(labelled(a.ref, a.work)), runs(labelled(a.vec, a.work))
    keys = sorted(set(R) & set(V))
    assert keys, "no common (config, scene) runs"
    res = dict(n_scenes=len(keys), missing_vec=sorted(set(R) - set(V)), missing_ref=sorted(set(V) - set(R)),
               R="none (absolute thresholds; F1 diagnostic)" if not a.ref2 else a.ref2, per_config={},
               zero_attempt_runs=sorted(ZERO))
    for cfg in sorted({k[0] for k in keys}):
        ks = [k for k in keys if k[0] == cfg]
        per_scene, f1s, first_same = [], [], 0
        ATT = {"r": [], "v": []}
        CYC = {"r": [], "v": []}
        for k in ks:
            ar, cr, sr = load(R[k])
            av, cv, sv = load(V[k])
            ATT["r"].append(ar.assign(scene=k[1]))
            ATT["v"].append(av.assign(scene=k[1]))
            CYC["r"].append(cr.assign(scene=k[1]))
            CYC["v"].append(cv.assign(scene=k[1]))
            same0 = (not ar.empty and not av.empty and int(ar.target_id.iloc[0]) == int(av.target_id.iloc[0])
                     and len(cr) and len(cv) and str(cr.plan_mode.iloc[0]) == str(cv.plan_mode.iloc[0]))
            first_same += int(same0)
            f1s.append(f1(sr, sv, ar, av))
            per_scene.append(dict(scene=k[1], ref=f"{int(truthy(ar.success).sum())}/{len(ar)}",
                                  vec=f"{int(truthy(av.success).sum())}/{len(av)}", F1_s=round(f1s[-1], 2),
                                  first_target_ref=int(ar.target_id.iloc[0]) if len(ar) else None,
                                  first_target_vec=int(av.target_id.iloc[0]) if len(av) else None))
        ar, av = pd.concat(ATT["r"]), pd.concat(ATT["v"])
        cr, cv = pd.concat(CYC["r"]), pd.concat(CYC["v"])
        out = dict(per_scene=per_scene)
        # F1 (diagnostic without R)
        out["F1"] = dict(median_s=float(np.median(f1s)), first_plan_same=f"{first_same}/{len(ks)}", gating=False)
        # F2 success rate, pooled attempts + paired-by-scene bootstrap
        succ_r, succ_v = truthy(ar.success), truthy(av.success)
        pr, pv = float(succ_r.mean()), float(succ_v.mean())
        n_r = np.array([len(x) for x in ATT["r"]], float)
        n_v = np.array([len(x) for x in ATT["v"]], float)
        rr = np.array([truthy(x.success).mean() if len(x) else 0 for x in ATT["r"]])
        rv = np.array([truthy(x.success).mean() if len(x) else 0 for x in ATT["v"]])
        ci = boot_diff(rr, rv, n_r, n_v)
        out["F2"] = dict(ref=f"{int(succ_r.sum())}/{len(ar)} = {pr:.3f}", vec=f"{int(succ_v.sum())}/{len(av)} = {pv:.3f}",
                         diff=round(pv - pr, 3), boot95=[round(x, 3) for x in ci],
                         passed=bool(abs(pv - pr) <= 0.10 and ci[0] <= 0 <= ci[1]))
        # F3 time per goal (clock_end of successful attempts)
        tr, tv = ar.clock_end[succ_r].astype(float), av.clock_end[succ_v].astype(float)
        if len(tr) and len(tv):
            mr, mv = float(tr.median()), float(tv.median())
            ks_p = float(stats.ks_2samp(tr, tv).pvalue)
            out["F3"] = dict(median_ref=round(mr, 2), median_vec=round(mv, 2), rel=round(mv / mr - 1, 3), ks_p=round(ks_p, 3),
                             n=(len(tr), len(tv)), passed=bool(abs(mv / mr - 1) <= 0.20 and ks_p > 0.05))
        # F4 settled final pose of the target (all attempts)
        f4 = {}
        ok4 = True
        for col, tol in (("pos_err_final", 2.0), ("yaw_err_final", 0.05)):
            xr, xv = ar[col].astype(float).abs(), av[col].astype(float).abs()
            p = float(stats.ks_2samp(xr, xv).pvalue)
            dm = float(xv.median() - xr.median())
            f4[col] = dict(median_ref=round(float(xr.median()), 4), median_vec=round(float(xv.median()), 4),
                           diff=round(dm, 4), tol=tol, ks_p=round(p, 3))
            ok4 &= abs(dm) <= tol and p > 0.05
        out["F4"] = dict(f4, passed=bool(ok4))
        # F5 graspability labels (label_sg.py)
        f5 = {}
        ok5 = True
        for col in ("hand_graspable", "goal_pose_graspable"):
            if col in ar and col in av:
                xr, xv = float(truthy(ar[col]).mean()), float(truthy(av[col]).mean())
                f5[col] = dict(ref=round(xr, 3), vec=round(xv, 3), diff=round(xv - xr, 3))
                ok5 &= abs(xv - xr) <= 0.10
            else:
                f5[col] = "missing"
                ok5 = False
        out["F5"] = dict(f5, passed=bool(ok5))
        # F6 process (diagnostic)
        ncr, ncv = ar.n_cycles.astype(float), av.n_cycles.astype(float)
        sch_r, sch_v = float(truthy(cr.settle_cap_hit).mean()), float(truthy(cv.settle_cap_hit).mean())
        pmr = cr.plan_mode.fillna("none").map(str)
        pmv = cv.plan_mode.fillna("none").map(str)
        modes = sorted(set(pmr) | set(pmv))
        msh = {m: (round(float((pmr == m).mean()), 3), round(float((pmv == m).mean()), 3)) for m in modes}
        out["F6"] = dict(n_cycles_median=(float(ncr.median()), float(ncv.median())), settle_cap_hit_share=(round(sch_r, 3), round(sch_v, 3)),
                         plan_mode_share=msh, gating=False,
                         within=bool(abs(ncv.median() / max(ncr.median(), 1) - 1) <= 0.2 and abs(sch_v - sch_r) <= 0.10
                                     and all(abs(x - y) <= 0.10 for x, y in msh.values())))
        out["PASS"] = bool(out["F2"]["passed"] and out.get("F3", {}).get("passed", False) and out["F4"]["passed"]
                           and out["F5"]["passed"])
        res["per_config"][cfg] = out
    print(json.dumps(res, indent=1, default=str))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
