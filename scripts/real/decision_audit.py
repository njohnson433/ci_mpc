#!/usr/bin/env python3
"""(src-88 2026-12-03) Decision audit of C3+ on logged real pinpush runs: do the planner's forecasts drive its stay / leave
decisions wrongly, and is the forecast error in the PIN model or in the TIP (the arm not executing the plan)?

Per solve (log.jsonl row i <-> dash.jsonl plan row i, same order): mode after the solve, switch reason, the planner-seen
tip gap (ee_gap), and the forecast of the current spot's plan (dash plan obj (N+1, 3), ee (N+1, 2); horizon H = N dt,
N 7, dt 0.075 -> 0.525 s). Reality from traj.npz over [t, t + H] (raw tracker pose: obj_raw where logged, else obj;
3-sample smoothing) and the measured tip.
  forecast pin travel F, actual A;  planned tip travel Fe, actual Ae (both along the plan's own tip direction)
Decision classes for solves that end in C3:
  stall-stay   C3 stays (no switch), F >= 3 mm, A < 1 mm over the horizon      (forecast a push that does not happen)
  push         C3 stays, A >= 2 mm                                               (a real push in progress)
Switches C3 -> repos by 'cheaper sample': 'false leave' if the pin moved >= 2 mm over the preceding H (a push in
progress was abandoned). Attribution of stall-stays: tip executed < 50 % of the planned advance (Ae < 0.5 Fe: TIP) vs
tip executed but the pin did not follow (PIN / contact).

    decision_audit.py RUN_DIR [...] [--label NAME]
"""
import argparse
import glob
import json
import os
import re

import numpy as np

H_STEPS, DT = 7, 0.075
H = H_STEPS * DT


def smooth(P):
    S = P.copy()
    S[1:-1] = (P[:-2] + P[1:-1] + P[2:]) / 3
    return S


def audit_push(pd):
    try:
        L = [json.loads(x) for x in open(os.path.join(pd, "log.jsonl"))]
        D = [json.loads(x)["data"] for x in open(os.path.join(pd, "dash.jsonl")) if '"type": "plan"' in x]
        z = np.load(os.path.join(pd, "traj.npz"), allow_pickle=True)
    except Exception:  # noqa: BLE001
        return []
    if z["obj"].ndim < 2 or len(L) != len(D) or len(z["t"]) < 10:
        return []
    t = z["t"]
    P = z["obj"][:, :2].astype(float).copy()
    if "obj_raw" in z.files and z["obj_raw"].ndim == 2:
        raw = z["obj_raw"]
        ok = np.isfinite(raw).all(1)
        P[ok] = raw[ok, :2]
    P = smooth(P)
    E = z["ee"][:, :2].astype(float)
    out = []
    for r, p in zip(L, D):
        ts = r["t"]
        i0 = int(np.searchsorted(t, ts))
        i1 = int(np.searchsorted(t, ts + H))
        ib = int(np.searchsorted(t, ts - H))
        if i1 >= len(t) or i0 <= 0:
            continue
        rec = dict(t=ts, mode=r["mode"], reason=r.get("reason", ""), gap=r.get("ee_gap"), pd=pd)
        O, Ee = np.array(p.get("obj") or [[np.nan] * 3]), np.array(p.get("ee") or [[np.nan] * 2])
        if O.ndim == 2 and len(O) >= 2 and Ee.ndim == 2 and len(Ee) >= 2:
            rec["F"] = float(np.linalg.norm(O[-1, :2] - O[0, :2]) * 1e3)
            de = Ee[-1, :2] - Ee[0, :2]
            rec["Fe"] = float(np.linalg.norm(de) * 1e3)
            u = de / max(np.linalg.norm(de), 1e-9)
            rec["Ae"] = float((E[i1] - E[i0]) @ u * 1e3)
        rec["A"] = float(np.linalg.norm(P[i1] - P[i0]) * 1e3)
        rec["A_prev"] = float(np.linalg.norm(P[i0] - P[max(ib, 0)]) * 1e3)
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    R = []
    for run in a.runs:
        for pd in sorted(p for p in glob.glob(os.path.join(run, "push_*")) if re.search(r"push_\d+$", p)):
            R += audit_push(pd)
    c3 = [r for r in R if r["mode"] == "c3" and "F" in r]
    stay = [r for r in c3 if r["reason"] == ""]
    stall = [r for r in stay if r["F"] >= 3 and r["A"] < 1]
    push = [r for r in stay if r["A"] >= 2]
    sw = [r for r in R if r["mode"] == "repos" and r["reason"] in ("cheaper sample", "progress")]
    cheap = [r for r in sw if r["reason"] == "cheaper sample"]
    false_leave = [r for r in cheap if r["A_prev"] >= 2]
    period = np.median(np.diff([r["t"] for r in R])) if len(R) > 2 else 0.2
    print(f"== {a.label} {len(a.runs)} runs, {len(R)} solves (median period {period:.2f} s); C3 solves that stay: {len(stay)}")
    if stay:
        F, A = np.array([r["F"] for r in stay]), np.array([r["A"] for r in stay])
        print(f"  C3 stays: forecast pin travel p50 {np.median(F):.1f} mm, actual p50 {np.median(A):.1f} mm over {H:.2f} s; "
              f"stall-stay (F >= 3, A < 1) {len(stall)} = {100 * len(stall) / len(stay):.0f} % of C3 stays "
              f"(~{len(stall) * period:.0f} s); real push (A >= 2) {len(push)} = {100 * len(push) / len(stay):.0f} %")
    if stall:
        g = np.array([r["gap"] for r in stall if r["gap"] is not None]) * 1e3
        Fe = np.array([r["Fe"] for r in stall])
        Ae = np.array([r["Ae"] for r in stall])
        tip = Ae < 0.5 * Fe
        print(f"  stall-stays: planner-seen gap p10 / p50 / p90 {np.percentile(g, 10):+.1f} / {np.median(g):+.1f} / "
              f"{np.percentile(g, 90):+.1f} mm; planned tip advance p50 {np.median(Fe):.1f} mm, executed p50 {np.median(Ae):.1f} mm; "
              f"TIP did not execute (< 50 % of plan) in {100 * tip.mean():.0f} %, tip executed but pin did not follow "
              f"{100 * (~tip).mean():.0f} % (of those, gap > 2 mm in {100 * np.mean(g[~tip] > 2) if (~tip).any() else 0:.0f} %)")
        pds = {}
        for r in stall:
            pds[r["pd"]] = pds.get(r["pd"], 0) + 1
        top = sorted(pds.items(), key=lambda kv: -kv[1])[:4]
        print("  stall-stays concentrated in: " + ", ".join(f"{os.path.basename(os.path.dirname(k))}/{os.path.basename(k)} {v}" for k, v in top))
    if push:
        F, A = np.array([r["F"] for r in push]), np.array([r["A"] for r in push])
        print(f"  real pushes: forecast / actual pin travel p50 {np.median(F / A):.2f} (p10 {np.percentile(F / A, 10):.2f}, "
              f"p90 {np.percentile(F / A, 90):.2f})")
    print(f"  switches C3 -> repos: 'cheaper sample' {len(cheap)}, 'progress' {len(sw) - len(cheap)}; false leaves (pin moved "
          f">= 2 mm in the {H:.2f} s before a cheaper-sample switch) {len(false_leave)} = "
          f"{100 * len(false_leave) / max(len(cheap), 1):.0f} %")
    if cheap:
        g = np.array([r["gap"] for r in cheap if r["gap"] is not None]) * 1e3
        print(f"  cheaper-sample switches: planner-seen gap p50 {np.median(g):+.1f} mm, at gap <= 0.5 mm {100 * np.mean(g <= 0.5):.0f} %")


if __name__ == "__main__":
    main()
