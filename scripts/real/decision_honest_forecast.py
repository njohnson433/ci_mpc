#!/usr/bin/env python3
"""(src-88 2026-12-03) Stall-stays vs real pushes: plan forecast vs an HONEST forecast = the plan's own tip path rolled through the
de-penetrated quasi-static model (clean_model_eval.qs_predict, step 2/4 winner) from the planner-seen pin pose."""
import sys, json, glob, re, os, math, numpy as np
sys.path.insert(0, 'scripts/real'); sys.path.insert(0, 'ci_mpc_planner')
import decision_audit as DA, clean_model_eval as M, contact_bias as CB
TH = dict(dr=0.0, dw=0.0, dl=0.0, mu=0.2, cs=1.0, c0=M.c_ls(0, 0))
R0 = os.path.expanduser('~/ci_mpc_runs/real/mpc_free/')   # runs of 12-02 / 12-03 below; run from the ci_mpc root
for lab, runs in (("12-02", ["0937_2", "1341", "1433", "1451", "1501", "1536", "1549_2", "1619_2"]),
                  ("12-03", ["1048", "1114_2", "1121", "1138", "1147_2", "1159", "1224", "1242"])):
    res = {"stall": [], "push": []}
    for r in runs:
        for pd in sorted(p for p in glob.glob(R0 + "pinpush_" + r + "/push_*") if re.search(r"push_\d+$", p)):
            recs = DA.audit_push(pd)
            if not recs: continue
            D = [json.loads(x)["data"] for x in open(pd + "/dash.jsonl") if '"type": "plan"' in x]
            L = [json.loads(x) for x in open(pd + "/log.jsonl")]
            byt = {round(l["t"], 4): p for l, p in zip(L, D)}
            for q in recs:
                if q["mode"] != "c3" or q["reason"] or "F" not in q: continue
                cls = "stall" if (q["F"] >= 3 and q["A"] < 1) else ("push" if q["A"] >= 2 else None)
                if cls is None: continue
                p = byt[round(q["t"], 4)]
                O = np.array(p["obj"]); E = np.array(p["ee"])
                o = np.array([O[0, 0], O[0, 1], O[0, 2]])            # planner-seen pin pose (x, y, yaw)
                tip = np.c_[E, np.full(len(E), 0.008)]
                g0, n0 = CB.gap_and_normal(tip[0, :2], tuple(map(float, o)))
                tip[:, :2] += max(0.0, -g0) * n0
                d = M.qs_predict(o, tip, TH)
                res[cls].append((q["F"], float(np.hypot(d[0], d[1]) * 1e3), q["A"], q["A_prev"]))
    for cls, v in res.items():
        v = np.array(v)
        if not len(v): continue
        print(f"{lab} {cls:5s} n {len(v):4d}: plan forecast p50 {np.median(v[:, 0]):5.1f} mm | honest qs forecast p50 {np.median(v[:, 1]):4.1f} mm, "
              f">= 3 mm in {100 * np.mean(v[:, 1] >= 3):3.0f} %, < 1 mm in {100 * np.mean(v[:, 1] < 1):3.0f} % | actual p50 {np.median(v[:, 2]):4.1f} mm")
    st, pu = np.array(res["stall"]), np.array(res["push"])
    for thr in (0.5, 1.0, 2.0):
        fs = (st[:, 1] < 1) & (st[:, 3] < thr); fp = (pu[:, 1] < 1) & (pu[:, 3] < thr)
        fo_s, fo_p = st[:, 3] < thr, pu[:, 3] < thr
        print(f"  {lab} rule 'honest < 1 mm AND observed prev 0.53 s < {thr} mm': flags stalls {100 * fs.mean():.0f} %, real pushes {100 * fp.mean():.0f} % | observed-only rule: stalls {100 * fo_s.mean():.0f} %, pushes {100 * fo_p.mean():.0f} %")
