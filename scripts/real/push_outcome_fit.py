#!/usr/bin/env python3
"""Robot push outcomes vs pin_plan's assumption (src-f1 / user, pinpush_0853, 2026-11-24): pin_plan simulates every push
as landing exactly on its target; the runner stops at the first graspable state (declutter.push_status) and the pin
drifts sideways. Per robot push: start pose (the plan whose first step was executed), commanded target, tracked end
(pins_after.json), stop reason; along = progress along start->target / planned distance, side = signed cross-track [mm].
Also the PREDICTED landing of the 'stop at first graspable on the line' model (first point, 1 mm steps, where
push_status says graspable with the plan's freed pins) and its error vs the real end.

  push_outcome_fit.py [--runs DIR ...] [--json out.json]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
from ci_mpc_planner import declutter as DC  # noqa: E402


def first_graspable(P, i, t, g, step=0.001, stop_buffer=0.002):
    """model: the pin moves on the straight line P[i] -> t (yaw interpolated) and stops where push_status = graspable
    (pin + its freed pins); None -> it reaches t. Returns (pose, fraction)."""
    p0, t = np.asarray(P[i], float), np.asarray(t, float)
    others = [np.asarray(q, float) for j, q in enumerate(P) if j != i]
    need = DC.freed_by(p0, t, others, g)
    L = float(np.linalg.norm(t[:2] - p0[:2]))
    n = max(1, int(L / step))
    dyaw = (t[2] - p0[2] + np.pi) % (2 * np.pi) - np.pi
    for k in range(1, n + 1):
        f = k / n
        q = np.array([p0[0] + f * (t[0] - p0[0]), p0[1] + f * (t[1] - p0[1]), p0[2] + f * dyaw])
        st, _ = DC.push_status(q, others, g, stop_buffer=stop_buffer, need=need)
        if st == "graspable":
            return q, f
    return t, 1.0


def pushes(run):
    plans = {}
    for pj in glob.glob(os.path.join(run, "*", "plan.json")):
        try:
            p = json.load(open(pj))
        except Exception:
            continue
        if p.get("steps"):
            plans[pj] = p
    out = []
    for d in sorted(glob.glob(os.path.join(run, "push_*")), key=lambda s: int(s.rsplit("_", 1)[1]) if s.rsplit("_", 1)[1].isdigit() else 0):
        sj, aj = os.path.join(d, "summary.json"), os.path.join(d, "pins_after.json")
        if not (os.path.exists(sj) and os.path.exists(aj)):
            continue
        try:
            s, a = json.load(open(sj)), json.load(open(aj))
        except Exception:
            continue
        dc = s.get("declutter") or {}
        if "target" not in dc or "pin" not in dc:
            continue
        tgt = np.asarray(dc["target"], float)
        src = [p for pj, p in plans if False] if False else None
        for pj, p in plans.items():
            if os.path.dirname(pj) == d:
                continue                                  # the plan made AFTER this push
            st0 = p["steps"][0]
            if np.allclose(np.asarray(st0["target"], float), tgt, atol=1e-6):
                src = p
                break
        if src is None:
            continue
        i = int(dc["pin"]) if str(dc["pin"]).isdigit() else int(src["steps"][0]["pin"])
        P = [np.asarray(q, float) for q in src["pins"]]
        A = [np.asarray(q["pose"], float) for q in a["pins"]]
        if i >= len(P) or len(A) != len(P):
            continue
        out.append(dict(run=os.path.basename(run), push=os.path.basename(d), pin=i, kind=src["steps"][0].get("kind", "free"),
                        P=P, t=tgt, end=A[i], stop=(s.get("stop") or {}).get("reason")))
    return out


def geom(p0, t, e):
    u = t[:2] - p0[:2]
    L = float(np.linalg.norm(u))
    u = u / max(L, 1e-9)
    v = e[:2] - p0[:2]
    return L, float(v @ u) / max(L, 1e-9), float(u[0] * v[1] - u[1] * v[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=sorted(glob.glob(os.path.expanduser("~/ci_mpc_runs/real/mpc_free/pinpush_*"))))
    ap.add_argument("--grasp-margin", type=float, default=0.012)
    ap.add_argument("--json", default="")
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    g = DC.Gripper(margin=a.grasp_margin)
    rows = []
    for r in a.runs:
        for x in pushes(r):
            L, fa, side = geom(x["P"][x["pin"]], x["t"], x["end"])
            q, fp = first_graspable(x["P"], x["pin"], x["t"], g)
            _, fq, sq = geom(x["P"][x["pin"]], x["t"], q)
            err_t = float(np.linalg.norm(x["end"][:2] - x["t"][:2]))
            err_p = float(np.linalg.norm(x["end"][:2] - q[:2]))
            rows.append(dict(run=x["run"], push=x["push"], pin=x["pin"], kind=x["kind"], stop=x["stop"], L_mm=1e3 * L,
                             along=fa, side_mm=1e3 * side, pred_along=fp, err_target_mm=1e3 * err_t,
                             err_pred_mm=1e3 * err_p))
            if a.v:
                r_ = rows[-1]
                print(f"{r_['run']} {r_['push']:8s} pin {r_['pin']} {r_['kind']:6s} {str(r_['stop']):12s} L {r_['L_mm']:5.1f} "
                      f"along {r_['along']:5.2f} (pred {fp:4.2f}) side {r_['side_mm']:+6.1f} | err target "
                      f"{r_['err_target_mm']:5.1f} pred {r_['err_pred_mm']:5.1f} mm")
    if not rows:
        print("no pushes found")
        return 1
    R = rows
    arr = lambda k, sel=None: np.array([r[k] for r in R if sel is None or sel(r)], float)  # noqa: E731
    print(f"\n{len(R)} robot pushes from {len(set(r['run'] for r in R))} runs")
    for name, sel in [("all", None), ("stop=graspable", lambda r: r["stop"] == "graspable"),
                      ("other stops", lambda r: r["stop"] != "graspable")]:
        al, sd, et, ep = arr("along", sel), arr("side_mm", sel), arr("err_target_mm", sel), arr("err_pred_mm", sel)
        if len(al) == 0:
            continue
        print(f"  {name:15s} n {len(al):3d} | along med {np.median(al):.2f} (p25 {np.percentile(al, 25):.2f} p75 "
              f"{np.percentile(al, 75):.2f}) | |side| med {np.median(np.abs(sd)):.1f} p90 {np.percentile(np.abs(sd), 90):.1f} mm"
              f" | end err: target model med {np.median(et):.1f} / first-graspable model med {np.median(ep):.1f} mm")
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
