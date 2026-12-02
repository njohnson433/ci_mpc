#!/usr/bin/env python3
"""(2026-12-02) Offline single-solve test on logged robot C3 states (pinpush_0937_2): do physical bounds on the QP's
contact forces remove the fake forces and let C3 plan a real push?

  base        R1844 (PA weights, ADMM 3, rho 3, s 0.043, seed_oo, nearest neighbour modelled)
  nonneg      + c3.lam_nonneg  (every friction-cone force >= 0 in the QP: no pulling contact)
  offgap      + c3.lam_off_gap 0.010  (pairs whose current gap > 10 mm get no force in the plan; tip gaps here < 8 mm,
              the neighbour is 15 mm away)
  both        nonneg + offgap
  both_a8     both + ADMM 8

Per state and variant: forecast pin travel toward the goal, the same planned pusher motion through the exact LCS
(phantom_annotate.honest_knots = PA traj_eval), the forecast split by cause (tip / table / neighbour), solve failures.
    contact_bounds_test.py RUN_DIR [--push 1 2 4] [--stride 2]
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "real"))
import phantom_annotate as PA  # noqa: E402
from ci_mpc_planner.c3plus.lcs import IPE, IPO, IQ, NX, quat_yaw  # noqa: E402

V1 = {
    "base": dict(),
    "nonneg": dict(lam_nonneg=True),
    "offgap": dict(lam_off_gap=0.010),
    "both": dict(lam_nonneg=True, lam_off_gap=0.010),
    "both_a8": dict(lam_nonneg=True, lam_off_gap=0.010, admm_iter=8),
}
# set 2 (user 2026-12-02: keep lam_off_gap, focus on the remaining table propulsion / no planned push)
OG = dict(lam_off_gap=0.010)
V2 = {
    "off": dict(OG),
    "off_N10": dict(OG, N=10),
    "off_N14": dict(OG, N=14),
    "off_touch": dict(OG, touch=True),
    "off_a8": dict(OG, admm_iter=8),
    "off_touch_a8": dict(OG, touch=True, admm_iter=8),
}
# set 3: tip behind the pin's MIDDLE (opposite the goal direction, 0.5 mm gap) vs where it was (end of the pin)
V3 = {
    "touch": dict(OG, touch=True),
    "mid": dict(OG, mid=True),
    "touch_a8": dict(OG, touch=True, admm_iter=8),
    "mid_a8": dict(OG, mid=True, admm_iter=8),
}
# set 4: s sweep with honest contact (ADMM 8), tip behind the middle (only s may be adjusted: user rule)
V4 = {f"mid_a8_s{sv}": dict(OG, mid=True, admm_iter=8, scale_fixed=sv) for sv in (0.043, 0.13, 0.4, 1.0)}
V4.update({f"mid_a3_s{sv}": dict(OG, mid=True, scale_fixed=sv) for sv in (0.13, 0.4)})
# set 5: c3.ground_dissipative (table friction may not do positive work on the pin), user 2026-12-02
DS = dict(OG, ground_dissipative=True)
V5 = {
    "off": dict(OG),
    "diss": dict(DS),
    "diss_a8": dict(DS, admm_iter=8),
    "diss_s0.13": dict(DS, scale_fixed=0.13),
    "diss_mid": dict(DS, mid=True),
    "diss_mid_s0.13": dict(DS, mid=True, scale_fixed=0.13),
}
# set 6 (user 2026-12-02): cheap pusher force, expensive table force = per-pair LCS scale (C3Options.scale_vec):
# tip pair at s_tip, table and neighbour pairs at 0.043 (penalty ~ 1/s^2 per entry)
V6 = {"uniform_s0.043": dict(OG),
      "tip0.13": dict(OG, s_tip=0.13), "tip0.4": dict(OG, s_tip=0.4),
      "tip0.4_a8": dict(OG, s_tip=0.4, admm_iter=8), "tip1.0_a8": dict(OG, s_tip=1.0, admm_iter=8),
      "tip0.4_mid_a8": dict(OG, s_tip=0.4, admm_iter=8, mid=True),
      "uniform_s0.4_mid_a8": dict(OG, scale_fixed=0.4, admm_iter=8, mid=True)}
# set 7 (user 2026-12-02): s per contact type (c3.scale_kind) - table s x tip s x dissipative x tip placement, ADMM 3
V7 = {}
for st in (0.043, 0.13, 0.4):
    for sk in sorted({st, 0.4, 1.0}):
        if sk < st:
            continue
        for dis in (False, True):
            for mid in (False, True):
                V7[f"tab{st}_tip{sk}{'_diss' if dis else ''}{'_mid' if mid else ''}"] = dict(
                    OG, scale_kind={"ee": sk, "ground": st}, scale_fixed=st, ground_dissipative=dis, mid=mid)
# set 8 (user 2026-12-02): table-only projection weight c3.u_lam_ground (ratio u_lam / u_eta = 1000 PA, 100, 10, 1)
V8 = {}
for ul in (500.0, 50.0, 5.0, 0.5):
    for sv in (0.043, 0.13):
        for adm in (3, 8):
            for mid in (False, True):
                V8[f"ratio{int(ul / 0.5)}_s{sv}_a{adm}{'_mid' if mid else ''}"] = dict(
                    OG, u_lam_ground=ul, scale_fixed=sv, admm_iter=adm, mid=mid)
VARIANTS = {"1": V1, "2": V2, "3": V3, "4": V4, "5": V5, "6": V6, "7": V7, "8": V8}[os.environ.get("SET", "2")]
if os.environ.get("ONLY"):            # comma-separated variant indices of this set (split a set over processes)
    _ix = [int(v) for v in os.environ["ONLY"].split(",")]
    VARIANTS = {k: v for i, (k, v) in enumerate(VARIANTS.items()) if i in _ix}


def touch_tip(e, o):
    """move the tip centre (in the plane) so its surface is 0.5 mm from the nearest pin face (same side)."""
    from ci_mpc_planner import declutter as DC
    best = None
    for P in DC.pin_polys(tuple(o)):
        for i in range(len(P)):
            a_, b_ = np.asarray(P[i]), np.asarray(P[(i + 1) % len(P)])
            t = np.clip((e - a_) @ (b_ - a_) / ((b_ - a_) @ (b_ - a_)), 0, 1)
            q = a_ + t * (b_ - a_)
            dd = np.linalg.norm(e - q)
            if best is None or dd < best[0]:
                best = (dd, q)
    dd, q = best
    u = (e - q) / max(dd, 1e-9)
    return q + u * (0.00306 + 0.0005)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--push", type=int, nargs="*", default=[1, 2, 4])
    ap.add_argument("--stride", type=int, default=2)
    a = ap.parse_args()
    res = {v: [] for v in VARIANTS}
    for p in a.push:
        pd = os.path.join(a.run, f"push_{p}")
        D = [json.loads(l) for l in open(os.path.join(pd, "dash.jsonl"))]
        s = json.load(open(os.path.join(pd, "summary.json")))
        g = np.array([float(v) for v in s["args"]["goal"][0].split(",")])
        g[2] = math.radians(g[2])
        oth = np.array(s.get("others") or [[9, 9, 0]], float)
        plans = [m["data"] for m in D if m["type"] == "plan" and m["data"]["mode"] == "c3"][::a.stride]
        for d in plans:
            o, e = np.array(d["obj"][0], float), np.array(d["ee"][0], float)
            nb = oth[np.argmin(np.linalg.norm(oth[:, :2] - o[:2], axis=1))]
            ug = (g[:2] - o[:2]) / np.linalg.norm(g[:2] - o[:2])
            for name, kw in VARIANTS.items():
                c, geo = PA.make(kw.get("admm_iter", 3), kw.get("N", 7))
                for k, v in kw.items():
                    if k not in ("admm_iter", "N", "touch", "mid", "s_tip"):
                        setattr(c.c3.o, k, v)
                c.reset_goal(g[:2], g[2])
                x = np.zeros(NX + 13)
                x[IQ] = quat_yaw(o[2])
                x[IPO] = [o[0], o[1], geo.h]
                et = touch_tip(e, o) if kw.get("touch") else e
                if kw.get("mid"):                    # from far behind the centre (against the goal) onto the pin
                    et = touch_tip(o[:2] - 0.05 * ug, o)
                x[IPE] = [et[0], et[1], 0.008]
                x[NX:NX + 4] = quat_yaw(nb[2])
                x[NX + 4:NX + 7] = [nb[0], nb[1], geo.h]
                c.set_extras([geo])
                if "s_tip" in kw:                    # per-pair scale: tip ("ee") pairs s_tip, every other pair 0.043
                    kinds = [ct[4] for ct in c.fac.contacts(x)]
                    per = c.fac.build(x).D.shape[1] // len(kinds)
                    c.c3.o.scale_vec = np.repeat([kw["s_tip"] if k_ == "ee" else 0.043 for k_ in kinds], per)
                xg = c._goal_state(x)
                Q, Rm = c._costs(x, xg)
                cost, plan = c._evaluate(x, Q, Rm, xg)
                if not plan.get("ok") or not np.isfinite(cost):
                    res[name].append([np.nan] * 7)
                    continue
                X = np.asarray(plan["X_full"])
                H = PA.honest_knots(c, x, plan)
                S = PA.source_split(c, x, plan)
                fc = 1e3 * (X[-1][IPO][:2] - X[0][IPO][:2]) @ ug
                hn = 1e3 * (H[-1][IPO][:2] - H[0][IPO][:2]) @ ug
                tip = 1e3 * np.array(S["tip"][-1]) @ ug
                tab = 1e3 * np.array(S["table"][-1]) @ ug
                nbr = 1e3 * np.linalg.norm(S["neighbour"][-1])
                tipm = 1e3 * (X[-1][IPE][:2] - X[0][IPE][:2]) @ ug
                LF = np.asarray(plan.get("Lam_full", plan["Lam"]))
                kinds = [ct[4] for ct in c.fac.contacts(x)]
                pb = [ct[6] if len(ct) > 6 else None for ct in c.fac.contacts(x)]
                pat = []
                for k in range(1, len(LF)):
                    for i, k_ in enumerate(kinds):
                        if k_ == "ground" and pb[i] == 0:
                            on = LF[k, 4 * i:4 * i + 4] > 1e-9
                            pat.append(1.0 if 0 < on.sum() < 4 else 0.0)
                res[name].append([fc, hn, tip, tab, nbr, tipm, 100 * np.mean(pat) if pat else np.nan])
        print(f"push_{p}: {len(plans)} states done", flush=True)
    print("\nper variant (mm toward the goal unless noted; phantom = forecast >= 2 mm with real-contact < 1 mm;"
          " real push = real-contact pin >= 2 mm toward the goal)")
    print(f"{'variant':8s} {'n':>4s} {'fail':>5s} {'forecast':>9s} {'real':>6s} {'phantom':>8s} {'real push':>10s} "
          f"{'tip':>6s} {'table':>6s} {'table fwd':>10s} {'|neigh|':>8s} {'pusher':>7s} {'slide':>6s}")
    for name, r in res.items():
        R = np.array(r, float)
        ok = np.isfinite(R[:, 0])
        fc, hn, tip, tab, nbr, tipm, slide = R[ok].T
        print(f"{name:8s} {len(R):4d} {100 * (1 - ok.mean()):4.0f}% {np.median(fc):+9.1f} {np.median(hn):+6.1f} "
              f"{100 * np.mean((fc >= 2) & (hn < 1)):7.0f}% {100 * np.mean(hn >= 2):9.0f}% {np.median(tip):+6.1f} "
              f"{np.median(tab):+6.1f} {100 * np.mean(tab > 0.5):9.0f}% {np.median(nbr):8.1f} {np.median(tipm):+7.1f} {np.nanmean(slide):5.0f}%")


if __name__ == "__main__":
    main()
