#!/usr/bin/env python3
"""Does the rollout cost-to-go (cp.ctg_score's cycle value) tell good detours from bad off-goal contacts? (2026-12-09)

Offline, on logged Isaac S1 pushes (step-B decision sets ~/ci_mpc_runs/rollout_val/b{1,2,3}.json, current stack R1844):
per push, the executed contacts (tip at push height within 5.1 mm of the pin outline) are classified on-plan (pin->tip
direction within 30 deg of the push direction pin->target) or off; detour = off-plan in the first third of the contacts,
on-plan in the last third; off-throughout = off in both thirds (the 12-08 split: reached 84 % (n 31) vs 50 % (n 221)).
At up to 3 contact moments in the first third, the controller's cost-to-go is evaluated exactly as cp.ctg_score does it
(controller._ctg_roll / _ctg_values, single-pin honest LCS, tip toward the goal at ctg_v until the pin stalls; cycle value
V_k = t_k + d_end_k / p* x (ctg_repos + t*), + ctg_repos for a candidate the tip must move to), for the ACTUAL contact
(travel 0) and 12 ring candidates around the pin (travel ctg_repos). Reported per push (mean over its moments):
  stay  = V_act <= min V_ring + ctg_hyst (ctg_score would keep the contact)
  regret = V_act - min V_ring
  angle = contact angle off the push direction (what the cone uses)
Questions: (1) detours vs off-throughout: does ctg keep the detours and leave the bad ones?  (2) over all off-plan-start
pushes: AUC of regret vs NOT reached, compared with the angle's AUC, overall and within push-length bins.

    python3 scripts/sim/multi_pin/ctg_detour.py --b 1 --out f.json      (one decision set per process)
    python3 scripts/sim/multi_pin/ctg_detour.py --report f1.json f2.json ...
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [os.path.join(R, "ci_mpc_planner"), os.path.join(R, "scripts/isaac"), os.path.join(R, "scripts/real"),
                os.path.join(R, "scripts/sim/multi_pin")]
from ci_mpc_planner import declutter as D  # noqa: E402
from ci_mpc_planner.c3plus.lcs import IPE, IPO, IQ, NX, quat_yaw  # noqa: E402
import e2_neighbours_robot as E2  # noqa: E402

ON_DEG, CONTACT, Z_MAX, N_RING, HYST = 30.0, 0.0051, 0.014, 12, 0.5


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    return float(((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean()))


def contacts(rd, k, pin, target):
    tr = np.load(os.path.join(rd, "traj.npz"), allow_pickle=True)
    idx = np.flatnonzero(tr["goal"] == k)
    d = np.asarray(target[:2], float) - np.asarray(pin[:2], float)
    d /= max(np.linalg.norm(d), 1e-9)
    out = []
    for e, o, y in zip(tr["ee"][idx], tr["obj"][idx], tr["yaw"][idx]):
        if e[2] > Z_MAX or D.point_outline_dist(e[:2], (o[0], o[1], y)) >= CONTACT:
            continue
        v = o[:2] - e[:2]
        v /= max(np.linalg.norm(v), 1e-9)
        out.append((math.degrees(math.acos(np.clip(v @ d, -1, 1))), np.array([o[0], o[1], y]), e[:2].copy()))
    return out


def ring(pin, n=N_RING, standoff=0.004):
    """candidate tip positions around the pin outline (standoff from it, at push height), like the sampler's perimeter."""
    V = np.concatenate(D.pin_polys(tuple(pin)))
    c = np.asarray(pin[:2], float)
    out = []
    for a in np.linspace(0, 2 * np.pi, n, endpoint=False):
        u = np.array([np.cos(a), np.sin(a)])
        out.append(c + u * (float(((V - c) @ u).max()) + 0.00307 + standoff))
    return out


def evaluate(b, out, max_n):
    res = json.load(open(os.path.expanduser(f"~/ci_mpc_runs/rollout_val/b{b}.json")))[:max_n]
    rows, t0, cache = [], time.time(), {}
    for n_, x in enumerate(res):
        S = json.load(open(x["f"]))["declutter"]
        pu = S["pushes"][x["k"]]
        P0 = np.array(S["states"][x["k"]]["poses"][pu["pin"]], float)
        t = np.array(pu["target"], float)
        try:
            C = contacts(os.path.dirname(x["f"]), x["k"], P0, t)
        except (OSError, KeyError, ValueError):
            continue
        if len(C) < 5:
            continue
        a = np.array([c[0] for c in C])
        m3 = max(1, len(a) // 3)
        first_on, last_on = float(np.mean(a[:m3] < ON_DEG)), float(np.mean(a[-m3:] < ON_DEG))
        key = tuple(np.round(t[:2], 4))
        if key not in cache:
            cache.clear()
            cache[key] = E2.make(t, 0, False)
        c, g = cache[key]
        moments = [C[i] for i in np.unique(np.linspace(0, m3 - 1, 3).astype(int))]
        vals = []
        for ang, pin, tip in moments:
            x0 = np.zeros(NX)
            x0[IQ] = quat_yaw(pin[2])
            x0[IPO] = [pin[0], pin[1], g.h]
            cands = [np.r_[tip, 0.008]] + [np.r_[q, 0.008] for q in ring(pin)]
            V, rolls = c._ctg_values(x0, cands)
            vals.append(dict(angle=float(ang), V_act=float(V[0]), V_best=float(V[1:].min()),
                             prog_act_mm=1e3 * (rolls[0][1] - rolls[0][2])))
        rows.append(dict(f=x["f"], k=x["k"], success=bool(pu.get("success")), L=x["L"], first_on=first_on, last_on=last_on,
                         angle=float(np.mean([v["angle"] for v in vals])),
                         regret=float(np.mean([v["V_act"] - v["V_best"] for v in vals])),
                         stay=float(np.mean([v["V_act"] <= v["V_best"] + HYST for v in vals])),
                         prog_act_mm=float(np.mean([v["prog_act_mm"] for v in vals])), moments=vals))
        if (n_ + 1) % 25 == 0:
            print(f"  {n_ + 1}/{len(res)}  {(time.time() - t0) / 60:.1f} min", flush=True)
    json.dump(rows, open(out, "w"))
    return rows


def report(rows):
    s = np.array([r["success"] for r in rows])
    fo, lo = np.array([r["first_on"] for r in rows]), np.array([r["last_on"] for r in rows])
    reg, ang, stay, L = (np.array([r[k] for r in rows]) for k in ("regret", "angle", "stay", "L"))
    print(f"\npushes with >= 5 contacts: {len(rows)}; reached {s.mean():.2f}")
    det, bad, on = (fo < 0.3) & (lo > 0.6), (fo < 0.3) & (lo < 0.3), fo >= 0.3
    for name, m in (("detour (off first, on last)", det), ("off-plan throughout", bad), ("on-plan start", on)):
        print(f"  {name:28s} n {m.sum():3d} reached {s[m].mean():.2f} | ctg keeps the contact {stay[m].mean():.2f}; "
              f"regret median {np.median(reg[m]):+.2f} s; angle median {np.median(ang[m]):.0f} deg")
    print(f"  ranking detour above off-throughout (AUC, higher = detours look better): ctg -regret "
          f"{auc(-reg[det], -reg[bad]):.2f}, -angle {auc(-ang[det], -ang[bad]):.2f}")
    off = fo < 0.3
    print(f"  off-plan-start pushes (n {off.sum()}): AUC for NOT reached: ctg regret {auc(reg[off & ~s], reg[off & s]):.2f}, "
          f"angle {auc(ang[off & ~s], ang[off & s]):.2f}, push length {auc(L[off & ~s], L[off & s]):.2f}")
    print(f"  all pushes (n {len(rows)}): AUC for NOT reached: ctg regret {auc(reg[~s], reg[s]):.2f}, angle {auc(ang[~s], ang[s]):.2f}, "
          f"push length {auc(L[~s], L[s]):.2f}")
    for a_, b_ in ((0, 0.03), (0.03, 0.06), (0.06, 1.0)):
        m = (L >= a_) & (L < b_)
        print(f"    length {1e3 * a_:.0f}-{1e3 * b_:.0f} mm (n {m.sum()}, reached {s[m].mean():.2f}): ctg regret "
              f"{auc(reg[m & ~s], reg[m & s]):.2f}, angle {auc(ang[m & ~s], ang[m & s]):.2f}")
    print(f"  corr(regret, angle) {np.corrcoef(reg, ang)[0, 1]:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b", type=int)
    ap.add_argument("--max", type=int, default=10 ** 9)
    ap.add_argument("--out", default="")
    ap.add_argument("--report", nargs="*")
    a = ap.parse_args()
    if a.report:
        rows = sum((json.load(open(f)) for f in a.report), [])
    else:
        rows = evaluate(a.b, a.out, a.max)
    report(rows)


if __name__ == "__main__":
    main()
