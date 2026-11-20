#!/usr/bin/env python3
"""After a declutter push: update the pin list from the push log, and re-scan only when the pin UNCERTAINTY matters.

User (2026-11-18): "is a rescan really needed after every push? ... track where we pushed the pin to". User (2026-11-20,
pinpush_1016: 6 rescans, 2 of them changed no pin by more than 1.3 mm): "only rescan if the uncertainty around where the
pins are is too big, not hard on a certain rule".

  pin_update.py --pins <pins.json> --push <push dir> --out <new pins.json> [--plan <plan.json the push came from>]
  pin_update.py --check-done --pins <pins.json>          (all graspable on a tracked list: is a confirming scan needed?)

Every pin carries a 1-sigma position uncertainty `sigma_mm` (yaw: sigma / half pin length):
  - from a scan: max(SIGMA_SCAN, spread_mm / 2) (the multi-view fusion spread)
  - the pushed pin: its last tracked pose, SIGMA_TRACK (wrist tracker jitter 0.5-0.7 mm); SIGMA_TOUCH if it ends within
    2 mm of another pin (touching outlines merge in the tracker's masks: pinpush_1016 push 4 ended 9 mm / 39 deg off);
    SIGMA_STALE if the track is stale at the end
  - every other pin: unchanged unless the pushed pin's swept footprint or the low pusher came within CONTACT of it:
    sigma = sqrt(sigma^2 + (1 mm + penetration)^2) (a touch at 0 mm moves a 22 g pin ~1 mm at most; pinpush_1016 push 5,
    0.2 mm: every pin within 1.3 mm of the rescan; push 2, -3.1 mm: that pin had moved 6.5 mm)
Re-scan decision (Monte Carlo, N samples of every pin within its sigma): the probability that a decision differs from
the nominal one - any pin's graspable flag, the next planned step's validity (pin_plan.step_valid) - with the CURRENT
sigmas minus the same probability with fresh-scan sigmas (what a re-scan could fix). Re-scan if that excess > --max-risk.
Still a hard re-scan: no push log, push aborted. Exit 1 = re-scan, 0 = the updated list is trusted.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
sys.path.insert(0, HERE)
from ci_mpc_planner import declutter as DC  # noqa: E402

# SIGMA_TRACK: pushed pin's end pose vs the following rescan, pinpush_1016: 3.5 / 1.0 / 0.2 / 1.7 / 4.0 / 2.1 mm -> RMS 2.2
# (the touching case, 9.1 mm, is SIGMA_TOUCH)
SIGMA_SCAN, SIGMA_TRACK, SIGMA_TOUCH, SIGMA_STALE = 1.0, 2.2, 6.0, 6.0   # [mm]
CONTACT = 0.002                                                       # [m] closer = possible contact
HALF_LEN = 0.0195


def poly_gap_pt(q, P):
    e = np.roll(P, -1, 0) - P
    cr = e[:, 0] * (q[1] - P[:, 1]) - e[:, 1] * (q[0] - P[:, 0])
    if np.all(cr >= 0) or np.all(cr <= 0):
        return -float(np.min(np.abs(cr) / np.linalg.norm(e, axis=1)))     # inside: negative (penetration depth)
    tt = np.clip(((q - P) * e).sum(1) / (e * e).sum(1), 0, 1)
    return float(np.min(np.linalg.norm(P + tt[:, None] * e - q, axis=1)))


def sigma_of(p):
    if p.get("sigma_mm") is not None:
        return float(p["sigma_mm"])
    return max(SIGMA_SCAN, 0.5 * float(p.get("spread_mm") or 0.0))


def decision_risk(P, sig_mm, g, step=None, tool_r=0.0031, n=64, seed=0):
    """Per-pin probability that its graspable flag differs from the nominal one, and the probability that the next
    step's validity flips, when every pin is drawn within its sigma (x, y ~ N(0, s), yaw ~ N(0, s / half length)).
    Returns (p_flip per pin [array], p_step)."""
    import pin_plan as PP
    rng = np.random.default_rng(seed)
    P = [np.asarray(p, float) for p in P]
    f0 = np.array(DC.graspable(P, g))
    v0 = PP.step_valid(P, step, g, tool_r)[0] if step is not None else None
    flips, sflip = np.zeros(len(P)), 0
    s = np.asarray(sig_mm, float) * 1e-3
    for _ in range(n):
        Q = [p + np.r_[rng.normal(0, s[k], 2), rng.normal(0, s[k] / HALF_LEN)] for k, p in enumerate(P)]
        flips += np.array(DC.graspable(Q, g)) != f0
        if step is not None:
            sflip += PP.step_valid(Q, step, g, tool_r)[0] != v0
    return flips / n, sflip / n


def excess_risk(P, sig, g, step=None, tool_r=0.0031, n=64):
    """What a re-scan could fix: the largest increase (current sigmas vs fresh-scan sigmas) in one pin's flip
    probability or in the next step's flip probability (same random draws for both)."""
    pn, sn = decision_risk(P, sig, g, step, tool_r, n)
    ps, ss = decision_risk(P, [SIGMA_SCAN] * len(P), g, step, tool_r, n)
    d = pn - ps
    j = int(np.argmax(d)) if len(d) else 0
    worst = (float(d[j]), f"pin {j} graspable flag {ps[j]:.2f} -> {pn[j]:.2f}") if len(d) else (0.0, "")
    if step is not None and sn - ss > worst[0]:
        worst = (float(sn - ss), f"next step validity {ss:.2f} -> {sn:.2f}")
    return worst


def check_done(a):
    pj = json.load(open(a.pins))
    P = [np.asarray(p["pose"], float) for p in pj["pins"]]
    sig = [sigma_of(p) for p in pj["pins"]]
    g = DC.Gripper(margin=a.grasp_margin)
    ex, what = excess_risk(P, sig, g, n=a.n)
    need = ex > a.max_risk
    print(f"pin_update: all graspable on the tracked list; a scan would change the decision by {ex:.2f} ({what}; "
          f"sigmas {', '.join(f'{v:.1f}' for v in sig)} mm) -> {'CONFIRM with a scan' if need else 'trusted, no scan'}",
          flush=True)
    sys.exit(1 if need else 0)


def check_robust(a):
    """Final 'all graspable' decision under the pins' uncertainty (2026-11-20, e2e 1106 seed 1: the confirming scan said
    all graspable while one pin was truly blocked - scan noise ~1 mm right at the 12 mm limit): P(pin graspable) per
    pin with every pin drawn within its sigma; exit 1 if any pin is below --p-done (the loop then plans with a margin of
    margin + z sigma so the borderline pins get one more push)."""
    pj = json.load(open(a.pins))
    P = [np.asarray(p["pose"], float) for p in pj["pins"]]
    sig = np.array([sigma_of(p) for p in pj["pins"]]) * 1e-3
    g = DC.Gripper(margin=a.grasp_margin)
    rng = np.random.default_rng(0)
    ok = np.zeros(len(P))
    for _ in range(a.n):
        Q = [p + np.r_[rng.normal(0, sig[k], 2), rng.normal(0, sig[k] / HALF_LEN)] for k, p in enumerate(P)]
        ok += np.array(DC.graspable(Q, g))
    ok /= a.n
    clr = [DC.grasp_clearance(i, P, g)[0] for i in range(len(P))]
    weak = [i for i in range(len(P)) if ok[i] < a.p_done]
    print("pin_update: final check, P(graspable) per pin: " + ", ".join(
        f"{i}: {ok[i]:.2f} ({1e3 * clr[i]:.1f} mm)" if np.isfinite(clr[i]) else f"{i}: {ok[i]:.2f}" for i in range(len(P)))
        + (f" -> pins {weak} below {a.p_done}: one more push each" if weak else " -> robust"), flush=True)
    sys.exit(1 if weak else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pins", required=True)
    ap.add_argument("--push", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--plan", default="", help="the plan.json the push came from (its next step is checked too)")
    ap.add_argument("--check-done", action="store_true")
    ap.add_argument("--ee-radius", type=float, default=0.0031)
    ap.add_argument("--low-z", type=float, default=0.016, help="pusher centre below table + this = can touch a pin [m]")
    ap.add_argument("--grasp-margin", type=float, default=0.012)
    ap.add_argument("--max-risk", type=float, default=0.25, help="re-scan when a scan would change a decision (one pin's "
                    "graspable flag or the next step's validity) with probability more than this")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--check-robust", action="store_true", help="final check: every pin graspable with p >= --p-done")
    ap.add_argument("--p-done", type=float, default=0.9)
    a = ap.parse_args()
    if a.check_robust:
        a.n = max(a.n, 200)
        return check_robust(a)
    if a.check_done:
        return check_done(a)
    hard = []
    pj = json.load(open(a.pins))
    try:
        sm = json.load(open(os.path.join(a.push, "summary.json")))
        z = np.load(os.path.join(a.push, "traj.npz"), allow_pickle=True)
    except Exception as e:                                    # noqa: BLE001
        sm, z = None, None
        hard.append(f"no push log ({e})")
    if sm is not None:
        if sm.get("aborted"):
            hard.append(f"push aborted: {sm['aborted']}")
        if "declutter" not in sm and not sm.get("nothing_to_do"):
            hard.append("no declutter pin index in the summary")
    new = [dict(p) for p in pj["pins"]]
    sig = [sigma_of(p) for p in pj["pins"]]
    notes = []
    if not hard and sm.get("nothing_to_do"):
        notes.append("planner said nothing to push")
    elif not hard:
        i = int(sm["declutter"]["pin"])
        obj, yaw, ee = z["obj"], z["yaw"], z["ee"]
        age = z["track_age"] if "track_age" in z.files else np.zeros(len(obj))
        others = [(j, np.asarray(p["pose"], float)) for j, p in enumerate(pj["pins"]) if j != i]
        polys = {j: DC.pin_polys(p) for j, p in others}
        gap = {j: 9.0 for j, _ in others}
        who = {}
        for k in range(0, len(obj), 2):                        # the pushed pin's swept footprint
            P_t = DC.pin_polys((obj[k][0], obj[k][1], yaw[k]))
            for j, PP_ in polys.items():
                gg = min(DC.poly_dist(A, B) for A in P_t for B in PP_)
                if gg < gap[j]:
                    gap[j], who[j] = gg, "pin"
            if ee[k][2] < a.low_z:                             # the pusher while low (traj z is table-relative)
                for j, PP_ in polys.items():
                    gg = min(poly_gap_pt(ee[k][:2], B) for B in PP_) - a.ee_radius
                    if gg < gap[j]:
                        gap[j], who[j] = gg, "pusher"
        end = np.array([obj[-1][0], obj[-1][1], yaw[-1]], float)
        P_end = DC.pin_polys(end)
        end_gap = min(DC.poly_dist(A, B) for j, PP_ in polys.items() for A in P_end for B in PP_) if polys else 9.0
        s_i = SIGMA_TRACK
        if float(age[-1]) > 0.5:
            s_i = SIGMA_STALE
            notes.append(f"track stale at the end ({age[-1]:.2f} s)")
        elif end_gap < 0.0005 or ((sm.get("stop") or {}).get("reason") == "neighbour"
                                  or "another pin" in str(sm.get("stop_reason", ""))):
            # outlines touching: the tracker's masks merge the two pins (pinpush_1016 push 4: 9 mm / 39 deg off after a
            # 0.0 mm neighbour stop); a 1.1 mm gap (push 5) tracked fine
            s_i = SIGMA_TOUCH
            notes.append(f"pushed pin ends {end_gap * 1e3:.1f} mm from another pin (tracker may merge them)")
        new[i] = dict(pose=end.tolist(), n_views=0, source="tracked", spread_mm=0.0, sigma_mm=s_i)
        sig[i] = s_i
        for j, gg in gap.items():
            if gg < CONTACT:
                pen = max(0.0, -gg) * 1e3
                sig[j] = float(math.hypot(sig[j], 1.0 + pen))
                new[j]["sigma_mm"] = round(sig[j], 2)
                notes.append(f"{who[j]} came {gg * 1e3:.1f} mm from pin {j} -> sigma {sig[j]:.1f} mm")
        print(f"pin_update: pin {i} tracked to ({end[0]:.4f}, {end[1]:.4f}, {math.degrees(end[2]):.0f} deg)"
              f"{'; ' + '; '.join(notes) if notes else ''}", flush=True)
    rescan, risk = bool(hard), None
    if not hard:
        P = [np.asarray(p["pose"], float) for p in new]
        g = DC.Gripper(margin=a.grasp_margin)
        step = None
        plan_f = a.plan or (sm.get("args") or {}).get("push_plan") or ""
        if plan_f and os.path.exists(plan_f):
            pl = json.load(open(plan_f))
            if len(pl.get("steps", [])) > 1 and len(pl.get("pins", [])) == len(P):
                step = pl["steps"][1]                          # the step after the one just executed
        ex, what = excess_risk(P, sig, g, step, a.ee_radius, a.n)
        risk = dict(excess=ex, worst=what, max_risk=a.max_risk, sigma_mm=[round(v, 2) for v in sig],
                    next_step=None if step is None else int(step.get("id", step["pin"])))
        rescan = ex > a.max_risk
        msg = f"a scan would change a decision by {ex:.2f} ({what}; max sigma {max(sig):.1f} mm)"
        print(f"pin_update: {'RESCAN: ' if rescan else 'no rescan needed: '}{msg}", flush=True)
    else:
        print(f"pin_update: RESCAN: {'; '.join(hard)}", flush=True)
    out = dict(pj, pins=new, ok=not rescan, rescan=rescan, why=hard + notes, risk=risk, source="tracked",
               from_pins=a.pins, from_push=a.push)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"pin_update: -> {a.out}", flush=True)
    sys.exit(1 if rescan else 0)


if __name__ == "__main__":
    main()
