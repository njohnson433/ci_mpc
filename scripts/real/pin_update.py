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

# Online error model (user 2026-11-21: "learn our current perception errors online"): every scan that directly follows a
# push is ground truth for that push's tracked end pose (assignment match, so swaps count). The errors are NOT Gaussian
# (2026-11-21 replay of 11-20: clean pushes 0.2-4 mm, but 2 of 23 "clean" pushes 20 mm off = track swaps), and a
# mean-square sigma let those two inflate every push's sigma to ~6 mm (rescans 15 -> 38 of 94). So per situation
# (track / touch / stale) a MIXTURE is learned from the last WINDOW errors:
#   core sigma  (per axis): Rayleigh median of the inliers / 1.1774, scan noise removed, shrunk to the prior (NU0 pseudo-obs)
#   p_out       P(the track is somewhere else): outliers |d| > max(OUT_MIN, 3.7 core), first pass from the prior core;
#               Beta prior (PRIOR_OUT)
#   out sigma   spread of the outliers (prior OUT_SIG0)
# Recording always runs (--learn, called by declutter_loop.sh after each scan); the learned mixture is USED only with
# DECLUTTER_LEARN_SIGMA=1. File: $PIN_SIGMA_MODEL (default ~/ci_mpc_runs/real/pin_sigma_model.json; the e2e sim sets its own).
SIGMA_PRIOR = {"track": SIGMA_TRACK, "touch": SIGMA_TOUCH, "stale": SIGMA_STALE}
PRIOR_OUT = {"track": (0.5, 10.0), "touch": (1.0, 10.0), "stale": (2.0, 6.0)}   # Beta(a, b) pseudo-counts of p_out
NU0, WINDOW, OUT_MIN, OUT_SIG0 = 4.0, 30, 8.0, 10.0      # pseudo-obs, errors kept, outlier floor [mm], outlier sigma [mm]
LEARN_SIGMA = os.environ.get("DECLUTTER_LEARN_SIGMA", "0") == "1"


def model_path():
    return os.environ.get("PIN_SIGMA_MODEL") or os.path.expanduser("~/ci_mpc_runs/real/pin_sigma_model.json")


def load_model(path=None):
    try:
        return json.load(open(path or model_path()))
    except Exception:                                         # noqa: BLE001
        return {"situations": {}, "seen": []}


def learned_mixture(sit, model=None):
    """(core sigma [mm], p_out, out sigma [mm]) of a situation; the prior when nothing is observed."""
    s0 = SIGMA_PRIOR[sit]
    a0, b0 = PRIOR_OUT[sit]
    errs = np.asarray(((model or load_model())["situations"].get(sit) or {}).get("errs", []), float)
    if len(errs) == 0:
        return s0, a0 / (a0 + b0), OUT_SIG0
    # two passes: the first outlier cut from the PRIOR (a median of 2 samples is not robust: e2e smoke, 0.7 + 28.3 mm
    # made the core 7.3 mm), the second from the core estimated on the first pass's inliers
    core = s0
    for _ in range(2):
        cut = max(OUT_MIN, 3.7 * core)
        inl, out = errs[errs <= cut], errs[errs > cut]
        sm = float(np.median(inl)) / 1.1774 if len(inl) else s0
        core = math.sqrt((NU0 * s0 ** 2 + len(inl) * max(0.0, sm ** 2 - SIGMA_SCAN ** 2)) / (NU0 + len(inl)))
    p_out = (len(out) + a0) / (len(errs) + a0 + b0)
    s_out = math.sqrt((2 * OUT_SIG0 ** 2 + float((out ** 2).sum()) / 2.0) / (2 + len(out)))
    return max(SIGMA_SCAN, core), p_out, s_out


def situation_sigma(sit):
    """(sigma_mm, p_out, out_mm) the pushed pin gets; without DECLUTTER_LEARN_SIGMA the fixed constants, no outliers."""
    return learned_mixture(sit) if LEARN_SIGMA else (SIGMA_PRIOR[sit], 0.0, OUT_SIG0)


def learn(tracked_f, scan_f, path=None):
    """One observation: the pushed pin's tracked end pose (pins_after.json track_obs) vs the scan right after it."""
    from scipy.optimize import linear_sum_assignment
    path = path or model_path()
    m = load_model(path)
    key = os.path.abspath(tracked_f)
    tj, sj = json.load(open(tracked_f)), json.load(open(scan_f))
    ob = tj.get("track_obs")
    if not ob:
        return print("pin_update: learn: no track_obs in the tracked list (no push to learn from)", flush=True)
    if key in m["seen"]:
        return print("pin_update: learn: this push was already learned", flush=True)
    T = np.array([p["pose"][:2] for p in tj["pins"]], float)
    S = np.array([p["pose"][:2] for p in sj["pins"]], float)
    if len(T) != len(S):
        return print(f"pin_update: learn: pin counts differ ({len(T)} tracked vs {len(S)} scanned), skipped", flush=True)
    r, c = linear_sum_assignment(np.linalg.norm(T[:, None] - S[None], axis=2))
    i = int(ob["pin"])
    j = int(c[list(r).index(i)])
    d = 1e3 * float(np.linalg.norm(T[i] - S[j]))
    sit = ob["situation"]
    st = m["situations"].setdefault(sit, {"errs": [], "n": 0})
    st["errs"] = (st["errs"] + [round(d, 2)])[-WINDOW:]
    st["n"] += 1
    m["seen"] = (m["seen"] + [key])[-500:]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    json.dump(m, open(path, "w"), indent=1)
    core, po, so = learned_mixture(sit, m)
    print(f"pin_update: learn: {sit} push, tracked vs scan {d:.1f} mm -> {sit}: core sigma {core:.2f} mm "
          f"(prior {SIGMA_PRIOR[sit]:.1f}), p_out {po:.2f}, n {st['n']}", flush=True)

CONTACT = 0.002                                                       # [m] closer = possible contact
HALF_LEN = 0.0195


def poly_gap_pt(q, P):
    e = np.roll(P, -1, 0) - P
    cr = e[:, 0] * (q[1] - P[:, 1]) - e[:, 1] * (q[0] - P[:, 0])
    if np.all(cr >= 0) or np.all(cr <= 0):
        return -float(np.min(np.abs(cr) / np.linalg.norm(e, axis=1)))     # inside: negative (penetration depth)
    tt = np.clip(((q - P) * e).sum(1) / (e * e).sum(1), 0, 1)
    return float(np.min(np.linalg.norm(P + tt[:, None] * e - q, axis=1)))


def pout_of(p):
    return float(p.get("p_out") or 0.0), float(p.get("out_mm") or OUT_SIG0)


def sigma_of(p):
    if p.get("sigma_mm") is not None:
        return float(p["sigma_mm"])
    return max(SIGMA_SCAN, 0.5 * float(p.get("spread_mm") or 0.0))


def _draws(n, m, seed=0):
    """Common random numbers for the pose samples (same draws for current and fresh-scan sigmas)."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, m, 3)), rng.random((n, m)), rng.normal(size=(n, m, 2))


def _sample(P, s, po, so, k, D):
    """Sample k: every pin within its mixture (core N(0, s); with prob po an extra N(0, so) jump = the track is elsewhere)."""
    Z, U, Zo = D
    Q = []
    for j, p in enumerate(P):
        d = np.r_[Z[k, j, :2] * s[j], Z[k, j, 2] * s[j] / HALF_LEN]
        if U[k, j] < po[j]:
            d[:2] += Zo[k, j] * so[j]
        Q.append(p + d)
    return Q


def decision_risk(P, sig_mm, g, step=None, tool_r=0.0031, n=64, seed=0, pout=None):
    """Per-pin probability that its graspable flag differs from the nominal one, and the probability that the next
    step's validity flips, when every pin is drawn within its uncertainty (x, y ~ N(0, s), yaw ~ N(0, s / half length),
    plus with probability p_out a jump N(0, out) = the track is on something else). Returns (p_flip per pin, p_step)."""
    import pin_plan as PP
    P = [np.asarray(p, float) for p in P]
    f0 = np.array(DC.graspable(P, g))
    v0 = PP.step_valid(P, step, g, tool_r)[0] if step is not None else None
    flips, sflip = np.zeros(len(P)), 0
    s = np.asarray(sig_mm, float) * 1e-3
    po = np.array([q[0] for q in pout]) if pout else np.zeros(len(P))
    so = np.array([q[1] for q in pout]) * 1e-3 if pout else np.zeros(len(P))
    D = _draws(n, len(P), seed)
    for k in range(n):
        Q = _sample(P, s, po, so, k, D)
        flips += np.array(DC.graspable(Q, g)) != f0
        if step is not None:
            sflip += PP.step_valid(Q, step, g, tool_r)[0] != v0
    return flips / n, sflip / n


def excess_risk(P, sig, g, step=None, tool_r=0.0031, n=64, pout=None):
    """What a re-scan could fix: the largest increase (current uncertainty vs fresh-scan sigmas, no outliers) in one
    pin's flip probability or in the next step's flip probability (same random draws for both)."""
    pn, sn = decision_risk(P, sig, g, step, tool_r, n, pout=pout)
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
    ex, what = excess_risk(P, sig, g, n=a.n, pout=[pout_of(p) for p in pj["pins"]])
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
    po_ = [pout_of(p) for p in pj["pins"]]
    po, so = np.array([q[0] for q in po_]), np.array([q[1] for q in po_]) * 1e-3
    D = _draws(a.n, len(P))
    ok = np.zeros(len(P))
    for k in range(a.n):
        ok += np.array(DC.graspable(_sample(P, sig, po, so, k, D), g))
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
    ap.add_argument("--learn", action="store_true", help="online error model: --pins = the tracked list "
                    "(pins_after.json), --scan = the scan right after it")
    ap.add_argument("--scan", default="")
    a = ap.parse_args()
    if a.learn:
        return learn(a.pins, a.scan)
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
        sit = "track"
        if float(age[-1]) > 0.5:
            sit = "stale"
            notes.append(f"track stale at the end ({age[-1]:.2f} s)")
        elif end_gap < 0.0005 or ((sm.get("stop") or {}).get("reason") == "neighbour"
                                  or "another pin" in str(sm.get("stop_reason", ""))):
            # outlines touching: the tracker's masks merge the two pins (pinpush_1016 push 4: 9 mm / 39 deg off after a
            # 0.0 mm neighbour stop); a 1.1 mm gap (push 5) tracked fine
            sit = "touch"
            notes.append(f"pushed pin ends {end_gap * 1e3:.1f} mm from another pin (tracker may merge them)")
        touched = sorted(j for j, gg in gap.items() if gg < CONTACT)
        if sit == "touch" and polys:
            jn = min(polys, key=lambda j: min(DC.poly_dist(A, B) for A in P_end for B in polys[j]))
            touched = sorted(set(touched) | {jn})
        sig0 = list(sig)                                       # before any contact inflation (for the verify check)
        s_i, po_i, so_i = situation_sigma(sit)
        track_obs = dict(pin=i, situation=sit, pose=end.tolist())
        new[i] = dict(pose=end.tolist(), n_views=0, source="tracked", spread_mm=0.0, sigma_mm=round(s_i, 2))
        if po_i > 0:
            new[i].update(p_out=round(po_i, 3), out_mm=round(so_i, 2))
            notes.append(f"learned {sit} model: sigma {s_i:.1f} mm, p_out {po_i:.2f}")
        sig[i] = s_i
        for j, gg in gap.items():
            if gg < CONTACT:
                pen = max(0.0, -gg) * 1e3
                sig[j] = float(math.hypot(sig[j], 1.0 + pen))
                new[j]["sigma_mm"] = round(sig[j], 2)
                notes.append(f"{who[j]} came {gg * 1e3:.1f} mm from pin {j} -> sigma {sig[j]:.1f} mm")
        print(f"pin_update: pin {i} tracked to ({end[0]:.4f}, {end[1]:.4f}, {math.degrees(end[2]):.0f} deg)"
              f"{'; ' + '; '.join(notes) if notes else ''}", flush=True)
    rescan, risk, verify = bool(hard), None, None
    if not hard:
        P = [np.asarray(p["pose"], float) for p in new]
        g = DC.Gripper(margin=a.grasp_margin)
        step = None
        plan_f = a.plan or (sm.get("args") or {}).get("push_plan") or ""
        if plan_f and os.path.exists(plan_f):
            pl = json.load(open(plan_f))
            if len(pl.get("steps", [])) > 1 and len(pl.get("pins", [])) == len(P):
                step = pl["steps"][1]                          # the step after the one just executed
        ex, what = excess_risk(P, sig, g, step, a.ee_radius, a.n, pout=[pout_of(p) for p in new])
        risk = dict(excess=ex, worst=what, max_risk=a.max_risk, sigma_mm=[round(v, 2) for v in sig],
                    next_step=None if step is None else int(step.get("id", step["pin"])))
        rescan = ex > a.max_risk
        msg = f"a scan would change a decision by {ex:.2f} ({what}; max sigma {max(sig):.1f} mm)"
        print(f"pin_update: {'RESCAN: ' if rescan else 'no rescan needed: '}{msg}", flush=True)
        # contact-caused rescan -> a quick wrist check of the touching pins may do (2026-11-23, pinpush_1658 push 6:
        # track right, full rescan ~80 s): with the touching pins at their clean-track sigma, would the risk be fine?
        if rescan and sm is not None and not sm.get("nothing_to_do") and (sit == "touch" or touched):
            sv = list(sig0)
            sv[i] = situation_sigma("track")[0]
            po_v = [pout_of(p) for p in new]
            po_v[i] = (0.0, po_v[i][1])                       # pout_of: (p_out, out sigma)
            ex_v, _ = excess_risk(P, sv, g, step, a.ee_radius, a.n, pout=po_v)
            if ex_v <= a.max_risk:
                vpins = sorted({i} | set(touched))
                xy = np.mean([end[:2]] + [np.asarray(new[j]["pose"][:2], float) for j in touched], axis=0) \
                    if touched else end[:2]
                verify = dict(pins=vpins, xy=[float(xy[0]), float(xy[1])], risk_if_verified=round(ex_v, 3))
                print(f"pin_update: VERIFY instead: the risk is the contact (pins {vpins}); with them verified it "
                      f"would be {ex_v:.2f} <= {a.max_risk}", flush=True)
    else:
        print(f"pin_update: RESCAN: {'; '.join(hard)}", flush=True)
    if not hard and not sm.get("nothing_to_do"):
        pj = dict(pj, track_obs=track_obs)
    else:
        pj = {k: v for k, v in pj.items() if k != "track_obs"}
    out = dict(pj, pins=new, ok=not rescan, rescan=rescan, why=hard + notes, risk=risk, source="tracked",
               from_pins=a.pins, from_push=a.push)
    if verify:
        out["verify"] = verify
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"pin_update: -> {a.out}", flush=True)
    sys.exit((3 if verify else 1) if rescan else 0)     # 3 = rescan, but a wrist check of `verify` pins may do


if __name__ == "__main__":
    main()
