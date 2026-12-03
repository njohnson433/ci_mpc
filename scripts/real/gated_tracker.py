#!/usr/bin/env python3
"""(src-pa 2026-12-03) Physics-gated pin tracker, offline on logged pinpush runs (contact constraints in the state
estimator, as Yu & Rodriguez ICRA 2018 / Vysics RSS 2025 / Koval IJRR 2015, here as a simple gated Kalman filter).

Per sample (traj.npz, 20 Hz): measurement z = the runner's tracked pin pose (x, y, yaw), measured tip.
State: pin pose p (Kalman, diagonal) + tip-to-pin offset b (true tip = measured tip + b; per push, starts at the
session estimate = ridge LS over the contact events of the run's EARLIER pushes, contact_bias.py).
  1. contact test: corrected gap g_c = outline distance(tip + b, p) - r_tip; contact if g_c <= GATE_C.
  2. predict: contact -> the pin centre follows the tip's displacement INTO the pin (normal component, quasi-static),
     process noise Q_c; no contact -> the pin does not move (a pin nobody touches cannot move), process noise Q_f.
  3. update with z, Mahalanobis gate (outliers = tracker jumps / swaps are rejected); K_REACQ consecutive rejections ->
     re-acquire at the measurement (counted: that is real motion the gate held back, or a lost track).
  4. offset: at a push event (pin measured moving with the tip, as contact_bias.py) the true gap is 0, and the tip
     cannot be inside the pin (g_c < 0) -> b += K_B * (-g_c) * n (n = outline normal pin -> tip).
  5. no penetration: if g_c < 0 after the update, the pin estimate is moved out along -n by -g_c.
Metrics (raw track vs filtered track):
  fake motion   0.3 s windows with the corrected tip >= 10 mm from the pin: share with pin motion >= 1 mm
  held back     push events (pin clearly pushed in the raw track) where the filter says "no contact"
  lag           |filtered - raw| at the end of windows with raw motion >= 2 mm and the tip in contact
  re-acquire    count of K_REACQ re-acquisitions (per push hour)
  prediction    (--predict) planner LCS (prescribed tip, residual_replay.predict, theta 0) from the window start:
                raw tip + raw pose vs corrected tip + filtered pose, scored against the RAW track on windows where
                the corrected tip comes within 10 mm (windows with no possible contact are excluded: raw motion
                there is known to be tracker motion)

    gated_tracker.py RUN_DIR [...] [--predict] [--out OUT.json]
"""
import argparse
import glob
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
import contact_bias as CB  # noqa: E402
import fg_smoother as FG  # noqa: E402

GATE_C = float(os.environ.get("GATE_C", "0.004"))   # contact margin on the corrected gap [m]
Q_C = np.array([0.002, 0.002, 0.10]) ** 2      # per 50 ms in contact: xy 2 mm, yaw 0.1 rad
Q_F = np.array([0.0001, 0.0001, 0.003]) ** 2   # free: 0.1 mm, 0.003 rad (slow re-centering only)
R_Z = np.array([0.0008, 0.0008, 0.05]) ** 2    # tracker noise (p50 0.36 mm / 0.3 s when untouched; yaw 0.05 rad)
MAHA = 4.0
K_REACQ = 4
K_B = 0.15
B_MAX = 0.008


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def push_event(O, E, t, i):
    dtw = t[i + 2] - t[i - 2]
    if dtw <= 0:
        return False
    vp = (O[i + 2, :2] - O[i - 2, :2]) / dtw
    vt = (E[i + 2, :2] - E[i - 2, :2]) / dtw
    sp, st = np.linalg.norm(vp), np.linalg.norm(vt)
    return sp >= 0.010 and st >= 0.005 and vp @ vt >= math.cos(math.radians(60)) * sp * st


def run_filter(pd, b0):
    z = np.load(os.path.join(pd, "traj.npz"), allow_pickle=True)
    t, O, Y, E, M, A = z["t"], z["obj"], np.unwrap(z["yaw"]), z["ee"], z["mode"], z["track_age"]
    if O.ndim < 2 or len(t) < 10:
        return None
    Zm = np.c_[O[:, :2], Y]
    p = Zm[0].copy()
    P = np.diag(R_Z).copy()
    b = np.array(b0, float)
    F, G, C, BH, NREJ = [p.copy()], [], [], [b.copy()], 0
    reacq = 0
    for k in range(1, len(t)):
        tip0, tip1 = E[k - 1, :2] + b, E[k, :2] + b
        low = E[k, 2] < 0.015
        pose = (float(p[0]), float(p[1]), float(p[2]))
        g, n = CB.gap_and_normal(tip1.astype(float), pose)
        contact = low and g <= GATE_C
        if contact:                                   # quasi-static: centre follows the tip's motion into the pin
            g0, n0 = CB.gap_and_normal(tip0.astype(float), pose)
            dn = -(tip1 - tip0) @ n0                  # displacement toward the pin (n points pin -> tip)
            if dn > 0:
                p[:2] += dn * -n0
            P = P + np.diag(Q_C)
        else:
            P = P + np.diag(Q_F)
        # measurement update with an innovation gate
        inn = Zm[k] - p
        inn[2] = wrap(inn[2])
        S = np.diag(P) + R_Z
        if np.all(np.abs(inn) <= MAHA * np.sqrt(S)) and A[k] < 0.15:
            Kg = np.diag(P) / S
            p = p + Kg * inn
            P = np.diag((1 - Kg) * np.diag(P))
            NREJ = 0
        else:
            NREJ += 1 if A[k] < 0.15 else 0
            if NREJ >= K_REACQ:
                p = Zm[k].copy()
                P = np.diag(R_Z).copy()
                NREJ = 0
                reacq += 1
        # offset: push event (true gap 0) or penetration (gap < 0)
        pose = (float(p[0]), float(p[1]), float(p[2]))
        g, n = CB.gap_and_normal((E[k, :2] + b).astype(float), pose)
        ev = 2 <= k < len(t) - 2 and M[k] == 0 and low and A[k] < 0.15 and push_event(O, E, t, k) and -0.010 <= g <= 0.012
        if ev or (low and g < 0):
            b = b + K_B * (-g) * n
            nb = np.linalg.norm(b)
            if nb > B_MAX:
                b *= B_MAX / nb
            g, n = CB.gap_and_normal((E[k, :2] + b).astype(float), pose)
        if low and g < 0:                             # no penetration: the pin is where the tip is not
            p[:2] += g * n                            # g < 0: move the pin away from the tip
        F.append(p.copy())
        G.append(float(g))
        C.append(bool(contact))
        BH.append(b.copy())
    return dict(t=t, raw=Zm, filt=np.array(F), tip=E, mode=M, age=A, contact=np.array([False] + C),
                gap=np.array([np.nan] + G), b=np.array(BH), reacq=reacq, dur=float(t[-1] - t[0]))


def run_filter_online(pd, b0):
    """The runner's online filter (gated_pin_filter.GatedPinFilter, causal push events) on a logged push."""
    import gated_pin_filter as GPF
    z = np.load(os.path.join(pd, "traj.npz"), allow_pickle=True)
    t, O, Y, E, M, A = z["t"], z["obj"], np.unwrap(z["yaw"]), z["ee"], z["mode"], z["track_age"]
    if O.ndim < 2 or len(t) < 10:
        return None
    f = GPF.GatedPinFilter(gate=GATE_C, b0=b0)
    F, C, G, BH = [], [], [], []
    for k in range(len(t)):
        F.append(f.step(float(t[k]), (O[k, 0], O[k, 1], Y[k]), E[k], age=float(A[k]), push_mode=bool(M[k] == 0)))
        C.append(f.contact)
        G.append(f.g)
        BH.append(f.b.copy())
    return dict(t=t, raw=np.c_[O[:, :2], Y], filt=np.array(F), tip=E, mode=M, age=A, contact=np.array(C),
                gap=np.array(G), b=np.array(BH), reacq=f.reacq, dur=float(t[-1] - t[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--predict", action="store_true")
    ap.add_argument("--estimator", default="kf", choices=["kf", "online", "fg"])
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.predict:
        import residual_replay as RR
        fac, geo, pp = RR.make_fac()
    tot = dict(fake_raw=[], fake_f=[], held=[], lag=[], follow=[], reacq=0, dur=0.0, e_raw=[], e_cor=[], mv=[], pm_raw=[], pm_cor=[])
    for r in a.runs:
        pds = sorted((p for p in glob.glob(os.path.join(r, "push_*")) if re.search(r"push_\d+$", p)
                      and os.path.exists(os.path.join(p, "traj.npz"))), key=lambda p: int(re.findall(r"\d+$", p)[0]))
        ev_prev = []
        per = dict(fake_raw=[], fake_f=[], held=[], lag=[], follow=[])
        for pd in pds:
            b0 = CB.solve(ev_prev, "world") if len(ev_prev) >= 6 else np.zeros(2)
            f = (run_filter(pd, b0) if a.estimator == "kf" else run_filter_online(pd, b0) if a.estimator == "online"
                 else FG.run_smoother(pd, b0))
            evs = CB.events_of(pd)
            ev_prev += evs
            if f is None:
                continue
            tot["reacq"] += f["reacq"]
            tot["dur"] += f["dur"]
            t, raw, fl, E, b = f["t"], f["raw"], f["filt"], f["tip"], f["b"]
            n6 = 6
            for i in range(0, len(t) - n6, 2):
                j = i + n6
                if not (np.all(f["mode"][i:j + 1] == 0) and np.all(E[i:j + 1, 2] < 0.015) and np.all(f["age"][i:j + 1] < 0.15)):
                    continue
                gmin = min(CB.gap_and_normal((E[q, :2] + b[q]).astype(float), tuple(map(float, fl[q])))[0] for q in range(i, j + 1))
                mr = np.linalg.norm(raw[j, :2] - raw[i, :2])
                mf = np.linalg.norm(fl[j, :2] - fl[i, :2])
                if gmin >= 0.010:
                    per["fake_raw"].append(mr >= 0.001)
                    per["fake_f"].append(mf >= 0.001)
                elif mr >= 0.002 and gmin <= GATE_C:
                    per["lag"].append(np.linalg.norm(fl[j, :2] - raw[j, :2]))
                path = np.sum(np.linalg.norm(np.diff(raw[i:j + 1, :2], axis=0), axis=1))
                if mr >= 0.004 and mr >= 0.8 * path:           # strong, straight raw move = a real push
                    per["follow"].append(mf / mr)
                if a.predict and gmin < 0.010 and (j - i) == n6:
                    o_raw = [float(raw[i, 0]), float(raw[i, 1]), float(raw[i, 2])]
                    o_f = [float(fl[i, 0]), float(fl[i, 1]), float(fl[i, 2])]
                    s_ = json.load(open(os.path.join(pd, "summary.json")))
                    oth = np.array(s_.get("others") or [[9, 9, 0]], float)
                    nb = oth[np.argmin(np.linalg.norm(oth[:, :2] - raw[i, :2], axis=1))]
                    if np.linalg.norm(nb[:2] - raw[i, :2]) < 0.004:
                        nb = np.array([9.0, 9.0, 0.0])
                    tipw = E[i:j + 1].astype(float)
                    tipc = tipw.copy()
                    tipc[:, :2] += b[i]
                    pr = RR.predict(fac, geo, pp, o_raw, tipw, nb, np.zeros(RR.NTH))
                    pc = RR.predict(fac, geo, pp, o_f, tipc, nb, np.zeros(RR.NTH))
                    real = raw[j, :2] - raw[i, :2]
                    # corrected prediction: filtered start + predicted motion, scored against the raw end pose
                    end_c = np.array(o_f[:2]) + pc[:2]
                    tot["e_raw"].append(np.linalg.norm(np.array(pr[:2]) - real) ** 2)
                    tot["e_cor"].append(np.linalg.norm(end_c - raw[j, :2]) ** 2)
                    tot["mv"].append(np.linalg.norm(real))
                    tot["pm_raw"].append(np.linalg.norm(pr[:2]))
                    tot["pm_cor"].append(np.linalg.norm(end_c - raw[i, :2]))
            for e in evs:
                q = int(np.argmin(np.abs(t - e["t"])))
                per["held"].append(not f["contact"][q])
        for k in per:
            tot[k] += per[k]
        print(f"{os.path.basename(r):16s} fake motion (tip >= 10 mm) raw {100 * np.mean(per['fake_raw']):4.1f} % -> "
              f"filtered {100 * np.mean(per['fake_f']):4.1f} % (n {len(per['fake_raw'])}); push events held back "
              f"{100 * np.mean(per['held']) if per['held'] else float('nan'):4.1f} % (n {len(per['held'])}); "
              f"lag p50 {1e3 * np.median(per['lag']) if per['lag'] else float('nan'):.1f} mm", flush=True)
    print(f"ALL: fake motion raw {100 * np.mean(tot['fake_raw']):.1f} % -> filtered {100 * np.mean(tot['fake_f']):.1f} %; "
          f"push events held back {100 * np.mean(tot['held']):.1f} % (n {len(tot['held'])}); lag p50 "
          f"{1e3 * np.median(tot['lag']):.1f} / p90 {1e3 * np.percentile(tot['lag'], 90):.1f} mm (n {len(tot['lag'])}); "
          f"re-acquisitions {tot['reacq']} in {tot['dur'] / 60:.0f} min; strong straight raw moves (>= 4 mm / 0.3 s) followed: "
          f"filtered / raw travel p50 {np.median(tot['follow']):.2f}, < 0.5 in {100 * np.mean(np.array(tot['follow']) < 0.5):.0f} % (n {len(tot['follow'])})")
    if a.predict and tot["e_raw"]:
        er, ec = np.array(tot["e_raw"]) * 1e6, np.array(tot["e_cor"]) * 1e6
        mv, pr, pc = np.array(tot["mv"]) * 1e3, np.array(tot["pm_raw"]) * 1e3, np.array(tot["pm_cor"]) * 1e3
        for lab, e_, pm in (("raw tip + raw pose", er, pr), ("corrected tip + filtered pose", ec, pc)):
            tp = np.sum((pm >= 2) & (mv >= 2))
            print(f"  prediction, {lab:30s}: MSE {e_.mean():.1f} mm^2 (n {len(e_)}), recall {tp / max(np.sum(mv >= 2), 1):.2f}, "
                  f"precision {tp / max(np.sum(pm >= 2), 1):.2f}")
    if a.out:
        json.dump({k: (v if not isinstance(v, list) else [float(x) for x in v]) for k, v in tot.items()}, open(a.out, "w"))


if __name__ == "__main__":
    main()
