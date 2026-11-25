#!/usr/bin/env python3
"""Phase 2 prototype (docs/PLAN_principled_2026-11-26.md): physics-consistent pin tracker, replayed on logged pushes.

Raw track (the robot's): per-frame fusion of the wrist cameras' pin poses (pin_tracks.jsonl "xy"/"yaw", per camera "per").
Filter (EKF on the pin pose x, y, yaw, one update per camera measurement):
  process   quasi-static pin: random walk with small noise when the tip is NOT touching it; large noise only while the
            measured tip is within CONTACT_D of the pin outline (a pin moves only when pushed)
  measure   each camera's pose separately, noise from the identified perception model (0.3): larger within 10 mm of the
            tip (occlusion), yaw much worse with one camera
  gating    Mahalanobis distance of each camera measurement against the prediction (chi2, 3 dof): an inconsistent camera is
            rejected instead of averaged; RESET after RESET_N consecutive all-rejected frames (no permanent lock-out)
  contact   non-penetration: the estimated footprint is projected out of the measured tip disc (kinematic tip, sub-mm)
Metrics, raw vs filtered, all logged pushes: jumps (> 5 mm in 0.1 s while the tip is > 40 mm away = not pushed),
contact-phase step noise (RMS of frame-to-frame steps within 10 mm of the tip while the pin is static by the filter),
net displacement start -> end (real motion must be kept), and the 1848 push_1 event (replay 117.2-118.8 s).
    tracker_replay.py [--push pinpush_1848/push_1]
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import push_env as E  # noqa: E402
import robot_replay_calib as RC  # noqa: E402

R_TIP = 0.0031
CONTACT_D = 0.003          # tip within 3 mm of the outline = contact (perception error ~1-2 mm, 0.3)
Q_FREE = (0.0003, math.radians(0.3))     # per 50 ms: pin at rest
Q_CONTACT = (0.006, math.radians(15.0))  # per 50 ms: pushed pin (up to ~120 mm/s, fast spins)
GATE = 16.27               # chi2(3) 99.9 %
RESET_N = 6


def meas_sd(dist, n_cams):
    """per-camera measurement sd (pos m, yaw rad) from the 0.3 perception model."""
    near = dist < 0.010
    pos = 0.002 if near else 0.001
    yaw = math.radians(6.8 if n_cams == 1 else (4.0 if near else 2.0))
    return pos, yaw


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def run_filter(T, tw, tip, contact="hard", gate=GATE, reset_n=RESET_N, tip_sd=0.001):
    """contact: 'hard' = project out of the measured tip, 'soft' = one-sided measurement sd(tip, pose) >= R_TIP with the
    tip's own uncertainty tip_sd (tool / calibration ~1 mm), 'none' = no contact constraint. gate: chi2 threshold (inf = off)."""
    x = np.array([T[0]["xy"][0], T[0]["xy"][1], T[0]["yaw"]], float)
    P = np.diag([0.002 ** 2, 0.002 ** 2, math.radians(5) ** 2])
    out, rej_run, t_prev = [], 0, tw[0]
    n_rej = n_meas = n_reset = 0
    for k, r in enumerate(T):
        dt = max(tw[k] - t_prev, 1e-3)
        t_prev = tw[k]
        dist = E._rect_sd(tip[k], x)[0]
        qp, qy = Q_CONTACT if dist < CONTACT_D else Q_FREE
        s = dt / 0.05
        P = P + np.diag([qp ** 2 * s, qp ** 2 * s, qy ** 2 * s])
        meas = r.get("per") or [[r["xy"][0], r["xy"][1], r["yaw"]]]
        nc = len(meas)
        acc = 0
        for z in meas:
            n_meas += 1
            sp, sy = meas_sd(dist, nc)
            Rm = np.diag([sp ** 2, sp ** 2, sy ** 2])
            v = np.array([z[0] - x[0], z[1] - x[1], wrap(z[2] - x[2])])
            S = P + Rm
            if float(v @ np.linalg.solve(S, v)) > gate:
                n_rej += 1
                continue
            K = P @ np.linalg.inv(S)
            x = x + K @ v
            x[2] = wrap(x[2])
            P = (np.eye(3) - K) @ P
            acc += 1
        rej_run = 0 if acc else rej_run + 1
        if rej_run >= reset_n:                         # persistent disagreement with the prediction: re-acquire
            x = np.array([r["xy"][0], r["xy"][1], r["yaw"]], float)
            P = np.diag([0.002 ** 2, 0.002 ** 2, math.radians(5) ** 2])
            rej_run, n_reset = 0, n_reset + 1
        d_, nrm = E._rect_sd(tip[k], x)[:2]            # non-penetration with the measured tip
        if d_ < R_TIP and contact == "hard":
            x[:2] = x[:2] - np.asarray(nrm, float) * (R_TIP - d_)
        elif d_ < R_TIP and contact == "soft":
            # scalar measurement h(x) = sd(tip, pose) observed as R_TIP, noise = tip uncertainty; dh/d(pin xy) = -normal
            H = np.r_[-np.asarray(nrm, float), 0.0][None, :]
            S_ = float(H @ P @ H.T) + tip_sd ** 2
            K_ = (P @ H.T) / S_
            x = x + (K_ * (R_TIP - d_)).ravel()
            P = (np.eye(3) - K_ @ H) @ P
        out.append(x.copy())
    return np.array(out), dict(rej=n_rej / max(n_meas, 1), resets=n_reset)


def load(src):
    d = os.path.join(RC.RUNS, src)
    z = np.load(d + "/traj.npz", allow_pickle=True)
    st = next(json.loads(l)["data"] for l in open(d + "/dash.jsonl") if '"type": "state"' in l)
    T = [json.loads(l) for l in open(d + "/pin_tracks.jsonl") if l.strip()]
    tw = np.array([r["t"] for r in T]) - (st["wall"] - st["t"])
    tip = np.array([np.interp(tw, z["t"], z["ee"][:, k]) for k in range(2)]).T
    return T, tw, tip, st["wall"] - st["t"]


def metrics(X, tw, tip):
    j = np.searchsorted(tw, tw - 0.1)
    stp = np.linalg.norm(X[:, :2] - X[j, :2], axis=1)
    dist = np.array([E._rect_sd(tip[k], X[k])[0] for k in range(len(X))])
    jumps = int(np.sum((stp > 0.005) & (dist > 0.040)))
    near = dist < 0.010
    st1 = np.r_[0.0, np.linalg.norm(np.diff(X[:, :2], axis=0), axis=1)]
    pen = float(np.mean(dist[near] < R_TIP - 0.0005)) if near.any() else float("nan")
    return dict(jumps=jumps, near_step_rms_mm=float(np.sqrt(np.mean(st1[near] ** 2)) * 1e3) if near.any() else float("nan"),
                net_mm=float(np.linalg.norm(X[-1, :2] - X[0, :2]) * 1e3), overlap=pen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.expanduser("~/ci_mpc_runs/rl/real_push_dataset.jsonl"))
    ap.add_argument("--push", default="pinpush_1848/push_1")
    a = ap.parse_args()
    D = [json.loads(l) for l in open(a.data)]
    agg = {"raw": [], "filt": []}
    info = []
    for p in D:
        try:
            T, tw, tip, _ = load(p["src"])
        except (OSError, StopIteration, KeyError, ValueError):
            continue
        if len(T) < 10:
            continue
        raw = np.array([[r["xy"][0], r["xy"][1], r["yaw"]] for r in T])
        filt, inf = run_filter(T, tw, tip)
        agg["raw"].append(metrics(raw, tw, tip))
        agg["filt"].append(metrics(filt, tw, tip))
        info.append(inf)
    print(f"{len(info)} pushes replayed; camera measurements rejected by the gate {100 * np.mean([i['rej'] for i in info]):.1f} %, "
          f"resets {sum(i['resets'] for i in info)}")
    for k in ("raw", "filt"):
        M = agg[k]
        net_r = np.array([m["net_mm"] for m in agg["raw"]])
        net = np.array([m["net_mm"] for m in M])
        print(f"  {k:5s} jumps {sum(m['jumps'] for m in M):4d}  contact-phase step RMS {np.nanmedian([m['near_step_rms_mm'] for m in M]):.2f} mm "
              f"(median over pushes)  tip-in-pin overlap {100 * np.nanmean([m['overlap'] for m in M]):.0f} %  "
              f"net displacement / raw: median {np.median(net / np.maximum(net_r, 1e-3)):.2f}")
    # the 1848 event
    T, tw, tip, off = load(a.push)
    raw = np.array([[r["xy"][0], r["xy"][1], r["yaw"]] for r in T])
    filt, _ = run_filter(T, tw, tip)
    t0 = 1795628921.244                                   # 1848 replay clock (ZED video start)
    rt = tw + off - t0
    print(f"\n{a.push} (replay time), raw vs filtered: x, y [mm], yaw [deg]")
    for k in range(len(T)):
        if 117.0 < rt[k] < 118.8 and k % 3 == 0:
            print(f"  {rt[k]:7.2f}  raw ({raw[k,0]*1e3:6.1f},{raw[k,1]*1e3:6.1f}, {math.degrees(raw[k,2]):6.1f})  "
                  f"filt ({filt[k,0]*1e3:6.1f},{filt[k,1]*1e3:6.1f}, {math.degrees(filt[k,2]):6.1f})  "
                  f"tip-outline {E._rect_sd(tip[k], filt[k])[0]*1e3:5.1f} mm  cams {T[k].get('n_cams')}")


if __name__ == "__main__":
    main()
