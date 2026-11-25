"""Deep dive (2026-11-25): test the premise of the cost-to-go score on Isaac GROUND TRUTH contacts.

Input: c3plus_batch runs with PUSH_CONTACT_LOG (config PDGlsRCsideCL): <run>/contacts.jsonl (every physics step: the pushed
pin's contacts with the pusher rod / clutter, point, normal and impulse acting ON the pin) and <run>/poses.jsonl (pin pose
at every poll, sim time).

Premise P: while the rod pushes the pin, the pin's material point at the contact moves along the contact normal (so the
pushed pin goes where the contact normal points; C3's model assumes this).
Tests:
  1. angle(contact-point velocity, contact normal) and angle(pin origin velocity, contact normal), and the yaw rate,
     over windows of sustained rod contact (impulse above the noise floor)
  2. contact angle to the goal (true normal vs goal - pin): which contacts move the pin toward the goal

  python3 scripts/sim/multi_pin/contact_gt_check.py RUN_DIR [RUN_DIR ...]
"""
import json
import re
import sys

import numpy as np


def qyaw(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def ang(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12), -1, 1))))


def load(run):
    C = [json.loads(l) for l in open(run + "/contacts.jsonl")]
    P = [json.loads(l) for l in open(run + "/poses.jsonl")]
    tp = np.array([p["t"] for p in P])
    pos = np.array([p["obj"][:2] for p in P])
    yaw = np.unwrap(np.array([qyaw(p["quat_wxyz"]) for p in P]))
    goals = [tuple(map(float, m)) for m in re.findall(r"push pin \d+ to \(([-0-9.]+), ([-0-9.]+), ([-0-9.]+) deg\)",
                                                       open(run + "/run.log").read())]
    return C, tp, pos, yaw, goals


def main():
    A_cp, A_o, A_goal, W, n_imp = [], [], [], [], 0
    for run in sys.argv[1:]:
        C, tp, pos, yaw, goals = load(run)
        # rod contact per physics step: impulse-weighted point / normal
        tc, pc, nc, ic = [], [], [], []
        for c in C:
            rod = [p for r in c["c"] if r["other"] == "rod" or "fr3_hand" in r["other"] for p in r["pts"]]
            if not rod:
                continue
            R = np.array(rod)
            imp = np.linalg.norm(R[:, 6:9], axis=1)
            if imp.sum() <= 0:
                continue
            w = imp / imp.sum()
            tc.append(c["t"]); pc.append((R[:, 0:2] * w[:, None]).sum(0)); nc.append((R[:, 3:5] * w[:, None]).sum(0))
            ic.append(imp.sum())
        if not tc:
            print(run, "no rod contacts"); continue
        tc, pc, nc, ic = np.array(tc), np.array(pc), np.array(nc), np.array(ic)
        floor = np.percentile(ic, 50) * 0.2
        n_imp += len(tc)
        # windows: pose samples k, k+1 (30 Hz) with rod contact in every physics step between them
        for k in range(len(tp) - 1):
            m = (tc >= tp[k]) & (tc < tp[k + 1])
            if m.sum() < 2 or (ic[m] < floor).any():
                continue
            dt = tp[k + 1] - tp[k]
            if dt <= 0:
                continue
            n = nc[m].mean(0)
            q = pc[m].mean(0)
            # material point: rigid motion of the pin between the two poses
            r = q - pos[k]
            c0, s0 = np.cos(yaw[k]), np.sin(yaw[k])
            loc = np.array([c0 * r[0] + s0 * r[1], -s0 * r[0] + c0 * r[1]])
            c1, s1 = np.cos(yaw[k + 1]), np.sin(yaw[k + 1])
            q1 = pos[k + 1] + np.array([c1 * loc[0] - s1 * loc[1], s1 * loc[0] + c1 * loc[1]])
            vcp, vo = (q1 - q) / dt, (pos[k + 1] - pos[k]) / dt
            if np.linalg.norm(vcp) < 1e-3:          # < 1 mm/s: no motion to compare
                continue
            A_cp.append(ang(vcp, n))
            if np.linalg.norm(vo) > 1e-3:
                A_o.append(ang(vo, n))
            W.append(abs(np.degrees(yaw[k + 1] - yaw[k])) / dt)
            # goal of the current push: nearest logged goal ahead of the pin is unknown here -> use the closest goal
            if goals:
                g = min(goals, key=lambda g_: np.hypot(g_[0] - pos[k][0], g_[1] - pos[k][1]))
                A_goal.append((ang(n, np.array(g[:2]) - pos[k]), ang(vo, np.array(g[:2]) - pos[k]) if np.linalg.norm(vo) > 1e-3 else np.nan))
    A_cp, A_o, W = np.array(A_cp), np.array(A_o), np.array(W)
    print(f"rod-contact physics steps {n_imp}; moving windows with sustained contact {len(A_cp)}")
    for name, v in (("contact-point velocity vs normal", A_cp), ("pin origin velocity vs normal", A_o)):
        print(f"  {name:34s}: median {np.median(v):5.1f} deg, p75 {np.percentile(v, 75):5.1f}, p90 {np.percentile(v, 90):5.1f},"
              f" > 90 deg {100 * np.mean(v > 90):4.1f} % (n {len(v)})")
    print(f"  yaw rate while pushed: median {np.median(W):.1f} deg/s, p90 {np.percentile(W, 90):.1f}")
    if A_goal:
        G = np.array(A_goal)
        for lo, hi in ((0, 30), (30, 60), (60, 90), (90, 180)):
            m = (G[:, 0] >= lo) & (G[:, 0] < hi)
            if m.sum():
                print(f"  contact normal {lo:3d}-{hi:3d} deg off the goal: n {m.sum():5d}, pin motion vs goal median "
                      f"{np.nanmedian(G[m, 1]):5.1f} deg")


if __name__ == "__main__":
    main()
