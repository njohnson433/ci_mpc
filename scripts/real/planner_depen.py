#!/usr/bin/env python3
"""(src-88 2026-12-03) No-penetration interface between perception and the C3+ planner (for --planner-depen on).

Finding (PROGRESS 2026-12-03 "model-error track step 2", clean set of real robot windows): when the measured tip STARTS
inside the pin outline (tool calibration / tracker error of a few mm), the planner's LCS resolves the penetration as a
violent ejection (-3 ... -9 mm -> ~16 mm predicted pin motion, a real still pin does not move). Moving the tip out to the
outline at the rollout start cut the false motion on still windows 3.02 -> 0.60 mm^2 with the push error unchanged
(35.7 -> 35.4), no parameters.

Online version: depenetrate(x) moves the PIN in the planner's input state out along the outline normal by the
penetration of the measured tip (tip low, i.e. at push height), so the LCS starts at contact instead of inside the pin.
Only the planner's copy changes: not the tracker / gated filter state, not the tip (the tip state is what the commanded
motion is relative to). A measured tip inside the pin is a perception error by construction (a rigid pin cannot be
penetrated); the pin is moved rather than the tip because the pin estimate is the less certain of the two.
Works with or without --gated-tracker (the filter de-penetrates against tip + b, the planner sees the raw tip: with
b != 0 it can still penetrate).

State layout = push_c3plus_real.state(): x[0:3] tip (table frame), x[3:7] pin quat (w, x, y, z), x[7:10] pin position.

    planner_depen.py --selftest
    planner_depen.py --replay RUN_DIR [...]     (how often / how far the logged planner inputs penetrated)
"""
import argparse
import glob
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
from ci_mpc_planner import declutter as DC  # noqa: E402


def gap_and_normal(tip_xy, pose, r_tip):
    tip = np.asarray(tip_xy, float)[:2]
    d = DC.point_outline_dist(tip, pose)
    h = 1e-5
    n = np.array([DC.point_outline_dist(tip + [h, 0], pose) - DC.point_outline_dist(tip - [h, 0], pose),
                  DC.point_outline_dist(tip + [0, h], pose) - DC.point_outline_dist(tip - [0, h], pose)])
    nn = np.linalg.norm(n)
    return d - r_tip, (n / nn if nn > 1e-12 else n)


def depen_pose(tip_xyz, pose, r_tip, z_low=0.015, margin=0.0, iters=3):
    """pose (x, y, yaw) -> (pose', shift_xy, gap_before). Shift so that gap(tip, pose') >= margin (tip low only)."""
    pose = np.array(pose, float)
    shift = np.zeros(2)
    g0 = float("nan")
    if tip_xyz[2] >= z_low:
        return pose, shift, g0
    for k in range(iters):             # the outline normal can change near corners: re-evaluate
        g, n = gap_and_normal(tip_xyz, tuple(pose), r_tip)
        if k == 0:
            g0 = g
        if g >= margin or not np.any(n):
            break
        dp = (g - margin) * n           # n points pin -> tip; g < margin: move the pin away from the tip
        pose[:2] += dp
        shift += dp
    return pose, shift, g0


def depenetrate(x, r_tip, z_low=0.015, margin=0.0):
    """planner state x (copy returned), shift_xy, gap before [m]."""
    x = np.array(x, float).copy()
    q = x[3:7]
    yaw = 2.0 * math.atan2(q[3], q[0])
    pose, shift, g0 = depen_pose(x[0:3], (x[7], x[8], yaw), r_tip, z_low, margin)
    x[7:9] = pose[:2]
    return x, shift, g0


def selftest():
    r = 0.00306
    yaw = 0.3
    q = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    ok = True
    for tip_local, z, expect in (((0.0, 0.004), 0.008, "moved"),      # tip 1 mm into the head side (+y face at 5 mm)
                                 ((0.0, -0.002), 0.008, "moved"),     # deep (tip centre inside the pin)
                                 ((0.0, 0.012), 0.008, "same"),       # 4 mm clear
                                 ((0.0, 0.004), 0.030, "same"),       # lifted tip: cannot touch
                                 ((0.017, 0.0), 0.008, "moved")):     # at the head end face (x half 10 mm + 6 mm centre)
        c, s = math.cos(yaw), math.sin(yaw)
        tip = np.array([0.5 + c * tip_local[0] - s * tip_local[1], 0.1 + s * tip_local[0] + c * tip_local[1], z])
        x = np.zeros(19)
        x[0:3], x[3:7], x[7:10] = tip, q, [0.5, 0.1, 0.005]
        xn, sh, g0 = depenetrate(x, r)
        g1, _ = gap_and_normal(tip, (xn[7], xn[8], yaw), r)
        moved = np.linalg.norm(sh) > 1e-9
        good = (moved == (expect == "moved")) and (not moved or abs(g1) < 1e-6) and np.allclose(xn[[0, 1, 2, 3, 4, 5, 6, 9]], x[[0, 1, 2, 3, 4, 5, 6, 9]])
        ok &= good
        print(f"  tip local {tip_local} z {z:.3f}: gap before {1e3 * g0:+.2f} mm -> after {1e3 * g1:+.2f} mm, shift "
              f"{1e3 * np.linalg.norm(sh):.2f} mm ({'ok' if good else 'FAIL'})")
    print("selftest", "PASSED" if ok else "FAILED")
    return ok


def replay(runs):
    """Logged planner inputs (traj.npz: tip ee, pin obj / yaw, C3 mode): share of C3 samples (tip low, fresh track)
    where the tip penetrates, and the shift depenetrate() would apply."""
    for r in runs:
        g_all = []
        for pd in sorted(p for p in glob.glob(os.path.join(r, "push_*")) if re.search(r"push_\d+$", p)
                         and os.path.exists(os.path.join(p, "traj.npz"))):
            z = np.load(os.path.join(pd, "traj.npz"), allow_pickle=True)
            if z["obj"].ndim < 2:
                continue
            E, O, Y, M, A = z["ee"].astype(float), z["obj"], np.unwrap(z["yaw"]), z["mode"], z["track_age"]
            for i in range(len(E)):
                if M[i] != 0 or E[i, 2] >= 0.015 or A[i] >= 0.15:
                    continue
                _, sh, g0 = depen_pose(E[i], (O[i, 0], O[i, 1], Y[i]), 0.00306)
                g_all.append(g0)
        g = np.array(g_all) * 1e3
        if not len(g):
            continue
        pen = g < 0
        print(f"{os.path.basename(r):16s} {len(g):5d} C3 samples: tip inside the pin {100 * pen.mean():4.1f} %, shift p50 / p90 / max "
              f"{np.median(-g[pen]) if pen.any() else 0:.1f} / {np.percentile(-g[pen], 90) if pen.any() else 0:.1f} / "
              f"{-g.min() if pen.any() else 0:.1f} mm; > 3 mm in {100 * np.mean(g < -3):.1f} %")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--replay", nargs="*")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.replay:
        replay(a.replay)
