#!/usr/bin/env python3
"""Why pins go sideways (2026-12-01): over C3 samples where the tracked pin really moves (> 3 mm/s) with the tip within
2 mm of it, compare the pin's motion direction with (a) the goal direction, (b) the tip's motion direction, (c) the contact
normal (tip -> nearest pin surface point), and where along the pin axis the contact is (0 = centre, +-1 = ends).
  push_direction.py RUN_DIR [RUN_DIR ...]"""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "ci_mpc_planner"))
from ci_mpc_planner import declutter as DC  # noqa: E402
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stall_report.py")).read().split("def side_gap")[0].split("from ci_mpc_planner import declutter as DC")[1])
rows = []
for run in sys.argv[1:]:
    for p in sorted(glob.glob(os.path.join(run, "push_*"))):
        if not os.path.exists(f"{p}/traj.npz") or not os.path.exists(f"{p}/summary.json"): continue
        S = json.load(open(f"{p}/summary.json")); T = np.load(f"{p}/traj.npz")
        g = np.array((S.get("declutter") or {}).get("target", [np.nan, np.nan])[:2])
        t, o, e, y, m = T["t"], T["obj"], T["ee"], T["yaw"], T["mode"]
        dt = np.median(np.diff(t)); w = 4
        for i in range(w, len(t) - w):
            if m[i] != 0 or e[i, 2] > 0.012: continue
            vo = (o[i + w, :2] - o[i - w, :2]) / (2 * w * dt); ve = (e[i + w, :2] - e[i - w, :2]) / (2 * w * dt)
            if np.linalg.norm(vo) < 0.003: continue
            pose = (o[i, 0], o[i, 1], y[i]); gp, q = gq(e[i], pose)
            if gp - 0.00304 > 0.002: continue
            n = q - e[i, :2]; n /= max(np.linalg.norm(n), 1e-9)             # contact normal, tip -> pin
            u = g - o[i, :2]; u /= max(np.linalg.norm(u), 1e-9)
            ax = np.array([np.cos(y[i]), np.sin(y[i])]); s_ax = float((q - o[i, :2]) @ ax) / 0.0195
            cs = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))  # noqa: E731
            rows.append((cs(vo, u), cs(vo, ve), cs(vo, n), cs(ve, n), s_ax, cs(n, u)))
R = np.array(rows)
print(f"{len(R)} samples (pin moving > 3 mm/s, tip within 2 mm, C3)")
print(f"  pin motion vs GOAL direction: cos p50 {np.median(R[:, 0]):+.2f} (sideways or worse < 0.5: {100 * (R[:, 0] < 0.5).mean():.0f}%)")
print(f"  pin motion vs TIP motion:     cos p50 {np.median(R[:, 1]):+.2f}")
print(f"  pin motion vs CONTACT NORMAL: cos p50 {np.median(R[:, 2]):+.2f}")
print(f"  tip motion vs contact normal: cos p50 {np.median(R[:, 3]):+.2f} (outside the mu 0.2 cone, cos < 0.98: {100 * (R[:, 3] < 0.98).mean():.0f}%)")
print(f"  contact normal vs goal:       cos p50 {np.median(R[:, 5]):+.2f}")
print(f"  contact position along the pin axis (0 centre, +-1 ends): |s| p50 {np.median(np.abs(R[:, 4])):.2f}, at an end |s| > 0.6: {100 * (np.abs(R[:, 4]) > 0.6).mean():.0f}%")
for lo, hi in ((-1.01, 0.5), (0.5, 0.9), (0.9, 1.01)):
    mk = (R[:, 5] >= lo) & (R[:, 5] < hi)
    if mk.sum(): print(f"  contact normal vs goal cos in [{lo:+.1f},{hi:+.1f}): n {mk.sum()}, pin-goal cos p50 {np.median(R[mk, 0]):+.2f}, pin-normal cos p50 {np.median(R[mk, 2]):+.2f}")
