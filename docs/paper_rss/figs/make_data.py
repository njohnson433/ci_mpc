#!/usr/bin/env python3
"""Data files for the native (pgfplots / TikZ) figures of the RSS extended abstract.

    ~/ci_mpc_viz_venv/bin/python docs/paper_rss/figs/make_data.py

Inputs (all in figs/): toy_onestep.json (web/pusher_box_qp/core.js one-step solves), robot_plans.npz (17,778 baseline
plans: planned, actual, gap [mm]), teaser_snap.json (one logged plan, pinpush_1216 push 5, t = 41.3 s).
Outputs (figs/data/): slip_law.dat, slip_num.dat, closedloop.dat, robot_density.png, snap.tex.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data")
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "scripts", "derivations"))
import pusher_box_closed_loop as CL  # noqa: E402

# --- slip law (Eq. 6) and the numerical one-step solution
d = json.load(open(os.path.join(HERE, "toy_onestep.json")))["a"]
bt = np.array(d["bt"])
Q, dt, qref, mu = 10.0, 0.01, 0.1, 0.5
cf = 1e3 * Q * dt * qref / (Q * (1 + dt ** 2) + 2 * mu ** 2 * bt)
np.savetxt(os.path.join(OUT, "slip_law.dat"), np.c_[bt, cf], header="bt v", comments="")
np.savetxt(os.path.join(OUT, "slip_num.dat"), np.c_[bt[::6], 1e3 * np.array(d["pen"])[::6]], header="bt v", comments="")

# --- closed loop, 10 MPC steps: planner's belief (plan as plant) vs the exact-contact plant
cols = [np.arange(11)]
for kw in [{}, dict(Q=1e4, Qv=0.1, Qvp=0.1, at=10, QxN=1e6)]:
    for plant in ["plan", "contact"]:
        log, _ = CL.run(10, 10, plant, **kw)
        cols.append(np.r_[0.0, [1e3 * r["q"] for r in log]])
np.savetxt(os.path.join(OUT, "closedloop.dat"), np.c_[tuple(cols)], header="k pd rd pt rt", comments="", fmt="%.5g")

# --- robot: density of (planned, actual) travel as an image for \addplot graphics (axes are drawn by pgfplots)
X = np.load(os.path.join(HERE, "robot_plans.npz"))["X"]
lo, hi, nb = -5.0, 25.0, 60
H, _, _ = np.histogram2d(X[:, 1], X[:, 0], bins=nb, range=[[lo, hi], [lo, hi]])     # rows = actual (y), cols = planned (x)
cm = LinearSegmentedColormap.from_list("b", ["#bcd6f7", "#5c9be8", "#1f5fb8", "#0b2f66", "#051a3d"])
rgba = cm(LogNorm(vmin=1, vmax=H.max())(np.maximum(H, 1)))
rgba[H < 1] = (1, 1, 1, 1)
rgba = np.kron(rgba, np.ones((10, 10, 1)))                     # 600 x 600 px, sharp cells
plt.imsave(os.path.join(OUT, "robot_density.png"), rgba, origin="lower")
print(f"plans {len(X)}, phantom {((X[:, 0] > 2) & (X[:, 1] < 1)).mean():.3f}, max bin {int(H.max())}")

# --- teaser snapshot as TikZ (mm, centred on the part)
s = json.load(open(os.path.join(HERE, "teaser_snap.json")))
c = 1e3 * np.array(s["c"])
P = lambda pts: " -- ".join(f"({x:.2f},{y:.2f})" for x, y in (1e3 * np.array(pts) - c))  # noqa: E731
L = []
for poly in s["now"]:
    L.append(f"\\fill[black!14] {P(poly[:-1])} -- cycle; \\draw[black!55,line width=0.4pt] {P(poly[:-1])} -- cycle;")
for poly in s["act"]:
    L.append(f"\\draw[black,line width=0.5pt,densely dashed] {P(poly[:-1])} -- cycle;")
for poly in s["plan"]:
    L.append(f"\\draw[cplan,line width=0.9pt] {P(poly[:-1])} -- cycle;")
t0, r = 1e3 * np.array(s["tip0"]) - c, 1e3 * s["tip_r"]
L.append(f"\\fill[creal] ({t0[0]:.2f},{t0[1]:.2f}) circle ({r:.2f});")
L.append(f"\\draw[cpath,line width=0.8pt] {P(s['ee'])};")
e1 = 1e3 * np.array(s["ee"][-1]) - c
L.append(f"\\draw[cpath,line width=0.6pt] ({e1[0]:.2f},{e1[1]:.2f}) circle ({r:.2f});")
u = np.array(s["u"])
L.append(f"\\draw[->,cgoal,line width=0.9pt] (0,0) -- ({14 * u[0]:.2f},{14 * u[1]:.2f});")
L.append(f"\\coordinate (tip) at ({t0[0]:.2f},{t0[1]:.2f}); \\coordinate (goalend) at ({14 * u[0]:.2f},{14 * u[1]:.2f});")
open(os.path.join(OUT, "snap.tex"), "w").write("\n".join(L) + "\n")
print(f"snapshot: planned {s['planned']:+.1f} mm, actual {s['actual']:+.1f} mm")
