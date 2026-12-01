#!/usr/bin/env python3
"""Minimal pusher-box model figure of the RSS extended abstract.

    figs/toy_onestep.json, figs/toy_shares.json: one-step solves from web/pusher_box_qp/core.js (node one-liners in
        PROGRESS 2026-12-01)
    ~/ci_mpc_viz_venv/bin/python docs/paper_rss/figs/fig_toy.py       -> figs/fig_toy.pdf

(a) planned box speed vs the slip weight beta_t (= G_eta / s^2): closed form + numerical; a larger scale s moves left.
(b) who supplies the net forward force on the box: relaxed plan vs exact contact (shares of m v / dt).
(c) closed loop, 10 MPC steps on the exact-contact plant: position the planner believes vs the real one.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "scripts", "derivations"))
import pusher_box_closed_loop as CL  # noqa: E402

BLUE, ORANGE, GREY, INK = "#1f6fd0", "#e8642c", "#7a7f88", "#222222"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "lines.linewidth": 1.5, "legend.frameon": False, "legend.fontsize": 7,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42})

d = json.load(open(os.path.join(HERE, "toy_onestep.json")))
sh = json.load(open(os.path.join(HERE, "toy_shares.json")))
fig, ax = plt.subplots(1, 3, figsize=(7.1, 1.9), gridspec_kw={"wspace": 0.45, "width_ratios": [1.15, 0.85, 1.0]})

# (a) slip weight
a = d["a"]
bt = np.array(a["bt"])
Q, dt, qref, mu = 10.0, 0.01, 0.1, 0.5
cf = Q * dt * qref / (Q * (1 + dt ** 2) + 2 * mu ** 2 * bt)
ax[0].loglog(bt, 1e3 * cf, color=BLUE, label="relaxed plan, Eq. (6)")
ax[0].loglog(bt[::5], 1e3 * np.array(a["pen"])[::5], "o", ms=2.8, color=BLUE, mfc="white", mew=0.8, label="numerical")
ax[0].set_ylim(2e-4, 4)
ax[0].set_xlim(1e-3, 3e5)
ax[0].set_xlabel(r"slip weight $\beta_t = G_\eta/s^2$")
ax[0].set_ylabel("planned box speed [mm/s]")
ax[0].text(1.6e-3, 1.45, "glide", color=GREY, fontsize=7.5)
ax[0].text(4e3, 0.11, "stick", color=GREY, fontsize=7.5)
ax[0].annotate("", xy=(2e-2, 6e-3), xytext=(4e1, 6e-3), arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))
ax[0].text(1e0, 8.5e-3, r"larger scale $s$", ha="center", fontsize=7, color=INK)
ax[0].text(1e0, 2.6e-3, r"($s\times 44 \Rightarrow \beta_t/1950$)", ha="center", fontsize=6.5, color=GREY)
ax[0].legend(loc="lower left", bbox_to_anchor=(-0.02, -0.03), handlelength=1.6)
ax[0].set_title("(a) slip is a viscous penalty", fontsize=8, loc="left")

# (b) who supplies the net forward force on the box
groups = [("relaxed\nplan", sh["relaxed_default"]), ("exact\ncontact", sh["exact_Q2e6"])]
x = np.arange(2)
ps = [g[1]["ps"] for g in groups]
fs = [g[1]["fs"] for g in groups]
ax[1].bar(x - 0.19, ps, 0.36, color=BLUE, label="pusher")
ax[1].bar(x + 0.19, fs, 0.36, color=ORANGE, label="table friction")
ax[1].axhline(0, color=INK, lw=0.6)
for xi, v in zip(x - 0.19, ps):
    ax[1].text(xi, v + 6, f"{v:+.0f}", ha="center", fontsize=7)
for xi, v in zip(x + 0.19, fs):
    ax[1].text(xi, v + 6 if v > 0 else v - 20, f"{v:+.0f}", ha="center", fontsize=7)
ax[1].set_xticks(x, [g[0] for g in groups])
ax[1].set_ylim(-95, 215)
ax[1].set_ylabel("share of net force on box [%]")
ax[1].legend(loc="upper left", handlelength=1.0, borderaxespad=0.1)
ax[1].set_title("(b) what moves the box", fontsize=8, loc="left")

# (c) closed loop
k = np.arange(11)
tuned = dict(Q=1e4, Qv=0.1, Qvp=0.1, at=10, QxN=1e6)
for kw, ls in [({}, "-"), (tuned, "--")]:
    real, _ = CL.run(10, 10, "contact", **kw)
    plan, _ = CL.run(10, 10, "plan", **kw)
    ax[2].plot(k, [0] + [1e3 * r["q"] for r in plan], color=BLUE, ls=ls)
    ax[2].plot(k, [0] + [1e3 * r["q"] for r in real], color=ORANGE, ls=ls)
ax[2].set_xlim(0, 10)
ax[2].set_ylim(-1.5, 50)
ax[2].text(5.2, 35, "planner's belief", color=BLUE, fontsize=7, ha="right")
ax[2].text(9.9, 16.5, "real plant", color=ORANGE, fontsize=7, ha="right")
ax[2].text(9.9, 2.2, "default weights: real box never moves", color=GREY, fontsize=6.5, ha="right")
ax[2].plot([], [], color=GREY, ls="--", label="tuned weights")
ax[2].plot([], [], color=GREY, ls="-", label="default weights")
ax[2].legend(loc="upper left", handlelength=1.8, borderaxespad=0.1)
ax[2].set_xlabel("closed-loop step")
ax[2].set_ylabel("box position [mm]")
ax[2].set_title("(c) closed loop, 10 MPC steps", fontsize=8, loc="left")

fig.savefig(os.path.join(HERE, "fig_toy.pdf"), bbox_inches="tight", pad_inches=0.02)
print("wrote fig_toy.pdf")
