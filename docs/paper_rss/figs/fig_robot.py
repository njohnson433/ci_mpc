#!/usr/bin/env python3
"""Fig. 3 of the RSS extended abstract: the baseline C3+ planner on the real robot.

    figs/robot_plans.npz: (planned, actual, gap) [mm] of every logged C3 plan of the baseline runs
        (~/ci_mpc_runs/real/mpc_free/pinpush_0853 .. 1749, through 2026-11-24; 17,778 plans, 152 pushes, 40 runs;
        collected with scripts/real/plan_vs_actual.py as in scripts/real/propulsion_figure.py)
    ~/ci_mpc_viz_venv/bin/python docs/paper_rss/figs/fig_robot.py  -> figs/fig_robot.pdf

Left: planned vs actual object travel per plan. Right: planned travel vs the exact rollout of the plan's inputs for
3 / 8 / 16 / 32 ADMM rounds (scripts/sim/multi_pin/propulsion_proof.py, 51 replayed robot states, medians, p10-p90).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, GREY = "#1f6fd0", "#e8642c", "#7a7f88"
plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "legend.frameon": False, "legend.fontsize": 6.5, "pdf.fonttype": 42})

X = np.load(os.path.join(HERE, "robot_plans.npz"))["X"]
pp, ap = X[:, 0], X[:, 1]
fig, ax = plt.subplots(1, 2, figsize=(3.45, 1.75), gridspec_kw={"wspace": 0.5, "width_ratios": [1.15, 1]})

cm = LinearSegmentedColormap.from_list("b", ["#d6e6fb", "#6da7ec", "#256abf", "#0d366b"])
m = (pp > -5) & (pp < 25) & (ap > -5) & (ap < 25)
ax[0].hexbin(pp[m], ap[m], gridsize=38, extent=(-5, 25, -5, 25), bins="log", cmap=cm, mincnt=1, linewidths=0.1)
ax[0].plot([-5, 25], [-5, 25], color=GREY, lw=0.8, ls="--")
ax[0].text(15.5, 18.5, "plan = real", rotation=45, color=GREY, fontsize=6, ha="center")
ax[0].set_xlim(-5, 25)
ax[0].set_ylim(-5, 25)
ax[0].set_aspect("equal")
ax[0].set_xlabel("planned travel [mm]")
ax[0].set_ylabel("actual travel [mm]")
ph = ((pp > 2) & (ap < 1)).mean()
ax[0].set_title(f"{len(X):,} plans, {ph:.0%} phantom", fontsize=7.5, loc="left")

rounds = [3, 8, 16, 32]
plan, p10, p90 = [23.3, 5.47, 0.0903, 1.47e-05], [14.1, 3.14, 0.0, 0.0], [52.7, 12.6, 0.193, 3.6e-05]
x = np.arange(4)
ax[1].bar(x, plan, 0.6, color=BLUE, label="plan")
ax[1].errorbar(x, plan, yerr=[np.array(plan) - p10, np.array(p90) - plan], fmt="none", ecolor="#0d366b", lw=0.7, capsize=1.5)
ax[1].plot(x, [0, 0, 0, 0], "o", ms=3.2, color=ORANGE, label="exact rollout", zorder=3, clip_on=False)
ax[1].set_xticks(x, [str(r) for r in rounds])
ax[1].set_xlabel("ADMM rounds")
ax[1].set_ylabel("object travel [mm]")
ax[1].set_ylim(0, 56)
ax[1].text(0.9, 30, "glide", color=GREY, fontsize=6.5)
ax[1].text(2.05, 6, "stick", color=GREY, fontsize=6.5)
ax[1].legend(loc="upper right", handlelength=1.2)
ax[1].set_title("51 replayed states", fontsize=7.5, loc="left")

fig.savefig(os.path.join(HERE, "fig_robot.pdf"), bbox_inches="tight", pad_inches=0.02)
print("wrote fig_robot.pdf")
