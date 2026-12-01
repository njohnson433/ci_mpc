#!/usr/bin/env python3
"""Fig. 1 (teaser): hardware photo + one logged plan vs what happened.

    figs/teaser_photo.png: crop (panel b) of docs/thesis_outline/figures/pinpush_1549.png (wrist-side view of a push).
    figs/teaser_snap.json: plan at t = 41.3 s of pinpush_1216 push 5 (scripts/real/plan_vs_actual.py load / at /
        pin_outline): planned +4.3 mm, actual -0.2 mm toward the goal over the 0.9 s horizon.
    ~/ci_mpc_viz_venv/bin/python docs/paper_rss/figs/fig_teaser.py -> figs/fig_teaser.pdf
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, GREEN, GREY, PINK = "#1f6fd0", "#e8642c", "#12976f", "#7a7f88", "#d9619a"
plt.rcParams.update({"font.size": 7, "font.family": "serif", "pdf.fonttype": 42})
d = json.load(open(os.path.join(HERE, "teaser_snap.json")))
mm = lambda v: 1e3 * np.asarray(v)  # noqa: E731

fig, ax = plt.subplots(1, 2, figsize=(3.45, 1.62), gridspec_kw={"wspace": 0.04, "width_ratios": [1.0, 1.04]})
ax[0].imshow(plt.imread(os.path.join(HERE, "teaser_photo.png")))
ax[0].axis("off")
ax[0].text(0.03, 0.95, "(a)", transform=ax[0].transAxes, va="top", fontsize=8, bbox=dict(fc="white", ec="none", pad=1.2))

a = ax[1]
for poly in d["now"]:
    a.add_patch(Polygon(mm(poly), closed=True, fc="#d5d6da", ec=GREY, lw=0.8))
for poly in d["plan"]:
    a.add_patch(Polygon(mm(poly), closed=True, fill=False, ec=BLUE, lw=1.4))
for poly in d["act"]:
    a.add_patch(Polygon(mm(poly), closed=True, fill=False, ec="black", lw=0.9, ls=(0, (3, 2))))
a.add_patch(Circle(mm(d["tip0"]), 1e3 * d["tip_r"], fc=ORANGE, ec="none"))
ee = mm(d["ee"])
a.plot(ee[:, 0], ee[:, 1], color=PINK, lw=1.2)
a.add_patch(Circle(ee[-1], 1e3 * d["tip_r"], fill=False, ec=PINK, lw=1.0))
c, u = mm(d["c"]), np.asarray(d["u"])
a.annotate("", xy=c + 15 * u, xytext=c, arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.3))
a.text(*(c + 15 * u + [-4.5, -5.5]), "goal", color=GREEN, fontsize=6.5, ha="center")
a.set_xlim(c[0] - 23, c[0] + 27)
a.set_ylim(c[1] - 24, c[1] + 22)
a.set_aspect("equal")
a.set_xticks([])
a.set_yticks([])
for s in a.spines.values():
    s.set_color(GREY)
    s.set_linewidth(0.5)
a.plot([c[0] + 14, c[0] + 24], [c[1] - 21, c[1] - 21], color="black", lw=1.2)
a.text(c[0] + 19, c[1] - 19.7, "10 mm", ha="center", fontsize=6)
a.text(0.03, 0.95, "(b)", transform=a.transAxes, va="top", fontsize=8)
x0 = c[0] - 22
a.text(x0, c[1] - 17.2, f"planned: {d['planned']:+.1f} mm", color=BLUE, fontsize=6.5)
a.text(x0, c[1] - 21.3, f"actual: {d['actual']:+.1f} mm", color="black", fontsize=6.5)
a.text(mm(d["tip0"])[0] + 4.2, mm(d["tip0"])[1] + 2.0, "pusher", color=ORANGE, fontsize=6.5)
fig.savefig(os.path.join(HERE, "fig_teaser.pdf"), bbox_inches="tight", pad_inches=0.01, dpi=300)
print("wrote fig_teaser.pdf")
