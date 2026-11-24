#!/usr/bin/env python3
"""Figure: C3+ chooses phantom motion because it lowers its objective (2026-11-24). Input: phantom_choice.py --json.

Top row: planner's objective J(d) = goal cost + penalty, with the planned pin travel d forced (final QP, same ADMM
contact guess), for ADMM 3, ADMM 8 (robot) and the honest stack; the chosen plan is the minimum.
Bottom row: planned tip travel for each forced pin travel (a real push needs tip >= pin).

  PYTHONPATH=~/.local/ros_numpy1 python3 scripts/real/phantom_choice_figure.py IN.json [--out docs/figures/phantom_choice.png]
"""
import argparse
import json

import numpy as np

INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
BLUE, RED, GREEN, PINK = "#2a78d6", "#d03b3b", "#1baf7a", "#c8487a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("--out", default="docs/figures/phantom_choice.png")
    a = ap.parse_args()
    R = json.load(open(a.inp))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10.5, "text.color": INK, "axes.labelcolor": INK2})
    cols = [("3", "Current planner, ADMM 3"), ("8", "Current planner, ADMM 8 (robot setting)"), ("honest", "Honest planner")]
    fig, axs = plt.subplots(2, 3, figsize=(16, 9.2), facecolor=SURF, gridspec_kw=dict(height_ratios=[1.35, 1]))
    fig.subplots_adjust(top=0.86, bottom=0.08, left=0.06, right=0.985, wspace=0.22, hspace=0.42)
    fig.suptitle("C3+ chooses phantom motion because it lowers its objective", x=0.06, ha="left", fontsize=17,
                 fontweight="bold")
    fig.text(0.06, 0.905, "Robot state pinpush_1216 push 5, t = 76.8 s (tip directly behind the pin). The final QP is "
             "re-solved with its own contact guess and weights, with the planned pin travel forced to d.", fontsize=11,
             color=INK2)
    for j, (key, title) in enumerate(cols):
        r = R[key]
        rows = sorted(r["rows"], key=lambda q: q["d"])
        d = np.array([q["d"] for q in rows])
        J = np.array([q["J"] for q in rows])
        task = np.array([q["task"] for q in rows])
        pen = np.array([q["pen"] for q in rows])
        tip = np.array([q["tip"] for q in rows])
        J0 = J[0]
        ax = axs[0, j]
        ax.set_facecolor(SURF)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=GRID, lw=0.6)
        ax.plot(d, J - J0, color=INK, lw=2.8, label="objective (goal cost + penalty)")
        ax.plot(d, task - task[0], color=BLUE, lw=1.8, label="goal cost (the reward)")
        ax.plot(d, pen - pen[0], color=RED, lw=1.8, label="penalty (the fine)")
        ax.axhline(0, color=MUTED, lw=0.8)
        i = int(np.argmin(J))
        ax.plot(d[i], J[i] - J0, "o", color=INK, ms=9, zorder=5)
        ax.annotate(f"chosen plan\nd = {d[i]:.1f} mm, {J0 - J[i]:.0f} cheaper", (d[i], J[i] - J0), xytext=(14, 18),
                    textcoords="offset points", fontsize=10, fontweight="bold")
        ax.plot(0, 0, "s", color=MUTED, ms=8, zorder=5)
        ax.annotate("pin does not move\n(friction obeyed)" if key != "honest" else "pin does not move",
                    (0, 0), xytext=(6, 10), textcoords="offset points", fontsize=9.5, color=INK2)
        ax.set_title(title, loc="left", fontsize=12.5, fontweight="bold")
        ax.set_xlabel("planned pin travel d over the 0.9 s horizon [mm]")
        if j == 0:
            ax.set_ylabel("change vs d = 0 (cost units)")
            ax.legend(frameon=False, fontsize=9.5, loc="upper left")
        ax2 = axs[1, j]
        real = np.array([q["real"] for q in rows])
        ax2.set_facecolor(SURF)
        ax2.spines[["top", "right"]].set_visible(False)
        ax2.grid(color=GRID, lw=0.6)
        lim = max(d.max(), 1.0)
        ax2.plot([0, lim], [0, lim], color=MUTED, lw=1.2, ls="--")
        ax2.text(lim * 0.97, lim * 0.9, "plan = physics", color=INK2, fontsize=9.5, ha="right", rotation=0)
        ax2.plot(d, real, color=GREEN, lw=2.8)
        ax2.plot(d[i], real[i], "o", color=INK, ms=8, zorder=5)
        ax2.annotate(f"chosen plan: planned {d[i]:.1f} mm,\nreally {real[i]:+.1f} mm", (d[i], real[i]),
                     xytext=(8, 14 if real[i] < lim * 0.5 else -34), textcoords="offset points", fontsize=10, fontweight="bold",
                     ha="left" if d[i] < 0.6 * lim else "right")
        ax2.set_xlim(0, lim)
        ax2.set_ylim(-0.08 * lim, lim * 1.05)
        ax2.set_xlabel("planned pin travel d [mm]")
        if j == 0:
            ax2.set_ylabel("pin travel its inputs really give [mm]")
        ax2.set_title("what that plan's tip commands really do (exact physics)", loc="left", fontsize=11, color=INK2)
    fig.savefig(a.out, dpi=140, facecolor=SURF)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
