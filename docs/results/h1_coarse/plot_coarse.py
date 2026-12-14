"""Figures for the H1 coarse evaluation (reads success_by_variant.json + selection_preview.json next to this file).
fig_success_vs_s.png: goal success vs fixed s (log x), one panel per object, the cube masses in one panel (categorical
slots 1-6 in fixed order + marker shapes + direct labels; validated palette), Wilson 95 % bands for single-series panels.
fig_mass_sweep.png: best fixed s vs cube mass (the 2 pp tie set as a range) + the per-mass success curves."""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

D = os.path.dirname(os.path.abspath(__file__))
rows = json.load(open(os.path.join(D, "success_by_variant.json")))["rows"]
sel = json.load(open(os.path.join(D, "selection_final.json" if os.path.exists(os.path.join(D, "selection_final.json")) else "selection_preview.json")))
BLUE = "#257de0"
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MK = ["o", "s", "^", "D", "v", "P"]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def series(unit):
    rs = sorted([r for r in rows if r["unit"] == unit and r["s"] is not None], key=lambda r: r["s"])
    return [r["s"] for r in rs], [r["success"] for r in rs], [r["ci_lo"] for r in rs], [r["ci_hi"] for r in rs]


def style(ax, title):
    ax.set_xscale("log")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(0.0035, 6.5)
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=10.5, color=INK)
    ax.set_xlabel("fixed contact-force scale s (log)")
    ax.set_xticks([0.005, 0.015, 0.043, 0.13, 0.4, 1.49, 4.47])
    ax.set_xticklabels(["0.005", "0.015", "0.043", "0.13", "0.4", "1.49", "4.47"], fontsize=8)
    ax.minorticks_off()


units_single = [("pin", "pin (62 scenes, 1 replicate)"),
                ("T", "T: layouts 320-334 + kept 0/8/9/10/16\n(kept ones displaced 3-18 mm at spawn)"),
                ("nut", "nut (20 layouts x 3 replicates)"), ("wrench", "wrench (20 layouts x 3 replicates)")]
fig, axs = plt.subplots(1, 5, figsize=(21, 5.0), sharey=True)
panels = [units_single[0], ("cube", "cube, mass sweep (3 replicates x 20 layouts per point)")] + units_single[1:]
for ax, (u, title) in zip(axs, panels):
    style(ax, title)
    if u == "cube":
        for i, g in enumerate([5, 22.6, 50, 200, 500, 1000]):
            x, y, lo, hi = series(f"cube {g:g} g")
            ax.plot(x, y, color=CAT[i], lw=2, marker=MK[i], ms=6, mec="white", mew=1.2, label=f"{g:g} g", zorder=3)
        ax.legend(title="cube mass", frameon=False, fontsize=8.5, loc="upper center", ncol=6,
                  bbox_to_anchor=(0.5, -0.2), handlelength=1.6, columnspacing=0.9)
        continue
    x, y, lo, hi = series(u)
    if not x:
        ax.text(0.5, 0.5, "no data yet", transform=ax.transAxes, ha="center", color=INK2)
        continue
    ax.fill_between(x, lo, hi, color=BLUE, alpha=0.15, lw=0)
    ax.plot(x, y, color=BLUE, lw=2, marker="o", ms=6, mec="white", mew=1.2, zorder=3)
    lab = u
    b = sel["per_unit"].get(lab, {}).get("best_s")
    if b is not None:
        yb = y[x.index(b)]
        ax.plot([b], [yb], marker="o", ms=13, mfc="none", mec=INK, mew=1.4, zorder=4)
        ax.annotate(f"best s {b:g}: {yb:.2f}", (b, yb), xytext=(0, 12), textcoords="offset points", ha="center",
                    fontsize=8.5, color=INK)
axs[0].set_ylabel("goal success (5 mm / 0.1 rad)")
fig.suptitle("H1 coarse pass (vec): goal success vs fixed s; bands = Wilson 95 %; ring = best s by the pre-registered rule",
             x=0.01, ha="left", fontsize=11.5, color=INK)
fig.tight_layout()
fig.savefig(os.path.join(D, "fig_success_vs_s.png"), dpi=150)

# ---- mass sweep
G = [5, 22.6, 50, 200, 500, 1000]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw=dict(width_ratios=[1, 1.4]))
best, tied = [], []
for g in G:
    pu = sel["per_unit"][f"cube {g:g} g"]
    best.append(pu["best_s"])
    tied.append(pu["tied"])
for g, b, t in zip(G, best, tied):
    a1.plot([g, g], [min(t), max(t)], color=BLUE, lw=6, alpha=0.25, solid_capstyle="round")
a1.plot(G, best, color=BLUE, lw=2, marker="o", ms=7, mec="white", mew=1.2, zorder=3)
for g, b in zip(G, best):
    a1.annotate(f"{b:g}", (g, b), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9, color=INK)
a1.set_xscale("log"); a1.set_yscale("log")
a1.set_xticks(G); a1.set_xticklabels([f"{g:g}" for g in G])
a1.set_yticks(list(sel["global_fixed_s"]["mean_success"] and [0.005, 0.015, 0.043, 0.13, 0.4, 1.49, 4.47]))
a1.set_yticklabels(["0.005", "0.015", "0.043", "0.13", "0.4", "1.49", "4.47"])
a1.set_ylim(0.003, 7)
a1.minorticks_off()
a1.grid(True, color=GRID, lw=0.8); a1.set_axisbelow(True)
a1.set_xlabel("cube mass [g] (log)"); a1.set_ylabel("best fixed s (log)")
a1.set_title("best s per cube mass (bar = values within 2 pp of the best)", loc="left", fontsize=10.5, color=INK)
style(a2, "goal success vs s per mass")
for i, g in enumerate(G):
    x, y, lo, hi = series(f"cube {g:g} g")
    a2.plot(x, y, color=CAT[i], lw=2, marker=MK[i], ms=6, mec="white", mew=1.2, label=f"{g:g} g", zorder=3)
a2.legend(title="cube mass", frameon=False, fontsize=8.5, loc="upper left", ncol=1, bbox_to_anchor=(1.01, 1.0))
a2.set_ylabel("goal success")
fig.tight_layout()
fig.savefig(os.path.join(D, "fig_mass_sweep.png"), dpi=150)
print("figures written")
