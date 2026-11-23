#!/usr/bin/env python3
"""First executed step of every C3 plan: planned vs actual velocity toward the goal, pusher and pin, per run
(2026-11-23). Each plan counts from knot 0 until the next plan arrives (~165 ms, the part that is executed); only plans
with the tip <= 6 mm from the pin.  first_step_plot.py OUT.png RUN... (in ~/ci_mpc_runs/real/mpc_free; numpy-1 shim)"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan_vs_actual as PA  # noqa: E402


def first_step(run):
    R = []
    for pdir in sorted(glob.glob(os.path.join(run, "push_*"))):
        if not os.path.exists(os.path.join(pdir, "dash.jsonl")):
            continue
        S, P, goal = PA.load(pdir)
        if len(S) < 20 or not P or goal is None:
            continue
        ff = bool(json.load(open(os.path.join(pdir, "summary.json")))["args"].get("ff_adapt") == "on")
        for i, (t, obj, ee) in enumerate(P[:-1]):
            d = P[i + 1][0] - t
            if d > 0.5 or t < S[0, 0] or t + d > S[-1, 0]:
                continue
            a0 = PA.at(S, t)
            if PA.gap(a0[3:5], a0[:3]) > 0.006:
                continue
            u = goal - a0[:2]
            u /= np.linalg.norm(u)
            tk = PA.DT * np.arange(len(obj))
            p_at = lambda arr, tt: np.array([np.interp(tt, tk, arr[:, 0]), np.interp(tt, tk, arr[:, 1])])  # noqa: E731
            b = PA.at(S, t + d)
            R.append([1e3 * (p_at(ee, d) - p_at(ee, 0)) @ u / d, 1e3 * (b[3:5] - a0[3:5]) @ u / d,
                      1e3 * (p_at(obj, d) - p_at(obj, 0)) @ u / d, 1e3 * (b[:2] - a0[:2]) @ u / d])
    return np.array(R), ff


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out, runs = sys.argv[1], sys.argv[2:]
    data = [(os.path.basename(r.rstrip("/")),) + first_step(r) for r in runs]
    data = [d for d in data if len(d[1])]
    C = {"plan": "#2a78d6", "act": "#eb6834"}
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.2), facecolor="#fcfcfb", sharey=True)
    for ax, (title, ip, ia) in zip(axs, (("pusher tip", 0, 1), ("pin", 2, 3))):
        x = np.arange(len(data))
        for off, k, lab, col in ((-0.2, ip, "planned", C["plan"]), (0.2, ia, "actual", C["act"])):
            med = [np.median(d[1][:, k]) for d in data]
            lo = [np.median(d[1][:, k]) - np.percentile(d[1][:, k], 25) for d in data]
            hi = [np.percentile(d[1][:, k], 75) - np.median(d[1][:, k]) for d in data]
            ax.bar(x + off, med, 0.38, color=col, label=lab, zorder=2)
            ax.errorbar(x + off, med, yerr=[lo, hi], fmt="none", ecolor="#52514e", lw=1, capsize=3, zorder=3)
            for xi, m in zip(x + off, med):
                ax.text(xi, m + (0.4 if m >= 0 else -1.2), f"{m:.1f}", ha="center", fontsize=8, color="#0b0b0b")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{d[0].replace('pinpush_', '')}\n{'ff-adapt ON' if d[2] else 'ff off'}\n"
                            f"n={len(d[1])}" for d in data], fontsize=9)
        ax.axhline(0, c="#52514e", lw=0.8)
        ax.set_title(f"{title}: velocity toward the goal, first executed step", fontsize=10)
        ax.grid(axis="y", alpha=0.25, zorder=0)
        ax.set_facecolor("#fcfcfb")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].set_ylabel("mm/s (bar = median, whisker = 25-75 %)")
    axs[0].legend(frameon=False)
    fig.suptitle("Each C3+ plan, over the part that is executed (~165 ms until the next plan): the pusher does what "
                 "is planned,\nthe pin does not - the plan predicts ~10 mm/s pin motion with an almost still pusher",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print("wrote", out)
    for d in data:
        print(d[0], "ff" if d[2] else "no-ff", len(d[1]), np.round(np.median(d[1], axis=0), 2))


if __name__ == "__main__":
    main()
