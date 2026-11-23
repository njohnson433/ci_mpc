#!/usr/bin/env python3
"""Figure of the propulsion artefact from propulsion_budget.py --dump (2026-11-23).
  propulsion_plot.py DUMP.npz OUT.png   (numpy-1 shim for matplotlib)"""
import sys

import numpy as np


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z = np.load(sys.argv[1], allow_pickle=True)
    ser, fric, mumg = list(z["ser"]), np.asarray(z["fric"], float), float(z["mumg"])
    # example: the plan whose first-knot planned pin velocity is closest to the median of the moving plans
    v1 = np.array([s[0, 4] for s in ser])
    mv = np.flatnonzero(v1 > 2e-3)
    ex = int(mv[np.argmin(np.abs(v1[mv] - np.median(v1[mv])))])
    s = ser[ex]
    t = 0.075 * np.arange(1, len(s) + 1)
    C = dict(plan="#2a78d6", phys="#0b0b0b", push="#e87ba4", need="#52514e")
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), facecolor="#fcfcfb")
    a = ax[0]
    a.plot(t, 1e3 * s[:, 4], c=C["plan"], lw=2.5, marker="o", ms=4, label="plan (C3+ final QP)")
    a.plot(t, 1e3 * s[:, 5], c=C["phys"], lw=2, ls="--", label="same pusher inputs, exact contact physics")
    a.set_xlabel("time in the plan's horizon [s]")
    a.set_ylabel("pin velocity toward the goal [mm/s]")
    a.set_title("A  one logged plan: the pin moves only in the plan", fontsize=10)
    a.legend(frameon=False, fontsize=8)
    a = ax[1]
    w = 0.022
    a.bar(t - w, 1e3 * s[:, 0], w, color=C["push"], label="pusher force on the pin (plan)")
    a.bar(t, 1e3 * s[:, 1], w, color=C["plan"], label="table force on the pin (plan)")
    a.bar(t + w, -1e3 * s[:, 3], w, color="none", edgecolor=C["need"], hatch="///",
          label="table friction physics requires while sliding (-mu m g)")
    a.axhline(0, c=C["need"], lw=0.8)
    a.set_xlabel("time in the plan's horizon [s]")
    a.set_ylabel("force along the pin's planned motion [mN]")
    a.set_title("B  same plan: forces on the pin, plan vs what physics needs", fontsize=10)
    a.legend(frameon=False, fontsize=8, loc="lower left")
    a = ax[2]
    f = fric[np.isfinite(fric)]
    f = np.clip(f, 1e-4, None)
    a.hist(f, bins=np.logspace(-4, 0.3, 30), color=C["plan"])
    a.axvline(1.0, c=C["phys"], lw=2, ls="--")
    a.text(1.0, a.get_ylim()[1] * 0.92, " physics", fontsize=9)
    a.axvline(np.median(f), c="#eb6834", lw=2)
    a.text(np.median(f), a.get_ylim()[1] * 0.8, f" median {np.median(f):.3f}", fontsize=9, color="#eb6834")
    a.set_xscale("log")
    a.set_xlabel("table friction against the planned sliding / (mu m g)")
    a.set_ylabel("plans")
    a.set_title(f"C  all {len(f)} replayed robot plans (pin 22.6 g)", fontsize=10)
    for a in ax:
        a.set_facecolor("#fcfcfb")
        a.grid(alpha=0.25)
        for k in ("top", "right"):
            a.spines[k].set_visible(False)
    fig.suptitle(f"Propulsion artefact: the plan's table holds the pin's weight but gives ~{np.median(f) * 100:.1f} % of "
                 f"its sliding friction (mu m g = {1e3 * mumg:.0f} mN), so a tiny push makes the pin glide", fontsize=11)
    fig.tight_layout()
    fig.savefig(sys.argv[2], dpi=110)
    print("wrote", sys.argv[2], "example plan", z["push"][ex])


if __name__ == "__main__":
    main()
