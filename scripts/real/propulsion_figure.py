#!/usr/bin/env python3
"""Figure: the influence of C3+'s propulsion artefact on the robot pin pushes (2026-11-24).

Panels (data: every logged C3 plan of all ~/ci_mpc_runs/real/mpc_free/pinpush_* runs, as phantom_log_sweep.py):
  A  planned vs actual pin travel per plan (0.9 s horizon, along pin -> goal): the plans sit on the planned axis
  B  planned and actual pin travel vs tip - pin gap: the plan predicts pin motion even where no contact is possible
  C  ADMM rounds -> planned pin travel vs the exact rollout of the plan's own inputs (propulsion_proof.py, 51 states):
     unconverged = phantom glide, converged = stick, the physical push is never reached
  D  where the C3 time near the pin went, successful vs failed pushes: phantom stall (plan predicts > 2 mm, pin < 1 mm)

  PYTHONPATH=~/.local/ros_numpy1 python3 scripts/real/propulsion_figure.py [--out docs/figures/propulsion_influence.png]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan_vs_actual as PVA  # noqa: E402

INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"

# propulsion_proof.py --admm 3 8 16 32 on 51 logged states (pinpush_1216 p5, 1257 p4, 1335 p7, 1549 p1 / p3), medians
ADMM = dict(rounds=[3, 8, 16, 32], plan=[23.3, 5.47, 0.0903, 1.47e-05], p10=[14.1, 3.14, -0.0855, -0.0005],
            p90=[52.7, 12.6, 0.193, 3.6e-05], rollout=[0.0, 0.0, 0.0, 0.0])


def outcome(pdir):
    try:
        S = json.load(open(os.path.join(pdir, "summary.json")))
    except Exception:                                            # noqa: BLE001
        return None
    st = S.get("stop") or {}
    if isinstance(st, dict) and st.get("reason") in ("graspable", "at_goal"):
        return True
    R = S.get("results") or []
    if R and R[0].get("success"):
        return True
    if isinstance(st, dict) and st.get("reason") == "neighbour":
        return None                                              # stopped by a guard, neither push success nor stall
    return False


def collect():
    rows, per = [], []
    for run in sorted(glob.glob(os.path.expanduser("~/ci_mpc_runs/real/mpc_free/pinpush_*"))):
        for pdir in sorted(glob.glob(os.path.join(run, "push_*"))):
            if not os.path.exists(os.path.join(pdir, "dash.jsonl")):
                continue
            try:
                S, P, goal = PVA.load(pdir)
            except Exception:                                    # noqa: BLE001
                continue
            if len(S) < 20 or not P or goal is None:
                continue
            R = PVA.compare(S, P, goal)
            if not R:
                continue
            ts = np.array([r["t"] for r in R])
            dur = np.minimum(np.diff(np.r_[ts, ts[-1] + 0.15]), 0.5)      # time each plan was in force
            ph = st = mv = 0.0
            for r, d in zip(R, dur):
                pp, ap = 1e3 * r["plan_pin"] @ r["u"], 1e3 * r["act_pin"] @ r["u"]
                rows.append((pp, ap, 1e3 * r["gap"]))
                if r["gap"] < 0.006:
                    if pp > 2 and ap < 1:
                        ph += d
                    elif ap >= 1:
                        mv += d
                    else:
                        st += d
            per.append(dict(ok=outcome(pdir), phantom=ph, moving=mv, other=st))
    return np.array(rows), per


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/figures/propulsion_influence.png")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9.5, "text.color": INK, "axes.labelcolor": INK2})
    X, per = collect()
    pp, apin, gap = X[:, 0], X[:, 1], X[:, 2]
    fig, axs = plt.subplots(2, 2, figsize=(13, 9.6), facecolor=SURF)
    fig.subplots_adjust(hspace=0.42, wspace=0.26, top=0.88, bottom=0.11, left=0.065, right=0.95)
    fig.suptitle("C3+ plans move the pin by phantom table forces; the real pin does not follow",
                 x=0.065, ha="left", fontsize=14, fontweight="bold", color=INK)
    fig.text(0.065, 0.925, f"{len(X):,} logged C3 plans from {len(per)} robot pin pushes (40 runs, pinpush_0853 .. 1749); "
             "travel = pin displacement along pin -> goal over the plan's 0.9 s horizon", fontsize=9.5, color=INK2)

    # A: planned vs actual
    ax = axs[0, 0]
    style(ax)
    cm = LinearSegmentedColormap.from_list("b", ["#cde2fb", "#6da7ec", "#256abf", "#0d366b"])
    m = (pp > -10) & (pp < 25) & (apin > -10) & (apin < 25)
    hb = ax.hexbin(pp[m], apin[m], gridsize=55, extent=(-10, 25, -10, 25), bins="log", cmap=cm, mincnt=1, linewidths=0.2)
    ax.plot([-10, 25], [-10, 25], color=INK2, lw=1.2, ls="--")
    ax.text(17.5, 19.5, "plan = reality", rotation=45, color=INK2, fontsize=8.5, ha="center")
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.axvline(0, color=AXIS, lw=0.8)
    ax.set_xlim(-10, 25)
    ax.set_ylim(-10, 25)
    ax.set_xlabel("planned pin travel [mm / 0.9 s]")
    ax.set_ylabel("actual pin travel [mm / 0.9 s]")
    ph = (pp > 2) & (apin < 1)
    ax.set_title(f"A  Plans predict motion that does not happen\n{ph.mean():.0%} of plans: planned > 2 mm, actual < 1 mm "
                 f"(medians {np.median(pp):.1f} vs {np.median(apin):.2f} mm)", loc="left", fontsize=10.5, color=INK)
    cb = fig.colorbar(hb, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("plans per cell (log)", color=MUTED, fontsize=8)
    cb.ax.tick_params(colors=MUTED, labelsize=7.5)
    cb.outline.set_visible(False)

    # B: vs gap
    ax = axs[0, 1]
    style(ax)
    edges = np.array([-4, -2, -1, 0, 1, 2, 3, 4.5, 6, 9, 12, 15, 20, 30])
    mids, q = [], {k: [] for k in ("p25", "p50", "p75", "a50")}
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (gap >= lo) & (gap < hi)
        if s.sum() < 30:
            continue
        mids.append(0.5 * (lo + hi))
        q["p25"].append(np.percentile(pp[s], 25))
        q["p50"].append(np.median(pp[s]))
        q["p75"].append(np.percentile(pp[s], 75))
        q["a50"].append(np.median(apin[s]))
    mids = np.array(mids)
    ax.axvspan(6, 30, color="#f0efec", lw=0)
    ax.text(18, 15.2, "tip > 6 mm from the pin:\nno pushing contact possible", ha="center", color=INK2, fontsize=8.5)
    ax.fill_between(mids, q["p25"], q["p75"], color=BLUE, alpha=0.15, lw=0)
    ax.plot(mids, q["p50"], color=BLUE, lw=2, marker="o", ms=5, mec=SURF, mew=1.5)
    ax.plot(mids, q["a50"], color=ORANGE, lw=2, marker="o", ms=5, mec=SURF, mew=1.5)
    ax.text(mids[-1] + 0.4, q["p50"][-1], "planned\n(median, IQR)", color=INK, fontsize=8.5, va="center")
    ax.text(mids[-1] + 0.4, q["a50"][-1] + 0.6, "actual", color=INK, fontsize=8.5, va="center")
    ax.set_xlim(-4, 32)
    ax.set_ylim(-1, 17)
    ax.set_xlabel("gap tip - pin outline at plan time [mm]")
    ax.set_ylabel("pin travel [mm / 0.9 s]")
    ax.set_title("B  The planned pin motion does not come from the pusher\nfarther from the pin the plan predicts MORE motion",
                 loc="left", fontsize=10.5, color=INK)

    # C: ADMM regimes
    ax = axs[1, 0]
    style(ax)
    xr = np.arange(4)
    p = np.array(ADMM["plan"])
    ax.bar(xr - 0.18, p, width=0.34, color=BLUE, edgecolor=SURF, lw=2)
    ax.plot(xr + 0.18, np.zeros(4), ls="none", marker="o", ms=8, color=ORANGE, mec=SURF, mew=2, clip_on=False)
    for i, v in enumerate(p):
        ax.text(i - 0.18, v + 0.6, f"{v:.1f}" if v >= 0.05 else "0.0", ha="center", fontsize=8.5, color=INK)
        ax.text(i + 0.18, 0.9, "0.0", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(xr)
    ax.set_xticklabels([f"ADMM {r}" + (" (robot)" if r == 8 else "") for r in ADMM["rounds"]])
    ax.set_ylabel("pin travel over the horizon [mm] (median)")
    ax.set_ylim(0, 27)
    ax.grid(axis="x", visible=False)
    ax.text(0.5, 20.5, "phantom glide:\ntable friction 0.9 % of mu N", fontsize=8.5, color=INK2)
    ax.text(2.5, 6, "stick: pin cannot move,\nno push planned", fontsize=8.5, color=INK2, ha="center")
    ax.bar([0], [0], color=BLUE, label="C3+ plan")
    ax.plot([], [], ls="none", marker="o", ms=8, color=ORANGE, label="exact physics of the plan's own inputs")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("C  No ADMM setting reaches a physical push\n51 replayed robot states; the plan's inputs never move the pin",
                 loc="left", fontsize=10.5, color=INK)

    # D: time near the pin, successful vs failed pushes
    ax = axs[1, 1]
    style(ax)
    groups = [("successful pushes", [r for r in per if r["ok"] is True]), ("failed pushes\n(timeout / abort)", [r for r in per if r["ok"] is False])]
    cats = [("phantom stall: plan > 2 mm, pin < 1 mm", "phantom", BLUE), ("pin moving (>= 1 mm / 0.9 s)", "moving", AQUA),
            ("other (plan <= 2 mm, pin static)", "other", MUTED)]
    for gi, (gn, G) in enumerate(groups):
        tot = sum(r["phantom"] + r["moving"] + r["other"] for r in G)
        left = 0.0
        for cn, k, col in cats:
            sh = sum(r[k] for r in G) / max(tot, 1e-9)
            ax.barh(gi, sh, left=left, height=0.5, color=col, edgecolor=SURF, lw=2, label=cn if gi == 0 else None)
            if sh > 0.06:
                ax.text(left + sh / 2, gi, f"{sh:.0%}", ha="center", va="center", color="#ffffff", fontsize=9.5,
                        fontweight="bold")
            left += sh
        ax.text(1.01, gi, f"n {len(G)}\n{tot / 60:.0f} min", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks([0, 1])
    ax.set_yticklabels([g[0] for g in groups])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("share of C3 time with the tip within 6 mm of the pin")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.45, -0.14), ncol=2)
    ax.set_title("D  Where the C3 time near the pin went\nphantom stalls: 2/3 of it in successful pushes, 83 % in failed ones",
                 loc="left", fontsize=10.5, color=INK)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=150, facecolor=SURF)
    for gn, G in groups:
        tot = sum(r["phantom"] + r["moving"] + r["other"] for r in G)
        print(gn.split("\n")[0], len(G), {k: round(sum(r[k] for r in G) / max(tot, 1e-9), 3) for k in ("phantom", "moving", "other")})
    print("wrote", a.out)


if __name__ == "__main__":
    main()
