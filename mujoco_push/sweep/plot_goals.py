#!/usr/bin/env python3
"""Per-goal overlay figures: <out>/analysis/goals/<param>_G<k>.png for every swept parameter and goal.

    ~/venvs/mjc3/bin/python sweep/plot_goals.py --out runs/sweep_box_reset

Each figure, baseline (grey) / low (blue) / high (orange), every seed drawn:
  left   object path (solid) and pusher path (dotted, faint) in the plane, heading arrows every 2 s, start pose,
         goal pose with its 1 cm success circle, box outline at the end of each run;
  middle position error vs time since goal start, log scale, with the 1 cm tolerance;
  right  yaw error vs time, with the 0.1 rad tolerance.
Paths for the first goal of a chained sweep all start at the initial pose; with --reset-per-goal every goal does.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib  # noqa: E402
# SWEEP_CONFIGS selects the config module (default configs.py; e.g. configs_combo)
_cfg = importlib.import_module(os.environ.get("SWEEP_CONFIGS", "configs"))
GOALS_DEFAULT = _cfg.GOALS
SEEDS = _cfg.SEEDS
TIMEOUT = _cfg.TIMEOUT


def sweep_goals(out):
    """The goal list this sweep ran with (<out>/goals.json, written by launch.py); configs.GOALS otherwise."""
    try:
        with open(os.path.join(out, "goals.json")) as fh:
            return [tuple(g) for g in json.load(fh)["goals"]]
    except (OSError, ValueError, KeyError):
        return list(GOALS_DEFAULT)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COL = {"base": "#6b7280", "low": "#2a78d6", "high": "#eb6834"}
GOAL_C = "#1d8a4a"
HALF = 0.05          # box half-size [m]


def slug(param):
    return "".join(c if c.isalnum() else "_" for c in param)


def box_outline(x, y, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    pts = np.array([[-HALF, -HALF], [HALF, -HALF], [HALF, HALF], [-HALF, HALF], [-HALF, -HALF]])
    return pts @ np.array([[c, s], [-s, c]]) + [x, y]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "sweep_box_reset"))
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    with open(os.path.join(out, "jobs.json")) as fh:
        jobs = json.load(fh)
    GOALS = sweep_goals(out)
    gdir = os.path.join(out, "analysis", "goals")
    os.makedirs(gdir, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cache = {}

    def runs(name):
        if name not in cache:
            cache[name] = {}
            for s in SEEDS:
                p = os.path.join(out, name, f"s{s}", "traj.npz")
                if os.path.exists(p):
                    cache[name][s] = dict(np.load(p))
        return cache[name]

    params = {}
    for name, meta in jobs.items():
        if meta["level"] != "base":
            params.setdefault(meta["param"], []).append((name, meta))

    n = 0
    for param, cfgs in params.items():
        sets = [("baseline", "base", "baseline")] + [(nm, m["level"], f"{m['level']}: {m['value']}") for nm, m in cfgs]
        for gi, (gx, gy, gyaw) in enumerate(GOALS):
            fig, axs = plt.subplots(1, 3, figsize=(15, 4.7), gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
            ax, ae, ay = axs
            allxy = [np.array([[0.5, 0.0], [gx, gy]])]
            for name, lev, lab in sets:
                first = True
                for s, tj in runs(name).items():
                    m = tj["goal"] == gi
                    if not m.any():
                        continue
                    obj, ee, yaw, tg = tj["obj"][m], tj["ee"][m], tj["yaw"][m], tj["t_goal"][m]
                    allxy.append(obj[:, :2])
                    ax.plot(ee[:, 0], ee[:, 1], ls=":", color=COL[lev], lw=0.6, alpha=0.18)
                    ax.plot(obj[:, 0], obj[:, 1], color=COL[lev], lw=1.4, alpha=0.85, label=lab if first else None)
                    k = slice(None, None, 40)
                    ax.quiver(obj[k, 0], obj[k, 1], np.cos(yaw[k]), np.sin(yaw[k]), color=COL[lev], alpha=0.6,
                              scale=35, width=0.004)
                    bo = box_outline(obj[-1, 0], obj[-1, 1], yaw[-1])
                    ax.plot(bo[:, 0], bo[:, 1], color=COL[lev], lw=0.7, alpha=0.22)
                    ae.semilogy(tg, np.maximum(tj["pos_err"][m] * 100, 0.05), color=COL[lev], lw=1.1, alpha=0.85)
                    ay.plot(tg, tj["ang_err"][m], color=COL[lev], lw=1.1, alpha=0.85)
                    first = False
            # start and goal poses
            so = box_outline(0.5, 0.0, 0.0)
            ax.plot(so[:, 0], so[:, 1], color="#111827", lw=1.0, ls="--", alpha=0.6)
            ax.plot(0.5, 0.0, "s", color="#111827", ms=5)
            ax.annotate("start", (0.5, 0.0), xytext=(6, -12), textcoords="offset points", fontsize=8, color="#111827")
            go = box_outline(gx, gy, gyaw)
            ax.plot(go[:, 0], go[:, 1], color=GOAL_C, lw=1.6)
            ax.add_patch(plt.Circle((gx, gy), 0.01, fill=False, color=GOAL_C, lw=1.0))
            ax.arrow(gx, gy, 0.035 * np.cos(gyaw), 0.035 * np.sin(gyaw), color=GOAL_C, width=0.0025,
                     length_includes_head=True)
            ax.annotate(f"G{gi + 1}", (gx, gy), xytext=(8, 8), textcoords="offset points", color=GOAL_C,
                        fontsize=10, weight="bold")
            xy = np.vstack(allxy)
            lo, hi = xy.min(0) - 0.08, xy.max(0) + 0.08
            span = max(hi - lo)
            c = (lo + hi) / 2
            ax.set_xlim(c[0] - span / 2, c[0] + span / 2)
            ax.set_ylim(c[1] - span / 2, c[1] + span / 2)
            ax.set_aspect("equal")
            ax.set_xlabel("x [m]")
            ax.set_ylabel("y [m]")
            ax.grid(alpha=0.25)
            ax.legend(loc="best", fontsize=8, framealpha=0.85)
            ax.set_title("object (solid) · pusher (dotted)", fontsize=10)
            ae.axhline(1.0, color=GOAL_C, ls="--", lw=1)
            ae.set_ylim(0.3, 40)
            ae.set_xlim(0, TIMEOUT)
            ae.set_xlabel("time since goal start [s]")
            ae.set_ylabel("position error [cm]  (log)")
            ae.grid(alpha=0.25, which="both")
            ae.set_title("position error", fontsize=10)
            ay.axhline(0.1, color=GOAL_C, ls="--", lw=1)
            ay.set_xlim(0, TIMEOUT)
            ay.set_ylim(0, 3.2)
            ay.set_xlabel("time since goal start [s]")
            ay.set_ylabel("yaw error [rad]")
            ay.grid(alpha=0.25)
            ay.set_title("yaw error", fontsize=10)
            fig.suptitle(f"{param} · G{gi + 1} ({gx:.2f}, {gy:.2f}) {np.degrees(gyaw):.0f}°", fontsize=11)
            fig.tight_layout()
            fig.savefig(os.path.join(gdir, f"{slug(param)}_G{gi + 1}.png"), dpi=100)
            plt.close(fig)
            n += 1
    print(f"{n} figures -> {gdir}")


if __name__ == "__main__":
    main()
