#!/usr/bin/env python3
"""What does C3+ plan, and does the execution follow it? (2026-11-23, user)

Every C3 solve logs its horizon in push_N/dash.jsonl ("plan": planned pin pose "obj" and pusher xy "ee" per knot,
N + 1 knots, dt 0.075 s). The measured pusher tip and tracked pin come from the "state" records (same wall clock).
For every C3-mode plan this compares the plan's knots with what actually happened at the same times:
  planned vs actual pin displacement over the horizon, planned vs actual tip position, direction agreement.

  plan_vs_actual.py RUN_DIR PUSH [--t0 s --t1 s] [--out fig.png] [--every 3]
  plan_vs_actual.py --stats RUN_DIR...            aggregate over all pushes (C3 plans, tip <= 6 mm from the pin)
Matplotlib needs the numpy-1 shim: PYTHONPATH=~/.local/ros_numpy1.
"""
import argparse
import glob
import json
import os

import numpy as np

DT = 0.075
HALF = np.array([0.0195, 0.005])


def load(pdir):
    S, P = [], []
    for line in open(os.path.join(pdir, "dash.jsonl")):
        r = json.loads(line)
        d = r.get("data") or {}
        if r["type"] == "state" and d.get("box") is not None and d.get("ee") is not None:
            S.append((r["ts"], *d["box"][:3], *d["ee"][:2], d.get("track_age", 0.0)))
        elif r["type"] == "plan" and d.get("mode") == "c3" and d.get("obj") and d.get("ee"):
            obj, ee = np.asarray(d["obj"], float), np.asarray(d["ee"], float)
            if len(obj) >= 2 and len(ee) >= 2:
                P.append((float(d["t"]), obj, ee))
    S = np.array(S, float)
    if len(S):
        S[:, 3] = np.unwrap(S[:, 3])        # yaw near +-pi: interpolating across the wrap rotated the drawn pin
    goal = None
    sf = os.path.join(pdir, "summary.json")
    if os.path.exists(sf):
        g = json.load(open(sf))["args"].get("goal") or []
        if g:
            goal = np.array([float(v) for v in g[0].split(",")[:2]])
    return S, P, goal


def gap(tip, pin):
    c, s = np.cos(pin[2]), np.sin(pin[2])
    d = tip[:2] - pin[:2]
    q = np.abs(np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])) - HALF
    return float(np.linalg.norm(np.maximum(q, 0)) + min(max(q[0], q[1]), 0.0)) - 0.003


def at(S, t):
    return np.array([np.interp(t, S[:, 0], S[:, k]) for k in range(1, 6)])   # pin x y yaw, tip x y


def compare(S, P, goal):
    """per plan: t, planned / actual pin displacement over the horizon (xy), planned / actual tip end, gap, dir."""
    out = []
    for t, obj, ee in P:
        T = t + DT * (len(obj) - 1)
        if t < S[0, 0] or T > S[-1, 0]:
            continue
        a0, a1 = at(S, t), at(S, T)
        dp_plan, dp_act = obj[-1, :2] - obj[0, :2], a1[:2] - a0[:2]
        u = (goal - a0[:2]) / (np.linalg.norm(goal - a0[:2]) + 1e-9) if goal is not None else dp_plan / (np.linalg.norm(dp_plan) + 1e-9)
        out.append(dict(t=t, plan_pin=dp_plan, act_pin=dp_act, plan_tip=ee[-1] - ee[0], act_tip=a1[3:5] - a0[3:5],
                        tip_err=float(np.linalg.norm(ee[-1] - a1[3:5])), start_off=float(np.linalg.norm(ee[0] - a0[3:5])),
                        gap=gap(a0[3:5], a0[:3]), u=u))
    return out


def stats(runs):
    rows = []
    for run in runs:
        for pdir in sorted(glob.glob(os.path.join(run, "push_*"))):
            if not os.path.exists(os.path.join(pdir, "dash.jsonl")):
                continue
            S, P, goal = load(pdir)
            if len(S) < 20 or not P:
                continue
            rows += [dict(r, run=os.path.basename(run)) for r in compare(S, P, goal) if r["gap"] <= 0.006]
    if not rows:
        print("no plans")
        return
    pp = np.array([r["plan_pin"] @ r["u"] for r in rows]) * 1e3
    ap = np.array([r["act_pin"] @ r["u"] for r in rows]) * 1e3
    pt = np.array([r["plan_tip"] @ r["u"] for r in rows]) * 1e3
    at_ = np.array([r["act_tip"] @ r["u"] for r in rows]) * 1e3
    perr = np.array([np.linalg.norm(r["plan_pin"] - r["act_pin"]) for r in rows]) * 1e3
    te = np.array([r["tip_err"] for r in rows]) * 1e3
    cosd = np.array([r["plan_pin"] @ r["act_pin"] / (np.linalg.norm(r["plan_pin"]) * np.linalg.norm(r["act_pin"]) + 1e-12)
                     for r in rows])
    mv = (np.linalg.norm([r["plan_pin"] for r in rows], axis=1) > 1e-3) & (np.linalg.norm([r["act_pin"] for r in rows], axis=1) > 1e-3)
    q = lambda v: f"p10 {np.percentile(v, 10):6.2f} | med {np.median(v):6.2f} | p90 {np.percentile(v, 90):6.2f}"  # noqa: E731
    print(f"{len(rows)} C3 plans with the tip <= 6 mm from the pin ({', '.join(sorted(set(r['run'] for r in rows)))}), "
          f"horizon {DT * (len(P[0][1]) - 1) if P else 0:.2f} s, values along pin -> goal [mm]:")
    print(f"  planned pin travel     {q(pp)}")
    print(f"  actual pin travel      {q(ap)}")
    print(f"  planned tip travel     {q(pt)}")
    print(f"  actual tip travel      {q(at_)}")
    print(f"  |planned - actual pin| {q(perr)}  (2-D, end of horizon)")
    print(f"  |planned - actual tip| {q(te)}  (2-D, end of horizon)")
    print(f"  pin direction agreement cos (both > 1 mm, n={mv.sum()}): median {np.median(cosd[mv]):.2f}, "
          f"share > 0.7: {np.mean(cosd[mv] > 0.7):.0%}")
    print(f"  plans predicting > 2 mm pin travel: {np.mean(pp > 2):.0%}; of those, actual pin < 1 mm: "
          f"{np.mean(ap[pp > 2] < 1):.0%}")


def plot(run, push, t0, t1, out, every):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pdir = os.path.join(run, f"push_{push}")
    S, P, goal = load(pdir)
    ts0 = S[0, 0]
    m = (S[:, 0] - ts0 >= t0) & (S[:, 0] - ts0 <= t1)
    Pw = [p for p in P if t0 <= p[0] - ts0 <= t1]
    C = dict(pin="#0b0b0b", tip="#eb6834", ppin="#2a78d6", ptip="#e87ba4")
    fig = plt.figure(figsize=(14, 13), facecolor="#fcfcfb")
    gs = fig.add_gridspec(3, 2, height_ratios=[1.6, 1, 1])
    a0 = fig.add_subplot(gs[0, :])
    for i, (t, obj, ee) in enumerate(Pw):
        if i % every:
            continue
        a0.plot(1e3 * obj[:, 0], 1e3 * obj[:, 1], c=C["ppin"], lw=0.9, alpha=0.55)
        a0.plot(1e3 * obj[-1, 0], 1e3 * obj[-1, 1], ".", c=C["ppin"], ms=4)
        a0.plot(1e3 * ee[:, 0], 1e3 * ee[:, 1], c=C["ptip"], lw=0.9, alpha=0.55)
    a0.plot(1e3 * S[m, 1], 1e3 * S[m, 2], c=C["pin"], lw=2, ls="--", label="pin, tracked (actual)")
    a0.plot(1e3 * S[m, 4], 1e3 * S[m, 5], c=C["tip"], lw=2, label="tip, measured (actual)")
    a0.plot([], [], c=C["ppin"], lw=1.5, label=f"pin, planned horizons (every {every}. solve, dot = end)")
    a0.plot([], [], c=C["ptip"], lw=1.5, label="pusher, planned horizons")
    if goal is not None:
        a0.plot(1e3 * goal[0], 1e3 * goal[1], "x", c="#0b0b0b", ms=11, mew=2, label="pin goal")
    a0.set_aspect("equal", "datalim")
    a0.set_xlabel("x [mm]")
    a0.set_ylabel("y [mm]")
    a0.legend(frameon=False, fontsize=8, loc="best")
    a0.set_title("top view, robot base frame", fontsize=10)
    for j, (nm, col, pc, kk) in enumerate((("pin", C["pin"], C["ppin"], 1), ("tip", C["tip"], C["ptip"], 4))):
        for ax_i, lab in enumerate("xy"):
            a = fig.add_subplot(gs[1 + j, ax_i])
            a.plot(S[m, 0] - ts0, 1e3 * S[m, kk + ax_i], c=col, lw=2, ls="--" if nm == "pin" else "-", label=f"{nm} actual")
            for i, (t, obj, ee) in enumerate(Pw):
                if i % every:
                    continue
                tk = t - ts0 + DT * np.arange(len(obj))
                v = obj[:, ax_i] if nm == "pin" else ee[:, ax_i]
                a.plot(tk[:len(v)], 1e3 * v, c=pc, lw=1, alpha=0.7)
            a.set_ylabel(f"{nm} {lab} [mm]", fontsize=9)
            if j == 1:
                a.set_xlabel("time in push [s]")
    R = compare(S, [p for p in Pw], goal)
    pp = np.median([r["plan_pin"] @ r["u"] for r in R]) * 1e3 if R else np.nan
    ap = np.median([r["act_pin"] @ r["u"] for r in R]) * 1e3 if R else np.nan
    pe = np.median([np.linalg.norm(r["plan_pin"] - r["act_pin"]) for r in R]) * 1e3 if R else np.nan
    te = np.median([r["tip_err"] for r in R]) * 1e3 if R else np.nan
    for a in fig.axes:
        a.set_facecolor("#fcfcfb")
        a.grid(alpha=0.25)
        for s_ in ("top", "right"):
            a.spines[s_].set_visible(False)
    fig.suptitle(f"{os.path.basename(run)} push {push}, {t0:.0f}-{t1:.0f} s: C3+ planned horizons ({DT * (len(P[0][1]) - 1):.2f} s) "
                 f"vs actual\nper plan, median along pin->goal: planned pin travel {pp:.1f} mm, actual {ap:.1f} mm; "
                 f"|plan - actual| at horizon end: pin {pe:.1f} mm, tip {te:.1f} mm", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    print("wrote", out)


PIN_PARTS = (((0.006, 0.0), (0.010, 0.005)), ((-0.0135, 0.0), (0.0095, 0.004)))   # objects.make_object("pin"): head, shank
TIP_R = 0.003


def pin_outline(pose):
    """Head and shank rectangles of the pin at (x, y, yaw), as closed (5, 2) polygons [m]."""
    c, s = np.cos(pose[2]), np.sin(pose[2])
    R = np.array([[c, -s], [s, c]])
    out = []
    for (ox, oy), (hx, hy) in PIN_PARTS:
        loc = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy], [-hx, -hy]]) + [ox, oy]
        out.append((R @ loc.T).T + pose[:2])
    return out


def snapshots(run, push, t0, t1, out, n):
    """Small multiples, each zoomed on the pin at one plan: where the pin and the tip ARE, where the plan says they
    will be after the horizon, and where they actually ended up."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon
    S, P, goal = load(os.path.join(run, f"push_{push}"))
    ts0 = S[0, 0]
    Pw = [p for p in P if t0 <= p[0] - ts0 <= t1 and p[0] + DT * (len(p[1]) - 1) <= S[-1, 0]]
    pick = [Pw[int(i)] for i in np.linspace(0, len(Pw) - 1, n)]
    C = dict(now="#52514e", act="#0b0b0b", plan="#2a78d6", tip="#eb6834", ptip="#e87ba4")
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.4 * rows + 1.0), facecolor="#fcfcfb")
    for ax, (t, obj, ee) in zip(np.ravel(axs), pick):
        T = t + DT * (len(obj) - 1)
        a0, a1 = at(S, t), at(S, T)
        mm = lambda v: 1e3 * np.asarray(v)  # noqa: E731
        for poly in pin_outline(a0[:3]):                       # pin now
            ax.add_patch(Polygon(mm(poly), closed=True, fc="#c3c2b7", ec=C["now"], lw=1.2, alpha=0.8))
        for poly in pin_outline(obj[-1]):                      # pin where the plan says it will be
            ax.add_patch(Polygon(mm(poly), closed=True, fill=False, ec=C["plan"], lw=2))
        for poly in pin_outline(a1[:3]):                       # pin where it actually is after the horizon
            ax.add_patch(Polygon(mm(poly), closed=True, fill=False, ec=C["act"], lw=1.5, ls="--"))
        ax.plot(mm(obj[:, 0]), mm(obj[:, 1]), c=C["plan"], lw=1.2)
        ax.plot(*mm(obj[-1, :2]), "o", c=C["plan"], ms=3)
        # tip: now (filled circle), planned path, actual path over the same horizon
        k = (S[:, 0] >= t) & (S[:, 0] <= T)
        ax.plot(mm(ee[:, 0]), mm(ee[:, 1]), c=C["ptip"], lw=2)
        ax.add_patch(Circle(mm(ee[-1]), 1e3 * TIP_R, fill=False, ec=C["ptip"], lw=1.5))
        ax.plot(mm(S[k, 4]), mm(S[k, 5]), c=C["tip"], lw=2)
        ax.add_patch(Circle(mm(a0[3:5]), 1e3 * TIP_R, fc=C["tip"], ec="none", alpha=0.9))
        ax.add_patch(Circle(mm(a1[3:5]), 1e3 * TIP_R, fill=False, ec=C["tip"], lw=1.5, ls="--"))
        if goal is not None:
            d = goal - a0[:2]
            d = d / (np.linalg.norm(d) + 1e-9)
            ax.annotate("", xy=mm(a0[:2] + 0.016 * d), xytext=mm(a0[:2]),
                        arrowprops=dict(arrowstyle="->", color="#1baf7a", lw=2))
        u = (goal - a0[:2]) / (np.linalg.norm(goal - a0[:2]) + 1e-9) if goal is not None else np.zeros(2)
        ax.set_title(f"t = {t - ts0:.1f} s   pin toward goal: planned {1e3 * (obj[-1, :2] - obj[0, :2]) @ u:+.1f} mm, "
                     f"actual {1e3 * (a1[:2] - a0[:2]) @ u:+.1f} mm", fontsize=8.5)
        cx, cy = mm(a0[:2])
        ax.set_xlim(cx - 28, cx + 28)
        ax.set_ylim(cy - 28, cy + 28)
        ax.set_aspect("equal")
        ax.grid(alpha=0.25)
        ax.set_facecolor("#fcfcfb")
        ax.tick_params(labelsize=7)
    for ax in np.ravel(axs)[len(pick):]:
        ax.axis("off")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h = [Patch(fc="#c3c2b7", ec=C["now"], label="pin now (tracked)"),
         Patch(fill=False, ec=C["plan"], lw=2, label="pin after 0.9 s: PLANNED"),
         Patch(fill=False, ec=C["act"], ls="--", label="pin after 0.9 s: ACTUAL"),
         Line2D([], [], marker="o", ls="", mfc=C["tip"], mec="none", ms=9, label="pusher tip now (3 mm radius)"),
         Line2D([], [], c=C["ptip"], lw=2, label="pusher path: PLANNED (circle = end)"),
         Line2D([], [], c=C["tip"], lw=2, label="pusher path: ACTUAL (dashed circle = end)"),
         Line2D([], [], c="#1baf7a", lw=2, label="direction to the pin's goal")]
    fig.legend(handles=h, loc="upper center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.985))
    fig.suptitle(f"{os.path.basename(run)} push {push}: what each C3+ plan predicts for the next 0.9 s vs what happened "
                 f"(top view, mm, zoomed on the pin)", fontsize=11, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=100)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshots", type=int, default=0, help="small multiples of n plans, zoomed on the pin")
    ap.add_argument("run", nargs="*")
    ap.add_argument("push", nargs="?", type=int)
    ap.add_argument("--stats", nargs="+")
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--t1", type=float, default=1e9)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--out", default="plan_vs_actual.png")
    a = ap.parse_args()
    if a.stats:
        stats(a.stats)
    elif a.snapshots:
        snapshots(a.run[0], int(a.run[1]), a.t0, a.t1, a.out, a.snapshots)
    else:
        plot(a.run[0], int(a.run[1]), a.t0, a.t1, a.out, a.every)


if __name__ == "__main__":
    main()
