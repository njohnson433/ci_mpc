#!/usr/bin/env python3
"""Figure: how the propulsion artefact leads to bad plans, bad decisions and stalled pushes (2026-11-24).

  A  plan: the tip force each plan applies vs the pin travel it predicts (replayed robot plans; the real pin needs mu m g)
  B  decisions: planned vs actual pin travel by tip side (behind / oblique / beside / in front), all logged C3 plans
  C  execution: per push, share of near-pin C3 time in phantom stalls vs the push outcome
  D  removal test: push_env closed loop, robot stack vs honest stack, ForceAdapt off / on (honest_check.json)

  PYTHONPATH=~/.local/ros_numpy1 python3 scripts/real/propulsion_chain_figure.py [--replay N] [--out ...]
Replayed forces are cached in ~/ci_mpc_runs/rl/propulsion_force_replay.npz (--refresh to recompute).
"""
import argparse
import collections
import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "sim", "multi_pin"))
import plan_vs_actual as PVA  # noqa: E402
import propulsion_figure as PF  # noqa: E402

INK, INK2, MUTED, GRID, AXIS, SURF = PF.INK, PF.INK2, PF.MUTED, PF.GRID, PF.AXIS, PF.SURF
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
RUNS = os.path.expanduser("~/ci_mpc_runs/real/mpc_free")
REPLAY_PUSHES = ["pinpush_1216/push_5", "pinpush_1257/push_4", "pinpush_1335/push_7", "pinpush_1549/push_1",
                 "pinpush_1549/push_3", "pinpush_1607/push_1", "pinpush_1619/push_1", "pinpush_1619/push_2",
                 "pinpush_1640_2/push_1", "pinpush_1658/push_1", "pinpush_1658/push_3", "pinpush_1749/push_1",
                 "pinpush_1749/push_4"]
CACHE = os.path.expanduser("~/ci_mpc_runs/rl/propulsion_force_replay.npz")


def replay_forces(per_push):
    """Replay logged C3 states (tip within 6 mm of the pin) through each run's planner: planned tip normal force at knot 0
    (sum of the tip pair's edge forces), planned pin travel over the horizon along pin -> goal, exact rollout travel."""
    import propulsion_budget as PB
    from ci_mpc_planner.c3plus.c3plus import solve_lcp
    F, P, X = [], [], []
    for rel in REPLAY_PUSHES:
        pdir = os.path.join(RUNS, rel)
        if not os.path.exists(os.path.join(pdir, "dash.jsonl")):
            continue
        D = [json.loads(l) for l in open(os.path.join(pdir, "dash.jsonl"))]
        S = [d for d in D if d["type"] == "state" and d["data"].get("box") and d["data"].get("ee")]
        ts = np.array([d["ts"] for d in S])
        goal = S[0]["data"]["goal"]
        tz = S[0]["data"]["table_z"]
        plans = [d for d in D if d["type"] == "plan" and d["data"].get("mode") == "c3"]
        c, _ = PB.setup(os.path.join(pdir, "summary.json"))
        c.reset_goal(np.array(goal[:2]), float(goal[2]))
        n = 0
        for pl in plans[::max(1, len(plans) // (2 * per_push))]:
            if n >= per_push:
                break
            k = int(np.searchsorted(ts, pl["ts"]) - 1)
            if k < 0:
                continue
            sd = S[k]["data"]
            bx, ee = sd["box"], sd["ee"]
            st = dict(x=bx[0], y=bx[1], yaw=bx[2], ex=ee[0], ey=ee[1])
            c_, s_ = math.cos(bx[2]), math.sin(bx[2])
            dx, dy = ee[0] - bx[0], ee[1] - bx[1]
            qx, qy = abs(c_ * dx + s_ * dy) - 0.0195, abs(-s_ * dx + c_ * dy) - 0.005
            gp = math.hypot(max(qx, 0), max(qy, 0)) + min(max(qx, qy), 0) - 0.003
            if gp > 0.006:
                continue
            x = np.zeros(19)
            x[0:3] = [ee[0], ee[1], ee[2] - tz]
            x[3:7] = [math.cos(bx[2] / 2), 0, 0, math.sin(bx[2] / 2)]
            x[7:10] = [bx[0], bx[1], 0.005]
            u = np.array(goal[:2]) - np.array(bx[:2])
            if np.linalg.norm(u) < 2e-3:
                continue
            u /= np.linalg.norm(u)
            try:
                xg = c._goal_state(x)
                Q, R = c._costs(x, xg)
                _, plan = c._evaluate(x, Q, R, xg)
            except Exception:                                    # noqa: BLE001
                continue
            if not plan.get("ok"):
                continue
            L = c.fac.build(x)
            ie = list(L.kinds).index("ee")
            Lam = np.asarray(plan["Lam"])
            Xp = np.asarray(plan["X"])
            xr = x.copy()
            for uk in np.asarray(plan["U"]):
                lt = solve_lcp(L.F, L.E @ xr + L.H @ uk + L.c)
                xr = L.A @ xr + L.B @ uk + L.D @ lt + L.d
            F.append(float(np.sum(Lam[0, 4 * ie:4 * ie + 4])))
            P.append(float((Xp[-1, 7:9] - Xp[0, 7:9]) @ u))
            X.append(float((xr[7:9] - x[7:9]) @ u))
            n += 1
        print(f"{rel}: {n} plans", flush=True)
    return np.array(F), np.array(P), np.array(X)


def log_rows():
    rows, per = [], []
    for run in sorted(glob.glob(os.path.join(RUNS, "pinpush_*"))):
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
            dur = np.minimum(np.diff(np.r_[ts, ts[-1] + 0.15]), 0.5)
            ph = near = 0.0
            for r, d in zip(R, dur):
                a0 = PVA.at(S, r["t"])
                v = a0[3:5] - a0[:2]
                side = float(-v @ r["u"] / (np.linalg.norm(v) + 1e-9))
                pp, ap = 1e3 * r["plan_pin"] @ r["u"], 1e3 * r["act_pin"] @ r["u"]
                rows.append((pp, ap, 1e3 * r["gap"], side))
                if r["gap"] < 0.006:
                    near += d
                    ph += d * (pp > 2 and ap < 1)
            if near > 2.0:
                per.append(dict(ok=PF.outcome(pdir), share=ph / near, t=S[-1, 0] - S[0, 0]))
    return np.array(rows), per


def style(ax):
    PF.style(ax)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", type=int, default=25, help="plans per replayed push")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--out", default="docs/figures/propulsion_chain.png")
    a = ap.parse_args()
    if a.refresh or not os.path.exists(CACHE):
        F, P, X = replay_forces(a.replay)
        np.savez(CACHE, F=F, P=P, X=X)
    z = np.load(CACHE)
    F, P, X = z["F"], z["P"], z["X"]
    rows, per = log_rows()
    H = json.load(open(os.path.expanduser("~/ci_mpc_runs/rl/honest_check.json")))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9.5, "text.color": INK, "axes.labelcolor": INK2})
    fig, axs = plt.subplots(2, 2, figsize=(13.5, 10), facecolor=SURF)
    fig.subplots_adjust(hspace=0.5, wspace=0.28, top=0.84, bottom=0.08, left=0.07, right=0.97)
    fig.suptitle("From the propulsion artefact to failed pushes", x=0.07, ha="left", fontsize=15, fontweight="bold")
    fig.text(0.07, 0.905, "1 the plan assumes almost no force is needed  ->  2 so it cannot tell good tip positions from "
             "useless ones  ->  3 executions stall  ->  4 removing the artefact fixes most of it", fontsize=10, color=INK2)
    mumg = 1e3 * 0.46 * 0.0226 * 9.81

    # A: planned tip force vs planned pin travel
    ax = axs[0, 0]
    style(ax)
    f = np.maximum(1e3 * F, 0.01)
    ax.axvspan(mumg, 1e4, color="#f0efec", lw=0)
    ax.axvline(mumg, color=INK2, lw=1.2, ls="--")
    ax.text(mumg * 1.15, 21, f"real pin moves only\nabove mu m g = {mumg:.0f} mN", fontsize=8.5, color=INK2, va="top")
    ax.scatter(f, P * 1e3, s=14, color=BLUE, alpha=0.55, lw=0, label="C3+ plan")
    ax.scatter(f, X * 1e3, s=14, color=ORANGE, alpha=0.55, lw=0, label="exact physics of the same plan")
    ax.set_xscale("log")
    ax.set_xlim(0.01, 1000)
    ax.set_ylim(-3, 22)
    ax.set_xlabel("planned tip force on the pin at the first step [mN] (log; 0 drawn at 0.01)")
    ax.set_ylabel("pin travel over the 0.9 s horizon [mm]")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title(f"1  Plans expect the pin to move with almost no force\n{len(F)} replayed robot plans near the pin: median "
                 f"tip force {np.median(1e3 * F):.1f} mN, {np.mean(1e3 * F < mumg):.0%} below mu m g",
                 loc="left", fontsize=10.5)

    # B: by side
    ax = axs[0, 1]
    style(ax)
    pp, apin, gap, side = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
    near = gap < 6
    bins = [("behind", side > 0.7), ("oblique", (side >= 0.3) & (side <= 0.7)), ("beside", (side >= -0.3) & (side < 0.3)),
            ("in front", side < -0.3)]
    xs = np.arange(len(bins))
    pm = [np.median(pp[near & m]) for _, m in bins]
    am = [np.median(apin[near & m]) for _, m in bins]
    ns = [int((near & m).sum()) for _, m in bins]
    ax.bar(xs - 0.19, pm, width=0.36, color=BLUE, edgecolor=SURF, lw=2, label="plan: pin travel")
    ax.bar(xs + 0.19, am, width=0.36, color=ORANGE, edgecolor=SURF, lw=2, label="actual pin travel")
    for i in range(len(bins)):
        ax.text(i - 0.19, pm[i] + 0.12, f"{pm[i]:.1f}", ha="center", fontsize=8.5)
        ax.text(i + 0.19, max(am[i], 0) + 0.12, f"{am[i]:.2f}", ha="center", fontsize=8.5)
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"tip {b}\n(n {n:,})" for (b, _), n in zip(bins, ns)])
    ax.set_ylabel("pin travel per 0.9 s, median [mm]")
    ax.set_ylim(-0.5, 6.4)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("2  So the plan rates every tip position about the same\nonly from behind can the tip move the pin, yet the "
                 "plan predicts\n4-5 mm from every side", loc="left", fontsize=10.5)

    # C: per push stall share vs outcome
    ax = axs[1, 0]
    style(ax)
    sh = np.array([r["share"] for r in per])
    ok = np.array([r["ok"] for r in per], dtype=object)
    tt = np.array([r["t"] for r in per])
    edges = [0, 0.5, 0.7, 0.85, 1.01]
    labs, succ, tmed, nn = [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (sh >= lo) & (sh < hi) & np.array([o is not None for o in ok])
        if m.sum() < 5:
            continue
        labs.append(f"{100 * lo:.0f}-{min(100, 100 * hi):.0f} %")
        succ.append(np.mean([o is True for o in ok[m]]))
        tmed.append(np.median(tt[m & np.array([o is True for o in ok])]) if np.any(m & np.array([o is True for o in ok])) else np.nan)
        nn.append(int(m.sum()))
    xb = np.arange(len(labs))
    ax.bar(xb, succ, width=0.6, color=AQUA, edgecolor=SURF, lw=2)
    for i in range(len(labs)):
        ax.text(i, succ[i] + 0.02, f"{succ[i]:.0%}\nn {nn[i]}, t {tmed[i]:.0f} s", ha="center", fontsize=8.5)
    ax.set_xticks(xb)
    ax.set_xticklabels(labs)
    ax.set_ylim(0, 1.15)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("share of the push's near-pin C3 time spent in phantom stalls")
    ax.set_ylabel("pushes that succeeded")
    ax.grid(axis="x", visible=False)
    ax.set_title("3  The more a push stalls on phantom plans, the worse it ends (correlation)\n"
                 f"{len(per)} robot pushes (neighbour-guard stops excluded); t = median time of successes",
                 loc="left", fontsize=10.5)

    # D: removal test
    ax = axs[1, 1]
    style(ax)
    V = ["S  robot model, ffa off", "S  robot model, ffa on", "SL limit surface + rollout, ffa off", "SL limit surface + rollout, ffa on"]
    lab = ["current planner", "current planner\n+ ForceAdapt", "honest planner\n(artefact removed)", "honest planner\n+ ForceAdapt"]
    rng = np.random.default_rng(0)
    vals, lo_, hi_ = [], [], []
    for v in V:
        s_ = np.array([float(r["success"]) for r in H if r["v"] == v and r.get("stop") != "error"])
        bs = [s_[rng.integers(0, len(s_), len(s_))].mean() for _ in range(3000)]
        vals.append(s_.mean())
        lo_.append(s_.mean() - np.percentile(bs, 2.5))
        hi_.append(np.percentile(bs, 97.5) - s_.mean())
    cols = [MUTED, MUTED, BLUE, BLUE]
    ax.bar(range(4), vals, width=0.6, color=cols, edgecolor=SURF, lw=2, yerr=[lo_, hi_], ecolor=INK2, capsize=4)
    for i, v in enumerate(vals):
        ax.text(i, v + hi_[i] + 0.03, f"{v:.0%}", ha="center", fontsize=10, fontweight="bold")
    ax.set_xticks(range(4))
    ax.set_xticklabels(lab, fontsize=8.5)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylabel("push success (push_env)")
    ax.grid(axis="x", visible=False)
    ax.set_title("4  Remove the artefact and pushing works without ForceAdapt\n41 logged robot push starts x 2 seeds, "
                 "same simulated\nplant, 95 % bootstrap CI", loc="left", fontsize=10.5)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=150, facecolor=SURF)
    print("A: n", len(F), "median force mN", round(float(np.median(1e3 * F)), 2), "share < mumg", float(np.mean(1e3 * F < mumg)),
          "plan travel med", round(float(np.median(1e3 * P)), 2), "exact med", round(float(np.median(1e3 * X)), 3))
    print("B:", list(zip([b for b, _ in bins], np.round(pm, 2), np.round(am, 2), ns)))
    print("C:", list(zip(labs, np.round(succ, 2), nn, np.round(tmed, 1))))
    print("D:", np.round(vals, 3))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
