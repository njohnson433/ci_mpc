#!/usr/bin/env python3
"""Storyboard of the propulsion artefact on one robot push (2026-11-24): top views of the pin at key moments.

Row 0: timeline of the push (pin distance to goal; phantom-stall shading; repositioning bands; markers at the moments).
Row 1: the logged C3+ plan at each moment: real pin + tip, planned pin after 0.9 s, planned tip path, exact physics of the
       plan's own inputs (replayed), real pin 0.9 s later; caption with the plan's tip force and table force on the pin.
Row 2: the same states re-planned by the honest stack (limit surface + exact-rollout states): its plan = its physics.

  PYTHONPATH=~/.local/ros_numpy1 python3 scripts/real/propulsion_storyboard.py [--push pinpush_1216/push_5]
      [--moments 63.7 76.8 77.3 79.6] [--out docs/figures/propulsion_storyboard.png]
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "sim", "multi_pin"))
import propulsion_budget as PB  # noqa: E402
from ci_mpc_planner.c3plus.c3plus import solve_lcp  # noqa: E402

INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
BLUE, PINK, GREEN, ORANGE, VIOLET = "#2a78d6", "#c8487a", "#1baf7a", "#eb6834", "#6250d6"
HALF = (0.0195, 0.005)
LS = ["pp.quasi_dynamic=True", "pp.ground_model=limit_surface", "pp.ls_v_nom=0.1", "c3.x_from_rollout=True", "admm=8"]


def yaw_q(q):
    return math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))


def pin_poly(x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    P = [(a * HALF[0], b * HALF[1]) for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1), (1, 1))]
    return np.array([(x + c * px - s * py, y + s * px + c * py) for px, py in P])


def x_of(bx, ee, tz):
    x = np.zeros(19)
    x[0:3] = [ee[0], ee[1], ee[2] - tz]
    x[3:7] = [math.cos(bx[2] / 2), 0, 0, math.sin(bx[2] / 2)]
    x[7:10] = [bx[0], bx[1], 0.005]
    return x


def solve(c, x, u_goal):
    """one C3+ solve from x: plan pin / tip path, exact rollout, tip force (sum of the tip pair's edge forces at knot 0),
    table force on the pin along the goal (mean over the horizon; 0 when the model has no table pairs)."""
    xg = c._goal_state(x)
    Q, R = c._costs(x, xg)
    _, plan = c._evaluate(x, Q, R, xg)
    L = c.fac.build(x)
    kinds = list(L.kinds)
    ie = kinds.index("ee")
    X, U, Lam = np.asarray(plan["X"]), np.asarray(plan["U"]), np.asarray(plan["Lam"])
    xr, phys = x.copy(), [x.copy()]
    for u in U:
        lt = solve_lcp(L.F, L.E @ xr + L.H @ u + L.c)
        xr = L.A @ xr + L.B @ u + L.D @ lt + L.d
        phys.append(xr.copy())
    phys = np.array(phys)
    ig = [4 * i + j for i, k in enumerate(kinds) if k == "ground" for j in range(4)]
    m, dt, IV = c.pp.m_obj, L.dt, slice(16, 18)
    ftab = float(np.mean([m * (L.D[IV][:, ig] @ Lam[k, ig]) / dt @ u_goal for k in range(len(U))])) if ig else 0.0
    # PROPULSION ARTEFACT per knot where the planned pin slides (|v| > 1 mm/s): Coulomb friction must oppose the motion
    # with mu N; the artefact is the friction the plan leaves out plus any forward push of the table:
    #     art_k = mu N_k + F_table,k . v_hat_k   (0 when the plan's table friction is physical)
    ie_c = list(range(4 * ie, 4 * ie + 4))
    art, fpl, fco, fti, Fg_v, Fe_v, vh_v = [], [], [], [], [], [], []
    for k in range(len(U)):
        v = (X[k + 1, 7:9] - X[k, 7:9]) / dt
        if not ig or np.linalg.norm(v) < 1e-3:
            continue
        vh = v / np.linalg.norm(v)
        Fg = m * (L.D[IV][:, ig] @ Lam[k, ig]) / dt
        Fe = m * (L.D[IV][:, ie_c] @ Lam[k, ie_c]) / dt
        N = float(np.sum(Lam[k, ig]))
        art.append(c.pp.mu_ground * N + float(Fg @ vh))
        fpl.append(-float(Fg @ vh))
        fco.append(c.pp.mu_ground * N)
        fti.append(float(Fe @ vh))
        Fg_v.append(Fg); Fe_v.append(Fe); vh_v.append(vh)
    sl = len(art) > 0
    A = dict(n_slide=len(art), art=float(np.median(art)) if sl else 0.0, fric_plan=float(np.median(fpl)) if sl else 0.0,
             fric_coul=float(np.median(fco)) if sl else 0.0, tip_along=float(np.median(fti)) if sl else 0.0,
             Fg=np.mean(Fg_v, axis=0) if sl else np.zeros(2), Fe=np.mean(Fe_v, axis=0) if sl else np.zeros(2),
             vh=(np.mean(vh_v, axis=0) / max(np.linalg.norm(np.mean(vh_v, axis=0)), 1e-9)) if sl else np.zeros(2))
    return dict(X=X, phys=phys, ftip=float(np.sum(Lam[0, 4 * ie:4 * ie + 4])), ftab=ftab, A=A, n_knots=len(U),
                plan=float((X[-1, 7:9] - X[0, 7:9]) @ u_goal), physv=float((phys[-1, 7:9] - x[7:9]) @ u_goal),
                tipv=float((X[-1, 0:2] - X[0, 0:2]) @ u_goal))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--push", default="pinpush_1216/push_5")
    ap.add_argument("--moments", type=float, nargs="+", default=[63.7, 76.8, 77.3, 79.6])
    ap.add_argument("--window", type=float, nargs=2, default=[60.0, 82.0])
    ap.add_argument("--out", default="docs/figures/propulsion_storyboard.png")
    a = ap.parse_args()
    pdir = os.path.join(os.path.expanduser("~/ci_mpc_runs/real/mpc_free"), a.push)
    D = [json.loads(l) for l in open(os.path.join(pdir, "dash.jsonl"))]
    S = [d for d in D if d["type"] == "state" and d["data"].get("box") and d["data"].get("ee")]
    t0 = S[0]["ts"]
    ts = np.array([d["ts"] - t0 for d in S])
    goal = np.array(S[0]["data"]["goal"][:2])
    tz = S[0]["data"]["table_z"]
    P = [d for d in D if d["type"] == "plan" and d["data"].get("obj")]
    pts = np.array([d["ts"] - t0 for d in P])
    pin = np.array([d["data"]["box"][:3] for d in S])
    tip = np.array([d["data"]["ee"][:3] for d in S])
    mode = [d["data"].get("cmd_mode", "") for d in S]

    def st_at(t):
        return int(np.clip(np.searchsorted(ts, t) - 1, 0, len(ts) - 1))

    cur, _ = PB.setup(os.path.join(pdir, "summary.json"))
    hon, _ = PB.setup(os.path.join(pdir, "summary.json"), 0.0, LS)
    for c in (cur, hon):
        c.reset_goal(goal, float(S[0]["data"]["goal"][2]))

    # phantom classification per logged C3 plan (planned > 2 mm, actual < 1 mm over 0.9 s), for the timeline
    ph_t = []
    for d, t in zip(P, pts):
        if d["data"].get("mode") != "c3" or not (a.window[0] - 1 <= t <= a.window[1]):
            continue
        k0, k1 = st_at(t), st_at(t + 0.9)
        u = goal - pin[k0, :2]
        u /= np.linalg.norm(u)
        obj = np.asarray(d["data"]["obj"])
        if (obj[-1, :2] - obj[0, :2]) @ u * 1e3 > 2 and (pin[k1, :2] - pin[k0, :2]) @ u * 1e3 < 1:
            ph_t.append(t)

    # artefact value for every logged C3 solve in the window (replayed through the run's planner)
    art_t, art_v = [], []
    for d, t in zip(P, pts):
        if d["data"].get("mode") != "c3" or not (a.window[0] <= t <= a.window[1]):
            continue
        k = st_at(t)
        bx, ee = S[k]["data"]["box"], S[k]["data"]["ee"]
        u = goal - np.array(bx[:2])
        u /= np.linalg.norm(u)
        try:
            r = solve(cur, x_of(bx, ee, tz), u)
        except Exception:                                        # noqa: BLE001
            continue
        art_t.append(t)
        art_v.append(1e3 * r["A"]["art"] if r["A"]["n_slide"] else np.nan)
    art_t, art_v = np.array(art_t), np.array(art_v)
    print(f"artefact strip: {len(art_t)} solves, median {np.nanmedian(art_v):.1f} mN", flush=True)
    moments = []
    for tm in a.moments:
        j = int(np.argmin(np.abs(pts - tm)))
        d, t = P[j], pts[j]
        k = st_at(t)
        bx, ee = S[k]["data"]["box"], S[k]["data"]["ee"]
        u = goal - np.array(bx[:2])
        u /= np.linalg.norm(u)
        x = x_of(bx, ee, tz)
        r_cur = solve(cur, x, u)
        r_hon = solve(hon, x, u)
        k9 = st_at(t + 0.9)
        rel = np.array(ee[:2]) - np.array(bx[:2])
        cands = d["data"].get("cands") or []
        tgt = [cd for cd in cands if cd[2] == "target"]
        moments.append(dict(t=t, mode=d["data"].get("mode"), reason=d["data"].get("reason", ""), bx=bx, ee=ee, u=u,
                            cur=r_cur, hon=r_hon, real9=pin[k9], along=1e3 * rel @ u,
                            side=1e3 * (rel[0] * -u[1] + rel[1] * u[0]), cands=cands, tgt=tgt[0] if tgt else None,
                            logged_obj=np.asarray(d["data"]["obj"]), logged_ee=np.asarray(d["data"]["ee"])))
        print(f"t {t:.2f} {d['data'].get('mode')} plan {1e3 * r_cur['plan']:+.1f} phys {1e3 * r_cur['physv']:+.2f} "
              f"tip force {1e3 * r_cur['ftip']:.1f} mN table {1e3 * r_cur['ftab']:+.1f} mN | honest plan {1e3 * r_hon['plan']:+.1f} "
              f"phys {1e3 * r_hon['physv']:+.1f} tip {1e3 * r_hon['tipv']:+.1f}", flush=True)
    # repositioning target: what each planner predicts from there
    for mo in moments:
        if mo["tgt"] is not None:
            xt = x_of(mo["bx"], [mo["tgt"][0], mo["tgt"][1], 0.0110 + tz], tz)
            mo["tgt_cur"] = solve(cur, xt, mo["u"])
            mo["tgt_hon"] = solve(hon, xt, mo["u"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2})
    n = len(moments)
    fig = plt.figure(figsize=(4.8 * n, 20.5), facecolor=SURF)
    gs = fig.add_gridspec(5, n, height_ratios=[0.8, 0.55, 1.6, 0.6, 1.6], hspace=0.35, wspace=0.22, top=0.87, bottom=0.06,
                          left=0.05, right=0.985)
    fig.suptitle(f"The propulsion artefact on the robot: {a.push.replace('/', ' ')} (timed out after 120 s)",
                 x=0.05, ha="left", fontsize=16, fontweight="bold")
    fig.text(0.05, 0.925, "Black = real pin now, orange ring = real tip.   Pink = planned tip path (what the robot executes).   "
             "Blue = where the plan says the pin will be in 0.9 s.\nArrows on the pin: red = the plan's table force, pink = the plan's tip force, grey = the friction a sliding pin really gets (mu N, against the motion).\nGreen dashed = what the plan's own tip commands really do "
             "(exact physics, same model).   Black dotted = where the real pin actually was 0.9 s later.",
             fontsize=10.5, color=INK2, va="top")

    # timeline
    ax = fig.add_subplot(gs[0, :])
    w = (ts >= a.window[0]) & (ts <= a.window[1])
    dist = 1e3 * np.linalg.norm(pin[:, :2] - goal, axis=1)
    for t in ph_t:
        ax.axvspan(t, t + 0.13, color=BLUE, alpha=0.13, lw=0)
    rep = np.array([m_ != "c3" for m_ in mode])
    i = 0
    while i < len(ts):
        if rep[i] and w[i]:
            j = i
            while j < len(ts) and rep[j]:
                j += 1
            ax.axvspan(ts[i], ts[min(j, len(ts) - 1)], color=MUTED, alpha=0.25, lw=0)
            i = j
        i += 1
    ax.plot(ts[w], dist[w], color=INK, lw=2)
    gap_tip = 1e3 * np.linalg.norm(tip[:, :2] - pin[:, :2], axis=1)
    ax.plot(ts[w], gap_tip[w], color=ORANGE, lw=1.2, alpha=0.8)
    for idx, mo in enumerate(moments, 1):
        ax.axvline(mo["t"], color=INK2, lw=1, ls=":")
        ax.text(mo["t"], ax.get_ylim()[1] if False else max(dist[w].max(), gap_tip[w].max()) * 1.02, f" {idx}",
                fontsize=12, fontweight="bold", va="bottom")
    ax.set_xlim(*a.window)
    ax.tick_params(labelbottom=False)
    ax.set_ylabel("distance [mm]")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=GRID, lw=0.6)
    ax.text(a.window[0] + 0.2, dist[w].max() * 0.55, "pin -> goal", color=INK, fontsize=9.5, fontweight="bold")
    ax.text(a.window[0] + 0.2, gap_tip[w].min() + 3, "tip -> pin centre", color=ORANGE, fontsize=9.5, fontweight="bold")
    ax.set_title(f"Timeline. Blue shading = phantom solves ({len(ph_t)} of the C3 solves here: plan predicts > 2 mm, pin moves "
                 f"< 1 mm). Grey = repositioning. In {a.window[1] - a.window[0]:.0f} s the pin gets no closer to the goal.",
                 loc="left", fontsize=11)

    # artefact strip
    mumg = 1e3 * cur.pp.mu_ground * cur.pp.m_obj * 9.81
    axa = fig.add_subplot(gs[1, :], sharex=ax)
    axa.axhline(mumg, color=INK2, lw=1, ls="--")
    axa.text(a.window[1], mumg + 4, f"mu m g = {mumg:.0f} mN: all the friction is missing", ha="right", fontsize=8.5,
             color=INK2)
    axa.vlines(art_t, 0, np.nan_to_num(art_v), color="#d03b3b", lw=1.3)
    axa.plot(art_t, art_v, "o", color="#d03b3b", ms=3)
    for mo in moments:
        axa.axvline(mo["t"], color=INK2, lw=1, ls=":")
    axa.set_ylim(0, mumg * 1.35)
    axa.set_ylabel("artefact [mN]")
    axa.set_xlabel("time in the push [s]")
    axa.spines[["top", "right"]].set_visible(False)
    axa.grid(color=GRID, lw=0.6)
    axa.set_title("Propulsion artefact per C3 solve = friction the plan leaves out on the knots where its pin slides "
                  "(mu N + table force along the motion; physical plan = 0). Gaps = solves where the plan has the pin static.",
                  loc="left", fontsize=10.5)

    def panel(axp, mo, r, honest):
        axp.set_facecolor(SURF)
        bx = mo["bx"]
        cx, cy = bx[0], bx[1]
        span = 0.030
        axp.set_xlim(1e3 * (cx - span), 1e3 * (cx + span))
        axp.set_ylim(1e3 * (cy - span), 1e3 * (cy + span))
        axp.set_aspect("equal")
        axp.grid(color=GRID, lw=0.5)
        axp.tick_params(labelsize=7, colors=MUTED)
        for s_ in axp.spines.values():
            s_.set_color(GRID)
        M = lambda p: 1e3 * np.asarray(p)  # noqa: E731
        # goal direction arrow from the pin centre
        gx, gy = M([cx, cy]) + 18 * mo["u"]
        axp.add_patch(FancyArrowPatch(M([cx, cy]) + 11 * mo["u"], (gx, gy), arrowstyle="-|>", mutation_scale=12,
                                      color=VIOLET, lw=1.6))
        axp.text(gx + 1.2 * mo["u"][0], gy + 1.2 * mo["u"][1], "goal", color=VIOLET, fontsize=8, ha="center", va="center")
        # real pin now
        pp = M(pin_poly(cx, cy, bx[2]))
        axp.fill(pp[:, 0], pp[:, 1], color=INK, alpha=0.09)
        axp.plot(pp[:, 0], pp[:, 1], color=INK, lw=2)
        # real pin 0.9 s later
        q = M(pin_poly(*mo["real9"]))
        axp.plot(q[:, 0], q[:, 1], color=INK, lw=1.4, ls=":")
        # exact physics of this plan
        f = r["phys"][-1]
        g = M(pin_poly(f[7], f[8], yaw_q(f[3:7] / np.linalg.norm(f[3:7]))))
        axp.plot(g[:, 0], g[:, 1], color=GREEN, lw=2.2, ls=(0, (5, 3)))
        # plan: pin after 0.9 s + arrow
        X = r["X"]
        b = M(pin_poly(X[-1, 7], X[-1, 8], yaw_q(X[-1, 3:7] / np.linalg.norm(X[-1, 3:7]))))
        axp.plot(b[:, 0], b[:, 1], color=BLUE, lw=2.2)
        if np.linalg.norm(X[-1, 7:9] - X[0, 7:9]) > 5e-4:
            axp.add_patch(FancyArrowPatch(M(X[0, 7:9]), M(X[-1, 7:9]), arrowstyle="-|>", mutation_scale=12, color=BLUE, lw=2))
        # planned tip path + real tip
        axp.plot(M(X[:, 0]), M(X[:, 1]), color=PINK, lw=2.6)
        axp.plot(M(X[-1, 0]), M(X[-1, 1]), "o", color=PINK, ms=5)
        axp.add_patch(plt.Circle(M(mo["ee"][:2]), 3.0, fill=False, color=ORANGE, lw=2))
        # forces on the pin (mean over the sliding knots): plan's table force, plan's tip force, Coulomb friction
        A_ = r.get("A", {})
        if not honest and A_.get("n_slide", 0):
            sc = 0.16                                            # mm per mN
            c0 = M([cx, cy])
            for vec, col, lab in ((-A_["fric_coul"] * A_["vh"], MUTED, "real friction"),
                                  (A_["Fg"], "#d03b3b", "plan: table"), (A_["Fe"], PINK, "plan: tip")):
                vv = 1e3 * np.asarray(vec) * sc
                if np.linalg.norm(vv) < 0.4:
                    axp.plot(*c0, "o", color=col, ms=5)
                    continue
                axp.add_patch(FancyArrowPatch(c0, c0 + vv, arrowstyle="-|>", mutation_scale=13, color=col, lw=2.4))
        # repositioning candidates
        if not honest and mo["tgt"] is not None:
            for cd in mo["cands"]:
                if cd[2] in ("new", "target"):
                    axp.plot(1e3 * cd[0], 1e3 * cd[1], "s", ms=7 if cd[2] == "target" else 4,
                             mfc="none" if cd[2] != "target" else VIOLET, mec=VIOLET, mew=1.4)
            axp.annotate("chosen\nreposition spot", (1e3 * mo["tgt"][0], 1e3 * mo["tgt"][1]), xytext=(8, -18),
                         textcoords="offset points", fontsize=7.5, color=VIOLET)

    titles_cur = []
    for idx, mo in enumerate(moments):
        r = mo["cur"]
        cs = -mo["along"] / max(math.hypot(mo["along"], mo["side"]), 1e-9)       # +1 = directly behind (goal side opposite)
        where = "behind" if cs > 0.7 else ("in front of" if cs < -0.3 else "beside")
        head = f"{idx + 1}   t = {mo['t']:.1f} s, tip {where} the pin"
        A_ = r["A"]
        cap = (f"PROPULSION ARTEFACT: {1e3 * A_['art']:.0f} mN of friction missing\n"
               f"   (pin slides in {A_['n_slide']}/{r['n_knots']} knots; plan's friction against it {1e3 * A_['fric_plan']:+.1f} mN,\n"
               f"   Coulomb {1e3 * A_['fric_coul']:.0f} mN; plan's tip force along it {1e3 * A_['tip_along']:+.1f} mN)\n"
               f"plan: pin {1e3 * r['plan']:+.1f} mm toward the goal\n"
               f"physics of this plan: {1e3 * r['physv']:+.1f} mm\nreal pin after 0.9 s: "
               f"{1e3 * float((mo['real9'][:2] - np.array(mo['bx'][:2])) @ mo['u']):+.1f} mm")
        if mo["tgt"] is not None and "tgt_cur" in mo:
            cap += (f"\nREPOSITION: progress rule fired. From the chosen spot\nthe plan predicts {1e3 * mo['tgt_cur']['plan']:+.1f} mm, "
                    f"its physics {1e3 * mo['tgt_cur']['physv']:+.1f} mm,\nthe honest planner {1e3 * mo['tgt_hon']['plan']:+.1f} mm")
        axp = fig.add_subplot(gs[2, idx])
        panel(axp, mo, r, False)
        axp.set_title(head, loc="left", fontsize=11, fontweight="bold")
        axp.text(0.0, -0.05, cap, transform=axp.transAxes, va="top", fontsize=9, color=INK)
        titles_cur.append(head)
    for idx, mo in enumerate(moments):
        r = mo["hon"]
        axp = fig.add_subplot(gs[4, idx])
        panel(axp, mo, r, True)
        axp.set_title(f"{idx + 1}   same state, honest planner", loc="left", fontsize=11, fontweight="bold", color=BLUE)
        verdict = ("tip drives into the pin, pin follows" if r["plan"] > 1e-3 else
                   "no push possible from here: 0 progress\n(the cost now says: reposition behind)")
        cap = (f"plan: pin {1e3 * r['plan']:+.1f} mm, tip {1e3 * r['tipv']:+.1f} mm toward the goal\n"
               f"physics of this plan: {1e3 * r['physv']:+.1f} mm (equal by construction)\n{verdict}")
        axp.text(0.0, -0.05, cap, transform=axp.transAxes, va="top", fontsize=9, color=INK)
    axs_ = fig.add_subplot(gs[3, :])
    axs_.axis("off")
    axs_.text(0.0, 0.05, "Row above: the logged C3+ plan (current planner, as run on the robot).\nRow below: the same "
              "robot state re-planned offline with the honest planner (not executed on the robot).",
              fontsize=11.5, color=INK2, fontweight="bold", va="bottom", transform=axs_.transAxes)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=130, facecolor=SURF)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
