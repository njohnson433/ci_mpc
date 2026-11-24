#!/usr/bin/env python3
"""Video of the propulsion artefact on a logged robot push (2026-11-24): wrist RGB camera + top view + artefact strip.

Left: wrist camera (frames synced by the run's <cam>.avi.frames.csv wall stamps to dash.jsonl).
Right: top view of the real pin (black) and tip (orange), the current C3+ plan (blue pin after 0.9 s, pink tip path)
and the exact physics of that plan's own inputs (green dashed). Big numbers: plan / physics / real pin travel per
0.9 s, and the missing friction (propulsion artefact) of the current plan.
Bottom: pin distance to goal and the artefact per solve, with a cursor.
Every C3 solve in the window is replayed through the run's planner (as propulsion_storyboard.py).

  PYTHONPATH=~/.local/ros_numpy1 python3 scripts/real/propulsion_video.py [--push pinpush_1216/push_5]
      [--window 60 82] [--speed 2] [--cam cam_camera_1] [--out docs/figures/propulsion_1216_p5.mp4]
"""
import argparse
import csv
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import propulsion_storyboard as SB  # noqa: E402
import propulsion_budget as PB  # noqa: E402
import propulsion_costs as PC  # noqa: E402

INK, INK2, MUTED, GRID, SURF = SB.INK, SB.INK2, SB.MUTED, SB.GRID, SB.SURF
BLUE, PINK, GREEN, ORANGE, RED = SB.BLUE, SB.PINK, SB.GREEN, SB.ORANGE, "#d03b3b"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--push", default="pinpush_1216/push_5")
    ap.add_argument("--window", type=float, nargs=2, default=[60.0, 82.0])
    ap.add_argument("--speed", type=float, default=2.0)
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--cam", default="cam_camera_1")
    ap.add_argument("--out", default="docs/figures/propulsion_1216_p5.mp4")
    a = ap.parse_args()
    root = os.path.expanduser("~/ci_mpc_runs/real/mpc_free")
    pdir = os.path.join(root, a.push)
    rdir = os.path.dirname(pdir)
    D = [json.loads(l) for l in open(os.path.join(pdir, "dash.jsonl"))]
    S = [d for d in D if d["type"] == "state" and d["data"].get("box") and d["data"].get("ee")]
    t0w = S[0]["ts"]
    ts = np.array([d["ts"] - t0w for d in S])
    goal = np.array(S[0]["data"]["goal"][:2])
    tz = S[0]["data"]["table_z"]
    pin = np.array([d["data"]["box"][:3] for d in S])
    tip = np.array([d["data"]["ee"][:3] for d in S])
    mode = [d["data"].get("cmd_mode", "") for d in S]
    st_at = lambda t: int(np.clip(np.searchsorted(ts, t) - 1, 0, len(ts) - 1))  # noqa: E731

    cur, _ = PB.setup(os.path.join(pdir, "summary.json"))
    cur.reset_goal(goal, float(S[0]["data"]["goal"][2]))
    sol = []
    for d in D:
        if d["type"] != "plan" or d["data"].get("mode") != "c3":
            continue
        t = d["ts"] - t0w
        if not (a.window[0] - 1 <= t <= a.window[1]):
            continue
        k = st_at(t)
        bx, ee = S[k]["data"]["box"], S[k]["data"]["ee"]
        u = goal - np.array(bx[:2])
        u /= np.linalg.norm(u)
        try:
            r = SB.solve(cur, SB.x_of(bx, ee, tz), u)
        except Exception:                                        # noqa: BLE001
            continue
        k9 = st_at(t + 0.9)
        r.update(t=t, u=u, real=float((pin[k9, :2] - pin[k, :2]) @ u))
        try:
            r["cost"] = PC.cost_info(cur, SB.x_of(bx, ee, tz), u)
        except Exception:                                        # noqa: BLE001
            r["cost"] = None
        sol.append(r)
    print(f"{len(sol)} solves replayed", flush=True)
    sol_t = np.array([r["t"] for r in sol])
    art = np.array([1e3 * r["A"]["art"] if r["A"]["n_slide"] else np.nan for r in sol])

    rows = list(csv.DictReader(open(os.path.join(rdir, a.cam + ".avi.frames.csv"))))
    cw = np.array([float(r["wall"]) for r in rows]) - t0w
    cap = __import__("cv2").VideoCapture(os.path.join(rdir, a.cam + ".mp4"))

    def frame_at(t):
        i = int(np.argmin(np.abs(cw - t)))
        cap.set(1, i)
        ok, im = cap.read()
        return im[:, :, ::-1] if ok else None

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": INK})
    W, H, dpi = 1920, 1080, 100
    fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi, facecolor=SURF)
    gs = fig.add_gridspec(3, 2, height_ratios=[3.2, 0.55, 0.55], width_ratios=[1.3, 1], hspace=0.18, wspace=0.06,
                          left=0.05, right=0.86, top=0.93, bottom=0.06)
    axc = fig.add_subplot(gs[0, 0])
    axt = fig.add_subplot(gs[0, 1])
    axd = fig.add_subplot(gs[1, :])
    axa = fig.add_subplot(gs[2, :], sharex=axd)
    fig.text(0.035, 0.955, f"Propulsion artefact -> stall\n{a.push.replace('/', ' ')}, real robot, {a.speed:g}x speed",
             fontsize=15, fontweight="bold")
    mumg = 1e3 * cur.pp.mu_ground * cur.pp.m_obj * 9.81
    # static strips
    w = (ts >= a.window[0]) & (ts <= a.window[1])
    dist = 1e3 * np.linalg.norm(pin[:, :2] - goal, axis=1)
    rep = np.array([m_ != "c3" for m_ in mode])
    for ax_ in (axd, axa):
        ax_.set_facecolor(SURF)
        ax_.spines[["top", "right"]].set_visible(False)
        ax_.grid(color=GRID, lw=0.6)
        ax_.fill_between(ts[w], 0, 1, where=rep[w], transform=ax_.get_xaxis_transform(), color=MUTED, alpha=0.2, lw=0)
    axd.plot(ts[w], dist[w], color=INK, lw=2.2)
    axd.set_ylabel("pin to\ngoal [mm]", fontsize=10)
    axd.tick_params(labelbottom=False)
    axd.set_ylim(0, max(dist[w].max() * 1.15, 5))
    axa.vlines(sol_t, 0, np.nan_to_num(art), color=RED, lw=1.4)
    axa.axhline(mumg, color=INK2, lw=1, ls="--")
    axa.text(a.window[0] + 0.1, mumg * 1.08, f"all friction missing ({mumg:.0f} mN)", fontsize=9, color=INK2)
    axa.set_ylim(0, mumg * 1.45)
    axa.set_ylabel("missing\nfriction [mN]", fontsize=10)
    axa.set_xlim(*a.window)
    axa.set_xlabel("time in the push [s]   (grey = repositioning)", fontsize=10)
    cur_d = axd.axvline(a.window[0], color=ORANGE, lw=2)
    cur_a = axa.axvline(a.window[0], color=ORANGE, lw=2)
    axc.axis("off")
    im_art = axc.imshow(np.zeros((530, 848, 3), np.uint8))
    tcam = axc.text(0.01, 0.97, "", transform=axc.transAxes, color="white", fontsize=14, fontweight="bold", va="top",
                    bbox=dict(facecolor="black", alpha=0.45, lw=0, pad=4))

    # cost inset (log scale): planner's objective and true cost, chosen plan vs best physical push
    axk = fig.add_axes([0.875, 0.42, 0.105, 0.2])

    def human(v):
        return f"{v / 1e6:.1f}M" if v >= 1e6 else (f"{v / 1e3:.1f}k" if v >= 1e3 else f"{v:.0f}")

    def draw_cost(cst):
        axk.clear()
        axk.set_facecolor(SURF)
        axk.set_yscale("log")
        axk.set_ylim(1e3, 3e8)
        axk.set_title("cost (log)", fontsize=10, loc="left")
        axk.spines[["top", "right"]].set_visible(False)
        axk.tick_params(labelsize=8)
        axk.set_xticks([0.5, 3.0])
        axk.set_xticklabels(["planner's\nobjective", "true\ncost"], fontsize=9)
        if cst is None:
            return
        bars = [(0, cst["qp_plan"], BLUE), (1, cst["qp_phys_min"], MUTED), (2.5, cst["true_plan"], BLUE),
                (3.5, cst["true_best"], MUTED)]
        for xb, v, col in bars:
            axk.bar(xb, v, width=0.8, color=col, bottom=1e3)
            axk.text(xb, v * 1.4, human(v), ha="center", fontsize=8)
        axk.text(0.0, -0.42, "blue = chosen plan\ngrey = best real push", transform=axk.transAxes, fontsize=8.5,
                 color=INK2, va="top")

    out = os.path.abspath(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r",
                           str(a.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", out],
                          stdin=subprocess.PIPE)
    n_out = int((a.window[1] - a.window[0]) / a.speed * a.fps)
    span = 0.028
    for fi in range(n_out):
        t = a.window[0] + fi * a.speed / a.fps
        k = st_at(t)
        im = frame_at(t)
        if im is not None:
            im_art.set_data(im)
        tcam.set_text(f"t = {t:5.1f} s   {'C3 push' if mode[k] == 'c3' else 'repositioning'}")
        cur_d.set_xdata([t, t])
        cur_a.set_xdata([t, t])
        # top view
        axt.clear()
        axt.set_facecolor(SURF)
        cx, cy = pin[k, 0], pin[k, 1]
        axt.set_xlim(1e3 * (cx - span), 1e3 * (cx + span))
        axt.set_ylim(1e3 * (cy - span), 1e3 * (cy + span))
        axt.set_aspect("equal")
        axt.set_xticks([])
        axt.set_yticks([])
        for s_ in axt.spines.values():
            s_.set_color(GRID)
        M = lambda p: 1e3 * np.asarray(p)  # noqa: E731
        u = goal - pin[k, :2]
        u /= np.linalg.norm(u)
        g0 = M([cx, cy]) + 14 * u
        axt.add_patch(FancyArrowPatch(g0, g0 + 9 * u, arrowstyle="-|>", mutation_scale=16, color=SB.VIOLET, lw=2))
        axt.text(*(g0 + 12 * u), "goal", color=SB.VIOLET, ha="center", va="center", fontsize=11)
        j = int(np.searchsorted(sol_t, t) - 1)
        r = sol[j] if j >= 0 and t - sol[j]["t"] < 0.6 and mode[k] == "c3" else None
        pp = M(SB.pin_poly(cx, cy, pin[k, 2]))
        axt.fill(pp[:, 0], pp[:, 1], color=INK, alpha=0.1)
        axt.plot(pp[:, 0], pp[:, 1], color=INK, lw=2.6)
        if r is not None:
            X = r["X"]
            f = r["phys"][-1]
            g = M(SB.pin_poly(f[7], f[8], SB.yaw_q(f[3:7] / np.linalg.norm(f[3:7]))))
            axt.plot(g[:, 0], g[:, 1], color=GREEN, lw=2.6, ls=(0, (5, 3)))
            b = M(SB.pin_poly(X[-1, 7], X[-1, 8], SB.yaw_q(X[-1, 3:7] / np.linalg.norm(X[-1, 3:7]))))
            axt.plot(b[:, 0], b[:, 1], color=BLUE, lw=2.8)
            axt.plot(M(X[:, 0]), M(X[:, 1]), color=PINK, lw=3)
            A_ = r["A"]
            if A_["n_slide"]:
                c0 = M([cx, cy])
                vv = -A_["fric_coul"] * A_["vh"] * 1e3 * 0.13
                axt.add_patch(FancyArrowPatch(c0, c0 + vv, arrowstyle="-|>", mutation_scale=16, color=MUTED, lw=3))
                axt.text(*(c0 + vv * 1.15), "friction the\nplan leaves out", color=INK2, fontsize=10, ha="center",
                         va="center")
            pv, fv, rv = 1e3 * r["plan"], 1e3 * r["physv"], 1e3 * r["real"]
            art_now = 1e3 * A_["art"] if A_["n_slide"] else 0.0
        axt.add_patch(plt.Circle(M(tip[k, :2]), 3.0, fill=False, color=ORANGE, lw=2.6))
        draw_cost(r.get("cost") if r is not None else None)
        # big numbers
        y0 = 1.02
        if r is not None:
            for i_, (lab, val, col) in enumerate((("plan", pv, BLUE), ("physics of plan", fv, GREEN), ("real pin", rv, INK))):
                axt.text(0.0 + 0.34 * i_, y0, f"{lab}\n{val:+.1f} mm", transform=axt.transAxes, color=col, fontsize=15,
                         fontweight="bold", va="bottom")
            axt.text(0.0, -0.02, f"missing friction {art_now:.0f} mN", transform=axt.transAxes, color=RED, fontsize=16,
                     fontweight="bold", va="top")
        else:
            axt.text(0.0, y0, "repositioning (no C3 plan)", transform=axt.transAxes, color=MUTED, fontsize=15, va="bottom")
        axt.text(0.015, 0.985, "black = real pin   orange = real tip\nblue = plan's pin in 0.9 s   pink = plan's tip path\n"
                 "green dashed = what that tip path really does", transform=axt.transAxes, color=INK2, fontsize=10,
                 ha="left", va="top")
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        ff.stdin.write(np.ascontiguousarray(buf).tobytes())
        if fi % 50 == 0:
            print(f"frame {fi}/{n_out}", flush=True)
    ff.stdin.close()
    ff.wait()
    print("wrote", out)


if __name__ == "__main__":
    main()
