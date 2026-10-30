#!/usr/bin/env python3
"""Interactive LCS / C3 sandbox (docs/lcs_sandbox_plan.md): a finger pushes a cube along a table.

    ~/ci_mpc_viz_venv/bin/python scripts/lcs_sandbox.py                       # GUI
    ~/ci_mpc_viz_venv/bin/python scripts/lcs_sandbox.py --sweep c3.rho0=0.1,1,10 --T 3
    ~/ci_mpc_viz_venv/bin/python scripts/lcs_sandbox.py --screenshot out.png --steps 30

GUI: scene with the plan ghosts and contact forces coloured by mode (open grey, stick green, slide orange), time
plots, heat maps of D, E, F, [H | c] of the model LCS at the last solve, the mode plan over the horizon, sliders for
every knob. Click a contact in the scene (or the radio buttons) to highlight its LCS rows / columns.
"Freeze LCS": stop stepping; every knob change re-solves the LCS at the current state, so its effect on the plan
shows without the plant moving.
--sweep param=v1,v2,...: param is model.<f> / plant.<f> / cost.<f> / c3.<f>, or a bare Params field (sets model and
plant). Prints final cube x error, max tilt, finger slip, modes seen, solve time per value.
"""
import argparse
import os
import sys
from dataclasses import fields, replace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ci_mpc_planner"))
from ci_mpc_planner.lcs_toy import (C3Config, CostConfig, MODE_CODE, MODE_COLORS, Params, Sandbox,  # noqa: E402
                                    build_lcs)

SECTIONS = {"model": Params, "plant": Params, "cost": CostConfig, "c3": C3Config}


def set_param(sb, name, val):
    sec, _, f = name.rpartition(".")
    if not sec:
        sec = next((s for s, cls in (("c3", C3Config), ("cost", CostConfig), ("model", Params))
                    if f in {x.name for x in fields(cls)}), None)
        if sec is None:
            raise SystemExit(f"unknown parameter {name}")
        if sec == "model":
            sb.p_model = replace(sb.p_model, **{f: val})
            sb.p_plant = replace(sb.p_plant, **{f: val})
            return
    attr = {"model": "p_model", "plant": "p_plant", "cost": "cost", "c3": "c3cfg"}[sec]
    obj = getattr(sb, attr)
    typ = type(getattr(obj, f))
    setattr(sb, attr, replace(obj, **{f: typ(val) if typ is not bool else bool(int(val))}))


def sweep(args):
    name, _, vals = args.sweep.partition("=")
    print(f"{'value':>10} {'x_err_mm':>9} {'max_tilt_deg':>12} {'finger_slip_mm':>14} {'solve_ms':>8} "
          f"{'viol_med':>9}  modes")
    for v in vals.split(","):
        sb = Sandbox(model=args.model)
        set_param(sb, name, float(v))
        sb.reset()
        s = sb.run(args.T)
        print(f"{v:>10} {s['x_err_mm']:9.2f} {s['max_tilt_deg']:12.2f} {s['finger_slip_mm']:14.2f} "
              f"{s['solve_ms_med']:8.1f} {s['viol_med']:9.2g}  {s['modes']}")


# ------------------------------------------------------------------------------------------------------------ GUI
class GUI:
    FORCE_SCALE = 0.01  # m per N in the scene

    def __init__(self, model="1D"):
        import matplotlib
        matplotlib.use("TkAgg" if os.environ.get("DISPLAY") else "Agg")
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button, CheckButtons, RadioButtons, Slider
        self.plt = plt
        self.sb = Sandbox(model=model)
        self.running, self.frozen, self.highlight = False, False, None
        self.fig = fig = plt.figure(figsize=(17, 10.5))
        fig.canvas.manager.set_window_title("LCS / C3 sandbox")
        # --- axes
        self.ax_scene = fig.add_axes([0.04, 0.62, 0.36, 0.34])
        self.ax_modes = fig.add_axes([0.04, 0.44, 0.36, 0.12])
        self.ax_t = [fig.add_axes([0.45, 0.85 - i * 0.135, 0.22, 0.11]) for i in range(4)]
        self.ax_lcs = {k: fig.add_axes(r) for k, r in (("D", [0.72, 0.74, 0.12, 0.22]), ("E", [0.87, 0.74, 0.12, 0.22]),
                                                      ("F", [0.72, 0.45, 0.12, 0.22]), ("Hc", [0.87, 0.45, 0.12, 0.22]))}
        # --- widgets: sliders (section, field, lo, hi, log, int)
        specs = [
            ("model", "mu_table", 0.0, 1.5, False, False), ("model", "m_cube", 0.02, 2.0, True, False),
            ("model", "m_finger", 0.05, 3.0, True, False), ("model", "soft", 0.0, 0.5, False, False),
            ("model", "b_finger", 0.0, 20.0, False, False), ("model", "dt", 0.005, 0.05, False, False),
            ("plant", "mu_table", 0.0, 1.5, False, False), ("plant", "m_cube", 0.02, 2.0, True, False),
            ("cost", "goal", 0.0, 0.2, False, False), ("cost", "q_x", 1.0, 1e5, True, False),
            ("cost", "q_v", 1e-3, 100.0, True, False), ("cost", "q_vf", 1e-3, 10.0, True, False),
            ("cost", "qf_scale", 1.0, 100.0, True, False), ("cost", "r", 1e-4, 1.0, True, False),
            ("cost", "q_gap", 0.0, 1e4, False, False),
            ("c3", "N", 2, 40, False, True), ("c3", "rho0", 1e-3, 100.0, True, False),
            ("c3", "rho_growth", 1.0, 4.0, False, False), ("c3", "admm_iters", 1, 50, False, True),
            ("c3", "w_eta", 1e-3, 100.0, True, False), ("c3", "u_max", 0.5, 30.0, False, False),
        ]
        self.sliders = []
        cols = {"model": 0, "plant": 0, "cost": 1, "c3": 2}
        rowc = [0, 0, 0]
        for sec, f, lo, hi, lg, isint in specs:
            ci = cols[sec]
            ax = fig.add_axes([0.06 + ci * 0.25, 0.37 - rowc[ci] * 0.032, 0.13, 0.022])
            rowc[ci] += 1
            v0 = self._get(sec, f)
            if lg:
                s = Slider(ax, f"{sec}.{f}", np.log10(lo), np.log10(hi), valinit=np.log10(max(v0, lo)))
                s.valtext.set_text(f"{v0:.3g}")
            else:
                s = Slider(ax, f"{sec}.{f}", lo, hi, valinit=v0, valstep=1 if isint else None)
            s.label.set_fontsize(8)
            s.valtext.set_fontsize(8)
            s.on_changed(lambda val, sec=sec, f=f, lg=lg, isint=isint, s=s: self._on_slider(sec, f, val, lg, isint, s))
            self.sliders.append((sec, f, lg, s))
        bx = 0.80
        self.btn = {}
        for i, (name, cb) in enumerate((("Run / Pause", self._run), ("Step", self._step), ("Reset", self._reset),
                                        ("Freeze LCS", self._freeze))):
            self.btn[name] = Button(fig.add_axes([bx, 0.34 - i * 0.05, 0.09, 0.04]), name)
            self.btn[name].on_clicked(cb)
        self.chk = CheckButtons(fig.add_axes([0.90, 0.22, 0.09, 0.14]), ["dual_rescale", "eta_nonneg", "plant=model"],
                                [self.sb.c3cfg.dual_rescale, self.sb.c3cfg.eta_nonneg, False])
        self.chk.on_clicked(self._on_check)
        self.link = False
        names = ["none"] + [ct.name for ct in self.sb.model.contacts(self.sb.x[:self.sb.model.nq], self.sb.p_model)]
        self.radio = RadioButtons(fig.add_axes([0.80, 0.06, 0.09, 0.08]), names)
        self.radio.on_clicked(self._on_radio)
        fig.text(0.80, 0.145, "highlight contact", fontsize=8)
        self.status = fig.text(0.04, 0.975, "", fontsize=9, family="monospace")
        fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.timer = fig.canvas.new_timer(interval=20)
        self.timer.add_callback(self._tick)
        self.timer.start()
        self.sb.solve()
        self.redraw()

    # --- params
    def _obj(self, sec):
        return {"model": "p_model", "plant": "p_plant", "cost": "cost", "c3": "c3cfg"}[sec]

    def _get(self, sec, f):
        return getattr(getattr(self.sb, self._obj(sec)), f)

    def _set(self, sec, f, v):
        a = self._obj(sec)
        setattr(self.sb, a, replace(getattr(self.sb, a), **{f: v}))
        if sec == "model" and self.link:
            self.sb.p_plant = replace(self.sb.p_plant, **{f: v})

    def _on_slider(self, sec, f, val, lg, isint, s):
        v = 10 ** val if lg else val
        v = int(round(v)) if isint else float(v)
        if lg:
            s.valtext.set_text(f"{v:.3g}")
        self._set(sec, f, v)
        self._changed()

    def _on_check(self, label):
        st = dict(zip(["dual_rescale", "eta_nonneg", "plant=model"], self.chk.get_status()))
        self.sb.c3cfg = replace(self.sb.c3cfg, dual_rescale=st["dual_rescale"], eta_nonneg=st["eta_nonneg"])
        self.link = st["plant=model"]
        if self.link:
            self.sb.p_plant = replace(self.sb.p_model)
        self._changed()

    def _changed(self):
        if not self.running:  # paused / frozen: re-solve at the current state so the plan shows the change
            self.sb.solve()
            self.redraw()

    # --- buttons
    def _run(self, _):
        self.running = not self.running
        self.frozen = False

    def _step(self, _):
        self.running = self.frozen = False
        self.sb.step()
        self.sb.solve()
        self.redraw()

    def _reset(self, _):
        self.running = False
        self.sb.reset()
        self.sb.solve()
        self.redraw()

    def _freeze(self, _):
        self.running = False
        self.frozen = True
        self.sb.solve()
        self.redraw()

    def _on_radio(self, label):
        self.highlight = None if label == "none" else label
        self.redraw()

    def _on_click(self, ev):
        if ev.inaxes is not self.ax_scene or self.sb.lcs is None:
            return
        pts = [(np.hypot(ev.xdata - ct.point[0], ev.ydata - ct.point[1]), ct.name) for ct in self.sb.lcs.contacts]
        d, name = min(pts)
        if d < 0.02:
            self.radio.set_active(1 + [ct.name for ct in self.sb.lcs.contacts].index(name))  # 0 = "none"

    def _tick(self):
        if self.running:
            for _ in range(2):
                self.sb.step()
            self.redraw()

    # --- drawing
    def redraw(self):
        from matplotlib.colors import ListedColormap, SymLogNorm
        from matplotlib.patches import FancyArrow, Rectangle
        sb, pm = self.sb, self.sb.p_model
        info = sb.last or {}
        lcs = sb.lcs if sb.lcs is not None else build_lcs(sb.model, sb.x, pm)
        # scene
        ax = self.ax_scene
        ax.clear()
        w = sb.p_plant.w
        ax.axhline(0, color="k", lw=1.5)
        ax.axvline(sb.cost.goal, color="tab:blue", ls=":", lw=1)
        ax.text(sb.cost.goal, w * 1.5, "goal", color="tab:blue", fontsize=8, ha="center")
        if info.get("status") == "ok":
            X = info["X"]
            for k in range(1, len(X)):
                a = 0.35 * (1 - k / len(X)) + 0.05
                xc, _, _ = sb.model.cube_pose(X[k])
                ax.add_patch(Rectangle((xc - w / 2, 0), w, w, fill=False, ec="tab:blue", alpha=a, lw=0.8))
                xf, zf = sb.model.finger_xz(X[k], pm)
                ax.plot(xf, zf, "o", color="tab:red", alpha=a, ms=4)
        xc, _, _ = sb.model.cube_pose(sb.x)
        ax.add_patch(Rectangle((xc - w / 2, 0), w, w, fc="#c9d7ea", ec="k"))
        xf, zf = sb.model.finger_xz(sb.x, pm)
        ax.plot(xf, zf, "o", color="tab:red", ms=9)
        h = sb.hist
        if h["lam"]:
            lam_now, modes_now = h["lam"][-1], h["modes"][-1]
            cts = build_lcs(sb.model, sb.x, sb.p_plant).contacts
            for ct in cts:
                fn, ft = lam_now[ct.name]
                col = MODE_COLORS[modes_now[ct.name]]
                fvec = fn * ct.normal + (ft * ct.tangent if ct.tangent is not None else 0.0)
                if ct.name == "table":
                    fvec = ft * ct.tangent  # the fixed load m g is not drawn (1D)
                L = np.linalg.norm(fvec) * self.FORCE_SCALE
                if L > 1e-5:
                    ax.add_patch(FancyArrow(*ct.point, *(fvec * self.FORCE_SCALE), width=0.0015, color=col,
                                            length_includes_head=True, head_width=0.005, head_length=min(0.006, L)))
                hl = self.highlight == ct.name
                ax.plot(*ct.point, "s", color=col, ms=9 if hl else 6, mec="k" if hl else col)
                ax.text(ct.point[0], ct.point[1] - 0.007, f"{ct.name} {modes_now[ct.name]}\nn {fn:.2f} t {ft:+.2f} N",
                        fontsize=7, ha="center", va="top", color=col)
        ax.set_xlim(-0.1, 0.22)
        ax.set_ylim(-0.025, 0.09)
        ax.set_aspect("equal")
        ax.set_title(f"scene  t={sb.t:.2f} s   (ghosts: C3 plan over N={sb.c3cfg.N}; arrows: plant forces, "
                     f"{self.FORCE_SCALE * 1000:.0f} mm/N)", fontsize=9)
        ax.set_xlabel("x [m]", fontsize=8)
        # mode strip
        ax = self.ax_modes
        ax.clear()
        names = [ct.name for ct in lcs.contacts]
        if info.get("plan_modes"):
            grid = np.array([[MODE_CODE[pmk[nm]] for pmk in info["plan_modes"]] for nm in names])
            ax.imshow(grid, aspect="auto", cmap=ListedColormap([MODE_COLORS["open"], "tab:green", "tab:orange"]),
                      vmin=0, vmax=2, interpolation="nearest")
        ax.set_yticks(range(len(names)), names, fontsize=8)
        ax.set_xlabel("horizon step k", fontsize=8)
        ax.set_title("plan modes (projected lam): grey open, green stick / contact, orange slide", fontsize=9)
        # time plots
        t = np.array(h["t"])
        for a in self.ax_t:
            a.clear()
            a.tick_params(labelsize=7)
        for a, ttl in zip(self.ax_t, ("positions (plant)", "contact forces (plant); dashed: +-mu m g",
                                      "C3 complementarity violation per solve", "C3 solve time")):
            a.set_title(ttl, fontsize=8)
        if len(t):
            X = np.array(h["x"])
            a = self.ax_t[0]
            a.plot(t, X[:, 0] * 1000, label="cube x")
            a.plot(t, X[:, 1] * 1000, label="finger x", color="tab:red")
            a.axhline(sb.cost.goal * 1000, ls=":", color="tab:blue")
            a.set_ylabel("mm", fontsize=8)
            a.legend(fontsize=7, loc="lower right")
            a = self.ax_t[1]
            for nm in names:
                fn = np.array([d[nm][0] for d in h["lam"]])
                ft = np.array([d[nm][1] for d in h["lam"]])
                ct = next(c for c in lcs.contacts if c.name == nm)
                if ct.Jn is not None:
                    a.plot(t, fn, label=f"{nm} n")
                if ct.Jt is not None:
                    a.plot(t, ft, label=f"{nm} t")
            mmg = sb.p_plant.mu_table * sb.p_plant.m_cube * sb.p_plant.g
            a.axhline(mmg, ls="--", color="0.5", lw=0.8)
            a.axhline(-mmg, ls="--", color="0.5", lw=0.8)
            a.set_ylabel("N (plant)", fontsize=8)
            a.legend(fontsize=7, loc="upper right")
            a = self.ax_t[2]
            a.semilogy(t, np.maximum(h["viol"], 1e-9), label="ADMM |z - delta|")
            a.semilogy(t, np.maximum(h["comp"], 1e-9), label="max lam*eta (QP)")
            a.set_ylabel("violation", fontsize=8)
            a.legend(fontsize=7, loc="upper right")
            a = self.ax_t[3]
            a.plot(t, np.array(h["time"]) * 1000)
            a.set_ylabel("solve ms", fontsize=8)
            a.set_xlabel("t [s]", fontsize=8)
            for a in self.ax_t[:-1]:
                a.set_xlim(self.ax_t[-1].get_xlim())
                a.tick_params(labelbottom=False)
        # LCS heat maps
        mats = {"D": (lcs.D, lcs.x_labels, lcs.lam_labels), "E": (lcs.E, lcs.eta_labels, lcs.x_labels),
                "F": (lcs.F, lcs.eta_labels, lcs.lam_labels),
                "Hc": (np.hstack([lcs.H, lcs.c[:, None]]), lcs.eta_labels, lcs.u_labels + ["c"])}
        hl_idx = lcs.contact_idx.get(self.highlight, [])
        for key, (Mx, rl, cl) in mats.items():
            a = self.ax_lcs[key]
            a.clear()
            vmax = max(np.abs(Mx).max(), 1e-6)
            a.imshow(Mx, cmap="RdBu_r", norm=SymLogNorm(1e-3, vmin=-vmax, vmax=vmax), aspect="auto",
                     interpolation="nearest")
            for i in range(Mx.shape[0]):
                for j in range(Mx.shape[1]):
                    if Mx[i, j] != 0:
                        a.text(j, i, f"{Mx[i, j]:.3g}", ha="center", va="center", fontsize=6)
            a.set_xticks(range(len(cl)), cl, rotation=60, fontsize=6, ha="right")
            a.set_yticks(range(len(rl)), rl, fontsize=6)
            title = {"D": "D: lam -> x+", "E": "E: x -> eta", "F": "F: lam -> eta", "Hc": "H: u -> eta | c"}[key]
            a.set_title(title, fontsize=8)
            nr, nc = Mx.shape
            for j in hl_idx:  # outline the contact's lam columns (D, F) and eta rows (E, F, H | c)
                if key in ("D", "F"):
                    a.add_patch(Rectangle((j - 0.5, -0.5), 1, nr, fill=False, ec="k", lw=2, ls="--"))
                if key != "D":
                    a.add_patch(Rectangle((-0.5, j - 0.5), nc, 1, fill=False, ec="k", lw=2))
        mode = "RUN" if self.running else ("FROZEN (knobs re-solve the LCS at this state)" if self.frozen else "paused")
        u0 = np.atleast_1d(info.get("u0", [np.nan]))
        self.status.set_text(f"[{mode}]  x_c={sb.x[0] * 1000:7.2f} mm  err={(sb.x[0] - sb.cost.goal) * 1000:+7.2f} mm"
                             f"  u0={u0[0]:+.2f} N  viol={info.get('viol', np.nan):.2g}  "
                             f"solve {info.get('time', np.nan) * 1000:.1f} ms  model={sb.model.name}")
        self.fig.canvas.draw_idle()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="1D")
    ap.add_argument("--sweep", help="param=v1,v2,...")
    ap.add_argument("--T", type=float, default=3.0, help="sweep run length [s]")
    ap.add_argument("--screenshot", help="run --steps headless, save the GUI figure, exit")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--highlight", default=None)
    args = ap.parse_args()
    if args.sweep:
        sweep(args)
        return
    if args.screenshot:
        os.environ.pop("DISPLAY", None)
    gui = GUI(args.model)
    if args.screenshot:
        for _ in range(args.steps):
            gui.sb.step()
        gui.sb.solve()
        gui.highlight = args.highlight
        gui.redraw()
        gui.fig.savefig(args.screenshot, dpi=90)
        return
    gui.plt.show()


if __name__ == "__main__":
    main()
