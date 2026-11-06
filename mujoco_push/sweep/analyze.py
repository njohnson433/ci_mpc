#!/usr/bin/env python3
"""Analyse the sweep in <out> (launch.py): per-goal statistics, per-configuration effect table, overlay plots.

    ~/venvs/mjc3/bin/python sweep/analyze.py --out runs/sweep_box

Writes <out>/analysis/: goals.csv (one row per run x goal), effects.csv + effects.md (per configuration, mean
over seeds and goals, delta vs baseline), and per parameter <param>.png: object xy paths + heading markers
(baseline / low / high, all seeds) and position / yaw error vs time since goal start.

Per-goal statistics (from summary.json, traj.npz at --traj-dt, log.jsonl per replan):
  success, time (timeouts count as the timeout), final pos / yaw error, time to first < 5 cm, endgame time
  (from first < 5 cm to the end of the goal), object / pusher path length, repositions, C3 <-> repos switches,
  time share in C3, contact fraction while in C3, contact losses in C3, mean normal force in contact,
  median pusher tracking error |ee - target| (xy), QP failure rate over candidates, median final ADMM violation,
  median complementarity residual, plan realism (actual / planned object step over one knot, and the cosine
  between them, C3 mode in contact), median loop wall time.
"""
import argparse
import csv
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


def goal_stats(tj, log, res, gi):
    m = tj["goal"] == gi
    if not m.any():
        return None
    t, tg = tj["t"][m], tj["t_goal"][m]
    obj, ee, pd = tj["obj"][m], tj["ee"][m], tj["pd"][m]
    mode, con, fn = tj["mode"][m], tj["contact"][m].astype(bool), tj["f_n"][m]
    pe, ae = tj["pos_err"][m], tj["ang_err"][m]
    r = next((x for x in res if x["goal"] == gi), None)
    success = bool(r and r["success"])
    T = float(r["time"]) if r else float(tg[-1])
    s = dict(success=int(success), time=T if success else max(T, TIMEOUT), finished=int(r is not None),
             final_pos_err=float(pe[-1]), final_ang_err=float(ae[-1]))
    # the old (looser) metric: first control step inside 1 cm / 0.1 rad (configs_combo runs to 5 mm). Taken from
    # log.jsonl (control rate = the rate of the success check; traj.npz misses the crossing step), and the success
    # instant itself counts (the run stops there, before it is logged).
    t_start = float(t[0] - tg[0])
    lg_in = [l["t"] - t_start for l in log if l["goal"] == gi and l["pos_err"] < 0.01 and l["ang_err"] < 0.1]
    if success:
        lg_in.append(T)
    s["succ_1cm"] = int(len(lg_in) > 0)
    s["t_1cm"] = float(min(lg_in)) if lg_in else max(T, TIMEOUT)
    below = np.where(pe < 0.05)[0]
    s["t_5cm"] = float(tg[below[0]]) if len(below) else np.nan
    s["endgame"] = s["time"] - s["t_5cm"] if len(below) else np.nan
    s["obj_path"] = float(np.sum(np.linalg.norm(np.diff(obj[:, :2], axis=0), axis=1)))
    s["ee_path"] = float(np.sum(np.linalg.norm(np.diff(ee, axis=0), axis=1)))
    c3 = mode == 0
    s["c3_share"] = float(c3.mean())
    s["contact_c3"] = float(con[c3].mean()) if c3.any() else np.nan
    s["contact_losses"] = int(np.sum(con[:-1] & ~con[1:] & c3[1:]))
    s["f_n_contact"] = float(fn[con].mean()) if con.any() else np.nan
    s["track_err_mm"] = float(np.median(np.linalg.norm((ee - pd)[:, :2], axis=1)) * 1e3)
    lg = [l for l in log if l["goal"] == gi]
    modes = [l["mode"] for l in lg]
    s["switches"] = int(sum(a != b for a, b in zip(modes[:-1], modes[1:])))
    s["repositions"] = int(sum(a == "c3" and b == "repos" for a, b in zip(modes[:-1], modes[1:])))
    nc = sum(l.get("n_cand", 0) for l in lg)
    s["qp_fail_rate"] = float(sum(l.get("n_fail", 0) for l in lg) / nc) if nc else np.nan
    v = [l["viol"][-1] for l in lg if l.get("viol")]
    s["admm_viol"] = float(np.median(v)) if v else np.nan
    cm = [l["comp"] for l in lg if "comp" in l and np.isfinite(l["comp"])]
    s["comp"] = float(np.median(cm)) if cm else np.nan
    s["loop_ms"] = float(np.median([l["wall_ms"] for l in lg])) if lg else np.nan
    # plan realism: planned object xy step over one knot vs the real step over the same time (C3, in contact)
    ratios, coss = [], []
    tt, oo, cc = tj["t"], tj["obj"][:, :2], tj["contact"].astype(bool)
    for l in lg:
        if l["mode"] != "c3" or "plan_dobj" not in l:
            continue
        t0, dtp = l["t"], l.get("dt_plan", 0.075)
        if t0 + dtp > tt[-1]:
            continue
        i0 = np.searchsorted(tt, t0)
        if i0 >= len(cc) or not cc[i0]:
            continue
        real = np.array([np.interp(t0 + dtp, tt, oo[:, k]) - np.interp(t0, tt, oo[:, k]) for k in range(2)])
        plan = np.array(l["plan_dobj"])
        if np.linalg.norm(plan) < 1e-4:
            continue
        ratios.append(np.linalg.norm(real) / np.linalg.norm(plan))
        if np.linalg.norm(real) > 1e-5:
            coss.append(real @ plan / (np.linalg.norm(real) * np.linalg.norm(plan)))
    s["real_over_plan"] = float(np.median(ratios)) if ratios else np.nan
    s["plan_cos"] = float(np.median(coss)) if coss else np.nan
    s["n_realism"] = len(ratios)
    return s, dict(tg=tg, obj=obj, yaw=tj["yaw"][m], pe=pe, ae=ae)


def load_run(rd):
    try:
        with open(os.path.join(rd, "summary.json")) as fh:
            summ = json.load(fh)
        tj = dict(np.load(os.path.join(rd, "traj.npz")))
        with open(os.path.join(rd, "log.jsonl")) as fh:
            log = [json.loads(x) for x in fh]
    except (OSError, ValueError):
        return None
    return summ, tj, log


STAT_COLS = ["success", "time", "succ_1cm", "t_1cm", "final_pos_err", "final_ang_err", "t_5cm", "endgame", "obj_path", "ee_path",
             "repositions", "switches", "c3_share", "contact_c3", "contact_losses", "f_n_contact", "track_err_mm",
             "qp_fail_rate", "admm_viol", "comp", "real_over_plan", "plan_cos", "loop_ms"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "sweep_box"))
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    with open(os.path.join(out, "jobs.json")) as fh:
        jobs = json.load(fh)
    GOALS = sweep_goals(out)
    adir = os.path.join(out, "analysis")
    os.makedirs(adir, exist_ok=True)

    rows, curves = [], {}
    for name, meta in jobs.items():
        for s in SEEDS:
            r = load_run(os.path.join(out, name, f"s{s}"))
            if r is None:
                continue
            summ, tj, log = r
            for gi in range(len(GOALS)):
                g = goal_stats(tj, log, summ["results"], gi)
                if g is None:
                    continue
                st, cv = g
                rows.append(dict(config=name, group=meta["group"], param=meta["param"], level=meta["level"],
                                 value=meta["value"], seed=s, goal=gi, **st))
                curves[(name, s, gi)] = cv
    if not rows:
        print("no finished runs yet")
        return
    with open(os.path.join(adir, "goals.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # per configuration: mean over seeds x goals
    def agg(name):
        rr = [r for r in rows if r["config"] == name]
        d = dict(n=len(rr))
        for c in STAT_COLS:
            v = np.array([r[c] for r in rr], float)
            d[c] = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
        d["final_pos_err_med"] = float(np.median([r["final_pos_err"] for r in rr]))
        return d

    base = agg("baseline") if any(r["config"] == "baseline" for r in rows) else None
    eff = []
    for name, meta in jobs.items():
        if not any(r["config"] == name for r in rows):
            continue
        d = agg(name)
        e = dict(config=name, group=meta["group"], param=meta["param"], level=meta["level"], value=meta["value"],
                 **d)
        if base:
            e["d_success"] = d["success"] - base["success"]
            e["d_time"] = d["time"] - base["time"]
        eff.append(e)
    eff.sort(key=lambda e: (e["config"] != "baseline", -abs(e.get("d_time", 0) or 0)))
    with open(os.path.join(adir, "effects.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(eff[0].keys()))
        w.writeheader()
        w.writerows(eff)
    cols = [("success", "succ", "{:.2f}"), ("time", "time s", "{:.1f}"), ("d_time", "Δtime", "{:+.1f}"),
            ("succ_1cm", "succ 1cm", "{:.2f}"), ("t_1cm", "t 1cm s", "{:.1f}"),
            ("final_pos_err_med", "pos err med mm", "{:.1f}"),
            ("final_pos_err", "pos err mm", "{:.1f}"), ("endgame", "endgame s", "{:.1f}"),
            ("repositions", "repos", "{:.1f}"), ("contact_c3", "contact", "{:.2f}"),
            ("real_over_plan", "real/plan", "{:.2f}"), ("qp_fail_rate", "QP fail", "{:.3f}"),
            ("loop_ms", "loop ms", "{:.0f}"), ("n", "n", "{:d}")]
    with open(os.path.join(adir, "effects.md"), "w") as fh:
        fh.write("| config | param | value | " + " | ".join(c[1] for c in cols) + " |\n")
        fh.write("|" + "---|" * (3 + len(cols)) + "\n")
        for e in eff:
            cells = []
            for k, _, f in cols:
                v = e.get(k, np.nan)
                if k in ("final_pos_err", "final_pos_err_med") and np.isfinite(v):
                    v = v * 1e3
                cells.append("" if v is None or (isinstance(v, float) and not np.isfinite(v)) else
                             f.format(int(v) if f == "{:d}" else v))
            fh.write(f"| {e['config']} | {e['param']} | {e['value']} | " + " | ".join(cells) + " |\n")
    print(open(os.path.join(adir, "effects.md")).read())

    if a.no_plots:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"base": "#555555", "low": "#2b6cd6", "high": "#d2492a"}
    params = {}
    for name, meta in jobs.items():
        if meta["level"] != "base":
            params.setdefault(meta["param"], []).append((name, meta))
    gxy = np.array([[g[0], g[1]] for g in GOALS])
    for param, cfgs in params.items():
        sets = [("baseline", "base", "baseline")] + [(n, m["level"], f"{m['level']}: {m['value']}") for n, m in cfgs]
        fig = plt.figure(figsize=(15, 9))
        ax = fig.add_subplot(1, 2, 1)
        ax.set_title(f"{param}: object path (all seeds)")
        ax.plot(0.5, 0.0, "ks", ms=8)
        for i, (gx, gy, gyaw) in enumerate(GOALS):
            ax.plot(gx, gy, "*", color="#2a9d4b", ms=16)
            ax.arrow(gx, gy, 0.04 * np.cos(gyaw), 0.04 * np.sin(gyaw), color="#2a9d4b", width=0.002)
            ax.add_patch(plt.Circle((gx, gy), 0.01, fill=False, color="#2a9d4b", lw=0.8))
            ax.annotate(f"G{i + 1}", (gx + 0.01, gy + 0.012), color="#2a9d4b")
        for name, lev, lab in sets:
            first = True
            for s in SEEDS:
                for gi in range(len(GOALS)):
                    cv = curves.get((name, s, gi))
                    if cv is None:
                        continue
                    ax.plot(cv["obj"][:, 0], cv["obj"][:, 1], color=colors[lev], lw=1.1, alpha=0.7,
                            label=lab if first else None)
                    first = False
                    k = slice(None, None, 40)        # heading every 2 s
                    ax.quiver(cv["obj"][k, 0], cv["obj"][k, 1], np.cos(cv["yaw"][k]), np.sin(cv["yaw"][k]),
                              color=colors[lev], alpha=0.5, scale=40, width=0.003)
        ax.set_aspect("equal")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.legend(loc="best", fontsize=8)
        ax.grid(alpha=0.3)
        for row, (key, lab, scale) in enumerate((("pe", "position error [cm]", 100), ("ae", "yaw error [rad]", 1))):
            for gi in range(len(GOALS)):
                axe = fig.add_subplot(2, 6, 4 + gi + row * 6)
                for name, lev, _ in sets:
                    for s in SEEDS:
                        cv = curves.get((name, s, gi))
                        if cv is not None:
                            axe.plot(cv["tg"], cv[key] * scale, color=colors[lev], lw=0.9, alpha=0.75)
                axe.axhline(1.0 if key == "pe" else 0.1, color="#2a9d4b", lw=0.8, ls="--")
                axe.set_title(f"G{gi + 1}", fontsize=9)
                axe.set_xlabel("t since goal start [s]", fontsize=8)
                if gi == 0:
                    axe.set_ylabel(lab, fontsize=8)
                axe.tick_params(labelsize=7)
                axe.grid(alpha=0.3)
        es = [e for e in eff if e["config"] in [s[0] for s in sets]]
        txt = "   ".join(f"{e['config']}: succ {e['success']:.2f}, time {e['time']:.1f} s" for e in es)
        fig.suptitle(txt, fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(adir, f"{''.join(c if c.isalnum() else '_' for c in param)}.png"), dpi=110)
        plt.close(fig)
    print(f"plots -> {adir}")


if __name__ == "__main__":
    main()
