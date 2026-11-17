#!/usr/bin/env python3
"""Where do the real C3+ push errors come from? Offline diagnosis of c3push_<HHMM> runs (no ROS, no robot).

Usage: analyze_c3push.py RUN_DIR [RUN_DIR ...] [--out DIR]
Per run -> RUN_DIR/analysis/{timeline,topview,perception,model,contact}.png + metrics.json; with several runs also a
comparison table on stdout (and DIR/compare.json with --out).

Four questions, one figure each (plus a timeline):
  perception  Do we know where the cube is?  No ground truth on the real robot, so three proxies:
              (1) pusher-box consistency: while the pusher pushes (|f_xy| > F_CONTACT) its surface must touch a face
                  of the estimated box: gap = signed distance(pusher centre, estimated box) - pusher radius ~ 0.
                  gap < 0: the pusher is inside the estimated box (estimate lags / is offset); gap > 0: pushing air.
              (2) raw ZED fit centre - published track (innovation) and fit extent vs the true size ("the box model the
                  tracker builds around the points");
              (3) camera dropouts: fraction of ZED fits rejected by the gates, and track age.
  model       Does the planner's contact model predict what the cube does?  Each plan's predicted object motion
              over the first K knots vs the motion the track shows over the same window; plus solve time / QP status.
  contact     Is the interaction smooth?  Contact on/off switches, force, pusher speed, setpoint lag, and how far
              the cube moves per push (the planner stops a push after `progress` fails).
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

F_CONTACT = 2.0      # N, |f_xy| that counts as pushing
DT_PLAN = 0.075      # s, lcs.PlannerParams.dt
K_PRED = 3           # knots compared (0.225 s)
SIZE_TRUE = 0.05


def load_jsonl(p):
    out = []
    if not os.path.exists(p):
        return out
    for l in open(p):
        try:
            out.append(json.loads(l))
        except json.JSONDecodeError:
            pass
    return out


def box_sd(p, c, yaw, half):
    """Signed distance of 2D point p to the box (centre c, yaw, half extents): < 0 inside."""
    R = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
    q = np.abs(R @ (np.asarray(p) - np.asarray(c))) - half
    return np.linalg.norm(np.maximum(q, 0)) + min(q.max(), 0.0)


def segments(mask, t):
    idx = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return [(t[a], t[min(b, len(t) - 1)]) for a, b in zip(idx[::2], idx[1::2])]


def analyze(run):
    """Common time base = the runner's t (monotonic since start, traj.npz / log.jsonl). dash.jsonl (2026-11-17 on) adds
    wall stamps, plan predictions and events; older runs only have traj.npz + log.jsonl + perception_meas.jsonl, and
    their camera stamps are aligned to t by matching ZED fit centres to the track."""
    S = json.load(open(os.path.join(run, "summary.json")))
    dash = load_jsonl(os.path.join(run, "dash.jsonl"))
    st = [d["data"] for d in dash if d["type"] == "state"]
    ev = [d["data"] for d in dash if d["type"] == "event"]
    tj = np.load(os.path.join(run, "traj.npz"), allow_pickle=True)
    t = tj["t"]
    box = np.c_[tj["obj"][:, :2], tj["yaw"]]          # x, y, yaw (estimate the planner used)
    half = np.full(2, float(S["args"]["object"].split(":")[1].split("x")[0]) / 2)
    ee = tj["ee"]; sp = tj["sp"]; f = tj["f_ext"]; fxy = np.linalg.norm(f[:, :2], axis=1)
    pe = tj["pos_err"] * 1e3; ae = np.degrees(tj["ang_err"]); age = tj["track_age"]
    tmode = tj["mode"]                                 # -1 hold / start, 0 c3, 1 repos
    r = S["args"].get("ee_radius", 0.0088)
    res0 = S["results"][0]
    goal = np.array(res0["target"])
    if dash and any(d["type"] == "plan" for d in dash):
        pl = [dict(d["data"]) for d in dash if d["type"] == "plan"]
        off = np.median([s["wall"] - s["t"] for s in st])          # wall = t + off
        for p in pl:
            p["t"] = p["t"] - off
    else:
        pl = [dict(t=d["t"], mode=d["mode"], reason=d["reason"], solve_s=d["solve"], curr=d["curr"], best=d["best"])
              for d in load_jsonl(os.path.join(run, "log.jsonl"))]
        off = None
    if st:
        lag = np.interp(t, [s["t"] for s in st], [s.get("lag", np.nan) for s in st]) * 1e3
    else:
        lag = np.linalg.norm(sp - ee, axis=1) * 1e3
    T = lambda w: w - off
    tp = np.array([p["t"] for p in pl]); pmode = np.array([p["mode"] for p in pl])
    # camera fits (all runs): perception_meas.jsonl, gate "" = accepted
    meas = load_jsonl(os.path.join(run, "perception_meas.jsonl"))
    if off is None:   # align: offset that best matches accepted ZED fit centres to the track
        zw = np.array([m["t"] for m in meas if m["cam"] == "zed" for fit in m["fits"] if not fit["gate"]])
        zx = np.array([fit["xy"] for m in meas if m["cam"] == "zed" for fit in m["fits"] if not fit["gate"]])
        best = (np.inf, 0.0)
        for o in np.arange(zw[0] - 60, zw[0] + 60, 0.1):
            tt = zw - o; m = (tt > t[0]) & (tt < t[-1])
            if m.sum() < 50:
                continue
            i = np.searchsorted(t, tt[m]).clip(0, len(t) - 1)
            e = np.median(np.linalg.norm(zx[m] - box[i, :2], axis=1)) - 1e-6 * m.sum()
            if e < best[0]:
                best = (e, o)
        off = best[1]
        T = lambda w: w - off
    perc = [dict(type="perc", data=dict(cam=m["cam"], wall=m["t"], fits=[x for x in m["fits"] if not x["gate"]],
                                        rejected=[x for x in m["fits"] if x["gate"]])) for m in meas]
    # pushing = c3 mode, pusher low
    low = ee[:, 2] < S["table_z"] + 0.045
    push = (tmode == 0) & low
    contact = push & (fxy > F_CONTACT)
    gap = np.array([box_sd(ee[i, :2], box[i, :2], box[i, 2], half) - r for i in range(len(t))]) * 1e3

    # ---- perception: raw ZED fits vs the track
    zt, zxy, zext, zgate, zyaw = [], [], [], [], []
    ct, cgate = [], []
    for d in perc:
        p = d["data"]
        tt = T(p["wall"])
        if p["cam"] == "zed":
            for fit in p["fits"]:
                zt.append(tt); zxy.append(fit["xy"]); zext.append(fit["ext"]); zgate.append("ok"); zyaw.append(fit["yaw"])
            for fit in p.get("rejected", []):
                zt.append(tt); zxy.append(fit["xy"]); zext.append(fit["ext"]); zgate.append(fit.get("gate") or "rej"); zyaw.append(fit["yaw"])
            if not p["fits"] and not p.get("rejected"):
                zt.append(tt); zxy.append([np.nan, np.nan]); zext.append([np.nan, np.nan]); zgate.append("none"); zyaw.append(np.nan)
        else:
            ct.append(tt); cgate.append("ok" if p["fits"] else ("rej" if p.get("rejected") else "none"))
    zyaw = np.array(zyaw, float); zt = np.array(zt); zxy = np.array(zxy, float).reshape(-1, 2); zext = np.array(zext, float).reshape(-1, 2)
    zgate = np.array(zgate); ok = zgate == "ok"
    bi = np.clip(np.searchsorted(t, zt), 0, len(t) - 1)
    inn = np.linalg.norm(zxy - box[bi, :2], axis=1) * 1e3
    near_pusher = np.linalg.norm(ee[bi, :2] - box[bi, :2], axis=1) < 0.06

    # ---- model: predicted vs observed object motion over K knots
    pred, obs, pyaw, oyaw, ptime = [], [], [], [], []
    for p in pl:
        if p["mode"] != "c3" or not p.get("obj") or len(p["obj"]) <= K_PRED:
            continue
        o = np.array(p["obj"]); t_start = p["t"] + p.get("solve_s", 0.0)
        t_end = t_start + K_PRED * DT_PLAN
        if t_end > t[-1]:
            continue
        # observed motion from accepted raw ZED fits (the track is often held/frozen while pushing), +-0.1 s windows
        a0 = ok & (np.abs(zt - t_start) < 0.1); a1 = ok & (np.abs(zt - t_end) < 0.1)
        if not a0.any() or not a1.any():
            continue
        pred.append(o[K_PRED, :2] - o[0, :2]); obs.append(np.median(zxy[a1], 0) - np.median(zxy[a0], 0))
        pyaw.append(o[K_PRED, 2] - o[0, 2]); ptime.append(p["t"])
        y0 = np.median(zyaw[a0]); y1 = np.median(zyaw[a1])
        oyaw.append((y1 - y0 + np.pi / 4) % (np.pi / 2) - np.pi / 4)
    pred = np.array(pred).reshape(-1, 2) * 1e3; obs = np.array(obs).reshape(-1, 2) * 1e3
    pyaw = np.degrees(pyaw); oyaw = np.degrees(oyaw); ptime = np.array(ptime)
    moving = np.linalg.norm(pred, axis=1) > 2.0
    solve = np.array([p["solve_s"] for p in pl]) * 1e3; qp_ok = np.array([p.get("qp_ok", True) for p in pl])

    # ---- contact smoothness
    sw = np.sum(np.abs(np.diff(contact[push].astype(int)))) if push.any() else 0
    push_time = np.sum(np.diff(t)[push[:-1]]) if push.any() else 0.0
    v = np.r_[0, np.linalg.norm(np.diff(ee[:, :2], axis=0), axis=1) / np.maximum(np.diff(t), 1e-3)]
    # progress per c3 segment (planner mode from plan log mapped to state time)
    pm_at = pmode[np.clip(np.searchsorted(tp, t) - 1, 0, len(tp) - 1)]
    segs_c3 = segments(pm_at == "c3", t)
    dprog = []
    for a, b in segs_c3:
        ia, ib = np.searchsorted(t, [a, b]); ib = min(ib, len(t) - 1)
        dprog.append(pe[ib] - pe[ia])
    dprog = np.array(dprog)

    upd = np.r_[True, np.any(np.abs(np.diff(box, axis=0)) > 1e-6, axis=1)]
    res = S["results"][0]
    M = {
        "run": os.path.basename(run.rstrip("/")),
        "sets": S["args"].get("set"), "success": res["success"], "time_s": round(res["time"], 1),
        "final_err_mm": round(res["pos_err"] * 1e3, 1), "final_err_deg": round(np.degrees(res["ang_err"]), 1),
        "perception": {
            "pusher_gap_mm_median_in_contact": round(float(np.median(gap[contact])), 1) if contact.any() else None,
            "pusher_gap_mm_p10_p90": [round(float(x), 1) for x in np.percentile(gap[contact], [10, 90])] if contact.any() else None,
            "frac_contact_pusher_inside_box_gt3mm": round(float(np.mean(gap[contact] < -3)), 2) if contact.any() else None,
            "zed_fit_accept_frac_far": round(float(ok[~near_pusher].mean()), 2) if (~near_pusher).any() else None,
            "zed_fit_accept_frac_near_pusher": round(float(ok[near_pusher].mean()), 2) if near_pusher.any() else None,
            "zed_gates": {g: int(np.sum(zgate == g)) for g in np.unique(zgate)},
            "zed_innovation_mm_median_ok": round(float(np.nanmedian(inn[ok])), 1) if ok.any() else None,
            "zed_ext_mm_median_ok": [round(float(x) * 1e3, 1) for x in np.nanmedian(np.sort(zext[ok], axis=1), axis=0)] if ok.any() else None,
            "wrist_cam_accept_frac": round(float(np.mean(np.array(cgate) == "ok")), 2) if cgate else None,
            "track_age_gt0.5s_frac": round(float(np.mean(age > 0.5)), 3),
            "estimate_updated_frac_pushing": round(float(upd[push].mean()), 2) if push.any() else None,
        },
        "model": {
            "n_plans": len(pl), "solve_ms_median": round(float(np.median(solve)), 0),
            "solve_ms_p95": round(float(np.percentile(solve, 95)), 0), "qp_fail": int(np.sum(~qp_ok)),
            "pred_vs_obs_n_moving": int(moving.sum()),
            "pred_disp_mm_median": round(float(np.median(np.linalg.norm(pred[moving], axis=1))), 1) if moving.any() else None,
            "obs_disp_mm_median": round(float(np.median(np.linalg.norm(obs[moving], axis=1))), 1) if moving.any() else None,
            "obs_along_pred_ratio_median": round(float(np.median(np.sum(obs[moving] * pred[moving], 1) / np.sum(pred[moving] ** 2, 1))), 2) if moving.any() else None,
            "pred_yaw_deg_median_abs": round(float(np.median(np.abs(pyaw[moving]))), 1) if moving.any() else None,
            "obs_yaw_deg_median_abs": round(float(np.median(np.abs(oyaw[moving]))), 1) if moving.any() else None,
            "modes": {m: int(np.sum(pmode == m)) for m in np.unique(pmode)},
        },
        "contact": {
            "push_time_s": round(float(push_time), 1),
            "contact_frac_while_pushing": round(float(contact[push].mean()), 2) if push.any() else None,
            "contact_switches_per_s": round(float(sw / max(push_time, 1e-3)), 2),
            "fxy_N_median_in_contact": round(float(np.median(fxy[contact])), 1) if contact.any() else None,
            "fxy_N_p95": round(float(np.percentile(fxy[push], 95)), 1) if push.any() else None,
            "lag_mm_median_pushing": round(float(np.nanmedian(lag[push])), 1) if push.any() else None,
            "n_pushes": len(segs_c3),
            "err_change_per_push_mm_median": round(float(np.median(dprog)), 1) if len(dprog) else None,
            "push_duration_s_median": round(float(np.median([b - a for a, b in segs_c3])), 2) if segs_c3 else None,
        },
    }

    od = os.path.join(run, "analysis"); os.makedirs(od, exist_ok=True)
    json.dump(M, open(os.path.join(od, "metrics.json"), "w"), indent=1)
    title = f"{M['run']}  sets={M['sets']}  {'OK' if M['success'] else 'FAIL'} {M['time_s']} s, final {M['final_err_mm']} mm"

    def shade(ax):
        for a, b in segments(pm_at == "repos", t):
            ax.axvspan(a, b, color="0.85", lw=0)
        for e in ev:
            ax.axvline(T(e["wall"]), color="tab:red", lw=0.8, ls="--")

    # timeline
    fig, ax = plt.subplots(5, 1, figsize=(12, 11), sharex=True)
    shade(ax[0]); ax[0].plot(t, pe, "k"); ax[0].axhline(5, color="g", ls=":"); ax[0].set_ylabel("pos err [mm]")
    a2 = ax[0].twinx(); a2.plot(t, ae, "tab:purple", lw=0.8); a2.set_ylabel("yaw err [deg]", color="tab:purple")
    shade(ax[1]); ax[1].plot(t, fxy, "tab:blue", lw=0.7); ax[1].axhline(F_CONTACT, color="k", ls=":"); ax[1].set_ylabel("|f_xy| [N]")
    shade(ax[2]); ax[2].plot(t[push], gap[push], ".", ms=2, color="0.6", label="pushing")
    ax[2].plot(t[contact], gap[contact], ".", ms=2, color="tab:red", label="in contact")
    ax[2].axhline(0, color="k", lw=0.8); ax[2].set_ylim(-30, 40); ax[2].set_ylabel("pusher-box gap [mm]"); ax[2].legend(loc="upper right", fontsize=8)
    shade(ax[3]); ax[3].plot(t, ee[:, 2] * 1e3, "tab:green"); ax[3].set_ylabel("pusher z [mm]")
    shade(ax[4]); ax[4].plot(t, age, "tab:orange"); ax[4].set_ylabel("track age [s]"); ax[4].set_xlabel("t [s] (grey = repos, red = events)")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(os.path.join(od, "timeline.png"), dpi=110); plt.close(fig)

    # top view
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(zxy[~ok, 0], zxy[~ok, 1], "x", ms=3, color="0.75", label="ZED fits rejected")
    ax.plot(zxy[ok, 0], zxy[ok, 1], ".", ms=3, color="tab:blue", label="ZED fits accepted")
    ax.plot(box[:, 0], box[:, 1], "-", color="tab:red", lw=1.5, label="cube estimate (planner input)")
    ax.plot(ee[push, 0], ee[push, 1], ".", ms=1.5, color="tab:green", label="pusher (pushing)")
    for i in np.linspace(0, len(t) - 1, 8).astype(int):
        c, y = box[i, :2], box[i, 2]
        R = np.array([[np.cos(y), -np.sin(y)], [np.sin(y), np.cos(y)]])
        sq = (R @ (np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]]) * half).T).T + c
        ax.plot(sq[:, 0], sq[:, 1], color="tab:red", lw=0.6, alpha=0.6)
    R = np.array([[np.cos(goal[2]), -np.sin(goal[2])], [np.sin(goal[2]), np.cos(goal[2])]])
    sq = (R @ (np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]]) * half).T).T + goal[:2]
    ax.plot(sq[:, 0], sq[:, 1], "g--", lw=1.5, label="goal")
    ax.set_aspect("equal"); ax.legend(fontsize=8); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_title(title, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(od, "topview.png"), dpi=110); plt.close(fig)

    # perception
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    ax[0, 0].hist(gap[contact], bins=np.arange(-30, 31, 1), color="tab:red")
    ax[0, 0].axvline(0, color="k"); ax[0, 0].set_xlabel("pusher surface - estimated box face [mm] (in contact)")
    ax[0, 0].set_title("(1) Is the estimated box where the pusher touches it?  0 = consistent, <0 = pusher inside")
    ax[0, 1].plot(zt[ok], inn[ok], ".", ms=2, color="tab:blue", label="accepted")
    ax[0, 1].plot(zt[~ok], inn[~ok], "x", ms=2, color="0.7", label="rejected")
    ax[0, 1].set_ylim(0, 60); ax[0, 1].set_ylabel("|ZED fit - track| [mm]"); ax[0, 1].set_xlabel("t [s]")
    ax[0, 1].set_title("(2) ZED fit vs published track"); ax[0, 1].legend(fontsize=8)
    se = np.sort(zext, axis=1) * 1e3
    ax[1, 0].plot(zt[ok], se[ok, 0], ".", ms=2, color="tab:blue", label="short side (accepted)")
    ax[1, 0].plot(zt[ok], se[ok, 1], ".", ms=2, color="tab:cyan", label="long side (accepted)")
    ax[1, 0].plot(zt[~ok], se[~ok, 1], "x", ms=2, color="0.75", label="long side (rejected)")
    ax[1, 0].axhline(SIZE_TRUE * 1e3, color="k", ls=":"); ax[1, 0].set_ylim(20, 140)
    ax[1, 0].set_ylabel("fitted box extent [mm] (true 50)"); ax[1, 0].set_xlabel("t [s]"); ax[1, 0].legend(fontsize=8)
    ax[1, 0].set_title("(3) The box the tracker fits around the ZED points")
    gb = np.arange(0, t[-1] + 2, 2.0); acc = []
    for a in gb[:-1]:
        m = (zt >= a) & (zt < a + 2); acc.append(ok[m].mean() if m.any() else np.nan)
    ax[1, 1].step(gb[:-1], acc, where="post", color="tab:blue", label="ZED fits accepted (2 s bins)")
    ax[1, 1].plot(t, np.clip(age, 0, 1.5) / 1.5, color="tab:orange", lw=0.8, label="track age / 1.5 s")
    ax[1, 1].plot(t, push.astype(float) * 0.05, color="tab:green", lw=2, label="pushing")
    ax[1, 1].set_ylim(-0.02, 1.05); ax[1, 1].set_xlabel("t [s]"); ax[1, 1].legend(fontsize=8)
    ax[1, 1].set_title("(4) Camera dropouts: occlusion by the arm while pushing")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(os.path.join(od, "perception.png"), dpi=110); plt.close(fig)

    # model
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    if moving.any():
        a = pred[moving]; b = obs[moving]
        ax[0].scatter(np.linalg.norm(a, axis=1), np.sum(a * b, 1) / np.linalg.norm(a, axis=1), s=6, c=ptime[moving], cmap="viridis")
        lim = max(5, np.percentile(np.linalg.norm(a, axis=1), 98))
        ax[0].plot([0, lim], [0, lim], "k:"); ax[0].set_xlabel(f"planned cube motion over {K_PRED * DT_PLAN:.3f} s [mm]")
        ax[0].set_ylabel("observed motion along the plan [mm]"); ax[0].set_title("Does the cube move as the plan predicts?\n(dotted = perfect model, colour = time)")
        ax[1].scatter(pyaw[moving], oyaw[moving], s=6, c=ptime[moving], cmap="viridis")
        ax[1].plot([-30, 30], [-30, 30], "k:"); ax[1].set_xlabel("planned yaw change [deg]"); ax[1].set_ylabel("observed yaw change [deg]")
        ax[1].set_title("Rotation: plan vs observed")
    ax[2].hist(solve, bins=40, color="tab:gray"); ax[2].axvline(70, color="r", ls=":", label="control period 70 ms")
    ax[2].set_xlabel("solve time [ms]"); ax[2].set_title(f"Solver: median {np.median(solve):.0f} ms, QP failures {int(np.sum(~qp_ok))}")
    ax[2].legend()
    fig.suptitle(title); fig.tight_layout(); fig.savefig(os.path.join(od, "model.png"), dpi=110); plt.close(fig)

    # contact
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    ax[0, 0].hist(fxy[push], bins=50, color="tab:blue"); ax[0, 0].axvline(F_CONTACT, color="k", ls=":")
    ax[0, 0].set_xlabel("|f_xy| while pushing [N]"); ax[0, 0].set_title(f"Force; contact switches {M['contact']['contact_switches_per_s']}/s")
    ax[0, 1].hist(v[push] * 1e3, bins=50, color="tab:green"); ax[0, 1].set_xlabel("pusher speed while pushing [mm/s]")
    ax[1, 0].bar(range(len(dprog)), dprog, color=["tab:green" if x < 0 else "tab:red" for x in dprog])
    ax[1, 0].set_xlabel("push # (c3 segment)"); ax[1, 0].set_ylabel("pos err change [mm]  (<0 = closer)")
    ax[1, 0].set_title("What each push achieved")
    zoom = (t > 0)
    i0 = np.argmax(push) if push.any() else 0
    zoom = (t > t[i0]) & (t < t[i0] + 15)
    ax[1, 1].plot(t[zoom], fxy[zoom], "tab:blue", lw=0.8, label="|f_xy| [N]")
    ax[1, 1].plot(t[zoom], np.clip(gap[zoom], -20, 30) / 5, "tab:red", lw=0.8, label="gap / 5 [mm]")
    ax[1, 1].plot(t[zoom], np.linalg.norm(sp[zoom, :2] - ee[zoom, :2], axis=1) * 1e3, "k", lw=0.8, label="setpoint - pusher [mm]")
    ax[1, 1].set_xlabel("t [s] (first 15 s of pushing)"); ax[1, 1].legend(fontsize=8); ax[1, 1].set_title("Zoom: force vs geometry")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(os.path.join(od, "contact.png"), dpi=110); plt.close(fig)
    return M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    Ms = [analyze(r) for r in a.runs]
    keys = [("perception", "pusher_gap_mm_median_in_contact"), ("perception", "frac_contact_pusher_inside_box_gt3mm"),
            ("perception", "zed_fit_accept_frac_far"), ("perception", "zed_fit_accept_frac_near_pusher"),
            ("perception", "zed_ext_mm_median_ok"), ("perception", "wrist_cam_accept_frac"), ("perception", "estimate_updated_frac_pushing"),
            ("model", "solve_ms_median"), ("model", "qp_fail"), ("model", "obs_along_pred_ratio_median"),
            ("model", "pred_yaw_deg_median_abs"), ("model", "obs_yaw_deg_median_abs"),
            ("contact", "contact_frac_while_pushing"), ("contact", "contact_switches_per_s"),
            ("contact", "err_change_per_push_mm_median"), ("contact", "n_pushes")]
    print("run".ljust(42), " ".join(M["run"].ljust(14) for M in Ms))
    print("result".ljust(42), " ".join(f"{'OK' if M['success'] else 'FAIL'} {M['time_s']}s {M['final_err_mm']}mm".ljust(14) for M in Ms))
    for g, k in keys:
        print(f"{g}.{k}"[:42].ljust(42), " ".join(str(M[g][k]).ljust(14) for M in Ms))
    if a.out:
        os.makedirs(a.out, exist_ok=True); json.dump(Ms, open(os.path.join(a.out, "compare.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
