"""Run loading for the dashboard replay (scripts/real/dashboard.py, 2026-11-16).

Two kinds of run folders (push_c3plus_real.py --out):
  full    dash.jsonl (+ perception_dash.jsonl): every dashboard message the runner / tracker published, with wall
          time stamps ({"ts", "type": state|plan|event|perc, "data"}); runs from 2026-11-16 18:xx on (viz on).
  legacy  older runs: rebuilt from traj.npz (20 Hz state), log.jsonl (per solve: mode, reason, plan ms, costs),
          perception_meas.jsonl (per-camera fits, gate) and summary.json (args, goals, results). No plan geometry,
          candidates or tracks. Time base: traj / log t are seconds since the push loop started; they are put on the
          wall clock with traj.npz's mtime - t_last - 1 s (lift_and_hold + save), so perception is aligned to ~1 s.
"""
import ast
import json
import math
import os

LEGACY_END_LAG = 1.0       # s between the last traj sample and traj.npz being written (lift_and_hold + save)


def _jsonl(path):
    out = []
    if not os.path.exists(path):
        return out
    with open(path) as fh:
        for ln in fh:
            try:
                out.append(json.loads(ln))
            except ValueError:
                pass                                  # a line cut by a killed process
    return out


def _summary(run):
    try:
        with open(os.path.join(run, "summary.json")) as fh:
            s = json.load(fh)
    except (OSError, ValueError):
        return {}, {}
    args = s.get("args", {})
    if isinstance(args, str):
        try:
            args = ast.literal_eval(args)
        except (ValueError, SyntaxError):
            args = {}
    return s, args


def list_runs(root, limit=300):
    """run folders under root (depth <= 4) with summary.json and traj.npz or dash.jsonl, newest first."""
    out = []
    root = os.path.realpath(root)
    base_depth = root.count(os.sep)
    for d, dirs, files in os.walk(root):
        if d.count(os.sep) - base_depth >= 4:
            dirs[:] = []
        fs = set(files)
        if "summary.json" not in fs or not ({"traj.npz", "dash.jsonl"} & fs):
            continue
        s, args = _summary(d)
        res = s.get("results", [])
        out.append(dict(path=os.path.relpath(d, root), mtime=os.path.getmtime(os.path.join(d, "summary.json")),
                        kind="full" if "dash.jsonl" in fs else "legacy", mode=args.get("mode", "?"),
                        ok=sum(bool(r.get("success")) for r in res), n=len(res), aborted=s.get("aborted"),
                        object=args.get("object", "")))
    out.sort(key=lambda r: -r["mtime"])
    return out[:limit]


def _half(args):
    try:
        L, W, H = (float(v) for v in str(args.get("object", "box:0.05x0.05x0.05")).split(":")[1].split("x"))
        return [L / 2, W / 2, H / 2]
    except (IndexError, ValueError):
        return [0.025, 0.025, 0.025]


def _goals(args, box_start):
    """the runner's goal list: --goal (absolute) first, then --goal-rel from the box pose found at start."""
    goals = []
    for g in args.get("goal", []) or []:
        x, y, yd = (float(v) for v in g.split(","))
        goals.append([x, y, math.radians(yd)])
    if box_start:
        bx, by = box_start["xy"]
        byaw = box_start.get("yaw", 0.0)
        for g in args.get("goal_rel", []) or []:
            dx, dy, dyd = (float(v) for v in g.split(","))
            goals.append([bx + dx, by + dy, byaw + math.radians(dyd)])
    return goals


def load_full(run):
    msgs = _jsonl(os.path.join(run, "dash.jsonl")) + _jsonl(os.path.join(run, "perception_dash.jsonl"))
    msgs = [m for m in msgs if isinstance(m, dict) and "ts" in m and "type" in m]
    msgs.sort(key=lambda m: m["ts"])
    return msgs


def load_legacy(run):
    import numpy as np
    s, args = _summary(run)
    tz = float(s.get("table_z", 0.0))
    half = _half(args)
    region = None
    try:
        region = [float(v) for v in str(args.get("region", "")).split(",")]
    except ValueError:
        pass
    perc_hold = float(args.get("perc_hold", 1.0))
    pusher_r = float(args.get("ee_radius", 0.0088))
    goals = _goals(args, s.get("box_start"))
    res = s.get("results", [])
    for r in res:                                    # the result's target is what the runner really used
        if r.get("target") is not None and r["goal"] < len(goals):
            goals[r["goal"]] = list(r["target"])
        elif r.get("target") is not None:
            goals.append(list(r["target"]))
    tp = os.path.join(run, "traj.npz")
    d = np.load(tp)
    t = d["t"]
    if not len(t):
        return []
    t0w = os.path.getmtime(tp) - float(t[-1]) - LEGACY_END_LAG
    mode_name = {0: "c3", 1: "repos", -1: "hold"}
    msgs = []
    prev_gi = None
    for i in range(len(t)):
        gi = int(d["goal"][i])
        g = goals[gi] if gi < len(goals) else (goals[-1] if goals else [math.nan] * 3)
        ee = d["ee"][i].copy()
        ee[2] += tz
        sp = d["sp"][i].copy()
        sp[2] += tz
        f = d["f_ext"][i][:3] if "f_ext" in d.files else np.zeros(3)
        ts = t0w + float(t[i])
        if prev_gi is not None and gi != prev_gi:
            r = next((r for r in res if r["goal"] == prev_gi), None)
            if r:
                msgs.append(dict(ts=ts, type="event", data=dict(
                    level="good" if r["success"] else "bad",
                    text=f"goal {prev_gi + 1} {'reached' if r['success'] else 'TIMEOUT'} in {r['time']:.1f} s, err "
                         f"{r['pos_err'] * 1e3:.1f} mm / {math.degrees(r['ang_err']):.1f} deg")))
        prev_gi = gi
        age = float(d["track_age"][i])
        msgs.append(dict(ts=ts, type="state", data=dict(
            t=float(t[i]), box=[float(d["obj"][i][0]), float(d["obj"][i][1]), float(d["yaw"][i])], half=half,
            goal=[float(v) for v in g], gi=gi, n_goals=max(len(goals), gi + 1), ee=ee.tolist(), sp=sp.tolist(),
            f=[float(v) for v in f], fn=float(np.linalg.norm(f)), pos_err=float(d["pos_err"][i]),
            ang_err=float(d["ang_err"][i]), track_age=age, held=age > perc_hold,
            lag=float(np.linalg.norm(ee - sp)), cmd_mode=mode_name.get(int(d["mode"][i]), "hold"), region=region,
            perc_hold=perc_hold, table_z=tz, pusher_r=pusher_r)))
    last = res[-1] if res else None
    if last and (prev_gi is None or last["goal"] == prev_gi):
        msgs.append(dict(ts=t0w + float(t[-1]), type="event", data=dict(
            level="good" if last["success"] else "bad",
            text=f"goal {last['goal'] + 1} {'reached' if last['success'] else 'TIMEOUT'} in {last['time']:.1f} s, err "
                 f"{last['pos_err'] * 1e3:.1f} mm / {math.degrees(last['ang_err']):.1f} deg")))
    if s.get("aborted"):
        msgs.append(dict(ts=t0w + float(t[-1]), type="event", data=dict(level="bad", text=f"ABORT: {s['aborted']}")))
    for r in _jsonl(os.path.join(run, "log.jsonl")):
        if "t" not in r:
            continue
        msgs.append(dict(ts=t0w + float(r["t"]), type="plan", data=dict(
            mode=r.get("mode"), reason=r.get("reason", ""), plan_ms=r.get("wall_ms"), solve_s=r.get("solve"),
            curr=r.get("curr"), best=r.get("best"), qp_ok=None, obj=None, ee=None, path=None, lookahead=None, cands=[])))
    t_lo, t_hi = t0w - 5.0, t0w + float(t[-1]) + 5.0
    last_cam = {}
    for r in _jsonl(os.path.join(run, "perception_meas.jsonl")):
        ts, cam = r.get("t"), r.get("cam")
        if ts is None or not (t_lo <= ts <= t_hi) or ts - last_cam.get(cam, -1e9) < 0.1:
            continue
        last_cam[cam] = ts

        def fit(f):
            return dict(xy=f["xy"], yaw=f["yaw"], ext=f["ext"], top=f["top"] - tz, n=f.get("n", 0),
                        gate=f.get("gate", ""), arrow=f.get("arrow"))
        fits = r.get("fits", [])
        msgs.append(dict(ts=ts, type="perc", data=dict(cam=cam, t=ts, fits=[fit(f) for f in fits if not f.get("gate")],
                                                       rejected=[fit(f) for f in fits if f.get("gate")], tracks=[],
                                                       table_z=tz)))
    msgs.sort(key=lambda m: m["ts"])
    return msgs


def load_run(root, rel):
    """(meta, msgs) of root/rel; ValueError if rel escapes root."""
    root = os.path.realpath(root)
    run = os.path.realpath(os.path.join(root, rel))
    if os.path.commonpath([root, run]) != root or not os.path.isdir(run):
        raise ValueError(f"not a run under {root}: {rel}")
    s, args = _summary(run)
    full = os.path.exists(os.path.join(run, "dash.jsonl"))
    msgs = load_full(run) if full else load_legacy(run)
    meta = dict(path=rel, kind="full" if full else "legacy", args={k: args.get(k) for k in (
        "mode", "object", "goal", "goal_rel", "region", "perc_hold", "timeout")}, results=s.get("results", []),
        aborted=s.get("aborted"), table_z=s.get("table_z"),
        note=None if full else "legacy run: no plan geometry / candidates / tracks; perception aligned to ~1 s")
    return meta, msgs
