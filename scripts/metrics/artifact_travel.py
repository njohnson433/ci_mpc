#!/usr/bin/env python3
"""(2026-12-08) Artifact travel of the C3+ plans of a stored closed-loop run, offline, no simulator.

Reads a run directory and returns, per executed C3 plan, the planned part travel, the path-rollout travel and the
artifact travel (mm and share), and per run the mean / median / distribution, plus the old phantom-plan share for
comparison. Definitions and the travel measure: ci_mpc_planner/c3plus/artifact_travel.py (net displacement of the part
position over the horizon, position only, identical for plan and rollout).

Run directories understood:
  Isaac   <run>/log.jsonl (hz = planned part knots, ehz = planned tip knots per replan) + summary.json   (push_c3plus.py)
  robot   <run>/push_N/dash.jsonl ("plan" records obj / ee, "state" records box / ee) + summary.json     (push_c3plus_real.py)
          or one push_N directory.

Which plans: mode "c3" only (the plans the robot executes as pushes; "repos" records carry the current spot's plan but
the pusher is being moved elsewhere). Tip height: the logs hold the tip path in x, y only; the rollout uses the push
height cp.z_push for every knot (new runs logged with --artifact-travel carry z per knot and use it). z0 = measured
tip height at the solve is kept per plan: --at-height restricts to plans that start at push height.

Phantom plan (old measure, kept): planned part travel > 2 mm AND tracked part travel < 1 mm over the plan's horizon,
both along part -> goal (scripts/real/plan_vs_actual.py). Needs the tracked part at t + horizon, so the last plans of
a push drop out. "Tracked part": robot = dash state box; Isaac = the planner-seen pose (sw.obj, else hz[0]) of the
later replans of the same push.

    artifact_travel.py RUN_DIR [RUN_DIR ...] [--per-plan out.jsonl] [--json out.json] [--at-height]
"""
import argparse
import glob
import json
import os
import re
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "ci_mpc_planner"))
from ci_mpc_planner.c3plus import artifact_travel as AT  # noqa: E402

COLS = ("t", "push", "plan", "roll", "art", "plan_g", "roll_g", "art_g", "act", "act_g", "z0", "gap0", "tip",
        "plan_yaw", "roll_yaw")
Z_PUSH_DEFAULT, DT_DEFAULT = None, None
HEIGHT_TOL = 0.003            # --at-height: measured tip within this of cp.z_push at the solve


def _defaults():
    global Z_PUSH_DEFAULT, DT_DEFAULT
    if Z_PUSH_DEFAULT is None:
        from ci_mpc_planner.c3plus.controller import ControllerParams
        from ci_mpc_planner.c3plus.lcs import PlannerParams
        Z_PUSH_DEFAULT, DT_DEFAULT = float(ControllerParams().z_push), float(PlannerParams().dt)
    return Z_PUSH_DEFAULT, DT_DEFAULT


def last_set(sets, key, default=None):
    """--set KEY=VAL list: the last one wins (as the runners apply them)."""
    out = default
    for s in sets or []:
        if s.startswith(key + "="):
            out = s.split("=", 1)[1]
    return out


def run_config(args, planner_sets=None):
    """What the rollout needs + the configuration key used to group runs."""
    zd, dtd = _defaults()
    sets = list(planner_sets or []) + list(args.get("set") or [])
    f = lambda k, d: float(last_set(sets, k, d))  # noqa: E731
    sf = f("c3.scale_fixed", 0.0)
    ls = any(("limit_surface" in s) or ("x_from_rollout" in s) for s in sets)
    return dict(object=args.get("object", "box"), mass=float(args.get("mass", 0.05)), mu_ee=float(args.get("mu_ee", 0.42)),
                ee_radius=float(args.get("ee_radius") or 0.0031), z_push=f("cp.z_push", zd), dt=f("pp.dt", dtd),
                admm=args.get("admm"), scale_fixed=sf if sf else None, m_model=f("pp.m_obj", args.get("mass", 0.05)),
                w_Q=f("cp.w_Q", float("nan")), g_scale=args.get("g_scale"), ls=ls,
                rank=last_set(sets, "cp.rank_rollout", "lcs"))


_MODELS = {}


def model_for(cfg):
    k = (cfg["object"], cfg["mass"], cfg["ee_radius"], cfg["mu_ee"])
    if k not in _MODELS:
        _MODELS[k] = AT.make_model(*k)
    return _MODELS[k]


def _row(model, cfg, t, push, hz, ehz, goal, act_fn, z0, H=None):
    m = AT.plan_metrics(model, hz, ehz, cfg["z_push"], goal_xy=goal)
    if m is None:
        return None
    r = dict(t=t, push=push, z0=z0, **m)
    hz = np.asarray(hz, float)
    d = act_fn(t, (len(hz) - 1) * cfg["dt"] if H is None else H)
    if d is not None:
        r["act"] = 1e3 * float(np.linalg.norm(d))
        if goal is not None:
            u = np.asarray(goal, float)[:2] - hz[0, :2]
            r["act_g"] = 1e3 * float(d @ u / max(np.linalg.norm(u), 1e-9))
    return r


def _track(T, P):
    """actual net part displacement over [t, t + H] from samples (T, P xy); None outside the samples."""
    T, P = np.asarray(T, float), np.asarray(P, float)

    def fn(t, H):
        if len(T) < 2 or t < T[0] - 1e-6 or t + H > T[-1] + 1e-6:
            return None
        return np.array([np.interp(t + H, T, P[:, k]) - np.interp(t, T, P[:, k]) for k in (0, 1)])
    return fn


def isaac_plans(d, modes=("c3",)):
    s = json.load(open(os.path.join(d, "summary.json"))) if os.path.exists(os.path.join(d, "summary.json")) else None
    if s is None:
        return None, []
    cfg = run_config(s["args"])
    model = model_for(cfg)
    dc = s.get("declutter") or {}
    targets = [p.get("target") for p in dc.get("pushes", [])]
    if not targets and not s["args"].get("goals_from"):
        g = s["args"].get("goal_seq") or []
        targets = [g[i:i + 3] for i in range(0, len(g), 3)]
    R = []
    for line in open(os.path.join(d, "log.jsonl")):
        try:
            R.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    seen = {}
    for r in R:                                   # planner-seen part pose per push, for the tracked motion
        o = (r.get("sw") or {}).get("obj") or (r["hz"][0] if r.get("hz") else None)
        if o is not None:
            seen.setdefault(r["goal"], ([], []))
            seen[r["goal"]][0].append(r["t"])
            seen[r["goal"]][1].append(o[:2])
    acts = {g: _track(*v) for g, v in seen.items()}
    rows = []
    for r in R:
        if r.get("mode") not in modes or r.get("hz") is None or r.get("ehz") is None:
            continue
        gi = r["goal"]
        goal = targets[gi][:2] if gi < len(targets) and targets[gi] is not None else None
        ee = (r.get("sw") or {}).get("ee")
        ehz = r["ehz"] if r.get("ez") is None else np.c_[np.asarray(r["ehz"], float), np.asarray(r["ez"], float)]
        row = _row(model, cfg, r["t"], gi, r["hz"], ehz, goal, acts[gi], ee[2] if ee is not None and len(ee) > 2 else None)
        if row is not None:
            rows.append(row)
    cfg["reached"] = sum(1 for p in dc.get("pushes", []) if p.get("success") or p.get("reached"))
    cfg["pushes"] = dc.get("n_pushes", len(s.get("results") or []))
    if not dc:
        cfg["reached"] = sum(bool(x.get("success")) for x in s.get("results") or [])
    return cfg, rows


def robot_push_plans(pd, modes=("c3",)):
    sf = os.path.join(pd, "summary.json")
    if not (os.path.exists(sf) and os.path.exists(os.path.join(pd, "dash.jsonl"))):
        return None, []
    s = json.load(open(sf))
    cfg = run_config(s["args"], s.get("planner_sets"))
    model = model_for(cfg)
    res = s.get("results") or []
    cfg["pushes"], cfg["reached"] = (1, int(bool(res[0].get("success")))) if res else (0, 0)
    goal = None
    g = s["args"].get("goal") or []
    if g:
        goal = [float(v) for v in g[0].split(",")[:2]]
    St, Pl, tz = [], [], 0.0
    for line in open(os.path.join(pd, "dash.jsonl")):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        dd = r.get("data") or {}
        if r.get("type") == "state" and dd.get("box") is not None and dd.get("ee") is not None:
            tz = dd.get("table_z", tz) if isinstance(dd.get("table_z", tz), (int, float)) else tz
            St.append((r["ts"], dd["box"][0], dd["box"][1], dd["ee"][2] - tz if len(dd["ee"]) > 2 else np.nan))
            if goal is None and dd.get("goal"):
                goal = dd["goal"][:2]
        elif r.get("type") == "plan" and dd.get("mode") in modes and dd.get("obj") and dd.get("ee"):
            if len(dd["obj"]) >= 2 and len(dd["ee"]) == len(dd["obj"]):
                Pl.append((float(dd["t"]), dd["obj"], dd["ee"]))
    St = np.array(St, float) if St else np.zeros((0, 4))
    act = _track(St[:, 0], St[:, 1:3])
    m = re.search(r"push_(\d+)$", pd.rstrip("/"))
    pi = int(m.group(1)) if m else 0
    rows = []
    for t, obj, ee in Pl:
        z0 = float(np.interp(t, St[:, 0], St[:, 3])) if len(St) > 1 else None
        row = _row(model, cfg, t, pi, obj, ee, goal, act, z0)
        if row is not None:
            rows.append(row)
    return cfg, rows


def analyse(d, modes=("c3",)):
    """-> dict(run, kind, cfg (model + configuration + pushes / reached), rows (per plan)). kind None if unreadable."""
    d = d.rstrip("/")
    if os.path.exists(os.path.join(d, "log.jsonl")) and not os.path.exists(os.path.join(d, "dash.jsonl")):
        cfg, rows = isaac_plans(d, modes)
        return dict(run=d, kind="isaac" if cfg else None, cfg=cfg, rows=rows)
    pds = [d] if os.path.exists(os.path.join(d, "dash.jsonl")) else \
        sorted((p for p in glob.glob(os.path.join(d, "push_*")) if re.search(r"push_\d+$", p)),
               key=lambda p: int(p.rsplit("_", 1)[1]))
    cfg0, rows, pushes, reached = None, [], 0, 0
    for pd in pds:
        cfg, r = robot_push_plans(pd, modes)
        if cfg is None:
            continue
        cfg0 = cfg0 or cfg
        pushes, reached = pushes + cfg["pushes"], reached + cfg["reached"]
        rows += r
    if cfg0 is not None:
        cfg0 = dict(cfg0, pushes=pushes, reached=reached)
    return dict(run=d, kind="robot" if cfg0 else None, cfg=cfg0, rows=rows)


def columns(rows):
    return {c: np.array([np.nan if r.get(c) is None else r[c] for r in rows], float) for c in COLS}


def phantom(C, sel=None):
    """(share, n): planned > 2 mm and tracked < 1 mm along part -> goal, over the plans with a tracked horizon."""
    m = np.isfinite(C["plan_g"]) & np.isfinite(C["act_g"])
    if sel is not None:
        m &= sel
    n = int(m.sum())
    return (float(np.mean((C["plan_g"][m] > 2.0) & (C["act_g"][m] < 1.0))) if n else None), n


def summarise(rows, cfg, at_height=False):
    C = columns(rows)
    sel = np.ones(len(rows), bool)
    if at_height and len(rows):
        sel = np.isfinite(C["z0"]) & (np.abs(C["z0"] - cfg["z_push"]) <= HEIGHT_TOL)
    agg = AT.aggregate([r for r, k in zip(rows, sel) if k])
    ph, n_ph = phantom(C, sel)
    agg.update(phantom=ph, n_tracked=n_ph, pushes=cfg.get("pushes"), reached=cfg.get("reached"),
               above=float(np.mean(C["z0"] - cfg["z_push"] > HEIGHT_TOL)) if len(rows) and np.isfinite(C["z0"]).any() else None)
    return agg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--per-plan", default="", help="write one JSON line per plan")
    ap.add_argument("--json", default="", help="write the per-run summaries")
    ap.add_argument("--at-height", action="store_true", help="only plans whose measured tip starts within 3 mm of cp.z_push")
    a = ap.parse_args()
    fh = open(a.per_plan, "w") if a.per_plan else None
    out = []
    print("run | kind | pushes ok | C3 plans | planned mm mean / med | rollout mm mean / med | ARTIFACT mm mean / med "
          "[p10, p25, p75, p90] | share (sum) | share (median, plan > 2 mm) | phantom plans (n tracked) | tip above")
    for d in a.runs:
        A = analyse(d)
        if A["kind"] is None:
            print(f"{d}: no readable summary / log")
            continue
        g = summarise(A["rows"], A["cfg"], a.at_height)
        out.append(dict(run=A["run"], kind=A["kind"], cfg=A["cfg"], summary=g))
        if fh:
            for r in A["rows"]:
                fh.write(json.dumps(dict(run=A["run"], **r)) + "\n")
        if not g["n"]:
            print(f"{d} | {A['kind']} | {g['reached']}/{g['pushes']} | 0 C3 plans")
            continue
        pc = lambda v: "-" if v is None else f"{100 * v:.0f} %"  # noqa: E731
        print(f"{d} | {A['kind']} | {g['reached']}/{g['pushes']} | {g['n']} | {g['plan_mean']:.2f} / {g['plan_median']:.2f} | "
              f"{g['roll_mean']:.2f} / {g['roll_median']:.2f} | {g['art_mean']:.2f} / {g['art_median']:.2f} "
              f"[{g['art_p10']:.1f}, {g['art_p25']:.1f}, {g['art_p75']:.1f}, {g['art_p90']:.1f}] | {pc(g['art_share'])} | "
              f"{pc(g['share_median'])} | {pc(g['phantom'])} ({g['n_tracked']}) | {pc(g['above'])}")
    if fh:
        fh.close()
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
