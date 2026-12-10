#!/usr/bin/env python3
"""Per-attempt table of an H1 batch (2026-12-09): one row per attempt, labels and descriptors.

Reads <batch>/<config>/s<seed>/{summary.json | attempts.jsonl, log.jsonl} written by push_c3plus.py --protocol h1 and adds
what the runner's python cannot compute (it has no coal):
  hand_graspable          free-floating open Franka Hand at the fixed grasp area, object at its FINAL pose (after the
                          retract), against every other object at its final pose (grasp_check.check)
  goal_pose_graspable     the same check with the object placed exactly at the goal and the others where they were
                          when the planner set the goal
  per candidate           signed clearance, closest object, table clearance (JSON columns hand_candidates / goal_candidates)
  artifact travel, phantom-plan share per attempt (scripts/metrics/artifact_travel.py over the attempt's C3 plans)
Writes <batch>/attempts.csv (list-valued columns as JSON) and <batch>/run_config.json. Rerunning recomputes everything
from the logged poses (labels are a pure function of them).

    ~/IsaacLab/.venv/bin/python scripts/h1/collect.py BATCH_DIR [BATCH_DIR ...]
"""
import os as _os  # noqa: E402  (environment check before numpy is imported)
import sys as _sys  # noqa: E402
if __name__ == "__main__":
    _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "ci_mpc_planner"))
    from ci_mpc_planner import run_env as _run_env
    _run_env.require(_os.path.basename(__file__))
import csv
import glob
import json
import math
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "ci_mpc_planner"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "metrics"))
from ci_mpc_planner import episode_rules as ER  # noqa: E402
from ci_mpc_planner import grasp_check as GC  # noqa: E402

JSON_COLS = ("goal_pose", "start_pose", "final_pose", "start_poses", "final_poses", "kinds", "ids", "others_max_disp_mm",
             "planner_graspable_all", "hand_candidates", "goal_candidates")


def scaling(args):
    """(s_mode, s, c_eta, theta string) from the runner's --set list (later entries win)."""
    kv = {}
    for s in args.get("set") or []:
        k, v = s.split("=", 1)
        kv[k] = v
    sf, se = float(kv.get("c3.scale_fixed", 0.0)), float(kv.get("c3.scale_eta", 0.0))
    mode = "two_scale" if se > 0 else ("fixed" if sf > 0 else "part")
    return mode, (sf if sf > 0 else math.nan), (se if se > 0 else math.nan), ";".join(f"{k}={v}" for k, v in sorted(kv.items()))


def kind_of(name):
    return name if name == "pin" else "os_" + name


def hand_labels(r):
    k, kinds = r["ids"].index(r["target"]), [kind_of(n) for n in r["kinds"]]
    out = {}
    for tag, pose, P in (("hand", r.get("final_pose"), r.get("final_poses")), ("goal", r["goal_pose"], r["start_poses"])):
        if pose is None or P is None:
            continue
        c = GC.check(kinds[k], pose, [(kinds[j], P[j]) for j in range(len(kinds)) if j != k])
        for cand in c["candidates"]:                    # closest: index among the others -> body id
            if cand["closest"] is not None:
                cand["closest"] = [i for j, i in enumerate(r["ids"]) if j != k][cand["closest"]]
        name = "hand_graspable" if tag == "hand" else "goal_pose_graspable"
        out[name] = c["graspable"]
        out[f"{tag}_candidates"] = c["candidates"]
        out[f"{tag}_table_contact"] = c["table_contact"]
        out[f"{tag}_min_clearance_mm"] = c["min_clearance_mm"]
        out[f"{tag}_best_clearance_mm"] = c.get("best_clearance_mm", math.nan)
    return out


def plan_metrics(d):
    """per attempt index: artifact travel / phantom share over its C3 plans ({} if the run has no summary.json)."""
    try:
        import artifact_travel as ATR
        A = ATR.analyse(d)
    except Exception as e:                               # noqa: BLE001
        print(f"  [artifact] {d}: {type(e).__name__}: {e}", file=sys.stderr)
        return {}
    out = {}
    if not A.get("rows"):
        return out
    C = ATR.columns(A["rows"])
    for g in np.unique(C["push"][np.isfinite(C["push"])]).astype(int):
        m = C["push"] == g
        ok = m & np.isfinite(C["plan"]) & np.isfinite(C["art"])
        ph, n_ph = ATR.phantom(C, m)
        out[int(g)] = dict(n_c3_plans=int(ok.sum()),
                           artifact_mm_mean=float(C["art"][ok].mean()) if ok.any() else math.nan,
                           artifact_share=float(C["art"][ok].sum() / C["plan"][ok].sum()) if ok.any() and C["plan"][ok].sum() > 0 else math.nan,
                           planned_mm_mean=float(C["plan"][ok].mean()) if ok.any() else math.nan,
                           phantom_share=ph if ph is not None else math.nan, n_plans_tracked=n_ph)
    return out


def collect(batch):
    rows = []
    for d in sorted(glob.glob(os.path.join(batch, "*", "s*"))):
        if not os.path.isdir(d) or not os.path.basename(d)[1:].isdigit():
            continue
        cfg, seed = os.path.basename(os.path.dirname(d)), int(os.path.basename(d)[1:])
        sj, aj = os.path.join(d, "summary.json"), os.path.join(d, "attempts.jsonl")
        S = json.load(open(sj)) if os.path.exists(sj) else None
        att = (S or {}).get("attempts")
        if att is None and os.path.exists(aj):
            att = [json.loads(ln) for ln in open(aj) if ln.strip()]
        if not att:
            continue
        args = (S or {}).get("args") or {}
        mode, s, ce, theta = scaling(args) if args else ("?", math.nan, math.nan, "")
        pm = plan_metrics(d) if S is not None else {}
        dc = (S or {}).get("declutter") or {}
        for i, r in enumerate(att):
            row = dict(batch=os.path.basename(batch.rstrip("/")), config=cfg, scene=seed, seed=int(args.get("seed", seed)),
                       attempt=i, first_goal=i == 0, run_complete=S is not None, s_mode=mode, s=s, c_eta=ce,
                       mass_kg=float(args.get("mass", math.nan)), theta=theta,
                       scene_all_planner_graspable=dc.get("all_graspable"), scene_stop=dc.get("stop"),
                       series_file=os.path.relpath(os.path.join(d, "series", f"{r['attempt_id']}.csv"), batch))
            row.update(r)
            row.update(hand_labels(r))
            row.update(pm.get(i, {}))
            rows.append(row)
    return rows


def main():
    for batch in sys.argv[1:]:
        batch = os.path.abspath(os.path.expanduser(batch))
        rows = collect(batch)
        if not rows:
            print(batch, ": no attempts")
            continue
        cols = []
        for r in rows:
            cols += [k for k in r if k not in cols]
        with open(os.path.join(batch, "attempts.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, cols)
            w.writeheader()
            for r in rows:
                w.writerow({k: (json.dumps(v) if k in JSON_COLS and v is not None else
                                ("" if v is None or (isinstance(v, float) and math.isnan(v)) else v)) for k, v in r.items()})
        commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        jobs = json.load(open(os.path.join(batch, "jobs.json"))) if os.path.exists(os.path.join(batch, "jobs.json")) else {}
        json.dump(dict(protocol=dict(pos_tol_m=ER.POS_TOL, yaw_tol_rad=ER.YAW_TOL, t_limit_s=ER.T_LIMIT, levels={k: [v[0], v[1] if math.isfinite(v[1]) else None] for k, v in ER.LEVELS.items()}),
                       grasp_areas=ER.grasp_areas(), collect_commit=commit, configs=jobs,
                       scenes=sorted({r["scene"] for r in rows}), n_attempts=len(rows)),
                  open(os.path.join(batch, "run_config.json"), "w"), indent=1)
        n = len(rows)
        print(f"{batch}: {n} attempts, goal_success {sum(bool(r['goal_success']) for r in rows)}, hand_graspable "
              f"{sum(r.get('hand_graspable') is True for r in rows)} -> attempts.csv, run_config.json")


if __name__ == "__main__":
    main()
