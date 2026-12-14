"""Hand-check labels for stop-and-go runs (2026-12-10): attempts.csv -> attempts_labeled.csv in each run dir.

  ~/IsaacLab/.venv/bin/python scripts/h1/label_sg.py RUN_DIR [RUN_DIR ...]     (coal with qhull: the IsaacLab venv)

RUN_DIR = any dir containing <config>/s<seed>/attempts.csv. Labels (s1_episode.LABEL_FIELDS) from the logged poses only
(s1_planner.label_attempts): hand check at the final pose and at the goal pose, plan_push's 2-D rule at the final pose,
with the run's grasp margin (run_config.json). Existing attempts_labeled.csv files are left alone (--force to redo).

--hand v2 (2026-12-13, spec docs/RL_H3.md §17 on rl-h3): recompute graspability with grasp_check.check_v2 (pre-grasp gap
hand.pregrasp_gap_mm, closing sweep, part between the pads) from the same logged poses, into NEW columns
hand_graspable_v2, goal_pose_graspable_v2, grasp_final_v2 (JSON per closing yaw: ok, first failed rule, closest id),
grasp_goal_v2, hand_gap_mm, next to the unchanged v1 columns (taken from the run's attempts_labeled.csv if present, else
recomputed). Written to attempts_labeled_v2.csv, so existing files stay byte-identical; --out-root ROOT writes it to
ROOT/<path relative to the RUN_DIR argument> instead of the run dir (read-only inputs). v1 stays the H1 label.

--off-table FILE (--hand v2, 2026-12-14): per-attempt off-table classification (the vec evaluation's
off_table_<batch>.json: rows with run, attempt_idx, off_table, target_off). Adds columns off_table (any body left the
table) and target_off_table, keeps the pose-only check result in hand_graspable_v2_pose, and sets hand_graspable_v2 =
False where the target left the table (the hand check sees only the logged pose, not the table edge). Every attempt
must have a row in FILE. v1 columns stay pose-only.
"""
import os as _os  # noqa: E402  (environment check before numpy is imported)
import sys as _sys  # noqa: E402
if __name__ == "__main__":
    _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "ci_mpc_planner"))
    from ci_mpc_planner import run_env as _run_env
    _run_env.require(_os.path.basename(__file__))
import argparse
import csv
import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
from ci_mpc_planner import s1_planner as SP  # noqa: E402


def _num(v):
    if v in ("", None):
        return None
    if v in ("True", "False"):
        return v == "True"
    try:
        return float(v)
    except ValueError:
        return v


def _v2_cols(tag, g):
    return json.dumps([dict(grasp_yaw=math.radians(q["yaw_deg"]), ok=q["ok"], why=q["why"], closest_id=q["closest"],
                            table_clearance=q["table_clearance_mm"]) for q in g.get("candidates", [])])


def label_v2(rows, chk):
    """v2 columns for labelled rows (pure function of the logged poses, like SP.label_attempts)."""
    out = []
    for r in rows:
        kinds = json.loads(r["kinds"])
        F, G = np.array(json.loads(r["final_poses"])), np.array(json.loads(r["goal_set_poses"]))
        k = int(r["target_id"])
        gf = chk.check(k, kinds, F)
        gg = chk.check(k, kinds, G, pose_k=[r["goal_x"] * 1e-3, r["goal_y"] * 1e-3, r["goal_yaw"]])
        out.append(dict(r, hand_graspable_v2=gf["graspable"], goal_pose_graspable_v2=gg["graspable"],
                        grasp_final_v2=_v2_cols("final", gf), grasp_goal_v2=_v2_cols("goal", gg),
                        hand_gap_mm=gf.get("gap_mm")))
    return out


def apply_off_table(rows, off, run_key):
    """off-table columns; hand_graspable_v2 False where the target left the table. off: {(cfg, seed, idx): row}."""
    out = []
    for i, r in enumerate(rows):
        o = off.get(run_key + (i,))
        assert o is not None, f"no off-table row for {run_key} attempt {i}"
        pose = r.get("hand_graspable_v2_pose", r["hand_graspable_v2"])
        out.append(dict(r, off_table=bool(o["off_table"]), target_off_table=bool(o["target_off"]),
                        hand_graspable_v2_pose=pose, hand_graspable_v2=bool(pose) and not o["target_off"]))
    return out


_OFF = {}


def _one(job):
    f, out, hand, force = job
    if os.path.exists(out) and not force:
        return 0
    rows = [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(open(f))]
    if not rows:
        return 0
    v1f = os.path.join(os.path.dirname(f), "attempts_labeled.csv")
    if hand == "v2" and os.path.exists(v1f):
        lab = [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(open(v1f))]
        assert len(lab) == len(rows), f"{v1f}: {len(lab)} rows vs {len(rows)} in attempts.csv"
    else:
        rc = json.load(open(os.path.join(os.path.dirname(f), "run_config.json")))
        margin = float(rc["args"].get("grasp_margin", 0.012))
        lab = SP.label_attempts(rows, SP.CoalGraspChecker("v1"), SP.PlanPushGoalSetter(margin=margin))
    if hand == "v2":
        lab = label_v2(lab, SP.CoalGraspChecker("v2"))
        if _OFF:
            lab = apply_off_table(lab, _OFF, tuple(os.path.dirname(f).split(os.sep)[-2:]))
    cols = list(dict.fromkeys(k for r in lab for k in r))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".tmp", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(lab)
    os.replace(out + ".tmp", out)
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--hand", choices=["v1", "v2"], default="v1",
                    help="v1 (default): attempts_labeled.csv; v2: + check_v2 columns -> attempts_labeled_v2.csv")
    ap.add_argument("--out-root", default="", help="--hand v2: write under ROOT/<path relative to each RUN_DIR>")
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--off-table", default="", help="--hand v2: off_table_<batch>.json; target off the table -> "
                    "hand_graspable_v2 False")
    a = ap.parse_args()
    assert not a.out_root or a.hand == "v2", "--out-root is for --hand v2"
    assert not a.off_table or a.hand == "v2", "--off-table is for --hand v2"
    if a.off_table:
        for o in json.load(open(a.off_table))["rows"]:
            _OFF[tuple(o["run"].rstrip(os.sep).split(os.sep)[-2:]) + (int(o["attempt_idx"]),)] = o
    name = "attempts_labeled.csv" if a.hand == "v1" else "attempts_labeled_v2.csv"
    jobs = []
    for d in a.dirs:
        for f in sorted(glob.glob(os.path.join(d, "**", "attempts.csv"), recursive=True)):
            rd = os.path.dirname(f)
            od = os.path.join(a.out_root, os.path.relpath(rd, d)) if a.out_root else rd
            jobs.append((f, os.path.join(od, name), a.hand, a.force))
    if a.procs > 1:
        import multiprocessing as mp
        with mp.Pool(a.procs) as pool:
            n = sum(pool.imap_unordered(_one, jobs, chunksize=8))
    else:
        n = sum(_one(j) for j in jobs)
    print(f"labelled {n} run dirs ({a.hand})")


if __name__ == "__main__":
    main()
