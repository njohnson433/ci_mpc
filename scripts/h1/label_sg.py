"""Hand-check labels for stop-and-go runs (2026-12-10): attempts.csv -> attempts_labeled.csv in each run dir.

  ~/IsaacLab/.venv/bin/python scripts/h1/label_sg.py RUN_DIR [RUN_DIR ...]     (coal with qhull: the IsaacLab venv)

RUN_DIR = any dir containing <config>/s<seed>/attempts.csv. Labels (s1_episode.LABEL_FIELDS) from the logged poses only
(s1_planner.label_attempts): hand check at the final pose and at the goal pose, plan_push's 2-D rule at the final pose,
with the run's grasp margin (run_config.json). Existing attempts_labeled.csv files are left alone (--force to redo).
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
import os
import sys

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    chk = SP.CoalGraspChecker()
    n = 0
    for d in a.dirs:
        for f in sorted(glob.glob(os.path.join(d, "**", "attempts.csv"), recursive=True)):
            out = os.path.join(os.path.dirname(f), "attempts_labeled.csv")
            if os.path.exists(out) and not a.force:
                continue
            rows = [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(open(f))]
            if not rows:
                continue
            rc = json.load(open(os.path.join(os.path.dirname(f), "run_config.json")))
            margin = float(rc["args"].get("grasp_margin", 0.012))
            lab = SP.label_attempts(rows, chk, SP.PlanPushGoalSetter(margin=margin))
            cols = list(dict.fromkeys(k for r in lab for k in r))
            with open(out + ".tmp", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=cols)
                w.writeheader()
                w.writerows(lab)
            os.replace(out + ".tmp", out)
            n += 1
    print(f"labelled {n} run dirs")


if __name__ == "__main__":
    main()
