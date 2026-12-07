#!/usr/bin/env python3
"""Per-arm totals over Isaac batch passes (the 12-03 S1 table layout): runs with a summary, runs truncated at the job
timeout (batch log rc=-9), goals reached / pushes, scenes done (all pins graspable), median sim time per run.
    arm_table.py --arms A B ... --dirs P1 P2 P3
"""
import argparse
import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import declutter_report as DR  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--dirs", nargs="+", required=True)
    a = ap.parse_args()
    print("| arm | runs | truncated | reached / pushes | scenes done | median sim s / run |")
    print("|---|---|---|---|---|---|")
    for arm in a.arms:
        R = []
        for d in a.dirs:
            for r in glob.glob(os.path.join(d, arm, "s*")):
                if os.path.exists(os.path.join(r, "summary.json")):
                    try:
                        R.append(DR.run_stats(r))
                    except Exception:
                        pass
        # count each (pass, seed) once
        trunc = sum(1 for d in a.dirs for m in set(re.findall(rf"FAIL {re.escape(arm)}/(s\d+) rc=-9",
                    "".join(open(f, errors="ignore").read() for f in glob.glob(os.path.join(d, "job_*.out"))))))
        reached, pushes = sum(r["reached"] for r in R), sum(r["pushes"] for r in R)
        done = sum(r["done"] for r in R)
        sim = np.nanmedian([r["sim"] for r in R]) if R else np.nan
        print(f"| {arm} | {len(R)} | {trunc} | {reached}/{pushes} = {reached / max(pushes, 1):.2f} | {done}/{len(R)} | {sim:.0f} |")


if __name__ == "__main__":
    main()
