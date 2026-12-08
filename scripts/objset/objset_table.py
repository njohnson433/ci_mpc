#!/usr/bin/env python3
"""S1 object-set baseline table from c3plus_batch output dirs (OS_<task><arm>_<object>/s<seed>).

    python3 scripts/objset/objset_table.py --dirs ~/ci_mpc_runs/isaac_c3plus/objset_p1 [...] [--arms B A] [--md out.md]

Arranging (one goal per run): success = the controller's own goal check (5 mm and the config's yaw tolerance, the existing
score), pos5 = final position error <= 5 mm, pos5+0.1rad = pos5 and final yaw error (mod the object's symmetry) <= 0.1 rad
(new, separate column); time per goal = median sim time of the successful goals.
Decluttering: goals reached / pushes (the S1 score: a push counts when it reached its goal at 5 mm or made the pushed
object graspable), scenes done (every object graspable), time per reached goal = median sim time of reached pushes.
Runs without summary.json are listed with the first matching error line of their logs (failure reason).
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "ci_mpc_planner"))
from ci_mpc_planner.c3plus import object_set as OS  # noqa: E402

ERR = re.compile(r"(Traceback|\w+Error\b|error:|Killed|Segmentation fault|out of memory)")
BENIGN = re.compile(r"Failed to startup plugin|\[Warning\]")


def fail_reason(rd):
    for f in ("run.log", "isaac.log"):
        p = os.path.join(rd, f)
        if os.path.exists(p):
            lines = open(p, errors="ignore").read().splitlines()
            hits = [ln.strip() for ln in lines if ERR.search(ln) and not BENIGN.search(ln)]
            if hits:
                return hits[-1][:160]
    return "no summary.json (no error line; truncated / killed?)"


def finished(d, key):
    log = os.path.join(d, "batch.log")
    return os.path.exists(log) and re.search(rf"(done|FAIL) {re.escape(key)} ", open(log, errors="ignore").read())


def runs(dirs, cfg):
    out = {}
    for d in dirs:
        for rd in sorted(glob.glob(os.path.join(d, cfg, "s*"))):
            s = int(os.path.basename(rd)[1:])
            if s in out and out[s][0] is not None:
                continue
            p = os.path.join(rd, "summary.json")
            if os.path.exists(p):
                out[s] = (json.load(open(p)), rd)
            elif finished(d, f"{cfg}/s{s}"):             # ended without summary: a failure; still running: skipped
                out[s] = (None, rd)
    return out


def arrange_cell(R):
    ok = [r for r, _ in R.values() if r is not None]
    res = [x for r in ok for x in r["results"]]
    n = len(res)
    if n == 0:
        return dict(n=0), [fail_reason(rd) for r, rd in R.values() if r is None]
    succ = [x for x in res if x["success"]]
    p5 = [x for x in res if x["pos_err"] <= 0.005]
    p5a = [x for x in p5 if x["ang_err"] <= 0.1]
    t = float(np.median([x["time"] for x in succ])) if succ else np.nan
    return dict(n=n, succ=len(succ), p5=len(p5), p5a=len(p5a), t=t), \
        [fail_reason(rd) for r, rd in R.values() if r is None]


def declutter_cell(R):
    ok = [r for r, _ in R.values() if r is not None]
    if not ok:
        return dict(runs=0), [fail_reason(rd) for r, rd in R.values() if r is None]
    pushes = [p for r in ok for p in (r.get("declutter") or {}).get("pushes", [])]
    reached = [p for p in pushes if p.get("success") or p.get("reached")]
    done = sum(1 for r in ok if (r.get("declutter") or {}).get("all_graspable"))
    t = float(np.median([p["time"] for p in reached if "time" in p])) if reached else np.nan
    return dict(runs=len(ok), pushes=len(pushes), reached=len(reached), done=done, t=t), \
        [fail_reason(rd) for r, rd in R.values() if r is None]


def pct(a, b):
    return f"{a}/{b} ({100 * a / b:.0f} %)" if b else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--arms", nargs="+", default=["B", "A"])
    ap.add_argument("--md", default="")
    a = ap.parse_args()
    dirs = [os.path.expanduser(d) for d in a.dirs]
    L = ["| object | mass | shape | split | arm | arr success | arr pos 5 mm | arr pos 5 mm + 0.1 rad | arr s / goal | "
         "dec reached / pushes | dec scenes done | dec s / goal | failures |", "|" + "---|" * 13]
    for name in OS.NAMES:
        o = OS.OBJECTS[name]
        for arm in a.arms:
            ca, fa = arrange_cell(runs(dirs, f"OS_arr{arm}_{name}"))
            cd, fd = declutter_cell(runs(dirs, f"OS_dec{arm}_{name}"))
            fails = sorted(set(fa + fd))
            n_f = len(fa) + len(fd)
            row = [name, f"{o['mass'] * 1e3:g} g", o["shape"], o["split"], arm,
                   pct(ca.get("succ", 0), ca["n"]), pct(ca.get("p5", 0), ca["n"]), pct(ca.get("p5a", 0), ca["n"]),
                   f"{ca.get('t', np.nan):.1f}" if ca["n"] else "-",
                   pct(cd.get("reached", 0), cd.get("pushes", 0)) if cd.get("runs") else "-",
                   pct(cd.get("done", 0), cd["runs"]) if cd.get("runs") else "-",
                   f"{cd.get('t', np.nan):.1f}" if cd.get("runs") else "-",
                   (f"{n_f} runs: " + "; ".join(fails[:2])) if n_f else ""]
            L.append("| " + " | ".join(row) + " |")
    txt = "\n".join(L)
    print(txt)
    if a.md:
        open(a.md, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
