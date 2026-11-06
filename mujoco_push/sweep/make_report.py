#!/usr/bin/env python3
"""Build <out>/analysis/report.html from analyze.py's effects.csv / goals.csv, jobs.json and the report template.

    ~/venvs/mjc3/bin/python sweep/analyze.py    --out runs/sweep_box_reset
    ~/venvs/mjc3/bin/python sweep/plot_goals.py --out runs/sweep_box_reset
    ~/venvs/mjc3/bin/python sweep/make_report.py --out runs/sweep_box_reset --compare runs/sweep_box

--compare adds the same configurations from a second sweep (here the chained-goal one) so the page can show
which effects hold in both. The page references analysis/goals/<param>_G<k>.png relative to itself.
"""
import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
STATS = ("n", "success", "time", "final_pos_err", "final_ang_err", "endgame", "repositions", "contact_c3",
         "contact_losses", "real_over_plan", "qp_fail_rate", "track_err_mm", "loop_ms")


def slug(param):
    return "".join(c if c.isalnum() else "_" for c in param)


def num(v):
    try:
        v = float(v)
        return None if v != v else round(v, 4)
    except (TypeError, ValueError):
        return None


def load(sweep):
    adir = os.path.join(os.path.abspath(sweep), "analysis")
    with open(os.path.join(adir, "effects.csv")) as fh:
        eff = {r["config"]: r for r in csv.DictReader(fh)}
    with open(os.path.join(adir, "goals.csv")) as fh:
        goals = list(csv.DictReader(fh))
    per_goal = {}
    for r in goals:
        d = per_goal.setdefault(r["config"], {})
        g = d.setdefault(int(r["goal"]), dict(reached=0, n=0, time=[], err=[], ang=[]))
        g["n"] += 1
        g["reached"] += int(r["success"])
        g["time"].append(float(r["time"]))
        g["err"].append(float(r["final_pos_err"]))
        g["ang"].append(float(r["final_ang_err"]))
    out = {}
    for c, d in per_goal.items():
        out[c] = [dict(reached=g["reached"], n=g["n"], time=round(sum(g["time"]) / g["n"], 2),
                       err_mm=round(1e3 * sum(g["err"]) / g["n"], 1), ang=round(sum(g["ang"]) / g["n"], 3))
                  for _, g in sorted(d.items())]
    return eff, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "runs", "sweep_box_reset"))
    ap.add_argument("--compare", default=None, help="second sweep directory with the same configurations")
    ap.add_argument("--label", default="every goal from the same start", help="short name of this sweep")
    ap.add_argument("--compare-label", default="chained goals", help="short name of the comparison sweep")
    ap.add_argument("--intro", default="", help="sentence(s) for the page intro describing this sweep")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    with open(os.path.join(out, "jobs.json")) as fh:
        jobs = json.load(fh)
    eff, pg = load(out)
    ceff, cpg = load(a.compare) if a.compare else ({}, {})
    rows = []
    for name, meta in jobs.items():
        if name not in eff:
            continue
        r = eff[name]
        d = dict(config=name, group=meta["group"], param=meta["param"], level=meta["level"], value=meta["value"],
                 base=meta.get("base", ""), slug=slug(meta["param"]) if meta["level"] != "base" else "",
                 goals=pg.get(name, []))
        d.update({k: num(r.get(k)) for k in STATS})
        if name in ceff:
            d["cmp"] = dict(success=num(ceff[name]["success"]), time=num(ceff[name]["time"]),
                            n=num(ceff[name]["n"]), goals=cpg.get(name, []))
        rows.append(d)
    with open(os.path.join(HERE, "report_template.html")) as fh:
        html = fh.read()
    import math
    try:
        with open(os.path.join(out, "goals.json")) as fh:
            goals = json.load(fh)["goals"]
    except (OSError, ValueError, KeyError):
        import importlib
        goals = importlib.import_module(os.environ.get("SWEEP_CONFIGS", "configs")).GOALS
    gl = [dict(x=round(g[0], 3), y=round(g[1], 3), yaw=round(math.degrees(g[2]))) for g in goals]
    fpath = os.path.join(out, "analysis", "findings.json")
    findings = json.load(open(fpath)) if os.path.exists(fpath) else []
    html = html.replace("/*__DATA__*/[]", json.dumps(rows)).replace("/*__GOALS__*/[]", json.dumps(gl))
    html = html.replace("/*__FINDINGS__*/[]", json.dumps(findings))
    html = (html.replace("__INTRO__", a.intro).replace("__THIS__", a.label).replace("__CMP__", a.compare_label)
            .replace("__SWEEP__", os.path.basename(out))
            .replace("__CMPDIR__", os.path.basename(os.path.abspath(a.compare)) if a.compare else "–"))
    path = os.path.join(out, "analysis", "report.html")
    with open(path, "w") as fh:
        fh.write(html)
    print(f"{len(rows)} configurations -> {path}")


if __name__ == "__main__":
    main()
