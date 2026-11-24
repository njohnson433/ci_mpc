#!/usr/bin/env python3
"""Per-push robot metrics for the honest-stack vs baseline comparison and the push_env recalibration targets
(ci-mpc-45, 2026-11-24). Reads each push's dash.jsonl (+ summary.json):

  stop            stop reason (graspable / neighbour / ...; '(stopped)' if the run was interrupted)
  dur             push duration [s] (first to last tracked state)
  static          time with the tip within 25 mm of the pin centre and the pin moving < 1 mm/s (1 s window) [s]
  repos           number of repos phases (mode switches into 'repos')
  f_xy            peak horizontal wrist force [N]
  moved           pin start -> end displacement [mm]
  side            share of near-pin C3-plan states (tip-pin < 25 mm) with the tip behind (cos > 0.7), beside
                  (-0.3..0.3 plus oblique), in front (cos < -0.3); cos of (pin -> tip) vs (goal -> pin)

  honest_run_stats.py RUN_DIR [RUN_DIR ...] [--json out.json]
"""
import argparse
import glob
import json
import os
import re

import numpy as np


def push_stats(p):
    try:
        S = json.load(open(os.path.join(p, "summary.json")))
    except Exception:                                            # noqa: BLE001
        S = {}
    st = S.get("stop")
    st = st.get("reason") if isinstance(st, dict) else st
    goal = (S.get("declutter") or {}).get("target")
    D = []
    for line in open(os.path.join(p, "dash.jsonl")):
        try:
            D.append(json.loads(line))
        except Exception:                                        # noqa: BLE001
            pass
    St = [d["data"] for d in D if d["type"] == "state" and d["data"].get("box") and d["data"].get("ee")]
    P = [d["data"] for d in D if d["type"] == "plan"]
    if len(St) < 5:
        return None
    t = np.array([s["t"] for s in St])
    b = np.array([s["box"][:2] for s in St])
    e = np.array([s["ee"][:2] for s in St])
    if goal is None and St[0].get("goal"):
        goal = St[0]["goal"]
    static = 0.0
    for i in range(1, len(t)):
        dt = t[i] - t[i - 1]
        if dt > 0.5:
            continue
        j = np.searchsorted(t, t[i] - 1.0)
        v = np.linalg.norm(b[i] - b[j]) / max(t[i] - t[j], 1e-3)
        if np.linalg.norm(e[i] - b[i]) < 0.025 and v < 0.001:
            static += dt
    nrep, prev = 0, None
    for x in P:
        m = x.get("mode")
        if m == "repos" and prev != "repos":
            nrep += 1
        prev = m
    side = dict(behind=0, beside=0, front=0)
    if goal is not None:
        g = np.array(goal[:2], float)
        for i in range(len(t)):
            if np.linalg.norm(e[i] - b[i]) >= 0.025:
                continue
            u = b[i] - g
            w = e[i] - b[i]
            if np.linalg.norm(u) < 1e-4 or np.linalg.norm(w) < 1e-4:
                continue
            c = float(np.dot(u, w) / np.linalg.norm(u) / np.linalg.norm(w))
            side["behind" if c > 0.7 else "front" if c < -0.3 else "beside"] += 1
    f = max((np.linalg.norm(s["f"][:2]) for s in St if s.get("f")), default=float("nan"))
    return dict(push=os.path.basename(p), stop=st or "(stopped)", dur=float(t[-1] - t[0]), static=float(static),
                repos=nrep, f_xy=float(f), moved=float(1e3 * np.linalg.norm(b[-1] - b[0])), side=side)


def run_stats(run):
    ps = sorted([p for p in glob.glob(os.path.join(run, "push_*")) if re.search(r"push_\d+$", p)],
                key=lambda s: int(s.split("_")[-1]))
    return [r for r in (push_stats(p) for p in ps if os.path.exists(os.path.join(p, "dash.jsonl"))) if r]


def summary(rows):
    d = np.array([r["dur"] for r in rows])
    s = np.array([r["static"] for r in rows])
    sd = {k: sum(r["side"][k] for r in rows) for k in ("behind", "beside", "front")}
    n = max(sum(sd.values()), 1)
    return dict(n=len(rows), graspable=sum(r["stop"] == "graspable" for r in rows),
                neighbour=sum(r["stop"] == "neighbour" for r in rows), dur_med=float(np.median(d)),
                static_share=float(s.sum() / max(d.sum(), 1e-9)), repos_per_push=float(np.mean([r["repos"] for r in rows])),
                f_xy_med=float(np.nanmedian([r["f_xy"] for r in rows])),
                side_share={k: v / n for k, v in sd.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--json")
    a = ap.parse_args()
    out = {}
    for run in a.runs:
        rows = run_stats(run)
        for r in rows:
            print(f"{os.path.basename(run)} {r['push']}: {r['stop']:10s} {r['dur']:6.1f} s  static {r['static']:5.1f} s  "
                  f"repos {r['repos']:2d}  f_xy {r['f_xy']:.1f} N  moved {r['moved']:.0f} mm  side {r['side']}")
        if rows:
            sm = summary(rows)
            print(f"== {os.path.basename(run)}: {json.dumps(sm)}")
            out[os.path.basename(run)] = dict(pushes=rows, summary=sm)
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
