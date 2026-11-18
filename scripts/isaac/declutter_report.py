#!/usr/bin/env python3
"""Scoreboard of Isaac pin-declutter runs (c3plus_batch.py PD* configs): <out>/<config>/s<seed>/{summary.json,log.jsonl}.

Per config, over the scenes it ran:
  done     scenes ending with every pin graspable (grasp rule of the run: --grasp-margin, head only)
  pushes   median declutter pushes; reached = pushes that reached their own goal
  repos    median repositioning switches per push (log.jsonl mode c3 -> repos), the "approaches but never pushes" symptom
  viol     median last-round ADMM violation in C3 solves (unconverged complementarity = phantom propulsion, pinpush_1214)
  sim      median sim time; off = pins off the table; moved = median collateral displacement of untargeted pins [mm]
  declutter_report.py <out> [--configs PDG PDG8 ...] [--scenes 0 1 ...]
"""
import argparse
import json
import os

import numpy as np


def run_stats(d):
    s = json.load(open(os.path.join(d, "summary.json")))
    dc = s.get("declutter") or {}
    out = dict(done=bool(dc.get("all_graspable")), pushes=dc.get("n_pushes", 0),
               reached=sum(1 for p in dc.get("pushes", []) if p.get("success") or p.get("reached")),
               sim=dc.get("sim_time", np.nan), off=dc.get("off_table", 0), start=dc.get("start_graspable"),
               final=dc.get("final_graspable"), n=len(dc.get("states", [[]])[0]) if dc.get("states") else None)
    mv = dc.get("moved_mm")
    out["moved"] = float(np.median(mv)) if mv else np.nan
    repos, viol, prev = 0, [], None
    lf = os.path.join(d, "log.jsonl")
    if os.path.exists(lf):
        for line in open(lf):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if prev == "c3" and r.get("mode") == "repos":
                repos += 1
            prev = r.get("mode")
            v = r.get("viol")
            if r.get("mode") == "c3" and v:
                viol.append(float(v[-1]) if isinstance(v, list) else float(v))
    out["repos_per_push"] = repos / max(out["pushes"], 1)
    out["viol"] = float(np.median(viol)) if viol else np.nan
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--scenes", nargs="*", type=int, default=None)
    a = ap.parse_args()
    cfgs = a.configs or sorted(c for c in os.listdir(a.out) if c.startswith("PD") and os.path.isdir(os.path.join(a.out, c)))
    print(f"{'config':10s} {'scenes':>6s} {'done':>6s} {'pushes':>7s} {'reached':>8s} {'repos/push':>10s} {'viol':>6s} "
          f"{'sim s':>6s} {'off':>4s} {'moved':>6s}")
    for c in cfgs:
        rows = []
        for sd in sorted(os.listdir(os.path.join(a.out, c))):
            if not sd.startswith("s") or (a.scenes is not None and int(sd[1:]) not in a.scenes):
                continue
            d = os.path.join(a.out, c, sd)
            if os.path.exists(os.path.join(d, "summary.json")):
                try:
                    rows.append(run_stats(d))
                except Exception as e:                         # noqa: BLE001
                    print(f"  {c}/{sd}: {e}")
        if not rows:
            continue
        f = lambda k: np.nanmedian([r[k] for r in rows])      # noqa: E731
        print(f"{c:10s} {len(rows):6d} {sum(r['done'] for r in rows):3d}/{len(rows):<2d} {f('pushes'):7.1f} "
              f"{sum(r['reached'] for r in rows):3d}/{sum(r['pushes'] for r in rows):<4d} {f('repos_per_push'):10.1f} "
              f"{f('viol'):6.1f} {f('sim'):6.0f} {sum(r['off'] for r in rows):4d} {f('moved'):6.1f}")


if __name__ == "__main__":
    main()
