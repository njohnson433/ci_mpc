#!/usr/bin/env python3
"""Score paired push_env diagnostic cells (same jobs / seeds, one planner or timing change per cell), split by planner
stack (N 7 honest vs N 12 default). First-30-s metrics as in the sbi diagnostics: success / neighbour / landing /
repositions (sbi_calib.sim_x on the tracked pose), episode time, C3 time, C3 approach set-point speed (tip > 6 mm from the
tracked outline, 60 ms steps); paired success difference vs the reference cell.
    score_diag_cells.py REF CELL [CELL ...]      (dirs under ~/ci_mpc_runs/rl/sbi_contact with jobs.pkl, meta.json,
                                                  out/results.pkl), e.g. diag_cfg diag_cfg_admm16 diag_lat_a8_x1p36
"""
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import push_env as E  # noqa: E402
import sbi_calib as S  # noqa: E402

BASE = os.path.expanduser("~/ci_mpc_runs/rl/sbi_contact")


def cell(name):
    d = os.path.join(BASE, name)
    J = pickle.load(open(d + "/jobs.pkl", "rb"))
    M = json.load(open(d + "/meta.json"))
    res = pickle.load(open(d + "/out/results.pkl", "rb"))
    out = {}
    for i, (j, m, r) in enumerate(zip(J, M, res)):
        if not r or r.get("stop") == "error":
            continue
        x = S.sim_x(r, m["target"])
        rec = [q for q in (r.get("rec") or []) if q[0] <= 30]
        c3 = sum(b[0] - a[0] for a, b in zip(rec[:-1], rec[1:]) if b[6] == "c3")
        rr = rec[::3]
        v = [np.linalg.norm(np.array(b[3][:2]) - np.array(a[3][:2])) / (b[0] - a[0]) for a, b in zip(rr[:-1], rr[1:])
             if b[6] == "c3" and len(b) > 8 and b[8] is not None and E._rect_sd(np.array(b[2][:2]), np.array(b[8]))[0] > 0.006]
        out[i] = dict(N=j["planner"]["N"], x=x, t=r["t"], c3=c3, v=v)
    return out


def main():
    names = sys.argv[1:]
    C = {n: cell(n) for n in names}
    ref = names[0]
    for N, stack in ((7, "honest"), (12, "default")):
        print(f"--- N {N} ({stack} stack)")
        common = sorted(set.intersection(*[set(i for i, v in C[n].items() if v["N"] == N) for n in names]))
        if not common:
            print("  (no jobs with this horizon in these cells)")
            continue
        for n in names:
            D = C[n]
            X = np.array([D[i]["x"] for i in common], float)
            v = [u for i in common for u in D[i]["v"]]
            d = np.array([D[i]["x"][0] - C[ref][i]["x"][0] for i in common])
            print(f"  {n:24s} n {len(common):3d} succ {np.nanmean(X[:, 0]):.2f} nb {np.nanmean(X[:, 1]):.2f} "
                  f"land {np.nanmean(X[:, 2]):.2f} repos {np.nanmean(X[:, 3]):.2f} | t {np.mean([D[i]['t'] for i in common]):4.1f} s "
                  f"C3 {np.mean([D[i]['c3'] for i in common]):4.1f} s | approach {1e3 * np.median(v) if v else float('nan'):5.1f} mm/s"
                  + ("" if n == ref else f" | paired succ vs {ref}: {d.mean():+.3f} (se {d.std() / np.sqrt(len(d)):.3f})"))


if __name__ == "__main__":
    main()
