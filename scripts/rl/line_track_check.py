#!/usr/bin/env python3
"""Planned-line tracking (cp.line_track) in push_env on logged lean-stack robot pushes (src-f1, 2026-11-24).
Robot-recalibrated plant (fitted tracker model, impact e 1, landing stop). Per variant: sideways drift from the planned
line pin start -> target (end and max), progress along the line, success, neighbour stops, time."""
import json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import push_env as E
from cma_exec import logged_pushes

def main():
    P = logged_pushes(["pinpush_0853", "pinpush_1549"])
    import glob, re
    for p_ in P:                                   # logged first C3 tip incl. its height (logged_pushes sets z = hover)
        z_ = np.load(f"{os.path.expanduser('~/ci_mpc_runs/real/mpc_free')}/{p_['src']}/traj.npz", allow_pickle=True)
        i_ = np.where(z_["mode"] != -1)[0][0]
        p_["start_tip_logged"] = [float(v) for v in z_["ee"][i_]]
    tm = json.load(open(os.path.expanduser("~/ci_mpc_runs/rl/tracker_model.json")))
    trk = dict(trk_near=1e-3 * tm["near"]["xy_std_mm"], trk_near_yaw=math.radians(tm["near"]["yaw_std_deg"]),
               trk_jump_rate=tm["near"]["jumps_per_s"], trk_pos=1e-3 * tm["far"]["xy_std_mm"],
               trk_yaw=math.radians(tm["far"]["yaw_std_deg"]), latency=tm["latency_s"], trk_rate=tm["update_hz"], restitution=1.0)
    base = dict(progress_loops=64, buffer_distance=0.010, sample_clearance=0.008, progress_drop=0.1, ffa=dict(kmax=5.0))
    V = {f"line_track {w:g}": dict(base, line_track=w) for w in (0.0, 1.0, 3.0, 10.0)}
    jobs, meta = [], []
    for vn, th in V.items():
        for pi, p in enumerate(P):
            for sd in range(3):
                rr = E.sample_rand(np.random.default_rng(100 * pi + sd)); rr.update(trk)
                st = list(p["start_tip_logged"])          # lean stack: the logged first C3 sample (push height)
                jobs.append(dict(scene=p["scene"], theta=th, rand=rr, seed=sd, t_lim=40.0, start_tip=st, record=True, landing=True))
                meta.append((vn, pi))
    res = E.run_batch(jobs, 8)
    for vn in V:
        rows = []
        for (v, pi), r in zip(meta, res):
            if v != vn or r.get("stop") == "error" or not r.get("rec"): continue
            sc = P[pi]["scene"]; p0 = np.array(sc["pins"][sc["pin"]][:2]); tg = np.array(sc["target"][:2])
            u = (tg - p0) / np.linalg.norm(tg - p0); n = np.array([-u[1], u[0]])
            pin = np.array([q[1][:2] for q in r["rec"]]) - p0
            rows.append(dict(side_end=abs(pin[-1] @ n), side_max=np.abs(pin @ n).max(), along=(pin[-1] @ u) / np.linalg.norm(tg - p0),
                             succ=r["success"], nb=r["stop"] == "neighbour", land=r["stop"] == "landing", t=r["t"]))
        g = lambda k: np.array([x[k] for x in rows], float)
        print(f"{vn:14s}: sideways end median {1e3*np.median(g('side_end')):4.1f} mm (p90 {1e3*np.percentile(g('side_end'),90):4.1f}), max median {1e3*np.median(g('side_max')):4.1f} mm | "
              f"along {np.median(g('along')):.0%} | success {g('succ').mean():.0%} | nb stops {g('nb').mean():.0%} | landings {g('land').mean():.0%} | "
              f"t median {np.median(g('t')):.1f} s | n {len(rows)}", flush=True)

if __name__ == "__main__":
    main()
