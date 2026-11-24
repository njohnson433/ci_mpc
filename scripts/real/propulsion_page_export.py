#!/usr/bin/env python3
"""Export data + wrist-camera clip for the interactive propulsion-artefact page (2026-11-24).

OUT/clip.mp4   wrist camera frames of the window (re-encoded at 15 fps; frame i of the clip = camera frame i0 + i)
OUT/data.json  {meta, frame_t (push time of every clip frame), states (20 Hz), solves (every C3 solve in the window,
               replayed: plan pin pose after 0.9 s, plan tip path, exact-physics pin pose, plan / physics / real travel,
               missing friction in the plan, cost info: planner objective and true cost of the chosen plan and of the
               best constant push)}

  PYTHONPATH=~/.local/ros_numpy1 python3 scripts/real/propulsion_page_export.py OUT [--push pinpush_1216/push_5]
      [--window 60 82] [--cam cam_camera_1]
"""
import argparse
import csv
import json
import math
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import propulsion_budget as PB  # noqa: E402
import propulsion_costs as PC  # noqa: E402
import propulsion_storyboard as SB  # noqa: E402
import phantom_choice as PCH  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--push", default="pinpush_1216/push_5")
    ap.add_argument("--window", type=float, nargs=2, default=[60.0, 82.0])
    ap.add_argument("--cam", default="cam_camera_1")
    ap.add_argument("--curves", type=int, default=0, help="objective-vs-forced-travel curve for every solve (n points)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pdir = os.path.join(os.path.expanduser("~/ci_mpc_runs/real/mpc_free"), a.push)
    rdir = os.path.dirname(pdir)
    D = [json.loads(l) for l in open(os.path.join(pdir, "dash.jsonl"))]
    S = [d for d in D if d["type"] == "state" and d["data"].get("box") and d["data"].get("ee")]
    t0w = S[0]["ts"]
    ts = np.array([d["ts"] - t0w for d in S])
    goal = np.array(S[0]["data"]["goal"][:2])
    tz = S[0]["data"]["table_z"]
    pin = np.array([d["data"]["box"][:3] for d in S])
    tip = np.array([d["data"]["ee"][:3] for d in S])
    st_at = lambda t: int(np.clip(np.searchsorted(ts, t) - 1, 0, len(ts) - 1))  # noqa: E731
    w0, w1 = a.window

    states, last = [], -1.0
    for i, t in enumerate(ts):
        if w0 - 1 <= t <= w1 + 1 and t - last >= 0.05:
            last = t
            states.append([round(float(t), 3), *[round(float(v), 5) for v in pin[i]], round(float(tip[i, 0]), 5),
                           round(float(tip[i, 1]), 5), S[i]["data"].get("cmd_mode", ""), round(float(S[i]["data"].get("fn", 0.0)), 2)])

    c, _ = PB.setup(os.path.join(pdir, "summary.json"))
    c.reset_goal(goal, float(S[0]["data"]["goal"][2]))
    ct = None
    if a.curves:     # a separate controller with accurate OSQP for the probes (the robot settings accept inexact QPs)
        ct, _ = PB.setup(os.path.join(pdir, "summary.json"))
        ct.reset_goal(goal, float(S[0]["data"]["goal"][2]))
        ct.c3.o.osqp = dict(ct.c3.o.osqp, eps_abs=1e-9, eps_rel=1e-9, max_iter=50000, polishing=True, check_termination=25)
    solves = []
    for d in D:
        if d["type"] != "plan" or d["data"].get("mode") != "c3":
            continue
        t = d["ts"] - t0w
        if not (w0 - 1 <= t <= w1):
            continue
        k = st_at(t)
        bx, ee = S[k]["data"]["box"], S[k]["data"]["ee"]
        u = goal - np.array(bx[:2])
        u /= np.linalg.norm(u)
        x = SB.x_of(bx, ee, tz)
        try:
            r = SB.solve(c, x, u)
            ci = PC.cost_info(c, x, u)
        except Exception:                                        # noqa: BLE001
            continue
        X, f = r["X"], r["phys"][-1]
        cv = None
        if ct is not None:
            try:
                q = PCH.curve(ct, x, u, n_d=a.curves)
                rw = sorted(q["rows"], key=lambda z: z["d"])
                cv = dict(d_star=round(q["d_star"], 2), d=[round(z["d"], 2) for z in rw], J=[round(z["J"], 1) for z in rw],
                          task=[round(z["task"], 1) for z in rw], pen=[round(z["pen"], 1) for z in rw],
                          real=[round(z["real"], 2) for z in rw])
            except Exception:                                    # noqa: BLE001
                cv = None
        k9 = st_at(t + 0.9)
        A = r["A"]
        yq = lambda q: round(SB.yaw_q(q / np.linalg.norm(q)), 4)  # noqa: E731
        solves.append(dict(
            t=round(float(t), 3), plan_pin=[round(float(X[-1, 7]), 5), round(float(X[-1, 8]), 5), yq(X[-1, 3:7])],
            tip_path=[[round(float(p[0]), 5), round(float(p[1]), 5)] for p in X[:, 0:2]],
            phys_pin=[round(float(f[7]), 5), round(float(f[8]), 5), yq(f[3:7])],
            plan=round(1e3 * r["plan"], 2), phys=round(1e3 * r["physv"], 2),
            real=round(1e3 * float((pin[k9, :2] - pin[k, :2]) @ u), 2),
            art=round(1e3 * A["art"], 1) if A["n_slide"] else None,
            vh=[round(float(v), 3) for v in A["vh"]] if A["n_slide"] else None,
            cost=dict(qp_plan=round(ci["qp_plan"]), qp_push=round(ci["qp_phys_min"]), true_plan=round(ci["true_plan"]),
                      true_push=round(ci["true_best"]), push_F=round(1e3 * ci["true_best_F"])), curve=cv))
        if len(solves) % 40 == 0:
            print(f"{len(solves)} solves", flush=True)

    rows = list(csv.DictReader(open(os.path.join(rdir, a.cam + ".avi.frames.csv"))))
    cw = np.array([float(r["wall"]) for r in rows]) - t0w
    i0, i1 = int(np.searchsorted(cw, w0)), int(np.searchsorted(cw, w1))
    clip = os.path.join(a.out, "clip.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", os.path.join(rdir, a.cam + ".mp4"), "-vf",
                    f"select=between(n\\,{i0}\\,{i1 - 1}),setpts=N/15/TB", "-r", "15", "-an", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", clip], check=True)
    meta = dict(push=a.push, goal=[round(float(v), 5) for v in goal], half=[0.0195, 0.005], tip_r=0.003,
                mumg=round(1e3 * c.pp.mu_ground * c.pp.m_obj * 9.81, 1), window=[w0, w1], fps=15,
                outcome="timed out after 120 s")
    json.dump(dict(meta=meta, frame_t=[round(float(v), 3) for v in cw[i0:i1]], states=states, solves=solves),
              open(os.path.join(a.out, "data.json"), "w"), separators=(",", ":"))
    print(f"wrote {a.out}: {len(solves)} solves, {i1 - i0} frames, data {os.path.getsize(os.path.join(a.out, 'data.json')) / 1e3:.0f} kB, "
          f"clip {os.path.getsize(clip) / 1e6:.1f} MB")
    _ = math


if __name__ == "__main__":
    main()
