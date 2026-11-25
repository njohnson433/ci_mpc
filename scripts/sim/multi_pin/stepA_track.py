"""Step A of the deep dive (2026-11-25): does C3 track a time-indexed pin reference?

For every push (goal) of the given runs: reference = straight line pin start -> goal, advancing at REF_SPEED from the first
contact (tip within 2 mm of the pin, C3's own geometry) - rebuilt the same way for every config, so a run without the
reference (end goal only) is measured identically. Per push, over the time from contact to the end of the push:
cross-track error (sideways from the line), along-track lag (reference ahead of the pin), max sideways drift / mm moved.

  python3 scripts/sim/multi_pin/stepA_track.py OUT_DIR CONFIG [CONFIG ...]   (OUT_DIR/CONFIG/s*/)
"""
import glob
import json
import os
import re
import sys

import numpy as np

R = "/home/njohnson/franka_ros2_ws/src/ci_mpc"
sys.path.insert(0, R + "/ci_mpc_planner")
from ci_mpc_planner.c3plus.lcs import ObjectGeometry, quat_yaw, quat_to_mat  # noqa: E402
from ci_mpc_planner.c3plus.objects import make_object  # noqa: E402

G = ObjectGeometry(make_object("pin", 0.0226), 4)
REF_SPEED, R_TIP = float(os.environ.get("REF_SPEED", "0.01")), 0.00307


def push_metrics(run):
    Z = np.load(run + "/traj.npz", allow_pickle=True)
    log = open(run + "/run.log").read()
    goals = [tuple(map(float, m)) for m in re.findall(r"push pin \d+ to \(([-0-9.]+), ([-0-9.]+), ([-0-9.]+) deg\)", log)]
    reached = {int(m.group(1)) for m in re.finditer(r"goal (\d+) reached", log)}
    out = []
    for gi, gl in enumerate(goals):
        m = np.where(Z["goal"] == gi)[0]
        if len(m) < 20:
            continue
        t, P, Y, E = Z["t"][m], Z["obj"][m, :2], Z["yaw"][m], Z["ee"][m]
        p0, g = P[0], np.array(gl[:2])
        Lr = float(np.linalg.norm(g - p0))
        if Lr < 0.01:
            continue
        u = (g - p0) / Lr
        n = np.array([-u[1], u[0]])
        t0 = None
        for i in range(len(t)):
            phi, _, _ = G.nearest_to_sphere(np.array([E[i, 0], E[i, 1], 0.008]), quat_to_mat(quat_yaw(Y[i])),
                                            np.array([P[i, 0], P[i, 1], G.h]))
            if phi - R_TIP <= 0.002 and E[i, 2] < 0.015:
                t0 = t[i]
                break
        if t0 is None:
            continue
        k = t >= t0
        s_ref = np.minimum(REF_SPEED * (t[k] - t0), Lr)
        along = (P[k] - p0) @ u
        cross = (P[k] - p0) @ n
        moved = np.linalg.norm(P[k] - p0, axis=1).max()
        out.append(dict(cross_med=1e3 * float(np.median(np.abs(cross))), cross_max=1e3 * float(np.abs(cross).max()),
                        lag_med=1e3 * float(np.median(s_ref - along)), err_med=1e3 * float(np.median(np.hypot(s_ref - along, cross))),
                        drift=float(np.abs(cross).max() / max(moved, 1e-3)) if moved > 0.005 else np.nan,
                        reached=gi in reached, dur=float(t[-1] - t0), L=1e3 * Lr))
    return out


def main():
    out_dir = sys.argv[1]
    for cfg in sys.argv[2:]:
        rows, ms = [], []
        for run in sorted(glob.glob(os.path.join(out_dir, cfg, "s*"))):
            rows += push_metrics(run)
            for l in open(run + "/log.jsonl"):
                ms.append(json.loads(l).get("wall_ms", np.nan))
        if not rows:
            print(cfg, "no pushes"); continue
        a = {k: np.array([r[k] for r in rows], float) for k in rows[0]}
        print(f"{cfg:16s}: pushes {len(rows):3d} reached {int(a['reached'].sum())} | error to reference median {np.nanmedian(a['err_med']):5.1f} mm"
              f" (sideways {np.nanmedian(a['cross_med']):4.1f}, lag {np.nanmedian(a['lag_med']):+5.1f}) | max sideways median {np.nanmedian(a['cross_max']):4.1f} mm"
              f" | drift / mm moved {np.nanmedian(a['drift']):.2f} | push time median {np.nanmedian(a['dur']):4.1f} s"
              f" | planner wall ms median {np.nanmedian(ms):.0f} p90 {np.nanpercentile(ms, 90):.0f}")


if __name__ == "__main__":
    main()
