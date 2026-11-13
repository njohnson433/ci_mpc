#!/usr/bin/env python3
"""Offline replay of the tracker's per-frame box fit on dumped Isaac clouds (PERC_DUMP=1 -> <run>/clouds/*.npz)
against ground truth (<run>/traj.npz), 2026-11-13. Iterates on ci_mpc_perception.tracking without new Isaac runs.

    python3 scripts/perception_replay.py RUN_DIR [--table-z 0.2]

Per camera: fraction of frames with a box fit, centre error of the raw fit ("naive") and of the size-prior-anchored
centre (edge support), and how often anchoring was used / unresolved. Size prior per camera = median extents of its
full-view fits (as the tracker learns it).
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ci_mpc_perception"))
from ci_mpc_perception import tracking as T  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--table-z", type=float, default=0.2)
    ap.add_argument("--table", type=float, nargs=4, default=[0.2, -0.4, 0.8, 0.4])
    a = ap.parse_args()
    z = np.load(os.path.join(a.run, "traj.npz"), allow_pickle=True)
    t, obj, yaw = z["t"], z["obj"], z["yaw"]
    lo, hi = a.table[:2], a.table[2:]
    per = {}
    for f in sorted(glob.glob(os.path.join(a.run, "clouds", "*.npz"))):
        d = np.load(f)
        cam = os.path.basename(f).rsplit("_", 1)[0]
        ts = float(d["t"])
        if ts < t[0] or ts > t[-1]:
            continue
        i = np.searchsorted(t, ts).clip(0, len(t) - 1)
        P = d["P"].astype(float)
        table = P[(np.abs(P[:, 2] - a.table_z) < 0.006) & (P[:, 0] > lo[0]) & (P[:, 0] < hi[0]) & (P[:, 1] > lo[1])
                  & (P[:, 1] < hi[1])]
        Q = T.object_points(P, a.table_z, lo, hi, d["T_hand"])
        fits = [g for g in (T.fit_top(c) for c in T.clusters(Q)) if g is not None and g["top"] > a.table_z + 0.015]
        for g in fits:
            g["edges"] = T.edge_support(g, table)
        per.setdefault(cam, []).append((ts, obj[i, :2], yaw[i], fits, np.linalg.norm(d["T_hand"][:2, 3] - obj[i, :2])))
    for cam, rows in per.items():
        full = []
        for ts, g, gy, fits, _ in rows:
            if fits:
                k = int(np.argmin([np.linalg.norm(f["xy"] - g) for f in fits]))
                ya, ext = T.align_yaw(fits[k]["yaw"], fits[k]["ext"], gy)
                full.append(ext)
        size = np.percentile(np.array(full), 90, axis=0) if full else None   # full views are the largest
        en, ea, used, unres, nfit, near = [], [], 0, 0, 0, []
        for ts, g, gy, fits, dh in rows:
            if not fits:
                continue
            k = int(np.argmin([np.linalg.norm(f["xy"] - g) for f in fits]))
            f = fits[k]
            nfit += 1
            ya, ext = T.align_yaw(f["yaw"], f["ext"], gy, size)
            xy, n, nu = T.anchored_center(f, ya, ext, size, f["edges"])
            used += n > 0
            unres += nu > 0
            en.append(np.linalg.norm(f["xy"] - g))
            ea.append(np.linalg.norm(xy - g))
            near.append(dh < 0.15)
        en, ea, near = np.array(en), np.array(ea), np.array(near)
        print(f"{cam}: {len(rows)} frames, with fit {nfit / len(rows):.2f}, size prior {np.round(size * 1e3) if size is not None else '-'} mm; "
              f"naive med / p90 {np.median(en) * 1e3:.1f} / {np.percentile(en, 90) * 1e3:.1f} mm -> anchored "
              f"{np.median(ea) * 1e3:.1f} / {np.percentile(ea, 90) * 1e3:.1f} mm; anchored {used}, unresolved {unres}")
        if near.any():
            print(f"    hand within 15 cm of the box: n {near.sum()}, naive med {np.median(en[near]) * 1e3:.1f} -> anchored "
                  f"{np.median(ea[near]) * 1e3:.1f} mm (p90 {np.percentile(ea[near], 90) * 1e3:.1f})")


if __name__ == "__main__":
    main()
