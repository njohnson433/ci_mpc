#!/usr/bin/env python3
"""Camera-pose check from the object_tracker cloud dumps (PERC_DUMP=1 -> <run>/clouds/*.npz), 2026-11-13.

    python3 scripts/perception_clouds.py RUN_DIR

Per camera: the table plane seen in the base frame (points within 3 cm of table_z, inside the table, > 8 cm from the
true box centre): mean z offset and tilt (a correct camera pose gives 0 / 0), and the box top: centroid of the points
within 1 cm of the true top height and 8 cm of the true centre, minus the true centre (ground truth from traj.npz at the
image stamp). Also splits by arm motion (hand speed from consecutive dumps) to separate a timing error from a static
mount error.
"""
import glob
import os
import sys

import numpy as np

TABLE_Z, BOX_TOP = 0.2, 0.26


def main(run):
    z = np.load(os.path.join(run, "traj.npz"), allow_pickle=True)
    t, obj = z["t"], z["obj"]
    rows = {}
    for f in sorted(glob.glob(os.path.join(run, "clouds", "*.npz"))):
        d = np.load(f)
        cam = os.path.basename(f).rsplit("_", 1)[0]
        ts = float(d["t"])
        if ts < t[0] or ts > t[-1]:
            continue
        g = obj[np.searchsorted(t, ts).clip(0, len(t) - 1), :2]
        P = d["P"].astype(float)
        tab = (np.abs(P[:, 2] - TABLE_Z) < 0.03) & (P[:, 0] > 0.22) & (P[:, 0] < 0.78) & (np.abs(P[:, 1]) < 0.38) & \
              (np.hypot(*(P[:, :2] - g).T) > 0.08)
        top = (np.abs(P[:, 2] - BOX_TOP) < 0.01) & (np.hypot(*(P[:, :2] - g).T) < 0.08)
        r = dict(t=ts, hand=d["T_hand"][:3, 3], lag=float(d["t_recv"]) - ts)
        if tab.sum() > 200:
            A = np.c_[P[tab, :2], np.ones(tab.sum())]
            c, *_ = np.linalg.lstsq(A, P[tab, 2], rcond=None)
            r["table_dz"] = float(np.median(P[tab, 2]) - TABLE_Z)
            r["tilt_mrad"] = float(np.hypot(c[0], c[1]) * 1e3)
        if top.sum() > 30:
            r["top_off"] = P[top, :2].mean(axis=0) - g
            r["top_z"] = float(np.median(P[top, 2]))
        rows.setdefault(cam, []).append(r)
    for cam, rs in rows.items():
        rs.sort(key=lambda r: r["t"])
        for a, b in zip(rs[:-1], rs[1:]):
            b["v_hand"] = float(np.linalg.norm(b["hand"] - a["hand"]) / max(b["t"] - a["t"], 1e-3))
        print(f"\n{cam}: {len(rs)} dumps, receive lag med {np.median([r['lag'] for r in rs]) * 1e3:.0f} ms")
        for name, sel in (("arm still (< 1 cm/s)", lambda r: r.get("v_hand", 0) < 0.01),
                          ("arm moving", lambda r: r.get("v_hand", 0) >= 0.01)):
            s = [r for r in rs if sel(r)]
            dz = [r["table_dz"] for r in s if "table_dz" in r]
            tl = [r["tilt_mrad"] for r in s if "tilt_mrad" in r]
            to = np.array([r["top_off"] for r in s if "top_off" in r])
            print(f"  {name}: n {len(s)}; table dz med {np.median(dz) * 1e3 if dz else np.nan:+.1f} mm, tilt med "
                  f"{np.median(tl) if tl else np.nan:.0f} mrad; box-top centroid offset med "
                  f"{np.round(np.median(to, 0) * 1e3, 1) if len(to) else '-'} mm (n {len(to)})")


if __name__ == "__main__":
    main(sys.argv[1])
