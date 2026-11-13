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
    ap.add_argument("--track", action="store_true", help="also run the full Tracker over all dumps in stamp order and "
                    "score its estimate (position, yaw incl. 90 deg flips) against ground truth")
    a = ap.parse_args()
    z = np.load(os.path.join(a.run, "traj.npz"), allow_pickle=True)
    t, obj, yaw = z["t"], z["obj"], z["yaw"]
    lo, hi = a.table[:2], a.table[2:]
    caps_from_q = None
    try:                         # dumps from before the arm mask: link capsules from the logged joints (needs pinocchio)
        import pinocchio as pin
        full = pin.buildModelFromUrdf(os.path.expanduser("~/ci_mpc_assets/fr3_spacer8.urdf"))
        arm = [f"fr3_joint{i}" for i in range(1, 8)]
        model = pin.buildReducedModel(full, [j for j in range(1, full.njoints) if full.names[j] not in arm], pin.neutral(full))
        data = model.createData()
        fids = [model.getFrameId(n) for n in ("fr3_link4", "fr3_link5", "fr3_link6", "fr3_link7", "fr3_hand")]

        def caps_from_q(q):
            pin.framesForwardKinematics(model, data, q)
            pts = [data.oMf[f].translation.copy() for f in fids]
            return [(p0, p1, 0.08) for p0, p1 in zip(pts[:-1], pts[1:])]
    except ImportError:
        print("(no pinocchio: replay without the arm-link mask for old dumps)")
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
        if "capsules" in d:
            caps = [(c[:3], c[3:6], c[6]) for c in d["capsules"]]
        elif caps_from_q is not None and "q" in z:
            caps = caps_from_q(z["q"][i])
        else:
            caps = None
        Q = T.object_points(P, a.table_z, lo, hi, d["T_hand"], capsules=caps)
        fits = [g for g in (T.fit_top(c) for c in T.clusters(Q)) if g is not None and g["top"] > a.table_z + 0.015]
        for g in fits:
            g["edges"] = T.edge_support(g, table)
        per.setdefault(cam, []).append((ts, obj[i, :2], yaw[i], fits, np.linalg.norm(d["T_hand"][:2, 3] - obj[i, :2])))
    if a.track:
        track_replay(a.run, per)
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


FULL_ONLY = os.environ.get("FULL_ONLY", "1") == "1"


def track_replay(run, per):
    """per: cam -> [(ts, gt xy, gt yaw, fits, _)] -> the Tracker on all cameras in stamp order (one target track)."""
    R = {"zed": np.diag([0.003 ** 2, 0.003 ** 2, 0.05 ** 2])}
    Rw = np.diag([0.0015 ** 2, 0.0015 ** 2, 0.026 ** 2])
    ev = sorted((r[0], cam, r) for cam, rows in per.items() for r in rows)
    tr = T.Tracker()
    pe, ye = [], []
    for ts, cam, (_, g, gy, fits, _) in ev:
        tr.step(ts, fits, R.get(cam, Rw), cam=cam, full_only=cam != "zed" and FULL_ONLY)
        if not tr.tracks:
            continue
        k = min(tr.tracks, key=lambda k: np.linalg.norm(tr.tracks[k].estimate()[1][:2] - g))
        _, x, _ = tr.tracks[k].estimate()
        pe.append(np.linalg.norm(x[:2] - g))
        d = T.wrap(x[2] - gy)
        ye.append(abs(np.degrees((d + np.pi / 4) % (np.pi / 2) - np.pi / 4)))   # square box: yaw mod 90 (observable)
    pe, ye = np.array(pe), np.array(ye)
    print(f"TRACK replay: pos med / p90 {np.median(pe) * 1e3:.1f} / {np.percentile(pe, 90) * 1e3:.1f} mm; yaw med / p90 "
          f"{np.median(ye):.1f} / {np.percentile(ye, 90):.1f} deg; yaw (mod 90) > 10 deg {np.mean(ye > 10):.2f}; stats {tr.stats}")


if __name__ == "__main__":
    main()
