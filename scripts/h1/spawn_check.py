#!/usr/bin/env python3
"""Spawn check of the H1 tuning layouts (user 2026-12-12): single-env runs of the SPAWN_<obj> configs (c3plus_batch:
--physics-check rest, no pushing, CONTACT_LOG=1 for poses.jsonl). Every body's pose vs its layout pose (the batch
seed's PUSH_XY / PUSH_YAW / PUSH_CLUTTER from c3plus_batch.seed_extra) at three moments: the first logged pose
(spawn), the lockstep start (after the reset at lock + 1 s settle: what the episode starts from) and the end of the
10 s rest. Pass: every body within --tol (0.5 mm) of its layout xy at all three.

    python3 scripts/h1/spawn_check.py RUN_ROOT [--tol 0.0005] [--out spawn_check.json]
RUN_ROOT = the batch output dir (<root>/SPAWN_<obj>/s<seed>/poses.jsonl, run.log).
"""
import argparse
import glob
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "isaac"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
import c3plus_batch as CB  # noqa: E402


def layout_poses(cfg, seed):
    """[(x, y, yaw)] of the batch layout: slider first, then the clutter in PUSH_CLUTTER order."""
    _, env = CB.seed_extra(cfg, seed)
    x, y = (float(v) for v in env["PUSH_XY"].split(","))
    out = [(x, y, math.radians(float(env["PUSH_YAW"])))]
    for item in filter(None, env.get("PUSH_CLUTTER", "").split(";")):
        xyz = item.split(":")[1].split(",")
        out.append((float(xyz[0]), float(xyz[1]), math.radians(float(xyz[2]))))
    return np.array(out)


def yaw(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--tol", type=float, default=0.0005)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rows = []
    for d in sorted(glob.glob(os.path.join(a.root, "SPAWN_*", "s*"))):
        cfg, seed = d.split(os.sep)[-2], int(d.split(os.sep)[-1][1:])
        obj = cfg[len("SPAWN_"):]
        r = dict(object=obj, seed=seed)
        f = os.path.join(d, "poses.jsonl")
        if not os.path.exists(f):
            r["error"] = "no poses.jsonl"
            rows.append(r)
            continue
        P = []
        for ln in open(f):
            try:
                e = json.loads(ln)
            except ValueError:
                continue
            P.append((e["t"], [(e["obj"], e["quat_wxyz"])] + [tuple(c) for c in e.get("clutter", [])]))
        nom = layout_poses(cfg, seed)
        rl = open(os.path.join(d, "run.log")).read() if os.path.exists(os.path.join(d, "run.log")) else ""
        m = re.search(r"LOCKSTEP at sim t ([\d.]+)", rl)
        t_lock = float(m.group(1)) if m else None
        T = np.array([p[0] for p in P])
        picks = dict(spawn=0, lock=int(np.argmin(np.abs(T - t_lock))) if t_lock is not None else None, end=len(P) - 1)
        for k, i in picks.items():
            if i is None:
                r[k + "_xy_mm"] = None
                continue
            B = P[i][1]
            if len(B) != len(nom):
                r["error"] = f"{len(B)} bodies vs {len(nom)} in the layout"
                break
            xy = np.array([b[0][:2] for b in B])
            dxy = 1e3 * np.linalg.norm(xy - nom[:, :2], axis=1)
            dyaw = np.array([abs(wrap(yaw(b[1]) - n[2])) for b, n in zip(B, nom)])
            r[k + "_t"] = float(P[i][0])
            r[k + "_xy_mm"] = float(dxy.max())
            r[k + "_yaw_rad"] = float(dyaw.max())
        r["n_bodies"] = len(nom)
        vals = [r.get(k + "_xy_mm") for k in ("spawn", "lock", "end")]
        r["pass"] = "error" not in r and all(v is not None and v <= 1e3 * a.tol for v in vals)
        rows.append(r)
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)
    for obj in sorted({r["object"] for r in rows}):
        R = [r for r in rows if r["object"] == obj]
        ok = [r for r in R if r["pass"]]
        mx = lambda k: max((r[k] for r in R if r.get(k) is not None), default=float("nan"))  # noqa: E731
        print(f"{obj:10s} layouts {len(R):3d}: pass {len(ok):3d} (<= {1e3 * a.tol:.1f} mm); max |xy - layout| spawn "
              f"{mx('spawn_xy_mm'):.3f} / lock {mx('lock_xy_mm'):.3f} / end {mx('end_xy_mm'):.3f} mm; max |yaw| "
              f"lock {mx('lock_yaw_rad'):.4f} rad")
        for r in R:
            if not r["pass"]:
                print(f"   FAIL seed {r['seed']}: " + (r.get("error") or f"spawn {r['spawn_xy_mm']:.2f} lock "
                                                       f"{r['lock_xy_mm']} end {r['end_xy_mm']} mm"))


if __name__ == "__main__":
    main()
