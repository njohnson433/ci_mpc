#!/usr/bin/env python3
"""Collision vs visual geometry of the S1 objects (user 2026-12-10, item 6): per object the visual mesh (STL), the
SIMULATED collision model (convex pieces, or the planner primitives for primitive objects) and the PLANNER model
(object_set primitives): extent, height, volume, top-down footprint area and IoU vs the visual footprint, spawn height.

    ~/IsaacLab/.venv/bin/python scripts/objset/geometry_table.py [--objects ...] [--out FILE.json]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
from ci_mpc_planner.c3plus import object_set as O  # noqa: E402

RES = 0.0005


def raster(polys_fn, lo, hi):
    xs = np.arange(lo[0], hi[0], RES) + RES / 2
    ys = np.arange(lo[1], hi[1], RES) + RES / 2
    X, Y = np.meshgrid(xs, ys)
    return polys_fn(np.c_[X.ravel(), Y.ravel()]).reshape(X.shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objects", nargs="*", default=["pin", "nut_m8", "cube_wood", "pa_T", "ycb_wrench"])
    ap.add_argument("--out", default=os.path.expanduser("~/ci_mpc_runs/h1_s1/geometry_table.json"))
    a = ap.parse_args()
    import trimesh
    from matplotlib.path import Path
    from scipy.spatial import ConvexHull
    rows = []
    for n in a.objects:
        vis = trimesh.load(O.stl_path(n), force="mesh")
        M = O.collision_meshes(n)
        sp = O.spec(n)
        if M is None:                                   # primitives: the sim builds the planner parts
            pieces = []
            for p in sp.parts:
                if p.kind == "box":
                    pieces.append(trimesh.creation.box(extents=[2 * s for s in p.size]).apply_translation(p.pos))
                else:
                    pieces.append(trimesh.creation.cylinder(radius=p.size[0], height=2 * p.size[1]).apply_translation(p.pos))
        else:
            pieces = [trimesh.Trimesh(V, F) for V, F in M]
        col = trimesh.util.concatenate(pieces)
        plan = []
        for p in sp.parts:
            if p.kind == "box":
                plan.append(trimesh.creation.box(extents=[2 * s for s in p.size]).apply_translation(p.pos))
            else:
                plan.append(trimesh.creation.cylinder(radius=p.size[0], height=2 * p.size[1]).apply_translation(p.pos))
        lo = np.minimum.reduce([vis.bounds[0], col.bounds[0]])[:2] - 0.005
        hi = np.maximum.reduce([vis.bounds[1], col.bounds[1]])[:2] + 0.005

        def fp_mesh(m):
            def f(P):
                return np.array(m.contains(np.c_[P, np.zeros(len(P))])) if m.is_watertight else None
            return f

        def fp_hulls(ms):
            paths = [Path(m.vertices[:, :2][ConvexHull(m.vertices[:, :2]).vertices]) for m in ms]
            return lambda P: np.any([pa.contains_points(P) for pa in paths], axis=0)
        # visual footprint: union of the visual mesh's triangles projected to the table (handles non-watertight scans)
        tri = vis.vertices[vis.faces][:, :, :2]

        def fp_vis(P):
            out = np.zeros(len(P), bool)
            for t in tri[::1]:
                if abs((t[1, 0] - t[0, 0]) * (t[2, 1] - t[0, 1]) - (t[1, 1] - t[0, 1]) * (t[2, 0] - t[0, 0])) < 1e-12:
                    continue
                lo_, hi_ = t.min(0), t.max(0)
                m_ = (P[:, 0] >= lo_[0]) & (P[:, 0] <= hi_[0]) & (P[:, 1] >= lo_[1]) & (P[:, 1] <= hi_[1]) & ~out
                if m_.any():
                    out[np.where(m_)[0][Path(t).contains_points(P[m_])]] = True
            return out
        gv, gc, gp = raster(fp_vis, lo, hi), raster(fp_hulls(pieces), lo, hi), raster(fp_hulls(plan), lo, hi)
        A = RES * RES * 1e6
        col_vol = sum(abs(p.volume) for p in pieces)
        rows.append(dict(
            object=n, mass_g=1e3 * O.OBJECTS[n]["mass"] if n in O.OBJECTS else None,
            sim=O.OBJECTS[n]["sim"] if n in O.OBJECTS else "primitives", n_pieces=len(pieces),
            piece_vertices=[len(p.vertices) for p in pieces],
            visual_extent_mm=np.round(1e3 * (vis.bounds[1] - vis.bounds[0]), 1).tolist(),
            collision_extent_mm=np.round(1e3 * (col.bounds[1] - col.bounds[0]), 1).tolist(),
            planner_extent_mm=np.round(1e3 * (trimesh.util.concatenate(plan).bounds[1] - trimesh.util.concatenate(plan).bounds[0]), 1).tolist(),
            visual_volume_cm3=round(abs(vis.volume) * 1e6, 2) if vis.is_watertight else None,
            collision_volume_cm3=round(col_vol * 1e6, 2), planner_volume_cm3=round(sum(abs(p.volume) for p in plan) * 1e6, 2),
            footprint_area_mm2=dict(visual=round(gv.sum() * A), collision=round(gc.sum() * A), planner=round(gp.sum() * A)),
            footprint_iou_vs_visual=dict(collision=round(float((gv & gc).sum() / (gv | gc).sum()), 3),
                                         planner=round(float((gv & gp).sum() / (gv | gp).sum()), 3)),
            collision_outside_visual_mm2=round(float((gc & ~gv).sum() * A)),
            spawn_z_mm=round(1e3 * O.spawn_z(n), 2), planner_half_height_mm=round(1e3 * sp.half_height, 2)))
        r = rows[-1]
        print(f"{n:11s} pieces {r['n_pieces']:2d}  ext vis {r['visual_extent_mm']} col {r['collision_extent_mm']} plan "
              f"{r['planner_extent_mm']}  IoU col {r['footprint_iou_vs_visual']['collision']} plan "
              f"{r['footprint_iou_vs_visual']['planner']}  vol vis/col/plan {r['visual_volume_cm3']}/{r['collision_volume_cm3']}/"
              f"{r['planner_volume_cm3']}", flush=True)
    json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
