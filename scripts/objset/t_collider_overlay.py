#!/usr/bin/env python3
"""Top-view overlay of an object's visual mesh, simulated collision pieces and planner model (user 2026-12-11: why are
pa_T's colliders 276 vs 509 cm^3). Also marks which collision pieces carry the object on the table (bottom within
--support-tol of the lowest piece), the original Push Anything Push-T boxes (push_t.sdf: two 160 x 40 x 40 mm boxes) and
the release's pieces with their x0.7 shrink undone (obj_to_drake_sdf.py scales every V-HACD hull by 0.7 about its
centroid).

    ~/IsaacLab/.venv/bin/python scripts/objset/t_collider_overlay.py [--object pa_T] [--out FILE.png]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
from ci_mpc_planner.c3plus import object_set as OS  # noqa: E402


def outline(V):
    from scipy.spatial import ConvexHull
    P = V[:, :2]
    h = ConvexHull(P)
    return np.vstack([P[h.vertices], P[h.vertices[:1]]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object", default="pa_T")
    ap.add_argument("--out", default=os.path.expanduser("~/ci_mpc_runs/h1_s1/geometry/pa_T_overlay.png"))
    ap.add_argument("--support-tol", type=float, default=0.0005)
    ap.add_argument("--pa", default=os.path.expanduser("~/ext/dairlib_pa"))
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import trimesh
    from matplotlib.patches import Polygon

    n = a.object
    d = OS.asset_dir(n)
    meta = json.load(open(os.path.join(d, "meta.json")))
    vis = trimesh.load(OS.stl_path(n), force="mesh")
    pdir = d if glob.glob(os.path.join(d, "collision_*.obj")) else os.path.join(d, "released_pieces")
    pieces = [OS.read_obj(f)[0] for f in sorted(glob.glob(os.path.join(pdir, "collision_*.obj")))]
    zmin = min(float(V[:, 2].min()) for V in pieces)
    support = [float(V[:, 2].min()) <= zmin + a.support_tol for V in pieces]

    fig, axs = plt.subplots(1, 2, figsize=(15, 6.6))
    for ax, title in zip(axs, ("visual mesh / collision pieces (as simulated) / planner boxes",
                               "same + original Push-T boxes, release pieces with x0.7 undone")):
        # visual mesh footprint: filled triangles of the top-down projection
        tri = vis.vertices[vis.faces][:, :, :2] * 1e3
        for t in tri[::1]:
            ax.add_patch(Polygon(t, closed=True, fc="0.85", ec="none", lw=0, zorder=0))
        for i, V in enumerate(pieces):
            o = outline(V) * 1e3
            ax.add_patch(Polygon(o, closed=True, fc=("tab:red" if support[i] else "tab:orange"), alpha=0.35,
                                 ec="tab:red" if support[i] else "tab:orange", lw=1.2, zorder=2))
            c = o[:-1].mean(0)
            ax.text(c[0], c[1], f"{i}\n{1e3 * V[:, 2].min():.1f}", ha="center", va="center", fontsize=7, zorder=5)
        for p in OS.OBJECTS[n]["parts"]:
            if p.kind != "box":
                continue
            cx, cy, hx, hy = (1e3 * float(v) for v in (p.pos[0], p.pos[1], p.size[0], p.size[1]))
            ax.add_patch(Polygon([(cx - hx, cy - hy), (cx + hx, cy - hy), (cx + hx, cy + hy), (cx - hx, cy + hy)],
                                 closed=True, fill=False, ec="tab:blue", lw=1.8, ls="--", zorder=4))
        ax.set_title(title, fontsize=10)
        ax.set_aspect("equal")
        ax.set_xlabel("x [mm] (object frame)")
        ax.set_ylabel("y [mm]")
        ax.grid(alpha=0.3)
    # right panel extras (pa_T only: the release files)
    if n == "pa_T":
        ox = -1e3 * meta["transform"]["origin_in_source"][0]
        ax = axs[1]
        for (cx, cy, lx, ly) in ((0.0, 0.0, 160, 40), (-100.0, 0.0, 40, 160)):   # push_t.sdf, source frame
            cx += ox
            ax.add_patch(Polygon([(cx - lx / 2, cy - ly / 2), (cx + lx / 2, cy - ly / 2), (cx + lx / 2, cy + ly / 2),
                                  (cx - lx / 2, cy + ly / 2)], closed=True, fill=False, ec="k", lw=1.2, zorder=6))
        R = os.path.join(a.pa, "examples", "sampling_c3", "urdf", "push_t_white")
        for f in sorted(glob.glob(os.path.join(R, "push_t_white_convex_*.obj"))):
            m = trimesh.load(f, force="mesh")
            c = m.centroid
            V = (m.vertices - c) / 0.7 + c
            V[:, 0] += ox / 1e3
            o = outline(V) * 1e3
            ax.add_patch(Polygon(o, closed=True, fill=False, ec="tab:green", lw=0.9, ls=":", zorder=3))
    for ax in axs:
        ax.autoscale_view()
        ax.margins(0.05)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h = [Patch(fc="0.85", label=f"visual mesh ({meta.get('mesh_volume_cm3')} cm3)"),
         Patch(fc="tab:red", alpha=0.35, label="collision piece ON the table (label: index, bottom z mm)"),
         Patch(fc="tab:orange", alpha=0.35, label="collision piece NOT touching the table"),
         Line2D([], [], color="tab:blue", ls="--", label="planner boxes"),
         Line2D([], [], color="k", label="Push Anything push_t.sdf boxes"),
         Line2D([], [], color="tab:green", ls=":", label="release pieces, x0.7 undone")]
    fig.legend(handles=h, loc="lower center", ncol=3, fontsize=8)
    fig.suptitle(f"{n}: collision {meta['collision_pieces']['volume_cm3']} cm3, {sum(support)}/{len(pieces)} pieces "
                 f"carry it (bottom within {a.support_tol * 1e3:.1f} mm of z {zmin * 1e3:.2f} mm; visual bottom "
                 f"{vis.bounds[0][2] * 1e3:.1f} mm)", fontsize=10)
    fig.tight_layout(rect=(0, 0.10, 1, 0.95))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=130)
    print(a.out, "support pieces", [i for i, s in enumerate(support) if s],
          "bottoms mm", [round(1e3 * float(V[:, 2].min()), 2) for V in pieces])


if __name__ == "__main__":
    main()
