#!/usr/bin/env python3
"""Survey of candidate benchmark objects for the object set (2026-12-09): which have a top-down Franka Hand grasp?

Candidates: every Push Anything object (~/ext/dairlib_pa/examples/sampling_c3/urdf/<name>/<name>.obj, simulated mass
from <name>.sdf) and YCB objects (~/ext/ycb/meshes/<id>/google_16k/nontextured.stl; masses = YCB object table,
Calli et al. 2015). Pose: as scanned ("up"), and for YCB also lying on its largest face ("flat") when that differs.
Frame: xy at the volume centroid (hull centroid if not watertight), x = major footprint axis, table at z = 0.
Grasp search: fingertip height from render_grasps.z_tip_rule; grasp points on a 10 mm grid within 60 mm of the
centroid, closing directions every 15 deg; feasible = width under the pad < 80 mm - 2 x SIDE and no mesh point inside
the open hand. Reported: the feasible grasp nearest the centroid (then narrowest).

    ~/IsaacLab/.venv/bin/python scripts/objset/survey_candidates.py [--out DIR]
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
sys.path.insert(0, HERE)
import render_grasps as RG  # noqa: E402
from render_grasps import FH  # noqa: E402

SIDE = 0.006             # free gap per side at full opening (declutter.Gripper gap)
PA_DIR = os.path.expanduser("~/ext/dairlib_pa/examples/sampling_c3/urdf")
YCB_DIR = os.path.expanduser("~/ext/ycb/meshes")
YCB_MASS_G = {"003_cracker_box": 411, "004_sugar_box": 514, "005_tomato_soup_can": 349, "006_mustard_bottle": 603,
              "008_pudding_box": 187, "009_gelatin_box": 97, "010_potted_meat_can": 370, "011_banana": 66,
              "021_bleach_cleanser": 1131, "025_mug": 118, "035_power_drill": 895, "036_wood_block": 729,
              "040_large_marker": 15.8, "051_large_clamp": 125, "061_foam_brick": 28, "077_rubiks_cube": 94,
              "042_adjustable_wrench": 252, "048_hammer": 665, "052_extra_large_clamp": 202}


def canon(m):
    """table at z = 0, xy at the centroid, x = major axis of the footprint."""
    from shapely.geometry import MultiPoint
    m = m.copy()
    c = m.center_mass if m.is_watertight else m.convex_hull.center_mass
    m.apply_translation([-c[0], -c[1], -m.bounds[0][2]])
    r = np.array(MultiPoint(m.vertices[:, :2]).minimum_rotated_rectangle.exterior.coords)
    e0, e1 = r[1] - r[0], r[2] - r[1]
    ax = e0 if np.linalg.norm(e0) >= np.linalg.norm(e1) else e1
    a = -math.atan2(ax[1], ax[0])
    R = np.eye(4)
    R[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    m.apply_transform(R)
    return m


def flat(m):
    """lying on its largest face: smallest oriented-bounding-box extent up."""
    import trimesh
    T, ext = trimesh.bounds.oriented_bounds(m)
    m = m.copy().apply_transform(T)
    k = int(np.argmin(ext))
    if k != 2:
        P = np.eye(4)[:, [(k + 1) % 3, (k + 2) % 3, k, 3]]
        m.apply_transform(np.linalg.inv(P))
    return m


def sections(mesh, z0, z1):
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    out = []
    for z in np.linspace(z0 + 1e-4, z1 - 1e-4, 3):
        try:
            sec = mesh.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
            p2, T = sec.to_2D()
            for pg in p2.polygons_full:
                q = np.c_[np.asarray(pg.exterior.coords), np.zeros(len(pg.exterior.coords)), np.ones(len(pg.exterior.coords))] @ T.T
                out.append(Polygon(q[:, :2]).buffer(0))
        except Exception:
            pass
    return unary_union(out) if out else None


def search(mesh):
    import trimesh
    from shapely.geometry import Point
    h = float(mesh.bounds[1][2])
    zt = RG.z_tip_rule(h)
    fp = sections(mesh, zt, min(h, zt + FH.PAD_H))
    if fp is None or fp.is_empty:
        return h, zt, None, float("nan")
    P = trimesh.sample.sample_surface(mesh, 60000)[0]
    best, wmin = None, float("inf")
    g = np.arange(-0.06, 0.0601, 0.01)
    pts = sorted(((x, y) for x in g for y in g if math.hypot(x, y) <= 0.06 and fp.buffer(-0.002).contains(Point(x, y))),
                 key=lambda p: math.hypot(*p))
    for xy in pts:
        for d in range(0, 180, 15):
            w = RG._strip_width(fp, xy, d)
            if not np.isfinite(w):
                continue
            wmin = min(wmin, w)
            if w > FH.MAX_OPEN - 2 * SIDE:
                continue
            hand = RG.hand_meshes(FH.pose(xy[0], xy[1], zt, math.radians(d)))
            hit = False
            for _, hm in hand:
                A, o = hm.face_normals, hm.triangles[:, 0, :]
                if np.any(np.all(P @ A.T - np.einsum("ij,ij->i", A, o) <= 0, axis=1)):
                    hit = True
                    break
            if hit:
                continue
            key = (round(math.hypot(*xy), 3), w)
            if best is None or key < best[0]:
                best = (key, xy, d, w)
        if best is not None and best[0][0] <= math.hypot(*xy) - 1e-9:
            break
    return h, zt, best, wmin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/ci_mpc_runs/h1_s1/candidate_survey"))
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import trimesh
    os.makedirs(a.out, exist_ok=True)
    cands = []
    for d in sorted(os.listdir(PA_DIR)):
        f = os.path.join(PA_DIR, d, d + ".obj")
        if os.path.isfile(f):
            sdf = os.path.join(PA_DIR, d, d + ".sdf")
            mm = re.search(r"<mass>\s*([0-9.eE+-]+)", open(sdf).read()) if os.path.isfile(sdf) else None
            cands.append(("PA", d, "up", canon(trimesh.load(f, force="mesh")), 1e3 * float(mm.group(1)) if mm else float("nan")))
    for d in sorted(os.listdir(YCB_DIR)):
        m = trimesh.load(os.path.join(YCB_DIR, d, "google_16k", "nontextured.stl"), force="mesh")
        up, fl = canon(m), canon(flat(m))
        cands.append(("YCB", d, "up", up, YCB_MASS_G.get(d, float("nan"))))
        if fl.bounds[1][2] < 0.8 * up.bounds[1][2]:
            cands.append(("YCB", d, "flat", fl, YCB_MASS_G.get(d, float("nan"))))
    rows = []
    n = len(cands)
    cols = 6
    fig, axs = plt.subplots(math.ceil(n / cols), cols, figsize=(3.3 * cols, 3.5 * math.ceil(n / cols)), dpi=110)
    for ax in axs.ravel():
        ax.axis("off")
    for i, (src, name, pose, mesh, mass) in enumerate(cands):
        h, zt, best, wmin = search(mesh)
        ext = (mesh.bounds[1] - mesh.bounds[0]) * 1e3
        row = dict(source=src, object=name, pose=pose, mass_g=mass, extent_mm=[round(float(v)) for v in ext],
                   z_tip_mm=round(1e3 * zt, 1), graspable=best is not None,
                   min_width_mm=None if not np.isfinite(wmin) else round(1e3 * wmin, 1))
        if best is not None:
            row.update(grasp_xy_mm=[round(1e3 * v) for v in best[1]], dir_deg=best[2], width_mm=round(1e3 * best[3], 1),
                       offset_mm=round(1e3 * math.hypot(*best[1])))
        rows.append(row)
        print(json.dumps(row), flush=True)
        ax = axs.ravel()[i]
        ax.axis("on")
        fp = sections(mesh, zt, min(h, zt + FH.PAD_H))
        from scipy.spatial import ConvexHull
        hull = mesh.vertices[:, :2][ConvexHull(mesh.vertices[:, :2]).vertices] * 1e3
        ax.fill(*hull.T, color="0.88", lw=0)
        if fp is not None:
            for g in getattr(fp, "geoms", [fp]):
                ax.fill(*(np.asarray(g.exterior.coords) * 1e3).T, color="0.6", lw=0.6, ec="k")
        if best is not None:
            xy, d = np.array(best[1]), math.radians(best[2])
            cd, ad = np.array([math.cos(d), math.sin(d)]), np.array([-math.sin(d), math.cos(d)])
            for s in (1, -1):
                c = xy + s * cd * (FH.MAX_OPEN / 2 + 0.0076)
                q = np.array([c + sx * cd * 0.0076 + sy * ad * FH.PAD_W / 2 for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1), (1, 1))]) * 1e3
                ax.fill(*q.T, color=(0.85, 0.15, 0.15), alpha=0.8, lw=0)
            ax.plot(*(xy * 1e3), "k+", ms=8)
        ax.plot(0, 0, "o", color="tab:green", ms=3)
        ax.set_aspect("equal")
        r = max(130, float(np.abs(hull).max()) * 1.05)
        ax.set_xlim(-r, r), ax.set_ylim(-r, r)
        ax.tick_params(labelsize=6)
        ax.set_title(f"{src} {name} ({pose})\n{mass:g} g, {row['extent_mm']} mm\n"
                     + (f"grasp {row['width_mm']} mm wide, {row['offset_mm']} mm off centroid" if best else f"NO grasp (min width {row['min_width_mm']} mm)"),
                     fontsize=7, color="k" if best else "tab:red")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "survey.png"))
    json.dump(rows, open(os.path.join(a.out, "survey.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
