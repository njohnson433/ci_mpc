#!/usr/bin/env python3
"""Renders of every object-set object with the PROPOSED grasp area and the open Franka Hand (2026-12-09, H1 / S1
rebuild, step 1: for review; nothing here is used by a run).

Per object one overview image (top view + oblique view): the object's mesh, its simulated collision model (outlines of
the convex pieces / primitive boxes), the open hand (palm + fingers, 80 mm) at the first allowed grasp yaw, the pad
footprints of every allowed yaw, and the numbers (width at the grasp vs 80 mm, hand-to-own-object clearance, table
clearance). Writes proposal.json next to the images.

    ~/IsaacLab/.venv/bin/python scripts/objset/render_grasps.py [--out DIR] [--objects pin nut_m8 ...]
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
from ci_mpc_planner import franka_hand as FH  # noqa: E402
from ci_mpc_planner.c3plus import object_set as O  # noqa: E402

TABLE_CLEAR = 0.002      # fingertip bottom above the table, minimum
PALM_CLEAR = 0.005       # palm above the object's top, minimum


def z_tip_rule(h):
    """fingertip-bottom height above the table: pad centred on the object's mid height, but at least TABLE_CLEAR above
    the table and high enough that the palm clears the object's top by PALM_CLEAR."""
    return max(TABLE_CLEAR, h / 2 - FH.PAD_H / 2, h + PALM_CLEAR - FH.FREE_DEPTH)


# PROPOSAL (object frame, origin at mid height): grasp point xy [m], closing directions [deg] (each direction allows
# the two hand yaws dir and dir + 180), goal yaw symmetry [deg] (0 = none). grasps = [] -> no grasp (N/A).
PROPOSAL = {
    "pin": dict(xy=(0.006, 0.0), dirs=(90,), note="head box only (20 x 10 x 10 mm), across its 10 mm width"),
    "nut_m8": dict(xy=(0.0, 0.0), dirs=(90, 30, 150), note="across the flats (13 mm), 3 flat pairs"),
    "cube_wood": dict(xy=(0.0, 0.0), dirs=(90, 0), note="across either face pair (40 mm)"),
    "box_card": dict(xy=(0.0, 0.0), dirs=(), try_dirs=(90, 0), note="100 mm > 80 mm opening: no grasp (N/A)"),
    "pa_T": dict(xy=(0.0, 0.0), dirs=(90,), note="stem at the centroid, across its 40 mm width"),
    "pa_book": dict(xy=(0.0, 0.0), dirs=(), try_dirs=(90,), note="MARGINAL: short side 141 mm > 80 mm, no top-down grasp"),
    "pa_tape": dict(xy=(0.003, 0.043), dirs=(), try_dirs=(90,), note="MARGINAL: only across the ring wall, one finger inside the hole"),
    "pa_eraser": dict(xy=(0.0, 0.0), dirs=(90,), note="across the short side at the centroid"),
    "pa_H": dict(xy=(0.0, 0.0), dirs=(90,), note="crossbar at the centroid, across its 24 mm width"),
    # added 2026-12-09 (user's picks); grasp = survey_candidates.search on the built model, then set by hand
    "pa_F": dict(xy=(0.0, -0.010), dirs=(105,), note="spine, 10 mm off the centroid"),
    "pa_N": dict(xy=(0.0, 0.0), dirs=(150,), note="diagonal stroke at the centroid"),
    "pa_Y": dict(xy=(0.0, -0.010), dirs=(150,), note="near the junction, 10 mm off the centroid"),
    "pa_plus": dict(xy=(0.040, 0.0), dirs=(90,), note="one arm, 40 mm off the centroid (hub is 58 mm across the diagonal)"),
    "ycb_marker": dict(xy=(0.0, 0.0), dirs=(90,), note="across the barrel at the centroid"),
    "ycb_banana": dict(xy=(0.0, 0.0), dirs=(90,), note="across the middle at the centroid"),
    "ycb_wrench": dict(xy=(-0.030, 0.0), dirs=(90,), note="handle, 30 mm off the centroid"),
    "ycb_hammer": dict(xy=(0.0, 0.0), dirs=(90,), note="handle at the centroid"),
    "ycb_mustard": dict(xy=(0.0, 0.0), dirs=(90,), note="standing bottle, across its 58 mm depth near the top"),
}
RETIRED = ("box_card", "pa_book", "pa_tape", "pa_eraser")


EXTRA = {}     # candidates outside object_set: name -> dict(mesh (object frame, origin at mid height), mass, sym)


def sim_pieces(name):
    """simulated collision model in the object frame: list of trimesh convex meshes ([] for a candidate: none built)."""
    import trimesh
    if name in EXTRA:
        return []
    cm = O.collision_meshes(name)
    if cm:
        return [trimesh.Trimesh(V, F, process=False).convex_hull for V, F in cm]
    out = []
    for p in O.spec(name).parts:
        if p.kind == "box":
            m = trimesh.creation.box(extents=2 * np.array(p.size))
        else:
            m = trimesh.creation.cylinder(radius=p.size[0], height=2 * p.size[1], sections=48)
        m.apply_translation(p.pos)
        out.append(m)
    return out


def hand_meshes(T):
    import trimesh
    out = []
    for nm, kind, data, Tp in FH.parts():
        m = trimesh.load(data).convex_hull if kind == "mesh" else trimesh.creation.box(extents=data)
        m.apply_transform(T @ Tp)
        out.append((nm, m))
    return out


def _strip_width(geom, xy, d_deg):
    """extent [m] along the closing direction of the part of `geom` (shapely, object xy) under the pad strip
    (|across| <= pad half width) that contains / is nearest the grasp point."""
    from shapely import affinity
    from shapely.geometry import Point, box
    if geom is None or geom.is_empty:
        return float("nan")
    strip = affinity.translate(affinity.rotate(box(-1.0, -FH.PAD_W / 2, 1.0, FH.PAD_W / 2), d_deg, origin=(0, 0)), *xy)
    g = geom.intersection(strip)
    if g.is_empty:
        return float("nan")
    comps = [c for c in getattr(g, "geoms", [g]) if c.area > 1e-8]
    if not comps:
        return float("nan")
    c = min(comps, key=lambda c: c.distance(Point(*xy)))
    a = math.radians(d_deg)
    v = (np.asarray(c.exterior.coords) - np.array(xy)) @ np.array([math.cos(a), math.sin(a)])
    return float(v.max() - v.min())


def footprints(mesh, pieces, z0, z1):
    """(mesh section at mid pad height, union of the collision pieces' footprints within z0..z1) as shapely geometry."""
    import trimesh
    from scipy.spatial import ConvexHull
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    polys = []
    for m in pieces:
        s = m
        for o, n in (([0, 0, z0], [0, 0, 1]), ([0, 0, z1], [0, 0, -1])):
            s = trimesh.intersections.slice_mesh_plane(s, n, o) if s is not None and len(s.vertices) else s
        if s is not None and len(s.vertices) >= 3:
            try:
                q = s.vertices[:, :2]
                polys.append(Polygon(q[ConvexHull(q).vertices]))
            except Exception:
                pass
    col = unary_union(polys) if polys else None
    msh = None
    try:
        sec = mesh.section(plane_origin=[0, 0, (z0 + z1) / 2], plane_normal=[0, 0, 1])
        p2, T = sec.to_2D()
        mp = []
        for pg in p2.polygons_full:
            q = np.c_[np.asarray(pg.exterior.coords), np.zeros(len(pg.exterior.coords)), np.ones(len(pg.exterior.coords))] @ T.T
            mp.append(Polygon(q[:, :2], [(np.c_[np.asarray(i.coords), np.zeros(len(i.coords)), np.ones(len(i.coords))] @ T.T)[:, :2] for i in pg.interiors]))
        msh = unary_union(mp) if mp else None
    except Exception:
        msh = None
    return msh, col


def mesh_hits(hand, mesh, n=300000):
    """number of mesh surface points inside any hand part (0 = the hand does not touch the visual mesh)."""
    import trimesh
    P = trimesh.sample.sample_surface(mesh, n)[0]
    hit = np.zeros(len(P), bool)
    for _, hm in hand:
        A, o = hm.face_normals, hm.triangles[:, 0, :]
        k = np.all(P @ A.T - np.einsum("ij,ij->i", A, o) <= 0, axis=1)
        hit |= k
    return int(hit.sum())


def _hull(m):
    import coal
    v = coal.StdVec_Vec3s()
    v.extend([np.asarray(p, float) for p in m.vertices])
    return coal.Convex.convexHull(v, False, "")


def clearance(hand, pieces):
    """signed min distance [m] hand vs the object's own collision model (coal; negative = penetration), and the part."""
    import coal
    best = (float("nan"), "")
    if not pieces:
        return best
    best = (1e9, "")
    for nm, hm in hand:
        ho = _hull(hm)
        for pm in pieces:
            po = _hull(pm)
            req, res = coal.DistanceRequest(), coal.DistanceResult()
            d = coal.distance(ho, coal.Transform3s(), po, coal.Transform3s(), req, res)
            if d < best[0]:
                best = (d, nm)
    return best


def shade(m, rgb, alpha):
    n = m.face_normals
    l = 0.55 + 0.45 * np.clip(n @ np.array([0.3, -0.4, 0.86]), 0, 1)
    return np.c_[np.outer(l, rgb), np.full(len(n), alpha)]


def draw(ax, items, view, lim):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    tris, cols = [], []
    for m, rgb, alpha in items:
        tris.append(m.vertices[m.faces])
        cols.append(shade(m, rgb, alpha))
    pc = Poly3DCollection(np.vstack(tris), facecolors=np.vstack(cols), edgecolors="none")
    ax.add_collection3d(pc)
    ax.set_proj_type("ortho")
    ax.view_init(*view)
    (x0, x1), (y0, y1), (z0, z1) = lim
    ax.set_xlim(x0, x1), ax.set_ylim(y0, y1), ax.set_zlim(z0, z1)
    ax.set_box_aspect((x1 - x0, y1 - y0, z1 - z0))
    ax.set_xlabel("x [mm]"), ax.set_ylabel("y [mm]")
    ax.tick_params(labelsize=6)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/ci_mpc_runs/h1_s1/grasp_review"))
    ap.add_argument("--objects", nargs="*", default=[n for n in PROPOSAL if n not in RETIRED])
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import trimesh
    from scipy.spatial import ConvexHull
    os.makedirs(a.out, exist_ok=True)
    rows = {}
    for name in a.objects:
        pr = PROPOSAL[name]
        ex = EXTRA.get(name)
        h = float(ex["mesh"].bounds[1][2] - ex["mesh"].bounds[0][2]) if ex else O.height(name)
        mass_kg, sym = (ex["mass"], ex["sym"]) if ex else (O.OBJECTS[name]["mass"], O.OBJECTS[name]["sym"])
        zt = z_tip_rule(h)
        up = np.eye(4)
        up[2, 3] = h / 2                                    # object frame -> table frame (table at z = 0)
        pieces = [m.copy().apply_transform(up) for m in sim_pieces(name)]
        mesh = (ex["mesh"].copy() if ex else trimesh.load(O.stl_path(name))).apply_transform(up)
        dirs = pr["dirs"] or pr.get("try_dirs", ())
        ztop = min(h, zt + FH.PAD_H)
        fp_mesh, fp_col = footprints(mesh, pieces, zt, ztop)
        if not pieces:
            fp_col = fp_mesh
        cand = []
        for d in dirs:
            wm, wc = _strip_width(fp_mesh, pr["xy"], d), _strip_width(fp_col, pr["xy"], d)
            w = float(np.nanmax([wm, wc]))
            hand = hand_meshes(FH.pose(pr["xy"][0], pr["xy"][1], zt, math.radians(d)))
            cl, part = clearance(hand, pieces)
            hand2 = hand_meshes(FH.pose(pr["xy"][0], pr["xy"][1], zt, math.radians(d + 180)))
            cl2, part2 = clearance(hand2, pieces)
            cand.append(dict(dir_deg=d, yaws_deg=[d, d + 180], width_mm=round(1e3 * w, 1),
                             width_mesh_mm=round(1e3 * wm, 1), width_collision_mm=round(1e3 * wc, 1),
                             mesh_hits=[mesh_hits(hand, mesh), mesh_hits(hand2, mesh)],
                             side_gap_mm=round(1e3 * (FH.MAX_OPEN - w) / 2, 1), fits=bool(w < FH.MAX_OPEN),
                             self_clear_mm=[round(1e3 * cl, 1), round(1e3 * cl2, 1)], self_part=[part, part2]))
        ok = bool(pr["dirs"]) and all(c["fits"] and (not pieces or min(c["self_clear_mm"]) > 0) and max(c["mesh_hits"]) == 0 for c in cand)
        rows[name] = dict(object=name, mass_g=round(1e3 * mass_kg, 2),
                          extent_mm=[round(1e3 * float(v), 1) for v in (mesh.bounds[1] - mesh.bounds[0])],
                          grasp_xy_mm=[round(1e3 * v, 1) for v in pr["xy"]], z_tip_mm=round(1e3 * zt, 1),
                          pad_overlap_mm=round(1e3 * (min(h, zt + FH.PAD_H) - zt), 1),
                          palm_above_top_mm=round(1e3 * (zt + FH.FREE_DEPTH - h), 1),
                          goal_yaw_sym_deg=round(math.degrees(sym), 1),
                          proposed=("grasp" if ok else "N/A"), candidates=cand, note=pr["note"])
        # ---- figure
        fig = plt.figure(figsize=(13, 6.4), dpi=130)
        hand = hand_meshes(FH.pose(pr["xy"][0], pr["xy"][1], zt, math.radians(dirs[0]))) if dirs else []
        allv = np.vstack([mesh.vertices] + [m.vertices for _, m in hand])
        c0, c1 = allv.min(0), allv.max(0)
        r = max(c1[0] - c0[0], c1[1] - c0[1]) / 2 * 1.08
        mid = (c0 + c1) / 2
        small = max(mesh.bounds[1][:2] - mesh.bounds[0][:2]) < 0.06
        r2 = 0.062 if small else r                          # top view: zoom on small objects
        mid2 = np.array([pr["xy"][0], pr["xy"][1]]) if small else mid[:2]
        lim = ((mid[0] - r, mid[0] + r), (mid[1] - r, mid[1] + r), (0, max(c1[2], 2 * r * 0.5)))
        S = 1e3
        items = []
        if name == "pin":
            items += [(pieces[0], (1.0, 0.55, 0.1), 1.0), (pieces[1], (0.3, 0.5, 0.9), 1.0)]
        else:
            items += [(mesh, (0.72, 0.72, 0.72), 1.0)]
        for nm, m in hand:
            items.append((m, (0.85, 0.15, 0.15) if nm.endswith("tip") else (0.25, 0.25, 0.3), 0.35 if nm == "palm" else 0.9))
        sc = [(m.copy().apply_scale(S), c, al) for m, c, al in items]
        limS = tuple((S * lo, S * hi) for lo, hi in lim)
        # top view: object only in 3-D (hand would hide it), hand + pads as 2-D outlines
        ax = fig.add_subplot(1, 2, 1)
        for i, m in enumerate(pieces):
            hull = m.vertices[:, :2][ConvexHull(m.vertices[:, :2]).vertices] * S
            col = ((1.0, 0.55, 0.1), (0.3, 0.5, 0.9))[i] if name == "pin" else (0.72, 0.72, 0.72)
            if len(m.vertices) < 3:
                continue
            ax.fill(*hull.T, color=col, alpha=0.9 if name == "pin" else 0.55, lw=0)
            ax.plot(*np.vstack([hull, hull[:1]]).T, color="k", lw=0.5)
        if name != "pin":
            pl = mesh.vertices[:, :2][ConvexHull(mesh.vertices[:, :2]).vertices] * S
            sec = mesh.section(plane_origin=[0, 0, min(h - 1e-4, zt + FH.PAD_H / 2)], plane_normal=[0, 0, 1])
            if sec is not None:
                for e in sec.discrete:
                    ax.plot(S * e[:, 0], S * e[:, 1], color="k", lw=1.1)
        for j, d in enumerate(dirs):
            ar = math.radians(d)
            cdir, adir = np.array([math.cos(ar), math.sin(ar)]), np.array([-math.sin(ar), math.cos(ar)])
            for sgn in (1, -1):
                ctr = np.array(pr["xy"]) + sgn * cdir * (FH.MAX_OPEN / 2 + 0.0076)
                q = np.array([ctr + sx * cdir * 0.0076 + sy * adir * FH.PAD_W / 2 for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1), (1, 1))]) * S
                ax.fill(*q.T, color=(0.85, 0.15, 0.15), alpha=0.75 if (pr["dirs"] and j == 0) else 0.3, lw=0)
                ax.plot(*q.T, color=(0.6, 0, 0), lw=0.8, ls="-" if pr["dirs"] else "--")
            if j == 0:
                for nm, m in hand:
                    if nm == "palm":
                        hl = m.vertices[:, :2][ConvexHull(m.vertices[:, :2]).vertices] * S
                        ax.plot(*np.vstack([hl, hl[:1]]).T, color=(0.25, 0.25, 0.3), lw=1.0, ls=":")
            ax.annotate("", xy=S * (np.array(pr["xy"]) + cdir * 0.012), xytext=S * (np.array(pr["xy"]) + cdir * FH.MAX_OPEN / 2),
                        arrowprops=dict(arrowstyle="->", color=(0.6, 0, 0), lw=1))
        ax.plot(S * pr["xy"][0], S * pr["xy"][1], "k+", ms=10, mew=1.5)
        ax.plot(0, 0, "o", color="tab:green", ms=4)
        if name == "pin":
            ax.annotate("head box 20 x 10 x 10 mm\n(rectangular section): GRASP", xy=(S * 0.012, S * 0.004), xytext=(30, 22), ha="left",
                        fontsize=8, color=(0.7, 0.35, 0), arrowprops=dict(arrowstyle="-", color=(0.7, 0.35, 0)))
            ax.annotate("shank box 19 x 8 x 8 mm\n(stands for the round\ndia-8 shank): never grasped", xy=(S * -0.016, S * -0.003), xytext=(-55, -24), ha="left",
                        fontsize=8, color=(0.2, 0.35, 0.8), arrowprops=dict(arrowstyle="-", color=(0.2, 0.35, 0.8)))
        ax.set_aspect("equal")
        ax.set_xlim(S * (mid2[0] - r2), S * (mid2[0] + r2)), ax.set_ylim(S * (mid2[1] - r2), S * (mid2[1] + r2))
        ax.set_xlabel("object x [mm]"), ax.set_ylabel("object y [mm]")
        ax.grid(alpha=0.25)
        ax.set_title("top view: collision pieces (filled), mesh section at pad height (black),\npads at 80 mm for every allowed yaw (red), palm outline (dotted)", fontsize=8)
        ax2 = fig.add_subplot(1, 2, 2, projection="3d")
        draw(ax2, sc, (28, -55), limS)
        ax2.set_zlabel("z above table [mm]")
        ax2.set_title("oblique view: object + open Franka Hand (collision model) at the first yaw", fontsize=8)
        rw = rows[name]
        txt = (f"{name}   {rw['mass_g']} g   extent {rw['extent_mm']} mm   goal yaw symmetry {rw['goal_yaw_sym_deg']} deg (0 = none)\n"
               f"grasp point (object frame) {rw['grasp_xy_mm']} mm   fingertip bottom {rw['z_tip_mm']} mm above table   "
               f"pad overlap {rw['pad_overlap_mm']} mm   palm above top {rw['palm_above_top_mm']} mm\n"
               + "\n".join(f"closing dir {c['dir_deg']} deg (hand yaws {c['yaws_deg']}): width mesh {c['width_mesh_mm']} / collision {c['width_collision_mm']} mm vs 80 mm -> "
                           f"{'fits, ' + str(c['side_gap_mm']) + ' mm per side' if c['fits'] else 'DOES NOT FIT'}; "
                           f"hand to own collision model {c['self_clear_mm']} mm, mesh points inside hand {c['mesh_hits']}" for c in cand)
               + f"\nPROPOSED: {rw['proposed']}   ({pr['note']})")
        fig.text(0.01, 0.99, txt, va="top", fontsize=8, family="monospace")
        fig.subplots_adjust(top=0.80, left=0.06, right=0.98, bottom=0.07, wspace=0.12)
        fig.savefig(os.path.join(a.out, f"{name}.png"))
        plt.close(fig)
        print(json.dumps(rw))
    json.dump(rows, open(os.path.join(a.out, "proposal.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
