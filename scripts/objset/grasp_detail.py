#!/usr/bin/env python3
"""Detailed grasp review of one object (2026-12-10, wrench review): top view, side profile (x-z) and a cross-section
(y-z) at every candidate grasp point, with the open Franka Hand's pads at 80 mm, the fingertip height and the table.
Mesh (true shape) and simulated collision pieces are both drawn; numbers are measured on the mesh / pieces, not taken
from a slice at one height (render_grasps.py's "mesh width" slices at the pad's mid height and misses low parts).

    ~/IsaacLab/.venv/bin/python scripts/objset/grasp_detail.py ycb_wrench --cand label:-30,0,90 rule:-69.1,-0.9,90 \
        --out ~/ci_mpc_runs/h1_s1/grasp_review_wrench
--cand name:x_mm,y_mm,closing_dir_deg (object frame). Writes <out>/<object>_detail.png + <object>_detail.json.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
from ci_mpc_planner import franka_hand as FH  # noqa: E402
from ci_mpc_planner.c3plus import object_set as O  # noqa: E402

PAD_T = 0.0076          # pad thickness along the closing axis (render_grasps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--cand", nargs="+", required=True)
    ap.add_argument("--z-tip-mm", type=float, default=2.0)
    ap.add_argument("--out", default=os.path.expanduser("~/ci_mpc_runs/h1_s1/grasp_review_detail"))
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import trimesh
    from scipy.spatial import ConvexHull
    os.makedirs(a.out, exist_ok=True)
    name = a.name
    mesh = trimesh.load(O.stl_path(name))
    pieces = [trimesh.Trimesh(V, F) for V, F in O.collision_meshes(name)]
    zs = O.spawn_z(name)                                   # sim: origin this high above the table
    up = np.eye(4)
    up[2, 3] = zs
    mesh.apply_transform(up)
    for p in pieces:
        p.apply_transform(up)
    zt = 1e-3 * a.z_tip_mm
    pad_top = zt + FH.PAD_H
    cands = []
    for c in a.cand:
        nm, v = c.split(":")
        x, y, d = (float(t) for t in v.split(","))
        cands.append(dict(name=nm, xy=(1e-3 * x, 1e-3 * y), dir=d))
    S = 1e3
    fig = plt.figure(figsize=(16, 4.2 + 3.2 * math.ceil(len(cands) / 2)), dpi=120)
    gs = fig.add_gridspec(1 + math.ceil(len(cands) / 2), 2, height_ratios=[1.3] + [1] * math.ceil(len(cands) / 2))
    # --- top view
    ax = fig.add_subplot(gs[0, 0])
    for p in pieces:
        H = p.vertices[:, :2][ConvexHull(p.vertices[:, :2]).vertices] * S
        ax.fill(*H.T, color=(0.75, 0.75, 0.75), alpha=0.6, lw=0)
        ax.plot(*np.vstack([H, H[:1]]).T, "k", lw=0.4)
    P2 = mesh.vertices[:, :2] * S
    ax.plot(*P2[::7].T, ",", color=(0.2, 0.2, 0.2), alpha=0.5)
    cols = plt.cm.tab10.colors
    for i, c in enumerate(cands):
        ar = math.radians(c["dir"])
        cd, ad = np.array([math.cos(ar), math.sin(ar)]), np.array([-math.sin(ar), math.cos(ar)])
        for sg in (1, -1):
            ctr = np.array(c["xy"]) + sg * cd * (FH.MAX_OPEN / 2 + PAD_T / 2)
            q = np.array([ctr + sx * cd * PAD_T / 2 + sy * ad * FH.PAD_W / 2
                          for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1), (1, 1))]) * S
            ax.fill(*q.T, color=cols[i], alpha=0.6)
        ax.plot(S * c["xy"][0], S * c["xy"][1], "+", color=cols[i], ms=12, mew=2, label=c["name"])
    ax.plot(0, 0, "o", color="tab:green", ms=4, label="origin = volume centroid (COM)")
    ax.set_aspect("equal"), ax.grid(alpha=0.3), ax.legend(fontsize=7, loc="upper left")
    ax.set_xlabel("x [mm]"), ax.set_ylabel("y [mm]")
    ax.set_title("top: collision pieces (grey), mesh points (dots), pads at 80 mm", fontsize=8)
    # --- side profile x-z (mesh lower / upper envelope, pieces envelope)
    ax = fig.add_subplot(gs[0, 1])
    xs = np.arange(mesh.bounds[0][0], mesh.bounds[1][0], 0.002)
    V = mesh.vertices
    lo, hi = [], []
    for x in xs:
        s = np.abs(V[:, 0] - x) < 0.0015
        lo.append(V[s, 2].min() if s.any() else np.nan), hi.append(V[s, 2].max() if s.any() else np.nan)
    ax.fill_between(S * xs, S * np.array(lo), S * np.array(hi), color=(0.3, 0.3, 0.3), alpha=0.6, label="mesh")
    clo, chi = [], []
    for x in xs:
        z = []
        for p in pieces:
            sec = p.section(plane_origin=[x, 0, 0], plane_normal=[1, 0, 0])
            if sec is not None:
                z += [sec.vertices[:, 2].min(), sec.vertices[:, 2].max()]
        clo.append(min(z) if z else np.nan), chi.append(max(z) if z else np.nan)
    ax.plot(S * xs, S * np.array(clo), "b-", lw=0.8, label="collision pieces")
    ax.plot(S * xs, S * np.array(chi), "b-", lw=0.8)
    ax.axhline(0, color="saddlebrown", lw=2, label="table")
    for i, c in enumerate(cands):
        ax.add_patch(plt.Rectangle((S * (c["xy"][0] - FH.PAD_W / 2), S * zt), S * FH.PAD_W, S * FH.PAD_H,
                                   color=cols[i], alpha=0.35))
        ax.text(S * c["xy"][0], S * pad_top + 0.5, c["name"], ha="center", fontsize=7, color=cols[i])
    ax.set_xlabel("x [mm]"), ax.set_ylabel("z above table [mm]"), ax.grid(alpha=0.3), ax.legend(fontsize=7)
    ax.set_title(f"side profile (object resting at spawn height {S * zs:.2f} mm): pad bands at each candidate", fontsize=8)
    rows = []
    for i, c in enumerate(cands):
        ax = fig.add_subplot(gs[1 + i // 2, i % 2])
        ar = math.radians(c["dir"])
        cd = np.array([math.cos(ar), math.sin(ar), 0.0])
        n = np.array([-math.sin(ar), math.cos(ar), 0.0])            # section plane normal = along the pad width
        o = np.array([c["xy"][0], c["xy"][1], 0.0])
        out = dict(name=c["name"], xy_mm=[S * v for v in c["xy"]], closing_dir_deg=c["dir"], yaws_deg=[c["dir"], c["dir"] + 180])
        for lab, m, col in (("mesh", mesh, "k"), ("collision", trimesh.util.concatenate(pieces), "b")):
            sec = m.section(plane_origin=o, plane_normal=n)
            if sec is None:
                continue
            Q = sec.vertices
            u = (Q - o) @ cd
            ax.plot(S * u, S * Q[:, 2], ".", color=col, ms=1.5, label=lab)
            band = (Q[:, 2] >= zt) & (Q[:, 2] <= pad_top)
            out[f"{lab}_width_mm"] = float(S * np.ptp(u[band])) if band.any() else 0.0
            out[f"{lab}_z_mm"] = [float(S * Q[:, 2].min()), float(S * Q[:, 2].max())]
        for x0 in (FH.MAX_OPEN / 2, -FH.MAX_OPEN / 2 - PAD_T):        # inner pad faces at +-40 mm
            ax.add_patch(plt.Rectangle((S * x0, S * zt), S * PAD_T, S * FH.PAD_H, color=cols[i], alpha=0.5))
        ax.axhline(0, color="saddlebrown", lw=2)
        ax.set_aspect("equal"), ax.grid(alpha=0.3), ax.legend(fontsize=7)
        ax.set_xlim(-S * (FH.MAX_OPEN / 2 + 0.012), S * (FH.MAX_OPEN / 2 + 0.012)), ax.set_ylim(-3, S * pad_top + 8)
        ax.set_xlabel("along the closing direction [mm]"), ax.set_ylabel("z [mm]")
        ax.set_title(f"{c['name']}: section at ({out['xy_mm'][0]:.1f}, {out['xy_mm'][1]:.1f}) mm, closing {c['dir']:.0f} deg; "
                     f"width mesh {out.get('mesh_width_mm', 0):.1f} / collision {out.get('collision_width_mm', 0):.1f} mm "
                     f"vs 80; pads z {S * zt:.1f}-{S * pad_top:.1f} mm", fontsize=8)
        out["com_offset_mm"] = float(S * math.hypot(*c["xy"]))
        rows.append(out)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, f"{name}_detail.png"))
    info = dict(object=name, mass_g=1e3 * O.OBJECTS[name]["mass"], mass_src=O.OBJECTS[name].get("mass_src"),
                size_src=O.OBJECTS[name].get("size_src"), mu_ee=O.OBJECTS[name]["mu_ee"], sym_deg=math.degrees(O.OBJECTS[name]["sym"]),
                spawn_z_mm=S * zs, planner_half_height_mm=S * O.spec(name).half_height, z_tip_mm=S * zt,
                pad_h_mm=S * FH.PAD_H, pad_w_mm=S * FH.PAD_W, max_open_mm=S * FH.MAX_OPEN,
                mesh_extent_mm=[float(v) for v in S * (mesh.bounds[1] - mesh.bounds[0])], candidates=rows)
    json.dump(info, open(os.path.join(a.out, f"{name}_detail.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
