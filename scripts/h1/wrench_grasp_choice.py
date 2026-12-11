#!/usr/bin/env python3
"""One image for the wrench grasp-point choice (user 2026-12-11): both candidate grasp points (-30 mm = current
grasp_areas.yaml, -69.1 mm = handle-middle rule) with the open Franka Hand (80 mm) drawn at each, and the centre of mass
marked three ways: mesh volume centroid (uniform density, = object-frame origin), the sim's COM (PhysX readback,
uniform density over the collision pieces) and the planner's COM (volume-weighted centroid of its 4 boxes).
Top view + side view (x-z, object resting at spawn height). Review only; nothing here is used by a run.

    ~/IsaacLab/.venv/bin/python scripts/h1/wrench_grasp_choice.py [--probe ~/ci_mpc_runs/collider_probe/colprobe6/collider_probe.json]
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

NAME = "ycb_wrench"
CANDS = [("A: -30 mm (current yaml)", (-0.030, 0.0), "C0"), ("B: -69.1 mm (handle middle)", (-0.0691, -0.0009), "C1")]


def hand_world(x, y, z_tip, psi, opening=FH.MAX_OPEN):
    T = FH.pose(x, y, z_tip, psi)
    out = []
    for nm, kind, data, Tp in FH.parts(opening):
        if kind == "mesh":
            V = FH.palm_vertices()
        else:
            h = 0.5 * np.asarray(data)
            V = np.array([[sx * h[0], sy * h[1], sz * h[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        Tw = T @ Tp
        out.append((nm, V @ Tw[:3, :3].T + Tw[:3, 3]))
    return out


def hull2(P):
    from scipy.spatial import ConvexHull
    h = ConvexHull(P)
    Q = P[h.vertices]
    return np.vstack([Q, Q[:1]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", default=os.path.expanduser("~/ci_mpc_runs/collider_probe/colprobe6/collider_probe.json"))
    ap.add_argument("--out", default=os.path.expanduser("~/ci_mpc_runs/h1_s1/grasp_review_wrench/wrench_grasp_choice.png"))
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import trimesh
    import yaml
    S = 1e3
    mesh = trimesh.load(O.stl_path(NAME))
    pieces = [trimesh.Trimesh(V, F) for V, F in (O.collision_meshes(NAME) or [])]   # none since 12-11 (boxes)
    zs = O.spawn_z(NAME)
    up = np.eye(4)
    up[2, 3] = zs
    mesh.apply_transform(up)
    for p in pieces:
        p.apply_transform(up)
    ga = yaml.safe_load(open(os.path.join(HERE, "..", "..", "ci_mpc_planner", "config", "grasp_areas.yaml")))
    z_tip = 1e-3 * ga["objects"][NAME]["z_tip_mm"]
    # three COMs (object frame, xy)
    com_mesh = mesh.center_mass[:2]       # not watertight but consistently wound: volume centroid = frame origin
    parts = O.OBJECTS[NAME]["parts"]
    vol = np.array([np.prod(p.size) for p in parts])
    com_plan = (vol @ np.array([p.pos[:2] for p in parts])) / vol.sum()
    com_sim = None
    mp = O.mass_properties(NAME)
    if mp is not None:                                   # explicit (12-11): what both sims author
        com_sim = np.array(mp["com"][:2])
        com_plan = np.array(O.spec(NAME).com[:2])
    elif os.path.exists(a.probe):
        com_sim = np.array(json.load(open(a.probe))["objects"][NAME]["coms"][0][:2])
    coms = [("mesh volume centroid (uniform density)", com_mesh, "k", "o"),
            ("sim COM" + (" (explicit)" if mp is not None else " (PhysX, collision pieces)"), com_sim, "C3", "s"),
            ("planner COM" + (" (explicit)" if mp is not None else " (boxes)"), com_plan, "C2", "D")]

    fig = plt.figure(figsize=(15, 11))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.35, 1.0])
    ax = fig.add_subplot(gs[0])
    for p in pieces:
        Q = hull2(p.vertices[:, :2] * S)
        ax.fill(Q[:, 0], Q[:, 1], color="0.82", ec="0.55", lw=0.5, zorder=1)
    MV = mesh.vertices[:, :2] * S
    ax.scatter(MV[::3, 0], MV[::3, 1], s=0.15, c="0.25", zorder=2)
    for p in parts:
        c, h = np.array(p.pos[:2]) * S, np.array(p.size[:2]) * S
        ax.add_patch(plt.Rectangle(c - h, 2 * h[0], 2 * h[1], fill=False, ec="C2", lw=1.0, ls="--", zorder=3))
    for lab, (gx, gy), col in CANDS:
        for nm, W in hand_world(gx, gy, z_tip, math.pi / 2):
            Q = hull2(W[:, :2] * S)
            pad = nm.endswith("tip")
            ax.fill(Q[:, 0], Q[:, 1], color=col, alpha=0.45 if pad else (0.10 if nm == "palm" else 0.22),
                    ec=col, lw=0.8 if pad else 0.5, zorder=4)
        ax.plot(gx * S, gy * S, "+", c=col, ms=16, mew=2.5, zorder=6, label=f"grasp {lab} + open hand")
    for lab, c, col, mk in coms:
        if c is None:
            continue
        ax.plot(c[0] * S, c[1] * S, mk, c=col, ms=9, mec="w", mew=1.2, zorder=7,
                label=f"{lab}: x {c[0] * S:+.1f} mm")
    lines = []
    for lab, (gx, gy), col in CANDS:
        d = [f"{n.split(' (')[0]} {math.hypot(gx - c[0], gy - c[1]) * S:.0f} mm" for n, c, _, _ in coms if c is not None]
        lines.append(f"{lab.split(':')[0]}: distance to COM: " + ", ".join(d))
    ax.text(1.02, 0.02, "\n".join(lines).replace(": distance to COM: ", ":\n  distance to COM:\n  ").replace(", ", "\n  "),
            transform=ax.transAxes, fontsize=9, va="bottom", bbox=dict(fc="w", ec="0.7"))
    ax.set_aspect("equal")
    ax.set_xlim(-175, 85)
    ax.set_ylim(-95, 95)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9)
    ax.set_xlabel("x [mm] (object frame; head +x, handle -x)")
    ax.set_ylabel("y [mm]")
    ax.set_title("Wrench (252 g) top view: dots = mesh, green dashed = planner boxes = sim collider (since 12-11)\n"
                 "open hand (80 mm, closing across the handle) at each grasp point: palm lightest, finger links, pads darkest",
                 fontsize=10)
    # side view
    ax2 = fig.add_subplot(gs[1])
    xs = np.arange(mesh.bounds[0][0], mesh.bounds[1][0], 0.002)
    V = mesh.vertices
    lo, hi = [], []
    for x in xs:
        m = np.abs(V[:, 0] - x) < 0.0015
        lo.append(V[m, 2].min() if m.any() else np.nan)
        hi.append(V[m, 2].max() if m.any() else np.nan)
    ax2.fill_between(S * xs, S * np.array(lo), S * np.array(hi), color="0.35", alpha=0.7, label="wrench mesh (side)", zorder=3)
    for lab, (gx, gy), col in CANDS:
        for nm, W in hand_world(gx, gy, z_tip, math.pi / 2):
            Q = hull2(W[:, [0, 2]] * S)
            pad = nm.endswith("tip")
            ax2.fill(Q[:, 0], Q[:, 1], color=col, alpha=0.45 if pad else 0.12, ec=col, lw=0.6, zorder=2)
    for lab, c, col, mk in coms:
        if c is not None:
            ax2.axvline(c[0] * S, color=col, ls=":", lw=1.2)
    ax2.axhline(0, color="saddlebrown", lw=2, label="table")
    ax2.set_aspect("equal")
    ax2.set_xlim(-175, 85)
    ax2.set_ylim(-3, 140)
    ax2.grid(alpha=0.3)
    ax2.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9)
    ax2.set_xlabel("x [mm]")
    ax2.set_ylabel("z above table [mm]")
    ax2.set_title(f"side view (wrench at spawn height {zs * S:.1f} mm; fingertip bottom {z_tip * S:.1f} mm above the "
                  "table; dotted = COM x positions)", fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=120)
    print(a.out)
    for lab, c, _, _ in coms:
        print(lab, None if c is None else np.round(c * S, 1))


if __name__ == "__main__":
    main()
