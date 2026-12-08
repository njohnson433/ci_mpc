#!/usr/bin/env python3
"""Build the S1 object-set assets (ci_mpc_planner/assets/object_set/<name>/): STL mesh, convex collision pieces for the
simulated body, meta.json (source, frame transform, volume, footprint IoU of the planner primitives).

    python3 scripts/objset/build_object_set.py [--pa ~/ext/dairlib_pa]      (deterministic; rerun after changing a fit)

Push Anything objects: their released mesh + 10 convex pieces (examples/sampling_c3/urdf/<src>/), moved into our object
frame: origin xy = mesh volume centroid, x = major principal axis of the top-down footprint (sign: angle in (-90, 90]),
z = 0 at mid height. Each piece is re-hulled (scipy ConvexHull) so PhysX gets convex meshes.
Primitive objects (pin, cube_wood, box_card): STL = the planner boxes (the sim builds them as primitives).
nut_m8: ISO 4032 hexagon (s 13, m 6.8) with the bore (d 6.647, as a 12-gon) as 12 convex prisms; STL = those prisms.
"""
import argparse
import json
import math
import os
import struct
import subprocess
import sys

import numpy as np
from scipy.ndimage import binary_fill_holes
from scipy.spatial import ConvexHull

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "ci_mpc_planner"))
from ci_mpc_planner.c3plus import object_set as OS  # noqa: E402

RES = 0.001


def write_stl(path, V, F):
    V, F = np.asarray(V, float), np.asarray(F, int)
    with open(path, "wb") as f:
        f.write(b"ci_mpc object_set".ljust(80, b" "))
        f.write(struct.pack("<I", len(F)))
        for a, b, c in F:
            n = np.cross(V[b] - V[a], V[c] - V[a])
            n = n / (np.linalg.norm(n) + 1e-30)
            f.write(struct.pack("<12fH", *n, *V[a], *V[b], *V[c], 0))


def write_obj(path, V, F):
    with open(path, "w") as f:
        f.write("# ci_mpc object_set convex piece (object frame, m)\n")
        for v in V:
            f.write(f"v {v[0]:.7f} {v[1]:.7f} {v[2]:.7f}\n")
        for a, b, c in F:
            f.write(f"f {a + 1} {b + 1} {c + 1}\n")


def hull(V):
    h = ConvexHull(V)
    used = np.unique(h.simplices)
    remap = -np.ones(len(V), int)
    remap[used] = np.arange(len(used))
    F = remap[h.simplices]
    W = V[used]
    c = W.mean(0)
    for k, (a, b, d) in enumerate(F):          # outward winding
        if np.dot(np.cross(W[b] - W[a], W[d] - W[a]), W[a] - c) < 0:
            F[k] = [a, d, b]
    return W, F


def volume_centroid(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    vol = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6
    return vol.sum(), (vol[:, None] * (a + b + c) / 4).sum(0) / vol.sum()


def raster(V, F, res=RES, pad=0):
    lo = V[:, :2].min(0) - pad * res
    hi = V[:, :2].max(0) + pad * res
    n = np.ceil((hi - lo) / res).astype(int) + 1
    g = np.zeros((n[1], n[0]), bool)
    for f in F:
        P = (V[f, :2] - lo) / res
        x0, y0 = np.floor(P.min(0)).astype(int)
        x1, y1 = np.ceil(P.max(0)).astype(int)
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        pts = np.stack([xs.ravel(), ys.ravel()], 1) + 0.0
        a, b, c = P

        def s(p, q, r):
            return (q[0] - p[0]) * (r[:, 1] - p[1]) - (q[1] - p[1]) * (r[:, 0] - p[0])
        d1, d2, d3 = s(a, b, pts), s(b, c, pts), s(c, a, pts)
        ins = ~(((d1 < 0) | (d2 < 0) | (d3 < 0)) & ((d1 > 0) | (d2 > 0) | (d3 > 0)))
        ok = pts[ins].astype(int)
        ok = ok[(ok[:, 0] >= 0) & (ok[:, 1] >= 0) & (ok[:, 0] < n[0]) & (ok[:, 1] < n[1])]
        g[ok[:, 1], ok[:, 0]] = True
    return binary_fill_holes(g), lo


def parts_mask(name, shape, lo):
    ny, nx = shape
    X, Y = np.meshgrid(lo[0] + np.arange(nx) * RES, lo[1] + np.arange(ny) * RES)
    m = np.zeros(shape, bool)
    for p in OS.spec(name).parts:
        if p.kind == "box":
            m |= (abs(X - p.pos[0]) <= p.size[0]) & (abs(Y - p.pos[1]) <= p.size[1])
        else:
            m |= np.hypot(X - p.pos[0], Y - p.pos[1]) <= p.size[0]
    return m


def box_mesh(cx, cy, cz, hx, hy, hz):
    V = np.array([[cx + sx * hx, cy + sy * hy, cz + sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    return hull(V)


def merge(pieces):
    V, F, off = [], [], 0
    for v, f in pieces:
        V.append(v)
        F.append(f + off)
        off += len(v)
    return np.vstack(V), np.vstack(F)


def load_obj(path):
    return OS.read_obj(path)


def build_pa(name, pa_root):
    src = OS.OBJECTS[name]["src"]
    d = os.path.join(pa_root, "examples", "sampling_c3", "urdf", src)
    V, F = load_obj(os.path.join(d, f"{src}.obj"))
    vol, com = volume_centroid(V, F)
    g, lo = raster(V, F, 0.002)
    ys, xs = np.nonzero(g)
    P = np.stack([xs, ys], 1) * 0.002 + lo
    w, E = np.linalg.eigh(np.cov((P - P.mean(0)).T))
    ang = float(np.arctan2(E[1, 1], E[0, 1]))
    if ang > math.pi / 2:
        ang -= math.pi
    if ang <= -math.pi / 2:
        ang += math.pi
    zmid = float((V[:, 2].min() + V[:, 2].max()) / 2)
    c, s = math.cos(-ang), math.sin(-ang)
    Rz = np.array([[c, -s], [s, c]])

    def tf(X):
        Y = X.copy()
        Y[:, :2] = (X[:, :2] - com[:2]) @ Rz.T
        Y[:, 2] = X[:, 2] - zmid
        return Y
    Vt = tf(V)
    out = OS.asset_dir(name)
    os.makedirs(out, exist_ok=True)
    write_stl(OS.stl_path(name), Vt, F)
    k = 0
    pieces_vol = 0.0
    while os.path.exists(os.path.join(d, f"{src}_convex_{k}.obj")):
        Vc, _ = load_obj(os.path.join(d, f"{src}_convex_{k}.obj"))
        W, Fh = hull(tf(Vc))
        pieces_vol += volume_centroid(W, Fh)[0]
        write_obj(os.path.join(out, f"collision_{k:02d}.obj"), W, Fh)
        k += 1
    gt, lot = raster(Vt, F, RES, pad=80)
    m = parts_mask(name, gt.shape, lot)
    iou = float((m & gt).sum() / (m | gt).sum())
    commit = subprocess.run(["git", "-C", pa_root, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return dict(source=f"DAIRLab/dairlib examples/sampling_c3/urdf/{src} @ {commit}",
                transform=dict(origin_in_source=[float(com[0]), float(com[1]), zmid], yaw_deg=math.degrees(ang),
                               note="p_obj = Rz(-yaw) (p_src - origin) (z: minus origin z)"),
                extent_mm=np.round((Vt.max(0) - Vt.min(0)) * 1e3, 1).tolist(), mesh_volume_cm3=round(vol * 1e6, 2),
                convex_pieces=k, convex_volume_cm3=round(pieces_vol * 1e6, 2), footprint_iou_planner=round(iou, 4),
                released_sim_mass_kg=0.05, released_controller_mass_kg=1.0)


def build_primitive(name):
    out = OS.asset_dir(name)
    os.makedirs(out, exist_ok=True)
    sp = OS.spec(name)
    V, F = merge([box_mesh(p.pos[0], p.pos[1], p.pos[2], *p.size) for p in sp.parts])
    write_stl(OS.stl_path(name), V, F)
    return dict(source="planner primitives (object_set.py)", extent_mm=np.round((V.max(0) - V.min(0)) * 1e3, 1).tolist(),
                footprint_iou_planner=1.0)


def build_nut(name):
    s_af, m_h, d_bore = 0.013, 0.0068, 0.006647
    R = s_af / math.sqrt(3)                    # circumradius
    def hexr(t):                               # hexagon boundary radius at angle t (flats at 0, 60, ... deg)
        u = (t % (math.pi / 3)) - math.pi / 6
        return (s_af / 2) / math.cos(u)
    rb = d_bore / 2
    out = OS.asset_dir(name)
    os.makedirs(out, exist_ok=True)
    pieces = []
    for k in range(12):                        # 30-deg sectors: corner / flat-midpoint on the hexagon, 2 bore points
        t0, t1 = math.radians(30 * k), math.radians(30 * (k + 1))
        ring = [(hexr(t) * math.cos(t), hexr(t) * math.sin(t)) for t in (t0, t1)] + \
               [(rb * math.cos(t), rb * math.sin(t)) for t in (t0, t1)]
        V = np.array([[x, y, z] for x, y in ring for z in (-m_h / 2, m_h / 2)])
        pieces.append(hull(V))
    for k, (W, Fh) in enumerate(pieces):
        write_obj(os.path.join(out, f"collision_{k:02d}.obj"), W, Fh)
    V, F = merge(pieces)
    write_stl(OS.stl_path(name), V, F)
    vol = sum(volume_centroid(W, Fh)[0] for W, Fh in pieces)
    return dict(source="ISO 4032 M8 nominal (s 13, m 6.8 mm; bore 6.647 mm), 12 convex prisms (bore as a 12-gon)",
                extent_mm=np.round((V.max(0) - V.min(0)) * 1e3, 1).tolist(), mesh_volume_cm3=round(vol * 1e6, 4),
                mass_from_volume_g=round(vol * 7850 * 1e3, 3), footprint_iou_planner="cylinder r_eq vs hexagon")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pa", default=os.path.expanduser("~/ext/dairlib_pa"))
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    for name in a.only or OS.NAMES:
        o = OS.OBJECTS[name]
        if "src" in o:
            m = build_pa(name, a.pa)
        elif name == "nut_m8":
            m = build_nut(name)
        else:
            m = build_primitive(name)
        m.update(OS.table_row(name))
        json.dump(m, open(os.path.join(OS.asset_dir(name), "meta.json"), "w"), indent=1)
        print(name, json.dumps({k: m[k] for k in ("extent_mm", "footprint_iou_planner", "mass_g", "split")}))


if __name__ == "__main__":
    main()
