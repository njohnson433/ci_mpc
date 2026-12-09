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


YCB_ROOT = os.path.expanduser("~/ext/ycb/meshes")


def canon_frame(V, F, mode="pca"):
    """our object frame from a source mesh (z up): origin xy = volume centroid, z = 0 at mid height, x = major
    principal axis of the filled top-down footprint (mode "pca": the 2026-12-08 objects) or the long side of the
    footprint's minimum-area bounding rectangle (mode "obb": objects added 2026-12-09; PCA turns F / N / Y diagonal, so
    axis-aligned planner boxes fit badly). Angle in (-90, 90]. Returns (tf, com, ang, zmid, vol)."""
    vol, com = volume_centroid(V, F)
    g, lo = raster(V, F, 0.002)
    ys, xs = np.nonzero(g)
    P = np.stack([xs, ys], 1) * 0.002 + lo
    w, E = np.linalg.eigh(np.cov((P - P.mean(0)).T))
    ang = float(np.arctan2(E[1, 1], E[0, 1]))
    if mode == "obb":
        H = V[:, :2][ConvexHull(V[:, :2]).vertices]
        best = None
        for i in range(len(H)):
            e = H[(i + 1) % len(H)] - H[i]
            t = math.atan2(e[1], e[0])
            c_, s_ = math.cos(-t), math.sin(-t)
            Q = H @ np.array([[c_, -s_], [s_, c_]]).T
            ex = Q.max(0) - Q.min(0)
            if best is None or ex[0] * ex[1] < best[0] - 1e-12:
                best = (ex[0] * ex[1], t if ex[0] >= ex[1] else t + math.pi / 2)
        ang = math.atan2(math.sin(best[1]), math.cos(best[1]))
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
    return tf, com, ang, zmid, vol


def source_mesh(name, pa_root):
    """(V, F, directory, src) of the source mesh of a Push Anything ("src") or YCB ("ycb") object."""
    o = OS.OBJECTS[name]
    if "ycb" in o:
        import trimesh
        d = os.path.join(YCB_ROOT, o["ycb"], "google_16k")
        m = trimesh.load(os.path.join(d, "nontextured.stl"), force="mesh")
        m.merge_vertices()
        return np.asarray(m.vertices, float), np.asarray(m.faces, int), d, o["ycb"]
    src = o["src"]
    d = os.path.join(pa_root, "examples", "sampling_c3", "urdf", src)
    V, F = load_obj(os.path.join(d, f"{src}.obj"))
    return V, F, d, src


def footprint_iou(name, Vt, F):
    gt, lot = raster(Vt, F, RES, pad=80)
    m = parts_mask(name, gt.shape, lot)
    return float((m & gt).sum() / (m | gt).sum())


def build_pa(name, pa_root):
    V, F, d, src = source_mesh(name, pa_root)
    tf, com, ang, zmid, vol = canon_frame(V, F, OS.OBJECTS[name].get("frame", "pca"))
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
    iou = footprint_iou(name, Vt, F)
    commit = subprocess.run(["git", "-C", pa_root, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return dict(source=f"DAIRLab/dairlib examples/sampling_c3/urdf/{src} @ {commit}",
                transform=dict(origin_in_source=[float(com[0]), float(com[1]), zmid], yaw_deg=math.degrees(ang),
                               note="p_obj = Rz(-yaw) (p_src - origin) (z: minus origin z)"),
                extent_mm=np.round((Vt.max(0) - Vt.min(0)) * 1e3, 1).tolist(), mesh_volume_cm3=round(vol * 1e6, 2),
                convex_pieces=k, convex_volume_cm3=round(pieces_vol * 1e6, 2), footprint_iou_planner=round(iou, 4),
                released_sim_mass_kg=0.05, released_controller_mass_kg=1.0)


def build_ycb(name):
    """YCB object (google_16k scan, pose as scanned): STL in our frame + convex pieces by CoACD (threshold 0.05,
    <= 12 hulls, seed 0; needs the IsaacLab venv python: trimesh + coacd)."""
    import coacd
    V, F, d, src = source_mesh(name, None)
    tf, com, ang, zmid, vol = canon_frame(V, F, OS.OBJECTS[name].get("frame", "pca"))
    Vt = tf(V)
    out = OS.asset_dir(name)
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(out):
        if f.startswith("collision_"):
            os.remove(os.path.join(out, f))
    write_stl(OS.stl_path(name), Vt, F)
    coacd.set_log_level("error")
    parts = coacd.run_coacd(coacd.Mesh(Vt, F), threshold=0.05, max_convex_hull=12, seed=0)
    pieces_vol = 0.0
    for k, (Vc, _) in enumerate(parts):
        W, Fh = hull(np.asarray(Vc, float))
        pieces_vol += volume_centroid(W, Fh)[0]
        write_obj(os.path.join(out, f"collision_{k:02d}.obj"), W, Fh)
    return dict(source=f"YCB object set {src}, google_16k/nontextured.stl (ycb-benchmarks.s3 data/google)",
                transform=dict(origin_in_source=[float(com[0]), float(com[1]), zmid], yaw_deg=math.degrees(ang),
                               note="p_obj = Rz(-yaw) (p_src - origin) (z: minus origin z)"),
                extent_mm=np.round((Vt.max(0) - Vt.min(0)) * 1e3, 1).tolist(), mesh_volume_cm3=round(vol * 1e6, 2),
                convex_pieces=len(parts), convex_volume_cm3=round(pieces_vol * 1e6, 2),
                footprint_iou_planner=round(footprint_iou(name, Vt, F), 4))


def fit_boxes(V, F, kmax=5, target=0.92, seed=0):
    """axis-aligned boxes [(cx, cy, hx, hy)] fitted to the filled footprint of (V, F) (our frame) by IoU: differential
    evolution on a 2 mm raster, smallest count reaching `target` (else kmax). Returns (boxes, iou)."""
    from scipy.optimize import differential_evolution
    g, lo = raster(V, F, 0.002, pad=10)
    ny, nx = g.shape
    X, Y = np.meshgrid(lo[0] + np.arange(nx) * 0.002, lo[1] + np.arange(ny) * 0.002)
    xl, xh, yl, yh = V[:, 0].min(), V[:, 0].max(), V[:, 1].min(), V[:, 1].max()

    def mask(p):
        m = np.zeros(g.shape, bool)
        for cx, cy, hx, hy in p.reshape(-1, 4):
            m |= (abs(X - cx) <= hx) & (abs(Y - cy) <= hy)
        return m

    def cost(p):
        m = mask(p)
        return -float((m & g).sum() / (m | g).sum())
    best = None
    for k in range(1, kmax + 1):
        bnd = [(xl, xh), (yl, yh), (0.004, (xh - xl) / 2), (0.004, (yh - yl) / 2)] * k
        r = differential_evolution(cost, bnd, seed=seed, popsize=24, maxiter=400, tol=1e-7, polish=False)
        if best is None or -r.fun > best[1] + 0.01:
            best = (r.x.reshape(-1, 4), -r.fun)
        if best[1] >= target:
            break
    return best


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
    ap.add_argument("--fit", nargs="*", default=None, help="print fitted planner boxes for these objects and exit")
    a = ap.parse_args()
    if a.fit is not None:
        for name in a.fit:
            V, F, _, _ = source_mesh(name, a.pa)
            tf = canon_frame(V, F, OS.OBJECTS[name].get("frame", "pca"))[0]
            Vt = tf(V)
            bx, iou = fit_boxes(Vt, F)
            hz = float(Vt[:, 2].max())
            print(name, f"iou {iou:.3f} hz {hz:.5f} extent_mm {np.round((Vt.max(0) - Vt.min(0)) * 1e3, 1).tolist()}")
            print("   parts=[" + ", ".join(f"_box({b[0]:.4f}, {b[1]:.4f}, {b[2]:.4f}, {b[3]:.4f}, {hz:.5f})" for b in bx) + "],", flush=True)
        return
    for name in a.only or OS.NAMES:
        o = OS.OBJECTS[name]
        if "ycb" in o:
            m = build_ycb(name)
        elif "src" in o:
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
