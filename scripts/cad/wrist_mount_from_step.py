#!/usr/bin/env python3
"""Wrist camera bracket (2 x Orbbec Gemini 305) from its STEP file -> mesh + camera poses for the Isaac scene.

    <venv with gmsh numpy>/bin/python scripts/cad/wrist_mount_from_step.py \
        "docs/Franka D405 Wrist Mount.step" ci_mpc_perception/meshes/wrist_mount_2x_gemini.stl

(The STEP's name says D405: the bracket was designed for it; the D405 and the Gemini 305 share the 42 x 42 x 23 mm body.)

Mount frame M (what the mesh is written in, and what wrist_mount_2x_gemini_sim.yaml places on fr3_hand):
  origin = centre of the flange ring on its HAND-side face; z = tool axis (towards the fingers); x, y = STEP x, z.
  STEP: mm, ring axis = STEP y, hand side = -y (the cradles reach towards -y and look along -y).
  So p_M = R (p_STEP - C) / 1000 with R = [[1,0,0],[0,0,1],[0,-1,0]] and C the ring centre (largest y-axis cylinder).
  The ring itself is 8 mm thick and lies at z in [-8, 0] mm, i.e. between the robot flange and the hand.

Camera geometry from the STEP entities (per cradle): the two M3 holes (dia 3.2) give the mounting axis n (= viewing
direction, pointing towards the tool side) and the tangential baseline direction; the three cradle planes normal
to n give the back (-27.2), front (-3.2) and an inner step. Camera body = 42 x 42 x 23 mm between back and front.
Optical centre: front face centre, 2 mm behind the glass (approximate until hand-eye calibration).
"""
import re
import sys

import numpy as np

R = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])


def parse_step(path):
    s = open(path).read().replace("\n", " ")
    ent = dict(re.findall(r"#(\d+)=\s*(.*?);", s))
    num = lambda t: np.array([float(x) for x in t.split(",") if x.strip()])  # noqa: E731
    vec = lambda v: num(re.search(r"\(\s*'[^']*'\s*,\s*\(([^)]*)\)", v).group(1))  # noqa: E731
    pts = {k: vec(v) for k, v in ent.items() if v.startswith("CARTESIAN_POINT")}
    dirs = {k: vec(v) for k, v in ent.items() if v.startswith("DIRECTION")}

    def axis(k):
        a = re.findall(r"#(\d+)", ent[k])
        return pts[a[0]], dirs[a[1]]

    cyl, planes = [], []
    for v in ent.values():
        if v.startswith("CYLINDRICAL_SURFACE"):
            o, n = axis(re.findall(r"#(\d+)", v)[0])
            cyl.append((2 * float(v.rsplit(",", 1)[1].strip(" )")), o, n))
        elif v.startswith("PLANE("):
            o, n = axis(re.findall(r"#(\d+)", v)[0])
            planes.append((o, n))
    return cyl, planes


def geometry(step):
    cyl, planes = parse_step(step)
    ring = max((c for c in cyl if abs(abs(c[2][1]) - 1) < 1e-6), key=lambda c: c[0])
    C = ring[1] * np.array([1, 0, 1])           # ring centre on the y = 0 face (hand side)
    m3 = [(o, n) for d, o, n in cyl if abs(d - 3.2) < 0.05]
    cams = []
    for n0 in {tuple(np.round(n, 3)) for _, n in m3}:
        n = np.array(n0) / np.linalg.norm(n0)
        if n[1] > 0:                             # the viewing direction points to the hand side (-y)
            continue
        holes = [o for o, nn in m3 if np.allclose(np.round(nn, 3), n0)]
        if len(holes) != 2:
            continue
        mid = (holes[0] + holes[1]) / 2
        offs = sorted({round(float(o @ n), 2) for o, nn in planes if np.allclose(nn, n, atol=1e-3)})
        back, front = offs[0], offs[-1]
        lat = mid - (mid @ n) * n                # lateral position (component perpendicular to n)
        base = holes[1] - holes[0]
        base -= (base @ n) * n
        base /= np.linalg.norm(base)
        cams.append(dict(n=n, centre=lat + 0.5 * (back + front) * n, front=lat + front * n, baseline=base,
                         depth=front - back, m3_spacing=float(np.linalg.norm(holes[1] - holes[0]))))
    return C, cams


def to_mount(p_step, C):
    return R @ (np.asarray(p_step) - C) / 1000.0


def main():
    step, out = sys.argv[1], sys.argv[2]
    C, cams = geometry(step)
    print(f"ring centre (STEP mm): {C.round(2)}")
    cams.sort(key=lambda c: -to_mount(c["centre"], C)[1])     # camera_1 = +y_M side
    for i, c in enumerate(cams, 1):
        z = R @ c["n"]
        o = to_mount(c["front"], C) - 0.002 * z
        x = R @ c["baseline"]
        y = np.cross(z, x)
        radial = to_mount(c["centre"], C) * np.array([1, 1, 0])
        if y @ radial < 0:                       # image "down" = away from the tool axis (guess; check on the robot)
            x, y = -x, -y
        tilt = np.degrees(np.arccos(z[2]))
        # where the optical axis crosses the tool axis (closest approach to the z axis)
        t = -(o[:2] @ z[:2]) / (z[:2] @ z[:2])
        hit = o + t * z
        print(f"camera_{i}: optical centre {o.round(4).tolist()} m, z {z.round(4).tolist()}, x {x.round(4).tolist()}, "
              f"tilt {tilt:.1f} deg, body depth {c['depth']:.1f} mm, M3 spacing {c['m3_spacing']:.1f} mm, "
              f"axis meets the tool axis at z {hit[2] * 1000:.0f} mm (miss {np.linalg.norm(hit[:2]) * 1000:.1f} mm)")
        print(f"  yaml: position: {o.round(4).tolist()}\n        z_axis: {z.round(4).tolist()}\n"
              f"        x_axis: {x.round(4).tolist()}\n        body_centre: {to_mount(c['centre'], C).round(4).tolist()}")

    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.occ.importShapes(step)            # mm
    gmsh.model.occ.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 8)
    gmsh.option.setNumber("Mesh.MeshSizeMax", 8.0)
    gmsh.option.setNumber("Mesh.MeshSizeMin", 1.2)
    gmsh.model.mesh.generate(2)
    tris, nodes = [], {}
    tags, coords, _ = gmsh.model.mesh.getNodes()
    nodes = dict(zip(tags, coords.reshape(-1, 3)))
    for et, _, ntags in zip(*gmsh.model.mesh.getElements(2)):
        if et == 2:
            tris.append(ntags.reshape(-1, 3))
    gmsh.finalize()
    tris = np.concatenate(tris)
    V = np.array([to_mount(nodes[t], C) for t in tris.reshape(-1)]).reshape(-1, 3, 3).astype(np.float32)
    nrm = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(V), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = nrm, V
    with open(out, "wb") as fh:
        fh.write(b"wrist mount 2x Gemini 305, mount frame, metres".ljust(80, b" "))
        fh.write(np.uint32(len(V)).tobytes())
        fh.write(rec.tobytes())
    lo, hi = V.reshape(-1, 3).min(0), V.reshape(-1, 3).max(0)
    print(f"mesh: {len(V)} triangles -> {out}; bbox (mount frame, m) {lo.round(4).tolist()} .. {hi.round(4).tolist()}")


if __name__ == "__main__":
    main()
