"""STEP export of the pusher tool + stand (OpenCascade B-rep via build123d), same parameters as push_tool.py.

Usage (venv with build123d + manifold3d + trimesh):  python push_tool_step.py OUT_DIR
Writes push_tool.step, push_tool_stand.step, dowel_6x55.step (reference) and checks volumes against the mesh build.
"""
import os
import sys

from build123d import Align, Box, Cone, Cylinder, Pos, Rot, Solid, Sphere, Vector, Wire, export_step

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import push_tool as P  # noqa: E402  (single source of truth for every dimension)

BOT = (Align.CENTER, Align.CENTER, Align.MIN)


def cyl(r, h, z0=0.0, x=0.0, y=0.0):
    return Pos(x, y, z0) * Cylinder(r, h, align=BOT)


def cone(r0, r1, h, z0=0.0, x=0.0, y=0.0):
    return Pos(x, y, z0) * Cone(r0, r1, h, align=BOT)


def box(x0, x1, y0, y1, z0, z1):
    return Pos(x0, y0, z0) * Box(x1 - x0, y1 - y0, z1 - z0, align=(Align.MIN, Align.MIN, Align.MIN))


def rect_xz(w, h, y, zc):
    pts = [Vector(sx * w / 2, y, zc + sz * h / 2) for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    return Wire.make_polygon(pts, close=True)


def pocket(s, d):
    yf, yb = s * (P.GRIP_T / 2 + 0.01), s * (P.GRIP_T / 2 - P.POCKET_D)
    frustum = Solid.make_loft([rect_xz(d["rim_w"], d["rim_h"], yf, P.PAD_MID), rect_xz(d["pw"], d["ph"], yb, P.PAD_MID)])
    y0, y1 = sorted((yf - s * 0.02, s * (P.GRIP_T / 2 + 2)))
    outside = box(-d["rim_w"] / 2, d["rim_w"] / 2, y0, y1, P.PAD_MID - d["rim_h"] / 2, P.PAD_MID + d["rim_h"] / 2)
    return frustum + outside


def tool():
    d = P.derived()
    t = cone(P.COLLAR_R0, P.COLLAR_R1, P.COLLAR_H, z0=d["collar_z"])
    c0 = P.COLLAR_R0 - P.COLLAR_CHAMF
    t &= cone(c0, c0 + P.COLLAR_H, P.COLLAR_H, z0=d["collar_z"])                       # 45 deg bottom chamfer
    t += box(P.KEY[0], P.KEY[1], -P.KEY[2], P.KEY[2], d["collar_z"], d["neck_z"])
    t += cyl(P.NECK_R, d["grip_z0"] - d["neck_z"] + 0.5, z0=d["neck_z"] - 0.25)
    t += box(-d["grip_w"] / 2, d["grip_w"] / 2, -P.GRIP_T / 2, P.GRIP_T / 2, d["grip_z0"], d["grip_z1"])
    for s in (-1, 1):
        t -= pocket(s, d)
    for x in P.BORES_X:
        t -= cyl(P.ROD_HOLE_D / 2, P.ROD_IN + 0.01, z0=d["collar_z"] - 0.01, x=x)
        t -= Pos(x, 0, d["neck_z"] + P.GRUB_Z) * Rot(-90, 0, 0) * Cylinder(1.25, P.NECK_R + 2, align=BOT)
    return t


def dowel():
    r = P.ROD_D / 2
    return cyl(r, P.ROD_L + P.ROD_IN - r, z0=r) + Pos(0, 0, r) * Sphere(r)


def stand():
    d = P.derived()
    ring_top = P.TIP_CLEAR + P.BASE[2] + d["collar_z"] + P.RING_H
    bx = P.BASE[0] + (P.SEATS - 1) * P.SEAT_SP
    st = box(-bx / 2, bx / 2, -P.BASE[1] / 2, P.BASE[1] / 2, 0, P.BASE[2])
    for sx in (-1, 1):
        for sy in (-1, 1):
            st -= cyl(P.BASE_HOLE_D / 2, P.BASE[2] + 2, z0=-1, x=sx * (bx / 2 - (P.BASE[0] / 2 - P.BASE_HOLE_OFF)),
                      y=sy * P.BASE_HOLE_OFF)
    import math
    for i in range(P.SEATS):
        x0 = P.seat_x(i)
        for a in (90.0, 210.0, 330.0):
            st += cyl(P.POST_R, ring_top - P.RING_H - P.BASE[2] + 1, z0=P.BASE[2] - 0.5,
                      x=x0 + P.POST_AT * math.cos(math.radians(a)), y=P.POST_AT * math.sin(math.radians(a)))
        ring = cyl(P.RING_R, P.RING_H, z0=ring_top - P.RING_H)
        ring -= cone(P.COLLAR_R0 + P.CLR, P.COLLAR_R1 + P.CLR, P.RING_H + 0.01, z0=ring_top - P.RING_H)
        ring -= cyl(P.PRONG_SP / 2 + P.ROD_D / 2 + 1.5, P.RING_H + 2, z0=ring_top - P.RING_H - 1)
        ring -= box(P.KEY[0] - 1.0, P.RING_R + 1, -P.KEY[2] - P.CLR, P.KEY[2] + P.CLR,
                    ring_top - P.RING_H - 1, ring_top + 1)                                  # key slot, open at the bottom
        st += Pos(x0, 0, 0) * ring
    return st


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    mesh_vol = {"push_tool": P.to_trimesh(P.tool()).volume, "push_tool_stand": P.to_trimesh(P.stand()[0]).volume}
    for name, shape in (("push_tool", tool()), ("push_tool_stand", stand()), ("dowel_6x55", dowel())):
        assert shape.is_valid, name
        path = os.path.join(out, f"{name}.step")
        export_step(shape, path)
        bb = shape.bounding_box()
        line = f"{name}.step  bbox {bb.size.X:.1f} x {bb.size.Y:.1f} x {bb.size.Z:.1f} mm  volume {shape.volume / 1000:.2f} cm^3"
        if name in mesh_vol:
            line += f"  (mesh {mesh_vol[name] / 1000:.2f})"
        print(line)


if __name__ == "__main__":
    main()
