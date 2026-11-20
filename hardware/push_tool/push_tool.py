"""Droppable round-rod pusher for the FR3 (stock Franka fingers) + parking stand. Parametric; writes STLs + a render.

Usage (needs manifold3d + trimesh + matplotlib, e.g. a scratch venv):
    python push_tool.py OUT_DIR [--finger path/to/franka finger.stl]   # finger mesh only for the render

All dimensions mm. Tool frame: z = 0 at the rod tip, z up (tool hangs tip-down in the hand).
Design notes: hardware/push_tool/README.md.
"""
import argparse
import os

import numpy as np
from manifold3d import Manifold
import trimesh

# ---------------------------------------------------------------- tool parameters
ROD_R = 5.0           # contact rod radius (planner: ee_radius 0.005, point / sphere model)
ROD_L = 45.0          # tip -> collar: objects up to this height touch only the rod
CORE_D = 5.3          # optional M5 steel threaded-rod core (glued); 0 = solid print
CORE_Z0 = 8.0         # core bore starts this far above the tip
COLLAR_R0, COLLAR_R1, COLLAR_H = 9.0, 13.0, 8.0     # cone seat (narrow end down)
KEY = (12.0, 17.0, 3.0)                             # yaw key tab: x from / to, half width y
NECK_R, NECK_H = 7.0, 8.0     # sets tip -> pad centre = 73 mm (wrist-camera axes crossing)
GRIP_W, GRIP_T = 24.0, 20.0     # grip block: x (across the fingers) / y (gripper closing axis)
CH_W, CH_D = 18.4, 1.0          # finger channel: width (fingertip 17.8 + 0.6) / depth per side -> hold width 18.0
LEDGE = 3.0                     # bottom ledge = vertical stop under the fingertips (takes the push reaction)
PAD_H = 18.0                    # Franka fingertip pad height (finger.stl z 36..54)
GRIP_TOP_EXTRA = 12.0           # block above the fingertip pads

# ---------------------------------------------------------------- stand parameters
CLR = 0.3                       # fit clearance
BASE = (70.0, 70.0, 5.0)
BASE_HOLE_D, BASE_HOLE_OFF = 4.5, 28.0
RING_R, RING_H = 24.0, 8.0
POST_R, POST_AT = 5.0, 19.0
TIP_CLEAR = 7.0                 # parked rod tip above the base plate

SEG = 96


def cyl(r0, h, r1=None, z0=0.0, x=0.0, y=0.0):
    m = Manifold.cylinder(h, r0, r0 if r1 is None else r1, SEG)
    return m.translate((x, y, z0))


def cube(x0, x1, y0, y1, z0, z1):
    return Manifold.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def derived():
    collar_z = ROD_L
    neck_z = collar_z + COLLAR_H
    grip_z0 = neck_z + NECK_H
    pad_z0 = grip_z0 + LEDGE
    grip_z1 = pad_z0 + PAD_H + GRIP_TOP_EXTRA
    return dict(collar_z=collar_z, neck_z=neck_z, grip_z0=grip_z0, pad_z0=pad_z0, grip_z1=grip_z1,
                pad_mid=pad_z0 + PAD_H / 2, hold_width=GRIP_T - 2 * CH_D)


def tool():
    d = derived()
    rod = cyl(ROD_R, ROD_L - ROD_R, z0=ROD_R) + Manifold.sphere(ROD_R, SEG).translate((0, 0, ROD_R))
    fillet = cyl(ROD_R, 3.0, COLLAR_R0, z0=d["collar_z"] - 3.0)
    collar = cyl(COLLAR_R0, COLLAR_H, COLLAR_R1, z0=d["collar_z"])
    key = cube(KEY[0], KEY[1], -KEY[2], KEY[2], d["collar_z"] + 2.0, d["neck_z"])
    neck = cyl(NECK_R, NECK_H + 0.5, z0=d["neck_z"] - 0.25)
    grip = cube(-GRIP_W / 2, GRIP_W / 2, -GRIP_T / 2, GRIP_T / 2, d["grip_z0"], d["grip_z1"])
    for s in (-1, 1):   # finger channels on the +-y faces, open at the top, ledge at the bottom
        y0, y1 = sorted((s * (GRIP_T / 2 - CH_D), s * (GRIP_T / 2 + 1)))
        grip -= cube(-CH_W / 2, CH_W / 2, y0, y1, d["pad_z0"], d["grip_z1"] + 1)
        # 1 mm lead-in chamfer at the channel mouth (top): wedge
        w = Manifold.cube((CH_W + 2, 2.0, 2.0)).translate((-(CH_W + 2) / 2, -1.0, -1.0)).rotate((45, 0, 0))
        grip -= w.translate((0, s * (GRIP_T / 2 - CH_D), d["grip_z1"]))
    t = rod + fillet + collar + key + neck + grip
    if CORE_D > 0:
        t -= cyl(CORE_D / 2, d["grip_z1"], z0=CORE_Z0)
    return t


def stand():
    d = derived()
    ring_top = TIP_CLEAR + BASE[2] + d["collar_z"] + RING_H     # collar bottom sits at ring_top - RING_H
    base = cube(-BASE[0] / 2, BASE[0] / 2, -BASE[1] / 2, BASE[1] / 2, 0, BASE[2])
    for sx in (-1, 1):
        for sy in (-1, 1):
            base -= cyl(BASE_HOLE_D / 2, BASE[2] + 2, z0=-1, x=sx * BASE_HOLE_OFF, y=sy * BASE_HOLE_OFF)
    posts = Manifold()
    for a in (90.0, 210.0, 330.0):
        posts += cyl(POST_R, ring_top - RING_H - BASE[2] + 1, z0=BASE[2] - 0.5,
                     x=POST_AT * np.cos(np.radians(a)), y=POST_AT * np.sin(np.radians(a)))
    ring = cyl(RING_R, RING_H, z0=ring_top - RING_H)
    ring -= cyl(COLLAR_R0 + CLR, RING_H + 0.01, COLLAR_R1 + CLR, z0=ring_top - RING_H)       # cone seat
    ring -= cyl(ROD_R + 2.0, RING_H + 2, z0=ring_top - RING_H - 1)                           # rod passage
    ring -= cube(KEY[0] - 1.0, RING_R + 1, -KEY[2] - CLR, KEY[2] + CLR, ring_top - 6.0 - CLR, ring_top + 1)  # key slot
    # posts must not block the rod passage: they sit at POST_AT > ROD_R + 2 + POST_R
    return base + posts + ring, ring_top


def to_trimesh(m):
    mesh = m.to_mesh()
    return trimesh.Trimesh(vertices=np.asarray(mesh.vert_properties)[:, :3], faces=np.asarray(mesh.tri_verts))


def render(out_png, tool_tm, stand_tm, ring_top, finger_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    d = derived()
    light = np.array([0.4, -0.6, 0.8]); light /= np.linalg.norm(light)
    finger = None
    if finger_path and os.path.exists(finger_path):
        finger = trimesh.load(finger_path); finger.apply_scale(1000.0)

    def fingers(width, pad_mid_world):
        out = []
        if finger is None:
            return out
        for s in (1, -1):
            T = np.eye(4)
            T[:3, :3] = np.diag([1, s, -1]) if s > 0 else np.diag([-1, -1, -1])
            T[:3, 3] = [0, s * width / 2, pad_mid_world + 45.0]     # finger.stl pad centre at z 45
            m = finger.copy(); m.apply_transform(T); out.append((m, (0.82, 0.82, 0.84)))
        return out

    def pin(x, y, yaw):
        head = trimesh.creation.box(extents=[20, 10, 10]); head.apply_translation([-10, 0, 5])
        sh = trimesh.creation.cylinder(radius=4, height=19, sections=32)
        sh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0])); sh.apply_translation([9.5, 0, 5])
        R = trimesh.transformations.rotation_matrix(yaw, [0, 0, 1]); R[:3, 3] = [x, y, 0]
        return [(head.apply_transform(R), (0.5, 0.52, 0.56)), (sh.apply_transform(R), (0.5, 0.52, 0.56))]

    def moved(m, z, col):
        m = m.copy(); m.apply_translation([0, 0, z]); return (m, col)

    BLUE, ORANGE = (0.20, 0.55, 0.85), (0.93, 0.62, 0.20)
    lift = 3.0
    s1 = [moved(tool_tm, lift, BLUE)] + fingers(d["hold_width"], d["pad_mid"] + lift)
    s1 += pin(-6, -12, np.pi / 2) + pin(35, 25, 0.4) + pin(-40, 30, 2.3)
    box_ = trimesh.creation.box(extents=[80, 80, 50]); box_.apply_translation([0, -46, 25])
    s2 = [moved(tool_tm, lift, BLUE)] + fingers(d["hold_width"], d["pad_mid"] + lift) + [(box_, (0.8, 0.3, 0.3))]
    seat = ring_top - RING_H - d["collar_z"]
    s3 = [(stand_tm, ORANGE), moved(tool_tm, seat, BLUE)] + fingers(40.0, d["pad_mid"] + seat + 20)
    s4 = [moved(tool_tm, 0, BLUE)]

    def draw(ax, scene, elev, azim, lim, title, table=True):
        tris, fcs = [], []
        xl, yl, zl = lim
        if table:
            st = 5.0
            for x in np.arange(xl[0], xl[1], st):
                for y in np.arange(yl[0], yl[1], st):
                    tris.append([[x, y, 0], [x + st, y, 0], [x + st, y + st, 0], [x, y + st, 0]]); fcs.append((0.93, 0.91, 0.86))
        for m, col in scene:
            v = m.vertices[m.faces]
            keep = np.all((v[:, :, 2] <= zl[1] + 2) & (v[:, :, 2] >= zl[0] - 2), axis=1)
            sh = 0.35 + 0.65 * np.clip(m.face_normals @ light, 0, 1)
            for t, k, s_ in zip(v, keep, sh):
                if k:
                    tris.append(t.tolist()); fcs.append(tuple(np.clip(np.array(col) * s_, 0, 1)))
        ax.add_collection3d(Poly3DCollection(tris, facecolors=fcs, edgecolor="none"))
        ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_zlim(*zl)
        ax.set_box_aspect([xl[1] - xl[0], yl[1] - yl[0], zl[1] - zl[0]])
        ax.view_init(elev=elev, azim=azim); ax.set_axis_off(); ax.set_title(title, fontsize=11)

    fig = plt.figure(figsize=(20, 7.5), dpi=120)
    draw(fig.add_subplot(1, 4, 1, projection="3d"), s4, 20, -55, ((-25, 25), (-25, 25), (0, 100)),
         "Tool (channel, ledge, cone collar, key)", table=False)
    draw(fig.add_subplot(1, 4, 2, projection="3d"), s1, 22, -60, ((-55, 55), (-55, 55), (0, 140)),
         "Pins: round rod r 5 = point contact")
    draw(fig.add_subplot(1, 4, 3, projection="3d"), s2, 22, 60, ((-55, 55), (-95, 30), (0, 140)),
         "Box 80x80x50: rod only below 45 mm")
    draw(fig.add_subplot(1, 4, 4, projection="3d"), s3, 15, -60, ((-40, 40), (-40, 40), (0, 160)),
         "Parked in the stand, gripper approaching", table=False)
    fig.suptitle(f"Droppable round-rod pusher: rod d{2 * ROD_R:.0f} x {ROD_L:.0f} mm, tip {d['pad_mid']:.0f} mm below "
                 f"the fingertip pad centre, hold width {d['hold_width']:.1f} mm, tool height {d['grip_z1']:.0f} mm",
                 fontsize=13)
    plt.tight_layout(); plt.savefig(out_png, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--finger", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t = tool()
    s, ring_top = stand()
    for name, m in (("push_tool", t), ("push_tool_stand", s)):
        assert m.status().name == "NoError", (name, m.status())
        tm = to_trimesh(m)
        assert tm.is_watertight, name
        tm.export(os.path.join(a.out, f"{name}.stl"))
        lo, hi = tm.bounds
        print(f"{name}.stl  bbox {np.round(hi - lo, 1)} mm  volume {tm.volume / 1000:.1f} cm^3  genus {m.genus()}")
    d = derived()
    print(f"tip -> pad centre {d['pad_mid']:.1f} mm, hold width {d['hold_width']:.1f} mm, ring top {ring_top:.1f} mm, "
          f"tool height {d['grip_z1']:.1f} mm")
    render(os.path.join(a.out, "push_tool_render.png"), to_trimesh(t), to_trimesh(s), ring_top, a.finger)


if __name__ == "__main__":
    main()
