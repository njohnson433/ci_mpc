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
# THREE-BORE HUB: one printed body, two configurations by which dowels are glued in:
#   point     = centre bore only                (planner ee_radius 0.003, pusher_half_width 0)
#   two-prong = the two side bores at +-PRONG_SP/2 along x (planner ee_radius 0.003, pusher_half_width PRONG_SP/2)
ROD_D = 6.0           # STEEL dowels d6 (ISO 8734 6 x 55), dome-ground tips
ROD_L = 40.0          # exposed steel: objects up to this height touch only the rods
ROD_IN = 15.0         # inserted depth (collar + neck), glued + radial M3 grub screw per bore (in the neck)
ROD_HOLE_D = 6.05     # glue fit (5.9 for a press fit on most printers)
PRONG_SP = 20.0       # side-bore spacing (pin: head centre -> shank centre 19.5 mm)
COLLAR_R0, COLLAR_R1, COLLAR_H = 16.0, 20.0, 8.0    # cone seat (narrow end down); r0 encloses the side bores + 3 mm
COLLAR_CHAMF = 0.5                                  # 45 deg chamfer on the collar's bottom edge (prints on the bed:
                                                    # keeps elephant's foot off the seating cone)
KEY = (15.0, 23.0, 3.0)                             # yaw key tab: x from / to, half width y. Starts inside the collar
                                                    # and runs the full collar height (fused, no overhang, prints on the bed)
NECK_R = 15.0                                       # neck holds the upper part of the bores
GRUB_Z = 4.0                                        # M3 grub-screw axis above the neck start: in the neck, NOT through
                                                    # the seating cone
PAD_MID = 73.0        # tip -> fingertip pad centre (wrist-camera axes crossing)
# grip = a POCKET per fingertip with a 45 deg chamfered rim: closing fingers slide down the chamfers into the pocket,
# which fixes x, z and the rotations by form fit (capture range = POCKET_D in x and z); the parallel gripper centres y.
# Rotation about the gripper axis (y) is the soft direction: its play is ~2 POCKET_CLR_X / PAD_H rad, times the 73 mm
# lever at the tip, so the x clearance is kept tight (0.1 -> ~0.6 deg, ~0.8 mm at the tip; 0.3 would be ~2.4 mm).
FT_W, PAD_H = 17.8, 18.5        # Franka fingertip width / pad height: the LARGER of the two model values (finger.stl
                                # 17.8 x 18, franka_description xacro rubber-tip box 17.5 x 18.5). MEASURE with calipers.
POCKET_CLR_X = 0.1              # per side, across the pad width (sets the rotation play, see above)
POCKET_CLR_Z = 0.3              # per side, along the pad height
POCKET_D = 2.5                  # pocket depth per side = capture range
GRIP_WALL = 2.0                 # material around the chamfered rim
GRIP_T = 22.0                   # block thickness along the gripper axis -> hold width GRIP_T - 2 POCKET_D = 17 mm

# ---------------------------------------------------------------- stand parameters
CLR = 0.3                       # fit clearance (radial on the cone: the collar sits CLR / tan(cone) = 0.6 mm lower)
SEATS = 2                       # double stand: seat 0 = point tool, seat 1 = two-prong tool (same body, other dowels)
SEAT_SP = 64.0                  # seat spacing along x (ring 2 x 29 + 6 mm); fingers close along y, so they pass between
BASE = (70.0, 70.0, 5.0)        # per-seat footprint; the base grows by SEAT_SP per extra seat
BASE_HOLE_D, BASE_HOLE_OFF = 4.5, 28.0
RING_R, RING_H = 29.0, 8.0
POST_R, POST_AT = 5.0, 23.0     # outside the prongs (|x| <= PRONG_SP/2 + ROD_D/2) + clearance
TIP_CLEAR = 7.0                 # parked rod tip above the base plate

SEG = 96


def cyl(r0, h, r1=None, z0=0.0, x=0.0, y=0.0):
    m = Manifold.cylinder(h, r0, r0 if r1 is None else r1, SEG)
    return m.translate((x, y, z0))


def cube(x0, x1, y0, y1, z0, z1):
    return Manifold.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def derived():
    pw, ph = FT_W + 2 * POCKET_CLR_X, PAD_H + 2 * POCKET_CLR_Z      # pocket floor
    rim_w, rim_h = pw + 2 * POCKET_D, ph + 2 * POCKET_D              # pocket mouth (45 deg chamfer)
    grip_w, grip_h = rim_w + 2 * GRIP_WALL, rim_h + 2 * GRIP_WALL
    collar_z = ROD_L
    neck_z = collar_z + COLLAR_H
    grip_z0 = PAD_MID - grip_h / 2
    assert grip_z0 >= collar_z + ROD_IN, "bores must end below the grip block"
    assert neck_z + GRUB_Z + 1.25 < collar_z + ROD_IN, "grub screw must hit the dowel"
    assert KEY[0] < COLLAR_R0 - COLLAR_CHAMF, "key must be fused to the collar over its full height"
    return dict(pw=pw, ph=ph, rim_w=rim_w, rim_h=rim_h, grip_w=grip_w, grip_h=grip_h, collar_z=collar_z,
                neck_z=neck_z, grip_z0=grip_z0, grip_z1=grip_z0 + grip_h, pad_mid=PAD_MID,
                hold_width=GRIP_T - 2 * POCKET_D)


def pocket(s, d):
    """frustum cut on the s*y face: mouth rim_w x rim_h at the face, floor pw x ph at depth POCKET_D."""
    yf, yb = s * (GRIP_T / 2 + 0.01), s * (GRIP_T / 2 - POCKET_D)
    pts = []
    for (w, h, y) in ((d["rim_w"], d["rim_h"], yf), (d["pw"], d["ph"], yb),
                      (d["rim_w"], d["rim_h"], s * (GRIP_T / 2 + 2))):
        for sx in (-1, 1):
            for sz in (-1, 1):
                pts.append((sx * w / 2, y, PAD_MID + sz * h / 2))
    return Manifold.hull_points(pts)


def tool():
    """printed body (the steel dowel is bought: see dowel())."""
    d = derived()
    collar = cyl(COLLAR_R0, COLLAR_H, COLLAR_R1, z0=d["collar_z"])
    collar ^= cyl(COLLAR_R0 - COLLAR_CHAMF, COLLAR_H, COLLAR_R0 - COLLAR_CHAMF + COLLAR_H, z0=d["collar_z"])  # chamfer
    key = cube(KEY[0], KEY[1], -KEY[2], KEY[2], d["collar_z"], d["neck_z"])
    neck = cyl(NECK_R, d["grip_z0"] - d["neck_z"] + 0.5, z0=d["neck_z"] - 0.25)
    grip = cube(-d["grip_w"] / 2, d["grip_w"] / 2, -GRIP_T / 2, GRIP_T / 2, d["grip_z0"], d["grip_z1"])
    for s in (-1, 1):
        grip -= pocket(s, d)
    t = collar + key + neck + grip
    for x in BORES_X:
        t -= cyl(ROD_HOLE_D / 2, ROD_IN + 0.01, z0=d["collar_z"] - 0.01, x=x)              # dowel bore
        grub = Manifold.cylinder(NECK_R + 2, 1.25, 1.25, 24).rotate((-90, 0, 0))          # M3 tap hole d2.5, along +y
        t -= grub.translate((x, 0, d["neck_z"] + GRUB_Z))
    return t


BORES_X = (-PRONG_SP / 2, 0.0, PRONG_SP / 2)
CONFIGS = {"point": (0.0,), "two-prong": (-PRONG_SP / 2, PRONG_SP / 2)}


def dowels(config):
    """steel d6 dowels of a configuration, tips dome-ground (render + reference only)."""
    r = ROD_D / 2
    out = Manifold()
    for x in CONFIGS[config]:
        out += cyl(r, ROD_L + ROD_IN - r, z0=r, x=x) + Manifold.sphere(r, SEG).translate((x, 0, r))
    return out


def seat_x(i):
    return (i - (SEATS - 1) / 2) * SEAT_SP


def stand():
    d = derived()
    ring_top = TIP_CLEAR + BASE[2] + d["collar_z"] + RING_H     # collar bottom sits at ring_top - RING_H (+ cone sink)
    bx_ = BASE[0] + (SEATS - 1) * SEAT_SP
    base = cube(-bx_ / 2, bx_ / 2, -BASE[1] / 2, BASE[1] / 2, 0, BASE[2])
    for sx in (-1, 1):
        for sy in (-1, 1):
            base -= cyl(BASE_HOLE_D / 2, BASE[2] + 2, z0=-1, x=sx * (bx_ / 2 - (BASE[0] / 2 - BASE_HOLE_OFF)),
                        y=sy * BASE_HOLE_OFF)
    assert PRONG_SP / 2 + ROD_D / 2 + 1.5 < COLLAR_R0 + CLR, "collar must rest on the ring"
    assert SEAT_SP > 2 * RING_R + 2, "rings overlap"
    out = base
    for i in range(SEATS):
        x0 = seat_x(i)
        for a in (90.0, 210.0, 330.0):
            out += cyl(POST_R, ring_top - RING_H - BASE[2] + 1, z0=BASE[2] - 0.5,
                       x=x0 + POST_AT * np.cos(np.radians(a)), y=POST_AT * np.sin(np.radians(a)))
        ring = cyl(RING_R, RING_H, z0=ring_top - RING_H)
        ring -= cyl(COLLAR_R0 + CLR, RING_H + 0.01, COLLAR_R1 + CLR, z0=ring_top - RING_H)       # cone seat
        ring -= cyl(PRONG_SP / 2 + ROD_D / 2 + 1.5, RING_H + 2, z0=ring_top - RING_H - 1)        # prong passage
        # key slot open at the bottom: the key can never bottom out before the cone seats
        ring -= cube(KEY[0] - 1.0, RING_R + 1, -KEY[2] - CLR, KEY[2] + CLR, ring_top - RING_H - 1, ring_top + 1)
        out += ring.translate((x0, 0, 0))
    return out, ring_top


def to_trimesh(m):
    mesh = m.to_mesh()
    return trimesh.Trimesh(vertices=np.asarray(mesh.vert_properties)[:, :3], faces=np.asarray(mesh.tri_verts))


def render(out_png, tool_tm, dowel_tms, stand_tm, ring_top, finger_path):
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

    def tool_at(z, col, cfg="point"):
        return [moved(tool_tm, z, col), moved(dowel_tms[cfg], z, (0.72, 0.74, 0.78))]

    BLUE, ORANGE = (0.20, 0.55, 0.85), (0.93, 0.62, 0.20)
    lift = 3.0
    s1 = tool_at(lift, BLUE, "point") + fingers(d["hold_width"], d["pad_mid"] + lift)
    s1 += pin(-6, -12, np.pi / 2) + pin(35, 25, 0.4) + pin(-40, 30, 2.3)
    s2 = tool_at(lift, BLUE, "two-prong") + fingers(d["hold_width"], d["pad_mid"] + lift)
    s2 += pin(0, -12, 0.0) + pin(35, 28, 0.4) + pin(-40, 30, 2.3)
    seat = ring_top - RING_H - d["collar_z"]
    def shifted(items, x):
        out = []
        for m, c in items:
            m = m.copy(); m.apply_translation([x, 0, 0]); out.append((m, c))
        return out
    s3 = [(stand_tm, ORANGE)] + shifted(tool_at(seat, BLUE, "point"), seat_x(0))
    s3 += shifted(tool_at(seat, BLUE, "two-prong") + fingers(40.0, d["pad_mid"] + seat + 20), seat_x(SEATS - 1))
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
    draw(fig.add_subplot(1, 4, 1, projection="3d"), s4, -28, -60, ((-25, 25), (-25, 25), (35, 95)),
         "Printed body from below: 3 bores (centre + 2 at +-%.0f mm)" % (PRONG_SP / 2), table=False)
    draw(fig.add_subplot(1, 4, 2, projection="3d"), s1, 22, -60, ((-55, 55), (-55, 55), (0, 140)),
         "POINT: centre dowel (r 3), any direction")
    draw(fig.add_subplot(1, 4, 3, projection="3d"), s2, 22, -60, ((-55, 55), (-55, 55), (0, 140)),
         "TWO-PRONG: side dowels, prong on head + prong on shank")
    draw(fig.add_subplot(1, 4, 4, projection="3d"), s3, 18, -60, ((-80, 80), (-50, 50), (0, 160)),
         "Double stand: point tool | two-prong tool (gripper picking it)", table=False)
    fig.suptitle(f"Three-bore pusher: steel d{ROD_D:.0f} dowels, {ROD_L:.0f} mm exposed; point OR two-prong ({PRONG_SP:.0f} mm) "
                 f"from one print; tip {d['pad_mid']:.0f} mm below the pad centre, hold width {d['hold_width']:.1f} mm",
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
          f"tool height {d['grip_z1']:.1f} mm, pocket floor {d['pw']:.1f} x {d['ph']:.1f} mm")
    render(os.path.join(a.out, "push_tool_render.png"), to_trimesh(t), {c: to_trimesh(dowels(c)) for c in CONFIGS}, to_trimesh(s), ring_top, a.finger)


if __name__ == "__main__":
    main()
