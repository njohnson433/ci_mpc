"""Object set of the push benchmark S1 (2026-12-08): paper Sec. VII "Objects" (pins, nuts, wooden cube, cardboard box,
Push Anything objects; ~5 g .. 1 kg; half for training, half held out).

Every entry has
  (a) the SIMULATED body: the planner primitives (pin, cube, box) or convex collision pieces on disk (nut, Push Anything
      objects: assets/object_set/<name>/collision_*.obj, built by scripts/objset/build_object_set.py),
  (b) the PLANNER model: box / cylinder parts (objects.Part) with the TRUE mass,
  (c) an STL mesh on disk (assets/object_set/<name>/<name>.stl; input of the learned policy),
  (d) a train / held-out label.
Object kinds are "os_<name>" (objects.make_object; no ':' so they also work in PUSH_CLUTTER "kind:x,y,yaw:mass").

Frames: object origin at mid height (objects.ObjectSpec convention). Push Anything meshes: origin xy = the mesh's volume
centroid, x = the major principal axis of the footprint (transform in meta.json).

Sources (mass / size). "assumed" = no measurement or citation; change it here when the object is weighed / measured.
  pin       CAD docs/assembly_8fd9acc_bolts.step, 2.88 cm^3 x steel 7.85 g/cm^3 = 22.6 g (user, 2026-11-17); planner
            parts = objects.make_object("pin") (unchanged); STL = those two boxes (the CAD is not converted).
  nut_m8    ISO 4032 M8 nominal: across flats s 13 mm, height m 6.8 mm, bore at the M8x1.25 minor diameter 6.647 mm;
            mass COMPUTED from those dimensions x steel 7.85 g/cm^3 = 5.96 g (no nut weighed). Planner: cylinder of the
            hexagon's equal-area radius 6.83 mm (true flats 6.5 / corners 7.22 mm); sim: 6 convex trapezoid prisms
            (12 convex 30-deg sectors, bore as a 12-gon: 0.770 cm^3 vs 0.759 nominal; the body mass is set to 5.96 g).
  cube_wood 50 g from the paper (Sec. VII, "wooden cubes (50 g)"); edge 40 mm ASSUMED (50 g -> 0.78 g/cm^3, beech-like).
  box_card  10 x 10 x 6 cm = the existing combo_box geometry (objects "box"); 1.0 kg ASSUMED (a cardboard box with
            content: the paper's 1 kg end of the range).
  pa_*      Push Anything released files, DAIRLab/dairlib examples/sampling_c3/urdf (local clone ~/ext/dairlib_pa,
            commit 9d988c835d6e, 2026-06-18): mesh <obj>.obj, 10 convex pieces <obj>_convex_*.obj, simulated mass 0.05 kg
            (<obj>.sdf; every object; their controller models 1 kg, <obj>_controller.sdf), mu 0.3. Planner primitives =
            axis-aligned boxes fitted to the top-down footprint (hole filled) by IoU (meta.json "iou"):
            pa_T (push_t_white) 0.998, pa_book 0.987, pa_eraser 0.944, pa_H (H_shape_texture) 0.895, pa_tape 0.856.
Friction (sim truth = planner value): table 0.46 for every object (the sim's single table material, as in all pin runs;
  NOT object-specific); pusher (steel screwdriver rod) 0.2 on steel (pin, nut: textbook steel-steel, as the pin runs), 0.3
  on everything else (= Push Anything's released mu; assumed for our rod).
Push height z_push (task geometry, one rule, user 2026-12-11): max(H / 2, rod radius 3.1 mm + 2 mm) for every object
  (middle of the side face, about the centre of mass; the floor keeps the rod tip >= 2 mm off the table, nut 5.1 mm).
  Exception: the pin keeps its explicit 8 mm (PIN config, unchanged while the pin pass runs; the rule would give 5.1 mm).
Yaw symmetry: of the nominal shape (pin / T / tape none, H / book / eraser pi, cube / box pi/2, nut pi/3); used by the
  planner goal (cp.yaw_symmetry) and by the 0.1 rad score.
Grasp (declutter): top-down parallel grasp across the part nearest the centre of mass (stable lift; slide <= 1 cm),
  if narrower than the Franka hand's 80 mm opening minus 2 x 6 mm pre-grasp gap (declutter.Gripper); tape: none (its parts approximate one ring outline); objects without a grasp
  (box_card, pa_book, pa_tape) count as "free" when every
  other object is at least finger thickness + gap + margin away (declutter generic shape).
Split (proposal, one place to change): train = pin, nut_m8, cube_wood, box_card, pa_T (5.96 g .. 1 kg; the tuned pin
  is train by construction); held-out = pa_book, pa_tape, pa_eraser, pa_H (all 50 g: held-out tests SHAPE, not mass).
"""
from __future__ import annotations

import json
import math
import os

from .objects import ObjectSpec, Part

ASSETS = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "assets", "object_set"))
ROD_RADIUS = 0.0031
STEEL_MU_EE, OTHER_MU_EE, TABLE_MU = 0.2, 0.3, 0.46


def _box(cx, cy, hx, hy, hz):
    return Part("box", (hx, hy, hz), (cx, cy, 0.0))


_HZ = {"pa_T": 0.020, "pa_book": 0.041055 / 2, "pa_tape": 0.078637 / 2, "pa_eraser": 0.087965 / 2,
       "pa_H": 0.047356 / 2}
_NUT_R_EQ = math.sqrt(math.sqrt(3) / 2 * 0.013 ** 2 / math.pi)       # equal-area radius of the 13 mm hexagon

OBJECTS = {
    "pin": dict(kind="pin", mass=0.0226, shape="square-head pin (2 boxes)", split="train", mu_ee=STEEL_MU_EE,
                sym=0.0, z_push=0.008, sim="primitives", mass_src="CAD volume x steel density",
                size_src="CAD (docs/assembly_8fd9acc_bolts.step)"),
    "nut_m8": dict(parts=[Part("cylinder", (_NUT_R_EQ, 0.0034))], mass=0.00596, shape="hex nut M8 (hexagonal ring)",
                   split="train", mu_ee=STEEL_MU_EE, sym=math.pi / 3, sim="mesh",
                   mass_src="computed: ISO 4032 nominal dims x steel 7.85 g/cm^3", size_src="ISO 4032 M8 nominal"),
    "cube_wood": dict(parts=[_box(0, 0, 0.020, 0.020, 0.020)], mass=0.050, shape="cube 40 mm", split="train",
                      mu_ee=OTHER_MU_EE, sym=math.pi / 2, sim="primitives", mass_src="paper Sec. VII (50 g)",
                      size_src="ASSUMED 40 mm edge"),
    "box_card": dict(parts=[_box(0, 0, 0.050, 0.050, 0.030)], mass=1.0, shape="box 10 x 10 x 6 cm", split="train",
                     mu_ee=OTHER_MU_EE, sym=math.pi / 2, sim="primitives", mass_src="ASSUMED 1.0 kg (filled box)",
                     size_src="existing combo_box geometry (objects 'box')"),
    # Push Anything objects: boxes fitted to the released meshes (mm, object frame of meta.json), true (released) mass
    # pa_T (user 2026-12-11): the ORIGINAL Push Anything Push-T (dairlib push_t.sdf: two 160 x 40 x 40 mm boxes, stem at
    # the origin, bar at -100 mm) for the planner AND the sim (primitives). The released push_t_white convex pieces were
    # V-HACD hulls each shrunk x0.7 about its centroid (obj_to_drake_sdf.py): 52 % of the T, 3/10 pieces on the table,
    # no collider on the last 15 mm of the stem; kept in assets/object_set/pa_T/released_pieces/ (not simulated).
    # Frame: origin = the volume centroid (midway between the box centres), as before.
    "pa_T": dict(parts=[_box(0.0500, 0.0, 0.0800, 0.0200, _HZ["pa_T"]), _box(-0.0500, 0.0, 0.0200, 0.0800, _HZ["pa_T"])],
                 mass=0.05, shape="T (Push-T)", split="train", mu_ee=OTHER_MU_EE, sym=0.0, sim="primitives",
                 src="push_t_white", mass_src="Push Anything release (sim mass)", size_src="Push Anything mesh"),
    "pa_book": dict(parts=[_box(0.0001, 0.0001, 0.0940, 0.0690, _HZ["pa_book"])], mass=0.05, shape="book (flat slab)",
                    split="held-out", mu_ee=OTHER_MU_EE, sym=math.pi, sim="mesh", src="book",
                    mass_src="Push Anything release (sim mass)", size_src="Push Anything mesh"),
    "pa_tape": dict(parts=[_box(-0.0369, 0.0016, 0.0486, 0.0132, _HZ["pa_tape"]),
                           _box(0.0086, -0.0002, 0.0462, 0.0526, _HZ["pa_tape"]),
                           _box(-0.0088, 0.0023, 0.0741, 0.0235, _HZ["pa_tape"])],
                    mass=0.05, shape="tape roll (ring)", split="held-out", mu_ee=OTHER_MU_EE, sym=0.0, sim="mesh",
                    grasp="none",       # the 3 parts approximate one ring outline: no physical bar to grasp across
                    src="tape", mass_src="Push Anything release (sim mass)", size_src="Push Anything mesh"),
    "pa_eraser": dict(parts=[_box(0.0004, -0.0003, 0.1258, 0.0293, _HZ["pa_eraser"])], mass=0.05,
                      shape="eraser (long bar, standing)", split="held-out", mu_ee=OTHER_MU_EE, sym=math.pi, sim="mesh",
                      src="eraser", mass_src="Push Anything release (sim mass)", size_src="Push Anything mesh"),
    "pa_H": dict(parts=[_box(-0.0478, 0.0002, 0.0117, 0.0764, _HZ["pa_H"]), _box(0.0473, 0.0002, 0.0117, 0.0764, _HZ["pa_H"]),
                        _box(-0.0002, 0.0004, 0.0475, 0.0121, _HZ["pa_H"])],
                 mass=0.05, shape="letter H", split="held-out", mu_ee=OTHER_MU_EE, sym=math.pi, sim="mesh",
                 src="H_shape_texture", mass_src="Push Anything release (sim mass)", size_src="Push Anything mesh"),
    # --- added 2026-12-09 (user's picks). parts = build_object_set.py --fit (IoU on the filled footprint);
    # frame = "pca" / "obb" (build_object_set.canon_frame), whichever gave the better box fit
    "pa_F": dict(parts=[_box(-0.0509, 0.0178, 0.0137, 0.0420, 0.02677), _box(0.0152, -0.0182, 0.0774, 0.0129, 0.02677), _box(0.0170, 0.0120, 0.0126, 0.0437, 0.02677)], mass=0.05, shape="letter F", split="held-out", mu_ee=OTHER_MU_EE,
                 sym=0.0, sim="mesh", src="F_shape_texture", frame="obb", mass_src="Push Anything release (sim mass)", size_src="Push Anything mesh"),
    "pa_N": dict(parts=[_box(-0.0338, -0.0356, 0.0244, 0.0256, 0.02452), _box(0.0014, 0.0499, 0.0767, 0.0120, 0.02452), _box(0.0012, 0.0005, 0.0205, 0.0104, 0.02452), _box(0.0371, 0.0357, 0.0233, 0.0242, 0.02452), _box(0.0003, -0.0502, 0.0771, 0.0112, 0.02452)], mass=0.05, shape="letter N", split="held-out", mu_ee=OTHER_MU_EE,
                 sym=math.pi, sim="mesh", src="N_shape_video", frame="obb", mass_src="Push Anything release (sim mass)", size_src="Push Anything mesh"),
    "pa_plus": dict(parts=[_box(-0.0005, -0.0082, 0.0123, 0.0698, 0.02930), _box(-0.0038, 0.0270, 0.0117, 0.0502, 0.02930), _box(-0.0021, -0.0032, 0.0775, 0.0122, 0.02930), _box(0.0139, 0.0031, 0.0619, 0.0103, 0.02930)], mass=0.05, shape="plus / X", split="held-out", mu_ee=OTHER_MU_EE,
                    sym=math.pi / 2, sim="mesh", src="plus_video", frame="pca", mass_src="Push Anything release (sim mass)", size_src="Push Anything mesh"),
    "pa_Y": dict(parts=[_box(-0.0088, 0.0002, 0.0119, 0.0365, 0.02500), _box(-0.0419, 0.0386, 0.0199, 0.0154, 0.02500), _box(-0.0418, -0.0397, 0.0197, 0.0166, 0.02500), _box(0.0532, 0.0001, 0.0401, 0.0124, 0.02500), _box(0.0005, 0.0009, 0.0224, 0.0237, 0.02500)], mass=0.05, shape="letter Y", split="held-out", mu_ee=OTHER_MU_EE,
                 sym=0.0, sim="mesh", src="Y_shape_video", frame="obb", mass_src="Push Anything release (sim mass)", size_src="Push Anything mesh"),
    "ycb_marker": dict(parts=[_box(-0.0018, 0.0001, 0.0600, 0.0087, 0.00945)], mass=0.0158, shape="large marker (lying cylinder)", split="train",
                       mu_ee=OTHER_MU_EE, sym=math.pi, sim="mesh", ycb="040_large_marker", frame="pca", mass_src="YCB object table (VERIFY)", size_src="YCB google_16k scan"),
    "ycb_banana": dict(parts=[_box(0.0723, -0.0155, 0.0162, 0.0139, 0.01837), _box(0.0009, 0.0005, 0.0729, 0.0131, 0.01837), _box(-0.0714, -0.0150, 0.0240, 0.0132, 0.01837), _box(0.0060, 0.0106, 0.0335, 0.0163, 0.01837), _box(0.0034, 0.0064, 0.0568, 0.0144, 0.01837)], mass=0.066, shape="banana", split="held-out", mu_ee=OTHER_MU_EE,
                       sym=0.0, sim="mesh", ycb="011_banana", frame="pca", mass_src="YCB object table (VERIFY)", size_src="YCB google_16k scan"),
    # wrench (user 2026-12-11): ONE model for planner and physics, as for the T. 22 axis-aligned boxes fitted to the
    # mesh's filled footprint (scripts/objset/fit_strip_boxes.py: strips + prune, IoU 0.9505 >= 0.95), full mesh height
    # 14.66 mm; the same boxes are the sim collider (CoACD pieces moved to ycb_wrench/coacd_pieces/). Mass properties
    # EXPLICIT from the mesh at uniform density (trimesh, 19.82 cm3 -> 252 g): COM at the frame origin (the mesh volume
    # centroid), inertia about it; both sims author them and the planner uses them (not the boxes' volumes).
    # Grasp: -30 mm on the handle (grasp_areas.yaml label, user decision 12-11), also for the declutter rule.
    "ycb_wrench": dict(parts=[_box(-0.14448, -0.00096, 0.00150, 0.00650, 0.00733), _box(-0.10273, -0.00021, 0.04025, 0.01075, 0.00733), _box(-0.03648, 0.00029, 0.02600, 0.00875, 0.00733), _box(-0.00798, 0.00154, 0.00300, 0.01050, 0.00733), _box(-0.00248, 0.00204, 0.00250, 0.01300, 0.00733), _box(0.00177, 0.00229, 0.00225, 0.01525, 0.00733), _box(0.00552, 0.00279, 0.00250, 0.01725, 0.00733), _box(0.00802, 0.00779, 0.00250, 0.02475, 0.00733), _box(0.01327, 0.00479, 0.00275, 0.02525, 0.00733), _box(0.02027, 0.00329, 0.00475, 0.02675, 0.00733), _box(0.02327, -0.00796, 0.00275, 0.01750, 0.00733), _box(0.02577, -0.01046, 0.00225, 0.01650, 0.00733), _box(0.02827, -0.01296, 0.00175, 0.01450, 0.00733), _box(0.02602, 0.02304, 0.00550, 0.00750, 0.00733), _box(0.03177, -0.01646, 0.00325, 0.01150, 0.00733), _box(0.03252, 0.02354, 0.00300, 0.00600, 0.00733), _box(0.03727, -0.01771, 0.00375, 0.00975, 0.00733), _box(0.03877, 0.02379, 0.00525, 0.00375, 0.00733), _box(0.04302, -0.01446, 0.00300, 0.01000, 0.00733), _box(0.04752, -0.01171, 0.00250, 0.00875, 0.00733), _box(0.05052, -0.00896, 0.00350, 0.00700, 0.00733), _box(0.05352, -0.00546, 0.00250, 0.00500, 0.00733)],
                       mass=0.252, shape="adjustable wrench", split="train", mu_ee=STEEL_MU_EE,
                       sym=0.0, sim="primitives", ycb="042_adjustable_wrench", frame="pca", mass_src="YCB object table (VERIFY)", size_src="YCB google_16k scan",
                       com=(-2.422e-10, 5.182e-11, -9.522e-05),
                       inertia=((5.4538e-05, 1.0191e-05, -1.0363e-05), (1.0191e-05, 5.4425e-04, 1.8304e-06), (-1.0363e-05, 1.8304e-06, 5.9577e-04)),
                       mass_props_src="mesh at uniform density (trimesh), user 2026-12-11", grasp_xy=(-0.030, 0.0)),
    "ycb_hammer": dict(parts=[_box(0.0520, 0.0074, 0.0575, 0.0071, 0.01643), _box(0.0192, -0.0029, 0.1652, 0.0138, 0.01643), _box(0.1020, 0.0029, 0.0804, 0.0149, 0.01643), _box(-0.0957, -0.0058, 0.0376, 0.0125, 0.01643), _box(-0.1319, 0.0073, 0.0129, 0.0504, 0.01643)], mass=0.665, shape="hammer", split="held-out", mu_ee=OTHER_MU_EE,
                       sym=0.0, sim="mesh", ycb="048_hammer", frame="pca", mass_src="YCB object table (VERIFY)", size_src="YCB google_16k scan"),
    "ycb_mustard": dict(parts=[_box(0.0010, 0.0004, 0.0241, 0.0280, 0.09565), _box(-0.0002, 0.0000, 0.0463, 0.0179, 0.09565), _box(-0.0009, 0.0004, 0.0355, 0.0238, 0.09565)], mass=0.603, shape="mustard bottle (standing)", split="train", mu_ee=OTHER_MU_EE,
                        sym=math.pi, sim="mesh", ycb="006_mustard_bottle", frame="obb", mass_src="YCB object table (VERIFY)", size_src="YCB google_16k scan"),
}
RETIRED = ("box_card", "pa_book", "pa_tape", "pa_eraser")    # 2026-12-09 (user): no physical grasp / disliked; kept for old logs
NAMES = [n for n in OBJECTS if n not in RETIRED]


def name_of(kind: str) -> str:
    return kind[3:] if kind.startswith("os_") else kind


def spec(name: str, mass: float | None = None) -> ObjectSpec:
    """planner ObjectSpec of object `name` (mass default = its true mass)."""
    from .objects import make_object
    o = OBJECTS[name]
    m = o["mass"] if mass is None else mass
    if "kind" in o:
        return make_object(o["kind"], m)
    I = None if o.get("inertia") is None else tuple(tuple(v * m / o["mass"] for v in r) for r in o["inertia"])
    return ObjectSpec("os_" + name, list(o["parts"]), mass=m, mu_ground=TABLE_MU, mu_ee=o["mu_ee"], com=o.get("com"), inertia=I)


def mass_properties(name: str, mass: float | None = None):
    """explicit mass properties for the SIM (None: PhysX derives them from the colliders at uniform density):
    dict(com (3,), principal_moments (3,), principal_axes_wxyz (4,), inertia 3x3) at `mass` (default the true mass).
    Inertia scales linearly with the mass (same shape, uniform density)."""
    import numpy as np
    o = OBJECTS.get(name, {})
    if o.get("inertia") is None:
        return None
    m = o["mass"] if mass is None else mass
    I = np.array(o["inertia"], float) * m / o["mass"]
    w, V = np.linalg.eigh(I)
    if np.linalg.det(V) < 0:
        V[:, 2] *= -1
    from scipy.spatial.transform import Rotation
    x, y, z, qw = Rotation.from_matrix(V).as_quat()
    return dict(com=tuple(float(v) for v in o.get("com", (0.0, 0.0, 0.0))), principal_moments=tuple(float(v) for v in w),
                principal_axes_wxyz=(float(qw), float(x), float(y), float(z)), inertia=I.tolist())


def height(name: str) -> float:
    return 2 * spec(name).half_height


def z_push(name: str) -> float:
    o = OBJECTS[name]
    return o["z_push"] if "z_push" in o else max(height(name) / 2, ROD_RADIUS + 0.002)


def asset_dir(name: str) -> str:
    return os.path.join(ASSETS, name)


def stl_path(name: str) -> str:
    return os.path.join(asset_dir(name), f"{name}.stl")


def collision_meshes(name: str):
    """[(V (n, 3), F (m, 3))] convex collision pieces in the object frame, or None (sim uses the planner primitives)."""
    if OBJECTS[name]["sim"] != "mesh":
        return None
    d = asset_dir(name)
    files = sorted(f for f in os.listdir(d) if f.startswith("collision_") and f.endswith(".obj"))
    if not files:
        raise FileNotFoundError(f"{d}: no collision_*.obj (run scripts/objset/build_object_set.py)")
    return [read_obj(os.path.join(d, f)) for f in files]


_OFFSETS = None


def collider_offsets(name: str | None = None):
    """explicit PhysX contact / rest offsets (config/physx_collider_offsets.json, read back from the single-env scene
    2026-12-10; both sims author them): name -> (contact [per piece / part], rest [...]); name None -> the whole dict
    (keys objects / table / pusher_rod). Objects missing from the file -> None (PhysX auto)."""
    global _OFFSETS
    if _OFFSETS is None:
        _OFFSETS = json.load(open(os.path.join(os.path.dirname(os.path.dirname(ASSETS)), "config", "physx_collider_offsets.json")))
    if name is None:
        return _OFFSETS
    o = _OFFSETS["objects"].get(name)
    return None if o is None else (list(o["contact_offset"]), list(o["rest_offset"]))


def spawn_z(name: str) -> float:
    """height of the object origin above the table surface when the object rests on it: the SIMULATED collider's
    bottom on the table (mesh objects: -min z of the convex pieces; primitive objects: the planner half height, which is
    their collider). Both sims spawn and reset bodies at table_top + spawn_z (user 2026-12-10: the planner half height
    put the wrench 0.96 mm into the table and the PA T 2.25 mm above it). The planner model is not changed by this."""
    if name in OBJECTS:
        M = collision_meshes(name)
        if M is not None:
            return float(-min(V[:, 2].min() for V, _ in M))
    return float(spec(name).half_height)


def read_obj(path):
    import numpy as np
    V, F = [], []
    for line in open(path):
        if line.startswith("v "):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            idx = [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
            F += [[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)]
    return np.array(V, float), np.array(F, int)


def meta(name: str) -> dict:
    p = os.path.join(asset_dir(name), "meta.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def grasp_parts(name: str, max_open=0.080, gap=0.006, com_slide=0.010):
    """body-frame grasp [(cx, cy, axis_yaw, half_width, slide)] for the declutter "graspable" test: across the part
    whose centre is nearest the centre of mass (a stable top-down lift), if it is narrower than max_open - 2 gap; closing
    along the part's short side (axis_yaw = finger travel direction), the grasp centre may slide +-min(com_slide, half
    the long side minus the 8.8 mm pad half width). Empty: no grasp (object counts as free when isolated).
    2026-12-08: first version allowed every narrow part with full slide -> T / H started all-graspable in 17 / 18 of 20
    declutter layouts (a free spot on some bar always remained), so the task was empty. Pin: the head (declutter.py rule)."""
    if name == "pin":
        return [(0.006, 0.0, math.pi / 2, 0.005, 0.004)]
    if OBJECTS[name].get("grasp") == "none":
        return []
    if "grasp_xy" in OBJECTS[name]:            # explicit grasp point (wrench, user 12-11): across the part containing it
        gx, gy = OBJECTS[name]["grasp_xy"]
        for p in spec(name).parts:
            if p.kind == "box" and abs(gx - p.pos[0]) <= p.size[0] and abs(gy - p.pos[1]) <= p.size[1]:
                hx, hy = p.size[0], p.size[1]
                if hy <= hx:   # closing across y; the centre may slide along x while both pads stay on the part
                    hw, ax, room = hy, math.pi / 2, hx - abs(gx - p.pos[0])
                else:
                    hw, ax, room = hx, 0.0, hy - abs(gy - p.pos[1])
                g = (gx, gy, ax, hw, min(com_slide, max(0.0, room - 0.0088)))
                return [g] if 2 * (g[3] + gap) <= max_open else []
        raise ValueError(f"{name}: grasp_xy {gx, gy} is on no box part")
    from .lcs import ObjectGeometry
    com = ObjectGeometry(spec(name), 3).com
    best = None
    for p in spec(name).parts:
        if p.kind == "cylinder":
            hw, hl, ax = p.size[0], p.size[0], math.pi / 2
        else:
            hx, hy = p.size[0], p.size[1]
            hw, hl, ax = (hy, hx, math.pi / 2) if hy <= hx else (hx, hy, 0.0)
        d = math.hypot(p.pos[0] - com[0], p.pos[1] - com[1])
        if best is None or d < best[0]:
            best = (d, (p.pos[0], p.pos[1], ax, hw, min(com_slide, max(0.0, hl - 0.0088))))
    g = best[1]
    return [g] if 2 * (g[3] + gap) <= max_open else []


def footprint_rects(name: str):
    """body-frame footprint as rectangles [(cx, cy, hx, hy)]: box parts as they are, a cylinder as its bounding square
    (declutter clearance checks; conservative by <= r (1 - pi / 4) in area)."""
    out = []
    for p in spec(name).parts:
        if p.kind == "cylinder":
            out.append((p.pos[0], p.pos[1], p.size[0], p.size[0]))
        else:
            out.append((p.pos[0], p.pos[1], p.size[0], p.size[1]))
    return out


def table_row(name: str) -> dict:
    o = OBJECTS[name]
    return dict(object=name, mass_g=round(o["mass"] * 1e3, 2), shape=o["shape"], split=o["split"],
                height_mm=round(height(name) * 1e3, 1), z_push_mm=round(z_push(name) * 1e3, 1), mu_ee=o["mu_ee"],
                sym_deg=round(math.degrees(o["sym"]), 1), sim=o["sim"], mass_src=o["mass_src"], size_src=o["size_src"],
                n_grasps=len(grasp_parts(name)))
