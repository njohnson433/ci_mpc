"""MuJoCo assembly task scenes (mjSpec): exact peg / hole from the IndustReal / Factory catalog, and the Factory
M16 nut / bolt (mujoco_warp `benchmarks/franka_threading`, mjfit thread geometry).

    spec = peg_hole_scene("industreal_round_8mm")    # hole fixed on the table at the origin, free peg above it
    m = spec.compile()

The peg can be driven by a mocap "hand" through a soft weld (`hand=True`), a stand-in for the compliant FR3 grasp
used in the smoke tests; for the robot, attach the peg to the FR3 hand instead (scene.py-style).
"""
from __future__ import annotations

import os

import mujoco
import numpy as np

from . import geometry as G
from .catalog import PEG_HOLES, PegHole

HERE = os.path.dirname(os.path.abspath(__file__))
THREADING_XML = os.path.join(HERE, "assets", "franka_threading", "scene.xml")

# contact parameters: hard, exact contacts (no margin so the clearance is the drawn one)
SOLREF = (0.002, 1.0)              # timeconst = 2 * dt (dt 1 ms)
SOLIMP = (0.99, 0.999, 0.0005, 0.5, 2.0)
DT = 0.001


def _base_spec(dt: float = DT) -> mujoco.MjSpec:
    s = mujoco.MjSpec()
    s.option.timestep = dt
    s.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    s.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    s.option.impratio = 10
    s.option.iterations = 100
    s.compiler.degree = False
    s.worldbody.add_light(pos=[0, 0, 1.0], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8])
    g = s.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0.5, 0.5, 0.01],
                             rgba=[0.8, 0.8, 0.75, 1])
    _contact(g, 0.5)
    return s


def _contact(g, friction):
    g.margin = 0.0
    g.solref = SOLREF
    g.solimp = SOLIMP
    g.friction = [friction, 0.005, 0.0001]
    g.condim = 4


def hole_outline(t: PegHole, max_err: float = 5e-6) -> np.ndarray:
    if t.shape == "round":
        return G.circle(t.hole[0] / 2, max_err)
    return G.rect(*t.hole)


def add_hole(spec: mujoco.MjSpec, t: PegHole, pos=(0.0, 0.0, 0.0), half: float = 0.02, max_err: float = 5e-6):
    """Fixed hole part: convex wedges around the bore + floor slab for a blind hole. Bore top at z = plate_height."""
    body = spec.worldbody.add_body(name="hole", pos=list(pos))
    z_floor = t.plate_height - t.bore_depth
    for i, w in enumerate(G.plate_wedges(hole_outline(t, max_err), half)):
        mname = f"hole_w{i}"
        spec.add_mesh(name=mname, uservert=G.prism_vertices(w, z_floor, t.plate_height).ravel().tolist())
        g = body.add_geom(name=mname, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mname, rgba=[0.55, 0.55, 0.6, 1])
        _contact(g, t.friction)
    if z_floor > 0:
        g = body.add_geom(name="hole_floor", type=mujoco.mjtGeom.mjGEOM_BOX, size=[half, half, z_floor / 2],
                          pos=[0, 0, z_floor / 2], rgba=[0.5, 0.5, 0.55, 1])
        _contact(g, t.friction)
    body.add_site(name="hole_top", pos=[0, 0, t.plate_height])
    body.add_site(name="hole_bottom", pos=[0, 0, z_floor])
    return body


def add_peg(spec: mujoco.MjSpec, t: PegHole, pos, quat=(1, 0, 0, 0), density: float = 8000.0, parent=None):
    """Free peg (body frame at the peg tip, peg along +z). Native cylinder / box: exact."""
    parent = parent or spec.worldbody
    body = parent.add_body(name="peg", pos=list(pos), quat=list(quat))
    if parent is spec.worldbody:
        body.add_freejoint(name="peg_free")
    L = t.peg_length
    if t.shape == "round":
        g = body.add_geom(name="peg", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[t.peg[0] / 2, L / 2, 0],
                          pos=[0, 0, L / 2], density=density, rgba=[0.85, 0.45, 0.15, 1])
    else:
        g = body.add_geom(name="peg", type=mujoco.mjtGeom.mjGEOM_BOX, size=[t.peg[0] / 2, t.peg[1] / 2, L / 2],
                          pos=[0, 0, L / 2], density=density, rgba=[0.85, 0.45, 0.15, 1])
    _contact(g, t.friction)
    body.add_site(name="peg_tip", pos=[0, 0, 0])
    return body


def add_mocap_hand(spec: mujoco.MjSpec, pos, grasp_from_tip: float, solref=(0.02, 1.0)):
    """Mocap body welded (softly) to the peg at `grasp_from_tip` above its tip: a compliant-grasp stand-in."""
    hand = spec.worldbody.add_body(name="hand", pos=[pos[0], pos[1], pos[2] + grasp_from_tip], mocap=True)
    hand.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.004, 0, 0], contype=0, conaffinity=0,
                  rgba=[0.2, 0.6, 0.9, 0.5])
    eq = spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name1="hand", name2="peg",
                           objtype=mujoco.mjtObj.mjOBJ_BODY)
    eq.data[0:3] = [0, 0, 0]                  # anchor (spec default is (0, 1, 0): pulls the peg 1 m sideways)
    eq.data[3:6] = [0, 0, -grasp_from_tip]   # relpose: peg frame in the hand frame
    eq.data[6:10] = [1, 0, 0, 0]
    eq.data[10] = 1.0                         # torquescale
    eq.solref = solref
    return hand


def peg_hole_scene(name: str, peg_pos=(0.0, 0.0, 0.035), hand: bool = True, grasp_from_tip: float = 0.04,
                   max_err: float = 5e-6) -> mujoco.MjSpec:
    t = PEG_HOLES[name]
    s = _base_spec()
    s.modelname = name
    add_hole(s, t, max_err=max_err)
    add_peg(s, t, peg_pos)
    if hand:
        add_mocap_hand(s, peg_pos, grasp_from_tip)
    return s


def nut_bolt_scene(hand: bool = True) -> mujoco.MjSpec:
    """Factory M16x2 nut on a fixed bolt (mjfit convex threads, 0.1 mm clearance) without the Panda.

    Needs `fetch_assets.sh`. Bolt fixed (welded to the world in the source scene as a body without joints),
    nut free. Positions as in the source keyframe 'engaged'.
    """
    if not os.path.exists(THREADING_XML):
        raise FileNotFoundError(f"{THREADING_XML} missing: run mujoco_assembly/fetch_assets.sh")
    src = mujoco.MjSpec.from_file(THREADING_XML)
    s = _base_spec()
    s.modelname = "factory_nut_bolt_m16"
    # copy the mjfit default class and the nut / bolt meshes via attach of a frame
    frame = s.worldbody.add_frame()
    for b in list(src.worldbody.bodies):
        if b.name not in ("bolt", "nut"):
            src.delete(b)
    for a in list(src.actuators):
        src.delete(a)
    for e in list(src.equalities):
        src.delete(e)
    for k in list(src.keys):
        src.delete(k)
    for t in list(src.textures):
        src.delete(t)
    for mtl in list(src.materials):
        if mtl.textures and any(mtl.textures):
            src.delete(mtl)
    keep = {g.meshname for g in src.geoms if g.meshname}
    for me in list(src.meshes):
        if me.name not in keep:
            src.delete(me)
    for g in list(src.worldbody.geoms):
        src.delete(g)
    for l in list(src.worldbody.lights):
        src.delete(l)
    src.option.iterations = s.option.iterations
    frame.attach_body(src.body("bolt"), "nb_", "")    # bodies: nb_bolt, nb_nut
    frame.attach_body(src.body("nut"), "nb_", "")
    return s
