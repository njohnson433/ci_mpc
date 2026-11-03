"""MuJoCo scene: FR3 (Menagerie) in torque mode + spherical pusher end effector + table + one pushable object.

Push Anything (Bui et al. 2026) setup: a Franka with a spherical end effector pushes objects on a table. The table
surface is the plane z = 0 (the robot base also stands at z = 0), as in their workspace limits.

Objects are unions of primitive geoms (box / cylinder) so the planner (lcs.py) and the sampler (sampling.py) can
reuse the same geometry description without a mesh pipeline.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FR3_XML = os.path.join(HERE, "assets", "franka_fr3", "fr3.xml")

# FR3 torque limits [Nm] (Menagerie forcerange / datasheet)
TAU_MAX = np.array([87, 87, 87, 87, 12, 12, 12], dtype=float)
JOINTS = [f"fr3_joint{i}" for i in range(1, 8)]


@dataclass
class Part:
    kind: str                      # "box" (size = half extents) | "cylinder" (size = [radius, half height])
    size: tuple
    pos: tuple = (0.0, 0.0, 0.0)   # in the object frame; the object frame origin is at the bottom-face level + h/2


@dataclass
class ObjectSpec:
    name: str
    parts: list
    mass: float = 0.4              # [kg]
    mu_ground: float = 0.35        # object-table friction (sim truth)
    mu_ee: float = 0.5             # object-pusher friction (sim truth)
    rgba: tuple = (0.85, 0.45, 0.15, 1.0)
    arrow: bool = False            # draw a heading arrow (body +x) on the top face; visual only

    @property
    def half_height(self) -> float:
        return max(p.size[2] if p.kind == "box" else p.size[1] for p in self.parts)


def arrow_boxes(length: float = 0.07, width: float = 0.005):
    """Heading arrow along body +x, centred on the origin, as thin boxes: [(half extents xy, centre xy, yaw)]."""
    tip = length / 2
    head = 0.35 * length
    out = [((length / 2 - 0.25 * head, width), (-0.25 * head, 0.0), 0.0)]          # shaft (stops inside the head)
    for sgn in (1, -1):
        a = np.pi - sgn * 0.6
        c = (tip + head / 2 * np.cos(a), head / 2 * np.sin(a))
        out.append(((head / 2 + width, width), c, a))
    return out


def _add_arrow(body, name, z, rgba, length):
    for i, (hs, c, yaw) in enumerate(arrow_boxes(length)):
        g = body.add_geom()
        g.name = f"{name}_{i}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = [hs[0], hs[1], 0.0008]
        g.pos = [c[0], c[1], z]
        g.quat = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        g.rgba = list(rgba)
        g.contype = g.conaffinity = 0
        g.mass = 0.0


def make_object(kind: str, mass: float = 0.4) -> ObjectSpec:
    if kind == "box":
        return ObjectSpec("box", [Part("box", (0.05, 0.05, 0.03))], mass=mass)
    if kind == "rect":
        return ObjectSpec("rect", [Part("box", (0.08, 0.04, 0.03))], mass=mass)
    if kind == "cylinder":
        return ObjectSpec("cylinder", [Part("cylinder", (0.05, 0.03))], mass=mass)
    if kind == "T":
        # Push-T: bar 0.20 x 0.05, stem 0.05 x 0.15, origin at the bar/stem junction centroid-ish
        return ObjectSpec("T", [Part("box", (0.10, 0.025, 0.03), (0.0, 0.05, 0.0)),
                                Part("box", (0.025, 0.075, 0.03), (0.0, -0.05, 0.0))], mass=mass)
    if kind == "pusht":
        # dairlib examples/sampling_c3/urdf/push_t.sdf: two 0.16 x 0.04 x 0.04 boxes, 0.5 kg each; the crossbar
        # (rotated 90 deg) centred at x = -0.10, the stem along x through the origin. Same file for the controller.
        return ObjectSpec("pusht", [Part("box", (0.08, 0.02, 0.02), (0.0, 0.0, 0.0)),
                                    Part("box", (0.02, 0.08, 0.02), (-0.10, 0.0, 0.0))], mass=mass)
    if kind == "L":
        return ObjectSpec("L", [Part("box", (0.08, 0.025, 0.03), (0.03, -0.055, 0.0)),
                                Part("box", (0.025, 0.08, 0.03), (-0.025, 0.0, 0.0))], mass=mass)
    raise ValueError(f"unknown object kind {kind}")


@dataclass
class SceneConfig:
    obj: ObjectSpec = field(default_factory=lambda: make_object("box"))
    ee_radius: float = 0.02        # pusher sphere [m]
    ee_rod: float = 0.10           # flange -> sphere centre [m]
    timestep: float = 0.001
    obj_xy: tuple = (0.50, 0.0)
    obj_yaw: float = 0.0
    goal_xy: tuple = (0.55, 0.10)
    goal_yaw: float = 0.5


def build_model(cfg: SceneConfig) -> mujoco.MjModel:
    if not os.path.exists(FR3_XML):
        raise FileNotFoundError(f"{FR3_XML} missing: run mujoco_push/fetch_assets.sh")
    spec = mujoco.MjSpec.from_file(FR3_XML)
    spec.option.timestep = cfg.timestep
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.impratio = 10.0           # stiffer friction cones (less creep while sticking)
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.modelname = "fr3_push"
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960

    # torque-controlled arm: replace the Menagerie position servos with motors
    for a in list(spec.actuators):
        spec.delete(a)
    for j, tmax in zip(JOINTS, TAU_MAX):
        act = spec.add_actuator()
        act.name = j
        act.target = j
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.gainprm[0] = 1.0
        act.ctrllimited = 1
        act.ctrlrange = [-tmax, tmax]
    for k in list(spec.keys):
        spec.delete(k)

    # spherical pusher on a rod at the flange (link7 attachment_site at z 0.107)
    link7 = spec.body("fr3_link7")
    ee = link7.add_body()
    ee.name = "pusher"
    ee.pos = [0, 0, 0.107]
    rod = ee.add_geom()
    rod.name = "pusher_rod"
    rod.type = mujoco.mjtGeom.mjGEOM_CAPSULE
    rod.size = [0.008, cfg.ee_rod / 2 - 0.004, 0]
    rod.pos = [0, 0, cfg.ee_rod / 2 - 0.006]
    rod.rgba = [0.3, 0.3, 0.3, 1]
    rod.mass = 0.05
    tip = ee.add_geom()
    tip.name = "pusher_tip"
    tip.type = mujoco.mjtGeom.mjGEOM_SPHERE
    tip.size = [cfg.ee_radius, 0, 0]
    tip.pos = [0, 0, cfg.ee_rod]
    tip.rgba = [0.2, 0.4, 0.9, 1]
    tip.mass = 0.05
    tip.friction = [cfg.obj.mu_ee, 0.005, 0.0001]
    site = ee.add_site()
    site.name = "ee"
    site.pos = [0, 0, cfg.ee_rod]

    wb = spec.worldbody
    spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
    spec.visual.headlight.ambient = [0.3, 0.3, 0.3]
    light = wb.add_light()
    light.pos = [0.5, 0, 1.5]
    light.dir = [0, 0, -1]
    light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    tex = spec.add_texture()
    tex.name = "grid"
    tex.type = mujoco.mjtTexture.mjTEXTURE_2D
    tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    tex.rgb1 = [0.75, 0.75, 0.72]
    tex.rgb2 = [0.68, 0.68, 0.65]
    tex.width = tex.height = 512
    mat = spec.add_material()
    mat.name = "table"
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    mat.texrepeat = [10, 10]
    mat.texuniform = True
    table = wb.add_geom()
    table.name = "table"
    table.type = mujoco.mjtGeom.mjGEOM_PLANE
    table.size = [1.2, 1.2, 0.05]
    table.material = "table"
    table.friction = [1.0, 0.005, 0.0001]   # pair friction = max(geom, geom) in MuJoCo -> set object side

    # object (free body); MuJoCo combines friction by max, so the table/pusher values above are <= the object's
    o = cfg.obj
    body = wb.add_body()
    body.name = "object"
    body.pos = [cfg.obj_xy[0], cfg.obj_xy[1], o.half_height]
    body.quat = [np.cos(cfg.obj_yaw / 2), 0, 0, np.sin(cfg.obj_yaw / 2)]
    fj = body.add_freejoint()
    fj.name = "object"
    vol = [_part_volume(p) for p in o.parts]
    for i, (p, v) in enumerate(zip(o.parts, vol)):
        g = body.add_geom()
        g.name = f"object_{i}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX if p.kind == "box" else mujoco.mjtGeom.mjGEOM_CYLINDER
        g.size = list(p.size) + [0] * (3 - len(p.size))
        g.pos = list(p.pos)
        g.mass = o.mass * v / sum(vol)
        g.rgba = list(o.rgba)
        g.friction = [o.mu_ground, 0.005, 0.0001]
        g.priority = 1                     # object friction wins for every pair it is in
    if o.arrow:
        _add_arrow(body, "object_arrow", o.half_height + 0.0008, (0.1, 0.1, 0.1, 1), 0.07)
    # pusher-object friction: explicit contact pairs override the geom friction
    for i in range(len(o.parts)):
        pr = spec.add_pair()
        pr.geomname1 = "pusher_tip"
        pr.geomname2 = f"object_{i}"
        pr.condim = 3
        pr.friction = [o.mu_ee, o.mu_ee, 0.005, 0.0001, 0.0001]
    # goal marker (visual only)
    gb = wb.add_body()
    gb.name = "goal"
    gb.mocap = True
    gb.pos = [cfg.goal_xy[0], cfg.goal_xy[1], 0.0005]
    gb.quat = [np.cos(cfg.goal_yaw / 2), 0, 0, np.sin(cfg.goal_yaw / 2)]
    for i, p in enumerate(o.parts):
        g = gb.add_geom()
        g.name = f"goal_{i}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX if p.kind == "box" else mujoco.mjtGeom.mjGEOM_CYLINDER
        sz = list(p.size) + [0] * (3 - len(p.size))
        if p.kind == "box":
            sz[2] = 0.0005
        else:
            sz[1] = 0.0005
        g.size = sz
        g.pos = [p.pos[0], p.pos[1], 0]
        g.rgba = [0.1, 0.8, 0.2, 0.35]
        g.contype = g.conaffinity = 0
    if o.arrow:
        _add_arrow(gb, "goal_arrow", 0.0012, (0.05, 0.45, 0.1, 0.9), 0.07)
    # planned EE path markers (visual only), moved by the runner
    for k in range(12):
        mb = wb.add_body()
        mb.name = f"plan_{k}"
        mb.mocap = True
        mb.pos = [0, 0, -1]
        g = mb.add_geom()
        g.type = mujoco.mjtGeom.mjGEOM_SPHERE
        g.size = [0.006, 0, 0]
        g.rgba = [0.9, 0.1, 0.6, 0.6]
        g.contype = g.conaffinity = 0
    cam = wb.add_camera()
    cam.name = "overview"
    cam.pos = [1.25, -0.75, 0.85]
    cam.mode = mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY
    cam.targetbody = "object"
    return spec.compile()


def _part_volume(p: Part) -> float:
    if p.kind == "box":
        return 8 * p.size[0] * p.size[1] * p.size[2]
    return np.pi * p.size[0] ** 2 * 2 * p.size[1]


class Fr3Ids:
    """Index helpers into the compiled model."""

    def __init__(self, m: mujoco.MjModel):
        self.qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in JOINTS])
        self.vadr = np.array([m.jnt_dofadr[m.joint(j).id] for j in JOINTS])
        self.site = m.site("ee").id
        oj = m.joint("object").id
        self.obj_q = m.jnt_qposadr[oj]       # pos(3) quat(4)
        self.obj_v = m.jnt_dofadr[oj]        # linvel world(3) angvel local(3)
        self.obj_body = m.body("object").id
        self.goal_mocap = m.body_mocapid[m.body("goal").id]
        self.plan_mocap = [m.body_mocapid[m.body(f"plan_{k}").id] for k in range(12)]
        self.tip_geom = m.geom("pusher_tip").id
        self.obj_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == self.obj_body]
