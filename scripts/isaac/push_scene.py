# Planar pushing additions for the headless sim (loaded with runpy by headless_impedance_sim.py --push):
# a static table, a square slider box on it and a pusher rod on the hand; the slider pose for the ROS side.
#   add_objects(stage, size, yaw_deg, xy)  before Play: table top at z 0.2 (x 0.5), slider (default 8 x 8 x 5 cm,
#                                          300 g) at xy, pusher rod = capsule collider on fr3_hand along the tool
#                                          axis, radius 6 mm, from 7 to 19 cm below the hand frame (tip 8.66 cm
#                                          below the TCP, so the fingertips stay above the slider).
#                                          Friction: table-slider 0.5, pusher-slider 0.3 (pusher material with
#                                          combine mode "min").
#   Poller(sync_dir)                       after Play: poll() writes <sync>/object.json (same format as the
#                                          pick-place scene: cube, quat_wxyz, size).
# On the real robot the rod would be a pin held in the closed gripper.
# pusher="fingers" (C3+ box pushing, 2026-11-06; the real robot pushes with the CLOSED GRIPPER): no rod; both finger
#   drives become stiff position drives at 0 (closed; k 2000 N/m, max 70 N = Franka Hand continuous force) and the
#   finger colliders get the pusher material. Closed fingertip block in the hand frame: x +-8.8 mm (pad width),
#   y +-15.2 mm (both fingers), tip at z 0.1129 (9.5 mm past fr3_hand_tcp).
#   Box of the MuJoCo C3+ box preset: size 0.10,0.10,0.06, mass 0.05, mu 0.46 / 0.42 (headless --push-* args).
import json
import os

import numpy as np
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade

TABLE_CENTER, TABLE_SIZE = (0.5, 0.0, 0.1), (0.4, 0.6, 0.2)
SLIDER_PATH = "/Push/Slider"
SLIDER_MASS = 0.3
MU_TABLE, MU_PUSHER = 0.5, 0.3
ROD_RADIUS, ROD_Z0, ROD_Z1 = 0.006, 0.07, 0.19  # in the fr3_hand frame (TCP at z 0.1034)
HAND = ("/fr3/Geometry/base/fr3_link0/fr3_link1/fr3_link2/fr3_link3/fr3_link4/fr3_link5/fr3_link6/fr3_link7/"
        "fr3_link8/fr3_hand")
OBJECT_SIZE = [0.08, 0.08, 0.05]
OBJECT_HALF_H = None   # obj_kind objects: origin height above the table at rest (reset z; object_set.spawn_z)
OBJECT_COM = None      # obj_kind objects: COM in the object frame (velocities are reported at the object origin)
# clutter (2026-11-09): extra free rigid bodies; [(kind, path, xy, yaw_rad, z_rest, com_body, mass)]
CLUTTER = []
CLUTTER_MASS, CLUTTER_COLOR = 0.1, (0.85, 0.45, 0.15)


def _material(stage, path, mu, combine=None):
    material = UsdShade.Material.Define(stage, path)
    pm = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    pm.CreateStaticFrictionAttr(mu)
    pm.CreateDynamicFrictionAttr(mu)
    pm.CreateRestitutionAttr(0.0)
    if combine:
        PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim()).CreateFrictionCombineModeAttr(combine)
    return material


def _offsets(prim, contact, rest):
    """explicit PhysX contact / rest offsets on a collider (2026-12-10: the values PhysX chose automatically before,
    config/physx_collider_offsets.json; the vec sim authors the same)."""
    api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    api.CreateContactOffsetAttr().Set(float(contact))
    api.CreateRestOffsetAttr().Set(float(rest))


def _obj_offsets(obj_kind):
    """(contact, rest) lists of an S1 object kind ('pin' / 'os_<name>') or None (not in the file: PhysX auto)."""
    if not obj_kind or not (obj_kind == "pin" or obj_kind.startswith("os_")):
        return None
    from ci_mpc_planner.c3plus import object_set as OSET
    return OSET.collider_offsets(obj_kind[3:] if obj_kind.startswith("os_") else obj_kind)


def _bind(prim, material):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")


def _box(stage, path, center, size, color, yaw_deg=0.0):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(cube.GetPrim())
    xf.AddTranslateOp().Set(Gf.Vec3d(*center))
    xf.AddRotateZOp().Set(float(yaw_deg))
    xf.AddScaleOp().Set(Gf.Vec3f(*size))
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return cube.GetPrim()


FINGER_TIP = {"half_x": 0.0088, "half_y": 0.0152, "tip_z": 0.1129}   # closed fingertip block (hand frame)
PUSHER = "rod"


def _mass_props(body, obj_kind, mass):
    """explicit centre of mass / inertia of an S1 object whose object_set entry defines them (user 2026-12-11, wrench:
    from the mesh at uniform density) instead of PhysX deriving them from the colliders. No-op otherwise."""
    if not obj_kind or not obj_kind.startswith("os_"):
        return
    from ci_mpc_planner.c3plus import object_set as OSET
    mp = OSET.mass_properties(obj_kind[3:], mass)
    if mp is None:
        return
    api = UsdPhysics.MassAPI.Apply(body)
    api.CreateCenterOfMassAttr(Gf.Vec3f(*mp["com"]))
    api.CreateDiagonalInertiaAttr(Gf.Vec3f(*mp["principal_moments"]))
    api.CreatePrincipalAxesAttr(Gf.Quatf(*mp["principal_axes_wxyz"]))
    print(f"[sim] push: {obj_kind} explicit mass properties: {mass} kg, COM {np.round(1e3 * np.array(mp['com']), 3).tolist()} mm, "
          f"principal moments {np.round(mp['principal_moments'], 8).tolist()}", flush=True)


def _compound_slider(stage, obj_kind, xy, top, yaw_deg, surface, path=None, color=(0.1, 0.35, 0.85)):
    """Rigid body made of the parts of mujoco_push/objects.make_object(obj_kind) (the planner's object): Xform at the
    object origin (mid height, as ObjectSpec), one collider per part, uniform density (PhysX COM / inertia from the
    colliders = the planner's volume-weighted ObjectGeometry). path None = the slider (sets OBJECT_HALF_H / OBJECT_COM);
    else a clutter body at path (returns its spec, globals untouched)."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "mujoco_push"))
    from objects import make_object
    global OBJECT_HALF_H, OBJECT_COM
    spec = make_object(obj_kind, SLIDER_MASS)
    is_slider = path is None
    path = SLIDER_PATH if is_slider else path
    # origin height above the table: os_ objects rest on their SIMULATED collider's bottom (object_set.spawn_z,
    # 2026-12-10; the planner half height put the wrench 0.96 mm into the table, the PA T 2.25 mm above it); the
    # planner's own primitive kinds keep spec.half_height (= their collider)
    z_rest = spec.half_height
    if obj_kind.startswith("os_"):
        from ci_mpc_planner.c3plus import object_set as OSET
        z_rest = OSET.spawn_z(obj_kind[3:])
    spec.z_rest = z_rest
    if is_slider:
        OBJECT_HALF_H = z_rest
    xf = UsdGeom.Xform.Define(stage, path)
    op = UsdGeom.Xformable(xf.GetPrim())
    op.AddTranslateOp().Set(Gf.Vec3d(xy[0], xy[1], top + z_rest))
    op.AddRotateZOp().Set(float(yaw_deg))
    # S1 object set (2026-12-08, opt-in: os_<name> kinds with collision_*.obj): the simulated body = convex collision
    # pieces of the real shape (Push Anything meshes, the hexagonal nut), the planner keeps its primitives (spec.parts)
    meshes = None
    if obj_kind.startswith("os_"):
        from ci_mpc_planner.c3plus import object_set as OSET
        meshes = OSET.collision_meshes(obj_kind[3:])
    offs = _obj_offsets(obj_kind)
    if meshes is not None:
        vols, cents = [], []
        for i, (V, F) in enumerate(meshes):
            m = UsdGeom.Mesh.Define(stage, f"{path}/part{i}")
            m.CreatePointsAttr([Gf.Vec3f(*map(float, v)) for v in V])
            m.CreateFaceVertexCountsAttr([3] * len(F))
            m.CreateFaceVertexIndicesAttr([int(k) for k in F.ravel()])
            m.CreateDisplayColorAttr([Gf.Vec3f(*color)])
            UsdPhysics.CollisionAPI.Apply(m.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("convexHull")
            if offs is not None:
                _offsets(m.GetPrim(), offs[0][i], offs[1][i])
            _bind(m.GetPrim(), surface)
            a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
            v6 = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6
            vols.append(v6.sum())
            cents.append((v6[:, None] * (a + b + c) / 4).sum(0) / v6.sum())
        com = (np.array(cents) * np.array(vols)[:, None]).sum(0) / sum(vols)
        com = com.tolist()
        if is_slider:
            OBJECT_COM = com
        spec.com = com
        return xf.GetPrim(), spec
    vols = []
    for i, part in enumerate(spec.parts):
        ppath = f"{path}/part{i}"
        if part.kind == "box":
            prim = _box(stage, ppath, part.pos, [2 * v for v in part.size], color)
            vols.append(8 * np.prod(part.size))
        else:
            cyl = UsdGeom.Cylinder.Define(stage, ppath)
            cyl.CreateRadiusAttr(part.size[0])
            cyl.CreateHeightAttr(2 * part.size[1])
            cyl.CreateAxisAttr("Z")
            UsdGeom.Xformable(cyl.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(*part.pos))
            cyl.CreateDisplayColorAttr([Gf.Vec3f(*color)])
            prim = cyl.GetPrim()
            UsdPhysics.CollisionAPI.Apply(prim)
            vols.append(np.pi * part.size[0] ** 2 * 2 * part.size[1])
        if offs is not None:
            _offsets(prim, offs[0][i], offs[1][i])
        _bind(prim, surface)
    vols = np.array(vols)
    com = (sum(v * np.array(pt.pos) for v, pt in zip(vols, spec.parts)) / vols.sum()).tolist()
    if getattr(spec, "com", None) is not None:      # explicit mass properties (object_set; authored by _mass_props)
        com = [float(v) for v in spec.com]
    if is_slider:
        OBJECT_COM = com
    spec.com = com
    return xf.GetPrim(), spec


def _top_arrow(stage, body_path, half_h, length=0.036, shaft_w=0.008, head_w=0.022, head_l=0.014):
    """PUSH_ARROW=1 (src-eb, 2026-11-16): a black arrow drawn on the top face, like the marker arrow on the real red cube
    (~36 mm long, head ~22 mm wide), pointing along the body's local +x (its true yaw = the body yaw: ground truth for the
    tracker's 360 deg yaw from the ZED colour image). Visual only: a flat mesh 0.4 mm above the face, no collider / mass."""
    x0, xh, x1 = -length / 2, length / 2 - head_l, length / 2
    z = half_h + 0.0004
    pts = [(x0, -shaft_w / 2, z), (xh, -shaft_w / 2, z), (xh, shaft_w / 2, z), (x0, shaft_w / 2, z),   # shaft
           (xh, -head_w / 2, z), (x1, 0.0, z), (xh, head_w / 2, z)]                                    # head
    mesh = UsdGeom.Mesh.Define(stage, f"{body_path}/arrow")
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in pts])
    mesh.CreateFaceVertexCountsAttr([4, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3, 4, 5, 6])
    mesh.CreateNormalsAttr([Gf.Vec3f(0, 0, 1)] * 7)
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateDisplayColorAttr([Gf.Vec3f(0.02, 0.02, 0.02)])


def add_objects(stage, size=(0.08, 0.08, 0.05), yaw_deg=90.0, xy=(0.55, -0.15), pusher_kind="rod", mass=None,
                mu_table=None, mu_pusher=None, table_xy=None, obj_kind=None, clutter=None):
    """obj_kind (C3+ only, e.g. rect / T / L): build the slider from the planner's ObjectSpec instead of a size box;
    None keeps the original single-cube slider (box results stay comparable).
    clutter: "kind:x,y,yaw_deg[:mass];..." extra free bodies (objects.make_object kinds, e.g. mug / tool / rect), table
    material, default CLUTTER_MASS; reported in object.json "clutter" and put back on every reset_box.json."""
    global PUSHER, SLIDER_MASS, MU_TABLE, MU_PUSHER, OBJECT_SIZE, TABLE_SIZE, ROD_RADIUS, ROD_Z0, ROD_Z1
    if os.environ.get("PUSH_ROD"):   # "r,z0,z1" in the fr3_hand frame (pin sorting 2026-11-17: the calibrated screwdriver,
        ROD_RADIUS, ROD_Z0, ROD_Z1 = (float(v) for v in os.environ["PUSH_ROD"].split(","))   # r 3.1 mm, tip 276.9 mm)
    if table_xy is not None:     # table top extent x, y [m] (centre stays at x 0.5); C3+ goals need 0.6 x 0.8
        TABLE_SIZE = (table_xy[0], table_xy[1], TABLE_SIZE[2])
    PUSHER = pusher_kind
    SLIDER_MASS = SLIDER_MASS if mass is None else mass
    MU_TABLE = MU_TABLE if mu_table is None else mu_table
    MU_PUSHER = MU_PUSHER if mu_pusher is None else mu_pusher
    surface = _material(stage, "/Push/SurfaceMaterial", MU_TABLE)
    pusher = _material(stage, "/Push/PusherMaterial", MU_PUSHER, combine="min")
    table = _box(stage, "/Push/Table", TABLE_CENTER, TABLE_SIZE, (0.55, 0.45, 0.35))
    top = TABLE_CENTER[2] + TABLE_SIZE[2] / 2
    if obj_kind:
        arrow = os.environ.get("PUSH_ARROW") == "1"
        slider, spec = _compound_slider(stage, obj_kind, xy, top, yaw_deg, surface,
                                        **({"color": (0.85, 0.12, 0.08)} if arrow else {}))
        size = [0.0, 0.0, 2 * spec.half_height]
        if arrow:
            _top_arrow(stage, SLIDER_PATH, spec.half_height)
    else:
        slider = _box(stage, SLIDER_PATH, (xy[0], xy[1], top + size[2] / 2), size, (0.1, 0.35, 0.85), yaw_deg)
    UsdPhysics.RigidBodyAPI.Apply(slider)
    UsdPhysics.MassAPI.Apply(slider).CreateMassAttr(SLIDER_MASS)
    _mass_props(slider, obj_kind, SLIDER_MASS)
    if os.environ.get("PUSH_CONTACT_LOG"):   # ground-truth contacts of the pushed object (deep dive 2026-11-25)
        PhysxSchema.PhysxContactReportAPI.Apply(slider).CreateThresholdAttr().Set(0.0)
    s1_offs = _obj_offsets(obj_kind)
    if s1_offs is not None:                       # S1 object scenes: table + rod offsets explicit too (same values)
        from ci_mpc_planner.c3plus import object_set as OSET
        _oc = OSET.collider_offsets()
        _offsets(table, _oc["table"]["contact_offset"], _oc["table"]["rest_offset"])
    _bind(table, surface)
    if not obj_kind:
        _bind(slider, surface)
    for i, item in enumerate([c for c in (clutter or "").split(";") if c.strip()]):
        f = item.strip().split(":")
        cx, cy, cyaw = (float(v) for v in f[1].split(","))
        cm = float(f[2]) if len(f) > 2 else CLUTTER_MASS
        cpath = f"/Push/Clutter{i}"
        body, cspec = _compound_slider(stage, f[0], (cx, cy), top, cyaw, surface, path=cpath, color=CLUTTER_COLOR)
        UsdPhysics.RigidBodyAPI.Apply(body)
        UsdPhysics.MassAPI.Apply(body).CreateMassAttr(cm)
        _mass_props(body, f[0], cm)
        if os.environ.get("PUSH_CONTACT_LOG"):
            PhysxSchema.PhysxContactReportAPI.Apply(body).CreateThresholdAttr().Set(0.0)
        CLUTTER.append((f[0], cpath, (cx, cy), np.radians(cyaw), cspec.z_rest, cspec.com, cm))
        print(f"[sim] push: clutter {i} {f[0]} {cm} kg at {cx:.3f},{cy:.3f} yaw {cyaw:.0f} deg", flush=True)
    if pusher_kind == "fingers":
        for jn in ("fr3_finger_joint1", "fr3_finger_joint2"):
            d = UsdPhysics.DriveAPI.Apply(stage.GetPrimAtPath(f"/fr3/Physics/{jn}"), "linear")
            d.CreateTargetPositionAttr(0.0)
            d.CreateStiffnessAttr(2000.0)
            d.CreateDampingAttr(100.0)
            d.CreateMaxForceAttr(70.0)
        for f in ("fr3_leftfinger", "fr3_rightfinger"):
            _bind(stage.GetPrimAtPath(f"{HAND}/{f}"), pusher)
        OBJECT_SIZE = list(size)
        what = f"object {obj_kind} (COM {np.round(OBJECT_COM, 4).tolist()})" if obj_kind else \
            f"slider {[round(x * 100, 1) for x in size]} cm"
        print(f"[sim] push: table top z {top:.3f}, {what} {SLIDER_MASS} kg, "
              f"yaw {yaw_deg} deg at {xy}; mu table {MU_TABLE}, pusher {MU_PUSHER}; pusher = closed fingers "
              f"{FINGER_TIP}", flush=True)
        return
    rod = UsdGeom.Capsule.Define(stage, HAND + "/pusher_rod")
    rod.CreateAxisAttr("Z")
    rod.CreateRadiusAttr(ROD_RADIUS)
    rod.CreateHeightAttr(ROD_Z1 - ROD_Z0 - 2 * ROD_RADIUS)
    UsdGeom.Xformable(rod.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0, 0, (ROD_Z0 + ROD_Z1) / 2))
    rod.CreateDisplayColorAttr([Gf.Vec3f(0.9, 0.9, 0.2)])
    UsdPhysics.CollisionAPI.Apply(rod.GetPrim())
    if _obj_offsets(obj_kind) is not None:
        from ci_mpc_planner.c3plus import object_set as OSET
        _oc = OSET.collider_offsets()
        _offsets(rod.GetPrim(), _oc["pusher_rod"]["contact_offset"], _oc["pusher_rod"]["rest_offset"])
    UsdPhysics.MassAPI.Apply(rod.GetPrim()).CreateMassAttr(0.01)
    _bind(rod.GetPrim(), pusher)
    OBJECT_SIZE = list(size)
    print(f"[sim] push: table top z {top:.3f}, slider {[round(x * 100, 1) for x in size]} cm {SLIDER_MASS} kg, "
          f"yaw {yaw_deg} deg at {xy}; mu table {MU_TABLE}, pusher {MU_PUSHER}; rod r {ROD_RADIUS} m", flush=True)


class Poller:
    def __init__(self, sync_dir, root=None):
        from isaacsim.core.experimental.prims import XformPrim

        self.sync_dir = sync_dir
        self.slider = XformPrim(SLIDER_PATH)
        self.rod = XformPrim(HAND + "/pusher_rod") if PUSHER == "rod" else None
        self.tcp = XformPrim(HAND + "/fr3_hand_tcp")
        self.frame = 0
        self.every, self.body = 5, None
        # C3+: velocities and sim time, at 30 Hz (60 app updates per sim s). Also for the pin push with the screwdriver
        # rod (PUSH_ROD, 2026-11-17: the first P+pin smoke run waited forever for object.json velocities)
        if PUSHER == "fingers" or os.environ.get("PUSH_ROD"):
            import omni.timeline
            from isaacsim.core.experimental.prims import RigidPrim
            self.every, self.body = 2, RigidPrim(SLIDER_PATH)
            self.timeline = omni.timeline.get_timeline_interface()
            self.clutter = [RigidPrim(c[1]) for c in CLUTTER]
        # PUSH_CONTACT_LOG=<dir> (deep dive 2026-11-25): every physics step's contacts of the pushed object with the pusher
        # rod and the clutter (point, normal, impulse; table contacts summed) -> <dir>/contacts.jsonl, and the object /
        # rod / clutter poses at every poll -> <dir>/poses.jsonl. Sim time from the timeline.
        self.clog = None
        if os.environ.get("PUSH_CONTACT_LOG"):
            import omni.timeline
            from omni.physx import get_physx_simulation_interface
            from pxr import PhysicsSchemaTools
            d = os.environ["PUSH_CONTACT_LOG"]
            os.makedirs(d, exist_ok=True)
            self._to_path = PhysicsSchemaTools.intToSdfPath
            self.timeline = omni.timeline.get_timeline_interface()
            # line-buffered: the sim ends with os._exit (headless_impedance_sim), which drops unflushed buffers
            self.clog = open(os.path.join(d, "contacts.jsonl"), "w", buffering=1)
            self.plog = open(os.path.join(d, "poses.jsonl"), "w", buffering=1)
            self.contact_sub = get_physx_simulation_interface().subscribe_contact_report_events(self._on_contacts)
            print(f"[sim] push: contact log -> {d}", flush=True)

    def _on_contacts(self, headers, data):
        t = float(self.timeline.get_current_time())
        rec, table = [], np.zeros(3)
        for h in headers:
            a0, a1 = str(self._to_path(h.actor0)), str(self._to_path(h.actor1))
            for me, other, sign in ((a0, a1, 1.0), (a1, a0, -1.0)):
                # the pushed object (slider) and, since 2026-12-11 (S1: the target changes per attempt), every clutter body
                if not (me.startswith(SLIDER_PATH) or me.startswith("/Push/Clutter")):
                    continue
                body = "slider" if me.startswith(SLIDER_PATH) else me.split("/")[2]
                if other.startswith("/Push/Table"):
                    for i in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                        table += sign * np.array(data[i].impulse)
                    continue
                who = "rod" if "pusher_rod" in other else (other.split("/")[2] if other.startswith("/Push/") else other)
                pts = []
                for i in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                    c = data[i]
                    # impulse / normal as acting ON the pushed object (PhysX reports them for actor0)
                    pts.append([round(float(v), 6) for v in (*c.position, *(sign * np.array(c.normal)),
                                                             *(sign * np.array(c.impulse)), c.separation)])
                rec.append(dict(body=body, other=who, pts=pts))
        if rec:
            self.clog.write(json.dumps(dict(t=t, c=rec, table_imp=np.round(table, 6).tolist())) + "\n")

    def poll(self):
        self.frame += 1
        reset = os.path.join(self.sync_dir, "reset_box.json")
        if self.body is not None and os.path.exists(reset):   # C3+ --reset-per-goal: put the box back, at rest
            try:
                r = json.load(open(reset))
            except (OSError, ValueError):
                r = None                                       # being written
            if r is not None:
                self.reset_layout(r["xy"], float(r["yaw"]))
                os.remove(reset)
                open(os.path.join(self.sync_dir, "reset_ack"), "w").close()
                print(f"[sim] box reset to {r}", flush=True)
        if self.frame == 3 and self.rod is not None:
            rod = np.asarray(self.rod.get_world_poses()[0]).reshape(-1)[:3]
            tcp = np.asarray(self.tcp.get_world_poses()[0]).reshape(-1)[:3]
            print(f"[sim] rod center {np.round(rod, 4).tolist()}, TCP {np.round(tcp, 4).tolist()}", flush=True)
        if self.frame % 120 == 0:   # ~2 s at 60 app updates per sim s: TCP (USD frame) for kinematic checks
            tcp = np.asarray(self.tcp.get_world_poses()[0]).reshape(-1)[:3]
            print(f"[sim] TCP world {np.round(tcp, 5).tolist()} (frame {self.frame})", flush=True)
        if self.frame % self.every == 0:
            out = self.state()
            p, q = out["cube"], out["quat_wxyz"]
            self.log_pose(out)
            tmp = os.path.join(self.sync_dir, "object.json.tmp")
            json.dump(out, open(tmp, "w"))
            os.replace(tmp, os.path.join(self.sync_dir, "object.json"))

    def log_pose(self, out=None):
        """PUSH_CONTACT_LOG: object / rod / clutter poses -> poses.jsonl (line-buffered)."""
        if self.clog is None:
            return
        out = out if out is not None else self.state()
        rp = rq = None
        if self.rod is not None:
            rpos, rquat = self.rod.get_world_poses()
            rp, rq = np.asarray(rpos).reshape(-1)[:3].tolist(), np.asarray(rquat).reshape(-1)[:4].tolist()
        self.plog.write(json.dumps(dict(t=out.get("t", float(self.timeline.get_current_time())), obj=out["cube"],
                                        quat_wxyz=out["quat_wxyz"], rod=rp, rod_quat_wxyz=rq,
                                        clutter=[(c_["pos"], c_["quat_wxyz"]) for c_ in out.get("clutter", [])])) + "\n")

    def tick(self):
        """one app update driven from outside poll() (lockstep server, 2026-12-11): poses.jsonl keeps its every-2nd-frame
        rate after the runner takes over (it stopped ~5 s into each run before)."""
        self.frame += 1
        if self.clog is not None and self.frame % self.every == 0:
            self.log_pose()

    def reset_layout(self, xy, yaw):
        """slider to (xy, yaw [rad]) and the clutter to its layout, all at rest (--reset-per-goal; the lockstep server's
        reset at lock, S1 stop-and-go 2026-12-10)."""
        z = TABLE_CENTER[2] + TABLE_SIZE[2] / 2 + (OBJECT_HALF_H if OBJECT_HALF_H else OBJECT_SIZE[2] / 2)
        self.body.set_world_poses(positions=[[xy[0], xy[1], z]],
                                  orientations=[[np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]])
        self.body.set_velocities(linear_velocities=[[0.0, 0.0, 0.0]], angular_velocities=[[0.0, 0.0, 0.0]])
        ztop = TABLE_CENTER[2] + TABLE_SIZE[2] / 2
        for body, (_, _, cxy, cyaw, chh, *_r) in zip(self.clutter, CLUTTER):   # clutter back to its layout
            body.set_world_poses(positions=[[cxy[0], cxy[1], ztop + chh]],
                                 orientations=[[np.cos(cyaw / 2), 0.0, 0.0, np.sin(cyaw / 2)]])
            body.set_velocities(linear_velocities=[[0.0, 0.0, 0.0]], angular_velocities=[[0.0, 0.0, 0.0]])

    def state(self):
        """slider (+ velocities, sim time, clutter with --clutter) as written to object.json; also the lockstep server's
        body state (S1 stop-and-go, 2026-12-10)."""
        pos, quat = self.slider.get_world_poses()  # quaternion w, x, y, z
        p = np.asarray(pos).reshape(-1)[:3].tolist()
        q = np.asarray(quat).reshape(-1)[:4].tolist()
        out = {"cube": p, "quat_wxyz": q, "size": OBJECT_SIZE}
        if self.body is not None:   # world-frame velocities + sim time (C3+ node state)
            lin, ang = self.body.get_velocities()
            lin = np.asarray(lin).reshape(-1)[:3]
            ang = np.asarray(ang).reshape(-1)[:3]
            if OBJECT_COM is not None and any(OBJECT_COM):
                # PhysX reports the COM velocity; the planner state wants the origin's: v_o = v_c - w x (R c)
                w_, x_, y_, z_ = q
                Rq = np.array([[1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ - z_ * w_), 2 * (x_ * z_ + y_ * w_)],
                               [2 * (x_ * y_ + z_ * w_), 1 - 2 * (x_ * x_ + z_ * z_), 2 * (y_ * z_ - x_ * w_)],
                               [2 * (x_ * z_ - y_ * w_), 2 * (y_ * z_ + x_ * w_), 1 - 2 * (x_ * x_ + y_ * y_)]])
                out["lin_vel_com"] = lin.tolist()
                lin = lin - np.cross(ang, Rq @ np.asarray(OBJECT_COM))
            out.update(lin_vel=lin.tolist(), ang_vel=ang.tolist(), t=float(self.timeline.get_current_time()))
            if self.clutter:   # body origin poses + origin velocities (multi-object planner state)
                cl = []
                for body, c in zip(self.clutter, CLUTTER):
                    cp, cq = body.get_world_poses()
                    cq = np.asarray(cq).reshape(-1)[:4]
                    cv, cw = body.get_velocities()
                    cv, cw = np.asarray(cv).reshape(-1)[:3], np.asarray(cw).reshape(-1)[:3]
                    w_, x_, y_, z_ = cq
                    Rc = np.array([[1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ - z_ * w_), 2 * (x_ * z_ + y_ * w_)],
                                   [2 * (x_ * y_ + z_ * w_), 1 - 2 * (x_ * x_ + z_ * z_), 2 * (y_ * z_ - x_ * w_)],
                                   [2 * (x_ * z_ - y_ * w_), 2 * (y_ * z_ + x_ * w_), 1 - 2 * (x_ * x_ + y_ * y_)]])
                    cv = cv - np.cross(cw, Rc @ np.asarray(c[5]))       # COM -> origin velocity
                    cl.append(dict(kind=c[0], pos=np.asarray(cp).reshape(-1)[:3].tolist(), quat_wxyz=cq.tolist(),
                                   lin_vel=cv.tolist(), ang_vel=cw.tolist(), mass=c[6]))
                out["clutter"] = cl
        return out
