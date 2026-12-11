#!/usr/bin/env python3
"""Read back what PhysX actually built for the S1 object set in the single-env push scene (user 2026-12-10, item 1a).

Builds the C3+ push scene exactly as headless_impedance_sim.py does (fr3_scene.usd + push_scene.add_objects; rod pusher
PUSH_ROD 0.003184,0.12,0.2769, mu 0.46 / 0.2, table 0.6 x 0.8), one body per object, plays a few frames, and writes:
  - per rigid body: per-shape contact / rest offsets as PhysX resolved them (tensors API), mass, inertia, COM;
  - the static table: same values through a kinematic copy of its collider placed far below (static colliders have no
    tensors view; the auto offsets depend on the shape, not on static vs kinematic);
  - the hand link (rod + hand colliders);
  - every mesh collider's COOKED convex hull (vertices + polygons; get_physx_cooking_interface
    .request_convex_collision_representation), i.e. after PhysX's hullVertexLimit reduction;
  - body poses after settling (spawn penetration check).

    scripts/isaac_ros.sh --python scripts/isaac/collider_probe.py --out DIR [--objects pin cube_wood pa_T nut_m8 ycb_wrench]
Outputs: DIR/collider_probe.json, DIR/cooked_hulls.npz (key <object>/<piece>: (n, 3) vertices, object frame).
"""
import argparse
import json
import os
import runpy
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--objects", nargs="*", default=["pin", "cube_wood", "pa_T", "nut_m8", "ycb_wrench"])
ap.add_argument("--scene", default="/home/njohnson/ci_mpc_assets/fr3_scene.usd")
ap.add_argument("--frames", type=int, default=120)
args, _extra = ap.parse_known_args()      # tolerates the launcher's empty "" arg
os.makedirs(args.out, exist_ok=True)

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "disable_viewport_updates": True})

import numpy as np  # noqa: E402
import omni.kit.app  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from pxr import PhysicsSchemaTools, Usd, UsdPhysics  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "ci_mpc_planner"))
from ci_mpc_planner.c3plus import object_set as OS  # noqa: E402

os.environ["PUSH_ROD"] = "0.003184,0.12,0.2769"        # C3+ / S1 configs (c3plus_batch PUSH_ROD)
graph = runpy.run_path(os.path.join(HERE, "add_ros2_control_graph.py"), run_name="lib")
push = runpy.run_path(os.path.join(HERE, "push_scene.py"), run_name="lib")

omni.usd.get_context().open_stage(args.scene)
for _ in range(20):
    app.update()
stage = omni.usd.get_context().get_stage()
for path in (graph["OLD_GRAPH"], graph["GRAPH"]):
    p = stage.GetPrimAtPath(path)
    if p.IsValid():
        p.SetActive(False)


def kind(n):
    return "pin" if n == "pin" else "os_" + n


def mass(n):
    return OS.OBJECTS[n]["mass"] if n in OS.OBJECTS else 0.0226


# spread over the 0.6 x 0.8 table (x 0.2..0.8, y -0.4..0.4), well apart; the wrench (205 mm) along x
SLOTS = [(0.40, -0.25), (0.40, 0.0), (0.40, 0.25), (0.65, -0.25), (0.65, 0.15)]
objs = list(args.objects)
assert len(objs) <= len(SLOTS)
xy = {n: SLOTS[i] for i, n in enumerate(objs)}
clutter = ";".join(f"{kind(n)}:{xy[n][0]},{xy[n][1]},0:{mass(n)}" for n in objs[1:])
push["add_objects"](stage, size=[0.05, 0.05, 0.05], yaw_deg=0.0, xy=list(xy[objs[0]]), pusher_kind="rod",
                    mass=mass(objs[0]), mu_table=0.46, mu_pusher=0.2, table_xy=(0.6, 0.8), obj_kind=kind(objs[0]),
                    clutter=clutter or None)
body_of = {objs[0]: push["SLIDER_PATH"]}
for i, n in enumerate(objs[1:]):
    body_of[n] = f"/Push/Clutter{i}"
# kinematic copy of the table collider (same _box build, same size as add_objects made it), 5 m below
tc = list(push["TABLE_CENTER"])
tsize = (0.6, 0.8, push["TABLE_SIZE"][2])
tk = push["_box"](stage, "/Probe/TableKin", (tc[0], tc[1], tc[2] - 5.0), tsize, (0.5, 0.5, 0.5))
UsdPhysics.RigidBodyAPI.Apply(tk).CreateKinematicEnabledAttr(True)

spawn = {}
for n, bp in body_of.items():
    T = omni.usd.get_world_transform_matrix(stage.GetPrimAtPath(bp))
    spawn[n] = list(T.ExtractTranslation())

tl = omni.timeline.get_timeline_interface()
tl.play()
for _ in range(args.frames):
    app.update()

import omni.physics.tensors as tensors  # noqa: E402

_sid = omni.usd.get_context().get_stage_id()
try:
    sv = tensors.create_simulation_view("numpy", stage_id=_sid)
except Exception:                                    # noqa: BLE001  (older bindings: attach the stage first)
    from omni.physx import get_physx_simulation_interface
    get_physx_simulation_interface().attach_stage(_sid)
    for _ in range(5):
        app.update()
    sv = tensors.create_simulation_view("numpy", stage_id=_sid)
sv.set_subspace_roots("/")


def view_info(path):
    try:
        v = sv.create_rigid_body_view(path)
    except Exception as e:                           # noqa: BLE001
        return dict(path=path, error=f"view: {e}")
    d = dict(path=path, count=int(v.count), max_shapes=int(v.max_shapes))
    for key, fn in (("contact_offsets", "get_contact_offsets"), ("rest_offsets", "get_rest_offsets"),
                    ("masses", "get_masses"), ("inertias", "get_inertias"), ("coms", "get_coms"),
                    ("transforms", "get_transforms"), ("material_properties", "get_material_properties")):
        try:
            d[key] = np.asarray(getattr(v, fn)()).tolist()
        except Exception as e:                       # noqa: BLE001
            d[key] = f"ERROR {e}"
    return d


def colliders(path):
    out = []
    for p in Usd.PrimRange(stage.GetPrimAtPath(path)):
        if p.HasAPI(UsdPhysics.CollisionAPI):
            appr = p.GetAttribute("physics:approximation").Get() if p.HasAttribute("physics:approximation") else None
            out.append(dict(path=str(p.GetPath()), type=p.GetTypeName(), approximation=appr,
                            authored_contact_offset=p.GetAttribute("physxCollision:contactOffset").Get()
                            if p.HasAttribute("physxCollision:contactOffset") else None,
                            authored_rest_offset=p.GetAttribute("physxCollision:restOffset").Get()
                            if p.HasAttribute("physxCollision:restOffset") else None))
    return out


from omni.physx import get_physx_cooking_interface  # noqa: E402

cook = get_physx_cooking_interface()
stage_id = omni.usd.get_context().get_stage_id()


def cooked(path):
    res = {}

    def cb(result, convexes):
        res["result"] = str(result)
        res["convexes"] = [dict(vertices=[[float(c) for c in (v.x, v.y, v.z)] for v in cv.vertices],
                                n_polygons=len(cv.polygons), n_indices=len(cv.indices),
                                polygons=[dict(plane=[float(c) for c in pg.plane], n=int(pg.num_vertices),
                                               base=int(pg.index_base)) for pg in cv.polygons],
                                indices=[int(i) for i in cv.indices]) for cv in convexes]
    cook.request_convex_collision_representation(stage_id=stage_id,
                                                 collision_prim_id=PhysicsSchemaTools.sdfPathToInt(path),
                                                 run_asynchronously=False, on_result=cb)
    for _ in range(200):
        if "result" in res:
            break
        app.update()
    return res


report = dict(scene=args.scene, frames=args.frames, objects={}, table_kinematic_copy=None, hand=None)
npz = {}
for n, bp in body_of.items():
    info = view_info(bp)
    info["spawn_translation"] = spawn[n]
    info["colliders"] = colliders(bp)
    for c in info["colliders"]:
        if c["type"] == "Mesh":
            r = cooked(c["path"])
            c["cook_result"] = r.get("result")
            cv = r.get("convexes") or []
            c["cooked_hulls"] = len(cv)
            c["cooked_vertices"] = [len(h["vertices"]) for h in cv]
            c["source_vertices"] = len(stage.GetPrimAtPath(c["path"]).GetAttribute("points").Get())
            for k, h in enumerate(cv):
                npz[f"{n}/{c['path'].rsplit('/', 1)[-1]}/{k}/vertices"] = np.array(h["vertices"])
                npz[f"{n}/{c['path'].rsplit('/', 1)[-1]}/{k}/indices"] = np.array(h["indices"])
                npz[f"{n}/{c['path'].rsplit('/', 1)[-1]}/{k}/polygons"] = np.array(
                    [[*p["plane"], p["n"], p["base"]] for p in h["polygons"]])
    report["objects"][n] = info
    print(f"[probe] {n}: contact {info['contact_offsets']} rest {info['rest_offsets']}", flush=True)
report["table_kinematic_copy"] = dict(view_info("/Probe/TableKin"), colliders=colliders("/Probe/TableKin"), size=tsize)
report["table_static_authored"] = colliders("/Push/Table")
report["hand"] = dict(view_info(push["HAND"]), colliders=colliders(push["HAND"]))
try:
    import carb
    s = carb.settings.get_settings()
    report["carb"] = {k: s.get(k) for k in ("/physics/cudaDevice", "/physics/suppressReadback",
                                            "/physics/physxDispatcher", "/persistent/physics/numThreads")}
except Exception as e:                               # noqa: BLE001
    report["carb"] = f"ERROR {e}"
ps = stage.GetPrimAtPath("/PhysicsScene")
report["physics_scene_authored"] = {a.GetName(): str(a.Get()) for a in ps.GetAttributes() if a.HasAuthoredValue()}
json.dump(report, open(os.path.join(args.out, "collider_probe.json"), "w"), indent=1, default=str)
np.savez(os.path.join(args.out, "cooked_hulls.npz"), **npz)
print(f"[probe] wrote {args.out}/collider_probe.json, cooked_hulls.npz ({len(npz) // 3} hulls)", flush=True)
tl.stop()
app.close()
