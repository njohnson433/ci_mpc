#!/usr/bin/env python3
"""Scripted cube push / impact physics checks in the single-env push scene (user 2026-12-11: vec reports 15-35 % tipped
attempts for cubes < 1 kg; is that physics or a sim artifact?). Same scene build as collider_probe.py / the C3+ runs
(fr3_scene.usd, push_scene.add_objects: cube_wood colliders, table mu 0.46 average, explicit S1 offsets), but the pusher
is a KINEMATIC copy of the C3+ rod (capsule r 3.184 mm, PusherMaterial mu 0.2 "min", contact offset 0.3406 mm) driven
on a scripted straight line, so the result does not depend on the arm / impedance controller. One cube per trial, all
trials in one scene (far apart), stepped 1 / 240 s per physics step (omni.physx update_simulation, no rendering).

Trials (cube yaw 0, pushed along +y through its centre unless 'off'):
  push   : rod tip at z_tip above the table, starts `gap` before the face, 0.05 m/s for 100 mm, then holds
  impact : the same at 0.10 m/s (C3+ repositioning speed), 10 mm past first contact, then stops dead and holds
  short  : pusher = sphere r 3.184 mm at z_tip only (no rod above it: no contact at the cube's top edge)
Outputs: DIR/cube_push_probe.json (per trial: tilt max / time / final, tipped (> 0.3 rad), COM lift, travel, yaw) and
DIR/cube_push_probe.npz (time series).

    scripts/isaac_ros.sh --python scripts/isaac/cube_push_probe.py --out DIR
"""
import argparse
import json
import math
import os
import runpy
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--scene", default="/home/njohnson/ci_mpc_assets/fr3_scene.usd")
ap.add_argument("--hold", type=float, default=1.5, help="seconds simulated after the pusher stops")
args, _extra = ap.parse_known_args()
os.makedirs(args.out, exist_ok=True)

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "disable_viewport_updates": True})

import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "ci_mpc_planner"))
from ci_mpc_planner.c3plus import object_set as OS  # noqa: E402

ROD = (0.003184, 0.12, 0.2769)
os.environ["PUSH_ROD"] = ",".join(map(str, ROD))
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

DT = 1.0 / 240
ZP = OS.z_push("cube_wood")                                  # 20 mm: the C3+ push height of the cube
# (name, mode, mass kg, z_tip m, pusher, lateral offset m)
TRIALS = [("push_5g", "push", 0.005, ZP, "rod", 0.0), ("push_50g", "push", 0.050, ZP, "rod", 0.0),
          ("push_1kg", "push", 1.0, ZP, "rod", 0.0), ("impact_5g", "impact", 0.005, ZP, "rod", 0.0),
          ("impact_50g", "impact", 0.050, ZP, "rod", 0.0), ("impact_1kg", "impact", 1.0, ZP, "rod", 0.0),
          ("push_5g_short", "push", 0.005, ZP, "short", 0.0), ("impact_5g_short", "impact", 0.005, ZP, "short", 0.0),
          ("push_5g_tip8", "push", 0.005, 0.008, "rod", 0.0), ("impact_5g_tip8", "impact", 0.005, 0.008, "rod", 0.0),
          ("push_5g_off15", "push", 0.005, ZP, "rod", 0.015), ("impact_22g", "impact", 0.0226, ZP, "rod", 0.0)]
SLOTS = [(x, y) for x in (0.40, 0.60, 0.80) for y in (-0.50, -0.20, 0.10, 0.40)]
V = {"push": 0.05, "impact": 0.10}
GAP = 0.015                                                  # pusher surface to cube face at start
HALF = 0.020

cl = ";".join(f"os_cube_wood:{SLOTS[i][0]},{SLOTS[i][1]},0:{t[2]}" for i, t in enumerate(TRIALS[1:], 1))
push["add_objects"](stage, size=[0.05, 0.05, 0.05], yaw_deg=0.0, xy=list(SLOTS[0]), pusher_kind="rod",
                    mass=TRIALS[0][2], mu_table=0.46, mu_pusher=0.2, table_xy=(1.0, 1.4), obj_kind="os_cube_wood",
                    clutter=cl)
bodies = [push["SLIDER_PATH"]] + [f"/Push/Clutter{i}" for i in range(len(TRIALS) - 1)]
top = push["TABLE_CENTER"][2] + push["TABLE_SIZE"][2] / 2
oc = OS.collider_offsets()["pusher_rod"]
pmat = stage.GetPrimAtPath("/Push/PusherMaterial")
from pxr import UsdShade  # noqa: E402

pushers = []
for i, (name, mode, m, zt, kind, off) in enumerate(TRIALS):
    x, y = SLOTS[i]
    path = f"/Probe/Pusher{i}"
    xf = UsdGeom.Xform.Define(stage, path)
    rb = UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim())
    rb.CreateKinematicEnabledAttr(True)
    if kind == "rod":
        g = UsdGeom.Capsule.Define(stage, path + "/geom")
        g.CreateAxisAttr("Z")
        g.CreateRadiusAttr(ROD[0])
        L = ROD[2] - ROD[1]
        g.CreateHeightAttr(L - 2 * ROD[0])
        zc = top + zt + L / 2                                # capsule tip (lowest point) at z_tip above the table
    else:
        g = UsdGeom.Sphere.Define(stage, path + "/geom")
        g.CreateRadiusAttr(ROD[0])
        zc = top + zt + ROD[0]
    UsdPhysics.CollisionAPI.Apply(g.GetPrim())
    api = PhysxSchema.PhysxCollisionAPI.Apply(g.GetPrim())
    api.CreateContactOffsetAttr().Set(float(oc["contact_offset"]))
    api.CreateRestOffsetAttr().Set(float(oc["rest_offset"]))
    UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(UsdShade.Material(pmat), UsdShade.Tokens.weakerThanDescendants,
                                                        "physics")
    y0 = y - HALF - GAP - ROD[0]
    op = xf.AddTranslateOp()
    op.Set(Gf.Vec3d(x + off, y0, zc))
    pushers.append(dict(op=op, x=x + off, y0=y0, z=zc, v=V[mode], mode=mode))

tl = omni.timeline.get_timeline_interface()
tl.play()
app.update()
tl.pause()
from omni.physx import get_physx_interface  # noqa: E402
import omni.physics.tensors as tensors  # noqa: E402

px = get_physx_interface()
t = 0.0
for _ in range(240):                                          # settle 1 s
    px.update_simulation(DT, t)
    t += DT
sv = tensors.create_simulation_view("numpy", stage_id=omni.usd.get_context().get_stage_id())
sv.set_subspace_roots("/")
views = [sv.create_rigid_body_view(b) for b in bodies]


def state():
    T = np.array([v.get_transforms()[0] for v in views], float)          # x y z qx qy qz qw
    Vv = np.array([v.get_velocities()[0] for v in views], float)
    return T, Vv


def tilt(q):                                                  # angle body z <-> world z
    x, y, z, w = q
    return math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y))))


T0, _ = state()
travel = {"push": GAP + ROD[0] * 0 + 0.100, "impact": GAP + 0.010}
t_move = max(travel[p["mode"]] / p["v"] for p in pushers)
n = int((t_move + args.hold) / DT)
rec_T, rec_V, rec_p = [], [], []
for k in range(n):
    tk = k * DT
    ys = []
    for p in pushers:
        s = min(p["v"] * tk, travel[p["mode"]])
        p["op"].Set(Gf.Vec3d(p["x"], p["y0"] + s, p["z"]))
        ys.append(p["y0"] + s)
    px.update_simulation(DT, t)
    t += DT
    Tk, Vk = state()
    rec_T.append(Tk)
    rec_V.append(Vk)
    rec_p.append(ys)
RT, RV, RP = np.array(rec_T), np.array(rec_V), np.array(rec_p)
time = np.arange(n) * DT
out = dict(scene=args.scene, dt=DT, z_push=ZP, gap=GAP, travel=travel, trials={})
for i, (name, mode, m, zt, kind, off) in enumerate(TRIALS):
    tl_ = np.array([tilt(q) for q in RT[:, i, 3:7]])
    d = np.linalg.norm(RT[:, i, :2] - T0[i, :2], axis=1)
    moved = np.nonzero(d > 2e-4)[0]
    t0 = float(time[moved[0]]) if len(moved) else None
    km = int(np.argmax(tl_))
    yaw = [2 * math.atan2(q[2], q[3]) for q in RT[:, i, 3:7]]
    out["trials"][name] = dict(
        mode=mode, mass_kg=m, z_tip_mm=zt * 1e3, pusher=kind, offset_mm=off * 1e3, speed=pushers[i]["v"],
        settle_tilt_deg=math.degrees(tilt(T0[i, 3:7])), first_move_s=t0, tilt_max_deg=math.degrees(tl_[km]),
        t_tilt_max_after_contact_s=None if t0 is None else float(time[km] - t0),
        tilt_final_deg=math.degrees(tl_[-1]), tipped_final=bool(tl_[-1] > 0.3), tipped_ever=bool(tl_.max() > 0.3),
        com_lift_max_mm=float((RT[:, i, 2] - T0[i, 2]).max() * 1e3), travel_mm=float(d[-1] * 1e3),
        yaw_change_deg=math.degrees((yaw[-1] - yaw[0] + math.pi) % (2 * math.pi) - math.pi),
        v_max=float(np.linalg.norm(RV[:, i, :3], axis=1).max()), w_max=float(np.linalg.norm(RV[:, i, 3:], axis=1).max()))
    print(f"[cube] {name}: " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                                           for k, v in out["trials"][name].items()}), flush=True)
json.dump(out, open(os.path.join(args.out, "cube_push_probe.json"), "w"), indent=1)
np.savez(os.path.join(args.out, "cube_push_probe.npz"), time=time, T=RT, V=RV, pusher_y=RP, T0=T0,
         names=np.array([t_[0] for t_ in TRIALS]))
print(f"[cube] wrote {args.out}", flush=True)
app.close()
