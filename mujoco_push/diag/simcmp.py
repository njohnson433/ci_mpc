#!/usr/bin/env python3
"""Simulator comparison: dairlib's Drake push_t sim plant vs our MuJoCo scene, on scripted pushes.

The arm / OSC is left out: the pusher is a free sphere (r 0.0195 m, 0.5 kg) held by a stiff PD on its position
(gravity compensated), driven along a straight line at constant speed into the Push-T. Both sims get the same PD
law, evaluated every sim step.

Drake side reproduces examples/sampling_c3/franka_sim.cc: MultibodyPlant(dt = 1e-4) with the defaults of Drake
v1.51.1 (hydroelastic-with-fallback, SAP, lagged approximation), urdf/push_t.sdf (compliant hydroelastic T,
mu_dynamic 0.3), urdf/ground.urdf (mu 1, no hydroelastic props) and the end_effector_full.urdf tip sphere (mu 1).
MuJoCo side copies scene.build_model's options for --preset pusht (dt 1e-3, implicitfast, elliptic cones,
impratio 10, object-ground mu 0.46, pusher-object pair mu 0.42, default solref / solimp).

    PYTHONPATH=<drake>/lib/python3.10/site-packages ~/venvs/mjc3/bin/python diag/simcmp.py --dairlib <dairlib>
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

R_EE = 0.0195
M_EE = 0.5
KP, KD = 5000.0, 2 * np.sqrt(5000.0 * 0.5)
H = 0.02                 # T half height; table top at z = 0
G = 9.81

# (name, start xy of pusher centre, unit direction, speed m/s, duration s); T at origin, yaw 0, COM at (-0.05, 0)
CASES = [
    ("y_through_com", (-0.05, -0.05), (0, 1), 0.05, 2.0),
    ("y_offset_tip", (0.06, -0.05), (0, 1), 0.05, 2.0),
    ("x_stem_end", (0.11, 0.0), (-1, 0), 0.05, 2.0),
    ("x_stem_offset", (0.11, 0.012), (-1, 0), 0.05, 2.0),
    ("y_bar_end", (-0.07, 0.07), (0, -1), 0.05, 2.0),
    ("quasistatic_tip", (0.06, -0.05), (0, 1), 0.01, 6.0),
]


def yaw_of(qwxyz):
    w, x, y, z = qwxyz
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


# ----------------------------------------------------------------------------------------------------------- Drake
def drake_run(dair, start, d, v, T, settle=0.3, force_ramp=None, rec_dt=0.01):
    from pydrake.geometry import ProximityProperties, AddContactMaterial, Sphere
    from pydrake.math import RigidTransform
    from pydrake.multibody.math import SpatialForce
    from pydrake.multibody.parsing import Parser
    from pydrake.multibody.plant import (AddMultibodyPlantSceneGraph, CoulombFriction, ExternallyAppliedSpatialForce)
    from pydrake.multibody.tree import SpatialInertia, UnitInertia
    from pydrake.systems.analysis import Simulator
    from pydrake.systems.framework import DiagramBuilder

    b = DiagramBuilder()
    plant, sg = AddMultibodyPlantSceneGraph(b, 1e-4)
    parser = Parser(plant)
    parser.SetAutoRenaming(True)
    parser.AddModels(os.path.join(dair, "examples/sampling_c3/urdf/ground.urdf"))
    tmod = parser.AddModels(os.path.join(dair, "examples/sampling_c3/urdf/push_t.sdf"))[0]
    plant.WeldFrames(plant.world_frame(), plant.GetFrameByName("ground"), RigidTransform())
    ee = None
    if force_ramp is None:
        ee = plant.AddRigidBody("pusher", plant.AddModelInstance("pusher"), SpatialInertia(M_EE, np.zeros(3), UnitInertia.SolidSphere(R_EE)))
        pp = ProximityProperties()
        AddContactMaterial(friction=CoulombFriction(1.0, 1.0), properties=pp)   # end_effector_full.urdf tip
        plant.RegisterCollisionGeometry(ee, RigidTransform(), Sphere(R_EE), "tip", pp)
    plant.Finalize()
    diagram = b.Build()
    sim = Simulator(diagram)
    ctx = sim.get_mutable_context()
    pc = plant.GetMyMutableContextFromRoot(ctx)
    tb = plant.GetBodyByName("vertical_link")
    plant.SetFreeBodyPose(pc, tb, RigidTransform([0, 0, H]))
    p0 = np.array([start[0], start[1], H])
    if ee is not None:
        plant.SetFreeBodyPose(pc, ee, RigidTransform(p0))
    sim.Initialize()
    port = plant.get_applied_spatial_force_input_port()
    cport = plant.get_contact_results_output_port()
    out = []
    t, h = 0.0, 1e-4
    nrec = int(round(rec_dt / h))
    k = 0
    d3 = np.array([d[0], d[1], 0.0])
    while t < settle + T - 1e-9:
        forces = []
        tt = max(0.0, t - settle)
        if ee is not None:
            X = plant.EvalBodyPoseInWorld(pc, ee)
            V = plant.EvalBodySpatialVelocityInWorld(pc, ee)
            pd = p0 + d3 * v * tt
            vd = d3 * v if t >= settle else np.zeros(3)
            f = KP * (pd - X.translation()) + KD * (vd - V.translational()) + np.array([0, 0, M_EE * G])
            tau = -0.01 * V.rotational()
            e = ExternallyAppliedSpatialForce()
            e.body_index = ee.index()
            e.F_Bq_W = SpatialForce(tau, f)
            forces.append(e)
        else:
            fx = force_ramp * tt
            e = ExternallyAppliedSpatialForce()
            e.body_index = tb.index()
            e.p_BoBq_B = np.array([-0.05, 0, 0])          # T COM
            e.F_Bq_W = SpatialForce(np.zeros(3), np.array([fx, 0, 0]))
            forces.append(e)
        port.FixValue(pc, forces)
        if k % nrec == 0:
            Xo = plant.EvalBodyPoseInWorld(pc, tb)
            q = Xo.rotation().ToQuaternion()
            cr = cport.Eval(pc)
            fc = np.zeros(3)
            n_pp, n_hy = cr.num_point_pair_contacts(), cr.num_hydroelastic_contacts()
            for i in range(n_pp):
                info = cr.point_pair_contact_info(i)
                bodies = {info.bodyA_index(), info.bodyB_index()}
                if ee is not None and ee.index() in bodies:
                    s = 1.0 if info.bodyB_index() == ee.index() else -1.0   # force on B
                    fc += -s * info.contact_force()                          # force on the T (pusher pushes)
            pe = plant.EvalBodyPoseInWorld(pc, ee).translation() if ee is not None else np.zeros(3)
            # COM xy: link frame origin + R (-0.05, 0, 0)
            com = Xo.translation() + Xo.rotation().matrix() @ np.array([-0.05, 0, 0])
            out.append([tt, *com[:2], Xo.translation()[2], yaw_of([q.w(), q.x(), q.y(), q.z()]),
                        *fc[:2], np.linalg.norm(fc[:2]), *pe[:2], n_pp, n_hy])
        sim.AdvanceTo(t + h)
        t += h
        k += 1
    return np.array(out)


# ---------------------------------------------------------------------------------------------------------- MuJoCo
def mujoco_model(with_pusher=True):
    import mujoco
    from scene import make_object

    o = make_object("pusht", mass=1.0)
    o.mu_ground, o.mu_ee = 0.46, 0.42           # PUSHT_DEFAULTS
    spec = mujoco.MjSpec()
    spec.option.timestep = 0.001
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.impratio = 10.0
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    wb = spec.worldbody
    table = wb.add_geom()
    table.name = "table"
    table.type = mujoco.mjtGeom.mjGEOM_PLANE
    table.size = [1.2, 1.2, 0.05]
    table.friction = [1.0, 0.005, 0.0001]
    body = wb.add_body()
    body.name = "object"
    body.pos = [0, 0, o.half_height]
    body.add_freejoint()
    for i, p in enumerate(o.parts):
        g = body.add_geom()
        g.name = f"object_{i}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = list(p.size)
        g.pos = list(p.pos)
        g.mass = o.mass / len(o.parts)
        g.friction = [o.mu_ground, 0.005, 0.0001]
        g.priority = 1
    if with_pusher:
        ee = wb.add_body()
        ee.name = "pusher"
        ee.add_freejoint()
        tip = ee.add_geom()
        tip.name = "pusher_tip"
        tip.type = mujoco.mjtGeom.mjGEOM_SPHERE
        tip.size = [R_EE, 0, 0]
        tip.mass = M_EE
        tip.friction = [o.mu_ee, 0.005, 0.0001]
        for i in range(len(o.parts)):
            pr = spec.add_pair()
            pr.geomname1 = "pusher_tip"
            pr.geomname2 = f"object_{i}"
            pr.condim = 3
            pr.friction = [o.mu_ee, o.mu_ee, 0.005, 0.0001, 0.0001]
    return spec.compile()


def mujoco_run(start, d, v, T, settle=0.3, force_ramp=None, rec_dt=0.01):
    import mujoco

    m = mujoco_model(with_pusher=force_ramp is None)
    dd = mujoco.MjData(m)
    ob = m.body("object").id
    p0 = np.array([start[0], start[1], H])
    if force_ramp is None:
        eb = m.body("pusher").id
        ja = m.joint(1).qposadr[0]
        dd.qpos[ja:ja + 3] = p0
        dd.qpos[ja + 3:ja + 7] = [1, 0, 0, 0]
        tip = m.geom("pusher_tip").id
        jv = m.joint(1).dofadr[0]
    mujoco.mj_forward(m, dd)
    h = m.opt.timestep
    nrec = int(round(rec_dt / h))
    d3 = np.array([d[0], d[1], 0.0])
    out = []
    k = 0
    f6 = np.zeros(6)
    while dd.time < settle + T - 1e-9:
        tt = max(0.0, dd.time - settle)
        dd.xfrc_applied[:] = 0
        if force_ramp is None:
            pd = p0 + d3 * v * tt
            vd = d3 * v if dd.time >= settle else np.zeros(3)
            pe, ve = dd.xpos[eb], dd.qvel[jv:jv + 3]
            dd.xfrc_applied[eb, :3] = KP * (pd - pe) + KD * (vd - ve) + np.array([0, 0, M_EE * G])
            dd.xfrc_applied[eb, 3:] = -0.01 * dd.qvel[jv + 3:jv + 6]
        else:
            R = dd.xmat[ob].reshape(3, 3)
            com = dd.xipos[ob]
            dd.xfrc_applied[ob, :3] = [force_ramp * tt, 0, 0]   # xfrc acts at the body COM
        if k % nrec == 0:
            q = dd.xquat[ob]
            fc = np.zeros(3)
            for i in range(dd.ncon):
                c = dd.contact[i]
                if force_ramp is None and tip in (c.geom1, c.geom2):
                    mujoco.mj_contactForce(m, dd, i, f6)
                    fw = c.frame.reshape(3, 3).T @ f6[:3]        # force on geom2 in world
                    fc += fw if c.geom2 != tip else -fw
            com = dd.xipos[ob]
            pe = dd.xpos[eb] if force_ramp is None else np.zeros(3)
            out.append([tt, *com[:2], dd.xpos[ob][2], yaw_of(q), *fc[:2], np.linalg.norm(fc[:2]), *pe[:2],
                        dd.ncon, 0])
        mujoco.mj_step(m, dd)
        k += 1
    return np.array(out)


# --------------------------------------------------------------------------------------------------------- analysis
def summarize(name, r):
    t, x, y, yaw, fn = r[:, 0], r[:, 1], r[:, 2], r[:, 4], r[:, 7]
    x0, y0, yaw0 = x[0], y[0], yaw[0]
    spd = np.hypot(np.gradient(x, t + 1e-12 * np.arange(len(t))), np.gradient(y, t + 1e-12 * np.arange(len(t))))
    tc = t[np.argmax(fn > 0.05)] if (fn > 0.05).any() else np.nan
    mv = np.hypot(x - x0, y - y0) > 0.001
    tm = t[np.argmax(mv)] if mv.any() else np.nan
    c = fn > 0.05
    return dict(name=name, dxy_mm=1000 * np.hypot(x[-1] - x0, y[-1] - y0), dx_mm=1000 * (x[-1] - x0),
                dy_mm=1000 * (y[-1] - y0), dyaw_deg=np.degrees(np.unwrap(yaw)[-1] - yaw0),
                t_contact=tc, t_move1mm=tm, f_mean=fn[c].mean() if c.any() else 0.0,
                f_max=fn.max(), f_std=fn[c].std() if c.any() else 0.0, dz_mm=1000 * (r[:, 3].max() - r[0, 3]),
                ncon=r[:, 10].mean(), nhy=r[:, 11].max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dairlib", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "simcmp"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for name, s, d, v, T in CASES:
        rd = drake_run(a.dairlib, s, d, v, T)
        rm = mujoco_run(s, d, v, T)
        np.save(os.path.join(a.out, f"{name}_drake.npy"), rd)
        np.save(os.path.join(a.out, f"{name}_mujoco.npy"), rm)
        for sim, r in (("drake", rd), ("mujoco", rm)):
            rows.append((sim, summarize(name, r)))
            print(sim, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1][1].items()}, flush=True)
    # breakaway: horizontal force on the T COM ramped at 2 N/s, no pusher
    for sim in ("drake", "mujoco"):
        r = drake_run(a.dairlib, (0, 0), (1, 0), 0, 4.0, force_ramp=2.0, rec_dt=0.005) if sim == "drake" else \
            mujoco_run((0, 0), (1, 0), 0, 4.0, force_ramp=2.0, rec_dt=0.005)
        np.save(os.path.join(a.out, f"breakaway_{sim}.npy"), r)
        t, x = r[:, 0], r[:, 1] - r[0, 1]
        for thr in (1e-5, 1e-4, 1e-3):
            i = np.argmax(np.abs(x) > thr)
            print(f"breakaway {sim}: |dx|>{thr*1000:g} mm at F = {2.0 * t[i]:.3f} N" if (np.abs(x) > thr).any()
                  else f"breakaway {sim}: never > {thr}")
        i3 = np.argmin(np.abs(t - 2.0))
        print(f"  creep at F = 4.0 N (mu m g = {0.4615 * G:.3f} N drake / {0.46 * G:.3f} mujoco): "
              f"{1000 * x[i3]:.4f} mm, z {1000*(r[i3,3]-H):.3f} mm")


if __name__ == "__main__":
    main()
