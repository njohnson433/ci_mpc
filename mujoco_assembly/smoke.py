#!/usr/bin/env python3
"""Smoke test of the assembly scenes (no robot: the peg hangs from a soft-welded mocap hand that descends).

    ~/venvs/mjc3/bin/python -m mujoco_assembly.smoke            # all peg / hole tasks + nut / bolt
    ~/venvs/mjc3/bin/python -m mujoco_assembly.smoke industreal_round_8mm

Per peg / hole task:
  geom    wedges convex, union area = plate - hole (exact decomposition)
  aligned peg centred: tip must reach the bore bottom (within 0.5 mm)
  offset  peg offset by clearance + 1 mm: max penetration < 100 um and the tip not below half the bore depth
          (the compliant peg may tilt and catch the bore edge: physical, not tunnelling)
  yaw5    rect only, peg yawed 5 deg: must jam on the top face
and reports the deepest contact penetration and the CPU cost per step.
"""
from __future__ import annotations

import math
import sys
import time

import mujoco
import numpy as np

from . import geometry as G
from .catalog import PEG_HOLES
from .tasks import hole_outline, nut_bolt_scene, peg_hole_scene

SPEED = 0.02        # hand descent [m/s]
PUSH = 0.003        # hand target below the bore bottom [m] (weld pulls the peg down: ~ press force)


def geom_check(t, half=0.02):
    hole = hole_outline(t)
    w = G.plate_wedges(hole, half)
    ok_convex = all(G.is_convex(p) for p in w)
    err = abs(G.union_area(w) - ((2 * half) ** 2 - G.polygon_area(hole)))
    return ok_convex and err < 1e-12, len(w), err


def run_descent(t, dxy=(0.0, 0.0), yaw=0.0, max_t=2.0):
    z0 = t.plate_height + 0.005
    s = peg_hole_scene(t.name, peg_pos=(dxy[0], dxy[1], z0))
    if yaw:
        q = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        s.body("peg").quat = q
        s.body("hand").quat = q
    m = s.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    tip = m.site("peg_tip").id
    bottom = m.site("hole_bottom").id
    top = m.site("hole_top").id
    grasp = 0.04
    z_target = d.site_xpos[bottom][2] - PUSH
    pen = 0.0
    n = int(max_t / m.opt.timestep)
    t0 = time.time()
    for k in range(n):
        zt = max(z_target, z0 - SPEED * k * m.opt.timestep)
        d.mocap_pos[0] = [dxy[0], dxy[1], zt + grasp]
        mujoco.mj_step(m, d)
        if d.ncon:
            pen = min(pen, float(d.contact.dist[:d.ncon].min()))
    ms = (time.time() - t0) / n * 1e3
    tip_z = d.site_xpos[tip][2]
    return dict(below_top=d.site_xpos[top][2] - tip_z, above_bottom=tip_z - d.site_xpos[bottom][2],
                pen_um=-pen * 1e6, ms=ms, ngeom=m.ngeom)


def check_peg_hole(name):
    t = PEG_HOLES[name]
    gok, nw, aerr = geom_check(t)
    a = run_descent(t)
    off = t.radial_clearance + 0.001
    o = run_descent(t, dxy=(off, 0.0))
    res = {"geom": gok, "aligned": a["above_bottom"] < 5e-4,
           # no tunnelling: shallow contacts, and the tip may tilt into the bore edge but not sink in
           "offset": max(a["pen_um"], o["pen_um"]) < 100 and o["below_top"] < t.bore_depth / 2}
    line = (f"{name:28s} clr {t.radial_clearance*1e6:5.0f}um wedges {nw:3d} | aligned tip "
            f"{a['above_bottom']*1e3:+6.2f} mm above bottom | offset {off*1e3:.2f} mm: {o['below_top']*1e3:+6.2f} mm "
            f"below top | pen {max(a['pen_um'], o['pen_um']):5.1f} um | {a['ms']:.3f} ms/step")
    if t.shape == "rect":
        y = run_descent(t, yaw=math.radians(5))
        res["yaw5"] = y["below_top"] < 2e-4
        line += f" | yaw5 {y['below_top']*1e3:+.2f} mm"
    bad = [k for k, v in res.items() if not v]
    print(("PASS " if not bad else "FAIL ") + line + (f"  <- {bad}" if bad else ""), flush=True)
    return not bad


def check_nut_bolt(sim_t=1.0):
    s = nut_bolt_scene()
    m = s.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    nut = m.body("nb_nut").id
    z0 = d.xpos[nut][2]
    t0 = time.time()
    n = int(sim_t / m.opt.timestep)
    for _ in range(n):
        mujoco.mj_step(m, d)
    ms = (time.time() - t0) / n * 1e3
    dz = d.xpos[nut][2] - z0
    # resting on the thread: must neither fall through nor fly off
    ok = abs(dz) < 0.003 and np.all(np.isfinite(d.qpos))
    print(f"{'PASS' if ok else 'FAIL'} factory_nut_bolt_m16 ngeom {m.ngeom} | nut dz {dz*1e3:+.2f} mm after "
          f"{sim_t:.1f} s free | {ms:.3f} ms/step", flush=True)
    return ok


def main(argv):
    names = argv or list(PEG_HOLES) + ["factory_nut_bolt_m16"]
    ok = True
    for n in names:
        ok &= check_nut_bolt() if n == "factory_nut_bolt_m16" else check_peg_hole(n)
    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
