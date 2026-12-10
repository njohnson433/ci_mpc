#!/usr/bin/env python3
"""Per-body physics diff, vec scene (env_0) vs a reference run's physics_settings.json: body / collider / material
attributes (step_logger.physics_settings, poses and velocities excluded), every collider's bound physics material, and the
runtime mass / COM / inertia PhysX computed for the pins. The scene-level diff (S1VecScene.match_scene) covers only the
PhysicsScene attributes.

    VEC_ENV_OVERRIDE='{...}' OMNI_KIT_ACCEPT_EULA=YES ~/IsaacLab/.venv/bin/python scripts/vec_env/diag_bodies.py \
        --ref <run> --config OS_decS_nut_m8 --scene 0
"""
import os as _os
import sys as _sys
_ENV = {"OPENBLAS_CORETYPE": "Haswell", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
if any(_os.environ.get(k) != v for k, v in _ENV.items()):
    _os.environ.update(_ENV)
    _os.execv(_sys.executable, [_sys.executable] + _sys.argv)
import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402

from isaaclab.app import AppLauncher  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ref", required=True)
ap.add_argument("--config", required=True)
ap.add_argument("--scene", type=int, default=0)
AppLauncher.add_app_launcher_args(ap)
a = ap.parse_args()
a.headless = True
app = AppLauncher(a).app

import isaaclab.sim as sim_utils  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s1_vec_scene import S1VecScene  # noqa: E402
from step_logger import physics_settings  # noqa: E402

SKIP = ("physics:velocity", "physics:angularVelocity")


def bound(stage, prefix=""):
    from pxr import UsdPhysics, UsdShade
    out = {}
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.CollisionAPI):
            path = str(p.GetPath())
            if prefix and not path.startswith(prefix):
                continue
            m, _ = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial("physics")
            out[path[len(prefix):]] = str(m.GetPath()) if m else None
    return out


def main():
    ref = os.path.expanduser(a.ref)
    R = json.load(open(os.path.join(ref, "physics_settings.json")))
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 240.0, device="cuda:0"))
    sc = S1VecScene(sim, 1, config=a.config, scene=a.scene, ref_settings=os.path.join(ref, "physics_settings.json"),
                    stacked=True)
    sim.reset()
    sc.post_reset()
    V = physics_settings(sc.stage)
    pre = "/World/envs/env_0"
    rep = {}
    for sec in ("bodies", "colliders", "materials"):
        vv = {k[len(pre):]: v for k, v in V[sec].items() if k.startswith(pre)}
        rr = {k: v for k, v in R[sec].items() if k.startswith("/Push")}
        vv = {k: v for k, v in vv.items() if k.startswith("/Push")}
        d = {}
        for k in sorted(set(rr) | set(vv)):
            if k not in vv or k not in rr:
                d[k] = "only in " + ("ref" if k in rr else "vec")
                continue
            dd = {n: (rr[k].get(n), vv[k].get(n)) for n in set(rr[k]) | set(vv[k])
                  if n not in SKIP and rr[k].get(n) != vv[k].get(n)}
            if dd:
                d[k] = dd
        rep[sec] = d
    # materials by path are under /Push too; physics material bound to each collider (vec)
    bv = bound(sc.stage, pre)
    rep["bound_material_vec"] = {k: v for k, v in bv.items() if k.startswith("/Push") or "rod" in k.lower()
                                 or "pusher" in k.lower() or "Rod" in k}
    mats = {}
    for m in set(v for v in bv.values() if v):
        pr = sc.stage.GetPrimAtPath(m)
        mats[m] = {a_.GetName(): a_.Get() for a_ in pr.GetAttributes() if a_.GetName().startswith(("physics", "physx"))}
    rep["bound_material_props"] = mats
    from s1_vec_scene import author_template, pipeline_env   # the pipeline's own authored stage (no env copy)
    rep["bound_material_template_note"] = "template bindings below (single stage as push_scene authors it)"
    rv = sc.sv.create_rigid_body_view(f"{pre}/Push/Slider")
    import torch  # noqa: E402
    T_ = lambda x: torch.as_tensor(x).tolist() if not hasattr(x, "numpy") else x.numpy().tolist()   # noqa: E731
    rep["runtime_slider"] = dict(mass=T_(rv.get_masses()), com=T_(rv.get_coms()),
                                 inertia=T_(rv.get_inertias()))
    # runtime per-shape offsets as PhysX resolved them (auto when physxCollision:* is unauthored): slider pieces, the
    # rod (on the hand link), the table
    rep["runtime_offsets"] = {}
    from s1_vec_scene import HAND_REL
    for nm, pat in (("slider", f"{pre}/Push/Slider"), ("hand", f"{pre}/{HAND_REL}"), ("table", f"{pre}/Push/Table")):
        try:
            v_ = sc.sv.create_rigid_body_view(pat)
            rep["runtime_offsets"][nm] = dict(contact=T_(v_.get_contact_offsets()), rest=T_(v_.get_rest_offsets()),
                                              masses=T_(v_.get_masses()))
        except Exception as e:  # noqa: BLE001
            rep["runtime_offsets"][nm] = repr(e)
    try:
        rep["runtime_offsets"]["robot_links"] = dict(contact=T_(sc.art.get_contact_offsets()),
                                                    rest=T_(sc.art.get_rest_offsets()), links=sc.link_names)
    except Exception as e:  # noqa: BLE001
        rep["runtime_offsets"]["robot_links"] = repr(e)
    print("DIAG " + json.dumps(rep, indent=1, default=str), flush=True)
    app.close()


if __name__ == "__main__":
    main()
