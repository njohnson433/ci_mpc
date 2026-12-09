"""Per-physics-step ground-truth log of the ros2_control Isaac pipeline (vec_env reference runs, rec_sim.py).

Loaded by rec_sim.py when VEC_STEP_LOG=<dir> is set. After every physics step (post-step callback) it records
  step index, timeline time, all DOF positions / velocities / actuation forces (= the controller's last effort command),
  the hand body pose, every pin's pose and velocities (slider + PUSH_CLUTTER bodies, declutter index order);
and from the PhysX contact reports (needs PhysxContactReportAPI on the pins: set PUSH_CONTACT_LOG) every rod-pin
contact: step, pin index, summed normal impulse, number of points. At start it dumps the effective physics settings
(PhysicsScene attributes incl. schema fallbacks, per-body solver iterations, collider offsets, /physics carb settings)
to <dir>/physics_settings.json, the reference for the vectorized env. save() writes <dir>/steps.npz.
"""
import json
import os

import numpy as np

ROOT = "/fr3/Geometry/base/fr3_link0"
HAND = ("/fr3/Geometry/base/fr3_link0/fr3_link1/fr3_link2/fr3_link3/fr3_link4/fr3_link5/fr3_link6/fr3_link7/"
        "fr3_link8/fr3_hand")


def _attrs(prim):
    out = {}
    for a in prim.GetAttributes():
        n = a.GetName()
        if not (n.startswith("physx") or n.startswith("physics")):
            continue
        try:
            v = a.Get()
        except Exception:  # noqa: BLE001
            continue
        if v is None:
            continue
        out[n] = v if isinstance(v, (bool, int, float, str)) else str(v)
    return out


def physics_settings(stage):
    """Effective physics settings of the stage (authored values + schema fallbacks of the applied APIs)."""
    import carb
    from pxr import Usd, UsdPhysics

    res = {"scenes": {}, "articulations": {}, "bodies": {}, "colliders": {}, "materials": {}, "carb": {}}
    for p in stage.Traverse():
        path = str(p.GetPath())
        if p.IsA(UsdPhysics.Scene):     # authored values + the PhysxSceneAPI fallbacks (stage left unchanged)
            res["scenes"][path] = dict(authored=_attrs(p), applied=list(p.GetAppliedSchemas()))
        if p.HasAPI(UsdPhysics.ArticulationRootAPI):
            res["articulations"][path] = _attrs(p)
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            res["bodies"][path] = _attrs(p)
        if p.HasAPI(UsdPhysics.CollisionAPI):
            res["colliders"][path] = _attrs(p)
        if p.HasAPI(UsdPhysics.MaterialAPI):
            res["materials"][path] = _attrs(p)
    reg = Usd.SchemaRegistry()
    for api in ("PhysxSceneAPI", "PhysxRigidBodyAPI", "PhysxArticulationAPI", "PhysxCollisionAPI"):
        d = reg.FindAppliedAPIPrimDefinition(api)
        if d:
            res.setdefault("fallbacks", {})[api] = {n: str(d.GetAttributeFallbackValue(n))
                                                    for n in d.GetPropertyNames()}
    s = carb.settings.get_settings()
    for k in ("/physics/physxDispatcher", "/physics/suppressReadback", "/physics/useFastCache", "/physics/numThreads",
              "/physics/updateToUsd", "/physics/updateVelocitiesToUsd", "/physics/fabricEnabled",
              "/persistent/physics/numThreads", "/physics/disableContactProcessing", "/physics/autoPopupSimulationOutputWindow"):
        try:
            res["carb"][k] = s.get(k)
        except Exception:  # noqa: BLE001
            pass
    return res


class StepLogger:
    def __init__(self, out_dir, stage, timeline, push_lib):
        import omni.physx
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from pxr import PhysicsSchemaTools

        self.dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.timeline = timeline
        self.art = Articulation(ROOT)
        self.dof_names = list(self.art.dof_names)
        self.hand = RigidPrim(HAND)
        self.pin_paths = [push_lib["SLIDER_PATH"]] + [c[1] for c in push_lib["CLUTTER"]]
        self.pins = RigidPrim(self.pin_paths)
        self.rows = {k: [] for k in ("step", "t", "q", "dq", "tau", "hand", "pins", "pins_v")}
        self.contacts = []          # (step, pin, normal impulse sum, n points)
        self.k = 0
        self._to_path = PhysicsSchemaTools.intToSdfPath
        json.dump(dict(physics_settings(stage), dof_names=self.dof_names, pins=self.pin_paths),
                  open(os.path.join(out_dir, "physics_settings.json"), "w"), indent=1, default=str)
        self.step_sub = omni.physx.get_physx_interface().subscribe_physics_on_step_events(
            self._on_step, pre_step=False, order=100)
        self.contact_sub = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self._on_contacts)
        print(f"[sim] vec_env step log -> {out_dir} ({len(self.pin_paths)} pins, dofs {self.dof_names})", flush=True)

    def _on_step(self, _dt):
        r = self.rows
        r["step"].append(self.k)
        r["t"].append(float(self.timeline.get_current_time()))
        r["q"].append(self.art.get_dof_positions().numpy()[0].copy())
        r["dq"].append(self.art.get_dof_velocities().numpy()[0].copy())
        r["tau"].append(self.art.get_dof_efforts().numpy()[0].copy())
        hp, hq = self.hand.get_world_poses()
        r["hand"].append(np.r_[hp.numpy()[0], hq.numpy()[0]])
        pp, pq = self.pins.get_world_poses()
        r["pins"].append(np.c_[pp.numpy(), pq.numpy()])
        lv, av = self.pins.get_velocities()
        r["pins_v"].append(np.c_[lv.numpy(), av.numpy()])
        self.k += 1

    def _on_contacts(self, headers, data):
        for h in headers:
            c0, c1 = str(self._to_path(h.collider0)), str(self._to_path(h.collider1))
            a0, a1 = str(self._to_path(h.actor0)), str(self._to_path(h.actor1))
            if "pusher_rod" in c0:
                other = a1
            elif "pusher_rod" in c1:
                other = a0
            else:
                continue
            pin = next((i for i, p in enumerate(self.pin_paths) if other.startswith(p)), -1)
            if pin < 0:
                continue
            imp, n = 0.0, 0
            for i in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                c = data[i]
                imp += abs(float(np.dot(np.asarray(c.impulse), np.asarray(c.normal))))
                n += 1
            self.contacts.append((self.k, pin, imp, n, int(h.type)))

    def save(self):
        out = {k: np.asarray(v) for k, v in self.rows.items()}
        out["contacts"] = np.asarray(self.contacts, float).reshape(-1, 5)
        out["dof_names"] = np.asarray(self.dof_names)
        np.savez_compressed(os.path.join(self.dir, "steps.npz"), **out)
        print(f"[sim] vec_env step log: {self.k} steps, {len(self.contacts)} rod-pin contact records saved", flush=True)
