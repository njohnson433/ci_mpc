"""Vectorized S1 pin-push scene (vec_env spike): N copies of the ros2_control pipeline's scene in one Isaac Lab
process (GPU PhysX, TGS, 240 Hz), FR3 + screwdriver rod + camera bracket + table + pins.

The scene is NOT re-modelled: env_0 is authored by the pipeline's own functions on an in-memory stage, exactly as
headless_impedance_sim.py does for one run:
  /fr3 = reference to ~/ci_mpc_assets/fr3_scene.usd</fr3> (physx variant, armature + joint friction of prepare_scene),
  wrist_camera.add_mount_cameras(CAMERA_CONFIG)  (bracket colliders + mass, 3 mm hand spacer; no render products),
  push_scene.add_objects(...)                    (table, materials, rod on fr3_hand, slider pin + PUSH_CLUTTER pins),
with the environment of c3plus_batch.py for <config> / scene (PUSH_*, CAMERA_*). The flattened /fr3 and /Push trees are
copied to /World/envs/env_i/{fr3,Push} (path references rewritten), env origins on a grid. Physics scene attributes are
then set to the reference run's effective values (physics_settings.json of a record_ref.py run) and diffed.

Coordinates: everything the API returns / takes is ENV-LOCAL (= the pipeline's world frame, robot base at 0).
Quaternions in the API: x y z w (PhysX tensor order).
"""
from __future__ import annotations

import json
import math
import os
import runpy
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ISAAC = os.path.join(ROOT, "scripts", "isaac")
SCENE_USD = "/home/njohnson/ci_mpc_assets/fr3_scene.usd"
ART_ROOT = "fr3/Geometry/base/fr3_link0"
HAND_REL = ("fr3/Geometry/base/fr3_link0/fr3_link1/fr3_link2/fr3_link3/fr3_link4/fr3_link5/fr3_link6/fr3_link7/"
            "fr3_link8/fr3_hand")
# dynamics-relevant PhysicsScene attributes copied from the reference run (capacities / buffers are not dynamics)
SCENE_KEYS = ("physxScene:bounceThreshold", "physxScene:broadphaseType", "physxScene:collisionSystem",
              "physxScene:enableCCD", "physxScene:enableEnhancedDeterminism",
              "physxScene:enableExternalForcesEveryIteration", "physxScene:enableGPUDynamics",
              "physxScene:enableStabilization", "physxScene:frictionCorrelationDistance",
              "physxScene:frictionOffsetThreshold", "physxScene:frictionType", "physxScene:gpuMaxNumPartitions",
              "physxScene:maxBiasCoefficient", "physxScene:maxPositionIterationCount",
              "physxScene:maxVelocityIterationCount", "physxScene:minPositionIterationCount",
              "physxScene:minVelocityIterationCount", "physxScene:solveArticulationContactLast",
              "physxScene:solverType", "physxScene:timeStepsPerSecond", "physxScene:updateType")


def pipeline_env(config="PDGc3pR1844s04", scene=0):
    """The PUSH_* / CAMERA_* environment c3plus_batch.py gives <config> on declutter scene <scene>."""
    sys.path.insert(0, ISAAC)
    import c3plus_batch as CB
    _, xenv = CB.seed_extra(config, scene)
    env = {**CB.ENV, **CB.CONFIG_ENV.get(config, {}), **xenv}
    env.update(json.loads(os.environ.get("VEC_ENV_OVERRIDE", "{}")))   # per-object open-loop check (record_ref --env-override)
    return env


def author_template(env):
    """In-memory stage with /fr3 and /Push as headless_impedance_sim.py builds them; returns (flattened layer, push
    module globals)."""
    from pxr import Usd

    for k in ("PUSH_ROD", "PUSH_ARROW", "PUSH_CONTACT_LOG"):     # push_scene reads these from os.environ
        if k in env:
            os.environ[k] = env[k]
        else:
            os.environ.pop(k, None)
    os.environ["PUSH_CONTACT_LOG"] = "1"     # contact report API on the pins, as in the reference runs (needed by the
                                             # tensor contact views; no dynamics change)
    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim("/fr3").GetReferences().AddReference(SCENE_USD, "/fr3")
    if env.get("CAMERA_CONFIG"):
        import types                            # wrist_camera.py imports omni.graph / usdrt for its camera graphs,
        for mod in ("omni.graph", "omni.graph.core", "usdrt"):    # which add_mount_cameras does not use: stubs if absent
            try:
                __import__(mod)
            except ImportError:
                sys.modules[mod] = types.ModuleType(mod)
        if not hasattr(sys.modules["usdrt"], "Sdf"):
            sys.modules["usdrt"].Sdf = None
        cam = runpy.run_path(os.path.join(ISAAC, "wrist_camera.py"), run_name="lib")
        cam["add_mount_cameras"](stage, cam["load"](env["CAMERA_CONFIG"]))
    push = runpy.run_path(os.path.join(ISAAC, "push_scene.py"), run_name="lib")
    mu = [float(x) for x in env["PUSH_MU"].split(",")] if env.get("PUSH_MU") else [None, None]
    push["add_objects"](stage, size=[float(x) for x in env.get("PUSH_SIZE", "0.08,0.08,0.05").split(",")],
                        yaw_deg=float(env.get("PUSH_YAW", 90.0)),
                        xy=[float(x) for x in env.get("PUSH_XY", "0.55,-0.15").split(",")],
                        pusher_kind=env.get("PUSH_PUSHER", "rod"),
                        mass=float(env["PUSH_MASS"]) if env.get("PUSH_MASS") else None, mu_table=mu[0], mu_pusher=mu[1],
                        table_xy=[float(x) for x in env["PUSH_TABLE"].split(",")] if env.get("PUSH_TABLE") else None,
                        obj_kind=env.get("PUSH_OBJECT") or None, clutter=env.get("PUSH_CLUTTER") or None)
    return stage.Flatten(), push


def _fix_paths(layer, root, old_new):
    """Rewrite relationship targets / attribute connections under root whose path starts with an old prefix."""
    from pxr import Sdf

    def remap(p):
        for o, n in old_new:
            if p.HasPrefix(o):
                return p.ReplacePrefix(o, n)
        return p

    def visit(spec):
        for rel in spec.relationships:
            items = list(rel.targetPathList.GetAddedOrExplicitItems())
            new = [remap(p) for p in items]
            if new != items:
                rel.targetPathList.ClearEdits()
                rel.targetPathList.explicitItems = new
        for attr in spec.attributes:
            items = list(attr.connectionPathList.GetAddedOrExplicitItems())
            new = [remap(p) for p in items]
            if new != items:
                attr.connectionPathList.ClearEdits()
                attr.connectionPathList.explicitItems = new
        for child in spec.nameChildren:
            visit(child)
        for vs in spec.variantSets:
            for v in vs.variantList:
                visit(v.primSpec)

    visit(layer.GetPrimAtPath(root))
    del Sdf


class S1VecScene:
    """Construct after the SimulationContext, before sim.reset(); then post_reset()."""

    def __init__(self, sim, n, config="PDGc3pR1844s04", scene=0, spacing=2.0, ref_settings=None, stacked=False):
        """stacked: every env at the world origin, collisions between envs filtered out by one collision group per env
        (inverted group filter: a group collides only with itself). Same float32 world coordinates in every env."""
        import omni.usd
        from pxr import Gf, Sdf, UsdGeom

        self.sim, self.n = sim, n
        self.device = sim.device
        self.dt = sim.get_physics_dt()
        self.env = pipeline_env(config, scene)
        flat, push = author_template(self.env)
        self.pin_names = ["Slider"] + [c[1].split("/")[-1] for c in push["CLUTTER"]]
        self.P = len(self.pin_names)
        # bodies as push_scene authors / reports them (object.json): kinds of the clutter items, their masses, and every
        # body's COM in its own frame (PhysX velocities are at the COM; the pipeline reports the ORIGIN's velocity)
        self.clutter_kinds = [c[0] for c in push["CLUTTER"]]
        self.clutter_masses = [float(c[6]) for c in push["CLUTTER"]]
        com0 = push.get("OBJECT_COM")
        self.coms = torch.tensor([list(com0) if com0 is not None else [0.0, 0.0, 0.0]]
                                 + [list(c[5]) if c[5] is not None else [0.0, 0.0, 0.0] for c in push["CLUTTER"]],
                                 dtype=torch.float64)
        stage = omni.usd.get_context().get_stage()
        layer = stage.GetRootLayer()
        cols = int(math.ceil(math.sqrt(n)))
        self.origins = torch.tensor([[(i // cols) * spacing, (i % cols) * spacing, 0.0] for i in range(n)],
                                    dtype=torch.float64)
        if stacked:
            self.origins.zero_()
        self.stacked = stacked
        with Sdf.ChangeBlock():
            for p in ("/World", "/World/envs"):
                if not layer.GetPrimAtPath(p):
                    s = Sdf.CreatePrimInLayer(layer, p)
                    s.specifier, s.typeName = Sdf.SpecifierDef, "Xform"
            e0 = "/World/envs/env_0"
            s = Sdf.CreatePrimInLayer(layer, e0)
            s.specifier, s.typeName = Sdf.SpecifierDef, "Xform"
            for name in ("fr3", "Push"):
                assert Sdf.CopySpec(flat, f"/{name}", layer, f"{e0}/{name}"), name
            _fix_paths(layer, e0, [(Sdf.Path("/fr3"), Sdf.Path(f"{e0}/fr3")), (Sdf.Path("/Push"), Sdf.Path(f"{e0}/Push"))])
            for i in range(1, n):
                ei = f"/World/envs/env_{i}"
                assert Sdf.CopySpec(layer, e0, layer, ei)
                _fix_paths(layer, ei, [(Sdf.Path(e0), Sdf.Path(ei))])
        for i in range(n):
            xf = UsdGeom.Xformable(stage.GetPrimAtPath(f"/World/envs/env_{i}"))
            xf.ClearXformOpOrder()
            xf.AddTranslateOp().Set(Gf.Vec3d(*self.origins[i].tolist()))
        self.settings_diff = self.match_scene(stage, ref_settings) if ref_settings else None
        if stacked:
            self._filter_envs(stage, n)
        self.gpu_capacities = self.set_capacities(stage, n)
        self.stage = stage
        # authored body poses of env_0 from USD (before any physics step; post_reset steps 4 times, and a body spawned
        # exactly at rest, object_set.spawn_z, may settle / tilt in them): (P, 7) env-local position + quat x y z w
        A = []
        for nm in self.pin_names:
            M = UsdGeom.Xformable(stage.GetPrimAtPath(f"/World/envs/env_0/Push/{nm}")).ComputeLocalToWorldTransform(0)
            t_, q_ = M.ExtractTranslation(), M.ExtractRotationQuat()
            A.append([*(t_[i] - float(self.origins[0, i]) for i in range(3)), *q_.GetImaginary(), q_.GetReal()])
        self.authored_poses = torch.tensor(A, dtype=torch.float64)

    @staticmethod
    def set_capacities(stage, n):
        """GPU buffer capacities for n envs (buffers, not dynamics). Stacked envs overlap in the broadphase: all
        inter-env pairs are found first and filtered later, so found/lost pairs grow ~ n^2. Coarse pass launch 1
        (12-10, 195 stacked envs): 'increase foundLostPairsCapacity to 5971290, otherwise the simulation will miss
        interactions' at the reset and at the layout write -> sized here with margin (~1.5x of 157 pairs per env pair)."""
        from pxr import PhysxSchema, UsdPhysics

        sc = next(p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene))
        api = PhysxSchema.PhysxSceneAPI(sc) if sc.HasAPI(PhysxSchema.PhysxSceneAPI) else PhysxSchema.PhysxSceneAPI.Apply(sc)
        p2 = lambda x: 1 << max(0, int(x - 1).bit_length())          # noqa: E731  next power of two
        want = dict(gpuFoundLostPairsCapacity=p2(max(262144, 256 * n * n)),
                    gpuTotalAggregatePairsCapacity=p2(max(1024, 8 * n * n)),
                    gpuFoundLostAggregatePairsCapacity=p2(max(1024, 8 * n * n)),
                    gpuMaxRigidContactCount=p2(max(524288, 4096 * n)),
                    gpuMaxRigidPatchCount=p2(max(81920, 1024 * n)))
        out = {}
        for k, v in want.items():
            a = sc.GetAttribute(f"physxScene:{k}")
            cur = a.Get() if a and a.IsValid() else None
            if cur is None or cur < v:
                getattr(api, f"Create{k[0].upper()}{k[1:]}Attr")().Set(int(v))
            out[k] = int(sc.GetAttribute(f"physxScene:{k}").Get())
        return out

    @staticmethod
    def _filter_envs(stage, n):
        from pxr import PhysxSchema, Sdf, UsdPhysics

        scene = next(p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene))
        PhysxSchema.PhysxSceneAPI(scene).GetInvertCollisionGroupFilterAttr().Set(True)
        for i in range(n):
            g = UsdPhysics.CollisionGroup.Define(stage, f"/World/collisionGroups/env_{i}")
            g.GetCollidersCollectionAPI().GetIncludesRel().AddTarget(Sdf.Path(f"/World/envs/env_{i}"))
            g.GetFilteredGroupsRel().AddTarget(g.GetPath())

    @staticmethod
    def match_scene(stage, ref_path):
        """Set the dynamics-relevant PhysicsScene attributes to the reference run's values; return {key: (ref, vec)}
        for any that still differ after setting."""
        from pxr import PhysxSchema, UsdPhysics

        ref = json.load(open(ref_path))
        rs = next(iter(ref["scenes"].values()))["authored"]
        scenes = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
        assert len(scenes) == 1, [str(p.GetPath()) for p in scenes]
        sc = scenes[0]
        if not sc.HasAPI(PhysxSchema.PhysxSceneAPI):
            PhysxSchema.PhysxSceneAPI.Apply(sc)
        diff = {}
        for k in SCENE_KEYS:
            if k not in rs:
                continue
            a = sc.GetAttribute(k)
            v = rs[k]
            if a.Get() != v:
                a.Set(v)
            if a.Get() != v:
                diff[k] = (v, a.Get())
        return diff

    # ---------------------------------------------------------------- after sim.reset()
    def post_reset(self):
        sv = self.sim.physics_sim_view
        self.sv = sv
        self.art = sv.create_articulation_view(f"/World/envs/env_*/{ART_ROOT}")
        assert self.art.count == self.n, self.art.count
        meta = self.art.shared_metatype
        self.dof_names = list(meta.dof_names)
        self.link_names = list(meta.link_names)
        self.arm = [self.dof_names.index(f"fr3_joint{i}") for i in range(1, 8)]
        self.hand_link = self.link_names.index("fr3_hand")
        self.pins = [sv.create_rigid_body_view(f"/World/envs/env_*/Push/{nm}") for nm in self.pin_names]
        self.contacts = [sv.create_rigid_contact_view(f"/World/envs/env_*/Push/{nm}",
                                                      filter_patterns=[f"/World/envs/env_*/{HAND_REL}"],
                                                      max_contact_data_count=64 * self.n)
                         for nm in self.pin_names]
        self.idx = torch.arange(self.n, dtype=torch.int32, device=self.device)
        self.D = len(self.dof_names)
        self.org = self.origins.to(self.device, torch.float32)
        self._warp = not isinstance(self.art.get_dof_positions(), torch.Tensor)
        # GPU PhysX: the FIRST joint-state write after sim.reset() becomes a joint-velocity impulse on the next simulate
        # (home pose, zero torque: 0.69-0.73 rad/s on joint 2); later writes are exact (dq 0, like the pipeline). Zero-
        # torque steps alone do not help: burn the first write here (home pose), then 4 steps.
        from cic_torch import Q_HOME
        ids = torch.arange(self.n)
        qh = torch.zeros(self.n, self.D, dtype=torch.float64)
        qh[:, :7] = torch.tensor(Q_HOME, dtype=torch.float64)
        self.set_arm_state(ids, qh, torch.zeros(self.n, self.D, dtype=torch.float64))
        for _ in range(4):
            self.set_effort(torch.zeros(self.n, 7))
            self.sim.step(render=False)

    # ---------------------------------------------------------------- tensor helpers (warp or torch frontend)
    @staticmethod
    def _t(x):
        if isinstance(x, torch.Tensor):
            return x
        import warp as wp
        return wp.to_torch(x)

    def _fe(self, x):
        """torch tensor -> the view frontend's type."""
        if self._warp:
            import warp as wp
            return wp.from_torch(x.contiguous())
        return x.contiguous()

    # ---------------------------------------------------------------- state
    def q(self):
        return self._t(self.art.get_dof_positions()).clone()

    def dq(self):
        return self._t(self.art.get_dof_velocities()).clone()

    def hand_pose(self):
        T = self._t(self.art.get_link_transforms())[:, self.hand_link].clone()
        T[:, :3] -= self.org
        return T

    def pin_poses(self):
        """(n, P, 7) env-local position + quaternion x y z w."""
        out = torch.stack([self._t(v.get_transforms()).clone() for v in self.pins], 1)
        out[..., :3] -= self.org[:, None]
        return out

    def pin_vels(self, origin=True):
        """(n, P, 6) linear + angular; origin=True: linear velocity of the body ORIGIN (v_o = v_c - w x R c), as
        push_scene.state() reports it (object.json); the COM velocity otherwise (what PhysX returns)."""
        V = torch.stack([self._t(v.get_velocities()).clone() for v in self.pins], 1)
        if origin and bool((self.coms != 0).any()):
            T = self.pin_poses()
            q = T[..., 3:7].double()
            x, y, z, w = q.unbind(-1)
            R = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                             2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                             2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)
            rc = torch.einsum("npij,pj->npi", R, self.coms.to(R.device))
            V = V.double()
            V[..., :3] = V[..., :3] - torch.cross(V[..., 3:], rc, dim=-1)
        return V

    def rod_pin_force(self):
        """(n, P) norm of the hand(+rod)-pin contact force [N] in the last step."""
        return torch.stack([self._t(c.get_contact_force_matrix(self.dt))[:, 0].norm(dim=-1) for c in self.contacts], 1)

    # ---------------------------------------------------------------- write
    def set_effort(self, tau_arm):
        """tau_arm (n, 7) joint efforts for the arm; fingers get 0 (no ros2_control command on them)."""
        f = torch.zeros(self.n, self.D, device=self.device, dtype=torch.float32)
        f[:, self.arm] = tau_arm.to(self.device, torch.float32)
        self.art.set_dof_actuation_forces(self._fe(f), self._fe(self.idx))

    def set_arm_state(self, env_ids, q_full, dq_full):
        """q_full / dq_full (len(env_ids), D) incl. fingers."""
        ids = torch.as_tensor(env_ids, dtype=torch.int32, device=self.device)
        qa, va = self.q(), self.dq()
        qa[ids.long()] = q_full.to(self.device, torch.float32)
        va[ids.long()] = dq_full.to(self.device, torch.float32)
        self.art.set_dof_positions(self._fe(qa), self._fe(ids))
        self.art.set_dof_velocities(self._fe(va), self._fe(ids))

    def set_pins(self, env_ids, poses, vels):
        """poses (len, P, 7) env-local x y z qx qy qz qw; vels (len, P, 6)."""
        ids = torch.as_tensor(env_ids, dtype=torch.int32, device=self.device)
        for j, v in enumerate(self.pins):
            T = self._t(v.get_transforms()).clone()
            V = self._t(v.get_velocities()).clone()
            T[ids.long()] = poses[:, j].to(self.device, torch.float32)
            T[ids.long(), :3] += self.org[ids.long()]
            V[ids.long()] = vels[:, j].to(self.device, torch.float32)
            v.set_transforms(self._fe(T), self._fe(ids))
            v.set_velocities(self._fe(V), self._fe(ids))
