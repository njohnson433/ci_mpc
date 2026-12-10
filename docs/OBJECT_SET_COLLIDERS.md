# How the single-env Isaac pipeline builds object-set colliders (nut_m8, ycb_wrench)

Written 2026-12-10 for the vec session to match. Code: `scripts/isaac/push_scene.py::_compound_slider` (scene build),
`scripts/objset/build_object_set.py` (offline asset build), `ci_mpc_planner/ci_mpc_planner/c3plus/object_set.py`
(specs, `collision_meshes`). Isaac Sim with omni.physx 110.4.4; scene `~/ci_mpc_assets/fr3_scene.usd`
(md5 333747fa44ae9171698bd40c309f48cd).

## Convex decomposition happens offline, not in PhysX
- The sim never asks PhysX for a decomposition. Each object has precomputed convex pieces in
  `ci_mpc_planner/assets/object_set/<name>/collision_NN.obj`. Coordinates are in metres in the object frame (origin at
  the planner origin, z = 0 at mid height). No scale is applied anywhere (stage metersPerUnit 1).
- **nut_m8**: 12 convex prisms (`build_nut`).
  - Shape: an ISO 4032 hexagon with across-flats 13 mm and height 6.8 mm, and a bore of d 6.647 mm modelled as a 12-gon.
  - Each prism is one 30° sector: 2 points on the hexagon boundary plus 2 points on the bore circle, extruded over
    ±3.4 mm.
  - 8 vertices and 12 triangles per piece. Extent 15.01 × 13.00 × 6.80 mm.
- **ycb_wrench**: 10 pieces from CoACD (`build_ycb`).
  - Source mesh: the YCB 042_adjustable_wrench google_16k `nontextured.stl`.
  - Frame: moved into our frame with "pca" (origin = volume centroid; x = major principal axis of the filled top-down
    footprint; z = 0 at mid height). The transform is in `meta.json`.
  - CoACD call: `coacd.run_coacd(threshold=0.05, max_convex_hull=12, seed=0)`, everything else at its defaults. Each
    piece is then re-hulled with scipy ConvexHull.
  - Vertices per piece: 63, 192, 189, 89, 75, 148, 72, 176, 71, 73.
  - Extent of the union: 204.7 × 62.8 × 16.5 mm, z −8.29 … +8.17 mm. The source mesh is 14.7 mm tall; the CoACD
    pieces bulge.

## Per piece in USD
- One `UsdGeom.Mesh` per piece at `<body>/part<i>`, holding the piece's points and triangles exactly as stored in the
  `.obj` file. All pieces are children of one Xform rigid body.
- Each piece gets `UsdPhysics.CollisionAPI` plus `MeshCollisionAPI` with **approximation = "convexHull"**. So PhysX
  cooks a convex hull of each piece, which gives the same number of hulls as pieces (nut 12, wrench 10).
- `PhysxConvexHullCollisionAPI` is not authored, so the defaults apply: **hullVertexLimit 64** and minThickness 0.001.
  - Wrench: 9 of the 10 pieces have more than 64 vertices, so PhysX reduces them to at most 64 vertices when cooking.
    Match this, or the wrench hulls will differ.
  - Nut: 8 vertices per piece, so nothing is reduced.
- Contact and rest offsets: `PhysxCollisionAPI` is not authored on any object, table or rod prim. Both
  `physxCollision:contactOffset` and `physxCollision:restOffset` are therefore at their schema default of −inf, which
  means PhysX chooses them automatically. No torsional patch radius is set (0).
- Physics material: every piece is bound to `/Push/SurfaceMaterial`.
  - Static and dynamic friction = MU_TABLE = 0.46 (`object_set.TABLE_MU`, passed as `PUSH_MU=0.46,<mu_ee>`).
  - Restitution 0. Combine mode is not set, so PhysX uses "average".
  - The table uses the same material, so object–table and object–object friction are both 0.46.
  - Pusher rod: `/Push/PusherMaterial`, μ = mu_ee (0.2 for steel nut and wrench), with frictionCombineMode
    **"min"**. Pusher–object friction is therefore min(0.2, 0.46) = 0.2.

## Body
- `RigidBodyAPI` plus `MassAPI.mass` = the object's mass (`PUSH_MASS` for the pushed body, and the same mass for every
  clutter copy via the `PUSH_CLUTTER` `:<mass>` field). Nut 0.00596 kg, wrench 0.252 kg; the cube mass sweep sets every
  body's mass.
- No density, centre of mass or inertia is authored. PhysX derives them from the cooked colliders at uniform density
  (`push_scene` computes the centre of mass the same way, for logging only).
- `PhysxRigidBodyAPI` is not authored, so the defaults apply:
  - 16 position iterations and 1 velocity iteration;
  - maxDepenetrationVelocity 3 m/s;
  - sleepThreshold 5e-5 and stabilizationThreshold 1e-5;
  - linear damping 0 and angular damping 0.05;
  - no CCD.
- Spawn height: body origin = table top (z 0.2) + the planner spec's `half_height`.
  - Nut: half_height 3.4 mm, and the mesh spans ±3.4 mm, so it starts exactly on the table.
  - **Wrench: half_height 7.33 mm (the planner boxes), but the mesh bottom is at −8.29 mm, so it starts 0.96 mm inside
    the table.** It is pushed out during the reset settle frames. The vec sim must spawn it the same way to match.
  - Yaw: `rotateZ` op (degrees) from the layout.

## Scene and solver
- `/PhysicsScene` authors only `physxScene:timeStepsPerSecond = 240`, and `PhysxSceneAPI` is not applied. Everything
  else takes the schema defaults:
  - GPU dynamics on, GPU broadphase, TGS solver, PCM collision;
  - patch friction, frictionOffsetThreshold 0.04, frictionCorrelationDistance 0.025;
  - bounceThreshold 0, stabilization off, enhanced determinism off, CCD off.
- Kit is launched with `--/physics/cudaDevice=0`.
- Table: a 0.4 × 0.6 × 0.2 m box collider centred at (0.5, 0, 0.1), so its top is at z 0.2. C3+ configs widen it with
  `PUSH_TABLE`.
- Pusher: a capsule `<hand>/pusher_rod` with radius 3.184 mm, spanning z 0.12–0.2769 m in the hand frame
  (`PUSH_ROD`), mass 0.01 kg, with the default collision settings.

## Not yet verified
- The contact and rest offsets PhysX actually chose (auto) and the cooked hull vertex counts have not been read back
  from a live sim. If the vec sim authors explicit offsets, compare them against values read back from a single-env
  run (a short Euler job can dump them on request).
