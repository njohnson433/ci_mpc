<div align="center">

# mujoco_assembly

![MuJoCo](https://img.shields.io/badge/MuJoCo-3.17.0-blue) ![real robot](https://img.shields.io/badge/real%20robot-not%20used-lightgrey)

Tight-clearance assembly tasks for MuJoCo with exact convex collision geometry

[Status](#status) • [How it works](#how-it-works) • [Tasks](#tasks) • [Getting started](#getting-started) • [Layout](#layout)

</div>

This module builds MuJoCo scenes for peg-in-hole and nut/bolt tasks from two NVIDIA benchmark sets: IndustReal
(Tang et al., RSS 2023) and Factory (Narang et al., RSS 2022). It runs in simulation only and has no robot yet. The
peg is driven by a mocap "hand" through a soft weld. The goal is extra held-out assembly tasks for the ci_mpc controller
in MuJoCo, alongside the Isaac Sim sets in `../docs/PROGRESS.md`.

## Status

All results come from `python -m mujoco_assembly.smoke` (2026-11-04): one run per check, deterministic, CPU, timestep 1 ms.

| Component | What it does | Result | Status |
|---|---|---|---|
| Peg/hole scenes, 24 tasks | Exact hole plate (convex wedges) plus native cylinder or box peg | 24/24 pass the [smoke checks](#smoke-checks). Max contact penetration 3.8–82 µm across tasks (radial clearance 52–259 µm). Cost 0.005 ms/step (rectangular) to 0.039 ms/step (round, 91 wedges). | works, sim only, no robot |
| Factory M16×2 nut/bolt | mjfit convex threads (0.1 mm clearance) from mujoco_warp, Panda removed | The free nut rests on the thread, moving −0.15 mm in 1 s. Cost 1.1 ms/step (533 geoms). | partial: only resting is tested, threading (turning the nut) is not |
| Gears (IndustReal / Factory) | — | — | not started: needs involute gear geometry (see below) |
| FMB boards (Luo et al., IJRR 2024) | — | — | not started: CAD is STEP only, needs conversion to outlines |

## How it works

**The problem.** MuJoCo collides only convex shapes, and a hole is concave. Approximate convex decomposition
(CoACD / V-HACD) fills in the 50–260 µm clearance the task depends on. MuJoCo 3.17's native mesh SDF (octree,
`needsdf`) failed on the original Factory/IndustReal OBJs. These meshes are not watertight, per trimesh. When an 8 mm
IndustReal peg (57 µm radial clearance) was dropped into its hole, it drifted 2–3 mm sideways and ended 8 mm below the
bore floor, i.e. inside solid material. Octree depth 6 and depth 8 gave the same failure; one drop each.

**The approach** (`geometry.py`):
1. The hole outline is a 2D polygon. A circle is replaced by the regular polygon that circumscribes it, with the vertex
   count chosen so the outward error is at most 5 µm. The hole is therefore never smaller than its drawn size.
2. The square plate minus the hole is cut into one convex wedge per hole edge. Each wedge is the cone from the centre
   through that edge, clipped to the square and to the outside of the edge. The wedges are exact when the outline is
   star-shaped about its centre, which holds for circles, rectangles, stars and crosses. `smoke.py` checks that the
   wedge areas sum to plate minus hole within 1e-12 m².
3. Each wedge becomes a prism mesh (MuJoCo takes its convex hull). A blind hole gets a box floor.
4. The peg is a native MuJoCo cylinder or box at the catalog diameter.

Contacts use margin 0 so the clearance is the drawn one. They are stiff, `solref 0.002 1` (time constant 2 × timestep),
with `solimp 0.99 0.999 0.0005`, an elliptic cone and `impratio 10`. The same idea appears in mjfit (MIT, younghyopark/mjfit).
This module is an independent minimal version for pegs and holes.

**The nut/bolt** (`tasks.nut_bolt_scene`) reuses the scene from mujoco_warp's `benchmarks/franka_threading`. Its
threads were generated procedurally with mjfit from the Factory M16 dimensions: 2 mm pitch, 0.1 mm clearance. The
Panda, actuators and keyframes are deleted, and the bodies are attached as `nb_bolt` (fixed) and `nb_nut` (free).

**Gears not done.** They need involute tooth profiles. Neither the wedge method nor the OBJ meshes (non-watertight)
provide them. Options are mjfit's `gear()` (installing it needs a permission decision) or writing an involute profile
generator.

## Tasks

`catalog.PEG_HOLES` holds the dimensions from IsaacGymEnvs (BSD-3) `industreal_asset_info_pegs.yaml` and
`factory_asset_info_insertion.yaml`.

| Set | Names | Shapes / sizes | Hole | Friction |
|---|---|---|---|---|
| IndustReal | `industreal_{round,rect}_{4,8,12,16}mm` | round Ø, rectangular w × d | blind: 28 mm part, 23 mm bore | 1.0 |
| Factory | `factory_{round,rect}_{4,8,12,16}mm_{tight,loose}` | same, two fits | through hole in a 8.99 mm plate on the table | 0.5 |
| Factory | `factory_nut_bolt_m16` (smoke name) | M16×2 | thread | as in source |

The IndustReal rectangular holes give only a width. Their depth is taken from the Factory hole for the same peg.

### Smoke checks

The hand descends at 20 mm/s to 3 mm below the bore bottom, so the weld presses the peg down. Pass criteria:

| Check | Setup | Pass if |
|---|---|---|
| geom | wedge decomposition | all wedges convex, area exact (1e-12 m²) |
| aligned | peg centred over the hole | tip within 0.5 mm of the bore bottom |
| offset | peg offset by clearance + 1 mm | penetration < 100 µm and tip not below half the bore depth |
| yaw5 | rectangular only, peg yawed 5° | tip stays on the top face |

> [!NOTE]
> In the offset case the rectangular pegs end 0.7–2.9 mm below the top face. The compliant weld lets the peg tilt,
> so a corner catches the bore edge. Penetration stays ≤ 82 µm, so this is tilting, not tunnelling.

## Getting started

```bash
cd ci_mpc
mujoco_assembly/fetch_assets.sh                     # nut/bolt scene (1.7 MB, git-ignored), pinned mujoco_warp commit
~/venvs/mjc3/bin/python -m mujoco_assembly.smoke    # all 24 peg/hole tasks + nut/bolt
~/venvs/mjc3/bin/python -m mujoco_assembly.smoke industreal_round_8mm
```

```python
from mujoco_assembly.tasks import peg_hole_scene
spec = peg_hole_scene("factory_rect_8mm_tight", peg_pos=(0.001, 0, 0.015))  # tip position; hole top at z = 9 mm
m = spec.compile()
```

> [!WARNING]
> MuJoCo 3.17's `mjSpec` weld equality has a default anchor of (0, 1, 0). `add_mocap_hand` sets it to zero. Code
> that builds its own weld must do the same, or the peg is pulled 1 m sideways.

## Layout

| File | Content |
|---|---|
| `geometry.py` | outlines (circle, rect), star-shape check, plate wedges, prism vertices |
| `catalog.py` | IndustReal / Factory peg and hole dimensions |
| `tasks.py` | scene builders: `peg_hole_scene`, `nut_bolt_scene`, `add_hole`, `add_peg`, `add_mocap_hand` |
| `smoke.py` | checks above |
| `fetch_assets.sh` | nut/bolt MJCF from mujoco_warp (Factory BSD-3 + mjfit MIT licences copied along) |
