# Droppable round-rod pusher (FR3, stock Franka fingers)

A pusher the robot picks up from a stand, pushes with, and puts back, so the gripper is free to grasp afterwards.
It replaces the screwdriver for pin sorting and is meant for "push anything" in general.

`push_tool.py` is the parametric source. It writes `push_tool.stl`, `push_tool_stand.stl` and `push_tool_render.png`:

```
python push_tool.py . --finger <franka_description>/meshes/collision/finger.stl   # needs manifold3d, trimesh, matplotlib
```

## Why a round rod (decided 2026-11-20)
- **The literature uses round point pushers.** Push Anything / C3+ uses a spherical end effector. The MIT push
  dataset uses a circular steel pusher, Hogan & Rodriguez use a point pusher, and the GCS planar pushing work uses a
  cylindrical finger. Flat faces pay off for open-loop stable pushing (Lynch & Mason) and for aligning parts against a
  fence, not for a feedback controller.
- **It matches the planner exactly.** C3+ plans only the pusher position. A round rod looks the same from every
  direction, so there is no hand-yaw decision and no repeat of the joint-7 limit reflex (pinpush_0950).
- **Radius 5 mm, not the dairlib 19.5 mm.** A ball touches at the height of its centre. A 19.5 mm ball touches a
  10 mm-tall pin on its top edge.
- **A rod rather than a ball on a stem.** The cross-section is the same circle at every height, so objects up to
  45 mm tall see the same planar point contact.

## Geometry (defaults)
| part | value |
|---|---|
| rod | Ø10, hemispherical tip, 45 mm to the collar; optional Ø5.3 bore for a glued M5 steel threaded-rod core |
| tip → fingertip pad centre | 73 mm (= where the wrist-camera axes cross, 176 mm from the hand face) |
| grip | 24 × 20 block; 18.4 mm channels (fingertip 17.8 + 0.6), 1 mm deep → **gripper hold width 18.0 mm** |
| ledge | 3 mm ledge under the fingertips: takes the upward push reaction and sets the height |
| collar | cone r 9 → 13 over 8 mm (seats in the stand) + yaw key (keeps the channels facing the fingers) |
| tool | 30 × 26 × 94 mm, ~21 cm³ |
| stand | 70 × 70 base (4 × Ø4.5 holes), 3 posts, ring with cone seat + key slot, 65 mm tall; parked tip 7 mm above the base |

## Measure before printing
- **Fingertip width and pad height** (calipers, rubber pads included). The defaults come from the
  franka_description collision mesh (17.8 mm wide, 18 mm pad), which is a simplified hull. Set `CH_W` = width + 0.6
  and `PAD_H`.
- Fit test of the cone seat (`CLR`) on your printer: print the collar and the ring first.

## Printing
- PETG or PLA+, 4 perimeters, 40 %+ infill. Tool upright (tip down, needs supports under the collar) or on its side
  (stronger rod across the layers). With the M5 core either orientation is stiff enough.
- Stand: base down, no supports.

## Use
1. Fix the stand on the table outside the work area (it needs about 25 mm of free radius) and teach its pose once.
2. Pick up: open the gripper to ~40 mm, descend until the fingertips sit on the ledge, close to the 18 mm hold (20–30 N).
3. Check after pickup: run the camera tool-tip calibration (`scripts/real/tool_tip_*`, `--shaft-d 10`) as a gate
   against the expected offset (tip 73 mm below the TCP on the tool axis), not a fresh calibration every time.
4. Planner / runner: `--tool tool_tip.yaml`, `ee_radius` 0.005, `pusher_half_width` 0, `--hand-yaw` fixed.
   Re-measure `mu_ee` (PETG on steel ≈ 0.3–0.4, vs 0.2 assumed for the screwdriver).
5. Drop: move above the stand, descend until the collar seats, open the gripper, lift. Then grasp with the bare fingers.
