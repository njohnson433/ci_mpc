# Droppable round-rod pusher (FR3, stock Franka fingers)

A pusher the robot picks up from a stand, pushes with, and puts back, so the gripper is free to grasp afterwards.
It replaces the screwdriver for pin sorting and is meant for "push anything" in general.

`push_tool.py` is the parametric source (all dimensions at the top). It writes the meshes `push_tool.stl`,
`push_tool_stand.stl` and `push_tool_render.png`. `push_tool_step.py` builds the same parts as B-rep solids
(OpenCascade, build123d) with the same parameters and writes **`push_tool.step`, `push_tool_stand.step`** and
`dowel_6x55.step` (reference). These open as real solids in Fusion / SolidWorks / Onshape / FreeCAD. Re-run both after
changing a parameter:

```
python push_tool.py . --finger <franka_description>/meshes/collision/finger.stl   # manifold3d, trimesh, matplotlib
python push_tool_step.py .                                                         # build123d (+ the above)
```

## Why a round rod (decided 2026-11-20)
- **The literature uses round point pushers.** Push Anything / C3+ uses a spherical end effector. The MIT push
  dataset uses a circular steel pusher, Hogan & Rodriguez use a point pusher, and the GCS planar pushing work uses a
  cylindrical finger. Flat faces pay off for open-loop stable pushing (Lynch & Mason) and for aligning parts against a
  fence, not for a feedback controller.
- **It matches the planner exactly.** C3+ plans only the pusher position. A round rod looks the same from every
  direction, so there is no hand-yaw decision and no repeat of the joint-7 limit reflex (pinpush_0950).
- **Steel Ø6, not printed Ø10 and not the dairlib 19.5 mm ball.** A ball touches at the height of its centre, so a
  19.5 mm ball touches a 10 mm-tall pin on its top edge. Ø6 fits the gaps the screwdriver already got into in the pin
  runs, steel is about 100× stiffer than PETG (0.02 mm deflection at 6 N), and the steel-on-steel μ ≈ 0.2 matches the
  current `mu_ee`.
- **Point or two prongs: not decided, so one print takes both.** Two prongs (20 mm, one on the pin head and one on the
  shank) give rotation control and can keep an object stuck to the pusher (Lynch & Mason), which targets the
  "tip slides along the pin" failure (pinpush_0950 push 3). They cost 26 mm of width, a hand-yaw choice and a second
  contact the model sees only against the nearest object. `lcs.py` already has the two-sphere model
  (`pusher_half_width`). Decide by the Isaac A/B (point vs two-prong, one lever), then the robot.

## Switching tools (robot, no human)
The robot cannot swap dowels, so the two configurations are **two tools** (the same printed body, different dowels) in
the double stand. To switch: drop the current tool in its seat, move 64 mm, pick up the other one (~10-15 s, less
than one push). The seat says which tool is in the hand; each tool has its own `tool_tip.yaml`. Rejected: retractable
or flip-down prongs (moving parts shift the tip), the two-prong tool used end-on (the trailing prong hits neighbours),
and a long centre dowel beside short prongs (the long one hits the table whenever the prongs push).

## Repeatable grip
- **At pickup**, the stand's cone and key put the tool in the same xyz and yaw every time.
- **While closing**, the parallel gripper centres the tool along y, and the pocket chamfers slide each fingertip into
  its pocket. That corrects up to ±2.5 mm of x / z error and fixes all rotations by form fit, not friction.
- **During pushes**, the pocket floor and rim carry the push force by form fit, so the tool cannot slip up or turn in
  the hand.
- **Check after closing**, before lifting: gripper width = 17.0 ± 0.3 mm. A fingertip sitting on a chamfer reads
  wider: open, re-centre, retry.
- **A rod rather than a ball on a stem.** The cross-section is the same circle at every height, so objects up to
  45 mm tall see the same planar point contact.

## Geometry (defaults)
| part | value |
|---|---|
| rod(s) | **three-bore hub**: centre bore + two at ±10 mm along x. Glue in a **steel dowel Ø6 × 55** (ISO 8734, dome-ground tip), 40 mm exposed, 15 mm inserted, radial M3 grub screw per bore. |
| configs | **point** = centre dowel (`ee_radius` 0.003, `pusher_half_width` 0) · **two-prong** = both side dowels (`ee_radius` 0.003, `pusher_half_width` 0.010, needs a hand yaw) |
| tip → fingertip pad centre | 73 mm (= where the wrist-camera axes cross, 176 mm from the hand face) |
| grip | one **pocket per fingertip**: floor 18.4 × 18.6 (fingertip + 0.3/side), 2.5 mm deep, 45° chamfered rim. **Hold width 17.0 mm.** |
| collar | cone r 16 → 20 over 8 mm (seats in the stand) + yaw key (keeps the pockets facing the fingers) |
| printed body | 43 × 40 × 47 mm, ~29 cm³; whole tool 87 mm tall |
| stand | **double stand**: 134 × 70 base (4 × Ø4.5 holes), two seats 64 mm apart along x (seat 0 = point tool, seat 1 = two-prong tool), each 3 posts + ring R 29 with cone seat + key slot, 60 mm tall; parked tips 7 mm above the base. `SEATS = 1` for a single stand. |

## Measure before printing
- **Fingertip width and pad height** (calipers, rubber pads included). The defaults come from the
  franka_description collision mesh (17.8 mm wide, 18 mm pad), which is a simplified hull. Set `FT_W` = width
  and `PAD_H`.
- Fit test of the cone seat (`CLR`) on your printer: print the collar and the ring first.

## Printing
- PETG or PLA+, 4 perimeters, 40 %+ infill. Print the body grip-up (hub on the bed): pockets need no supports.
- Stand: base down, no supports.

## Use
1. Fix the stand on the table outside the work area and teach both seat poses once.
2. Pick up: open the gripper to ~40 mm, go to the taught pose (pad centres level with the pockets), close (20–30 N), check width 17.0 ± 0.3 mm.
3. Check after pickup: run the camera tool-tip calibration (`scripts/real/tool_tip_*`, `--shaft-d 6`, point config) as a gate
   against the expected offset (tip 73 mm below the TCP on the tool axis), not a fresh calibration every time.
4. Planner / runner: `--tool tool_tip.yaml`, `ee_radius` 0.003; point: `pusher_half_width` 0, `--hand-yaw` fixed;
   two-prong: `pusher_half_width` 0.010, `--hand-yaw auto` (tip calibration for two prongs: still to be written).
   `mu_ee` 0.2 (steel on steel) as for the screwdriver; measure it once.
5. Drop: move above the stand, descend until the collar seats, open the gripper, lift. Then grasp with the bare fingers.
