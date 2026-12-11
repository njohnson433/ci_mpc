"""Object descriptions shared by the planner (lcs.py) and the simulators (MuJoCo scene.py, Isaac push C3+ node).

Pure Python / numpy (no mujoco), so the ROS side can import the planner. Moved out of scene.py on 2026-11-06;
scene.py re-exports these names.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Part:
    kind: str                      # "box" (size = half extents) | "cylinder" (size = [radius, half height])
    size: tuple
    pos: tuple = (0.0, 0.0, 0.0)   # in the object frame; the object frame origin is at the bottom-face level + h/2
    support: bool = True           # False: no ground support points on this part (it does not touch the table)


@dataclass
class ObjectSpec:
    name: str
    parts: list
    mass: float = 0.4              # [kg]
    mu_ground: float = 0.35        # object-table friction (sim truth)
    mu_ee: float = 0.5             # object-pusher friction (sim truth)
    rgba: tuple = (0.85, 0.45, 0.15, 1.0)
    arrow: bool = False            # draw a heading arrow (body +x) on the top face; visual only
    com: tuple | None = None       # explicit centre of mass (object frame) [m]; None = volume-weighted from the parts
    inertia: tuple | None = None   # explicit 3x3 inertia about the COM (object frame) [kg m^2] at `mass`; None = parts

    @property
    def half_height(self) -> float:
        return max(p.size[2] if p.kind == "box" else p.size[1] for p in self.parts)


def make_object(kind: str, mass: float = 0.4) -> ObjectSpec:
    if kind.startswith("os_"):
        # S1 object set (2026-12-08, object_set.py): planner primitives of the benchmark objects, mass as given
        from .object_set import spec
        return spec(kind[3:], mass)
    if kind.startswith("box:"):
        # measured box, "box:LxWxH" full extents in metres (real FR3 runner, 2026-11-16), e.g. box:0.10x0.10x0.06
        L, W, H = (float(v) for v in kind[4:].split("x"))
        return ObjectSpec("box", [Part("box", (L / 2, W / 2, H / 2))], mass=mass)
    if kind == "box":
        return ObjectSpec("box", [Part("box", (0.05, 0.05, 0.03))], mass=mass)
    if kind == "rect":
        return ObjectSpec("rect", [Part("box", (0.08, 0.04, 0.03))], mass=mass)
    if kind == "cylinder":
        return ObjectSpec("cylinder", [Part("cylinder", (0.05, 0.03))], mass=mass)
    if kind == "T":
        # Push-T: bar 0.20 x 0.05, stem 0.05 x 0.15, origin at the bar/stem junction centroid-ish
        return ObjectSpec("T", [Part("box", (0.10, 0.025, 0.03), (0.0, 0.05, 0.0)),
                                Part("box", (0.025, 0.075, 0.03), (0.0, -0.05, 0.0))], mass=mass)
    if kind == "pusht":
        # dairlib examples/sampling_c3/urdf/push_t.sdf: two 0.16 x 0.04 x 0.04 boxes, 0.5 kg each; the crossbar
        # (rotated 90 deg) centred at x = -0.10, the stem along x through the origin. Same file for the controller.
        return ObjectSpec("pusht", [Part("box", (0.08, 0.02, 0.02), (0.0, 0.0, 0.0)),
                                    Part("box", (0.02, 0.08, 0.02), (-0.10, 0.0, 0.0))], mass=mass)
    if kind == "L":
        return ObjectSpec("L", [Part("box", (0.08, 0.025, 0.03), (0.03, -0.055, 0.0)),
                                Part("box", (0.025, 0.08, 0.03), (-0.025, 0.0, 0.0))], mass=mass)
    # clutter objects (2026-11-09, Isaac clutter scenes; tool-like table items)
    if kind == "mug":
        # 7 cm diameter, 6 cm tall (a short cup / tape roll): kept below the hand + camera bracket, which clear the
        # table by ~7 cm while the fingertips push at z ~2-3 cm. A 9 cm mug was hit by the hand, not the fingers
        # (clutter smoke 2026-11-09): arm-object collisions are outside the push planner's model.
        return ObjectSpec("mug", [Part("cylinder", (0.035, 0.03))], mass=mass)
    if kind == "tool":
        # screwdriver-like: handle 9 x 3 x 3 cm, shaft 13 x 1.2 x 1.2 cm on the table (origin = handle mid height)
        return ObjectSpec("tool", [Part("box", (0.045, 0.015, 0.015), (-0.045, 0.0, 0.0)),
                                   Part("box", (0.065, 0.006, 0.006), (0.065, 0.0, -0.009))], mass=mass)
    if kind == "pin":
        # square-head pin (docs/assembly_8fd9acc_bolts.step, user 2026-11-17), lying on a head face, axis = body x:
        # head 10 x 10 x 20 mm, shank dia 8 x 19 mm (1 mm end chamfer, 30 deg taper to a dia 6.1 neck) coaxial with the
        # head -> the shank hangs 1 mm above the table (no ground support). Shank = an 8 x 8 box (contact width right,
        # volume 1216 vs 876 mm^3 -> COM 1.4 mm towards the shank vs the CAD). Origin ~ the CAD COM (4 mm into the head).
        # STEEL (user): 2.88 cm^3 x 7.85 = 22.6 g -> real runner --object pin --mass 0.0226. Pusher = a steel screwdriver
        # shaft: steel-on-steel dry mu ~0.15-0.25 (textbook, not measured) vs 0.42 for the rubber fingertip pads.
        return ObjectSpec("pin", [Part("box", (0.010, 0.005, 0.005), (0.006, 0.0, 0.0)),
                                  Part("box", (0.0095, 0.004, 0.004), (-0.0135, 0.0, 0.0), support=False)],
                          mass=mass, mu_ee=0.2, rgba=(0.6, 0.6, 0.62, 1.0))
    raise ValueError(f"unknown object kind {kind}")
