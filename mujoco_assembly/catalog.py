"""Peg / hole dimensions of the IndustReal and Factory benchmark sets [m].

Source: NVIDIA IsaacGymEnvs (BSD-3), `assets/industreal/yaml/industreal_asset_info_pegs.yaml` and
`assets/factory/yaml/factory_asset_info_insertion.yaml` (repo archived 2026-04; values copied 2026-11-04).

IndustReal: blind hole, insert height 28 mm, bore depth 23 mm (5 mm floor). IndustReal rectangular holes list only
`width`; their depth is taken from the Factory hole with the same peg (same peg dims as Factory "loose").
Factory: through hole in a 8.9916 mm plate standing on the table (the table is the floor).
Friction: IndustReal peg 1.0 / hole 0.5, Factory 0.5 / 0.5; MuJoCo uses the max of the two geoms.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PegHole:
    name: str
    shape: str              # "round" | "rect"
    peg: tuple              # round: (diameter,) ; rect: (width, depth)
    hole: tuple             # same convention
    peg_length: float
    plate_height: float     # total height of the hole part
    bore_depth: float       # depth of the bore (= plate_height for a through hole)
    friction: float
    source: str

    @property
    def radial_clearance(self) -> float:
        return min(h - p for h, p in zip(self.hole, self.peg)) / 2


def _industreal():
    out = {}
    rnd = {4: (0.003988, 0.0041), 8: (0.007986, 0.0081), 12: (0.011983, 0.0122), 16: (0.015983, 0.0165)}
    for s, (p, h) in rnd.items():
        out[f"industreal_round_{s}mm"] = PegHole(f"industreal_round_{s}mm", "round", (p,), (h,), 0.05, 0.028, 0.023,
                                                 1.0, "IndustReal")
    rect = {4: ((0.00397, 0.00397), (0.00411, 0.00411)),
            8: ((0.007964, 0.00691), (0.0081444, 0.007134)),
            12: ((0.011957, 0.00791), (0.0121778, 0.0081374)),
            16: ((0.015957, 0.00991), (0.0162182, 0.0101576))}
    for s, (p, h) in rect.items():
        out[f"industreal_rect_{s}mm"] = PegHole(f"industreal_rect_{s}mm", "rect", p, h, 0.05, 0.028, 0.023,
                                                1.0, "IndustReal")
    return out


def _factory():
    out = {}
    H = 0.0089916
    rnd = {4: (0.003996, 0.003988, 0.0041), 8: (0.007995, 0.007986, 0.0081),
           12: (0.011994, 0.011983, 0.0122), 16: (0.015994, 0.015983, 0.0165)}
    for s, (pt, pl, h) in rnd.items():
        for fit, p in (("tight", pt), ("loose", pl)):
            n = f"factory_round_{s}mm_{fit}"
            out[n] = PegHole(n, "round", (p,), (h,), 0.05, H, H, 0.5, "Factory")
    rect = {4: ((0.004, 0.004), (0.00397, 0.00397), (0.00411, 0.00411)),
            8: ((0.008, 0.007), (0.007964, 0.00691), (0.0081444, 0.007134)),
            12: ((0.012, 0.008), (0.011957, 0.00791), (0.0121778, 0.0081374)),
            16: ((0.016, 0.01), (0.015957, 0.00991), (0.0162182, 0.0101576))}
    for s, (pt, pl, h) in rect.items():
        for fit, p in (("tight", pt), ("loose", pl)):
            n = f"factory_rect_{s}mm_{fit}"
            out[n] = PegHole(n, "rect", p, h, 0.05, H, H, 0.5, "Factory")
    return out


PEG_HOLES: dict[str, PegHole] = {**_industreal(), **_factory()}
