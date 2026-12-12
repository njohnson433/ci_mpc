#!/usr/bin/env python3
"""New pa_T tuning layouts for the H1 coarse-pass rerun (user 2026-12-12): the 20 original T tuning layouts (seeds 0-19,
scripts/isaac/object_set_layouts.json, generated 12-08 with the old 10-piece T footprint) all overlap under the current
two-box T colliders (12-11), so the T coarse pass is void. Same generator and settings
(scripts/isaac/object_set_scenes.declutter, crc32 seeding), seeds 320-339: disjoint from the old tuning seeds 0-19 and
the test seeds 20-319 (scripts/h1/scenes/test_layouts.json).

    ~/IsaacLab/.venv/bin/python scripts/h1/make_t_tuning_layouts.py

Writes scripts/h1/scenes/tuning_layouts_pa_T_v2.json {"objects": {"pa_T": {"declutter": {"<seed>": layout}}}}
(object_set_configs.declutter_layout reads it). Fails unless every layout has 0 overlap (exact polygon intersection of
the current footprints, shapely) and every body pair keeps >= 1 mm (the generator's own gap rule).
"""
import json
import os
import sys

from shapely.geometry import Polygon
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts", "isaac"))
sys.path.insert(0, os.path.join(ROOT, "ci_mpc_planner"))
import object_set_scenes as OSS  # noqa: E402

NAME = "pa_T"
SEEDS = list(range(320, 340))
OUT = os.path.join(HERE, "scenes", "tuning_layouts_pa_T_v2.json")


def check(layout):
    """(max pairwise overlap area [m^2], min pairwise footprint gap [m]) under the current colliders."""
    polys = [OSS.place(NAME, p) for p in layout["poses"]]
    U = [unary_union([Polygon(P) for P in pl]) for pl in polys]
    n = len(U)
    area = max(U[i].intersection(U[j]).area for i in range(n) for j in range(i + 1, n))
    gap = min(OSS.gap(polys[i], polys[j]) for i in range(n) for j in range(i + 1, n))
    return area, gap


def main():
    test = json.load(open(os.path.join(HERE, "scenes", "test_seeds.json")))["seeds"][NAME]
    assert not set(SEEDS) & set(test) and not set(SEEDS) & set(range(20)), "seeds overlap tuning / test"
    L, rows = {}, []
    for s in SEEDS:
        lay = OSS.declutter(NAME, s)
        area, gap = check(lay)
        rows.append((s, len(lay["poses"]), area, gap, lay["start_graspable"]))
        L[str(s)] = lay
        print(f"seed {s}: {len(lay['poses'])} T, overlap {1e6 * area:.3f} mm^2, min gap {1e3 * gap:.2f} mm, start "
              f"graspable {lay['start_graspable']:.2f}", flush=True)
    bad = [r for r in rows if r[2] > 0.0 or r[3] < 0.001 - 1e-9]
    assert not bad, f"layouts with overlap / gap < 1 mm: {bad}"
    json.dump(dict(note="pa_T tuning layouts v2 (user 12-12): coarse-pass rerun on clean layouts; object_set_scenes."
                        "declutter seeds 320-339 with the current two-box colliders; old T tuning 0-19 void",
                   seeds=SEEDS, objects={NAME: {"declutter": L}}), open(OUT, "w"), indent=0)
    print(f"{len(SEEDS)} layouts, 0 overlap, min gap {1e3 * min(r[3] for r in rows):.2f} mm -> {OUT}")


if __name__ == "__main__":
    main()
