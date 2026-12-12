#!/usr/bin/env python3
"""H1 test-stage scenes (user 2026-12-12): NEW declutter layouts for every H1 object, disjoint from the tuning layouts,
same generator and settings (scripts/isaac/object_set_scenes.declutter: crc32-seeded per (task, object, seed)), with the
fixed seed lists saved to files.

    ~/IsaacLab/.venv/bin/python scripts/h1/make_test_layouts.py [--n 300]

Writes
  scripts/h1/scenes/test_layouts.json  {object: {"declutter": {"<seed>": layout}}} for seeds 20 .. 20 + n - 1
                                       (object_set_configs.seed_extra reads it for seeds >= 20)
  scripts/h1/scenes/test_seeds.json    {object: [batch seeds in test order]}; pin = test_pool.json (pin-pile generator,
                                       batch seeds 1040.., disjoint from the 62 tuning scenes); the cube masses share
                                       the cube_wood layouts. The test stage takes the first N of each list.
Reports whether seeds 0-19 regenerate bit-identical to scripts/isaac/object_set_layouts.json: yes for nut / cube; not for
pa_T and ycb_wrench, whose footprints (= colliders, 12-11: T boxes, wrench 22 boxes) changed after their tuning layouts
were made. The generator, its settings and the seeding are unchanged; the test layouts use the current true footprints.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts", "isaac"))
sys.path.insert(0, os.path.join(ROOT, "ci_mpc_planner"))
import object_set_scenes as OSS  # noqa: E402
from ci_mpc_planner import h1_coarse as H1C  # noqa: E402

OBJECTS = [o for o in H1C.OBJECTS if o != "pin"]
SEED0 = H1C.N_LAYOUTS                  # tuning layouts are 0 .. 19


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    old = json.load(open(os.path.join(ROOT, "scripts", "isaac", "object_set_layouts.json")))
    out, seeds, repro = {}, {}, {}
    for o in OBJECTS:
        same = sum(json.loads(json.dumps(OSS.declutter(o, s))) == old[o]["declutter"][s] for s in range(SEED0))
        rep = ("tuning 0-19 reproduced" if same == SEED0 else
               f"tuning 0-19 NOT reproduced ({same}/{SEED0} equal): footprint changed after the tuning layouts were made")
        L = {str(s): OSS.declutter(o, s) for s in range(SEED0, SEED0 + a.n)}
        out[o] = {"declutter": L}
        seeds[o] = list(range(SEED0, SEED0 + a.n))
        n_obj = [len(v["poses"]) for v in L.values()]
        print(f"{o:10s} seeds {SEED0}-{SEED0 + a.n - 1}: N objects {min(n_obj)}-{max(n_obj)} (mean "
              f"{sum(n_obj) / len(n_obj):.1f}); {rep}", flush=True)
        repro[o] = rep
    pin = json.load(open(os.path.join(HERE, "scenes", "test_pool.json")))["batch_seeds"]
    tun = set(H1C.pin_scenes())
    assert not tun & set(pin)
    seeds = {"pin": list(pin), **seeds}
    d = os.path.join(HERE, "scenes")
    json.dump(dict(note=f"H1 test-stage declutter layouts (object_set_scenes.declutter, seeds {SEED0}-{SEED0 + a.n - 1}; "
                        f"tuning = 0-19 in scripts/isaac/object_set_layouts.json)", tuning_reproduced=repro, objects=out),
              open(os.path.join(d, "test_layouts.json"), "w"), indent=0)
    json.dump(dict(note="H1 test-stage batch seeds per object, in test order (first N used); pin = test_pool.json "
                        "(pin piles, disjoint from tuning.json); objects = test_layouts.json; cube masses = cube_wood",
                   seeds=seeds), open(os.path.join(d, "test_seeds.json"), "w"), indent=1)
    print({k: len(v) for k, v in seeds.items()})


if __name__ == "__main__":
    main()
