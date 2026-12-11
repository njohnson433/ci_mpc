#!/usr/bin/env python3
"""Replace an object's collision pieces by the convex hulls PhysX actually cooked from them (user 2026-12-10, item 1b).

single-env Isaac gives every piece approximation "convexHull"; PhysX (omni.physx 110.4.4) re-cooks it and simplifies
(wrench: 63-192 -> 16-32 vertices, 4-13 % less volume per piece; pa_T 8-20 -> 8-18; nut unchanged). The vec sim must
simulate THOSE shapes, so they become the committed pieces (cooking them again changes nothing: checked by
scripts/isaac/collider_probe.py). The original pieces move to <asset>/source_pieces/ (not read by any sim).

    python3 scripts/objset/adopt_cooked_hulls.py PROBE_DIR/cooked_hulls.npz OBJECT [OBJECT ...]
"""
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
from build_object_set import hull, volume_centroid, write_obj  # noqa: E402
from ci_mpc_planner.c3plus import object_set as OS  # noqa: E402


def main():
    npz, objs = sys.argv[1], sys.argv[2:]
    Z = np.load(npz)
    for n in objs:
        d = OS.asset_dir(n)
        files = sorted(f for f in os.listdir(d) if f.startswith("collision_") and f.endswith(".obj"))
        src_dir = os.path.join(d, "source_pieces")
        if os.path.isdir(src_dir):
            raise SystemExit(f"{src_dir} exists: {n} already adopted")
        os.makedirs(src_dir)
        vol_src = vol_new = 0.0
        for i, f in enumerate(files):
            V, F = OS.read_obj(os.path.join(d, f))
            vol_src += volume_centroid(V, F)[0]
            C = np.asarray(Z[f"{n}/part{i}/0/vertices"], float)
            W, Fh = hull(C)
            vol_new += volume_centroid(W, Fh)[0]
            shutil.move(os.path.join(d, f), os.path.join(src_dir, f))
            write_obj(os.path.join(d, f), W, Fh)
        mp = os.path.join(d, "meta.json")
        m = json.load(open(mp)) if os.path.exists(mp) else {}
        m["collision_pieces"] = dict(
            source="PhysX-cooked convex hulls (omni.physx 110.4.4, approximation convexHull, hullVertexLimit 64) of "
                   "source_pieces/, read back by scripts/isaac/collider_probe.py", probe=os.path.abspath(npz),
            vertices=[int(len(np.asarray(Z[f"{n}/part{i}/0/vertices"]))) for i in range(len(files))],
            volume_cm3=round(vol_new * 1e6, 3), source_volume_cm3=round(vol_src * 1e6, 3))
        json.dump(m, open(mp, "w"), indent=1)
        print(f"{n}: {len(files)} pieces adopted, volume {vol_src * 1e6:.3f} -> {vol_new * 1e6:.3f} cm3")


if __name__ == "__main__":
    main()
