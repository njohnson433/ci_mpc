#!/usr/bin/env python3
"""Full grasp renders (render_grasps figure) for a shortlist of candidate objects from survey_candidates.py
(2026-12-09). Grasp point / direction = the survey's result; yaw symmetry = nominal shape.

    ~/IsaacLab/.venv/bin/python scripts/objset/render_candidates.py [--out DIR]
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import render_grasps as RG  # noqa: E402
import survey_candidates as SV  # noqa: E402

# (source, name, pose, yaw symmetry deg, extra closing directions)
SHORT = [("YCB", "061_foam_brick", "up", 180, ()), ("YCB", "077_rubiks_cube", "up", 90, (0,)),
         ("YCB", "010_potted_meat_can", "up", 180, ()), ("YCB", "011_banana", "up", 0, ()),
         ("YCB", "040_large_marker", "up", 180, ()), ("YCB", "051_large_clamp", "up", 0, ()),
         ("YCB", "035_power_drill", "up", 0, ()), ("YCB", "004_sugar_box", "up", 180, ()),
         ("YCB", "006_mustard_bottle", "up", 0, ()),
         ("PA", "I_shape_texture", "up", 180, ()), ("PA", "S_shape_texture", "up", 180, ()),
         ("PA", "N_shape_video", "up", 180, ()), ("PA", "plus_video", "up", 90, ()), ("PA", "F_shape_texture", "up", 0, ())]


def main():
    import trimesh
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else os.path.expanduser("~/ci_mpc_runs/h1_s1/candidate_review")
    names = []
    for src, name, pose, sym, more in SHORT:
        if src == "PA":
            m = trimesh.load(os.path.join(SV.PA_DIR, name, name + ".obj"), force="mesh")
            mass = 0.05
        else:
            m = trimesh.load(os.path.join(SV.YCB_DIR, name, "google_16k", "nontextured.stl"), force="mesh")
            mass = SV.YCB_MASS_G[name] * 1e-3
        m = SV.canon(SV.flat(m) if pose == "flat" else m)
        h, zt, best, wmin = SV.search(m)
        m.apply_translation([0, 0, -h / 2])
        key = f"{src.lower()}_{name}"
        RG.EXTRA[key] = dict(mesh=m, mass=mass, sym=math.radians(sym))
        RG.PROPOSAL[key] = dict(xy=tuple(float(v) for v in best[1]) if best else (0.0, 0.0), dirs=((best[2],) + tuple(more)) if best else (),
                                try_dirs=(90,), note=f"{src} candidate, pose as scanned; grasp from the survey search")
        names.append(key)
    RG.main(["--out", out, "--objects"] + names)


if __name__ == "__main__":
    main()
