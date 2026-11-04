#!/usr/bin/env python3
"""run.py with the FR3 joint dry friction (Menagerie frictionloss) removed, like dairlib's Drake sim
(MultibodyPlant has no joint Coulomb friction; panda_arm.urdf). Optional --keep-damping 0 also zeroes joint damping.

    ~/venvs/mjc3/bin/python diag/run_nofric.py [--fric-scale 0] -- <run.py args>
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import scene  # noqa: E402

argv = sys.argv[1:]
k = argv.index("--") if "--" in argv else len(argv)
opts, rest = argv[:k], argv[k + 1:]
scale = float(opts[opts.index("--fric-scale") + 1]) if "--fric-scale" in opts else 0.0
_orig = scene.build_model


def build_model(cfg):
    m = _orig(cfg)
    m.dof_frictionloss[:7] *= scale
    print(f"[run_nofric] arm frictionloss x{scale}: {m.dof_frictionloss[:7]}", flush=True)
    return m


scene.build_model = build_model
sys.argv = ["run.py"] + rest
runpy.run_path(os.path.join(HERE, "run.py"), run_name="__main__")
