"""Smoke test of S1VecScene: build N envs, check placement, masses, settings diff, 1 s at zero torque."""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=4)
ap.add_argument("--ref", default=os.path.expanduser("~/ci_mpc_runs/vec_env/ref/PDGc3pR1844s04/s0/physics_settings.json"))
AppLauncher.add_app_launcher_args(ap)
a = ap.parse_args()
a.headless = True
app = AppLauncher(a).app

import torch  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s1_vec_scene import S1VecScene  # noqa: E402

sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 240.0, device="cuda:0"))
sc = S1VecScene(sim, a.n, ref_settings=a.ref)
print("settings diff after match:", sc.settings_diff)
sim.reset()
sc.post_reset()
print("dofs", sc.dof_names, "links", len(sc.link_names), "pins", sc.pin_names)
print("link0 world (via hand pose env-local):", sc.hand_pose()[:, :3])
print("pins env-local:", sc.pin_poses()[0])
print("q", sc.q()[0])
for k in range(240):
    sc.set_effort(torch.zeros(a.n, 7))
    sim.step(render=False)
print("after 1 s zero torque: hand", sc.hand_pose()[:, :3], "pins z", sc.pin_poses()[..., 2], "F", sc.rod_pin_force())
app.close()
