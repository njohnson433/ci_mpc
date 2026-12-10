"""Synthetic check of the vec loop (no reference run needed): N envs at the home pose, torch controller activated,
then MpcCommands at 60 Hz: 5 cm min-jerk move in x over 2 s with the fixed push gains (integral off), 1 s hold
(integral on). Reports set-point tracking of the TCP and the env-to-env spread (determinism)."""
import os as _os
import sys as _sys
_ENV = {"OPENBLAS_CORETYPE": "Haswell",                  # numpy's OpenBLAS: same kernels on every machine (Euler AMD nodes
        "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}   # pick AVX-512 otherwise); 1 thread
if any(_os.environ.get(k) != v for k, v in _ENV.items()):     # must be set before Python loads numpy -> re-exec with them
    _os.environ.update(_ENV)
    _os.execv(_sys.executable, [_sys.executable] + _sys.argv)
import argparse
import os
import sys

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=16)
ap.add_argument("--stacked", action="store_true")
AppLauncher.add_app_launcher_args(ap)
a = ap.parse_args()
a.headless = True
app = AppLauncher(a).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cic_torch import Q_HOME, BatchedCIC  # noqa: E402
from s1_vec_scene import S1VecScene  # noqa: E402

n = a.n
sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 240.0, device="cuda:0"))
ref = os.path.expanduser("~/ci_mpc_runs/vec_env/ref/PDGc3pR1844s04/s0/physics_settings.json")
sc = S1VecScene(sim, n, ref_settings=ref, stacked=a.stacked)
sim.reset()
sc.post_reset()
ids = torch.arange(n)
q0 = torch.zeros(n, sc.D, dtype=torch.float64)
q0[:, :7] = torch.tensor(Q_HOME)
sc.set_arm_state(ids, q0, torch.zeros(n, sc.D, dtype=torch.float64))
ctrl = BatchedCIC(n)
ctrl.activate(ids, q0[:, :7], torch.zeros(n, 7, dtype=torch.float64))
p0 = ctrl.pos_d.clone()
quat0 = ctrl.quat_d.clone()
K = torch.tensor([2500.0, 2500.0, 2500.0, 130.0, 130.0, 45.0], dtype=torch.float64).repeat(n, 1)
D = torch.tensor([168.5, 107.0, 115.5, 3.2, 5.6, 3.4], dtype=torch.float64).repeat(n, 1)
z6 = torch.zeros(n, 6, dtype=torch.float64)
err, Q = [], []
T, Tm = 3.0, 2.0
for f in range(int(T * 60)):
    t = f / 60
    s = min(1.0, t / Tm)
    h = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
    hd = (30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4) / Tm if t < Tm else 0.0
    p = p0 + torch.tensor([0.05 * h, 0, 0], dtype=torch.float64)
    tw = z6.clone()
    tw[:, 0] = 0.05 * hd
    m = torch.ones(n, dtype=torch.bool)
    ctrl.command(m, pose_p=p, pose_q_xyzw=quat0, twist=tw, wrench=z6, stiffness=K, damping=D,
                 integral=torch.full((n,), float(t >= Tm), dtype=torch.float64))
    for k in range(4):
        tau = ctrl.step(sc.q()[:, :7].double().cpu(), sc.dq()[:, :7].double().cpu(),
                        new_cmd_mask=m if k == 0 else torch.zeros(n, dtype=torch.bool))
        sc.set_effort(tau)
        sim.step(render=False)
        err.append((ctrl.last["pos"] - ctrl.pos_d).norm(dim=1).numpy() * 1e3)
        if len(err) in (6, 12, 24, 48, 60):
            print(f"  step {len(err)}: e {np.round(ctrl.last['e'][0].numpy() * 1e3, 2)} (mm / mrad) F {np.round(ctrl.last['F'][0].numpy(), 2)} "
                  f"tau_ns {np.round(ctrl.last['tau_ns'][0].numpy(), 2)}")
        Q.append(sc.q()[:, :7].cpu().numpy())
err, Q = np.array(err), np.array(Q)
for t0 in (0, 0.05, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 2.99):
    print(f"  t {t0:.2f} s: TCP err env0 {err[int(t0 * 240), 0]:.2f} mm")
print(f"TCP set-point error env0: median {np.median(err[:, 0]):.2f} mm, max {err[:, 0].max():.2f} mm, "
      f"final {err[-1, 0]:.3f} mm")
print(f"env-to-env max |q_i - q_0| over the run: {np.abs(Q - Q[:, :1]).max():.3e} rad "
      f"(first step where > 0: {int(np.argmax((np.abs(Q - Q[:, :1]).max((1, 2)) > 0)))})")
app.close()
