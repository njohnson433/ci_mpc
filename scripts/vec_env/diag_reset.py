"""vec_env diagnostic: does a partial state write fully reset an env? n envs get different histories (hold at home /
zero torque / random torque / hold elsewhere), then at iteration H all are written to the SAME arm state (and pins);
afterwards all get the same deterministic controller (hold the written pose). Reports the max env-to-env spread after
the write, per variant of how the write is done.
    --variant plain     set_arm_state once (as test_reset.py)
    --variant twice     set_arm_state twice in the same iteration
    --variant targets   also zero the dof position / velocity targets and actuation forces before the write
    --variant links     also write the root (base) pose / velocity
"""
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
ap.add_argument("--n", type=int, default=6)
ap.add_argument("--variant", default="plain")
ap.add_argument("--H", type=int, default=120)
ap.add_argument("--after", type=int, default=240)
ap.add_argument("--ref", default=os.path.expanduser("~/ci_mpc_runs/vec_env/ref/PDGc3pR1844s04/s1"))
AppLauncher.add_app_launcher_args(ap)
a = ap.parse_args()
a.headless = True
app = AppLauncher(a).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cic_torch import BatchedCIC  # noqa: E402
from s1_vec_scene import S1VecScene  # noqa: E402

n = a.n
S = np.load(os.path.join(a.ref, "steps.npz"))
k = int(np.load(os.path.join(a.ref, "c0.npz"))["k_act"])
q_w = torch.as_tensor(S["q"][k].astype(np.float64))
dq_w = torch.as_tensor(S["dq"][k].astype(np.float64))
sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 240.0, device="cuda:0"))
sc = S1VecScene(sim, n, ref_settings=os.path.join(a.ref, "physics_settings.json"), stacked=True)
sim.reset()
sc.post_reset()
ids = torch.arange(n)
if "nofric" in a.variant:                                   # diagnostic only: joint friction off
    fc = sc._t(sc.art.get_dof_friction_coefficients()).clone()
    print(f"[diag] joint friction coefficients env0: {fc[0].cpu().numpy()}", flush=True)
    sc.art.set_dof_friction_coefficients(sc._fe(fc * 0), sc._fe(sc.idx.cpu()))
    try:
        fp = sc._t(sc.art.get_dof_friction_properties()).clone()
        print(f"[diag] friction properties env0: {fp[0].cpu().numpy()}", flush=True)
        sc.art.set_dof_friction_properties(sc._fe(fp * 0), sc._fe(sc.idx.cpu()))
    except Exception as ex:
        print("[diag] friction properties:", ex, flush=True)
ctrl = BatchedCIC(n)
ctrl.activate(ids, sc.q()[:, :7].double().cpu(), sc.dq()[:, :7].double().cpu())
g = torch.Generator().manual_seed(0)
pins0 = sc.pin_poses().cpu().double()
pv0 = torch.zeros(n, sc.P, 6, dtype=torch.float64)
for j in range(a.H):
    tau = ctrl.step(sc.q()[:, :7].double().cpu(), sc.dq()[:, :7].double().cpu())
    tau[1] = 0.0                                              # env 1: zero torque (falls)
    tau[2] += 5.0 * torch.randn(7, generator=g, dtype=torch.float64)   # env 2: random torque
    tau[3] += 2.0 * np.sin(j / 10)                            # env 3: sinusoid
    sc.set_effort(tau)
    sim.step(render=False)
print(f"[diag] before write: env spread of q {(sc.q() - sc.q()[0]).abs().max().item():.3e}", flush=True)
qa = q_w.repeat(n, 1)
va = dq_w.repeat(n, 1)
if a.variant == "targets":
    z = torch.zeros(n, sc.D, device=sc.device)
    sc.art.set_dof_actuation_forces(sc._fe(z), sc._fe(sc.idx))
    sc.art.set_dof_position_targets(sc._fe(sc.q()), sc._fe(sc.idx))
    sc.art.set_dof_velocity_targets(sc._fe(z), sc._fe(sc.idx))
sc.set_arm_state(ids, qa, va)
if a.variant == "twice":
    sc.set_arm_state(ids, qa, va)
if a.variant == "links":
    rt = sc._t(sc.art.get_root_transforms()).clone()
    rv = sc._t(sc.art.get_root_velocities()).clone() * 0
    sc.art.set_root_transforms(sc._fe(rt), sc._fe(sc.idx))
    sc.art.set_root_velocities(sc._fe(rv), sc._fe(sc.idx))
sc.set_pins(ids, pins0[:1].repeat(n, 1, 1), pv0)
if a.variant.startswith("burn"):
    a.variant = a.variant.replace("nofric", "")
    la = sc._t(sc.art.get_link_accelerations()).clone()
    print(f"[diag] link acc spread right after the write: {(la - la[0]).abs().amax((1, 2)).cpu().numpy()}", flush=True)
    for _ in range(int(a.variant[4:] or 1)):
        sc.set_effort(torch.zeros(n, 7))
        sim.step(render=False)
        sc.set_arm_state(ids, qa, va)
        sc.set_pins(ids, pins0[:1].repeat(n, 1, 1), pv0)
    la = sc._t(sc.art.get_link_accelerations()).clone()
    print(f"[diag] link acc spread after burn + rewrite: {(la - la[0]).abs().amax((1, 2)).cpu().numpy()}", flush=True)
ctrl.activate(ids, qa[:, :7], va[:, :7])
for j in range(a.after):
    q, dq = sc.q(), sc.dq()
    tau = ctrl.step(q[:, :7].double().cpu(), dq[:, :7].double().cpu())
    sc.set_effort(tau)
    sim.step(render=False)
    if j in (0, 1, 2, 5, 20, 100, a.after - 1):
        qn, dqn = sc.q().cpu().numpy(), sc.dq().cpu().numpy()
        print(f"[diag] {a.variant} step {j}: spread q {np.abs(qn - qn[0]).max(1)} dq {np.abs(dqn - dqn[0]).max(1)}",
              flush=True)
app.close()
