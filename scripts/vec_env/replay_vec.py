"""Open-loop replay of a reference run's MpcCommand schedule in the vectorized S1 env (vec_env spike).

Every env gets its arm / pin state from the reference run's steps.npz at its start step and then, per physics step,
exactly the command the C++ controller used there (c0.npz schedule decoded by c0_decode.py) through the torch
controller (cic_torch.BatchedCIC). No planner, no episode logic.
  --mode full      : all N envs replay the whole run from the controller activation (T1 tracking, T4 determinism)
  --mode segments  : env i replays goal segment i (start = first step of the goal with the integral off >= 1 s,
                     arm q / dq / last torque, posture target and all pin poses / velocities from the log; controller
                     integral 0 there), until the goal ends (T2 contact onsets, T3 pin poses)
Output <out>/vec_<mode>.npz: per env the step range, q / dq every --rec-every steps, pin poses (x y z qx qy qz qw) at the
same steps, rod-pin contact (force > 0) every step, and the run's wall time.

    OMNI_KIT_ACCEPT_EULA=YES ~/IsaacLab/.venv/bin/python scripts/vec_env/replay_vec.py \
        --ref ~/ci_mpc_runs/vec_env/ref/PDGc3pR1844s04/s0 --mode full --n 16
"""
import os as _os
import sys as _sys
_ENV = {"OPENBLAS_CORETYPE": "Haswell",                  # numpy's OpenBLAS: same kernels on every machine (Euler AMD nodes
        "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}   # pick AVX-512 otherwise); 1 thread
if any(_os.environ.get(k) != v for k, v in _ENV.items()):     # must be set before Python loads numpy -> re-exec with them
    _os.environ.update(_ENV)
    _os.execv(_sys.executable, [_sys.executable] + _sys.argv)
import argparse
import json
import os
import sys
import time

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--ref", required=True)
ap.add_argument("--mode", choices=["full", "segments"], default="full")
ap.add_argument("--n", type=int, default=16)
ap.add_argument("--rec-every", type=int, default=4, help="record q / pins every k steps (4 = 60 Hz)")
ap.add_argument("--max-steps", type=int, default=0, help="full mode: stop after this many steps (0 = whole run)")
ap.add_argument("--out", default="", help="default: <ref>/vec")
ap.add_argument("--config", default="PDGc3pR1844s04")
ap.add_argument("--scene", type=int, default=0)
ap.add_argument("--tag", default="", help="output name suffix")
ap.add_argument("--start-t", type=float, default=0.0, help="full mode: all envs start mid-run at this sim time (logged state)")
ap.add_argument("--enhanced-det", action="store_true", help="PhysX enableEnhancedDeterminism (a change vs the pipeline)")
AppLauncher.add_app_launcher_args(ap)
a = ap.parse_args()
a.headless = True
app = AppLauncher(a).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c0_decode import cmd_tensors  # noqa: E402
from cic_torch import BatchedCIC  # noqa: E402
from segs import segments  # noqa: E402
from s1_vec_scene import S1VecScene  # noqa: E402


def wxyz_to_xyzw(p):
    """(..., 7) x y z qw qx qy qz -> x y z qx qy qz qw (isaacsim experimental API -> PhysX tensor order)."""
    return np.concatenate([p[..., :3], p[..., 4:7], p[..., 3:4]], -1)


def main():
    ref = os.path.expanduser(a.ref)
    out = a.out or os.path.join(ref, "vec")
    os.makedirs(out, exist_ok=True)
    S = np.load(os.path.join(ref, "steps.npz"))
    cmds = np.load(os.path.join(ref, "cmds.npz"))["cmds"]
    D0 = np.load(os.path.join(ref, "c0.npz"))
    sched, k_act = D0["sched"], int(D0["k_act"])
    K = len(sched)
    q_log = S["q"].astype(np.float64)           # (K, 9) post-step
    dq_log = S["dq"].astype(np.float64)
    tau_log = S["tau"].astype(np.float64)
    pins_log = wxyz_to_xyzw(S["pins"].astype(np.float64))      # (K, P, 7)
    pv_log = S["pins_v"].astype(np.float64)                     # (K, P, 6)

    if a.mode == "full":
        n = a.n
        k0 = k_act + 1 if not a.start_t else int(np.searchsorted(S["t"], a.start_t))
        k_end = K if not a.max_steps else min(K, k0 + a.max_steps)
        starts = np.full(n, k0)            # first iteration: state post k0-1 -> the C++ torque logged at k0-1
        ends = np.full(n, k_end)
        goals = np.full(n, -1)
    else:
        segs = segments(ref, S, cmds, sched, k_act)
        n = len(segs)
        starts = np.array([s[0] for s in segs])
        ends = np.array([s[1] for s in segs])
        goals = np.array([s[2] for s in segs])
        print(f"[vec] {n} segments: " + ", ".join(f"g{g} {(e - s) / 240:.1f} s" for s, e, g in segs), flush=True)

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 240.0, device="cuda:0"))
    sc = S1VecScene(sim, n, config=a.config, scene=a.scene,
                    ref_settings=os.path.join(ref, "physics_settings.json"), stacked=True)
    if a.enhanced_det:
        from pxr import PhysxSchema, UsdPhysics  # noqa: E402
        scn = next(p for p in sc.stage.Traverse() if p.IsA(UsdPhysics.Scene))
        PhysxSchema.PhysxSceneAPI(scn).GetEnableEnhancedDeterminismAttr().Set(True)
        print("[vec] PhysX enhanced determinism ON (differs from the pipeline)", flush=True)
    print("[vec] physics scene diff vs reference after matching:", sc.settings_diff, flush=True)
    sim.reset()
    sc.post_reset()
    ctrl = BatchedCIC(n)
    CT = cmd_tensors(cmds)
    dev = sc.device

    # ---- initial states (the post-step state of step start-1)
    ids = torch.arange(n)
    km1 = starts - 1
    sc.set_arm_state(ids, torch.as_tensor(q_log[km1]), torch.as_tensor(dq_log[km1]))
    sc.set_pins(ids, torch.as_tensor(pins_log[km1]), torch.as_tensor(pv_log[km1]))
    q_post = torch.as_tensor(q_log[k_act - 1, :7]).repeat(n, 1)    # posture target = q at activation
    if a.mode == "full" and not a.start_t:
        ctrl.activate(ids, torch.as_tensor(q_log[km1, :7]), torch.as_tensor(dq_log[km1, :7]))
    else:
        # mid-run start: hold state = the newest command before the start (applied as "arrived" at the start step)
        ctrl.activate(ids, torch.as_tensor(q_log[km1, :7]), torch.as_tensor(dq_log[km1, :7]),
                      tau_prev=torch.as_tensor(tau_log[km1 - 1, :7]), q_posture=q_post)
        # commands that arrived before the first control index (start - 1)
        last = np.array([int(np.max(np.r_[-1, sched[k_act:s - 1][sched[k_act:s - 1] >= 0]])) for s in starts])
        m = torch.as_tensor(last >= 0)
        rows = torch.as_tensor(np.maximum(last, 0))
        ctrl.command(m, **{k: v[rows] for k, v in CT.items()})
        ctrl.mpc_age[:] = 0.0
    # the C++ integral and the age of the current command at a mid-run start are not observable: 0

    L = int((ends - starts).max())
    rec = a.rec_every
    T = L // rec + 1
    Q = np.full((n, T, 7), np.nan)
    DQ = np.full((n, T, 7), np.nan)
    PIN = np.full((n, T, sc.P, 7), np.nan)
    CON = np.zeros((n, L, sc.P), bool)
    FMAX = np.zeros((n, L, sc.P), np.float32)
    TAU = np.full((n, T, 7), np.nan)
    PIN_END, Q_END = np.full((n, sc.P, 7), np.nan), np.full((n, 7), np.nan)
    t_wall = time.time()
    for j in range(L):
        k = starts + j                                  # per env reference step index
        active = k < ends
        # timing (c0_decode): the C++ torque logged at step kc is computed from the post-step state of kc with the commands
        # that arrived at kc, and drives physics step kc + 1. Here the sim holds the post-step state of k - 1.
        kc = np.minimum(k - 1, K - 1)
        sk = sched[kc]
        newm = torch.as_tensor((sk >= 0) & active)
        if bool(newm.any()):
            rows = torch.as_tensor(np.maximum(sk, 0))
            ctrl.command(newm, **{kn: v[rows] for kn, v in CT.items()})
        q = sc.q()
        dq = sc.dq()
        tau = ctrl.step(q[:, :7].double().cpu(), dq[:, :7].double().cpu(), new_cmd_mask=newm)
        sc.set_effort(tau)
        sim.step(render=False)
        f = sc.rod_pin_force().cpu().numpy()
        CON[:, j] = f > 0
        FMAX[:, j] = f
        fin = np.nonzero(j == ends - starts - 1)[0]       # each env's last step: final pin poses / arm state
        if len(fin):
            pn_, qn_ = sc.pin_poses().cpu().numpy(), sc.q().cpu().numpy()
            for i in fin:
                PIN_END[i], Q_END[i] = pn_[i], qn_[i, :7]
        if j % rec == 0:
            r = j // rec
            qn, dqn = sc.q().cpu().numpy(), sc.dq().cpu().numpy()
            pn = sc.pin_poses().cpu().numpy()
            for i in np.nonzero(active)[0]:
                Q[i, r], DQ[i, r], PIN[i, r], TAU[i, r] = qn[i, :7], dqn[i, :7], pn[i], tau[i].numpy()
        if j % 2400 == 0:
            el = time.time() - t_wall
            print(f"[vec] step {j}/{L} ({j / 240:.0f} sim s) wall {el:.0f} s -> {j / 240 / max(el, 1e-6):.2f} sim s per wall s "
                  f"per env ({n} envs)", flush=True)
    wall = time.time() - t_wall
    np.savez_compressed(os.path.join(out, f"vec_{a.mode}{a.tag}.npz"), starts=starts, ends=ends, goals=goals, rec_every=rec,
                        q=Q, dq=DQ, pins=PIN, pins_end=PIN_END, q_end=Q_END, contact=CON, fmax=FMAX, tau=TAU, wall=wall, n=n)
    json.dump(dict(mode=a.mode, n=n, steps=L, wall_s=wall, sim_s=L / 240, settings_diff=str(sc.settings_diff)),
              open(os.path.join(out, f"vec_{a.mode}{a.tag}.json"), "w"), indent=1)
    print(f"[vec] done: {L} steps ({L / 240:.1f} sim s) x {n} envs in {wall:.0f} s wall", flush=True)
    app.close()


if __name__ == "__main__":
    main()
