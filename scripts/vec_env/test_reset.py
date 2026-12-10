"""vec_env: per-environment reset test (staggered partial resets mid-run).

Every "run" replays the reference's full MpcCommand schedule (c0.npz) open loop from the controller activation, as
replay_vec.py --mode full, but the envs START at different iterations: before its start an env holds the home pose
(controller activated, no command); at its start it gets a PARTIAL reset (only that env's arm state, pin states and
controller state are written; the other envs keep running). Some envs are reset a second time mid-replay and start
the replay over. Checks:
  R1  every run, aligned on its own start, is bit-identical to env 0's run (started at iteration 0) -> no first-write
      kick on partial resets, no dependence on when / next to what an env is reset (the T4 block effect)
  R2  env 0 (never reset after the start) is bit-identical to the plain full replay (vec_full.npz, all envs started
      together): the other envs' resets do not disturb it
  K   arm joint speed right after each reset vs the logged speed (the kick, if any, shows here first)

    OMNI_KIT_ACCEPT_EULA=YES ~/IsaacLab/.venv/bin/python scripts/vec_env/test_reset.py \
        --ref ~/ci_mpc_runs/vec_env/ref/PDGc3pR1844s04/s1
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
ap.add_argument("--n", type=int, default=16)
ap.add_argument("--max-steps", type=int, default=0, help="replay length per run (0 = whole run)")
ap.add_argument("--gap", type=int, default=347, help="start stagger between consecutive envs [steps]")
ap.add_argument("--out", default="")
ap.add_argument("--tag", default="")
AppLauncher.add_app_launcher_args(ap)
a = ap.parse_args()
a.headless = True
app = AppLauncher(a).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c0_decode import cmd_tensors  # noqa: E402
from cic_torch import BatchedCIC, Q_HOME  # noqa: E402
from s1_vec_scene import S1VecScene  # noqa: E402


def wxyz_to_xyzw(p):
    """as replay_vec.py (not imported: it launches its own app at import)."""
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
    q_log, dq_log = S["q"].astype(np.float64), S["dq"].astype(np.float64)
    pins_log = wxyz_to_xyzw(S["pins"].astype(np.float64))
    pv_log = S["pins_v"].astype(np.float64)
    k0 = k_act + 1
    L = (K - k0) if not a.max_steps else min(K - k0, a.max_steps)
    n = a.n
    # run schedule: (env, start iteration); an env's run ends at its next start or after L steps
    runs = [(0, 0), (1, 0)]
    runs += [(e, (e - 1) * a.gap) for e in range(2, n - 2)]
    runs += [(n - 2, 0), (n - 2, L // 3)]                         # reset again a third into its replay
    runs += [(n - 1, 5 * a.gap + 101), (n - 1, 5 * a.gap + 101 + L // 2)]
    starts_of = {e: sorted(s for e2, s in runs if e2 == e) for e in range(n)}
    J = max(s for _, s in runs) + L
    rec = 4
    T = L // rec + 1
    R = len(runs)
    Q = np.full((R, T, 7), np.nan)
    PIN = np.full((R, T, 5, 7), np.nan)
    DQ1 = np.full((R, 7), np.nan)                                 # arm speed after the first step of each run
    run_id = {(e, s): i for i, (e, s) in enumerate(runs)}
    print(f"[reset] {R} runs on {n} envs, L {L} steps, {J} iterations; starts {starts_of}", flush=True)

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 240.0, device="cuda:0"))
    sc = S1VecScene(sim, n, ref_settings=os.path.join(ref, "physics_settings.json"), stacked=True)
    sim.reset()
    sc.post_reset()
    ctrl = BatchedCIC(n)
    CT = cmd_tensors(cmds)
    ids = torch.arange(n)
    qh = torch.zeros(n, sc.D, dtype=torch.float64)
    qh[:, :7] = torch.tensor(Q_HOME, dtype=torch.float64)
    ctrl.activate(ids, sc.q()[:, :7].double().cpu(), sc.dq()[:, :7].double().cpu())   # idle: hold where post_reset left it
    cur = np.full(n, -1)                                          # current run's start iteration per env (-1 = idle)
    t_wall = time.time()
    km1 = k0 - 1
    for j in range(J):
        # partial resets due this iteration
        rs = [e for e in range(n) if j in starts_of[e]]
        if rs:
            r_ = torch.as_tensor(rs)
            m = len(rs)
            sc.set_arm_state(r_, torch.as_tensor(q_log[[km1] * m]), torch.as_tensor(dq_log[[km1] * m]))
            sc.set_pins(r_, torch.as_tensor(pins_log[[km1] * m]), torch.as_tensor(pv_log[[km1] * m]))
            qa = torch.zeros(n, 7, dtype=torch.float64)
            va = torch.zeros(n, 7, dtype=torch.float64)
            qa[r_], va[r_] = torch.as_tensor(q_log[km1, :7]), torch.as_tensor(dq_log[km1, :7])
            ctrl.activate(r_, qa, va)
            cur[rs] = j
        loc = np.where(cur >= 0, j - cur, -1)                     # local replay step per env
        active = (loc >= 0) & (loc < L)
        k = k0 + np.maximum(loc, 0)
        kc = np.minimum(k - 1, K - 1)
        sk = np.where(active, sched[kc], -1)
        newm = torch.as_tensor(sk >= 0)
        if bool(newm.any()):
            ctrl.command(newm, **{kn: v[torch.as_tensor(np.maximum(sk, 0))] for kn, v in CT.items()})
        q, dq = sc.q(), sc.dq()
        tau = ctrl.step(q[:, :7].double().cpu(), dq[:, :7].double().cpu(), new_cmd_mask=newm)
        sc.set_effort(tau)
        sim.step(render=False)
        first = np.nonzero(active & (loc == 0))[0]
        on = np.nonzero(active & (loc % rec == 0))[0]
        if len(first) or len(on):
            qn, dqn, pn = sc.q().cpu().numpy(), sc.dq().cpu().numpy(), sc.pin_poses().cpu().numpy()
            for e in first:
                DQ1[run_id[(e, cur[e])]] = dqn[e, :7]
            for e in on:
                ri = run_id[(e, cur[e])]
                Q[ri, loc[e] // rec], PIN[ri, loc[e] // rec] = qn[e, :7], pn[e]
        if j % 4800 == 0:
            el = time.time() - t_wall
            print(f"[reset] iter {j}/{J} wall {el:.0f} s", flush=True)

    # ---- checks
    res = dict(runs=runs, L=L, J=J)
    base = 0                                                       # run (0, 0)
    rows = []
    for i, (e, s) in enumerate(runs):
        valid = ~np.isnan(Q[i, :, 0]) & ~np.isnan(Q[base, :, 0])
        dqm = np.abs(Q[i][valid] - Q[base][valid]).max() if valid.any() else np.nan
        dpm = np.abs(PIN[i][valid] - PIN[base][valid]).max() if valid.any() else np.nan
        diff = np.nonzero((np.abs(Q[i] - Q[base]).max(1) > 0) | (np.abs(PIN[i] - PIN[base]).max((1, 2)) > 0))[0]
        diff = diff[valid[diff]]
        rows.append(dict(env=e, start=s, n_rec=int(valid.sum()), max_dq=float(dqm), max_dpin=float(dpm),
                         first_diff_s=None if not len(diff) else float(diff[0] * rec / 240),
                         dq1_vs_log=float(np.abs(DQ1[i] - dq_log[k0, :7]).max())))
        print(f"  run env {e:2d} start {s:6d}: {valid.sum()} rec, max|dq| {dqm:.3e} rad, max|dpin| {dpm:.3e}, "
              f"first diff {rows[-1]['first_diff_s']} s, |dq after step 1 - log| {rows[-1]['dq1_vs_log']:.2e}", flush=True)
    res["R1"] = rows
    res["R1_pass"] = all(r["max_dq"] == 0 and r["max_dpin"] == 0 for r in rows)
    fp = os.path.join(out, "vec_full.npz")
    if os.path.exists(fp) and not a.max_steps:
        V = np.load(fp)
        qf, pf = V["q"][0], V["pins"][0]
        m = min(len(qf), T)
        ok = ~np.isnan(qf[:m, 0]) & ~np.isnan(Q[base, :m, 0])
        res["R2_max_dq"] = float(np.abs(qf[:m][ok] - Q[base, :m][ok]).max())
        res["R2_max_dpin"] = float(np.abs(pf[:m][ok] - PIN[base, :m][ok]).max())
        res["R2_pass"] = res["R2_max_dq"] == 0 and res["R2_max_dpin"] == 0
        print(f"  R2 env 0 vs plain full replay: max|dq| {res['R2_max_dq']:.3e}, max|dpin| {res['R2_max_dpin']:.3e}",
              flush=True)
    res["wall_s"] = time.time() - t_wall
    json.dump(res, open(os.path.join(out, f"reset{a.tag}.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(out, f"reset{a.tag}.npz"), q=Q, pins=PIN, dq1=DQ1, runs=np.array(runs))
    print(f"[reset] R1 {'PASS' if res['R1_pass'] else 'FAIL'}  R2 {res.get('R2_pass')}  wall {res['wall_s']:.0f} s",
          flush=True)
    app.close()


if __name__ == "__main__":
    main()
