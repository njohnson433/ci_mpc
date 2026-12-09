#!/usr/bin/env python3
"""C0: torch controller port vs the C++ controller on a reference run (no simulation), and the per-step command
schedule the C++ controller actually used.

The ros2_control pipeline delivers MpcCommands asynchronously (ROS), so which command the 240 Hz controller saw at each
physics step is not in any log. It is decoded here: the torch controller is teacher-forced on the logged state
(q, dq at step k-1 -> torque at step k; tau_prev = the logged torque of step k-1), and at each step the candidates
"no new command" / "the last command of each of the next few publish bursts (same /clock time)" are tried; the one whose torque matches the
logged C++ torque is taken (commands arrive in order; only the newest one per update counts, as in the C++).
Output: <run>/c0.npz (sched[k] = index of the command that arrived at step k or -1, resid[k] = |tau_torch - tau_cpp|
max over joints, the chosen candidate's), and a C0 summary. C0 pass: resid <= 1e-3 Nm on >= 99 % of steps.

    ~/IsaacLab/.venv/bin/python scripts/vec_env/c0_decode.py ~/ci_mpc_runs/vec_env/ref/PDGc3pR1844s04/s0
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cic_torch import BatchedCIC, PinModel  # noqa: E402

STATE = ("pos_d", "quat_d", "twist_d", "F_ff", "D_cmd", "D_set", "K", "integral_enabled", "mpc_active", "mpc_age",
         "I", "tau_prev", "q_posture")


def load(run):
    S = np.load(os.path.join(run, "steps.npz"))
    C = np.load(os.path.join(run, "cmds.npz"))
    return S, C["cmds"]


def cmd_tensors(c):
    """rows of cmds.npz -> dict of (m, k) float64 tensors for BatchedCIC.command()."""
    t = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64)  # noqa: E731
    return dict(pose_p=t(c[:, 1:4]), pose_q_xyzw=t(c[:, 4:8]), twist=t(c[:, 8:14]), wrench=t(c[:, 14:20]),
                stiffness=t(c[:, 20:26]), damping=t(c[:, 26:32]), integral=t(c[:, 32]))


class Decoder:
    def __init__(self, S, cmds, n_cand=6, k0=None):
        self.q = S["q"][:, :7].astype(np.float64)
        self.dq = S["dq"][:, :7].astype(np.float64)
        self.tau = S["tau"][:, :7].astype(np.float64)
        self.t = S["t"]
        self.cmds = cmds
        self.ct = cmd_tensors(cmds)
        self.nc = n_cand
        self.model = PinModel()
        self.ctrl = BatchedCIC(1 + n_cand, model=self.model)
        tc = cmds[:, 0]
        self.glast = np.r_[np.nonzero(np.diff(tc) != 0)[0], len(tc) - 1]   # last index of each same-time burst
        # controller start: first step with a non-zero torque command (activation); posture target = q read there
        nz = np.nonzero(np.abs(self.tau).max(1) > 0)[0]
        self.k_act = int(nz[0]) if k0 is None else k0

    def run(self, k_end=None, verbose=True):
        n = self.nc + 1
        K = len(self.q) if k_end is None else k_end
        ka = self.k_act
        qa = torch.as_tensor(self.q[ka - 1], dtype=torch.float64).repeat(n, 1)
        dqa = torch.as_tensor(self.dq[ka - 1], dtype=torch.float64).repeat(n, 1)
        c = self.ctrl
        c.activate(torch.arange(n), qa, dqa)
        sched = np.full(K, -1, dtype=np.int64)
        resid = np.full(K, np.nan)
        resid_none = np.full(K, np.nan)
        nxt = 0                                 # first command not yet delivered
        tc = self.cmds[:, 0]
        for k in range(ka, K):
            q = torch.as_tensor(self.q[k - 1], dtype=torch.float64).repeat(n, 1)
            dq = torch.as_tensor(self.dq[k - 1], dtype=torch.float64).repeat(n, 1)
            # candidates: 0 = nothing new; j = commands nxt .. nxt+j-1 arrived, the newest (nxt + j - 1) applies
            snap = {a: getattr(c, a).clone() for a in STATE}
            # commands published at the same /clock time come in one burst: the last of each burst is a candidate
            g0 = int(np.searchsorted(self.glast, nxt))
            ids = [int(self.glast[min(g0 + j - 1, len(self.glast) - 1)]) for j in range(1, n)]
            mask = torch.zeros(n, dtype=torch.bool)
            valid = [j for j in range(1, n) if g0 + j - 1 < len(self.glast)]
            mask[valid] = True
            if valid:
                rows = torch.as_tensor([0] + ids)
                c.command(mask, **{kk: v[rows] for kk, v in self.ct.items()})
            c.tau_prev[:] = torch.as_tensor(self.tau[k - 1], dtype=torch.float64)
            tau = c.step(q, dq, new_cmd_mask=mask)
            err = (tau - torch.as_tensor(self.tau[k], dtype=torch.float64)).abs().max(1).values.numpy()
            err[~mask.numpy()] = np.where(np.arange(n)[~mask.numpy()] == 0, err[~mask.numpy()], np.inf)
            best = int(np.argmin(err))
            resid[k], resid_none[k] = err[best], err[0]
            # commit the best candidate's state to all rows
            for a in STATE:
                v = getattr(c, a)
                v[:] = v[best].clone()
            if best > 0:
                sched[k] = ids[best - 1]
                nxt = ids[best - 1] + 1
            if verbose and k % 4800 == 0:
                print(f"  step {k}/{K} t {self.t[k]:.2f} next cmd {nxt}/{len(tc)} (t_pub {tc[min(nxt, len(tc) - 1)]:.3f}) "
                      f"resid p50 {np.nanmedian(resid[ka:k + 1]):.2e} max {np.nanmax(resid[ka:k + 1]):.2e}", flush=True)
        return sched, resid, resid_none


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--steps", type=int, default=None, help="only the first N steps")
    ap.add_argument("--n-cand", type=int, default=6)
    a = ap.parse_args()
    S, cmds = load(a.run)
    d = Decoder(S, cmds, a.n_cand)
    print(f"{a.run}: {len(S['q'])} steps, {len(cmds)} commands (t {cmds[0, 0]:.3f} .. {cmds[-1, 0]:.3f}), "
          f"controller active from step {d.k_act} (t {S['t'][d.k_act]:.3f})", flush=True)
    sched, resid, resid_none = d.run(a.steps)
    ok = resid[d.k_act:]
    ok = ok[np.isfinite(ok)]
    frac = float((ok <= 1e-3).mean())
    arrived = sched[sched >= 0]
    print(f"C0: resid median {np.median(ok):.2e}, p99 {np.percentile(ok, 99):.2e}, max {ok.max():.2e} Nm; "
          f"<= 1e-3 Nm on {100 * frac:.2f} % of {len(ok)} steps -> {'PASS' if frac >= 0.99 else 'FAIL'}")
    print(f"  commands seen by the controller: {len(np.unique(arrived))} of {len(cmds)} published "
          f"(others overwritten within one update)")
    np.savez(os.path.join(a.run, "c0.npz"), sched=sched, resid=resid, resid_none=resid_none, k_act=d.k_act)


if __name__ == "__main__":
    main()
