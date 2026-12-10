import os as _os
import sys as _sys
_ENV = {"OPENBLAS_CORETYPE": "Haswell",                  # numpy's OpenBLAS: same kernels on every machine (Euler AMD nodes
        "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}   # pick AVX-512 otherwise); 1 thread
if __name__ == "__main__" and any(_os.environ.get(k) != v for k, v in _ENV.items()):   # direct runs only: an
    # importer (replay_vec) has its own guard, and re-exec after Kit started (Kit changes a thread var) loops forever     # must be set before Python loads numpy -> re-exec with them
    _os.environ.update(_ENV)
    _os.execv(_sys.executable, [_sys.executable] + _sys.argv)
#!/usr/bin/env python3
"""C0: torch controller port vs the C++ controller on a reference run (no simulation), and the per-step command
schedule the C++ controller actually used.

The ros2_control pipeline delivers MpcCommands asynchronously (ROS), so which command the 240 Hz controller saw at each
physics step is not in any log. It is decoded here: the torch controller is teacher-forced on the logged state
(q, dq at step k -> logged torque at step k, which is applied during step k+1; tau_prev = the logged torque of step k-1), and at each step the candidates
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
    """Beam decoder. Hold phases make a greedy choice ambiguous: the planner re-sends an IDENTICAL command every ~13
    steps (54 ms, just over the 50 ms timeout), and an identical command changes nothing but mpc_age, so its arrival
    step is invisible until a timeout fires (or not) up to 13 steps later. Every candidate within tol is kept as a
    hypothesis (deduplicated on next command / mpc_age / mpc_active), at most `beam`; the schedule is backtracked from
    the best hypothesis at the end."""

    def __init__(self, S, cmds, n_cand=6, k0=None, beam=24, tol=1e-4):
        self.q = S["q"][:, :7].astype(np.float64)
        self.dq = S["dq"][:, :7].astype(np.float64)
        self.tau = S["tau"][:, :7].astype(np.float64)
        self.t = S["t"]
        self.cmds = cmds
        self.ct = cmd_tensors(cmds)
        self.nc, self.beam, self.tol = n_cand, beam, tol
        # the torque logged at step k is computed from the state logged at step k (the post-step logger reads the effort
        # after the controller has written the command for the next step): lag 0 -> median 7e-8 Nm, lag 1 -> 0.12 Nm
        self.lag = 0
        self.model = PinModel()
        self.R = beam * (1 + n_cand)
        self.ctrl = BatchedCIC(self.R, model=self.model)
        tc = cmds[:, 0]
        self.glast = np.r_[np.nonzero(np.diff(tc) != 0)[0], len(tc) - 1]   # last index of each same-time burst
        # controller start: first step with a non-zero torque command (activation); posture target = q read there
        nz = np.nonzero(np.abs(self.tau).max(1) > 0)[0]
        self.k_act = int(nz[0]) if k0 is None else k0

    def run(self, k_end=None, verbose=True):
        nc1, B, R = self.nc + 1, self.beam, self.R
        K = len(self.q) if k_end is None else k_end
        ka = self.k_act
        c = self.ctrl
        c.activate(torch.arange(R), torch.as_tensor(self.q[ka - 1]).repeat(R, 1),
                   torch.as_tensor(self.dq[ka - 1]).repeat(R, 1))
        hs = {a: getattr(c, a)[:1].clone() for a in STATE}      # hypothesis states, stacked (H, ...)
        hn = np.zeros(1, dtype=np.int64)                          # next command not yet delivered, per hypothesis
        par = np.zeros((K, B), dtype=np.int32)
        arr = np.full((K, B), -1, dtype=np.int64)
        resid = np.full(K, np.nan)
        resid_none = np.full(K, np.nan)
        nbeam = np.zeros(K, dtype=np.int32)
        tc = self.cmds[:, 0]
        ng = len(self.glast)
        for k in range(ka, K):
            qk = torch.as_tensor(self.q[k - self.lag]).repeat(R, 1)
            dqk = torch.as_tensor(self.dq[k - self.lag]).repeat(R, 1)
            mo = self.model.compute(self.q[k - self.lag][None], self.dq[k - self.lag][None])
            mo = tuple(np.repeat(x, R, axis=0) for x in mo)
            H = len(hn)
            ids = np.full(R, -1, dtype=np.int64)
            src = torch.as_tensor(np.minimum(np.arange(R) // nc1, H - 1))
            for a in STATE:
                getattr(c, a)[:] = hs[a][src]
            for h in range(H):
                g0 = int(np.searchsorted(self.glast, hn[h]))
                for j in range(1, nc1):
                    # causal: a command published at /clock t_pub cannot arrive before that sim time (+ one 60 Hz frame:
                    # the logged step time and /clock are both frame-quantised)
                    if g0 + j - 1 < ng and tc[self.glast[g0 + j - 1]] <= self.t[k] + 1.0 / 60.0 + 1e-6:
                        ids[h * nc1 + j] = self.glast[g0 + j - 1]
            mask = torch.as_tensor(ids >= 0)
            if bool(mask.any()):
                rows = torch.as_tensor(np.maximum(ids, 0))
                c.command(mask, **{kk: v[rows] for kk, v in self.ct.items()})
            c.tau_prev[:] = torch.as_tensor(self.tau[k - 1])
            tau = c.step(qk, dqk, new_cmd_mask=mask, model_out=mo)
            err = (tau - torch.as_tensor(self.tau[k])).abs().max(1).values.numpy()
            valid = np.zeros(R, dtype=bool)
            for h in range(H):
                valid[h * nc1] = True
                valid[h * nc1 + 1:(h + 1) * nc1] = ids[h * nc1 + 1:(h + 1) * nc1] >= 0
            err[~valid] = np.inf
            resid[k] = err.min()
            resid_none[k] = err[0]
            order = np.argsort(err, kind="stable")
            keep = [r for r in order if err[r] <= self.tol] or [r for r in order[:B] if np.isfinite(err[r])]
            age = c.mpc_age.numpy()
            act = c.mpc_active.numpy()
            # dedup: same age / activity / set-point content = same future; keep the one furthest along the command
            # list (identical re-sent commands: any of them leaves the same state)
            sp = torch.cat((c.pos_d, c.quat_d, c.twist_d, c.F_ff, c.K, c.D_cmd), 1).numpy().round(9)
            best = {}
            for r in keep:
                h = r // nc1
                nxt = int(ids[r]) + 1 if ids[r] >= 0 else int(hn[h])
                key = (int(round(age[r] * 240)), bool(act[r]), bool(c.integral_enabled[r]), sp[r].tobytes())
                if key not in best:
                    if len(best) == B:
                        continue
                    best[key] = (r, nxt)
                elif nxt > best[key][1]:
                    best[key] = (r, nxt)
            sel = np.array([r for r, _ in best.values()], dtype=np.int64)
            par[k, :len(sel)] = sel // nc1
            arr[k, :len(sel)] = ids[sel]
            hn = np.array([nx for _, nx in best.values()], dtype=np.int64)
            st_ = torch.as_tensor(sel)
            hs = {a: getattr(c, a)[st_].clone() for a in STATE}
            nbeam[k] = len(sel)
            if verbose and k % 4800 == 0:
                print(f"  step {k}/{K} t {self.t[k]:.2f} next cmd {hn[0]}/{len(tc)} "
                      f"(t_pub {tc[min(hn[0], len(tc) - 1)]:.3f}) beam {len(hn)} resid p50 "
                      f"{np.nanmedian(resid[ka:k + 1]):.2e} max {np.nanmax(resid[ka:k + 1]):.2e}", flush=True)
        # backtrack from the best final hypothesis (index 0)
        sched = np.full(K, -1, dtype=np.int64)
        b = 0
        for k in range(K - 1, ka - 1, -1):
            sched[k] = arr[k, b]
            b = par[k, b]
        self.nbeam = nbeam
        return sched, resid, resid_none


def main():
    torch.set_num_threads(2)   # small batched tensors: more threads only add overhead (and contention)
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--steps", type=int, default=None, help="only the first N steps")
    ap.add_argument("--n-cand", type=int, default=6)
    ap.add_argument("--beam", type=int, default=24)
    a = ap.parse_args()
    S, cmds = load(a.run)
    d = Decoder(S, cmds, a.n_cand, beam=a.beam)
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
    print(f"  beam size: median {np.median(d.nbeam[d.k_act:]):.0f}, max {d.nbeam.max()}")
    np.savez(os.path.join(a.run, "c0.npz"), sched=sched, resid=resid, resid_none=resid_none, k_act=d.k_act)


if __name__ == "__main__":
    main()
