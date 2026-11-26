#!/usr/bin/env python3
"""P1b check (docs/DESIGN_batched_c3plus.md): fused Triton ADMM iterations vs the torch reference of batched_qp.solve_qp.

  qp    : the captured regression-set QPs (c3_batched_check.capture), torch vs triton: max |X|, |V| difference, and
          time per QP at batch sizes up to --max-batch (QPs tiled)
  c3    : full batched C3+ (batched_c3.solve_batch) torch vs triton on regression-set solves: u0 / plan difference + time
Short GPU bursts only (seconds); run with no robot session active.
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import c3_batched_check as CB  # noqa: E402


def tile(p, reps, torch):
    import dataclasses
    return type(p)(**{f.name: getattr(p, f.name).repeat(reps, *([1] * (getattr(p, f.name).dim() - 1)))
                      for f in dataclasses.fields(p)})


def timed(fn, torch, n=3):
    fn()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        r = fn()
    torch.cuda.synchronize()
    return r, (time.time() - t) / n


def qp(a):
    import torch
    from ci_mpc_planner.c3plus.batched_qp import solve_qp
    solves = CB.load_solves(a.reg, a.max_solves)
    qps, scaled, _ = CB.capture(solves)
    qps = [q for q in qps if q["z"] is not None and q["status"] in (1, 2)]
    p = CB.batch_of(qps, solves, scaled, torch, torch.device("cuda"))
    kw = dict(iters=a.iters, rho_rel=0.1, adapt_every=25)
    rt = solve_qp(p, backend="torch", **kw)
    rk = solve_qp(p, backend="triton", **kw)
    dx = (rt["X"] - rk["X"]).abs().amax().item()
    du = (torch.cat([rt["U"], rt["Lam"]], 2) - torch.cat([rk["U"], rk["Lam"]], 2)).abs().amax().item()
    du0 = (rt["U"][:, 0] - rk["U"][:, 0]).abs().amax().item()
    print(f"{len(qps)} QPs, {a.iters} iterations: torch vs triton max |dX| {dx:.1e}  max |dV| {du:.1e}  max |du0| {du0:.1e}"
          f"  box viol torch {rt['prim'].max().item():.1e} triton {rk['prim'].max().item():.1e}", flush=True)
    b0 = len(qps)
    for reps in [1, 4, 16, 64]:
        if b0 * reps > a.max_batch:
            break
        pt = tile(p, reps, torch)
        _, tt = timed(lambda: solve_qp(pt, backend="torch", **kw), torch, 2)
        _, tk = timed(lambda: solve_qp(pt, backend="triton", **kw), torch, 2)
        print(f"  batch {b0 * reps:6d}: torch {tt * 1e3:7.1f} ms ({tt / (b0 * reps) * 1e6:6.1f} us/QP)  triton "
              f"{tk * 1e3:7.1f} ms ({tk / (b0 * reps) * 1e6:6.1f} us/QP)  speed-up {tt / tk:4.1f}x", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["qp"])
    ap.add_argument("--reg", default=CB.REG)
    ap.add_argument("--max-solves", type=int, default=60)
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--max-batch", type=int, default=20000)
    a = ap.parse_args()
    dict(qp=qp)[a.cmd](a)


if __name__ == "__main__":
    main()
