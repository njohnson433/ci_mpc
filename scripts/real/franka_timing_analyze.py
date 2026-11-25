#!/usr/bin/env python3
"""Analyse franka_hardware's per-cycle timing log (FRANKA_TIMING_LOG, ci_mpc 2026-11-25).

Rows: t_read0, t_read1, t_write0, t_write1 [s, CLOCK_MONOTONIC], robot_time [s], success_rate, wrote.
For every lost command (drop of the robot's rolling 100-cycle success rate) it shows what the PC did around it:
  - robot_time gap  -> the PC missed a robot state (the loop was late by >= 1 cycle)
  - slow send       -> state received, command sent late (read->write > SLOW_MS)
  - neither         -> the PC sent on time: the packet was lost / late on the network / driver side
Usage: franka_timing_analyze.py <log.bin> [--slow-ms 0.3]
"""
import argparse

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("log")
ap.add_argument("--slow-ms", type=float, default=0.3)
a = ap.parse_args()

d = np.fromfile(a.log, dtype=np.float64).reshape(-1, 7)
r0, r1, w0, w1, rt, sr, wrote = d.T
m = wrote > 0
print(f"{len(d)} cycles, {m.sum()} with a command sent, {rt[-1] - rt[0]:.1f} s robot time")
d, r0, r1, w0, w1, rt, sr = d[m], r0[m], r1[m], w0[m], w1[m], rt[m], sr[m]

ms = lambda x: 1e3 * x
steps = np.rint(ms(np.diff(rt))).astype(int)  # robot cycles between consecutive reads
wait = ms(r1 - r0)          # time blocked in readOnce
compute = ms(w0 - r1)       # controllers' update (state in -> write start)
send = ms(w1 - w0)          # writeOnce
r2w = ms(w1 - r1)           # state received -> command sent
loop = ms(np.diff(r0))      # loop period (wall)

pc = lambda x: "  ".join(f"p{q} {np.percentile(x, q):.3f}" for q in (50, 99, 99.9)) + f"  max {x.max():.3f}"
print(f"readOnce wait   [ms] {pc(wait)}")
print(f"compute         [ms] {pc(compute)}")
print(f"writeOnce       [ms] {pc(send)}")
print(f"read->sent      [ms] {pc(r2w)}")
print(f"loop period     [ms] {pc(loop)}")
print(f"robot cycles per read: " + ", ".join(f"{k}: {int((steps == k).sum())}" for k in np.unique(steps)))

# lost commands: success rate (fraction of the last 100) falls between consecutive cycles
drop = np.where(np.diff(sr) < -1e-6)[0] + 1
print(f"\nlost-command events (success-rate drops): {len(drop)}")
kinds = {"robot_time gap": 0, "slow send": 0, "PC on time (network/driver)": 0}
for i in drop:
    lo = max(0, i - 3)
    gap = (steps[lo:i] > 1).any() if i > 0 else False
    slow = (r2w[lo:i + 1] > a.slow_ms).any()
    k = "robot_time gap" if gap else ("slow send" if slow else "PC on time (network/driver)")
    kinds[k] += 1
for k, v in kinds.items():
    print(f"  {k:28s} {v}")

print("\nfirst 12 events (rows i-3 .. i: steps, wait, compute, read->sent [ms], success):")
for i in drop[:12]:
    print(f" t {rt[i] - rt[0]:7.3f} s")
    for j in range(max(1, i - 3), i + 1):
        print(f"    steps {steps[j - 1]}  wait {wait[j]:.3f}  compute {compute[j]:.3f}  r->s {r2w[j]:.3f}  sr {sr[j]:.2f}")
