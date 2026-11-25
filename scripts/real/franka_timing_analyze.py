#!/usr/bin/env python3
"""Analyse franka_hardware's per-cycle timing log (FRANKA_TIMING_LOG, ci_mpc 2026-11-25).

Rows: t_read0, t_read1, t_write0, t_write1 [s, CLOCK_MONOTONIC], robot_time [s], success_rate, wrote.
For every lost command (drop of the robot's rolling 100-cycle success rate) it shows what the PC did around it:
  - robot_time gap  -> the PC missed a robot state (the loop was late by >= 1 cycle)
  - slow send       -> state received, command sent late (read->write > SLOW_MS)
  - neither         -> the PC sent on time: the packet was lost / late on the network / driver side
With 21 columns (q_meas[7], q_cmd[7] appended, 2026-11-25 later build) it also prints where joint vibration lives:
spectrum of the commanded vs measured joint acceleration (1 kHz) while the arm moves -> hum in our command or in the
robot's tracking.
Usage: franka_timing_analyze.py <log.bin> [--slow-ms 0.3] [--cols 21|7]
"""
import argparse

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("log")
ap.add_argument("--slow-ms", type=float, default=0.3)
ap.add_argument("--cols", type=int, default=21)
a = ap.parse_args()

d = np.fromfile(a.log, dtype=np.float64).reshape(-1, a.cols)
r0, r1, w0, w1, rt, sr, wrote = d[:, :7].T
m = wrote > 0
print(f"{len(d)} cycles, {m.sum()} with a command sent, {rt[-1] - rt[0]:.1f} s robot time")
d, r0, r1, w0, w1, rt, sr = d[m], r0[m], r1[m], w0[m], w1[m], rt[m], sr[m]
qm, qc = (d[:, 7:14], d[:, 14:21]) if a.cols == 21 else (None, None)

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

if qc is not None and np.abs(qc).sum() > 0:
    # joint acceleration by second differences on the robot clock (1 ms); spectra while moving (|dq_cmd| > 0.02 rad/s)
    acc = lambda q: np.diff(q, 2, axis=0) / 1e-6
    vc = np.diff(qc, axis=0) / 1e-3
    mov = np.abs(vc[1:]).max(1) > 0.02
    ac, am = acc(qc)[mov], acc(qm)[mov]
    print(f"\njoint acceleration while moving ({mov.sum() / 1000:.1f} s): rms per joint [rad/s^2]")
    print("  command :", np.round(np.sqrt((ac ** 2).mean(0)), 2))
    print("  measured:", np.round(np.sqrt((am ** 2).mean(0)), 2))
    f = np.fft.rfftfreq(len(ac), 1e-3)
    bands = [(5, 30), (30, 80), (80, 200), (200, 500)]
    print("  band power share (sum over joints), command | measured:")
    Pc = (np.abs(np.fft.rfft(ac - ac.mean(0), axis=0)) ** 2).sum(1)
    Pm = (np.abs(np.fft.rfft(am - am.mean(0), axis=0)) ** 2).sum(1)
    for lo, hi in bands:
        b = (f >= lo) & (f < hi)
        print(f"    {lo:3d}-{hi:3d} Hz  {100 * Pc[b].sum() / Pc.sum():5.1f} % | {100 * Pm[b].sum() / Pm.sum():5.1f} %")
    for name, P in (("command", Pc), ("measured", Pm)):
        k = np.argsort(P[f > 5])[-3:][::-1]
        print(f"  top peaks {name}: " + ", ".join(f"{f[f > 5][i]:.0f} Hz" for i in k))
