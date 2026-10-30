#!/usr/bin/env python3
# Pushing CI-MPC (push_ci_mpc.PushCiMpc + the plant observer) in its own process, for the real arm's 500 Hz sender
# (scripts/real/arm_id_real.py push --push-ctrl ci): a solve takes ~150 ms (H 10), the sender must not wait for it.
# Protocol: length-prefixed pickled tuples (send_msg / recv_msg) on stdin / stdout.
#   in  ("init", plant_kw, cfg_kw)                      -> out ("ready",)
#   in  ("start", s_est, s_start, target, speed)          observer box estimate at first contact, reference start/target
#   in  ("p", t, px, py)                                  measured pusher (TCP xy) at time t since contact, ~50 Hz
#   in  ("stop",)                                       -> exits
#   out ("plan", t, p, U, s_est, cost0, cost, solve_ms)   plan for the samples up to t (p = pusher at t), every period
# Offline twin: scripts/push_ci_offline.py ci_obs (same observer update and reference; replans every --period).
import os
import pickle
import select
import struct
import sys
import time

import numpy as np

from ci_mpc_planner.push_ci_mpc import PushCiMpc, PushMpcConfig, PushPlant, PushPlantParams, line_ref


def send_msg(fd, msg):
    b = pickle.dumps(msg)
    os.write(fd, struct.pack("<I", len(b)) + b)


def _read_exact(fd, n):
    buf = b""
    while len(buf) < n:
        chunk = os.read(fd, n - len(buf))
        if not chunk:
            raise EOFError
        buf += chunk
    return buf


def recv_msg(fd, timeout=None):
    """next message, or None if nothing arrives within timeout (None: block)."""
    if timeout is not None and not select.select([fd], [], [], timeout)[0]:
        return None
    return pickle.loads(_read_exact(fd, struct.unpack("<I", _read_exact(fd, 4))[0]))


def main():
    fin, fout = sys.stdin.fileno(), sys.stdout.fileno()
    period = float(os.environ.get("PUSH_CI_PERIOD", "0.2"))
    debug = os.environ.get("PUSH_CI_DEBUG") == "1"  # one stderr line per solve

    def send(msg):
        send_msg(fout, msg)

    mpc = model = None
    s_est = s_start = target = None
    speed = 0.02
    p_last, t_last, t_plan = None, None, -1e9
    while True:
        # block until something arrives, then drain everything pending (the observer runs on every sample)
        try:
            msgs = [recv_msg(fin)]
            while (m := recv_msg(fin, 0)) is not None:
                msgs.append(m)
        except EOFError:
            return
        for m in msgs:
            if m[0] == "init":
                prm = PushPlantParams(**m[1])
                cfg = PushMpcConfig(**m[2])
                model = PushPlant(prm)
                mpc = PushCiMpc(model, cfg)
                send(("ready",))
            elif m[0] == "start":
                s_est, s_start, target, speed = (np.asarray(m[1], float), np.asarray(m[2], float),
                                                 np.asarray(m[3], float), float(m[4]))
                p_last, t_last, t_plan = None, None, -1e9
                mpc.U = None
            elif m[0] == "p":
                p = np.array(m[2:4], float)
                if p_last is not None:
                    s_est = model.track(s_est, p_last, p)
                p_last, t_last = p, float(m[1])
            elif m[0] == "stop":
                return
        if s_est is None or p_last is None or t_last - t_plan < period - 1e-9:
            continue
        d = np.array(mpc.cfg.push_dir, float)
        S_ref = line_ref(np.r_[s_start[:2], s_start[2]], d, speed, max(0.0, (target - s_start[:2]) @ d),
                         t_last, mpc.cfg.H, mpc.cfg.dt)
        t0 = time.perf_counter()
        U, info = mpc.solve(np.r_[p_last, s_est], S_ref)
        t_plan = t_last
        if debug:
            print(f"push_ci_server: t {t_last:.2f} n_msgs {len(msgs)} solve {(time.perf_counter() - t0) * 1e3:.0f} ms "
                  f"cost {info['cost0']:.3g} -> {info['cost']:.3g}", file=sys.stderr, flush=True)
        send(("plan", t_last, p_last.copy(), U.copy(), s_est.copy(), info["cost0"], info["cost"],
              (time.perf_counter() - t0) * 1e3))


if __name__ == "__main__":
    main()
