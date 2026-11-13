#!/usr/bin/env python3
"""Object-state error the planner saw vs ground truth (perception stage 3a / 3b, 2026-11-13).

    python3 scripts/perception_eval.py RUN_DIR [RUN_DIR ...]      (dirs with traj.npz from push_c3plus)

Per run: position error (xy) median / p90 / max, yaw error (box yaw mod 90 deg), velocity error, split into
"moving" (|v_gt| > 5 mm/s) and "still", and the lag that best aligns the observed track with ground truth (cross-
correlation of x over -0.3..0.3 s). Rows with no observation (NaN, e.g. before the first track) are skipped. Runs from
before 2026-11-13 14:00 logged only observed rows (aligned to the end; approximate across resets).
"""
import sys

import numpy as np


def wrap90(a):
    return (a + np.pi / 4) % (np.pi / 2) - np.pi / 4


def evaluate(d):
    z = np.load(f"{d}/traj.npz", allow_pickle=True)
    if "obs_obj" not in z or len(z["obs_obj"]) == 0:
        return None
    n = len(z["obs_obj"])
    t, obj, yaw = z["t"][-n:], z["obj"][-n:], z["yaw"][-n:]      # obs rows are appended with the last n rows
    oo, oy, ov = z["obs_obj"], z["obs_yaw"], z["obs_v"]
    ok = np.isfinite(oo[:, 0])
    t, obj, yaw, oo, oy, ov = t[ok], obj[ok], yaw[ok], oo[ok], oy[ok], ov[ok]
    n = len(t)
    e = np.hypot(*(oo[:, :2] - obj[:, :2]).T)
    ey = np.abs(wrap90(oy - yaw))
    vgt = np.gradient(obj[:, :2], t, axis=0)
    ev = np.hypot(*(ov[:, :2] - vgt).T)
    mov = np.hypot(*vgt.T) > 0.005
    dt = np.median(np.diff(t))
    lags = np.arange(-int(0.3 / dt), int(0.3 / dt) + 1)
    def lag_err(k):
        a, b = (oo[k:, 0], obj[:n - k, 0]) if k >= 0 else (oo[:n + k, 0], obj[-k:, 0])
        return np.mean(np.abs(a - b))
    best = lags[np.argmin([lag_err(k) for k in lags])] * dt
    out = dict(n=n, pos_med=np.median(e), pos_p90=np.percentile(e, 90), pos_max=e.max(),
               pos_mov=np.median(e[mov]) if mov.any() else np.nan, pos_still=np.median(e[~mov]) if (~mov).any() else np.nan,
               yaw_med=np.degrees(np.median(ey)), yaw_p90=np.degrees(np.percentile(ey, 90)),
               vel_mov=np.median(ev[mov]) if mov.any() else np.nan, lag=best)
    return out


def main():
    print("| run | n | pos med / p90 / max mm | moving / still mm | yaw med / p90 deg | vel err moving mm/s | lag ms |")
    print("|---|---|---|---|---|---|---|")
    for d in sys.argv[1:]:
        r = evaluate(d)
        if r is None:
            print(f"| {d} | no obs | | | | | |")
            continue
        print(f"| {d} | {r['n']} | {r['pos_med'] * 1e3:.1f} / {r['pos_p90'] * 1e3:.1f} / {r['pos_max'] * 1e3:.0f} | "
              f"{r['pos_mov'] * 1e3:.1f} / {r['pos_still'] * 1e3:.1f} | {r['yaw_med']:.1f} / {r['yaw_p90']:.1f} | "
              f"{r['vel_mov'] * 1e3:.0f} | {r['lag'] * 1e3:.0f} |")


if __name__ == "__main__":
    main()
