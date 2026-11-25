"""Push-process KPIs for Isaac declutter runs (user 2026-11-25: not just "reached" - HOW the goal was reached).

Per push (one goal of push_c3plus, from traj.npz / run.log / log.jsonl), then per config (median over pushes, or totals):
  outcome     reached; neighbour displacement = max movement of any other pin during the push [mm]
  efficiency  approach time (push start -> first contact) and push time (first contact -> end) [s]; repositionings
              (C3 -> repos switches); path ratio = pin path length / straight start-end distance; tip path / pin progress;
              static share = time with the tip within 2 mm of the pin and the pin moving < 2 mm/s, over the push time
  path        max sideways deviation from the plan line [mm]; drift = that / mm moved; |yaw change| beyond the goal's need
  smoothness  contact breaks (tip gap > 3 mm after contact, during C3) per push; backtracking = share of pin path length
              moving away from the goal; tip jerk RMS [m/s^3] while in C3
  real time   planner wall ms median / p90 (log.jsonl)
Contact = C3+'s own pin geometry (nearest_to_sphere), tip below 15 mm.

  python3 scripts/sim/multi_pin/push_kpis.py OUT_DIR CONFIG [CONFIG ...] [--seeds a-b]
"""
import glob
import json
import os
import re
import sys

import numpy as np

R = "/home/njohnson/franka_ros2_ws/src/ci_mpc"
sys.path.insert(0, R + "/ci_mpc_planner")
from ci_mpc_planner.c3plus.lcs import ObjectGeometry, quat_to_mat, quat_yaw  # noqa: E402
from ci_mpc_planner.c3plus.objects import make_object  # noqa: E402

G = ObjectGeometry(make_object("pin", 0.0226), 4)
R_TIP = 0.00307


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def gap(e, p, yaw):
    phi, _, _ = G.nearest_to_sphere(np.array([e[0], e[1], 0.008]), quat_to_mat(quat_yaw(yaw)), np.array([p[0], p[1], G.h]))
    return phi - R_TIP


def push_kpis(run):
    Z = np.load(run + "/traj.npz", allow_pickle=True)
    log = open(run + "/run.log").read()
    goals = [tuple(map(float, m)) for m in re.findall(r"push pin \d+ to \(([-0-9.]+), ([-0-9.]+), ([-0-9.]+) deg\)", log)]
    reached = {int(m.group(1)) for m in re.finditer(r"goal (\d+) reached", log)}
    out = []
    for gi, gl in enumerate(goals):
        m = np.where(Z["goal"] == gi)[0]
        if len(m) < 10:
            continue
        t, P, Y, E, M = Z["t"][m], Z["obj"][m, :2], Z["yaw"][m], Z["ee"][m], Z["mode"][m]
        C = Z["clutter"][m] if "clutter" in Z.files else None
        g = np.array(gl[:2])
        p0 = P[0]
        Lr = float(np.linalg.norm(g - p0))
        u = (g - p0) / max(Lr, 1e-9)
        n = np.array([-u[1], u[0]])
        gp = np.array([gap(E[i], P[i], Y[i]) if E[i, 2] < 0.015 else 1.0 for i in range(len(t))])
        inc = gp <= 0.002
        if not inc.any():
            out.append(dict(reached=gi in reached, contact=False)); continue
        i0 = int(np.argmax(inc))
        dt = np.diff(t, prepend=t[0])
        seg = slice(i0, len(t))
        Pp = P[seg]
        steps = np.linalg.norm(np.diff(Pp, axis=0), axis=1)
        path = float(steps.sum())
        net = float(np.linalg.norm(Pp[-1] - Pp[0]))
        # backtracking: pin path moving away from the goal
        dgoal = np.linalg.norm(g - Pp, axis=1)
        away = float(np.clip(np.diff(dgoal), 0, None).sum())
        cross = np.abs((P - p0) @ n)
        moved = float(np.linalg.norm(P - p0, axis=1).max())
        v = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1) / np.maximum(np.diff(t), 1e-3)]
        static = float((dt[seg] * ((gp[seg] <= 0.002) & (v[seg] < 0.002))).sum())
        dur = float(t[-1] - t[i0])
        # contact breaks during C3 after first contact
        c3 = M[seg] == 0
        ing = gp[seg]
        breaks = int(np.sum((ing[1:] > 0.003) & (ing[:-1] <= 0.002) & c3[1:]))
        # repositionings
        nrep = int(np.sum((M[1:] == 1) & (M[:-1] != 1)))
        # tip path vs pin progress
        tip_path = float(np.linalg.norm(np.diff(E[seg, :2], axis=0), axis=1).sum())
        prog = float(Lr - np.linalg.norm(g - P[-1]))
        # jerk RMS of the tip while in C3
        jr = np.nan
        if c3.sum() > 6:
            Et, tt = E[seg][c3], t[seg][c3]
            if len(tt) > 6 and np.all(np.diff(tt) > 0):
                vel = np.gradient(Et[:, :2], tt, axis=0)
                acc = np.gradient(vel, tt, axis=0)
                jk = np.gradient(acc, tt, axis=0)
                jr = float(np.sqrt(np.mean(np.sum(jk ** 2, 1))))
        yaw_need = abs(wrap(np.radians(gl[2]) - Y[0]))
        yaw_tot = float(np.abs(np.diff(np.unwrap(Y))).sum())
        nb = np.nan
        if C is not None and C.shape[1]:
            nb = 1e3 * float(np.linalg.norm(C[:, :, :2] - C[0:1, :, :2], axis=2).max())
        out.append(dict(reached=gi in reached, contact=True, approach=float(t[i0] - t[0]), push=dur, nrep=nrep,
                        path_ratio=path / max(net, 1e-3) if net > 0.003 else np.nan,
                        tip_per_prog=tip_path / prog if prog > 0.003 else np.nan,
                        static=static / max(dur, 1e-3), cross_max=1e3 * float(cross.max()),
                        drift=float(cross.max() / moved) if moved > 0.005 else np.nan,
                        yaw_extra=float(np.degrees(max(yaw_tot - yaw_need, 0.0))), breaks=breaks,
                        backtrack=away / max(path, 1e-6) if path > 0.003 else np.nan, jerk=jr, nb_mm=nb))
    return out


def horizon_kpis(run):
    """C3's predicted pin trajectory (log.jsonl 'hz', per solve) against the plan line of its push: heading error of the
    planned pin motion, cross-track change planned within the horizon, planned progress along the line."""
    log = open(run + "/run.log").read()
    goals = [tuple(map(float, m)) for m in re.findall(r"push pin \d+ to \(([-0-9.]+), ([-0-9.]+), ([-0-9.]+) deg\)", log)]
    Z = np.load(run + "/traj.npz", allow_pickle=True)
    start = {}
    for gi in range(len(goals)):
        m = np.where(Z["goal"] == gi)[0]
        if len(m):
            start[gi] = Z["obj"][m[0], :2]
    H = []
    for l in open(run + "/log.jsonl"):
        x = json.loads(l)
        hz, gi = x.get("hz"), x.get("goal")
        if not hz or x.get("mode") != "c3" or gi not in start or gi >= len(goals):
            continue
        hz = np.asarray(hz)
        p0, g = start[gi], np.array(goals[gi][:2])
        L = np.linalg.norm(g - p0)
        if L < 0.01:
            continue
        u = (g - p0) / L
        n = np.array([-u[1], u[0]])
        d = hz[-1, :2] - hz[0, :2]
        if np.linalg.norm(d) < 0.001:
            continue                                     # the horizon does not move the pin: no heading
        c0, c1 = abs((hz[0, :2] - p0) @ n), abs((hz[-1, :2] - p0) @ n)
        H.append((np.degrees(np.arccos(np.clip(d @ u / np.linalg.norm(d), -1, 1))), 1e3 * (c1 - c0), 1e3 * (d @ u)))
    return H


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sd = [a for a in sys.argv[1:] if a.startswith("--seeds=")]
    lo, hi = (map(int, sd[0].split("=")[1].split("-")) if sd else (0, 99))
    out_dir = args[0]
    print(f"{'config':16s} {'pushes':>6s} {'reach':>6s} {'nb mm':>6s} {'appr s':>6s} {'push s':>6s} {'repos':>5s} "
          f"{'path x':>6s} {'tip/prog':>8s} {'static':>6s} {'side mm':>7s} {'drift':>5s} {'yaw+':>5s} {'breaks':>6s} "
          f"{'back':>5s} {'jerk':>6s} {'ms med/p90':>10s}")
    for cfg in args[1:]:
        rows, ms = [], []
        for run in sorted(glob.glob(os.path.join(out_dir, cfg, "s*"))):
            s = int(os.path.basename(run)[1:])
            if not (lo <= s <= hi) or not os.path.exists(run + "/traj.npz"):
                continue
            rows += push_kpis(run)
            for l in open(run + "/log.jsonl"):
                ms.append(json.loads(l).get("wall_ms", np.nan))
        cr = [r for r in rows if r.get("contact")]
        if not cr:
            print(cfg, "no pushes"); continue
        A = {k: np.array([r[k] for r in cr], float) for k in cr[0] if k not in ("contact",)}
        med = lambda k: np.nanmedian(A[k])  # noqa: E731
        print(f"{cfg:16s} {len(rows):6d} {int(sum(r['reached'] for r in rows)):6d} {med('nb_mm'):6.1f} {med('approach'):6.1f} "
              f"{med('push'):6.1f} {np.nanmean(A['nrep']):5.1f} {med('path_ratio'):6.2f} {med('tip_per_prog'):8.1f} "
              f"{100 * med('static'):5.0f}% {med('cross_max'):7.1f} {med('drift'):5.2f} {med('yaw_extra'):5.0f} "
              f"{np.nanmean(A['breaks']):6.1f} {100 * med('backtrack'):4.0f}% {med('jerk'):6.2f} "
              f"{np.nanmedian(ms):4.0f}/{np.nanpercentile(ms, 90):<4.0f}")
    print("\nhorizon vs the plan line (C3 solves in contact mode whose horizon moves the pin >= 1 mm; needs log.jsonl 'hz'):")
    for cfg in args[1:]:
        H = []
        for run in sorted(glob.glob(os.path.join(out_dir, cfg, "s*"))):
            s_ = int(os.path.basename(run)[1:])
            if lo <= s_ <= hi and os.path.exists(run + "/traj.npz"):
                H += horizon_kpis(run)
        if not H:
            print(f"  {cfg:16s}: no horizons logged"); continue
        H = np.array(H)
        print(f"  {cfg:16s}: solves {len(H):5d} | heading error median {np.median(H[:, 0]):4.0f} deg, > 45 deg {100 * np.mean(H[:, 0] > 45):3.0f} %"
              f" | planned move away from the line median {np.median(H[:, 1]):+5.2f} mm, > 1 mm {100 * np.mean(H[:, 1] > 1):3.0f} %"
              f" | planned progress along the line median {np.median(H[:, 2]):+5.1f} mm per horizon")
    print("medians over pushes (repos, breaks: means); nb mm = max other-pin displacement during the push; path x = pin path /"
          " straight; tip/prog = tip path per mm of pin progress; static = in contact and pin < 2 mm/s; side mm = max"
          " sideways from the plan line; drift = side / mm moved; yaw+ = rotation beyond the goal's need [deg]; back ="
          " share of pin path moving away from the goal")


if __name__ == "__main__":
    main()
