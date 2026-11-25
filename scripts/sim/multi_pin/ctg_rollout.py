"""Rollout cost-to-go for C3+'s sampling layer (deep dive 2026-11-25, docs/declutter_deep_dive.md) + its validation.

V(x) for a pin pose and a tip position (a candidate contact or the current one):
  roll the honest quasi-static model forward (the same LCS C3+ plans with, re-linearised every step, exact LCP) with the
  policy "move the tip along the current contact normal at push speed v" until the pin stops approaching the goal, is
  within eps of it, or T_max; then V = push time + [d_end > eps] (T_repos + d_end / v).
  v and T_repos are measured in Isaac (PDGlsRCside: pin speed 40 mm/s median while pushed, repositioning phase 2.1 s).
Validation on Isaac runs: at in-contact moments of reached goals, compare against the ACTUAL time to the goal from that
moment: V (rollout), C3's own 0.9 s cost 'curr' (what the sampling layer compares today) and the plain distance D / v.

  python3 scripts/sim/multi_pin/ctg_rollout.py RUN_DIR [RUN_DIR ...]
"""
import json
import math
import os
import re
import sys

import numpy as np

R = "/home/njohnson/franka_ros2_ws/src/ci_mpc"
sys.path[:0] = [R + "/ci_mpc_planner", R + "/scripts/isaac", R + "/scripts/real", R + "/scripts/sim/multi_pin"]
from ci_mpc_planner.c3plus.c3plus import solve_lcp  # noqa: E402
from ci_mpc_planner.c3plus.lcs import IPE, IPO, IQ, NX, quat_to_mat, quat_yaw  # noqa: E402
import e2_neighbours_robot as E2  # noqa: E402

V_PUSH, T_REPOS, EPS, T_MAX, R_TIP = 0.040, 2.1, 0.005, 6.0, 0.00307
POLICY = os.environ.get("CTG_POLICY", "goal")


def yaw_of(q):
    return 2 * math.atan2(q[3], q[0])


class CTG:
    def __init__(self, goal):
        self.c, self.g = E2.make(goal, 0, False)
        self.fac = self.c.fac
        self.dt = self.fac.pp.dt

    def state(self, pin, tip_xy):
        x = np.zeros(NX)
        x[IPE] = [tip_xy[0], tip_xy[1], 0.008]
        x[IQ] = quat_yaw(pin[2])
        x[IPO] = [pin[0], pin[1], self.g.h]
        return x

    def value(self, pin, tip_xy, goal_xy, trace=False):
        x = self.state(pin, tip_xy)
        g = np.asarray(goal_xy, float)
        # start in contact (as C3+ scores candidates, repos_eval_contact): tip moved along the contact normal onto the
        # surface, 0.5 mm in
        R0 = quat_to_mat(x[IQ] / np.linalg.norm(x[IQ]))
        phi0, _, n0 = self.g.nearest_to_sphere(x[IPE], R0, x[IPO])
        gap0 = phi0 - self.fac.pp.ee_radius
        if gap0 > 0:
            n0 = np.array([n0[0], n0[1], 0.0]) / max(np.linalg.norm(np.asarray(n0)[:2]), 1e-9)
            x[IPE] = x[IPE] + (gap0 + 0.0005) * n0
        d0 = float(np.linalg.norm(x[IPO][:2] - g))
        best_d, t, n_stall = d0, 0.0, 0
        path = [x[IPO][:2].copy()]
        while t < T_MAX and best_d > EPS:
            R_o = quat_to_mat(x[IQ] / np.linalg.norm(x[IQ]))
            phi, _, nrm = self.g.nearest_to_sphere(x[IPE], R_o, x[IPO])
            if POLICY == "goal":            # tip moves toward the goal (the pin goes where the contact lets it)
                n = np.r_[g - x[IPO][:2], 0.0]
            else:                            # tip moves along the contact normal
                n = np.array([nrm[0], nrm[1], 0.0])
            n /= max(np.linalg.norm(n), 1e-9)
            u = V_PUSH * self.dt * n
            L = self.fac.build(x)
            lam = solve_lcp(L.F, L.E @ x + L.H @ u + L.c)
            x = L.A @ x + L.B @ u + L.D @ lam + L.d
            x[IQ] /= np.linalg.norm(x[IQ])
            t += self.dt
            d = float(np.linalg.norm(x[IPO][:2] - g))
            path.append(x[IPO][:2].copy())
            if d < best_d - 1e-4:
                best_d, n_stall = d, 0
            else:
                n_stall += 1
                if n_stall >= 4:            # 0.3 s without approaching the goal: this contact is used up
                    break
        V = t + (T_REPOS + best_d / V_PUSH if best_d > EPS else 0.0)
        return (V, t, best_d, np.array(path)) if trace else V


def cycle_values(rolls, travel=None):
    """rolls: [(t_push, d_start, d_end)] per contact (rollout of CTG.value(trace=True)). Steady-state value of the
    push / reposition cycle: the best contact (max progress per cycle (d_start - d_end) / (T_REPOS + t_push)) sets the
    rate p* / (T_REPOS + t*) at which the rest is done; V_k = t_k + d_end_k / p* x (T_REPOS + t*) (+ travel_k: T_REPOS for
    a candidate the tip must move to, 0 for the current contact). d_end <= EPS: done, V_k = t_k."""
    rate = [((d0 - d1) / (T_REPOS + t), t, d0 - d1) for t, d0, d1 in rolls]
    k = int(np.argmax([r[0] for r in rate]))
    p_s, t_s = max(rate[k][2], 1e-4), rate[k][1]
    out = []
    for i, (t, d0, d1) in enumerate(rolls):
        v = t + (0.0 if d1 <= EPS else d1 / p_s * (T_REPOS + t_s))
        out.append(v + (travel[i] if travel is not None else 0.0))
    return out


def goals_of(run):
    log = open(run + "/run.log").read()
    G = [tuple(map(float, m)) for m in re.findall(r"push pin \d+ to \(([-0-9.]+), ([-0-9.]+), ([-0-9.]+) deg\)", log)]
    reached = {}
    for m in re.finditer(r"goal (\d+) reached in ([0-9.]+) s sim", log):
        reached[int(m.group(1))] = float(m.group(2))
    return G, reached


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    rows = []
    for run in sys.argv[1:]:
        Z = np.load(run + "/traj.npz", allow_pickle=True)
        L = [json.loads(l) for l in open(run + "/log.jsonl")]
        lt = np.array([x["t"] for x in L])
        G, reached = goals_of(run)
        t, goal, tg = Z["t"], Z["goal"], Z["t_goal"]
        last = -1e9
        for i in range(len(t)):
            gi = int(goal[i])
            if gi not in reached or gi >= len(G) or Z["mode"][i] != 0 or t[i] - last < 0.5:
                continue
            pin = np.array([Z["obj"][i, 0], Z["obj"][i, 1], Z["yaw"][i]])
            tip = Z["ee"][i]
            ctg = CTG(G[gi])
            R_o = quat_to_mat(quat_yaw(pin[2]))
            phi, _, _ = ctg.g.nearest_to_sphere(np.array([tip[0], tip[1], 0.008]), R_o, np.array([pin[0], pin[1], ctg.g.h]))
            if phi - R_TIP > 0.004 or tip[2] > 0.015:
                continue
            last = t[i]
            actual = reached[gi] - tg[i]
            if actual < 0:
                continue
            V = ctg.value(pin, tip[:2], G[gi][:2])
            k = int(np.argmin(abs(lt - t[i])))
            curr = L[k].get("curr")
            D = float(np.linalg.norm(pin[:2] - np.array(G[gi][:2])))
            rows.append((actual, V, curr if curr is not None and np.isfinite(curr) else np.nan, D / V_PUSH))
        print(f"{os.path.basename(run)}: {len(rows)} states so far", flush=True)
    A = np.array(rows, float)
    ok = np.isfinite(A).all(1)
    A = A[ok]
    print(f"\n{len(A)} in-contact states of reached goals; actual time to goal median {np.median(A[:, 0]):.1f} s")
    for k, name in ((1, "rollout cost-to-go V"), (2, "C3 0.9 s cost (curr)"), (3, "distance / v")):
        print(f"  Spearman(actual, {name:22s}) = {spearman(A[:, 0], A[:, k]):+.2f}")
    # does V separate quick finishes from long ones? actual time by V tercile
    q = np.percentile(A[:, 1], [33, 67])
    for lo, hi, lab in ((-np.inf, q[0], "low V"), (q[0], q[1], "mid V"), (q[1], np.inf, "high V")):
        m = (A[:, 1] > lo) & (A[:, 1] <= hi)
        print(f"  {lab:6s}: n {m.sum():3d}, actual time to goal median {np.median(A[m, 0]):5.1f} s")
    np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ctg_rows.npy"), A)


if __name__ == "__main__":
    main()
