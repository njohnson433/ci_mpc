"""Goal segments of a reference run (shared by replay_vec.py and floor_metrics.py)."""
import os

import numpy as np


def segments(ref, S, cmds, sched, k_act):
    """[(k_start, k_end, goal)] from the checker's traj.npz goal times and the integral flag of the commands in use."""
    tj = np.load(os.path.join(ref, "traj.npz"))
    t_steps = S["t"]
    K = len(t_steps)
    # integral flag in use at each step (forward fill of the scheduled commands)
    integ = np.ones(K, bool)
    cur = None
    for k in range(k_act, K):
        if sched[k] >= 0:
            cur = cmds[sched[k], 32] > 0.5
        if cur is not None:
            integ[k] = cur
    off_run = np.zeros(K, int)
    for k in range(1, K):
        off_run[k] = off_run[k - 1] + 1 if not integ[k] else 0
    goal_t0 = [float(tj["t"][np.argmax(tj["goal"] == g)]) for g in np.unique(tj["goal"])]
    t_end = float(tj["t"][-1])
    segs = []
    for g, t0 in enumerate(goal_t0):
        t1 = goal_t0[g + 1] if g + 1 < len(goal_t0) else t_end
        k0, k1 = int(np.searchsorted(t_steps, t0)), int(np.searchsorted(t_steps, t1))
        ok = np.nonzero(off_run[k0:k1] >= 240)[0]
        if len(ok):
            segs.append((k0 + int(ok[0]), k1, g))
    return segs
