"""controller._Progress: count mode = the old deque(maxlen=progress_loops); time mode = seconds of executed pushing."""
from collections import deque

import numpy as np

from ci_mpc_planner.c3plus.controller import _Progress


def test_count_mode_equals_old_deque():
    rng = np.random.default_rng(0)
    p, d = _Progress(16), deque(maxlen=16)
    for c in rng.random(100):
        p.append(c)
        d.append(c)
        assert p.full() == (len(d) == d.maxlen)
        if p.full():
            assert p.old() == d[0]


def test_time_mode_window_in_exec_seconds():
    p = _Progress(16, window_s=5.1)
    for i in range(20):                       # one entry per 0.3 s of pushing (K 4)
        p.append(float(i), clock=0.3 * i)
        if 0.3 * i < 5.1 - 1e-9:
            assert not p.full()
        else:
            assert p.full() and 0.3 * i - 0.3 * p.old() >= 5.1 - 1e-9
            assert 0.3 * i - 0.3 * p.old() < 5.1 + 0.3      # the newest entry still >= 5.1 s old
    q = _Progress(16, window_s=5.1)            # K 1: 0.075 s per entry -> same physical window, 4x the entries
    for i in range(100):
        q.append(float(i), clock=0.075 * i)
    assert q.full() and 0.075 * 99 - 0.075 * q.old() >= 5.1 - 1e-9
