"""episode_rules.nearest_neighbour: the pruned (branch-and-bound) search is bit-identical to the full one (user
2026-12-10, vec-env option d) and faster on 6-pin scenes."""
import glob
import math
import os
import pickle
import time

import numpy as np
import pytest

from ci_mpc_planner import episode_rules as ER
from ci_mpc_planner.c3plus import object_set as OS

KINDS = sorted(OS.OBJECTS)


def _random_scenes(n, rng):
    out = []
    for s in range(n):
        m = int(rng.integers(2, 9))
        kinds = ["pin"] * m if s % 2 == 0 else list(rng.choice(KINDS, m))
        spread = float(rng.choice([0.03, 0.08, 0.2]))          # dense (overlaps / touching) to sparse
        P = np.c_[rng.uniform(0.4, 0.4 + spread, m), rng.uniform(-spread / 2, spread / 2, m), rng.uniform(-math.pi, math.pi, m)]
        out.append((kinds, P))
    return out


def _check(scenes):
    n = 0
    for kinds, P in scenes:
        for i in range(len(kinds)):
            assert ER.nearest_neighbour(i, kinds, P) == ER.nearest_neighbour(i, kinds, P, prune=False)
            g = np.array([P[i][0] + 0.02, P[i][1] - 0.01, P[i][2] + 0.3])                # pose_i (goal pose) path
            assert ER.nearest_neighbour(i, kinds, P, g) == ER.nearest_neighbour(i, kinds, P, g, prune=False)
            n += 2
    return n


def test_random_bit_identical():
    assert _check(_random_scenes(1500, np.random.default_rng(0))) > 5000


def test_edge_cases():
    assert ER.nearest_neighbour(0, ["pin"], np.zeros((1, 3))) == math.inf
    P = np.array([[0.5, 0.0, 0.0], [0.5, 0.0, 0.0], [0.6, 0.0, 1.0]])               # coincident bodies -> 0
    for i in range(3):
        assert ER.nearest_neighbour(i, ["pin"] * 3, P) == ER.nearest_neighbour(i, ["pin"] * 3, P, prune=False)


LOGGED = sorted(glob.glob(os.path.expanduser("~/ci_mpc_runs/pds2_calls/*/*/s*/diag_requests.pkl")))


@pytest.mark.skipif(not LOGGED, reason="no logged planner calls on this machine")
def test_logged_bit_identical():
    from ci_mpc_planner.s1_episode import planar_yaw
    scenes = []
    for f in LOGGED:
        d = pickle.load(open(f, "rb"))
        for c in d["cycles"]:
            st = c["req"].state
            scenes.append((list(d["kinds"]), np.array([[p[0], p[1], planar_yaw(q)] for p, q in zip(st.pos, st.quat)])))
    assert _check(scenes) > 1000


def test_faster_on_six_pins():
    rng = np.random.default_rng(1)
    sc = [s for s in _random_scenes(400, rng) if s[0][0] == "pin"]
    sc = [(["pin"] * 6, np.c_[rng.uniform(0.40, 0.55, 6), rng.uniform(-0.1, 0.1, 6), rng.uniform(-3, 3, 6)]) for _ in sc]
    t = {}
    for prune in (False, True):
        t0 = time.perf_counter()
        for kinds, P in sc:
            for i in range(6):
                ER.nearest_neighbour(i, kinds, P, prune=prune)
        t[prune] = time.perf_counter() - t0
    assert t[True] < 0.6 * t[False], t
