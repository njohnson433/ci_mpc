"""pin_approach: the generalized approach rule (user 2026-12-10) leaves the pin case EXACTLY as the robot port
(fixture from the version verified against 567 hardware pushes), and gives sensible faces / starts for other objects."""
import json
import math
import os

import numpy as np
import pytest

from ci_mpc_planner import episode_rules as ER
from ci_mpc_planner import pin_approach as PA

WS = ((0.25, -0.35), (0.75, 0.35))


def test_generic_faces_of_the_pin_head_are_the_port_faces():
    for r in (0.0031, 0.003184):
        assert PA.push_faces("pin", (0,), r) == [tuple(map(tuple, f)) for f in PA.HEAD_FACES] or \
            [(tuple(c), tuple(n)) for c, n in PA.push_faces("pin", (0,), r)] == [(tuple(c), tuple(n)) for c, n in PA.HEAD_FACES]


def test_pin_start_points_unchanged():
    rows = json.load(open(os.path.join(os.path.dirname(__file__), "data", "pin_start_points_ref.json")))
    for i, r in enumerate(rows):
        st, info = PA.start_point(r["box"], r["yaw"], r["goal"], [tuple(o) for o in r["others"]], 0.003184, 0.008, *WS,
                                  start_head=r["start_head"])
        assert st.tolist() == r["start"] and info["rule"] == r["rule"] and info.get("face_dist") == r["face_dist"] \
            and info.get("head_faces") == r["head_faces"], f"scene {i}"
        st2, info2 = PA.start_point(r["box"], r["yaw"], r["goal"], [tuple(o) for o in r["others"]], 0.003184, 0.008, *WS,
                                    start_head=r["start_head"], kind="pin", sample_parts=())        # sim default ()
        assert st2.tolist() == r["start"] and info2["rule"] == r["rule"]


@pytest.mark.parametrize("kind", ["cube_wood", "nut_m8", "pa_T", "ycb_wrench"])
def test_other_objects(kind):
    faces = PA.push_faces(kind, (), 0.003184)
    assert len(faces) >= 4
    rng = np.random.default_rng(3)
    for _ in range(50):
        box = rng.uniform([0.45, -0.1], [0.55, 0.1])
        yaw = float(rng.uniform(-math.pi, math.pi))
        goal = box + 0.05 * np.array([math.cos(t := rng.uniform(0, 2 * math.pi)), math.sin(t)])
        st, info = PA.start_point(box, yaw, goal, [], 0.003184, 0.008, *WS, kind=kind, start_head=0.016)
        gap = min(PA.poly_gap(st, P) for P in ER._polys(kind, (box[0], box[1], yaw)))
        assert gap > 0.003184, (kind, info)                                       # never inside / touching the body
        assert info["rule"] == "head face"                                        # no neighbours: a face always fits
        assert info["face_score"] >= 0.3                                         # a face opposing the push
        u = (goal - box) / np.linalg.norm(goal - box)
        P = np.vstack(ER._polys(kind, (box[0], box[1], yaw)))
        assert np.dot(st, u) < np.max(P @ u)                  # never beyond the body's front along the push
