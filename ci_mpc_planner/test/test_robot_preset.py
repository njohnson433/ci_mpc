"""robot_preset (user 2026-12-15): the h1_pin_best preset reproduces the sim run_config's planner settings exactly
through the runner's own --set parsing, and every argument it touches exists in push_c3plus_real."""
import ast
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REAL = os.path.join(HERE, "..", "..", "scripts", "real")
sys.path.insert(0, REAL)
RP = pytest.importorskip("robot_preset")


def _parse(sets):
    over = {"cp": {}, "c3": {}, "pp": {}}
    for s in sets:                                   # push_c3plus_real's --set parsing
        k, v = s.split("=", 1)
        g, key = k.split(".", 1)
        try:
            v = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            pass
        over[g][key] = v
    return over


def test_source_hash_and_roundtrip():
    rc = RP.load("h1_pin_best")
    assert rc["config"] == "PDS2H1_s013" and rc["planner_cfg"]["over"]["c3"]["scale_fixed"] == 0.13
    over = _parse(RP.preset_sets(rc))
    want = RP.preset_over(rc)
    assert RP.norm(over) == RP.norm(want)
    sim = rc["planner_cfg"]["over"]
    for g in ("cp", "c3", "pp"):                     # only the listed deviations differ from the sim
        diff = {k for k in set(sim[g]) | set(over[g]) if RP.norm(sim[g].get(k)) != RP.norm(over[g].get(k))}
        assert diff == {k.split(".", 1)[1] for k in RP.OVER_DEVIATIONS if k.startswith(g + ".")}


def test_apply_on_runner_args():
    R = pytest.importorskip("push_c3plus_real")
    a = R.parse_args(["--object", "pin", "--set", "cp.w_Q=8000.0", "--preset", "h1_pin_best",
                      "--preset-set", "cp.ang_tol=0.1"])
    RP.apply(a, "h1_pin_best")
    assert "cp.w_Q=8000.0" not in a.set and a.set[-1] == "cp.ang_tol=0.1"
    rc = RP.load("h1_pin_best")
    for k, v in RP.runner_values(rc).items():
        assert getattr(a, k) == v, k
    assert a.period == pytest.approx(0.3) and a.start_head == 0.012 and a.timeout == 90.0
    names = set(vars(R.parse_args([])))
    for k in list(RP.ROBOT_ONLY) + list(RP.MATCH_SIM) + list(RP.ARG_DEVIATIONS):
        assert k in names or k in ("preset_source",), k


def test_preset_arg_deviation():
    R = pytest.importorskip("push_c3plus_real")
    a = R.parse_args(["--object", "pin", "--preset", "h1_pin_best", "--preset-arg", "start_head=0.025"])
    RP.apply(a, "h1_pin_best")
    assert a.start_head == 0.025                     # applied after the preset (deliberate deviation)
