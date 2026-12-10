"""h1_ablation (user 2026-12-10): the chain ends exactly at PDS2 and is cumulative, one lever per step."""
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "ci_mpc_planner"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "isaac"))

from ci_mpc_planner import h1_ablation as A  # noqa: E402


def _eff(args):
    """effective settings: --set pairs (last wins) + last value of each value-taking flag + bare flags."""
    sets, other = A.overrides(args)
    flags, i = {}, 0
    while i < len(other):
        f = other[i]
        if i + 1 < len(other) and not other[i + 1].startswith("--"):
            flags[f] = other[i + 1]
            i += 2
        else:
            flags[f] = True
            i += 1
    return sets, flags


def test_last_step_is_pds2():
    import c3plus_batch as B
    s = A.BEST_S
    tag = "s" + A.H1C._tag(s)
    ref = B.CONFIGS[f"PDS2s{A.H1C._tag(s)}K4"] + (["--sg-start-head", f"{A.H1C.STANDOFF}"] if A.H1C.STANDOFF else [])
    assert _eff(B.CONFIGS[A.config_name(len(A.STEPS) - 1, tag)]) == _eff(ref)


def test_cumulative_one_lever_per_step():
    for k in range(1, len(A.STEPS)):
        prev, cur = A.overrides(A.step_argv(k - 1))[0], A.overrides(A.step_argv(k))[0]
        changed = {key for key in cur if cur.get(key) != prev.get(key)}
        added = {a[4:].split("=")[0] if a.startswith("--set") else a for a in A.STEPS[k][2]}
        assert changed <= {x.split("=")[0] for x in A.STEPS[k][2] if "=" in x}, (A.STEPS[k][0], changed, added)


def test_protocol_identical_and_run_count():
    assert all(A.argv(k, 0.0)[-len(A.PROTOCOL) - 2 - (2 if A.H1C.STANDOFF else 0):][:len(A.PROTOCOL)] == A.PROTOCOL
               for k in range(len(A.STEPS)))
    assert len(A.runs()) == len(A.STEPS) * len(A.scales()) * len(A.scenes()) * A.N_REPS
    assert Counter(r["step"] for r in A.runs())["A00"] == len(A.scales()) * len(A.scenes()) * A.N_REPS
