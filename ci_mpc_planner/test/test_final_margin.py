"""c3plus.final_margin: the final-QP zero-test margin as fractions of max |delta_lam| (user 2026-12-10)."""
import math

import numpy as np

from ci_mpc_planner.c3plus.c3plus import C3Options, final_lam_zero, final_margin


def _dl():
    dl = np.zeros((3, 8))
    dl[0, 0] = 2.0            # max |delta_lam| (pusher)
    dl[1, 1] = 5e-5           # sub-threshold residue at tol 1e-4 (2.5e-5 of max)... see below
    dl[2, 2] = 5e-4           # a real force 2.5e-4 of max: within 3x of 1e-4
    dl[2, 6] = -1.0           # non-pusher entry, only counts for the max
    return dl


def test_margin_with_tol():
    o = C3Options(final_zero_tol=1e-4)
    dl = _dl()
    m = final_margin(dl, o, final_lam_zero(dl, o))
    assert math.isclose(m["min_nonzero"], 5e-4 / 2.0) and math.isclose(m["max_sub"], 5e-5 / 2.0) and m["near"]


def test_margin_exact_rule():
    o = C3Options()                                  # final_zero_tol 0: the released == 0 test
    dl = _dl()
    m = final_margin(dl, o, final_lam_zero(dl, o))
    assert math.isclose(m["min_nonzero"], 5e-5 / 2.0) and m["max_sub"] == 0.0 and m["near"]   # ref 1e-4 x 3
    dl[1, 1] = dl[2, 2] = 0.0
    m = final_margin(dl, o, final_lam_zero(dl, o))
    assert m["min_nonzero"] == 1.0 and not m["near"]
