"""controller.c3_cost_switch: released relative-hysteresis rule vs switch_on_infeasible (user 2026-12-10)."""
import numpy as np

from ci_mpc_planner.c3plus.controller import ControllerParams, c3_cost_switch


def test_default_is_released_rule():
    rng = np.random.default_rng(0)
    for curr, best in rng.random((200, 2)) * 10:
        assert c3_cost_switch(curr, best, 0.6) == (curr > best + 0.6 * curr)
    assert c3_cost_switch(np.inf, 1.0, 0.6) is False          # the bug: inf > inf -> no switch
    assert c3_cost_switch(5.0, np.inf, 0.6) is False


def test_infeasible_current_switches_when_enabled():
    assert c3_cost_switch(np.inf, 1.0, 0.6, switch_on_infeasible=True) is True
    assert c3_cost_switch(np.inf, np.inf, 0.6, switch_on_infeasible=True) is False   # nothing finite to go to
    for curr, best in ((1.0, 0.9), (3.0, 1.0)):                                     # finite: unchanged
        assert c3_cost_switch(curr, best, 0.6, True) == c3_cost_switch(curr, best, 0.6)


def test_option_default_off():
    assert ControllerParams().switch_on_infeasible is False


def test_leave_on_cost_hold_and_infeasible():
    from ci_mpc_planner.c3plus.controller import c3_leave_on_cost as L
    inf = np.inf
    for sw in (False, True):
        assert L(3.0, 1.0, 0.6, switch_on_infeasible=sw) is True               # cheaper sample, no hold
        assert L(3.0, 1.0, 0.6, hold=True, switch_on_infeasible=sw) is False   # the hold blocks a cheaper sample (12-10 bug)
        assert L(1.0, 0.9, 0.6, switch_on_infeasible=sw) is False              # inside the hysteresis
        assert L(3.0, 1.0, 0.6, approach_designed=True, switch_on_infeasible=sw) is False
        assert L(1.0, 0.9, 0.6, ctg_switch=True, switch_on_infeasible=sw) is True
    assert L(inf, 1.0, 0.6) is False                                            # released rule: inf > inf
    assert L(inf, 1.0, 0.6, switch_on_infeasible=True) is True
    assert L(inf, 1.0, 0.6, hold=True, switch_on_infeasible=True) is True       # infeasible current passes the hold
    assert L(inf, inf, 0.6, switch_on_infeasible=True) is False
