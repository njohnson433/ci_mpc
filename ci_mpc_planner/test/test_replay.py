"""Replay of logged planner calls (user 2026-12-10): with the planner state snapshot logged before each call
(C3Planner.snapshot, push_c3plus --sg-diag), every logged decision is reproduced exactly: (a) replaying the whole call
sequence from a fresh planner, (b) restoring the snapshot of ANY single cycle and planning only that request."""
import pickle

import numpy as np
import pytest

from ci_mpc_planner import s1_episode as SE
from test_s1_episode import TZ, run


def _cfg(solver):
    # PDS2-like: robot-1706 QP options, close_gap, quasi-static ranking, fixed switch rule, s 0.13
    return dict(object="pin", mass=0.0226, mu_ee=0.2, mu_ground=0.46, ee_radius=0.003184, N=7, admm=3, samples=4, seed=0,
                g_scale=1.0, table_z=TZ,
                over=dict(pp={}, c3=dict(qp_solver=solver, lam_nonneg=True, lam_off_gap=0.010, ground_dissipative=True,
                                         scale_fixed=0.13),
                          cp=dict(use_predicted_x0=False, close_gap=True, rank_rollout="qs", rank_cost="position",
                                  progress_window_s=1.0, switch_on_infeasible=True)))


def _decision(p):
    return (p.mode, p.p.tobytes(), None if p.repos_target is None else p.repos_target.tobytes(),
            p.solve.get("reason"), p.solve.get("mode_prev"), p.solve.get("curr_cost"), p.solve.get("best_cost"))


def _logged_run(solver):
    from ci_mpc_planner import s1_planner as SP
    pl = SP.C3Planner(_cfg(solver), kinds=["pin", "pin"], masses=[0.0226, 0.0226])
    log = []

    def planner(req):
        s = pickle.loads(pickle.dumps(pl.snapshot()))          # as logged (pickled with the call)
        p = pl.plan(req)
        log.append((pickle.loads(pickle.dumps(req)), s, _decision(p)))
        return p
    run([(0, (0.52, 0.03, 0.3)), (0, (0.47, -0.02, 0.0))], planner, poses=((0.45, 0.0, 0.0), (0.47, 0.09, 1.0)),
        cfg=SE.EpisodeConfig(seed=0, t_limit=2.5, table_z=TZ))
    return log


@pytest.mark.parametrize("solver", ["osqp", "hpipm"])
def test_replay_reproduces_every_decision(solver):
    from ci_mpc_planner import s1_planner as SP
    log = _logged_run(solver)
    assert len(log) >= 8 and len({r.attempt_id for r, _, _ in log}) == 2
    seq = SP.C3Planner(_cfg(solver), kinds=["pin", "pin"], masses=[0.0226, 0.0226])        # (a) whole sequence
    for i, (req, _, dec) in enumerate(log):
        assert _decision(seq.plan(req)) == dec, f"sequential replay differs at call {i}"
    one = SP.C3Planner(_cfg(solver), kinds=["pin", "pin"], masses=[0.0226, 0.0226])        # (b) any cycle alone
    for i in reversed(range(len(log))):
        req, snap, dec = log[i]
        one.restore(snap)
        assert _decision(one.plan(req)) == dec, f"single-cycle replay differs at call {i} ({req.attempt_id} c{req.cycle})"


def test_restore_drops_state_created_later():
    from ci_mpc_planner import s1_planner as SP
    pl = SP.C3Planner(_cfg("osqp"), kinds=["pin"], masses=[0.0226])
    s0 = pl.snapshot()
    pl.ctrl.cg_hold = True
    pl.restore(s0)
    assert not hasattr(pl.ctrl, "cg_hold")


def test_switch_on_infeasible_changes_nothing_without_an_infeasible_current_plan():
    """the fixed switch rule may only differ from the released one where the current plan's cost is inf (12-10: the
    first version ended every close_gap hold on any cheaper sample)."""
    from ci_mpc_planner import s1_planner as SP
    cfg = _cfg("hpipm")
    cfg["over"]["cp"]["switch_on_infeasible"] = False
    pl = SP.C3Planner(cfg, kinds=["pin", "pin"], masses=[0.0226, 0.0226])
    log = []

    def planner(req):
        p = pl.plan(req)
        log.append((pickle.loads(pickle.dumps(req)), _decision(p)))
        return p
    run([(0, (0.52, 0.03, 0.3)), (0, (0.47, -0.02, 0.0))], planner, poses=((0.45, 0.0, 0.0), (0.47, 0.09, 1.0)),
        cfg=SE.EpisodeConfig(seed=0, t_limit=2.5, table_z=TZ))
    cfg2 = _cfg("hpipm")
    cfg2["over"]["cp"]["switch_on_infeasible"] = True
    fx = SP.C3Planner(cfg2, kinds=["pin", "pin"], masses=[0.0226, 0.0226])
    for i, (req, dec) in enumerate(log):
        if dec[5] is not None and not np.isfinite(dec[5]):
            break                                     # from the first infeasible current plan on they may differ
        d2 = _decision(fx.plan(req))
        assert d2 == dec, f"switch_on_infeasible changed call {i} with a finite current cost"
