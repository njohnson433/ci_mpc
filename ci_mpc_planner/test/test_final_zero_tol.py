"""c3.final_zero_tol (2026-12-10): the final QP's "delta_lam == 0" test with a tolerance relative to the plan's force scale.

With lam >= 0 in the QP (lam_nonneg, PDS2) the pusher lam sits on its bound, and the solver's rounding decided whether the
final x1000 weight went on lam or eta: OSQP (eps 1e-5) leaves +-1e-6, tight OSQP 1e-23, HPIPM 1e-14 / exact 0. Proposed
tolerance 1e-4 x max |delta_lam|: on the S1 replays OSQP's residue is <= 4.9e-6 of that, the smallest real pusher force 5.6e-3.
Cases 1-3: rounding-only differences (today's OSQP 8.2 / 1.0 / 1.8 mm from the exact C3+, -> < 0.01 mm with the tolerance).
Case 0 (rec 25, 33.7 mm) is a real ADMM projection difference of today's OSQP, kept as the counter-example.
Data: 4 real C3+ inputs (S1 replay PDGc3pR1844s04 with the PDS2 options lam_nonneg / lam_off_gap 0.010 / ground_dissipative).
"""
import dataclasses
import json
import os

import numpy as np
import pytest

from ci_mpc_planner.c3plus.c3plus import C3Options, C3Plus, final_lam_zero
from ci_mpc_planner.c3plus.lcs import LCS

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "c3_final_zero_tol_cases.npz")
TOL = 1e-4                    # the value proposed for our config family (PDS2)


# ------------------------------------------------------------------------------------------------ the rule itself
def test_default_is_the_released_exact_test():
    assert C3Options().final_zero_tol == 0.0
    o = C3Options()
    rng = np.random.default_rng(0)
    dl = np.abs(rng.normal(size=(7, 32))) * 0.1
    dl[:, :4] *= rng.random((7, 4)) < 0.5                        # exact zeros on some pusher entries
    dl[0, 1], dl[1, 2] = 1e-14, 1e-23                             # rounding residue: NOT zero under the released rule
    np.testing.assert_array_equal(final_lam_zero(dl, o), dl[:, :4] == 0)


def test_tolerance_is_relative_and_ignores_rounding_only():
    o = dataclasses.replace(C3Options(), final_zero_tol=TOL)
    base = np.zeros((7, 32))
    base[:, 10] = 0.3                                             # table support: the plan's force scale
    base[2, 0], base[3, 1] = 0.006 * 0.3, 0.5 * 0.3               # real pusher forces (smallest seen: 5.6e-3 of max)
    want = base[:, :4] == 0
    for noise in (4.9e-6, 1e-14, 1e-23, -0.0):                    # OSQP eps residue (max seen 4.9e-6 of max), IPM, tight
        dl = base.copy()
        dl[:, :4][want] = noise * 0.3
        dl = np.maximum(dl, 0.0)
        for scale in (1e-3, 1.0, 40.0):                           # scaled units differ per s: the rule must not care
            np.testing.assert_array_equal(final_lam_zero(dl * scale, o), want)


def test_all_zero_plan():
    o = dataclasses.replace(C3Options(), final_zero_tol=TOL)
    assert final_lam_zero(np.zeros((7, 32)), o).all()


# ------------------------------------------------------------------------------------------------ real C3+ solves
def _cases():
    z = np.load(DATA)
    meta = json.loads(str(z["meta"]))
    out = []
    for n, m in enumerate(meta):
        L = LCS(*(z[f"{n}_{k}"] for k in ("A", "B", "D", "d", "E", "F", "H", "c")), dt=m["dt"], phi=z[f"{n}_phi"],
                pts=z[f"{n}_pts"], normals=z[f"{n}_normals"], n_edges=m["n_edges"])
        L.kinds, L.pair_b = m["kinds"], m["pair_b"]
        opts = {k: (np.array(v) if k in ("ws_lo", "ws_hi") else (tuple(v) if k == "final_idx" else v))
                for k, v in m["opts"].items()}
        out.append((m["rec"], L, z[f"{n}_x"], z[f"{n}_Q"], z[f"{n}_R"], z[f"{n}_xg"], C3Options(**opts)))
    return out


TIGHT = dict(max_iter=200000, warm_starting=True, scaling=10, adaptive_rho=True, adaptive_rho_interval=0,
             polishing=True, polish_refine_iter=10, scaled_termination=False, check_termination=25, rho=0.1,
             sigma=1e-6, eps_abs=1e-10, eps_rel=1e-10, eps_prim_inf=1e-12, eps_dual_inf=1e-12, alpha=1.6, delta=1e-7)


def _solve(case, solver, tol, tight=False):
    """(pusher path (N+1, 3), final weight selection (N, 4), last-round projection decision of the pusher pair (N, 4))"""
    _, L, x, Q, R, xg, o = case
    o = dataclasses.replace(o, qp_solver=solver, final_zero_tol=tol)
    if tight:
        o = dataclasses.replace(o, osqp=dict(TIGHT))
    c = C3Plus(o)
    c.debug = True
    p = c.solve(L, x, Q, R, Q, xg)
    assert p["ok"]
    N, nl = o.N, L.D.shape[1]
    fi = list(o.final_idx)
    sel = final_lam_zero(np.asarray(p["warm"][0]).reshape(N, 2, nl)[:, 0], o)
    pre = c.dbg_pre[-1]
    dec = pre[:, 1, fi] * np.sqrt(o.u_eta) > pre[:, 0, fi] * np.sqrt(c.dbg_ul[fi])
    return p["X"][:, :3], sel, dec


@pytest.fixture(scope="module")
def cases():
    return _cases()


def _hpipm_available():
    try:
        from ci_mpc_planner.c3plus import hpipm_lib
        hpipm_lib.lib()
        return True
    except Exception:                                              # noqa: BLE001
        return False


needs_hpipm = pytest.mark.skipif(not _hpipm_available(), reason="pinned HPIPM binaries not loadable on this machine")


@needs_hpipm
@pytest.mark.parametrize("i", range(4))
def test_hpipm_equals_tight_osqp_with_the_tolerance(cases, i):
    """the exact C3+ no longer depends on rounding: HPIPM and tight OSQP (eps 1e-10, NO rounding of its +-1e-23 residue)
    pick the same final weights and plans (before: up to 1.77 mm apart, cases 1 and 3)"""
    xh, sh, _ = _solve(cases[i], "hpipm", TOL)
    xt, st, _ = _solve(cases[i], "osqp", TOL, tight=True)
    np.testing.assert_array_equal(sh, st)
    assert 1e3 * np.abs(xh - xt).max() < 1e-3


@needs_hpipm
@pytest.mark.parametrize("i", range(4))
def test_osqp_and_hpipm_same_weights_where_the_projection_agrees(cases, i):
    """today's OSQP (eps 1e-5): wherever its last-round projection decision equals HPIPM's, the final weight is the same
    (before: 5-18 entries differed in cases 1-3); with all decisions equal the plans agree to OSQP's eps error
    (8.2 / 1.0 / 1.8 mm before -> < 0.05 mm). Case 0 (rec 25, 33.7 mm) is different: OSQP's eps error moves one knot's
    eta / lam ratio across the projection line (29.6 vs 37.4, line sqrt(1000) = 31.6) - a real ADMM difference that no
    tolerance on the final test can or should remove; HPIPM = tight OSQP there."""
    xo, so, do = _solve(cases[i], "osqp", TOL)
    xh, sh, dh = _solve(cases[i], "hpipm", TOL)
    same = do == dh
    np.testing.assert_array_equal(so[same], sh[same])
    if same.all():
        assert 1e3 * np.abs(xo - xh).max() < 0.05


def test_tolerance_off_is_unchanged(cases):
    """final_zero_tol = 0 runs the released test: same result as options without the field touched"""
    _, L, x, Q, R, xg, o = cases[0]
    p0 = C3Plus(dataclasses.replace(o, qp_solver="osqp")).solve(L, x, Q, R, Q, xg)
    p1 = C3Plus(dataclasses.replace(o, qp_solver="osqp", final_zero_tol=0.0)).solve(L, x, Q, R, Q, xg)
    np.testing.assert_array_equal(p0["X"], p1["X"])
    np.testing.assert_array_equal(p0["U"], p1["U"])
