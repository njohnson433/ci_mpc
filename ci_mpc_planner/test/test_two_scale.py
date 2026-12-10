"""Two-scale LCS scaling (c3.scale_eta): the change of variables lam = s lam~, eta = c_eta eta~ is exact on the LCS.

Tested on the LCS mapping only (random instances, exact complementarity solutions by active-set enumeration). The C3+
output is MEANT to change with the scaling (its penalty acts on the scaled variables), so it is not compared here.
"""
import itertools

import numpy as np
import pytest

from ci_mpc_planner.c3plus.c3plus import scale_lcs_terms


def lcp_solutions(M, q, tol=1e-9):
    """all solutions of 0 <= lam _|_ M lam + q >= 0 by enumerating the active sets (small n)."""
    n = len(q)
    out = []
    for act in itertools.product((False, True), repeat=n):
        a = np.array(act)
        lam = np.zeros(n)
        if a.any():
            try:
                lam[a] = np.linalg.solve(M[np.ix_(a, a)], -q[a])
            except np.linalg.LinAlgError:
                continue
        eta = M @ lam + q
        if lam.min() >= -tol and eta.min() >= -tol and abs(lam @ eta) <= 1e-7:
            if not any(np.allclose(lam, l0, atol=1e-7) for l0, _ in out):
                out.append((lam, eta))
    return out


def random_lcs(rng, nx=6, nu=3, nl=4):
    A, B, D = rng.normal(size=(nx, nx)), rng.normal(size=(nx, nu)), rng.normal(size=(nx, nl)) * 30.0
    d = rng.normal(size=nx)
    E, H, c = rng.normal(size=(nl, nx)), rng.normal(size=(nl, nu)), rng.normal(size=nl)
    G = rng.normal(size=(nl, nl))
    F = G @ G.T + 0.5 * np.eye(nl) + 0.3 * (G - G.T)       # positive definite, not symmetric: unique LCP solution
    return A, B, D, d, E, F, H, c


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("s, c_eta", [(5e-4, 0.4), (0.24, 0.043), (1.49, 4.47), (0.013, 0.013)])
def test_scaled_lcs_has_the_same_physical_solution(seed, s, c_eta):
    rng = np.random.default_rng(seed)
    A, B, D, d, E, F, H, c = random_lcs(rng)
    x, u = rng.normal(size=6), rng.normal(size=3)
    sol = lcp_solutions(F, E @ x + H @ u + c)
    Ds, Es, Fs, cs, Hs = scale_lcs_terms(D, E, F, H, c, s, c_eta)
    sol_s = lcp_solutions(Fs, Es @ x + Hs @ u + cs)
    assert len(sol) == 1 and len(sol_s) == 1                      # P-matrix: exactly one solution each
    (lam, eta), (lam_s, eta_s) = sol[0], sol_s[0]
    np.testing.assert_allclose(s * lam_s, lam, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(c_eta * eta_s, eta, rtol=1e-7, atol=1e-9)
    x_next, x_next_s = A @ x + B @ u + D @ lam + d, A @ x + B @ u + Ds @ lam_s + d
    np.testing.assert_allclose(x_next_s, x_next, rtol=1e-7, atol=1e-9)


def test_instances_exercise_contact():
    n_act = 0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        A, B, D, d, E, F, H, c = random_lcs(rng)
        x, u = rng.normal(size=6), rng.normal(size=3)
        n_act += int(np.sum(lcp_solutions(F, E @ x + H @ u + c)[0][0] > 1e-6))
    assert n_act >= 12                                             # the comparison above is not vacuous


def test_degenerate_non_unique_lcp_maps_one_to_one():
    """F = 0 on a pair with q = 0 has a continuum; a PSD F with several isolated solutions must map solution by
    solution."""
    F = np.array([[1.0, 2.0], [2.0, 1.0]])                         # not a P-matrix: 3 solutions for q = (-1, -1)
    q = np.array([-1.0, -1.0])
    E, H, c = np.zeros((2, 1)), np.zeros((2, 1)), q
    sol = lcp_solutions(F, q)
    assert len(sol) == 3
    s, ce = 0.02, 0.7
    _, Es, Fs, cs, Hs = scale_lcs_terms(np.zeros((1, 2)), E, F, H, c, s, ce)
    sol_s = lcp_solutions(Fs, cs)
    assert len(sol_s) == 3
    for lam, eta in sol:
        assert any(np.allclose(s * ls, lam, atol=1e-9) and np.allclose(ce * es, eta, atol=1e-9) for ls, es in sol_s)


def test_reduces_to_the_single_scale_rule():
    rng = np.random.default_rng(3)
    A, B, D, d, E, F, H, c = random_lcs(rng)
    s = 0.37
    Ds, Es, Fs, cs, Hs = scale_lcs_terms(D, E, F, H, c, s, s)
    np.testing.assert_array_equal(Ds, D * s)
    np.testing.assert_array_equal(Es, E / s)
    np.testing.assert_array_equal(cs, c / s)
    np.testing.assert_array_equal(Hs, H / s)
    np.testing.assert_allclose(Fs, F, rtol=1e-15)                  # F s / s
