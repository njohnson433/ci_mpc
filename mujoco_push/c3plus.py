"""C3+ (Push Anything, Bui et al. 2026, eqs. 5-12): consensus complementarity control with an eta slack.

    min  sum_k (x_k - x_g)' Q_k (x_k - x_g) + u_k' R u_k + (x_N - x_g)' Q_N (x_N - x_g)
    s.t. x_0 = x0,  x_{k+1} = A x_k + B u_k + D lam_k + d,  eta_k = E x_k + F lam_k + H u_k + c,
         0 <= lam_k _|_ eta_k >= 0  (handled by the projection),  bounds on u, EE velocity, workspace.

ADMM (scaled form), only lam and eta are in consensus (g_x = g_u = 0 in the dairlib push_anything_dev options):
    z-step:  QP with + sum_k || (lam, eta)_k - delta_k + w_k ||^2_{G_i},   G_i = G * rho_scale^i
    delta:   per element closed form (eq. 12), weights u_lam : u_eta (1000 : 1 -> keep eta if eta > 31.6 lam)
    w:       w += z - delta, then w /= rho_scale (G grows by rho_scale next round)
After `admm_iter` rounds one final QP is solved (the plan returned), with G x final_scaling on the pusher-object
contact entries so the pusher forces stay near their projected (complementary) values.

The QP is sparse and assembled once per LCS; ADMM rounds only update the diagonal of P and the linear term.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import osqp
import scipy.sparse as sp

from lcs import LCS, NU, NX


@dataclass
class C3Options:
    N: int = 7
    admm_iter: int = 3
    rho_scale: float = 3.0
    g_lam: float = 0.4               # w_G 0.2 x g_lambda 2
    g_eta: float = 0.2               # w_G 0.2 x g_eta 1
    u_lam: float = 500.0             # w_U 0.5 x 1000
    u_eta: float = 0.5               # w_U 0.5 x 1
    final_scaling: float = 1000.0
    final_idx: tuple = (0, 1, 2, 3)  # lam / eta entries of the pusher-object pair
    lam_nonneg: bool = True          # lam >= 0 and eta >= 0 as convex constraints in the QP
    u_xy_max: float = 10.0
    u_z_max: float = 3.0
    ee_v_max: float = 0.14
    ws_lo: np.ndarray = field(default_factory=lambda: np.array([0.20, -0.537, -0.07]))
    ws_hi: np.ndarray = field(default_factory=lambda: np.array([0.83, 0.537, 0.33]))
    osqp_eps: float = 1e-4
    osqp_max_iter: int = 4000


def project(a, b, u_lam, u_eta):
    """Eq. 12: nearest point of each (a, b) pair on {lam >= 0, eta >= 0, lam eta = 0} in the U metric."""
    lam = np.zeros_like(a)
    eta = np.zeros_like(b)
    keep_eta = (b >= 0) & (np.sqrt(u_eta) * b >= np.sqrt(u_lam) * a)
    keep_lam = (a >= 0) & ~keep_eta
    eta[keep_eta] = b[keep_eta]
    lam[keep_lam] = a[keep_lam]
    return lam, eta


class C3Plus:
    def __init__(self, opts: C3Options | None = None):
        self.o = opts or C3Options()

    def solve(self, lcs: LCS, x0, Q, R, QN, xg):
        """Q / R / QN may be (N, nx, nx) / (N, nu, nu) stacks or single matrices. Returns a dict plan."""
        t0 = time.perf_counter()
        o = self.o
        N, nx, nu = o.N, NX, NU
        nl = lcs.D.shape[1]
        nb = nu + 2 * nl
        nX = (N + 1) * nx
        n = nX + N * nb
        xs = lambda k: slice(k * nx, (k + 1) * nx)                       # noqa: E731
        us = lambda k: slice(nX + k * nb, nX + k * nb + nu)             # noqa: E731
        ls = lambda k: slice(nX + k * nb + nu, nX + k * nb + nu + nl)    # noqa: E731
        es = lambda k: slice(nX + k * nb + nu + nl, nX + (k + 1) * nb)   # noqa: E731
        Qs = Q if np.ndim(Q) == 3 else [Q] * N
        Rs = R if np.ndim(R) == 3 else [R] * N
        xg = np.asarray(xg)
        xgs = xg if xg.ndim == 2 else np.tile(xg, (N + 1, 1))

        # ---- cost: blockdiag(Q_0..Q_{N-1}, Q_N, then per k R, 0, 0)
        blocks = [Qs[k] for k in range(N)] + [QN]
        for k in range(N):
            blocks += [Rs[k], sp.csc_matrix((2 * nl, 2 * nl))]
        P0 = sp.block_diag(blocks, format="csc") * 2.0
        q0 = np.zeros(n)
        for k in range(N + 1):
            W = QN if k == N else Qs[k]
            q0[xs(k)] = -2.0 * W @ xgs[k]
        # consensus selector and per-element G
        cons = np.concatenate([np.r_[np.arange(ls(k).start, ls(k).stop), np.arange(es(k).start, es(k).stop)]
                               for k in range(N)])
        gdiag = np.concatenate([np.r_[np.full(nl, o.g_lam), np.full(nl, o.g_eta)] for _ in range(N)])
        # P = P0 + 2 diag(G) on cons; keep a sparse pattern that includes every diagonal entry
        Pdiag_full = np.zeros(n)
        Pdiag_full[cons] = 1.0
        Ppattern = (P0 + sp.diags(Pdiag_full + 1e-12)).tocsc()
        Ppattern = sp.triu(Ppattern, format="csc")
        Ppattern.sort_indices()

        # ---- constraints
        rows, lo, hi = [], [], []
        I_nx = sp.eye(nx, format="csc")
        A, B, D, d, E, F, H, c = (lcs.A, lcs.B, lcs.D, lcs.d, lcs.E, lcs.F, lcs.H, lcs.c)
        # x_0 = x0
        r = sp.lil_matrix((nx, n))
        r[:, xs(0)] = I_nx
        rows.append(r.tocsc()); lo.append(x0); hi.append(x0)
        for k in range(N):
            r = sp.lil_matrix((nx, n))
            r[:, xs(k + 1)] = I_nx
            r[:, xs(k)] = -A
            r[:, us(k)] = -B
            r[:, ls(k)] = -D
            rows.append(r.tocsc()); lo.append(d); hi.append(d)
            r = sp.lil_matrix((nl, n))
            r[:, es(k)] = sp.eye(nl)
            r[:, xs(k)] = -E
            r[:, ls(k)] = -F
            r[:, us(k)] = -H
            rows.append(r.tocsc()); lo.append(c); hi.append(c)
        # simple bounds as one identity block on the selected variables
        bl = np.full(n, -np.inf)
        bh = np.full(n, np.inf)
        for k in range(N):
            bl[us(k)] = [-o.u_xy_max, -o.u_xy_max, -o.u_z_max]
            bh[us(k)] = [o.u_xy_max, o.u_xy_max, o.u_z_max]
            if o.lam_nonneg:
                bl[ls(k)] = 0.0
                bl[es(k)] = 0.0
        for k in range(1, N + 1):
            s = xs(k)
            bl[s.start + 10:s.start + 13] = -o.ee_v_max
            bh[s.start + 10:s.start + 13] = o.ee_v_max
            bl[s.start:s.start + 3] = o.ws_lo
            bh[s.start:s.start + 3] = o.ws_hi
            bl[s.start + 7:s.start + 9] = o.ws_lo[:2]
            bh[s.start + 7:s.start + 9] = o.ws_hi[:2]
        bsel = np.where(np.isfinite(bl) | np.isfinite(bh))[0]
        Sb = sp.csc_matrix((np.ones(len(bsel)), (np.arange(len(bsel)), bsel)), shape=(len(bsel), n))
        rows.append(Sb); lo.append(bl[bsel]); hi.append(bh[bsel])
        Acon = sp.vstack(rows, format="csc")
        l_ = np.concatenate(lo)
        u_ = np.concatenate(hi)

        # ---- ADMM
        solver = osqp.OSQP()
        delta = np.zeros(len(cons))
        w = np.zeros(len(cons))
        setup = False
        status_ok = True
        z = None
        viol = []
        fin_mask = np.zeros(len(cons), dtype=bool)
        for k in range(N):
            for j in o.final_idx:
                fin_mask[k * 2 * nl + j] = True
                fin_mask[k * 2 * nl + nl + j] = True
        for it in range(o.admm_iter + 1):
            G = gdiag * o.rho_scale ** it
            if it == o.admm_iter:
                G = G.copy()
                G[fin_mask] *= o.final_scaling
            Pd = np.zeros(n)
            Pd[cons] = 2.0 * G
            Pmat = sp.triu((P0 + sp.diags(Pd + 1e-12)).tocsc(), format="csc")
            Pmat.sort_indices()
            # same pattern as Ppattern (diag always present)
            q = q0.copy()
            q[cons] += -2.0 * G * (delta - w)
            if not setup:
                solver.setup(Pmat, q, Acon, l_, u_, verbose=False, eps_abs=o.osqp_eps, eps_rel=o.osqp_eps,
                             polishing=False, max_iter=o.osqp_max_iter, warm_starting=True, adaptive_rho=True)
                setup = True
            else:
                solver.update(Px=Pmat.data, q=q)
            res = solver.solve(raise_error=False)
            if res.x is None or not np.all(np.isfinite(res.x)):
                status_ok = False
                break
            z = res.x
            if it == o.admm_iter:
                break
            zc = z[cons]
            a = (zc + w).reshape(N, 2, nl)
            lam_p, eta_p = project(a[:, 0], a[:, 1], o.u_lam, o.u_eta)
            delta = np.stack([lam_p, eta_p], axis=1).reshape(-1)
            w = w + zc - delta
            viol.append(float(np.abs(zc - delta).max()))
            w = w / o.rho_scale
        t = time.perf_counter() - t0
        if z is None:
            return {"ok": False, "time": t}
        X = np.stack([z[xs(k)] for k in range(N + 1)])
        U = np.stack([z[us(k)] for k in range(N)])
        Lam = np.stack([z[ls(k)] for k in range(N)])
        Eta = np.stack([z[es(k)] for k in range(N)])
        cost = sum((X[k] - xgs[k]) @ Qs[k] @ (X[k] - xgs[k]) + U[k] @ Rs[k] @ U[k] for k in range(N))
        cost += (X[N] - xgs[N]) @ QN @ (X[N] - xgs[N])
        return {"ok": status_ok, "X": X, "U": U, "Lam": Lam, "Eta": Eta, "cost": float(cost), "viol": viol,
                "comp": float(np.abs(Lam * Eta).max()), "time": t}


# --------------------------------------------------------------------------------------------- LCP for rollouts
def solve_lcp(M, q, max_iter=200, tol=1e-12):
    """0 <= z _|_ M z + q >= 0 by Lemke's method (vectorized pivots; adapted from ci_mpc_planner/lcs_toy.py).
    Anitescu F is PSD, so Lemke terminates with a solution (we add 1e-9 I for degenerate rows)."""
    n = len(q)
    if n == 0 or (q >= -tol).all():
        return np.zeros(n)
    M = M + 1e-9 * np.eye(n)
    T = np.hstack([np.eye(n), -M, -np.ones((n, 1)), q.reshape(-1, 1)]).astype(float)
    basis = np.arange(n)
    z0 = 2 * n

    def pivot(r, e):
        T[r] /= T[r, e]
        col = T[:, e].copy()
        col[r] = 0.0
        T[:] -= np.outer(col, T[r])

    r = int(np.argmin(q))
    pivot(r, z0)
    leaving = basis[r]
    basis[r] = z0
    for _ in range(max_iter):
        entering = leaving + n if leaving < n else leaving - n
        colv = T[:, entering]
        rows = np.where(colv > 1e-12)[0]
        if len(rows) == 0:
            break
        ratios = T[rows, -1] / colv[rows]
        cand = rows[ratios <= ratios.min() + 1e-12]
        zr = cand[basis[cand] == z0]
        r = int(zr[0]) if len(zr) else int(cand[0])
        pivot(r, entering)
        leaving = basis[r]
        basis[r] = entering
        if leaving == z0:
            z = np.zeros(n)
            m = (basis >= n) & (basis < 2 * n)
            z[basis[m] - n] = T[m, -1]
            return np.maximum(z, 0.0)
    # fallback: projected Gauss-Seidel
    z = np.zeros(n)
    dg = np.diag(M)
    for _ in range(500):
        for i in range(n):
            z[i] = max(0.0, z[i] - (M[i] @ z + q[i]) / dg[i])
    return z
