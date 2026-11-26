"""Batched C3+ QP step on GPU / CPU (P1 of docs/DESIGN_batched_c3plus.md, src-f1 2026-11-25).

The QP C3Plus.solve hands to OSQP at every ADMM iteration, for a batch of b independent problems:

  min  sum_k (x_k - xg_k)' Q_k (x_k - xg_k) + u_k' R_k u_k + sum_i G_ki (lam_ki - tl_ki)^2 + sum_i G'_ki (eta_ki - te_ki)^2
       + (x_N - xg_N)' QN (x_N - xg_N)
  s.t. x_0 = x0,  x_k+1 = A x_k + B u_k + D lam_k + d,  eta_k = E x_k + F lam_k + H u_k + c,
       v_lo <= (u_k, lam_k) <= v_hi,  x_lo_k <= x_k <= x_hi_k  (+-inf = free)

eta is affine in (x, u, lam) and is substituted out: an LQ problem in x with input v = (u, lam). Box constraints by
ADMM (scaled duals, per-dimension penalty rho = rho_rel * diag of the stage Hessian); the equality-constrained LQ
subproblem by a Riccati recursion, factored once per call (the Hessian is fixed within one C3 outer iteration), the
inner iterations only redo the affine terms (TinyMPC, Nguyen et al. 2024). Same minimizer as the OSQP QP; dynamics and
eta hold exactly, boxes to the ADMM residual (reported).

All tensors carry a leading batch dimension; float64 by default. Shapes: nx states, nu inputs, nl complementarity
pairs, nv = nu + nl, N knots.
"""
from dataclasses import dataclass

import torch


@dataclass
class QPBatch:
    A: torch.Tensor        # (b, nx, nx)
    B: torch.Tensor        # (b, nx, nu)
    D: torch.Tensor        # (b, nx, nl)
    d: torch.Tensor        # (b, nx)
    E: torch.Tensor        # (b, nl, nx)
    F: torch.Tensor        # (b, nl, nl)
    H: torch.Tensor        # (b, nl, nu)
    c: torch.Tensor        # (b, nl)
    Q: torch.Tensor        # (b, N, nx, nx)
    R: torch.Tensor        # (b, N, nu, nu)
    QN: torch.Tensor       # (b, nx, nx)
    xg: torch.Tensor       # (b, N + 1, nx)
    x0: torch.Tensor       # (b, nx)
    G_lam: torch.Tensor    # (b, N, nl)  consensus weights on lam
    G_eta: torch.Tensor    # (b, N, nl)  consensus weights on eta
    t_lam: torch.Tensor    # (b, N, nl)  consensus targets
    t_eta: torch.Tensor    # (b, N, nl)
    v_lo: torch.Tensor     # (b, N, nv)
    v_hi: torch.Tensor     # (b, N, nv)
    x_lo: torch.Tensor     # (b, N + 1, nx)  (knot 0 is fixed by x0; its bounds are ignored)
    x_hi: torch.Tensor     # (b, N + 1, nx)


def _sym(M):
    return 0.5 * (M + M.transpose(-1, -2))


def stage_terms(p: QPBatch):
    """Stage Hessian Hs (b, N, nx+nv, nx+nv) / gradient gs (b, N, nx+nv) of the objective in z_k = (x_k, u_k, lam_k)
    in OSQP's form 1/2 z'Hz + g'z (constants dropped), and the terminal (HN, gN)."""
    b, N, nx = p.xg.shape[0], p.Q.shape[1], p.A.shape[1]
    nu, nl = p.B.shape[2], p.D.shape[2]
    nz = nx + nu + nl
    # eta_k = M z_k + c, M = [E | H | F] in the (x, u, lam) column order
    M = torch.cat([p.E, p.H, p.F], dim=2)                                  # (b, nl, nz)
    Hs = torch.zeros(b, N, nz, nz, dtype=p.A.dtype, device=p.A.device)
    Hs[:, :, :nx, :nx] = 2.0 * p.Q
    Hs[:, :, nx:nx + nu, nx:nx + nu] = 2.0 * p.R
    Hs[:, :, nx + nu:, nx + nu:] += torch.diag_embed(2.0 * p.G_lam)
    MtG = M.unsqueeze(1).transpose(-1, -2) * p.G_eta.unsqueeze(-2)       # (b, N, nz, nl) = M' diag(G_eta)
    Hs = Hs + 2.0 * MtG @ M.unsqueeze(1)
    gs = torch.zeros(b, N, nz, dtype=p.A.dtype, device=p.A.device)
    gs[:, :, :nx] = -2.0 * (p.Q @ p.xg[:, :N].unsqueeze(-1)).squeeze(-1)
    gs[:, :, nx + nu:] += -2.0 * p.G_lam * p.t_lam
    gs = gs + 2.0 * (MtG @ (p.c.unsqueeze(1) - p.t_eta).unsqueeze(-1)).squeeze(-1)
    HN = 2.0 * p.QN
    gN = -2.0 * (p.QN @ p.xg[:, N].unsqueeze(-1)).squeeze(-1)
    return _sym(Hs), gs, HN, gN


class Riccati:
    """Factor the LQ problem (stage Hs incl. ADMM penalties, dynamics x+ = A x + Bv v + d, terminal HN) once; solve for
    any affine terms. Batched over b; python loop over the N knots."""

    def __init__(self, Hs, HN, A, Bv):
        self.N, self.nx = Hs.shape[1], A.shape[1]
        nx = self.nx
        self.A, self.Bv = A, Bv
        At, Bt = A.transpose(-1, -2), Bv.transpose(-1, -2)
        P = HN
        self.K, self.Qvv_ch, self.Qvx, self.Pn = [None] * self.N, [None] * self.N, [None] * self.N, [None] * self.N
        for k in range(self.N - 1, -1, -1):
            Hk = Hs[:, k]
            Qxx = Hk[:, :nx, :nx] + At @ P @ A
            Qvv = _sym(Hk[:, nx:, nx:] + Bt @ P @ Bv)
            Qvx = Hk[:, nx:, :nx] + Bt @ P @ A
            ch = torch.linalg.cholesky(Qvv)
            Qinv = torch.cholesky_inverse(ch)                       # explicit 7x7 inverse: one bmm per inner pass
            K = -Qinv @ Qvx
            self.K[k], self.Qvv_ch[k], self.Qvx[k], self.Pn[k] = K, Qinv, Qvx, P
            P = _sym(Qxx + Qvx.transpose(-1, -2) @ K)

    def solve(self, gs, gN, d, x0):
        """gs (b, N, nx+nv), gN (b, nx), d (b, nx), x0 (b, nx) -> X (b, N+1, nx), V (b, N, nv)."""
        nx, N = self.nx, self.N
        At, Bt = self.A.transpose(-1, -2), self.Bv.transpose(-1, -2)
        p = gN
        kff = [None] * N
        for k in range(N - 1, -1, -1):
            h = (self.Pn[k] @ d.unsqueeze(-1)).squeeze(-1) + p
            qx = gs[:, k, :nx] + (At @ h.unsqueeze(-1)).squeeze(-1)
            qv = gs[:, k, nx:] + (Bt @ h.unsqueeze(-1)).squeeze(-1)
            kk = -(self.Qvv_ch[k] @ qv.unsqueeze(-1)).squeeze(-1)
            kff[k] = kk
            p = qx + (self.Qvx[k].transpose(-1, -2) @ kk.unsqueeze(-1)).squeeze(-1)
        X, V = [x0], []
        x = x0
        for k in range(N):
            v = (self.K[k] @ x.unsqueeze(-1)).squeeze(-1) + kff[k]
            x = (self.A @ x.unsqueeze(-1)).squeeze(-1) + (self.Bv @ v.unsqueeze(-1)).squeeze(-1) + d
            V.append(v)
            X.append(x)
        return torch.stack(X, 1), torch.stack(V, 1)


def ruiz_scaling(Hs, HN, A, Bv, mask, iters=10, lim=1e4):
    """OSQP-style modified Ruiz equilibration of the stage-structured KKT matrix, with ONE diagonal scaling per problem
    shared by all knots (so the dynamics keep their Riccati structure): variables z = Dz z~ (Dz = (Dx, Dv)), dynamics
    rows scaled by Ex, box rows by e. Column / row inf-norms over all knots, `iters` sweeps, each norm clipped to
    [1/lim, lim]. Returns Dx (b, nx), Dv (b, nv), e (b, nz) (box-row scaling, the per-dim ADMM penalty weight e^2),
    c (b,) cost scaling (OSQP: 1 / max(mean column inf-norm of the scaled Hessian, ...))."""
    b, N, nz, _ = Hs.shape
    nx = A.shape[1]
    nv = nz - nx
    dt, dev = Hs.dtype, Hs.device
    Hab = Hs.abs().amax(dim=1)                                    # (b, nz, nz) max over knots
    HNa, Aa, Ba = HN.abs(), A.abs(), Bv.abs()
    m = mask.any(dim=1).to(dt)                                    # (b, nz) dims boxed at some knot
    Dz = torch.ones(b, nz, dtype=dt, device=dev)
    Ex = torch.ones(b, nx, dtype=dt, device=dev)
    e = torch.ones(b, nz, dtype=dt, device=dev)
    cl = lambda t: t.clamp(1.0 / lim, lim)  # noqa: E731
    for _ in range(iters):
        Dx, Dv = Dz[:, :nx], Dz[:, nx:]
        Hsc = Hab * Dz[:, :, None] * Dz[:, None, :]
        HNc = HNa * Dx[:, :, None] * Dx[:, None, :]
        Asc = Aa * Ex[:, :, None] * Dx[:, None, :]                # rows: dynamics, cols: x_k
        Bsc = Ba * Ex[:, :, None] * Dv[:, None, :]
        ident = Ex * Dx                                            # coefficient of x_{k+1} in its dynamics row
        box = e * Dz * m
        col_x = torch.stack([Hsc[:, :, :nx].amax(1), HNc.amax(1), Asc.amax(1), ident, box[:, :nx]], 0).amax(0)
        col_v = torch.stack([Hsc[:, :, nx:].amax(1), Bsc.amax(1), box[:, nx:]], 0).amax(0)
        row_d = torch.stack([Asc.amax(2), Bsc.amax(2), ident], 0).amax(0)
        col = torch.cat([col_x, col_v], 1)
        Dz = Dz / torch.sqrt(cl(torch.where(col > 0, col, torch.ones_like(col))))
        Ex = Ex / torch.sqrt(cl(torch.where(row_d > 0, row_d, torch.ones_like(row_d))))
        e = torch.where(m > 0, e / torch.sqrt(cl(torch.where(box > 0, box, torch.ones_like(box)))), e)
    Hsc = Hab * Dz[:, :, None] * Dz[:, None, :]
    c = 1.0 / cl(Hsc.amax(1).mean(1))
    return Dz[:, :nx], Dz[:, nx:], e, c


def solve_qp(p: QPBatch, iters: int = 60, rho_rel: float = 0.1, rho_floor: float = 1e-6, warm=None, alpha: float = 1.6,
             adapt_every: int = 10, adapt_clip: float = 10.0, state=None, rho_mode: str = "hess", backend: str = "torch",
             tol: float = 0.0, ruiz: int = 0, rho0=None):
    """Batched QP. Returns dict(X (b,N+1,nx), U (b,N,nu), Lam (b,N,nl), Eta (b,N,nl), prim (b,) max box violation of
    the returned primal, dual (b,) last dual residual, iters). warm: optional (X, V) initial guess for the slack copy.
    alpha: over-relaxation (OSQP's 1.6). adapt_every > 0: every that many iterations each problem's penalty is scaled by
    sqrt(normalized primal / dual residual) (OSQP's adaptive rho, clipped to [1/adapt_clip, adapt_clip] per step) and the
    Riccati factorization redone (cheap); 0 = fixed penalty.
    state: the "state" entry of a previous call on problems with the same constraints (slack z, scaled dual y, penalty
    rho): warm start, as OSQP's warm_starting between C3's consecutive QPs (only G / targets change).
    backend: "torch" (reference) or "triton" (P1b, batched_qp_triton: the iterations between adaptations fused into one
    kernel launch; same arithmetic, CUDA float64 only).
    tol > 0 (triton only, opt-in): a problem stops once, at an adaptation check (every adapt_every iterations), its
    relative primal residual max|Zs - z| / max(|Zs|, |z|) and dual residual max|rho dz| / max|rho y| are both <= tol;
    `iters` stays the cap. Result key "iters_used" (b,).
    ruiz > 0 (opt-in): solve in Ruiz-equilibrated coordinates (ruiz_scaling, that many sweeps; per-dim penalty
    rho_rel * e^2 = OSQP's uniform rho on the scaled box rows, unless rho_mode is given as "hess" / "box" explicitly via
    rho_mode="ruiz-hess" / "ruiz-box"); results are returned unscaled. Not with `state`."""
    nx, nu, nl = p.A.shape[1], p.B.shape[2], p.D.shape[2]
    N = p.Q.shape[1]
    Hs, gs, HN, gN = stage_terms(p)
    Bv = torch.cat([p.B, p.D], dim=2)
    # constrained dims: finite bounds; x_0 fixed by x0, x_N free in C3+ (bounds at knots 1..N-1 are what the caller sets)
    lo = torch.cat([p.x_lo[:, :N], p.v_lo], dim=2)                         # (b, N, nz) per stage z_k = (x_k, v_k)
    hi = torch.cat([p.x_hi[:, :N], p.v_hi], dim=2)
    lo[:, 0, :nx], hi[:, 0, :nx] = -torch.inf, torch.inf
    mask = torch.isfinite(lo) | torch.isfinite(hi)
    lo0, hi0 = lo, hi
    A_, d_, x0_ = p.A, p.d, p.x0
    Dz = None
    if ruiz > 0:
        assert state is None, "ruiz scaling: no state warm start"
        Dx, Dv, e_box, c_cost = ruiz_scaling(Hs, HN, p.A, Bv, mask, iters=ruiz)
        Dz = torch.cat([Dx, Dv], 1)
        cc = c_cost[:, None, None]
        Hs = Hs * Dz[:, None, :, None] * Dz[:, None, None, :] * cc[..., None]
        gs = gs * Dz[:, None, :] * cc
        HN = HN * Dx[:, :, None] * Dx[:, None, :] * cc
        gN = gN * Dx * c_cost[:, None]
        A_ = p.A * Dx[:, None, :] / Dx[:, :, None]
        Bv = Bv * Dv[:, None, :] / Dx[:, :, None]
        d_, x0_ = p.d / Dx, p.x0 / Dx
        lo, hi = lo / Dz[:, None, :], hi / Dz[:, None, :]
        if warm is not None:
            warm = (warm[0] / Dx[:, None, :], warm[1] / Dv[:, None, :])
    diag = torch.diagonal(Hs, dim1=-2, dim2=-1)
    if state is not None and state.get("reset_rho"):
        # warm (z, lambda) with a fresh penalty: y = lambda / rho rescaled to the default rho below
        zy_old = state
        state = None
        warm_zy = True
    else:
        warm_zy = False
    if state is not None:
        rho = state["rho"]
    elif ruiz > 0 and not rho_mode.startswith("ruiz-"):
        rho = torch.where(mask, rho_rel * (e_box * e_box)[:, None, :], torch.zeros_like(diag))
    else:
        rho_mode = rho_mode.replace("ruiz-", "")
        if rho_mode == "box":
            w = torch.where(torch.isfinite(lo) & torch.isfinite(hi), 0.5 * (hi - lo),
                            torch.where(torch.isfinite(lo), lo.abs(), hi.abs())).clamp_min(1e-6)
            rho = torch.where(mask, rho_rel / (w * w), torch.zeros_like(diag))
        else:
            rho = torch.where(mask, rho_rel * diag.clamp_min(rho_floor), torch.zeros_like(diag))
    if rho0 is not None and state is None:       # cold start with a given initial penalty (e.g. the previous QP's)
        rho = torch.where(mask, rho0, torch.zeros_like(rho)).contiguous()
    if warm_zy:
        y_new = torch.where(rho > 0, zy_old["y"] * zy_old["rho"] / rho.clamp_min(1e-300), torch.zeros_like(rho))
        state = dict(z=zy_old["z"], y=y_new, rho=rho)
    if backend == "triton":
        from .batched_qp_triton import admm_iters, factor
        pr = factor(Hs, rho, HN, A_, Bv, d_)
        if state is not None:
            z, y = state["z"].contiguous().clone(), state["y"].contiguous().clone()
            X, V = None, None
        elif warm is not None:
            X, V = warm
            z = torch.minimum(torch.maximum(torch.cat([X[:, :N], V], dim=2), lo), hi).contiguous()
            y = torch.zeros_like(z)
        else:
            z, y = torch.zeros_like(gs), torch.zeros_like(gs)
            X, V, _ = admm_iters(pr, A_, Bv, d_, x0_, gN, gs, rho, lo, hi, z, y, 1.0, 1, keep_y=False)
        Zs = torch.cat([X[:, :N], V], dim=2) if X is not None else z.clone()
    else:
        fac = Riccati(Hs + torch.diag_embed(rho), HN, A_, Bv)
        if state is not None:
            z, y = state["z"], state["y"]
            X, V = fac.solve(gs - rho * (z - y), gN, d_, x0_)
            Zs = torch.cat([X[:, :N], V], dim=2)
        else:
            if warm is None:
                X, V = fac.solve(gs, gN, d_, x0_)
            else:
                X, V = warm
            Zs = torch.cat([X[:, :N], V], dim=2)
            z = torch.minimum(torch.maximum(Zs, lo), hi)
            y = torch.zeros_like(z)
    dual = torch.zeros(Zs.shape[0], dtype=Zs.dtype, device=Zs.device)
    tiny = 1e-12

    def adapt(Zs, z, y, rho, dual):
        m = mask
        r_p = (Zs - z).where(m, torch.zeros_like(z)).abs().amax(dim=(1, 2))
        n_p = torch.maximum(Zs.where(m, torch.zeros_like(z)).abs().amax(dim=(1, 2)),
                            z.where(m, torch.zeros_like(z)).abs().amax(dim=(1, 2))).clamp_min(tiny)
        n_d = (rho * y).abs().amax(dim=(1, 2)).clamp_min(tiny)
        scale = torch.sqrt((r_p / n_p).clamp_min(tiny) / (dual / n_d).clamp_min(tiny))
        scale = scale.clamp(1.0 / adapt_clip, adapt_clip)[:, None, None]
        return rho * scale, y / scale          # scaled dual y = lambda / rho keeps lambda

    used = None
    if backend == "triton":
        it = 0
        active = torch.ones(Zs.shape[0], dtype=torch.int32, device=Zs.device)
        used = torch.zeros(Zs.shape[0], dtype=torch.int32, device=Zs.device)
        out = None
        if X is not None:
            out = (X.contiguous().clone(), V.contiguous().clone(), dual)
        while it < iters:
            n = min(adapt_every - it % adapt_every if adapt_every > 0 else iters, iters - it)
            X, V, dual = admm_iters(pr, A_, Bv, d_, x0_, gN, gs, rho, lo, hi, z, y, alpha, n, active=active, out=out)
            out = (X, V, dual)
            used += n * active
            it += n
            Zs = torch.cat([X[:, :N], V], dim=2)
            if tol > 0:
                m = mask
                zero = torch.zeros_like(z)
                r_p = (Zs - z).where(m, zero).abs().amax(dim=(1, 2))
                n_p = torch.maximum(Zs.where(m, zero).abs().amax(dim=(1, 2)), z.where(m, zero).abs().amax(dim=(1, 2)))
                n_d = (rho * y).abs().amax(dim=(1, 2))
                conv = (r_p <= tol * n_p.clamp_min(tiny)) & (dual <= tol * n_d.clamp_min(tiny))
                active = active * (~conv).to(torch.int32)
                if int(active.sum()) == 0:
                    break
            if adapt_every > 0 and it % adapt_every == 0 and it < iters:
                rho_new, y_new = adapt(Zs, z, y, rho, dual)
                keep = active.bool()[:, None, None]
                rho = torch.where(keep, rho_new, rho).contiguous()
                y = torch.where(keep, y_new, y).contiguous()
                pr = factor(Hs, rho, HN, A_, Bv, d_, active=active)
    else:
        for it in range(iters):
            X, V = fac.solve(gs - rho * (z - y), gN, d_, x0_)
            Zs = torch.cat([X[:, :N], V], dim=2)
            Zr = alpha * Zs + (1.0 - alpha) * z
            z_new = torch.minimum(torch.maximum(Zr + y, lo), hi)
            dual = (rho * (z_new - z)).abs().amax(dim=(1, 2))
            z = z_new
            y = y + Zr - z
            if adapt_every > 0 and (it + 1) % adapt_every == 0 and it + 1 < iters:
                rho, y = adapt(Zs, z, y, rho, dual)
                fac = Riccati(Hs + torch.diag_embed(rho), HN, A_, Bv)
    if Dz is not None:                         # back to the original coordinates
        X, V = X * Dx[:, None, :], V * Dv[:, None, :]
        Zs = torch.cat([X[:, :N], V], dim=2)
        z, y = z * Dz[:, None, :], y * Dz[:, None, :]
        lo, hi = lo0, hi0
    viol = (torch.relu(lo - Zs) + torch.relu(Zs - hi)).where(mask, torch.zeros_like(Zs)).amax(dim=(1, 2))
    U, Lam = V[:, :, :nu], V[:, :, nu:]
    Eta = (p.E.unsqueeze(1) @ X[:, :N].unsqueeze(-1)).squeeze(-1) + (p.F.unsqueeze(1) @ Lam.unsqueeze(-1)).squeeze(-1) \
        + (p.H.unsqueeze(1) @ U.unsqueeze(-1)).squeeze(-1) + p.c.unsqueeze(1)
    return dict(X=X, U=U, Lam=Lam, Eta=Eta, prim=viol, dual=dual, iters=iters, state=dict(z=z, y=y, rho=rho),
                iters_used=used)
