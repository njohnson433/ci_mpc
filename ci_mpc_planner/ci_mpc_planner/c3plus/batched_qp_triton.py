"""Fused ADMM inner iterations for batched_qp.solve_qp (P1b of docs/DESIGN_batched_c3plus.md, src-f1 2026-11-26).

One Triton program per problem runs n_iter ADMM iterations entirely on chip: the Riccati affine pass (backward sweep,
forward rollout), over-relaxation, box projection and scaled-dual update, knot by knot. The torch path launches ~100
tiny kernels per iteration; this is one launch per chunk between rho adaptations. The Riccati factorization stays in
torch (batched, done once per adaptation); `pre()` folds it into the per-knot matrices the affine pass needs:

  backward  h = P_{k+1} d + p,   w = qv + Bv' h,   kk = -Qinv w,   p <- qx + A' h + K' w
  forward   v = K x + kk,        x <- A x + Bv v + d

with q = gs - rho (z - y) (identical algebra to Riccati.solve: K = -Qinv Qvx, Qinv symmetric). float64 only.
"""
import torch
import triton
import triton.language as tl


def _p2(n):
    return max(2, triton.next_power_of_2(n))


@triton.jit
def _admm_kernel(Qi_ptr, c_ptr, K_ptr, A_ptr, Bv_ptr, d_ptr, x0_ptr, gN_ptr,
                 gs_ptr, rho_ptr, lo_ptr, hi_ptr, z_ptr, y_ptr, kk_ptr, X_ptr, V_ptr, dual_ptr, act_ptr, alpha, keep_y,
                 n_iter, N: tl.constexpr, NX: tl.constexpr, NV: tl.constexpr, PX: tl.constexpr, PV: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    act = tl.load(act_ptr + b)                          # 0 = converged (tol mode): no iterations, outputs untouched
    NZ: tl.constexpr = NX + NV
    ix = tl.arange(0, PX)
    iv = tl.arange(0, PV)
    mx, mv = ix < NX, iv < NV
    rx, cx = ix[:, None], ix[None, :]
    rv, cv = iv[:, None], iv[None, :]
    mxx = (rx < NX) & (cx < NX)
    mxv = (rx < NX) & (cv < NV)
    mvx = (rv < NV) & (cx < NX)
    mvv = (rv < NV) & (cv < NV)
    A = tl.load(A_ptr + b * NX * NX + rx * NX + cx, mask=mxx, other=0.0)
    Bv = tl.load(Bv_ptr + b * NX * NV + rx * NV + cv, mask=mxv, other=0.0)
    d = tl.load(d_ptr + b * NX + ix, mask=mx, other=0.0)
    x0 = tl.load(x0_ptr + b * NX + ix, mask=mx, other=0.0)
    gN = tl.load(gN_ptr + b * NX + ix, mask=mx, other=0.0)
    dual = tl.zeros([PX], dtype=tl.float64)
    for it in range(n_iter * act):
        dual = tl.zeros([PX], dtype=tl.float64)
        p = gN
        for kr in range(N):
            k = N - 1 - kr
            s = b * N + k
            zo = s * NZ
            qx = tl.load(gs_ptr + zo + ix, mask=mx, other=0.0) - tl.load(rho_ptr + zo + ix, mask=mx, other=0.0) * (
                tl.load(z_ptr + zo + ix, mask=mx, other=0.0) - tl.load(y_ptr + zo + ix, mask=mx, other=0.0))
            qv = tl.load(gs_ptr + zo + NX + iv, mask=mv, other=0.0) - tl.load(rho_ptr + zo + NX + iv, mask=mv, other=0.0) * (
                tl.load(z_ptr + zo + NX + iv, mask=mv, other=0.0) - tl.load(y_ptr + zo + NX + iv, mask=mv, other=0.0))
            h = tl.load(c_ptr + s * NX + ix, mask=mx, other=0.0) + p
            K = tl.load(K_ptr + s * NV * NX + rv * NX + cx, mask=mvx, other=0.0)       # (PV, PX)
            Qi = tl.load(Qi_ptr + s * NV * NV + rv * NV + cv, mask=mvv, other=0.0)
            w = qv + tl.sum(Bv * h[:, None], 0)                                       # Bv' h
            kk = -tl.sum(Qi * w[None, :], 1)
            p = qx + tl.sum(A * h[:, None], 0) + tl.sum(K * w[:, None], 0)          # A' h + K' w
            tl.store(kk_ptr + s * NV + iv, kk, mask=mv)
        tl.debug_barrier()
        x = x0
        for k in range(N):
            s = b * N + k
            zo = s * NZ
            K = tl.load(K_ptr + s * NV * NX + rv * NX + cx, mask=mvx, other=0.0)
            v = tl.sum(K * x[None, :], 1) + tl.load(kk_ptr + s * NV + iv, mask=mv, other=0.0)
            # z / y update of knot k, x part then v part
            zx = tl.load(z_ptr + zo + ix, mask=mx, other=0.0)
            yx = tl.load(y_ptr + zo + ix, mask=mx, other=0.0)
            rr = tl.load(rho_ptr + zo + ix, mask=mx, other=0.0)
            Zr = alpha * x + (1.0 - alpha) * zx
            zn = tl.minimum(tl.maximum(Zr + yx, tl.load(lo_ptr + zo + ix, mask=mx, other=0.0)),
                            tl.load(hi_ptr + zo + ix, mask=mx, other=0.0))
            dual = tl.maximum(dual, tl.abs(rr * (zn - zx)))
            tl.store(z_ptr + zo + ix, zn, mask=mx)
            tl.store(y_ptr + zo + ix, keep_y * (yx + Zr - zn), mask=mx)
            zv = tl.load(z_ptr + zo + NX + iv, mask=mv, other=0.0)
            yv = tl.load(y_ptr + zo + NX + iv, mask=mv, other=0.0)
            rv_ = tl.load(rho_ptr + zo + NX + iv, mask=mv, other=0.0)
            Zrv = alpha * v + (1.0 - alpha) * zv
            znv = tl.minimum(tl.maximum(Zrv + yv, tl.load(lo_ptr + zo + NX + iv, mask=mv, other=0.0)),
                             tl.load(hi_ptr + zo + NX + iv, mask=mv, other=0.0))
            dual = tl.maximum(dual, tl.max(tl.abs(rv_ * (znv - zv)), 0))
            tl.store(z_ptr + zo + NX + iv, znv, mask=mv)
            tl.store(y_ptr + zo + NX + iv, keep_y * (yv + Zrv - znv), mask=mv)
            tl.store(X_ptr + (b * (N + 1) + k) * NX + ix, x, mask=mx)
            tl.store(V_ptr + s * NV + iv, v, mask=mv)
            x = tl.sum(A * x[None, :], 1) + tl.sum(Bv * v[None, :], 1) + d
        tl.store(X_ptr + (b * (N + 1) + N) * NX + ix, x, mask=mx)
        tl.debug_barrier()
    tl.store(dual_ptr + b, tl.max(dual, 0), mask=act != 0)


@triton.jit
def _factor_kernel(H_ptr, rho_ptr, HN_ptr, A_ptr, Bv_ptr, d_ptr, K_ptr, Qi_ptr, c_ptr, act_ptr,
                   N: tl.constexpr, NX: tl.constexpr, NV: tl.constexpr, PX: tl.constexpr, PV: tl.constexpr):
    """Riccati backward sweep of one problem (batched_qp.Riccati with Hs + diag(rho)): stores K_k, Qvv_k^-1 and
    c_k = P_{k+1} d. Qvv^-1 by Gauss-Jordan (Qvv SPD, no pivoting); padding rows / columns stay zero (identity in Qvv)."""
    b = tl.program_id(0).to(tl.int64)
    NZ: tl.constexpr = NX + NV
    ix = tl.arange(0, PX)
    iv = tl.arange(0, PV)
    rx, cx = ix[:, None], ix[None, :]
    rv, cv = iv[:, None], iv[None, :]
    mxx = (rx < NX) & (cx < NX)
    mxv = (rx < NX) & (cv < NV)
    mvx = (rv < NV) & (cx < NX)
    mvv = (rv < NV) & (cv < NV)
    A = tl.load(A_ptr + b * NX * NX + rx * NX + cx, mask=mxx, other=0.0)
    At = tl.load(A_ptr + b * NX * NX + cx * NX + rx, mask=mxx, other=0.0)
    Bv = tl.load(Bv_ptr + b * NX * NV + rx * NV + cv, mask=mxv, other=0.0)     # (PX, PV)
    Bt = tl.load(Bv_ptr + b * NX * NV + cx * NV + rv, mask=mvx, other=0.0)     # (PV, PX)
    d = tl.load(d_ptr + b * NX + ix, mask=ix < NX, other=0.0)
    P = tl.load(HN_ptr + b * NX * NX + rx * NX + cx, mask=mxx, other=0.0)
    eye_v = (rv == cv).to(tl.float64)
    act = tl.load(act_ptr + b)
    for kr in range(N * act):
        k = N - 1 - kr
        s = b * N + k
        ho = s * NZ * NZ
        tl.store(c_ptr + s * NX + ix, tl.sum(P * d[None, :], 1), mask=ix < NX)
        Hxx = tl.load(H_ptr + ho + rx * NZ + cx, mask=mxx, other=0.0)
        Hvv = tl.load(H_ptr + ho + (NX + rv) * NZ + NX + cv, mask=mvv, other=0.0)
        Hvx = tl.load(H_ptr + ho + (NX + rv) * NZ + cx, mask=mvx, other=0.0)
        rho_x = tl.load(rho_ptr + s * NZ + ix, mask=ix < NX, other=0.0)
        rho_v = tl.load(rho_ptr + s * NZ + NX + iv, mask=iv < NV, other=0.0)
        Hxx = Hxx + tl.where(rx == cx, rho_x[:, None], 0.0)
        Hvv = Hvv + tl.where(rv == cv, rho_v[:, None], 0.0)
        PA = tl.dot(P, A)                                                    # (PX, PX)
        PB = tl.dot(P, Bv)                                                   # (PX, PV)
        Qxx = Hxx + tl.dot(At, PA)
        Qvv = Hvv + tl.dot(Bt, PB)
        Qvv = 0.5 * (Qvv + tl.trans(Qvv))
        Qvv = tl.where(mvv, Qvv, eye_v)
        Qvx = Hvx + tl.dot(Bt, PA)                                           # (PV, PX)
        # Gauss-Jordan inverse of Qvv
        M = Qvv
        Inv = eye_v
        for i in tl.static_range(NV):
            row_m = tl.sum(tl.where(rv == i, M, 0.0), 0)                     # M[i, :]
            row_i = tl.sum(tl.where(rv == i, Inv, 0.0), 0)
            piv = tl.sum(tl.where(iv == i, row_m, 0.0), 0)
            row_m = row_m / piv
            row_i = row_i / piv
            col = tl.sum(tl.where(cv == i, M, 0.0), 1)                       # M[:, i]
            col = tl.where(iv == i, 0.0, col)
            M = tl.where(rv == i, row_m[None, :], M - col[:, None] * row_m[None, :])
            Inv = tl.where(rv == i, row_i[None, :], Inv - col[:, None] * row_i[None, :])
        Inv = 0.5 * (Inv + tl.trans(Inv))
        Inv = tl.where(mvv, Inv, 0.0)
        K = -tl.dot(Inv, Qvx)                                                # (PV, PX)
        tl.store(K_ptr + s * NV * NX + rv * NX + cx, K, mask=mvx)
        tl.store(Qi_ptr + s * NV * NV + rv * NV + cv, Inv, mask=mvv)
        P = Qxx + tl.dot(tl.trans(Qvx), K)
        P = 0.5 * (P + tl.trans(P))


def factor(Hs, rho, HN, A, Bv, d, num_warps=4, active=None):
    """Fused Riccati factorization of Hs + diag(rho): dict(K, Qi, c) as pre() returns from a torch Riccati."""
    b, N, nz, _ = Hs.shape
    nx = A.shape[1]
    nv = nz - nx
    K = torch.empty(b, N, nv, nx, dtype=Hs.dtype, device=Hs.device)
    Qi = torch.empty(b, N, nv, nv, dtype=Hs.dtype, device=Hs.device)
    c = torch.empty(b, N, nx, dtype=Hs.dtype, device=Hs.device)
    ct = lambda t: t.contiguous()  # noqa: E731
    if active is None:
        active = torch.ones(b, dtype=torch.int32, device=Hs.device)
    _factor_kernel[(b,)](ct(Hs), ct(rho), ct(HN), ct(A), ct(Bv), ct(d), K, Qi, c, active,
                         N=N, NX=nx, NV=nv, PX=max(16, _p2(nx)), PV=max(16, _p2(nv)), num_warps=num_warps)
    return dict(K=K, Qi=Qi, c=c)


def pre(fac, d):
    """Per-knot data of the affine pass from a batched_qp.Riccati factorization: K (b, N, nv, nx), Qvv^-1 (b, N, nv, nv),
    c = P_{k+1} d (b, N, nx)."""
    K = torch.stack(fac.K, 1)
    Qi = torch.stack(fac.Qvv_ch, 1)
    c = (torch.stack(fac.Pn, 1) @ d[:, None, :, None]).squeeze(-1)
    return dict(Qi=Qi.contiguous(), c=c.contiguous(), K=K.contiguous())


def admm_iters(pr, A, Bv, d, x0, gN, gs, rho, lo, hi, z, y, alpha, n_iter, num_warps=1, keep_y=True, active=None,
               out=None):
    """n_iter fused ADMM iterations; z, y updated in place. Returns X (b, N+1, nx), V (b, N, nv), dual (b,).
    keep_y=False with z = y = 0, alpha 1, n_iter 1 = solve_qp's cold start (unconstrained LQ, z = clip, y = 0).
    active (b,) int32: 0 skips that problem (its z, y and out buffers stay as they are); out = (X, V, dual) to reuse."""
    b, N, nz = gs.shape
    nx = A.shape[1]
    nv = nz - nx
    if out is None:
        X = torch.empty(b, N + 1, nx, dtype=gs.dtype, device=gs.device)
        V = torch.empty(b, N, nv, dtype=gs.dtype, device=gs.device)
        dual = torch.zeros(b, dtype=gs.dtype, device=gs.device)
    else:
        X, V, dual = out
    kk = torch.empty(b, N, nv, dtype=gs.dtype, device=gs.device)
    if active is None:
        active = torch.ones(b, dtype=torch.int32, device=gs.device)
    c = lambda t: t.contiguous()  # noqa: E731
    _admm_kernel[(b,)](pr["Qi"], pr["c"], pr["K"], c(A), c(Bv), c(d), c(x0), c(gN),
                       c(gs), c(rho), c(lo), c(hi), z, y, kk, X, V, dual, active, float(alpha), float(keep_y), int(n_iter),
                       N=N, NX=nx, NV=nv, PX=_p2(nx), PV=_p2(nv), num_warps=num_warps)
    return X, V, dual
