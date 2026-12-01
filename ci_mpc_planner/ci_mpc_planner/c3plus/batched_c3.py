"""Batched C3+ solve (P2 of docs/DESIGN_batched_c3plus.md, src-f1 2026-11-25).

solve_batch(items) = C3Plus.solve for many problems at once: the same LCS scaling, ADMM rounds (QP -> complementarity
projection -> dual / penalty update), final QP with final_scaling and GetFullSolution assembly, with every QP of every
problem solved together by batched_qp.solve_qp (warm-started across a problem's consecutive QPs, as OSQP's
warm_starting). The x_from_rollout exact LCP rollouts stay on the CPU (c3plus.lcs_rollout, per item, with its relin).

Scope (asserted): the options of the honest stack and the declutter planner: scalar scale_lcs, u_lam_mode "const",
no u_lam_oo / lam_nonneg / lam_off_gap / face_slab / final_eq, no C3 warm start (warm=None), identical C3Options
across the batch. Items: dict(lcs=LCS, x0, Q, R, QN, xg, opts, relin=None).
"""
import numpy as np
import torch

from .batched_qp import QPBatch, solve_qp
from .c3plus import lcs_rollout
from .lcs import NU


def _same_opts(a, b):
    import dataclasses
    if a is b:
        return True
    for f in dataclasses.fields(a):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
            if not np.array_equal(np.asarray(x), np.asarray(y)):
                return False
        elif x != y:
            return False
    return True


def _check_opts(items):
    o = items[0]["opts"]
    for it in items[1:]:
        assert _same_opts(it["opts"], o), "batched C3+: identical C3Options across the batch"
    assert o.scale_vec is None and o.u_lam_mode == "const" and not o.lam_nonneg
    assert o.u_lam_oo == 0 or not any(k_ in ("oo", "obs") for it in items for k_ in (getattr(it["lcs"], "kinds", None) or [])), \
        "batched C3+: no per-type projection weight (u_lam_oo) with object-object / -obstacle pairs"
    assert o.lam_off_gap <= 0 and not o.face_slab and not getattr(o, "scale_fixed", 0.0)
    return o


def solve_batch(items, device="cuda", dtype=torch.float64, iters_first=150, iters_warm=150, rho_rel=0.1,
                adapt_every=25, rollout=True, rho_mode="hess", warm_qp="none", iters_final=300,
                backend="torch", qp_tol=0.0, ruiz=0):
    o = _check_opts(items)
    dev = torch.device(device)
    T = lambda a: torch.as_tensor(np.stack(a), dtype=dtype, device=dev)  # noqa: E731
    N = o.N
    L0 = items[0]["lcs"]
    nx, nl = L0.A.shape[0], L0.D.shape[1]
    b = len(items)
    # LCS scaling (C3Plus.solve: s = ||A|| / ||D||)
    s = np.array([np.linalg.norm(it["lcs"].A) / np.linalg.norm(it["lcs"].D) if o.scale_lcs else 1.0 for it in items])
    full = lambda M, k: np.repeat(M[None], k, 0) if M.ndim == 2 else M  # noqa: E731
    inf = np.inf
    v_lo = np.r_[[-o.u_xy_max, -o.u_xy_max, -o.u_z_max], np.full(nl, -inf)]
    v_hi = -v_lo.copy()
    v_hi[NU:] = inf
    x_lo, x_hi = np.full((N + 1, nx), -inf), np.full((N + 1, nx), inf)
    for k in range(1, N):
        x_lo[k, 10:13], x_hi[k, 10:13] = -o.ee_v_max, o.ee_v_max
        x_lo[k, 0:3], x_hi[k, 0:3] = o.ws_lo, o.ws_hi
        x_lo[k, 7:10], x_hi[k, 7:10] = o.ws_lo, o.ws_hi
    st = torch.as_tensor(s, dtype=dtype, device=dev)
    base = dict(
        A=T([it["lcs"].A for it in items]), B=T([it["lcs"].B for it in items]),
        D=T([it["lcs"].D for it in items]) * st[:, None, None], d=T([it["lcs"].d for it in items]),
        E=T([it["lcs"].E for it in items]) / st[:, None, None], F=T([it["lcs"].F for it in items]),
        H=T([it["lcs"].H for it in items]) / st[:, None, None], c=T([it["lcs"].c for it in items]) / st[:, None],
        Q=T([full(np.asarray(it["Q"]), N) for it in items]), R=T([full(np.asarray(it["R"]), N) for it in items]),
        QN=T([np.asarray(it["QN"]) for it in items]),
        xg=T([np.repeat(np.asarray(it["xg"])[None], N + 1, 0) if np.ndim(it["xg"]) == 1 else it["xg"] for it in items]),
        x0=T([it["x0"] for it in items]),
        v_lo=torch.as_tensor(v_lo, dtype=dtype, device=dev).expand(b, N, -1).clone(),
        v_hi=torch.as_tensor(v_hi, dtype=dtype, device=dev).expand(b, N, -1).clone(),
        x_lo=torch.as_tensor(x_lo, dtype=dtype, device=dev).expand(b, -1, -1).clone(),
        x_hi=torch.as_tensor(x_hi, dtype=dtype, device=dev).expand(b, -1, -1).clone())
    G_lam = torch.full((b, N, nl), o.g_lam, dtype=dtype, device=dev)
    G_eta = torch.full((b, N, nl), o.g_eta, dtype=dtype, device=dev)
    d_lam = torch.zeros((b, N, nl), dtype=dtype, device=dev)          # delta (projection), w (scaled duals)
    d_eta = torch.zeros_like(d_lam)
    w_lam, w_eta = torch.zeros_like(d_lam), torch.zeros_like(d_lam)
    su, se = float(np.sqrt(o.u_lam)), float(np.sqrt(o.u_eta))
    state, viol_hist, warm_z, warm_xv, used_hist = None, [], None, None, []
    rho_carry = None
    u_delta = None
    for it in range(o.admm_iter):
        p = QPBatch(**base, G_lam=G_lam, G_eta=G_eta, t_lam=d_lam - w_lam, t_eta=d_eta - w_eta)
        r = solve_qp(p, iters=iters_first if it == 0 else iters_warm, rho_rel=rho_rel, adapt_every=adapt_every,
                     state=state if isinstance(state, dict) else None, rho_mode=rho_mode,
                     warm=None if (it == 0 or warm_z is None) else warm_z, backend=backend, tol=qp_tol, ruiz=ruiz,
                     rho0=rho_carry)
        # warm start across C3's QPs (2026-11-25 check, 400 solves vs tight OSQP): carrying (z, y, adapted rho) left 5 %
        # of solves 14-18 mm off at 60 warm iterations; a cold start per QP (150 iterations) is at OSQP's noise floor
        if warm_qp == "full":
            state = r["state"]
        elif warm_qp == "rho":                      # cold (z, y), the previous QP's adapted penalty as the start
            state = None
            rho_carry = r["state"]["rho"]
        elif warm_qp == "zy":                       # (z, lambda) carried, penalty reset to the default each QP
            state = dict(r["state"], reset_rho=True)
        elif warm_qp == "z":
            state = "z"
            z_prev = r["state"]["z"]
        else:
            state = None
        if state == "z":
            state = None
            warm_xv = z_prev
        else:
            warm_xv = None
        warm_z = None if warm_xv is None else (torch.cat([warm_xv[:, :, :nx], (warm_xv[:, -1:, :nx] * 0)], 1), warm_xv[:, :, nx:])
        a_l, a_e = w_lam + r["Lam"], w_eta + r["Eta"]
        eta_larger = a_e * se > a_l * su
        d_lam = torch.clamp(torch.where(eta_larger, torch.zeros_like(a_l), a_l), min=0.0)
        d_eta = torch.clamp(torch.where(eta_larger, a_e, torch.zeros_like(a_e)), min=0.0)
        u_delta = r["U"]
        if r.get("iters_used") is not None:
            used_hist.append(r["iters_used"])
        viol_hist.append(torch.maximum((r["Lam"] - d_lam).abs().amax(dim=(1, 2)), (r["Eta"] - d_eta).abs().amax(dim=(1, 2))))
        w_lam = (w_lam + r["Lam"] - d_lam) / o.rho_scale
        w_eta = (w_eta + r["Eta"] - d_eta) / o.rho_scale
        G_lam, G_eta = G_lam * o.rho_scale, G_eta * o.rho_scale
    # final QP (c3_plus.cc AddAugmentedCost, is_final_solve): final_scaling on the inactive side of each final_idx pair
    Gf_l, Gf_e = G_lam.clone(), G_eta.clone()
    fi = list(range(d_lam.shape[2])) if getattr(o, "final_lock_all", False) else list(o.final_idx)
    if getattr(o, "final_lock_oo", False) and getattr(o, "_oo_idx", None):    # set by the caller from lcs.kinds
        fi = sorted(set(fi) | set(o._oo_idx))
    zero = d_lam[:, :, fi] == 0
    Gf_l[:, :, fi] = torch.where(zero, Gf_l[:, :, fi] * o.final_scaling, Gf_l[:, :, fi])
    Gf_e[:, :, fi] = torch.where(zero, Gf_e[:, :, fi], Gf_e[:, :, fi] * o.final_scaling)
    p = QPBatch(**base, G_lam=Gf_l, G_eta=Gf_e, t_lam=d_lam, t_eta=d_eta)
    r = solve_qp(p, iters=iters_final or iters_warm, rho_rel=rho_rel, adapt_every=adapt_every,
                 state=state if isinstance(state, dict) else None, rho_mode=rho_mode, warm=warm_z, backend=backend, tol=qp_tol, ruiz=ruiz,
                 rho0=rho_carry)
    if r.get("iters_used") is not None:
        used_hist.append(r["iters_used"])
    qp_iters = torch.stack(used_hist, 1).sum(1).cpu().numpy() if used_hist else None
    # assembly batched on the device (was ~100 us of numpy per item, dominating once the QPs ran fused, 2026-11-26)
    st3 = st[:, None, None]
    lam_full_t = d_lam * st3
    u_full_t = u_delta if o.admm_iter > 0 else r["U"]
    mv = lambda M, v: (M @ v.unsqueeze(-1)).squeeze(-1)  # noqa: E731
    xN = mv(base["A"], r["X"][:, N - 1]) + mv(base["B"], u_full_t[:, N - 1]) + mv(base["D"], d_lam[:, N - 1]) + base["d"]
    X_full_t = torch.cat([r["X"][:, :N], xN[:, None]], 1)
    if not (o.x_from_rollout and rollout):
        e = r["X"] - base["xg"]
        cost_t = (torch.einsum("bki,bkij,bkj->b", e[:, :N], base["Q"], e[:, :N])
                  + torch.einsum("bki,bkij,bkj->b", r["U"], base["R"], r["U"])
                  + torch.einsum("bi,bij,bj->b", e[:, N], base["QN"], e[:, N])).cpu().numpy()
    X, U, Lam, Eta = (r[k].cpu().numpy() for k in ("X", "U", "Lam", "Eta"))
    Lam_s, lam_full, u_full, X_full = (Lam * s[:, None, None], lam_full_t.cpu().numpy(), u_full_t.cpu().numpy(),
                                       X_full_t.cpu().numpy())
    viol = torch.stack(viol_hist, 1).cpu().numpy() if viol_hist else np.zeros((b, 0))
    prim = r["prim"].cpu().numpy()
    out = []
    for i, item in enumerate(items):
        res = dict(ok=True, X=X[i], U=U[i], Lam=Lam_s[i], Eta=Eta[i], X_full=X_full[i], U_full=u_full[i],
                   Lam_full=lam_full[i], viol=list(viol[i]), scale=s[i], prim=float(prim[i]))
        if qp_iters is not None:
            res["qp_iters"] = int(qp_iters[i])
        if o.x_from_rollout and rollout:
            lcs, x0 = item["lcs"], np.asarray(item["x0"], float)
            res.update(X_admm=X[i], X_full_admm=X_full[i], Lam_admm=Lam_s[i])
            Xr, Lr = lcs_rollout(lcs, x0, U[i], item.get("relin"))
            Xf, lf = lcs_rollout(lcs, x0, u_full[i], item.get("relin"))
            res.update(X=Xr, Lam=Lr, X_full=Xf, Lam_full=lf,
                       Eta=np.stack([lcs.E @ Xr[k] + lcs.F @ Lr[k] + lcs.H @ U[i][k] + lcs.c for k in range(N)]))
            Qs, Rs = np.asarray(item["Q"]), np.asarray(item["R"])
            xg = np.asarray(item["xg"])
            xgs = np.repeat(xg[None], N + 1, 0) if xg.ndim == 1 else xg
            Qk = (lambda k: Qs if Qs.ndim == 2 else Qs[k])
            Rk = (lambda k: Rs if Rs.ndim == 2 else Rs[k])
            Xc = res["X"]
            cost = sum((Xc[k] - xgs[k]) @ Qk(k) @ (Xc[k] - xgs[k]) + U[i][k] @ Rk(k) @ U[i][k] for k in range(N))
            cost += (Xc[N] - xgs[N]) @ np.asarray(item["QN"]) @ (Xc[N] - xgs[N])
            res["cost"] = float(cost)
        else:
            res["cost"] = float(cost_t[i])
        out.append(res)
    return out
