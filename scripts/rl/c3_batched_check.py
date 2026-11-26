#!/usr/bin/env python3
"""P1 / P2 checks of docs/DESIGN_batched_c3plus.md against the regression set (c3_dump.py) (src-f1, 2026-11-25).

p1: re-run recorded C3Plus.solve calls on the CPU with a recording proxy around OSQP (every QP's P / q / solution),
    recover each QP's consensus weights / targets, solve ALL captured QPs as one batch with batched_qp.solve_qp and
    compare with OSQP: objective (relative gap), first-knot u, whole-plan u / lam, box violation; a subset also against
    a tight OSQP (eps 1e-10, polish) as the reference both are judged by.
Run with a python that has torch:  ~/venvs/sbi/bin/python c3_batched_check.py p1 [--max-solves 2000] [--device cuda]
"""
import argparse
import glob
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import push_env  # noqa: E402,F401  (sys.path for ci_mpc_planner)
from ci_mpc_planner.c3plus import c3plus as C3  # noqa: E402
from ci_mpc_planner.c3plus.lcs import LCS, NU  # noqa: E402

REG = os.path.expanduser("~/ci_mpc_runs/c3gpu/regset")


def load_solves(path, max_solves):
    out = []
    for f in sorted(glob.glob(os.path.join(path, "ep_*.pkl"))):
        out += pickle.load(open(f, "rb"))["solves"]
        if len(out) >= max_solves:
            break
    return out[:max_solves]


def lcs_of(d):
    L = LCS.__new__(LCS)
    for k, v in d.items():
        setattr(L, k, v)
    return L


class _Proxy:
    """osqp.OSQP stand-in: records (P diagonal, q, solution, status, iters) of every solve."""
    log = []
    keep_full = True

    def __init__(self):
        import osqp
        self.s = osqp.OSQP()

    def setup(self, P, q, A, l, u, **kw):
        self.P, self.q, self.A, self.l, self.u = P.copy(), q.copy(), A.copy(), l.copy(), u.copy()
        return self.s.setup(P, q, A, l, u, **kw)

    def update(self, Px=None, q=None, **kw):
        if Px is not None:
            self.P.data[:] = Px
        if q is not None:
            self.q = q.copy()
        return self.s.update(**({} if Px is None else {"Px": Px}), **({} if q is None else {"q": q}), **kw)

    def solve(self, **kw):
        r = self.s.solve(**kw)
        _Proxy.log.append(dict(Pdiag=self.P.diagonal().copy(), q=self.q.copy(), x=None if r.x is None else r.x.copy(),
                               status=int(r.info.status_val), iters=int(r.info.iter),
                               full=(self.P.copy(), self.q.copy(), self.A, self.l, self.u) if _Proxy.keep_full else None))
        return r


def capture(solves):
    """re-run each recorded solve with the proxy; returns per QP: (solve index, G (N,2,nl), target (N,2,nl), z) and
    the per-solve scaled LCS. Also checks the re-run reproduces the recorded plan (determinism of the regression set)."""
    class NS:
        OSQP = _Proxy
    real = C3.osqp
    C3.osqp = NS
    qps, scaled, repro = [], [], 0
    try:
        for i, r in enumerate(solves):
            c3 = C3.C3Plus(r["opts"])
            relin_seq = list(r["relin"])
            c3.relin = (lambda x, _s=relin_seq: lcs_of(_s.pop(0)["lcs"])) if relin_seq else None
            _Proxy.log = []
            out = c3.solve(lcs_of(r["lcs"]), r["x0"], r["Q"], r["R"], r["QN"], r["xg"], slab=r["slab"], warm=r["warm"])
            repro += bool(np.allclose(out["U"], r["out"]["U"], atol=1e-12) and np.allclose(out["X"], r["out"]["X"], atol=1e-12))
            o, L = r["opts"], r["lcs"]
            N, nx, nl = o.N, L["A"].shape[0], L["D"].shape[1]
            s = np.linalg.norm(L["A"]) / np.linalg.norm(L["D"]) if o.scale_lcs else 1.0
            scaled.append(dict(D=L["D"] * s, E=L["E"] / s, F=L["F"], c=L["c"] / s, H=L["H"] / s, s=s))
            nb = NU + 2 * nl
            nX = (N + 1) * nx
            cons = np.concatenate([np.r_[np.arange(nX + k * nb + NU, nX + k * nb + NU + nl),
                                         np.arange(nX + k * nb + NU + nl, nX + (k + 1) * nb)] for k in range(N)])
            for q in _Proxy.log:
                G = (q["Pdiag"][cons] - 1e-12) / 2.0
                tgt = -q["q"][cons] / (2.0 * np.maximum(G, 1e-300))
                qps.append(dict(i=i, G=G.reshape(N, 2, nl), t=tgt.reshape(N, 2, nl), z=q["x"], status=q["status"],
                                iters=q["iters"], N=N, nx=nx, nl=nl, full=q["full"]))
    finally:
        C3.osqp = real
    return qps, scaled, repro


def batch_of(qps, solves, scaled, torch, dev):
    from ci_mpc_planner.c3plus.batched_qp import QPBatch
    f64 = dict(dtype=torch.float64, device=dev)
    T = lambda a: torch.tensor(np.stack(a), **f64)  # noqa: E731
    r0 = solves[qps[0]["i"]]
    o, N, nx, nl = r0["opts"], qps[0]["N"], qps[0]["nx"], qps[0]["nl"]
    inf = np.inf
    v_lo = np.r_[[-o.u_xy_max, -o.u_xy_max, -o.u_z_max], np.full(nl, -inf)]
    v_hi = np.r_[[o.u_xy_max, o.u_xy_max, o.u_z_max], np.full(nl, inf)]
    x_lo, x_hi = np.full((N + 1, nx), -inf), np.full((N + 1, nx), inf)
    for k in range(1, N):
        x_lo[k, 10:13], x_hi[k, 10:13] = -o.ee_v_max, o.ee_v_max
        x_lo[k, 0:3], x_hi[k, 0:3] = o.ws_lo, o.ws_hi
        x_lo[k, 7:10], x_hi[k, 7:10] = o.ws_lo, o.ws_hi
    rs = [solves[q["i"]] for q in qps]
    sc = [scaled[q["i"]] for q in qps]
    Qs = [np.repeat(r["Q"][None], N, 0) if r["Q"].ndim == 2 else r["Q"] for r in rs]
    Rs = [np.repeat(r["R"][None], N, 0) if r["R"].ndim == 2 else r["R"] for r in rs]
    xgs = [np.repeat(r["xg"][None], N + 1, 0) if r["xg"].ndim == 1 else r["xg"] for r in rs]
    b = len(qps)
    return QPBatch(A=T([r["lcs"]["A"] for r in rs]), B=T([r["lcs"]["B"] for r in rs]), D=T([s["D"] for s in sc]),
                   d=T([r["lcs"]["d"] for r in rs]), E=T([s["E"] for s in sc]), F=T([s["F"] for s in sc]),
                   H=T([s["H"] for s in sc]), c=T([s["c"] for s in sc]), Q=T(Qs), R=T(Rs), QN=T([r["QN"] for r in rs]),
                   xg=T(xgs), x0=T([r["x0"] for r in rs]),
                   G_lam=T([q["G"][:, 0] for q in qps]), G_eta=T([q["G"][:, 1] for q in qps]),
                   t_lam=T([q["t"][:, 0] for q in qps]), t_eta=T([q["t"][:, 1] for q in qps]),
                   v_lo=T([np.repeat(v_lo[None], N, 0)] * b), v_hi=T([np.repeat(v_hi[None], N, 0)] * b),
                   x_lo=T([x_lo] * b), x_hi=T([x_hi] * b))


def objective(p, X, U, Lam, Eta, j):
    """exact QP objective (incl. constants) of problem j, numpy."""
    A = lambda t: t[j].cpu().numpy()  # noqa: E731
    Q, R, QN, xg = A(p.Q), A(p.R), A(p.QN), A(p.xg)
    Gl, Ge, tl, te = A(p.G_lam), A(p.G_eta), A(p.t_lam), A(p.t_eta)
    N = Q.shape[0]
    f = sum((X[k] - xg[k]) @ Q[k] @ (X[k] - xg[k]) + U[k] @ R[k] @ U[k] for k in range(N))
    f += (X[N] - xg[N]) @ QN @ (X[N] - xg[N])
    f += float(np.sum(Gl * (Lam - tl) ** 2) + np.sum(Ge * (Eta - te) ** 2))
    return float(f)


def split_z(z, N, nx, nl):
    nb = NU + 2 * nl
    nX = (N + 1) * nx
    X = z[:nX].reshape(N + 1, nx)
    blk = z[nX:].reshape(N, nb)
    return X, blk[:, :NU], blk[:, NU:NU + nl], blk[:, NU + nl:]


def p1(a):
    import torch
    from ci_mpc_planner.c3plus.batched_qp import solve_qp
    solves = load_solves(a.reg, a.max_solves)
    t0 = time.time()
    qps, scaled, repro = capture(solves)
    print(f"{len(solves)} solves re-run on CPU ({repro} reproduce the recorded plan exactly), {len(qps)} QPs captured "
          f"in {time.time() - t0:.0f} s", flush=True)
    qps = [q for q in qps if q["z"] is not None and q["status"] in (1, 2)]
    dev = torch.device(a.device)
    p = batch_of(qps, solves, scaled, torch, dev)
    for it, rr in [(int(x.split(":")[0]), float(x.split(":")[1])) for x in a.grid.split(",")]:
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.time()
        res = solve_qp(p, iters=it, rho_rel=rr, backend=a.backend, tol=a.qp_tol, ruiz=a.ruiz, adapt_every=a.adapt_every)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t1
        X, U, Lam, Eta = (res[k].cpu().numpy() for k in ("X", "U", "Lam", "Eta"))
        gaps, du0, du, dlam, viol_o = [], [], [], [], []
        for j, q in enumerate(qps):
            Xo, Uo, Lo, Eo = split_z(q["z"], q["N"], q["nx"], q["nl"])
            fo, fb = objective(p, Xo, Uo, Lo, Eo, j), objective(p, X[j], U[j], Lam[j], Eta[j], j)
            gaps.append((fb - fo) / max(abs(fo), 1e-9))
            du0.append(np.abs(U[j, 0] - Uo[0]).max())
            du.append(np.abs(U[j] - Uo).max())
            dlam.append(np.abs(Lam[j] - Lo).max())
        gaps, du0, du, dlam = map(np.array, (gaps, du0, du, dlam))
        if a.tight > 0:
            import osqp
            gb, go, ub, uo = [], [], [], []
            for j in range(0, len(qps), max(1, len(qps) // a.tight)):
                P_, q_, A_, l_, u_ = qps[j]["full"]
                sv = osqp.OSQP()
                sv.setup(P_, q_, A_, l_, u_, verbose=False, eps_abs=1e-10, eps_rel=1e-10, max_iter=200000, polishing=True,
                         eps_prim_inf=1e-12, eps_dual_inf=1e-12, scaling=10)
                rt = sv.solve(raise_error=False)
                if rt.x is None:
                    continue
                Xt, Ut, Lt, Et = split_z(rt.x, qps[j]["N"], qps[j]["nx"], qps[j]["nl"])
                Xo, Uo, Lo, Eo = split_z(qps[j]["z"], qps[j]["N"], qps[j]["nx"], qps[j]["nl"])
                ft = objective(p, Xt, Ut, Lt, Et, j)
                go.append((objective(p, Xo, Uo, Lo, Eo, j) - ft) / abs(ft))
                gb.append((objective(p, X[j], U[j], Lam[j], Eta[j], j) - ft) / abs(ft))
                uo.append(np.abs(Uo[0] - Ut[0]).max())
                ub.append(np.abs(U[j, 0] - Ut[0]).max())
            go, gb, uo, ub = map(np.array, (go, gb, uo, ub))
            print(f"   vs tight OSQP ({len(go)} QPs): obj gap OSQP-default med {np.median(go):+.1e} p99 {np.percentile(go, 99):+.1e}"
                  f" | batched med {np.median(gb):+.1e} p99 {np.percentile(gb, 99):+.1e};  |du0| OSQP-default p99 / max "
                  f"{np.percentile(uo, 99):.1e} / {uo.max():.1e} | batched {np.percentile(ub, 99):.1e} / {ub.max():.1e}", flush=True)
        pv = res["prim"].cpu().numpy()
        print(f"iters {it:3d} rho_rel {rr:g}: {len(qps)} QPs in {dt * 1e3:.0f} ms ({dt / len(qps) * 1e6:.0f} us / QP); "
              f"obj gap (batched - OSQP) / |OSQP| med {np.median(gaps):+.1e} p1 {np.percentile(gaps, 1):+.1e} "
              f"p99 {np.percentile(gaps, 99):+.1e}; |du0| p50 / p99 / max {np.median(du0):.1e} / {np.percentile(du0, 99):.1e} / "
              f"{du0.max():.1e} m; |du| p99 {np.percentile(du, 99):.1e}; |dlam| p99 {np.percentile(dlam, 99):.1e}; "
              f"box viol max {pv.max():.1e}", flush=True)
        if res.get("iters_used") is not None:
            iu = res["iters_used"].cpu().numpy()
            print(f"   iterations used: mean {iu.mean():.0f} p50 {np.median(iu):.0f} p90 {np.percentile(iu, 90):.0f} "
                  f"max {iu.max()}", flush=True)
    print("OSQP iterations of these QPs: median", int(np.median([q["iters"] for q in qps])), flush=True)


def p2(a):
    """batched C3+ (solve_batch) vs the recorded OSQP C3+ solves: final-QP u, full-solution u, and the per-replan
    ranking of the samples by plan cost under the SAME frozen-LCS rollout (relin needs the factory, not recorded)."""
    import torch
    from collections import defaultdict
    from ci_mpc_planner.c3plus.batched_c3 import solve_batch
    from ci_mpc_planner.c3plus.c3plus import lcs_rollout
    eps = sorted(glob.glob(os.path.join(a.reg, "ep_*.pkl")))
    items, meta = [], []
    for e, f in enumerate(eps):
        for r in pickle.load(open(f, "rb"))["solves"]:
            items.append(dict(lcs=lcs_of(r["lcs"]), x0=r["x0"], Q=r["Q"], R=r["R"], QN=r["QN"], xg=r["xg"], opts=r["opts"],
                              relin=None))
            meta.append(dict(ep=e, replan=r["replan"], out=r["out"]))
        if len(items) >= a.max_solves:
            break
    items, meta = items[:a.max_solves], meta[:a.max_solves]
    if a.device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    res = solve_batch(items, device=a.device, iters_first=a.it_first, iters_warm=a.it_warm, rollout=False,
                      rho_mode=a.rho_mode, rho_rel=a.rho_rel, warm_qp=a.warm_qp,
                      iters_final=a.it_final or None, backend=a.backend, qp_tol=a.qp_tol, ruiz=a.ruiz)
    if a.device == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t0
    du, duf, cb, co = [], [], [], []
    for it, m, r in zip(items, meta, res):
        o = m["out"]
        Uo = o["U"]
        du.append(np.abs(r["U"][0] - Uo[0]).max())
        duf.append(np.abs(r["U_full"][0] - o["U_full"][0]).max())
        xg = np.asarray(it["xg"])
        def cost(U):
            X, _ = lcs_rollout(it["lcs"], it["x0"], U, None)
            return float(sum((X[k] - xg) @ it["Q"] @ (X[k] - xg) for k in range(len(X))))
        cb.append(cost(r["U_full"]))
        co.append(cost(o["U_full"]))
    du, duf = np.array(du), np.array(duf)
    grp = defaultdict(list)
    for j, m in enumerate(meta):
        grp[(m["ep"], m["replan"])].append(j)
    same = [int(np.argmin([cb[j] for j in g]) == np.argmin([co[j] for j in g])) for g in grp.values() if len(g) > 1]
    print(f"{len(items)} C3+ solves in one batch: {dt:.1f} s ({dt / len(items) * 1e3:.2f} ms / solve; OSQP C3+ ~20 ms / solve "
          f"on one P-core); final-QP |du0| p50 {np.median(du):.1e} p99 {np.percentile(du, 99):.1e} max {du.max():.1e} m; "
          f"full-solution |du0| p50 {np.median(duf):.1e} p99 {np.percentile(duf, 99):.1e} max {duf.max():.1e} m; "
          f"replans with the same best sample (frozen-LCS rollout cost): {sum(same)}/{len(same)} = {np.mean(same):.1%}",
          flush=True)
    if "qp_iters" in res[0]:
        qi = np.array([r["qp_iters"] for r in res])
        print(f"   QP iterations per C3+ solve: mean {qi.mean():.0f} p50 {np.median(qi):.0f} p90 {np.percentile(qi, 90):.0f} "
              f"(fixed schedule {a.it_first + 7 * a.it_warm + (a.it_final or a.it_warm)})", flush=True)


def p2ref(a):
    """noise floor: the same recorded solves with OSQP C3+ at tight tolerances (eps 1e-9, polish) as reference; how far
    are (a) the recorded default-OSQP C3+ and (b) the batched C3+ from it (final-QP u0, full-solution u0)."""
    import copy
    import torch
    from ci_mpc_planner.c3plus.batched_c3 import solve_batch
    solves = load_solves(a.reg, a.max_solves)
    items = [dict(lcs=lcs_of(r["lcs"]), x0=r["x0"], Q=r["Q"], R=r["R"], QN=r["QN"], xg=r["xg"], opts=r["opts"], relin=None)
             for r in solves]
    res = solve_batch(items, device=a.device, iters_first=a.it_first, iters_warm=a.it_warm, rollout=False,
                      rho_mode=a.rho_mode, rho_rel=a.rho_rel, warm_qp=a.warm_qp,
                      iters_final=a.it_final or None)
    do, db, dof, dbf = [], [], [], []
    for r, it, rb in zip(solves, items, res):
        o2 = copy.copy(r["opts"])
        o2.osqp = dict(r["opts"].osqp, eps_abs=1e-9, eps_rel=1e-9, max_iter=100000, polishing=True)
        o2.x_from_rollout = False
        t = C3.C3Plus(o2).solve(it["lcs"], r["x0"], r["Q"], r["R"], r["QN"], r["xg"])
        o = r["out"]
        Uo = o.get("U") if not r["opts"].x_from_rollout else o["U"]
        do.append(np.abs(Uo[0] - t["U"][0]).max())
        db.append(np.abs(rb["U"][0] - t["U"][0]).max())
        dof.append(np.abs(o["U_full"][0] - t["U_full"][0]).max())
        dbf.append(np.abs(rb["U_full"][0] - t["U_full"][0]).max())
    f = lambda v: f"p50 {np.median(v):.1e} p95 {np.percentile(v, 95):.1e} p99 {np.percentile(v, 99):.1e} max {np.max(v):.1e}"  # noqa: E731
    print(f"{len(solves)} solves vs tight-OSQP C3+:\n  final-QP u0:      default OSQP {f(do)}\n                    batched      {f(db)}"
          f"\n  full-solution u0: default OSQP {f(dof)}\n                    batched      {f(dbf)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["p1", "p2", "p2ref"])
    ap.add_argument("--it-first", type=int, default=150)
    ap.add_argument("--it-warm", type=int, default=60)
    ap.add_argument("--rho-mode", default="hess")
    ap.add_argument("--warm-qp", default="none")
    ap.add_argument("--it-final", type=int, default=0)
    ap.add_argument("--rho-rel", type=float, default=0.1)
    ap.add_argument("--reg", default=REG)
    ap.add_argument("--max-solves", type=int, default=2000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--backend", default="torch", help="solve_qp backend for p2: torch | triton (P1b)")
    ap.add_argument("--ruiz", type=int, default=0, help="Ruiz equilibration sweeps (0 = off)")
    ap.add_argument("--adapt-every", type=int, default=25, help="p1: rho adaptation period")
    ap.add_argument("--qp-tol", type=float, default=0.0, help="triton only: per-problem early stop tolerance (0 = fixed)")
    ap.add_argument("--grid", default="150:0.1")
    ap.add_argument("--tight", type=int, default=200, help="QPs re-solved with tight OSQP as the reference (0 = off)")
    a = ap.parse_args()
    {"p1": p1, "p2": p2, "p2ref": p2ref}[a.cmd](a)


if __name__ == "__main__":
    main()
