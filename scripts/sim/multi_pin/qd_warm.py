"""Is C3+'s 'no push' a local minimum of ADMM? Warm-start delta (lam, eta per knot) from the exact rollout of a
constant 3 cm/s push vs the default cold start; quasi-dynamic and dynamic model; single pin and pin + neighbour."""
exec(open('qd_plan.py').read().split('if __name__')[0])
names = None


def seed(c, L, x, U, Lfrozen):
    """delta warm start in the solver's scaled units, from the exact frozen-LCS rollout of U."""
    s = np.linalg.norm(Lfrozen.A) / np.linalg.norm(Lfrozen.D)
    xr = x.copy(); dl = []
    for u in U:
        q = Lfrozen.E @ xr + Lfrozen.H @ u + Lfrozen.c
        lam = solve_lcp(Lfrozen.F, q); eta = q + Lfrozen.F @ lam
        dl.append(np.stack([lam / s, eta / s]))
        xr = Lfrozen.A @ xr + Lfrozen.B @ u + Lfrozen.D @ lam + Lfrozen.d
    delta = np.stack(dl).reshape(-1)
    return (delta, np.zeros_like(delta))


def true_cost(c, x, xg, Q, Rm, U):
    xr = x.copy(); J = 0.0; x0 = x.copy()
    for k, u in enumerate(U):
        J += (xr - xg) @ Q @ (xr - xg) + u @ Rm @ u
        Lk = c.fac.build(xr); lam = solve_lcp(Lk.F, Lk.E @ xr + Lk.H @ u + Lk.c)
        xr = Lk.A @ xr + Lk.B @ u + Lk.D @ lam + Lk.d; xr[IQ] /= np.linalg.norm(xr[IQ])
    J += (xr - xg) @ Q @ (xr - xg)
    nb = 1e3 * np.linalg.norm(xr[NX + 4:NX + 6] - x0[NX + 4:NX + 6]) if len(xr) > NX else 0.0
    return J, 1e3 * (xr[IPO][:2] - x0[IPO][:2]) @ d, nb


for qd in (True, False):
    for multi in (0, 1):
        if qd:
            c, x, xg, Q, Rm, L = qd_problem(multi); c.c3.o.u_xy_max, c.c3.o.u_z_max = 0.14 * L.dt, 0.003
            Useed = np.tile(np.r_[0.03 * L.dt * d, 0.0], (c.c3.o.N, 1))
        else:
            c, x, xg, Q, Rm, L = problem(multi)
            uz = 0.559
            Useed = np.tile(np.r_[0.11 * d, uz], (c.c3.o.N, 1))      # just above breakaway (dynamic model)
        Js, ps, nbs = true_cost(c, x, xg, Q, Rm, Useed)
        print(f"\n=== {'quasi-dynamic' if qd else 'dynamic (C3 default)'} | {'pin + neighbour' if multi else 'single pin'} | seed push itself: "
              f"TRUE cost {Js:.0f}, pin {ps:+.1f} mm, nb {nbs:.1f}")
        for admm in (8, 32):
            c.c3.o.admm_iter = admm
            for wname, warm in (("cold", None), ("push-seeded", seed(c, L, x, Useed, L))):
                plan = c.c3.solve(L, x, Q, Rm, Q, xg, warm=warm)
                U = np.asarray(plan["U"]); X = np.asarray(plan["X"])
                J, p, nb = true_cost(c, x, xg, Q, Rm, U)
                pp_ = 1e3 * (X[-1][IPO][:2] - x[IPO][:2]) @ d
                print(f"  admm {admm:2d} {wname:11s} | plan pin {pp_:+6.1f} mm | TRUE: cost {J:7.0f}, pin {p:+6.1f} mm, nb {nb:4.1f} | viol "
                      f"{plan['viol'][-1]:.1e} | qp {'ok' if plan['ok'] else 'FAIL'}", flush=True)
