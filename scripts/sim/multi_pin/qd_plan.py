"""C3+ (unchanged ADMM) on the QUASI-DYNAMIC LCS (src-f1, 2026-11-21), 1345 push-1 start, single pin / + neighbour.
Per setting: planned pin progress along the push direction and neighbour motion (plan X), the plan's commanded pusher
displacement, and the TRUE outcome of the plan's inputs = exact LCP rollout with the model re-linearized every step.
Converged and honest = plan progress ~ rollout progress, neighbour ~ 0 in both."""
import sys, os
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'scale_pair_test.py')).read().split('def scalings')[0])


def qd_problem(multi, k=1000.0, eps=1.0):
    c, x, xg, Q, Rm, L = problem(multi)
    c.fac.pp.quasi_dynamic, c.fac.pp.qd_k_ee, c.fac.pp.qd_eps = True, k, eps
    return c, x, xg, Q, Rm, c.fac.build(x)


def true_rollout(fac, x, U):
    x = x.copy(); x0 = x.copy()
    for u in U:
        L = fac.build(x)
        lam = solve_lcp(L.F, L.E @ x + L.H @ u + L.c)
        x = L.A @ x + L.B @ u + L.D @ lam + L.d; x[IQ] /= np.linalg.norm(x[IQ])
    nb = 1e3 * np.linalg.norm(x[NX + 4:NX + 6] - x0[NX + 4:NX + 6]) if len(x) > NX else 0.0
    return 1e3 * (x[IPO][:2] - x0[IPO][:2]) @ d, nb


if __name__ == "__main__":
    print("goal distance along d: %.1f mm" % (1e3 * (tgt[:2] - pin[:2]) @ d))
    for multi in (0, 1):
        c, x, xg, Q, Rm, L = qd_problem(multi)
        o = c.c3.o
        o.u_xy_max, o.u_z_max = 0.14 * L.dt, 0.003
        print(f"\n=== {'pin + neighbour' if multi else 'single pin'} (quasi-dynamic, K 1000, eps 1); R(force) diag {np.round(np.diag(Rm), 4)}")
        for rs in (1e2, 1e4, 1e6):
            for admm in (8, 16, 32):
                o.admm_iter = admm
                plan = c.c3.solve(L, x, Q, Rm * rs, Q, xg)
                X, U = np.asarray(plan["X"]), np.asarray(plan["U"])
                pp_ = 1e3 * (X[-1][IPO][:2] - x[IPO][:2]) @ d
                nbp = 1e3 * np.linalg.norm(X[-1][NX + 4:NX + 6] - x[NX + 4:NX + 6]) if multi else 0.0
                pr, nbr = true_rollout(c.fac, x, U)
                print(f"  R x{rs:.0e} admm {admm:2d} | plan: pin {pp_:+6.1f} mm, nb {nbp:4.1f} | pusher cmd {1e3*U[:,:2].sum(0)@d:+6.1f} mm "
                      f"(max {1e3*np.abs(U[:,:2]).max():.1f}/step) | TRUE rollout: pin {pr:+6.1f} mm, nb {nbr:4.1f} | viol {plan['viol'][-1]:.2e} "
                      f"| qp {'ok' if plan['ok'] else 'FAIL'} | {plan['time']*1e3:.0f} ms", flush=True)
