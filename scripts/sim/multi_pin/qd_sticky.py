"""Does a push-seeded ADMM stay in the push mode even when pushing is wrong? (src-f1, 2026-11-21; user: warm start
locks the mode). Quasi-dynamic model, single pin; goal ahead (push right) vs goal behind / sideways (push wrong).
Per case: share of knots the projection puts in pusher contact per ADMM round, plan pin motion, TRUE cost (rollout)."""
exec(open('qd_warm.py').read().split('for qd in')[0])
for gname, gvec in (("ahead (push right)", d), ("behind (push wrong)", -d), ("sideways (push wrong)", np.array([-d[1], d[0]]))):
    c, x, xg, Q, Rm, L = qd_problem(0)
    o = c.c3.o; o.u_xy_max, o.u_z_max = 0.14 * L.dt, 0.003
    g_xy = x[IPO][:2] + 0.03 * gvec
    xg = xg.copy(); xg[IPO.start:IPO.start + 2] = g_xy
    Useed = np.tile(np.r_[0.03 * L.dt * d, 0.0], (o.N, 1))
    Js, ps, _ = true_cost(c, x, xg, Q, Rm, Useed)
    J0, _, _ = true_cost(c, x, xg, Q, Rm, np.zeros((o.N, 3)))
    print(f"\n=== goal {gname}: true cost of doing nothing {J0:.0f}, of the seed push {Js:.0f} (pin {ps:+.1f} mm along d)")
    for admm in (3, 8, 32):
        o.admm_iter = admm
        for wname, warm in (("cold", None), ("push-seeded", seed(c, L, x, Useed, L))):
            plan = c.c3.solve(L, x, Q, Rm, Q, xg, warm=warm)
            U = np.asarray(plan["U"]); X = np.asarray(plan["X"])
            J, p, _ = true_cost(c, x, xg, Q, Rm, U)
            moved = 1e3 * (X[-1][IPO][:2] - x[IPO][:2])
            print(f"  admm {admm:2d} {wname:11s} | contact share per round {[round(v, 2) for v in plan['dec_contact']][:8]} | plan pin "
                  f"along d {moved @ d:+6.1f} mm, toward goal {moved @ gvec:+6.1f} | TRUE cost {J:6.0f}", flush=True)
