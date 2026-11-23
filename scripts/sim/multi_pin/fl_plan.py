"""Acceptance criterion 2 of docs/research/planar_multi_pin_c3plus.md (2026-11-23): C3+ (unchanged ADMM, cold start)
on the 11-19 two-pin case (1345 push-1 start, neighbour 16 mm), models:
  qd        quasi_dynamic, ground = contact cones (the 11-21 baseline: phantom neighbour 11-21 mm)
  fl        quasi_dynamic + ground_model fixed_load
  fl+line   fl + oo_points 2 (line contact between pins)
Per setting: ADMM violation (last round), QP status, planned pin progress along the push direction / neighbour motion
(plan X), the TRUE outcome of the plan's inputs (exact LCP rollout, model re-linearized every step), solve time.
Pass (multi): viol <= ~2, QP ok at 16 / 32, |plan - true| pin progress <= 3 mm, planned neighbour motion < 1 mm.
Run: python3 scripts/sim/multi_pin/fl_plan.py   (single process)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
exec(open('scale_pair_test.py').read().split('def scalings')[0])
from ci_mpc_planner.c3plus.lcs import body_slices  # noqa: E402

MODELS = {"qd": dict(ground_model="contact", oo_points=1), "fl": dict(ground_model="fixed_load", oo_points=1),
          "fl+line": dict(ground_model="fixed_load", oo_points=2),
          "ls": dict(ground_model="limit_surface", oo_points=1), "ls+line": dict(ground_model="limit_surface", oo_points=2),
          "ls+nn": dict(ground_model="limit_surface", oo_points=1, c3_lam_nonneg=True),
          "ls+line+nn": dict(ground_model="limit_surface", oo_points=2, c3_lam_nonneg=True),
          "ls+fa": dict(ground_model="limit_surface", oo_points=1, c3_final_idx="all"),
          "ls+line+fa": dict(ground_model="limit_surface", oo_points=2, c3_final_idx="all")}
MODELS["ls+ro"] = dict(ground_model="limit_surface", oo_points=1, c3_x_from_rollout=True)
MODELS["ls+line+ro"] = dict(ground_model="limit_surface", oo_points=2, c3_x_from_rollout=True)
for _k in (1.0, 10.0, 100.0, 1000.0):
    MODELS[f"ls+F{_k:g}"] = dict(ground_model="limit_surface", oo_points=1, c3_u_lam_mode="F", c3_u_lam_kappa=_k)
    MODELS[f"ls+line+F{_k:g}"] = dict(ground_model="limit_surface", oo_points=2, c3_u_lam_mode="F", c3_u_lam_kappa=_k)


def model_problem(multi, model, k=1000.0, eps=1.0):
    c, x, xg, Q, Rm, L = problem(multi)
    pp = c.fac.pp
    pp.quasi_dynamic, pp.qd_k_ee, pp.qd_eps = True, k, eps
    for kk, v in MODELS[model].items():
        if kk == "c3_final_idx" and v == "all":       # final-QP mode pinning on every contact index
            continue
        if kk.startswith("c3_"):
            setattr(c.c3.o, kk[3:], v)
        else:
            setattr(pp, kk, v)
    L = c.fac.build(x)
    if MODELS[model].get("c3_final_idx") == "all":
        c.c3.o.final_idx = tuple(range(L.D.shape[1]))
    return c, x, xg, Q, Rm, L


def true_rollout(fac, x, U):
    x = x.copy()
    x0 = x.copy()
    nb = len(fac.geoms())
    for u in U:
        L = fac.build(x)
        lam = solve_lcp(L.F, L.E @ x + L.H @ u + L.c)
        x = L.A @ x + L.B @ u + L.D @ lam + L.d
        for b in range(nb):
            sq = body_slices(b)[0]
            x[sq] /= np.linalg.norm(x[sq])
    nbm = 1e3 * np.linalg.norm(x[NX + 4:NX + 6] - x0[NX + 4:NX + 6]) if len(x) > NX else 0.0
    return 1e3 * (x[IPO][:2] - x0[IPO][:2]) @ d, nbm


def run(multi, model, admm, rho=1.73):
    c, x, xg, Q, Rm, L = model_problem(multi, model)
    o = c.c3.o
    o.u_xy_max, o.u_z_max = 0.14 * L.dt, 0.003
    o.admm_iter, o.rho_scale = admm, rho
    plan = c.c3.solve(L, x, Q, Rm, Q, xg)
    X, U = np.asarray(plan["X"]), np.asarray(plan["U"])
    pp_ = 1e3 * (X[-1][IPO][:2] - x[IPO][:2]) @ d
    nbp = 1e3 * np.linalg.norm(X[-1][NX + 4:NX + 6] - x[NX + 4:NX + 6]) if multi else 0.0
    nbp_max = max(1e3 * np.linalg.norm(Xk[NX + 4:NX + 6] - x[NX + 4:NX + 6]) for Xk in X) if multi else 0.0
    pr, nbr = true_rollout(c.fac, x, U)
    gm0 = c.fac.pp.ground_model                      # Coulomb physics (fixed_load exact LCP, criterion 1) as the truth
    c.fac.pp.ground_model = "fixed_load"
    prc, nbrc = true_rollout(c.fac, x, U)
    c.fac.pp.ground_model = gm0
    qpbad = sum(1 for s_, _ in c.c3.qp_status if s_ not in (1, 2))
    return dict(viol=plan["viol"][-1] if plan["viol"] else 0.0, ok=plan["ok"], qpbad=qpbad, nq=len(c.c3.qp_status),
                plan=pp_, nb=nbp, nb_max=nbp_max, true=pr, nb_true=nbr, true_c=prc, nb_true_c=nbrc, cmd=1e3 * U[:, :2].sum(0) @ d,
                ms=plan["time"] * 1e3, nl=L.D.shape[1], nx=L.A.shape[0])


if __name__ == "__main__":
    print("goal distance along d: %.1f mm; N %d" % (1e3 * (tgt[:2] - pin[:2]) @ d, 12))
    models = sys.argv[1].split(",") if len(sys.argv) > 1 else list(MODELS)
    for model in models:
        for multi in (0, 1):
            for admm in (3, 8, 16, 32):
                r = run(multi, model, admm)
                print(f"{model:8s} {'pin+nb' if multi else 'single'} admm {admm:2d} | viol {r['viol']:7.2f} | qp bad {r['qpbad']}/{r['nq']}"
                      f" | plan pin {r['plan']:+6.1f} mm, nb {r['nb']:5.2f} (max {r['nb_max']:5.2f}) | TRUE pin {r['true']:+6.1f}, nb "
                      f"{r['nb_true']:5.2f} | |plan-true| {abs(r['plan'] - r['true']):4.1f} | COULOMB pin {r['true_c']:+6.1f}, nb {r['nb_true_c']:5.2f} | pusher cmd {r['cmd']:+6.1f} mm | "
                      f"{r['ms']:5.0f} ms (nx {r['nx']}, n_lam {r['nl']})", flush=True)
