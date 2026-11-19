"""Export the C3 problem at the 1345 push start (single pin / + neighbour) for DAIRLab's pyc3: LCS (unscaled), x0,
Q / R per knot, QN, xd per knot, our weights; plus OUR solver's result on it for the comparison."""
import sys, os, json, math, numpy as np
exec(open('dair_test.py').read().split('SC = dict')[0])
out = {}
for name, multi in (("single", 0), ("multi", 1)):
    c, g = make(multi, "all", 12, 8, 1.73)
    x = np.zeros(NX); x[IQ] = quat_yaw(pin[2]); x[IPO] = [pin[0], pin[1], g.h]
    back = max(((q - pin[:2]) @ (-d)) for P_ in DC.pin_polys(pin)[:1] for q in P_)
    x[IPE] = [pin[0] - d[0] * (back + 0.0029 + 0.0005), pin[1] - d[1] * (back + 0.0029 + 0.0005), 0.008]
    if multi:
        xs = np.zeros(NX + 13); xs[:NX] = x; xs[NX:NX + 4] = quat_yaw(near[2]); xs[NX + 4:NX + 7] = [near[0], near[1], g.h]
        c.set_extras([g]); x = xs
    xg = c._goal_state(x); Q, Rm = c._costs(x, xg)
    L = c.fac.build(x)
    o = c.c3.o
    plan = c.c3.solve(L, x, Q, Rm, Q, xg)
    np.savez(f"case_{name}.npz", A=L.A, B=L.B, D=L.D, d=L.d, E=L.E, F=L.F, H=L.H, c=L.c, dt=L.dt, x0=x, Q=Q, R=Rm, xg=xg,
             N=o.N, admm=o.admm_iter, rho=o.rho_scale, g_lam=o.g_lam, g_eta=o.g_eta, u_lam=o.u_lam, u_eta=o.u_eta,
             final_scaling=o.final_scaling, final_idx=np.array(o.final_idx), u_xy=o.u_xy_max, u_z=o.u_z_max,
             v_ee=o.ee_v_max, ws_lo=o.ws_lo, ws_hi=o.ws_hi,
             ours_X=np.asarray(plan["X"]), ours_U=np.asarray(plan["U"]), ours_Lam=np.asarray(plan["Lam"]),
             ours_viol=np.asarray(plan["viol"]))
    print(name, "nx", L.A.shape[0], "nl", L.D.shape[1], "our viol", [round(v, 1) for v in plan["viol"]])
