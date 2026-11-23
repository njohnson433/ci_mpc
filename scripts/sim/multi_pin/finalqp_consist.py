"""Final-QP consistency at the 1345 push-1 start (single pin, pusher at contact behind the head):
per contact type, does the final QP's (lam, eta) satisfy 0 <= lam _|_ eta >= 0? And does the plan's pin motion
match the exact-LCP rollout of the plan's own inputs through the same (frozen) LCS?"""
import sys, os, math, numpy as np
sys.argv = [sys.argv[0]]
R = os.path.expanduser('~/franka_ros2_ws/src/ci_mpc')
exec(open(R + '/scripts/sim/multi_pin/viol_by.py').read().split("near = sorted")[0])
from ci_mpc_planner.c3plus.c3plus import solve_lcp
for admm, rho, fs in ((3, 3.0, 1000.0), (3, 3.0, 1.0), (8, 1.73, 1000.0), (8, 1.73, 1.0)):
    c, g = make(0, "nearest", 12, admm, rho); c.c3.o.final_scaling = fs
    x = np.zeros(NX); x[IQ] = quat_yaw(pin[2]); x[IPO] = [pin[0], pin[1], g.h]
    back = max(((q - pin[:2]) @ (-d)) for P_ in DC.pin_polys(pin)[:1] for q in P_)
    x[IPE] = [pin[0] - d[0] * (back + 0.0029 + 0.0005), pin[1] - d[1] * (back + 0.0029 + 0.0005), 0.008]
    xg = c._goal_state(x); Q, Rm = c._costs(x, xg); L = c.fac.build(x)
    p = c.c3.solve(L, x, Q, Rm, Q, xg)
    kinds = [ct[4] for ct in c.fac.contacts(x) for _ in range(4)]
    Lam, Eta, U, X = p["Lam"], p["Eta"], p["U"], p["X"]
    print(f"ADMM {admm}, final x{fs:g}: last-round viol {p['viol'][-1]:.2f}")
    for kd in dict.fromkeys(kinds):
        idx = [i for i, k in enumerate(kinds) if k == kd]
        l, e = Lam[:, idx], Eta[:, idx]
        print(f"   {kd:6s}: max lam*eta {np.abs(l*e).max():.2e}  min lam {l.min():+.3f} N  min eta (scaled) {e.min():+.3g}  "
              f"sum |lam| {np.abs(l).sum():.3f}")
    # exact rollout of the plan's inputs through the same frozen LCS
    xr = x.copy(); A, B, D, dd, E_, F_, H_, cc = (getattr(L, k) for k in ("A", "B", "D", "d", "E", "F", "H", "c"))
    for k in range(len(U)):
        lam = solve_lcp(F_, E_ @ xr + H_ @ U[k] + cc); xr = A @ xr + B @ U[k] + D @ lam + dd
    mv = lambda X_: 1e3 * (X_[IPO][:2] - x[IPO][:2]) @ d
    print(f"   pin travel toward goal over horizon: plan (final QP) {mv(X[len(U)]):+.2f} mm | exact LCP, same inputs {mv(xr):+.2f} mm")
