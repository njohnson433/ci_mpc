"""Step 1 (final form): the multi-object LCS as C3 uses it in its rollouts: fine model (dt 0.075 / 4), pusher tracks a
set-point moving at 5 cm/s with the rollout gains (kp 100 / kd 0.5, Lemke each fine step). Pin A pushed along +x
from its shank end; pin B in front of A's head, in line or across, at several gaps."""
import sys, os, math, numpy as np
sys.path.insert(0, os.path.expanduser('~/franka_ros2_ws/src/ci_mpc/ci_mpc_planner'))
from ci_mpc_planner.c3plus.lcs import LCSFactory, ObjectGeometry, PlannerParams, NX, IPE, IPO, IQ, IVE, quat_yaw, body_slices
from ci_mpc_planner.c3plus.objects import make_object
from ci_mpc_planner.c3plus.c3plus import solve_lcp
pp0 = PlannerParams(m_obj=0.0226, inertia=None, mu_ee=0.2, mu_ground=0.46, ee_radius=0.0029)
pp = PlannerParams(**{**pp0.__dict__, "dt": pp0.dt / 4})
g = ObjectGeometry(make_object("pin", 0.0226), pp.n_ground); h = g.h
KP, KD, V, T = np.array([100.0, 100.0, 50.0]), np.array([0.5, 0.5, 0.5]), 0.05, 1.0
def run(gap, yawB=None):
    fac = LCSFactory(g, pp); fac.extras = [g] if yawB is not None else []
    x = np.zeros(NX + (13 if yawB is not None else 0))
    x[IQ] = quat_yaw(0.0); x[IPO] = [0.5, 0.0, h]
    x[IPE] = [0.5 - 0.023 - pp.ee_radius - 0.0005, 0.0, 0.006]
    if yawB is not None:
        sq, sp, _, _ = body_slices(1); x[sq] = quat_yaw(yawB)
        x[sp] = [0.5 + 0.016 + gap + 0.023, 0.0, h] if yawB == 0.0 else [0.5 + 0.016 + gap + 0.005, 0.0035, h]
    x0 = x.copy(); oo = 0.0; n = int(T / pp.dt)
    for k in range(n):
        L = fac.build(x)
        spt = x0[IPE] + np.array([V * pp.dt * (k + 1), 0, 0])
        u = KP * (spt - x[IPE]) + KD * (np.array([V, 0, 0]) - x[IVE]) + np.array([0, 0, pp.m_ee * 9.81])  # gravity comp.
        lam = solve_lcp(L.F, L.E @ x + L.H @ u + L.c)
        if lam is None:
            return "LCP fail"
        i0 = 0
        for c in fac.contacts(x):
            if c[4] == 'oo':
                oo = max(oo, float(lam[i0:i0 + 4].sum()) / pp.dt)
            i0 += 4
        x = L.A @ x + L.B @ u + L.D @ lam + L.d
    r = f"pusher {1e3*(x[0]-x0[0]):5.1f} mm, A {1e3*np.linalg.norm(x[IPO][:2]-x0[IPO][:2]):5.1f} mm"
    if yawB is not None:
        _, sp, _, _ = body_slices(1)
        r += f", B {1e3*np.linalg.norm(x[sp][:2]-x0[sp][:2]):5.1f} mm, max A-B force {oo:.2f} N"
    return r
print("set-point 50 mm in 1 s")
print("no neighbour          :", run(0.016))
for yb, name in ((0.0, "in line"), (math.pi / 2, "across ")):
    for gap in (0.030, 0.016, 0.005, 0.0):
        print(f"B {name} gap {gap*1e3:4.1f} mm:", run(gap, yb))
