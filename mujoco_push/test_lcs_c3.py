"""Checks for the LCS and C3+ (run: ~/venvs/mjc3/bin/python test_lcs_c3.py).

1. Free flight: LCS step = nonlinear semi-implicit step (quaternion kinematics) to first order.
2. Resting box: the LCS rollout (LCP per step) keeps the box on the table (no sinking, no drift).
3. Pushing: a force on the pusher in contact moves the box when it exceeds mu m g, sticks below.
4. C3+: from a pusher 3 cm behind the box, the plan pushes the box toward a goal 5 cm ahead.
"""
import numpy as np

from c3plus import C3Options, C3Plus, solve_lcp
from lcs import IPE, IPO, IQ, IVE, IVO, IW, LCSFactory, ObjectGeometry, PlannerParams, quat_mul, quat_yaw
from scene import make_object


def x_rest(obj, ee=(0.40, 0.0, 0.0215), xy=(0.5, 0.0), yaw=0.0):
    x = np.zeros(19)
    x[IPE] = ee
    x[IQ] = quat_yaw(yaw)
    x[IPO] = [xy[0], xy[1], obj.half_height]
    return x


def rollout(fac, x, u, steps):
    for _ in range(steps):
        L = fac.build(x)
        lam = solve_lcp(L.F, L.E @ x + L.H @ u + L.c)
        x = L.A @ x + L.B @ u + L.D @ lam + L.d
        x[IQ] /= np.linalg.norm(x[IQ])
    return x


def main():
    obj = make_object("box")
    geom = ObjectGeometry(obj)
    pp = PlannerParams(m_obj=obj.mass)
    fac = LCSFactory(geom, pp)
    ok = True

    # 1. free flight (object high above the table, pusher far): compare to the nonlinear step
    x = x_rest(obj, ee=(0.2, 0.3, 0.3))
    x[IPO][2] = 0.5
    x[IW] = [0.3, -0.2, 0.5]
    x[IVO] = [0.1, 0.0, 0.0]
    L = fac.build(x)
    u = np.array([0.5, 0, 0.6])
    xn = L.A @ x + L.B @ u + L.d
    dt = pp.dt
    ve = x[IVE] + dt * (u / pp.m_ee + np.array([0, 0, -9.81]))
    q = x[IQ] + dt / 2 * quat_mul(np.r_[0, x[IW]], x[IQ])
    err = max(np.abs(xn[IVE] - ve).max(), np.abs(xn[IPE] - (x[IPE] + dt * ve)).max(), np.abs(xn[IQ] - q).max())
    print(f"[1] free-flight LCS vs nonlinear step: max err {err:.2e}")
    ok &= err < 1e-9

    # 2. resting box
    x = x_rest(obj)
    x2 = rollout(fac, x, np.array([0, 0, pp.m_ee * 9.81]), 20)
    dz, dxy = x2[IPO][2] - x[IPO][2], np.linalg.norm(x2[IPO][:2] - x[IPO][:2])
    print(f"[2] resting box after 1.5 s: dz {dz * 1e3:+.3f} mm, dxy {dxy * 1e3:.3f} mm")
    ok &= abs(dz) < 1e-3 and dxy < 1e-3

    # 3. pusher touching the box's -x face, constant force along +x
    for f, expect_move in ((0.5 * 0.35 * obj.mass * 9.81, False), (3.0, True)):
        x = x_rest(obj, ee=(0.5 - 0.05 - pp.ee_radius, 0.0, 0.0215))
        x2 = rollout(fac, x, np.array([f, 0, pp.m_ee * 9.81]), 8)
        moved = x2[IPO][0] - x[IPO][0]
        print(f"[3] push {f:.2f} N (mu m g {0.35 * obj.mass * 9.81:.2f} N): box dx {moved * 1e3:+.2f} mm, "
              f"yaw {np.degrees(2 * np.arctan2(x2[6], x2[3])):+.2f} deg")
        ok &= (moved > 5e-3) if expect_move else (abs(moved) < 1e-3)

    # 4. C3+
    x = x_rest(obj, ee=(0.5 - 0.05 - 0.03 - pp.ee_radius, 0.0, 0.0215))
    xg = x.copy()
    xg[IPO][0] += 0.05
    xg[IPE] = [0.5, 0, 0.0215]
    Q = np.diag(np.r_[[0.8] * 3, [8] * 4, [12000, 12000, 9600], [1200, 1200, 800], [4] * 6])
    R = np.diag([0.1, 0.1, 10])
    c3 = C3Plus(C3Options(N=7))
    L = fac.build(x)
    plan = c3.solve(L, x, Q, R, Q, xg)
    print(f"[4] C3+: ok {plan['ok']}, {plan['time'] * 1e3:.1f} ms, box x plan {plan['X'][-1][7] - x[7]:+.4f} m, "
          f"ee x plan {plan['X'][-1][0] - x[0]:+.4f} m, u0 {np.round(plan['U'][0], 2)}, viol {np.round(plan['viol'], 3)}")
    # the plan must advance the pusher and the box together toward the goal (no "box moves alone" plan)
    ok &= plan["ok"] and plan["X"][-1][0] - x[0] > 0.01 and plan["X"][-1][7] - x[7] > 0.01
    print("ALL OK" if ok else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
