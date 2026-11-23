"""Acceptance criterion 1 of docs/research/planar_multi_pin_c3plus.md (2026-11-23): physics of the planar fixed-load
quasi-static model (PlannerParams.ground_model = "fixed_load", quasi_dynamic = True).

Re-linearized exact LCP rollouts (model rebuilt every step, as qd_physics.py), pusher commanded at constant speed.
Pins: 22.6 g steel, mu_ground 0.46 -> mu m g = 0.102 N. Checks:
  a) no motion before contact (start gap 10 mm)
  b) tip force while pushing ~ mu m g (+-20 %), centred push on the long side
  c) off-centre push rotates the pin
  d) chain: A pushed into B (gap 5 mm): B moves only after A touches it, tip force ~ 2 mu m g after contact
  e) untouched neighbour (beside the path) never moves
Run: python3 scripts/sim/multi_pin/fl_physics.py [fixed_load | limit_surface]
"""
import os
import sys

import numpy as np

R_ = os.path.expanduser('~/franka_ros2_ws/src/ci_mpc')
sys.path.insert(0, R_ + '/ci_mpc_planner')
from ci_mpc_planner.c3plus.c3plus import solve_lcp  # noqa: E402
from ci_mpc_planner.c3plus.lcs import (G, IPE, IPO, IQ, NX, LCSFactory, ObjectGeometry, PlannerParams,  # noqa: E402
                                       body_slices, quat_yaw, yaw_of)
from ci_mpc_planner.c3plus.objects import make_object  # noqa: E402

M_PIN = 0.0226


GM = sys.argv[1] if len(sys.argv) > 1 and __name__ == "__main__" else "fixed_load"


def factory(n_extra, ground_model=None, k=1000.0, eps=1.0, oo_points=2):
    ground_model = ground_model or GM
    pp = PlannerParams(m_obj=M_PIN, inertia=None, mu_ee=0.2, mu_ground=0.46, ee_radius=0.0029,
                       quasi_dynamic=True, qd_k_ee=k, qd_eps=eps, ground_model=ground_model, oo_points=oo_points)
    pp.n_obstacle = 0
    pp.ee_contacts = "all"
    g = ObjectGeometry(make_object("pin", M_PIN), pp.n_ground)
    f = LCSFactory(g, pp)
    f.extras = [ObjectGeometry(make_object("pin", M_PIN), pp.n_ground) for _ in range(n_extra)]
    return f, g


def state(g, pins, tip):
    """pins: [(x, y, yaw)], first = primary; tip (x, y, z)."""
    x = np.zeros(NX + 13 * (len(pins) - 1))
    x[IPE] = tip
    for b, (px, py, yw) in enumerate(pins):
        sq, sp_, _, _ = body_slices(b)
        x[sq] = quat_yaw(yw)
        x[sp_] = [px, py, g.h]
    return x


def rollout(f, x, v_cmd, steps):
    """returns per step: tip xy, body (x, y, yaw) list, normal force on each ee pair, max |z / roll / pitch| drift."""
    out = []
    x = x.copy()
    nb = len(f.geoms())
    for _ in range(steps):
        L = f.build(x)
        u = np.asarray(v_cmd, float) * L.dt
        lam = solve_lcp(L.F, L.E @ x + L.H @ u + L.c)
        eta = L.E @ x + L.F @ lam + L.H @ u + L.c
        sc = 1.0 + np.abs(lam).max()
        if eta.min() < -1e-6 * sc or np.abs(lam * eta).max() > 1e-6 * sc * sc:
            print(f"   warn: LCP residual eta_min {eta.min():.1e}, comp {np.abs(lam * eta).max():.1e}")
        x = L.A @ x + L.B @ u + L.D @ lam + L.d
        for b in range(nb):
            sq = body_slices(b)[0]
            x[sq] /= np.linalg.norm(x[sq])
        fee = [float(lam[4 * i:4 * i + 4].sum()) for i, kd in enumerate(L.kinds) if kd == "ee"]
        bodies = [(x[body_slices(b)[1]][0], x[body_slices(b)[1]][1], yaw_of(x[body_slices(b)[0]])) for b in range(nb)]
        tilt = max(max(abs(x[body_slices(b)[1]][2] - f.geom.h), abs(x[body_slices(b)[0]][1]), abs(x[body_slices(b)[0]][2]))
                   for b in range(nb))
        out.append(dict(tip=x[IPE].copy(), bodies=bodies, fee=fee, tilt=tilt))
    return out


def main():
    mumg = 0.46 * M_PIN * G
    res = {}
    print(f"mu m g = {mumg:.4f} N; dt 0.075 s; pusher 3 cm/s along +y into the pin's long side unless noted")
    f, g = factory(0)
    cx = g.com[0]
    side = 0.005 + 0.0029                                 # pin half width + tip radius

    # a + b: centred push from a 10 mm gap
    x = state(g, [(0.4 - cx, 0.0, 0.0)], (0.4, -side - 0.010, 0.005))
    o = rollout(f, x, (0, 0.03, 0), 24)
    py = np.array([s["bodies"][0][1] for s in o])
    ty = np.array([s["tip"][1] for s in o])
    first = int(np.argmax(np.abs(py) > 1e-6))
    gap_at_first = -(ty[first - 1] + side) if first > 0 else np.nan
    pre_motion = float(np.abs(py[:max(first, 1) - 1]).max()) if first > 1 else 0.0
    push_f = np.array([s["fee"][0] for s in o[first + 2:]])
    res["a_no_motion_before_contact"] = pre_motion < 1e-6 and first > 0
    res["b_tip_force"] = abs(push_f.mean() / mumg - 1) <= 0.2
    print(f"a) pin starts moving at step {first} (tip gap one step before: {1e3 * gap_at_first:.2f} mm); max pin motion "
          f"before: {1e3 * pre_motion:.4f} mm -> {'PASS' if res['a_no_motion_before_contact'] else 'FAIL'}")
    print(f"b) tip normal force while pushing: mean {push_f.mean():.4f} N = {push_f.mean() / mumg:.2f} mu m g "
          f"(min {push_f.min():.4f}, max {push_f.max():.4f}); pin {1e3 * py[-1]:.1f} mm vs tip {1e3 * (ty[-1] - ty[0]):.1f} mm, "
          f"yaw {np.degrees(o[-1]['bodies'][0][2]):+.2f} deg, tilt/z drift {max(s['tilt'] for s in o):.1e} -> "
          f"{'PASS' if res['b_tip_force'] else 'FAIL'}")

    # c: off-centre push (12 mm toward the head end of the COM)
    x = state(g, [(0.4 - cx, 0.0, 0.0)], (0.412, -side - 0.0005, 0.005))
    o = rollout(f, x, (0, 0.03, 0), 12)
    yw = np.degrees(o[-1]["bodies"][0][2])
    res["c_off_centre_rotates"] = abs(yw) > 5.0
    print(f"c) off-centre (+12 mm) push, 0.9 s: pin dy {1e3 * o[-1]['bodies'][0][1]:.1f} mm, yaw {yw:+.1f} deg, tip force "
          f"{np.mean([s['fee'][0] for s in o[2:]]):.4f} N -> {'PASS' if res['c_off_centre_rotates'] else 'FAIL'}")

    # d: chain, A pushed into B (B 5 mm beyond A along +y, parallel)
    f2, _ = factory(1)
    gapAB = 0.010
    x = state(g, [(0.4 - cx, 0.0, 0.0), (0.4 - cx, 0.010 + gapAB, 0.0)], (0.4, -side - 0.0005, 0.005))
    o = rollout(f2, x, (0, 0.03, 0), 24)
    ay = np.array([s["bodies"][0][1] for s in o])
    by = np.array([s["bodies"][1][1] - (0.010 + gapAB) for s in o])
    fA = np.array([s["fee"][0] for s in o])
    kB = int(np.argmax(np.abs(by) > 1e-6))
    pre_B = float(np.abs(by[:kB]).max()) if kB > 0 else np.inf
    a_at_kB = ay[kB - 1] if kB > 0 else np.nan
    fchain = fA[kB + 2:]
    fpre = fA[1:kB] if kB > 1 else fA[:1]
    res["d_chain_after_contact"] = kB > 0 and pre_B < 1e-6 and a_at_kB >= gapAB - 0.03 * 0.075 - 1e-6
    res["d_chain_force"] = abs(fchain.mean() / (2 * mumg) - 1) <= 0.2
    print(f"d) chain: B starts at step {kB}, A had moved {1e3 * a_at_kB:.2f} mm (gap {1e3 * gapAB:.1f}); B before that "
          f"{1e3 * pre_B:.4f} mm; tip force before contact {fpre.mean():.4f} N ({fpre.mean() / mumg:.2f} mu m g), "
          f"after {fchain.mean():.4f} N ({fchain.mean() / mumg:.2f} mu m g); A {1e3 * ay[-1]:.1f} mm, B {1e3 * by[-1]:.1f} mm -> "
          f"{'PASS' if res['d_chain_after_contact'] and res['d_chain_force'] else 'FAIL'}")

    # e: untouched neighbour beside the path (16 mm sideways in x, parallel), push 0.9 s
    x = state(g, [(0.4 - cx, 0.0, 0.0), (0.4 - cx + 0.039 + 0.016, 0.0, 0.0)], (0.4, -side - 0.0005, 0.005))
    o = rollout(f2, x, (0, 0.03, 0), 24)
    x0n = np.array(o[0]["bodies"][1][:2])
    nmov = max(np.linalg.norm(np.array(s["bodies"][1][:2]) - np.array([0.4 - cx + 0.055, 0.0])) for s in o)
    res["e_untouched_still"] = nmov < 1e-6
    print(f"e) untouched neighbour 16 mm beside: max motion {1e3 * nmov:.5f} mm (pushed pin {1e3 * o[-1]['bodies'][0][1]:.1f} mm)"
          f" -> {'PASS' if res['e_untouched_still'] else 'FAIL'}  [{x0n}]")

    # sensitivity: K, eps
    for k in (300.0, 3000.0):
        for eps in (0.1, 1.0, 10.0):
            fk, _ = factory(0, k=k, eps=eps)
            x = state(g, [(0.4 - cx, 0.0, 0.0)], (0.4, -side - 0.0005, 0.005))
            o = rollout(fk, x, (0, 0.03, 0), 12)
            print(f"   K {k:.0f} eps {eps:g}: pin {1e3 * o[-1]['bodies'][0][1]:.2f} mm, tip force "
                  f"{np.mean([s['fee'][0] for s in o[2:]]) / mumg:.2f} mu m g")
    print("ALL PASS" if all(res.values()) else f"FAILED: {[k for k, v in res.items() if not v]}")


if __name__ == "__main__":
    main()
