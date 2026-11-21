"""Quasi-dynamic LCS physics check (src-f1, 2026-11-21): pusher commanded at constant speed into the pin
(exact LCP each step, model RE-LINEARIZED every step = a real rollout, not a frozen LCS). Expect: pin follows the
pusher at the commanded speed once in contact, tip force ~ mu m g (0.10 N), no runaway; no motion before contact."""
import sys, os
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'scale_pair_test.py')).read().split('def scalings')[0])
from ci_mpc_planner.c3plus.lcs import LCSFactory  # noqa: E402


def rollout(multi, speed, steps=12, k=1000.0, eps=1.0, gap0=0.0005):
    c, x, xg, Q, Rm, L = problem(multi)
    fac = c.fac
    fac.pp.quasi_dynamic, fac.pp.qd_k_ee, fac.pp.qd_eps = True, k, eps
    x = x.copy(); x[IPE] = x[IPE] - d3 * (gap0 - 0.0005)
    x0 = x.copy(); out = []
    for _ in range(steps):
        L = fac.build(x)
        u = np.r_[speed * L.dt * d, 0.0]
        lam = solve_lcp(L.F, L.E @ x + L.H @ u + L.c)
        x = L.A @ x + L.B @ u + L.D @ lam + L.d
        x[IQ] /= np.linalg.norm(x[IQ])
        out.append((1e3 * (x[IPO][:2] - x0[IPO][:2]) @ d, 1e3 * (x[IPE][:2] - x0[IPE][:2]) @ d,
                    1e3 * (x[IPO][2] - x0[IPO][2]), 1e3 * np.linalg.norm(x[NX + 4:NX + 6] - x0[NX + 4:NX + 6]) if multi else 0.0,
                    float(lam[:4].sum())))
    return out


d3 = np.r_[d, 0.0]
for multi in (0, 1):
    for speed in (0.0, 0.01, 0.03):
        for gap0 in ((0.0005, 0.010) if speed == 0.03 else (0.0005,)):
            o = rollout(multi, speed, gap0=gap0)
            p, e, z, nb, l = o[-1]
            print(f"{'pin+nb' if multi else 'single'} speed {speed*100:.0f} cm/s, start gap {gap0*1e3:.1f} mm: after 0.9 s pin {p:+6.2f} mm, "
                  f"pusher {e:+6.2f} mm (commanded {speed*900:.1f}), pin dz {z:+.2f} mm, neighbour {nb:.2f} mm | pin travel per step "
                  f"{[round(a[0], 2) for a in o[:6]]}", flush=True)
for k in (300.0, 3000.0):
    for eps in (0.1, 1.0, 10.0):
        p, e, z, nb, l = rollout(0, 0.03, k=k, eps=eps)[-1]
        print(f"  k {k:.0f} N/m, eps {eps:g}: pin {p:+6.2f} mm, pusher {e:+6.2f} mm")
