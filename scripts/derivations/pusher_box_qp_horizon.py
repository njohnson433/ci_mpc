#!/usr/bin/env python3
"""N-step pusher-box QP (whiteboard penalty model), solved numerically via its linear KKT system.

    python3 scripts/derivations/pusher_box_qp_horizon.py                 # N = 10, terminal cost Q_N v_N^2
    python3 scripts/derivations/pusher_box_qp_horizon.py --N 10 --QN 1e4 --json out.json

Generalises pusher_box_qp_n1.py (identical for N = 1, Q_N = 0, checked on start). Per step k = 0..N-1:
    v_p[k+1] = v_p[k] + dt (u[k] - lam[k] / m_p)
    v[k+1]   = v[k]   + dt / m (lam[k] + mu (lam+[k] - lam-[k]))
    w[k+1]   = w[k]   - dt g + dt / m (lam+[k] + lam-[k])          (box vertical velocity)
    x, q, z  += dt * (new v_p, v, w)                                 (pusher, box, box height)
    eta[k]   = (phi0 + q[k] - x[k]) / dt + v[k+1] - v_p[k+1]         (pusher gap, velocity units)
    eta+-[k] = z[k] / dt + w[k+1] +- mu v[k+1]                       (table gaps)
Cost: sum_k=1..N Q (q-q_ref)^2 + Qvp v_p^2 + Qv v^2 (Qvp = Qv = Q unless set)  +  sum_k=0..N-1 R u^2 + a_p lam^2 + a_t (lam+^2 + lam-^2)
      + b_p eta^2 + b_t (eta+^2 + eta-^2)  +  Q_N v[N]^2  (terminal: box at rest)  +  Q_qN (q[N] - q_ref)^2  +  Q_xN (x[N] - x*)^2,
      x* = q_ref + phi0 = the box edge the pusher touches when the box is at q_ref (gap phi0 + q - x = 0).
Zero initial state. No sign / complementarity constraints (that is the penalty model).
"""
import argparse
import json

import numpy as np

DEFAULTS = dict(dt=0.01, m=1.0, mp=0.5, mu=0.5, g=9.81, Q=10.0, R=0.1, ap=1e-3, at=1e-3, bp=1.0, bt=1.0,
                phi0=0.0, qref=0.1, QN=1e4)
STATE = ['x', 'q', 'vp', 'v', 'z', 'w']          # k = 0..N (k = 0 fixed to 0)
INPUT = ['u', 'lam', 'lp', 'lm', 'eta', 'etap', 'etam']   # k = 0..N-1


def solve(N=10, init=None, **kw):
    """init: optional dict of the k = 0 state (x, q, vp, v, z, w); default all zero. phi0 is the gap at x = q = 0."""
    p = dict(DEFAULTS, **kw)
    init = dict({s: 0.0 for s in STATE}, **(init or {}))
    dt, m, mp, mu, g = p['dt'], p['m'], p['mp'], p['mu'], p['g']
    idx, n = {}, 0
    for k in range(N + 1):
        for s in STATE:
            idx[s, k] = n; n += 1
    for k in range(N):
        for s in INPUT:
            idx[s, k] = n; n += 1
    A, b = [], []

    def eq(coef, rhs):                       # sum coef * var = rhs
        r = np.zeros(n)
        for (s, k), c in coef.items():
            r[idx[s, k]] += c
        A.append(r); b.append(rhs)

    for s in STATE:
        eq({(s, 0): 1}, init[s])             # initial state
    for k in range(N):
        j = k + 1
        eq({('vp', j): 1, ('vp', k): -1, ('u', k): -dt, ('lam', k): dt / mp}, 0)
        eq({('v', j): 1, ('v', k): -1, ('lam', k): -dt / m, ('lp', k): -dt * mu / m, ('lm', k): dt * mu / m}, 0)
        eq({('w', j): 1, ('w', k): -1, ('lp', k): -dt / m, ('lm', k): -dt / m}, -dt * g)
        eq({('x', j): 1, ('x', k): -1, ('vp', j): -dt}, 0)
        eq({('q', j): 1, ('q', k): -1, ('v', j): -dt}, 0)
        eq({('z', j): 1, ('z', k): -1, ('w', j): -dt}, 0)
        eq({('eta', k): 1, ('q', k): -1 / dt, ('x', k): 1 / dt, ('v', j): -1, ('vp', j): 1}, p['phi0'] / dt)
        eq({('etap', k): 1, ('z', k): -1 / dt, ('w', j): -1, ('v', j): -mu}, 0)
        eq({('etam', k): 1, ('z', k): -1 / dt, ('w', j): -1, ('v', j): mu}, 0)
    # cost sum w_i (var_i - target_i)^2, diagonal
    P, c = np.zeros(n), np.zeros(n)

    def cost(s, k, wgt, tgt=0.0):
        i = idx[s, k]; P[i] += wgt; c[i] += -2 * wgt * tgt

    for k in range(1, N + 1):
        cost('q', k, p['Q'], p['qref']); cost('vp', k, p.get('Qvp', p['Q'])); cost('v', k, p.get('Qv', p['Q']))
    for k in range(N):
        cost('u', k, p['R']); cost('lam', k, p['ap']); cost('lp', k, p['at']); cost('lm', k, p['at'])
        cost('eta', k, p['bp']); cost('etap', k, p['bt']); cost('etam', k, p['bt'])
    cost('v', N, p['QN'])                    # terminal: box velocity -> 0
    cost('q', N, p.get('QqN', 0.0), p['qref'])   # terminal: box position -> q_ref
    cost('x', N, p.get('QxN', 0.0), p['qref'] + p['phi0'])   # terminal: pusher at the box edge with the box at q_ref
    A, b = np.array(A), np.array(b)
    ne = len(b)
    K = np.block([[np.diag(2 * P) + 1e-12 * np.eye(n), A.T], [A, np.zeros((ne, ne))]])
    y = np.linalg.solve(K, np.r_[-c, b])
    z = y[:n]
    traj = {s: [float(z[idx[s, k]]) for k in range(N + 1)] for s in STATE}
    traj.update({s: [float(z[idx[s, k]]) for k in range(N)] for s in INPUT})
    traj['friction'] = [mu * (a - bb) for a, bb in zip(traj['lp'], traj['lm'])]
    traj['J'] = float(z @ (P * z) + c @ z + sum(p['Q'] * p['qref'] ** 2 for _ in range(N)))
    traj['nu'] = y[n:].tolist()
    traj['params'] = dict(p, N=N)
    return traj


def check_n1():
    """N = 1, Q_N = 0 must reproduce pusher_box_qp_n1.py's KKT solve."""
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import pusher_box_qp_n1 as P1
    ref = P1.solve_kkt(P1.VALS)
    t = solve(1, QN=0.0)
    pairs = {'u': P1.u, 'lam': P1.lam, 'lp': P1.lam_p, 'lm': P1.lam_m, 'eta': P1.eta, 'etap': P1.eta_p, 'etam': P1.eta_m}
    for k, s in pairs.items():
        assert abs(t[k][0] - float(ref[s])) < 1e-9 * (1 + abs(float(ref[s]))), (k, t[k][0], float(ref[s]))
    for k, s in {'vp': P1.vp, 'v': P1.v, 'x': P1.x, 'q': P1.q}.items():
        assert abs(t[k][1] - float(ref[s])) < 1e-9 * (1 + abs(float(ref[s]))), (k, t[k][1], float(ref[s]))

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--N', type=int, default=10)
    ap.add_argument('--QN', type=float, default=DEFAULTS['QN'])
    ap.add_argument('--set', nargs='*', default=[], help='overrides, e.g. Q=1e4 at=1e-6')
    ap.add_argument('--json', help='write the trajectory to this file')
    args = ap.parse_args()
    check_n1()
    over = {kv.split('=')[0]: float(kv.split('=')[1]) for kv in args.set}
    t = solve(args.N, QN=args.QN, **over)
    print(f"N={args.N}  Q_N={args.QN:g}  " + ' '.join(f'{k}={v:g}' for k, v in over.items()))
    print(f"{'k':>2} {'u':>9} {'lam':>9} {'fric':>9} {'lam+':>8} {'lam-':>8} {'vp[mm/s]':>9} {'v[mm/s]':>9} "
          f"{'w[mm/s]':>8} {'q[mm]':>8} {'gap[mm]':>8}")
    for k in range(args.N):
        j = k + 1
        gap = (t['params']['phi0'] + t['q'][j] - t['x'][j]) * 1e3
        print(f"{k:2d} {t['u'][k]:9.3g} {t['lam'][k]:9.3g} {t['friction'][k]:9.3g} {t['lp'][k]:8.3g} {t['lm'][k]:8.3g} "
              f"{t['vp'][j]*1e3:9.3g} {t['v'][j]*1e3:9.3g} {t['w'][j]*1e3:8.3g} {t['q'][j]*1e3:8.3g} {gap:8.3g}")
    print(f"J = {t['J']:.6g}")
    if args.json:
        with open(args.json, 'w') as fh:
            json.dump(t, fh)


if __name__ == '__main__':
    main()
