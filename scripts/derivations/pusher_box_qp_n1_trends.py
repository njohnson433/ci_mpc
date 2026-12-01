#!/usr/bin/env python3
"""Parameter trends of the one-step pusher-box QP (pusher_box_qp_n1.py), from its closed form.

    python3 scripts/derivations/pusher_box_qp_n1_trends.py [--json out.json]

Sweeps one parameter at a time around pusher_box_qp_n1.VALS and prints the optimum. Also checks the short
hand-written forms (alpha_p = alpha_t = 0 limit, and the exact normal-force sum s*) against SymPy.
"""
import argparse
import json
import os
import sys

import numpy as np
import sympy as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pusher_box_qp_n1 as P  # noqa: E402
from pusher_box_qp_n1 import (C, Q, R, VALS, a_p, a_t, b_p, b_t, d_diff, dt, eta, eta_m, eta_p, g, lam,  # noqa: E402
                              lam_m, lam_p, m, m_p, mu, phi0, q, q_ref, s_sum, u, v, vp, x)

PARAMS = [dt, m, m_p, mu, g, Q, R, a_p, a_t, b_p, b_t, phi0, q_ref]

SWEEPS = {   # parameter -> values (log-spaced unless the parameter can be negative)
    'phi_0': np.linspace(-0.01, 0.02, 61),
    'alpha_t': np.logspace(-7, 0, 71),
    'alpha_p': np.logspace(-7, 1, 81),
    'beta_p': np.logspace(-3, 4, 71),
    'Q': np.logspace(-1, 5, 61),
    'R': np.logspace(-5, 2, 71),
    'mu': np.linspace(0.05, 1.5, 59),
    'dt': np.logspace(-3, -0.7, 47),
}


def check_hand_forms():
    """Short forms quoted in the write-up, checked against the SymPy solution."""
    full, _ = P.solve_reduced()
    s_hand = 4 * b_t * dt**2 * g * m / (a_t * m**2 + 4 * b_t * dt**2)
    assert sp.simplify(full[s_sum] - s_hand) == 0
    lim, _ = P.solve_reduced({a_p: 0, a_t: 0})
    D0 = Q**2 * (1 + dt**2) + Q * b_p * (2 + dt**2) + 2 * mu**2 * b_t * (Q + b_p)
    v_hand = Q * ((Q + b_p) * dt**2 * q_ref - b_p * phi0) / (dt * D0)
    eta_hand = Q * ((Q * (1 + dt**2) + 2 * b_t * mu**2) * phi0 + Q * dt**2 * q_ref) / (dt * D0)
    hand = {v: v_hand, eta: eta_hand, vp: b_p / Q * eta_hand, lam: -m_p / dt * b_p / Q * eta_hand,
            u: 0, s_sum: g * m, eta_p: mu * v_hand, eta_m: -mu * v_hand,
            d_diff: (m * v_hand / dt + m_p / dt * b_p / Q * eta_hand) / mu}
    for k, e in hand.items():
        assert sp.simplify(lim[k] - e) == 0, k
    return full


def numeric(full):
    """Vectorised evaluator: params dict (arrays ok) -> dict of all optimal quantities."""
    f = {k: sp.lambdify(PARAMS, full[k], 'numpy') for k in [u, lam, s_sum, d_diff]}

    def ev(p):
        a = [p[str(s)] for s in PARAMS]
        shape = np.broadcast_shapes(*(np.shape(ai) for ai in a))
        o = {str(k): np.broadcast_to(fk(*a), shape).astype(float) for k, fk in f.items()}
        o['lambda_+'] = (o['s'] + o['d']) / 2
        o['lambda_-'] = (o['s'] - o['d']) / 2
        o['v_p'] = p['dt'] * (o['u'] - o['lambda'] / p['m_p'])
        o['v'] = p['dt'] / p['m'] * (o['lambda'] + p['mu'] * o['d'])
        o['w'] = -p['dt'] * p['g'] + p['dt'] / p['m'] * o['s']
        o['x'] = p['dt'] * o['v_p']
        o['q'] = p['dt'] * o['v']
        o['eta'] = p['phi_0'] / p['dt'] + o['v'] - o['v_p']
        o['eta_+'] = o['w'] + p['mu'] * o['v']
        o['eta_-'] = o['w'] - p['mu'] * o['v']
        return o
    return ev


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--json', help='write all sweeps to this file')
    args = ap.parse_args()

    full = check_hand_forms()
    ev = numeric(full)
    base = {str(k): float(val) for k, val in VALS.items()}
    kkt = P.solve_kkt(VALS)
    o = ev(base)
    assert all(abs(float(kkt[k]) - float(o[str(k)])) < 1e-9 for k in P.z), 'closed form != KKT'

    out = {'base': base, 'sweeps': {}}
    show = ['u', 'lambda', 'lambda_+', 'lambda_-', 'v_p', 'v', 'w', 'eta', 'eta_+']
    for name, xs in SWEEPS.items():
        p = dict(base)
        p[name] = xs
        o = ev(p)
        out['sweeps'][name] = {'param': xs.tolist(), **{k: np.asarray(val).tolist() for k, val in o.items()}}
        print(f'--- {name}')
        for i in np.linspace(0, len(xs) - 1, 6).astype(int):
            print(f'{xs[i]:10.3g} ' + ' '.join(f'{k}={o[k][i]: .3e}' for k in show))
    if args.json:
        with open(args.json, 'w') as fh:
            json.dump(out, fh)
        print('wrote', args.json)


if __name__ == '__main__':
    main()
