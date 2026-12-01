#!/usr/bin/env python3
"""Closed loop: receding-horizon MPC (N-step whiteboard penalty QP, pusher_box_qp_horizon.py) on a contact plant.

    python3 scripts/derivations/pusher_box_closed_loop.py [--steps 10] [--N 10] [--QN 1e4] [--set Q=1e4 at=1e-6] [--json out.json]

Each step: solve the N-step QP from the measured state, apply only u[0], advance the plant one dt.
Plants:
  contact  same dynamics, but lam, lam+, lam- come from physics: the one-step LCP
           0 <= [lam, lam+, lam-] _|_ [eta, eta+, eta-] >= 0 (pusher no-penetration + polyhedral friction edges).
           Its matrix is symmetric positive definite, so the solution is unique (8 active sets enumerated).
  plan     the plan's own first step (its penalty forces applied as if real): what the planner believes happens.
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pusher_box_qp_horizon as H  # noqa: E402


def step_dynamics(s, u, L, p):
    """State s (x, q, vp, v, z, w), input u, forces L = (lam, lam+, lam-) -> next state (semi-implicit Euler)."""
    dt, m, mp, mu, g = p['dt'], p['m'], p['mp'], p['mu'], p['g']
    lam, lp, lm = L
    vp = s['vp'] + dt * (u - lam / mp)
    v = s['v'] + dt / m * (lam + mu * (lp - lm))
    w = s['w'] - dt * g + dt / m * (lp + lm)
    return dict(x=s['x'] + dt * vp, q=s['q'] + dt * v, vp=vp, v=v, z=s['z'] + dt * w, w=w)


def gaps(s, u, L, p):
    n = step_dynamics(s, u, L, p)
    dt, mu = p['dt'], p['mu']
    return np.array([(p['phi0'] + s['q'] - s['x']) / dt + n['v'] - n['vp'],
                     s['z'] / dt + n['w'] + mu * n['v'],
                     s['z'] / dt + n['w'] - mu * n['v']])


def contact_plant(s, u, p):
    """Unique solution of the one-step LCP: gaps(L) = M L + c, 0 <= L _|_ gaps >= 0."""
    c = gaps(s, u, (0.0, 0.0, 0.0), p)
    M = np.column_stack([gaps(s, u, tuple(np.eye(3)[i]), p) - c for i in range(3)])
    for act in itertools.product([0, 1], repeat=3):     # 1: in contact (gap = 0, L >= 0)
        a = np.array(act, bool)
        L = np.zeros(3)
        if a.any():
            L[a] = np.linalg.solve(M[np.ix_(a, a)], -c[a])
        gp = M @ L + c
        if (L >= -1e-10).all() and (gp >= -1e-10).all():
            return np.maximum(L, 0.0), act
    raise RuntimeError('LCP has no solution')


def run(steps=10, N=10, plant='contact', **kw):
    p = dict(H.DEFAULTS, **kw)
    s = {k: 0.0 for k in H.STATE}
    log = []
    for t in range(steps):
        plan = H.solve(N, init=s, **kw)
        u = plan['u'][0]
        if plant == 'contact':
            L, act = contact_plant(s, u, p)
        else:
            L, act = (plan['lam'][0], plan['lp'][0], plan['lm'][0]), None
        s_next = step_dynamics(s, u, L, p)
        log.append(dict(t=t, u=u, lam=float(L[0]), lp=float(L[1]), lm=float(L[2]), fric=p['mu'] * float(L[1] - L[2]),
                        plan_lam=plan['lam'][0], plan_fric=plan['friction'][0], plan_v1=plan['v'][1],
                        act=act, **{k: s_next[k] for k in H.STATE}, gap=p['phi0'] + s_next['q'] - s_next['x']))
        s = s_next
    return log, p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--steps', type=int, default=10)
    ap.add_argument('--N', type=int, default=10)
    ap.add_argument('--QN', type=float, default=H.DEFAULTS['QN'])
    ap.add_argument('--set', nargs='*', default=[])
    ap.add_argument('--json')
    args = ap.parse_args()
    over = {kv.split('=')[0]: float(kv.split('=')[1]) for kv in args.set}
    out = {}
    for plant in ['contact', 'plan']:
        log, p = run(args.steps, args.N, plant, QN=args.QN, **over)
        out[plant] = log
        print(f'--- plant = {plant}   N={args.N} Q_N={args.QN:g} ' + ' '.join(f'{k}={v:g}' for k, v in over.items()))
        print(f"{'t':>2} {'u':>9} {'lam':>9} {'fric':>9} {'plan lam':>9} {'plan fric':>9} {'vp mm/s':>8} {'v mm/s':>8} "
              f"{'q mm':>8} {'gap mm':>8} {'w mm/s':>8}")
        for r in log:
            print(f"{r['t']:2d} {r['u']:9.3g} {r['lam']:9.3g} {r['fric']:9.3g} {r['plan_lam']:9.3g} {r['plan_fric']:9.3g} "
                  f"{r['vp']*1e3:8.3g} {r['v']*1e3:8.3g} {r['q']*1e3:8.3g} {r['gap']*1e3:8.3g} {r['w']*1e3:8.3g}")
    out['params'] = dict(p, N=args.N, steps=args.steps)
    if args.json:
        with open(args.json, 'w') as fh:
            json.dump(out, fh)


if __name__ == '__main__':
    main()
