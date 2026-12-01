#!/usr/bin/env python3
"""
One-step (N=1) pusher-box QP from the whiteboard, solved with SymPy via KKT.

Unknowns: states (x, q, v_p, v), input u, forces (lam, lam+, lam-),
and gap variables (eta, eta+, eta-). The dynamics and gap equations are
equality constraints with Lagrange multipliers nu_i.

    python3 scripts/derivations/pusher_box_qp_n1.py              # numbers (KKT, LU)
    python3 scripts/derivations/pusher_box_qp_n1.py --symbolic   # closed form

--symbolic eliminates the 7 equality constraints first (every state and gap is an affine function of
(u, lam, lam+, lam-)), so the closed form comes from a 4x4 linear system instead of the 18x18 KKT system.
Both paths are checked against each other numerically.
"""
import argparse

import sympy as sp

# ---------------- parameters ----------------
dt, m, m_p, mu, g = sp.symbols('dt m m_p mu g', positive=True)
Q, R, a_p, a_t, b_p, b_t = sp.symbols('Q R alpha_p alpha_t beta_p beta_t', positive=True)
phi0, q_ref = sp.symbols('phi_0 q_ref', real=True)

# initial state (k) -- all zero on the board
x0 = q0 = vp0 = v0 = w0 = 0

# ---------------- unknowns ----------------
x, q, vp, v = sp.symbols('x q v_p v', real=True)
u = sp.Symbol('u', real=True)
lam, lam_p, lam_m = sp.symbols('lambda lambda_+ lambda_-', real=True)
eta, eta_p, eta_m = sp.symbols('eta eta_+ eta_-', real=True)
z = [x, q, vp, v, u, lam, lam_p, lam_m, eta, eta_p, eta_m]
decisions = [u, lam, lam_p, lam_m]          # free variables after eliminating h(z) = 0

# vertical box velocity: not in z (as on the board), just an expression
w = w0 - dt * g + dt / m * (lam_p + lam_m)

# ---------------- equality constraints h(z) = 0 ----------------
h = [
    vp - (vp0 + dt * (u - lam / m_p)),
    v - (v0 + dt / m * (lam + mu * (lam_p - lam_m))),
    x - (x0 + dt * vp),
    q - (q0 + dt * v),
    eta - (phi0 / dt + v - vp),
    eta_p - (w + mu * v),
    eta_m - (w - mu * v),
]
nu = sp.symbols(f'nu0:{len(h)}', real=True)

# ---------------- cost ----------------
C = (Q * (q - q_ref)**2
     + Q * (vp**2 + v**2)
     + R * u**2
     + a_p * lam**2
     + a_t * (lam_p**2 + lam_m**2)
     + b_p * eta**2
     + b_t * (eta_p**2 + eta_m**2))

VALS = {dt: 0.01, m: 1.0, m_p: 0.5, mu: 0.5, g: 9.81,
        Q: 10.0, R: 0.1, a_p: 1e-3, a_t: 1e-3, b_p: 1.0, b_t: 1.0,
        phi0: 0.0, q_ref: 0.1}


def solve_kkt(vals=None):
    """KKT: grad_z L = 0, h = 0. Linear in (z, nu): A y = b."""
    L = C + sum(n_i * h_i for n_i, h_i in zip(nu, h))
    eqs = [sp.diff(L, zi) for zi in z] + h
    if vals is not None:
        eqs = [e.subs(vals) for e in eqs]
    unknowns = z + list(nu)
    A, b = sp.linear_eq_to_matrix(eqs, unknowns)
    return dict(zip(unknowns, A.LUsolve(b)))


s_sum, d_diff = sp.symbols('s d', real=True)    # s = lam+ + lam-, d = lam+ - lam-


def solve_reduced(limits=None):
    """Closed form in < 1 s (a plain symbolic LU of the 18x18 KKT system does not finish in minutes).

    1. Eliminate h(z) = 0: x, q, v_p, v, eta, eta+, eta- are affine in (u, lam, lam+, lam-).
    2. Substitute lam+- = (s +- d) / 2. Then eta+^2 + eta-^2 = 2 w^2 + 2 mu^2 v^2, w depends on s only and v on
       (lam, d) only, so the cost splits: s is a scalar QP, (u, lam, d) a 3x3 linear system.
    3. Solve the 3x3 system by Cramer's rule (determinants, then factor).
    limits: optional subs applied before solving, e.g. {alpha_p: 0, alpha_t: 0}.
    Returns (sol, D): sol maps every z entry plus s, d to its expression; D = det of the 3x3 Hessian / 8.
    """
    dep = sp.solve(h, [x, q, vp, v, eta, eta_p, eta_m], dict=True)[0]
    Cr = sp.expand(C.subs(dep).subs({lam_p: (s_sum + d_diff) / 2, lam_m: (s_sum - d_diff) / 2}))
    if limits:
        Cr = Cr.subs(limits)
    s_star = sp.factor(sp.solve(sp.diff(Cr, s_sum), s_sum)[0])
    dv = [u, lam, d_diff]
    H, rhs = sp.linear_eq_to_matrix([sp.diff(Cr, k) / 2 for k in dv], dv)
    assert not any(e.has(s_sum) for e in list(H) + list(rhs)), 's must decouple from (u, lam, d)'
    D = sp.factor(H.det(method='berkowitz'))
    sol = {s_sum: s_star}
    for i, k in enumerate(dv):
        Hi = H.copy()
        Hi[:, i] = rhs
        sol[k] = sp.factor(Hi.det(method='berkowitz') / D)
    sol[lam_p] = sp.factor((sol[s_sum] + sol[d_diff]) / 2)
    sol[lam_m] = sp.factor((sol[s_sum] - sol[d_diff]) / 2)
    dec = {k: sol[k] for k in decisions}
    for zi, e in dep.items():   # factoring these is slow (~30 s) for the full problem, so only in a limit
        e = e.subs(dec).subs(limits or {})
        sol[zi] = sp.factor(e) if limits else e
    return sol, D


def gain_form():
    """Every optimal variable as z* = (K_phi phi_0 + K_q q_ref) / (dt^k D) + c_z, all parameters symbolic (~2 min).

    D is the common denominator of the tangential solution; c_z (only lam+-, eta+-, w) is the gravity part, with
    denominator alpha_t m^2 + 4 beta_t dt^2. Returns (forms, D) with forms[name] = {'phi': K/den, 'q': ..., '0': ...}.
    """
    full, _ = solve_reduced()
    D = sp.factor(sp.fraction(sp.factor(full[u]))[1])
    exprs = {str(k): full[k] for k in [u, lam, lam_p, lam_m, vp, v, x, q, eta, eta_p, eta_m]}
    exprs['w'] = w.subs(full)
    forms = {}
    for name, e in exprs.items():
        num, den = sp.fraction(sp.together(sp.expand(sp.together(e))))
        num = sp.expand(num)
        cphi, cq = num.coeff(phi0), num.coeff(q_ref)
        parts = {'phi': cphi, 'q': cq, '0': sp.expand(num - cphi * phi0 - cq * q_ref)}
        forms[name] = {k: sp.factor(c / den) for k, c in parts.items() if c != 0}
    return forms, D


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--symbolic', action='store_true', help='print closed-form u*, lam*, eta* (reduced QP)')
    ap.add_argument('--limit', action='store_true', help='with --symbolic: alpha_p = alpha_t = 0 (short forms)')
    ap.add_argument('--latex', action='store_true', help='with --symbolic: print LaTeX instead of pretty-print')
    ap.add_argument('--all', metavar='OUT.tex', help='write every variable in gain form (no values inserted) as LaTeX')
    args = ap.parse_args()

    kkt = solve_kkt(VALS)
    red, _ = solve_reduced()
    err = max(abs(float(kkt[zi]) - float(red[zi].subs(VALS))) for zi in z)
    assert err < 1e-9, f'KKT and reduced solutions disagree ({err:.3g})'

    if args.all:
        forms, D = gain_form()
        with open(args.all, 'w') as fh:
            fh.write('% generated by scripts/derivations/pusher_box_qp_n1.py --all\n')
            fh.write(f'D = {sp.latex(sp.collect(sp.expand(D), dt))}\n\n')
            for name, parts in forms.items():
                for k, e in parts.items():
                    fh.write(f'{name} [{k}] = {sp.latex(e)}\n\n')
        print('wrote', args.all)
    if args.symbolic:
        sol, _ = solve_reduced({a_p: 0, a_t: 0}) if args.limit else (red, None)
        shown = [s_sum, d_diff, u, lam, lam_p, lam_m] + ([vp, v, eta, eta_p, eta_m] if args.limit else [])
        for zi in shown:
            if args.latex:
                print(f"{sp.latex(zi)}^* = {sp.latex(sol[zi])}\n")
            else:
                print(f"\n{zi}* =")
                sp.pprint(sol[zi])
    else:
        for zi in z:
            print(f"{str(zi):10s} = {float(kkt[zi]): .6g}")
        print(f"{'w':10s} = {float(w.subs(kkt).subs(VALS)): .6g}")
    print(f"\nKKT (18x18) vs reduced (4x4) max |diff| = {err:.2e}")


if __name__ == '__main__':
    main()
