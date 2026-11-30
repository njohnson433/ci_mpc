"""Per-knot force split on the object by final-QP tip state (released = tip edge delta_lam == 0, per edge)."""
import sys, numpy as np
def rows_ours(f):
    z = np.load(f, allow_pickle=True); mumg = float(z["mumg"]); out = []
    for ser in z["ser"]:
        for r in ser: out.append((r[0] / mumg, r[1] / mumg, r[8], r[6]))
    return np.array(out)
def rows_dair(f):
    out = []
    for r in np.load(f, allow_pickle=True):
        for k in r["KN"]: out.append((k["fe"] / k["mumg"], k["fg"] / k["mumg"], k["dx"], float(np.mean(k["dl"] == 0))))
    return np.array(out)
def report(name, a, dxmin=1e-4, fmin=0.05):
    fe, fg, dx, rel = a.T; mv = dx > dxmin
    print(f"== {name}: {len(a)} knots ({mv.sum()} with planned object motion > {1e3*dxmin:.1f} mm/knot); forces along the knot's motion, / mu m g")
    for lab, m in (("released (4/4 edges)", rel == 1), ("partly released", (rel > 0) & (rel < 1)), ("carrying (0/4 released)", rel == 0)):
        mm = m & mv; tot = fe[mm] + fg[mm]; fw = tot > fmin
        sh = fg[mm][fw] / tot[fw]
        q = lambda v: f"{np.median(v):+.3f}" if len(v) else "  n/a"
        print(f"  {lab:24s} knots {m.mean():5.1%} | of planned motion {dx[mm].sum()/max(dx[mv].sum(),1e-12):5.1%} | median pusher {q(fe[mm])} table {q(fg[mm])}"
              f" | table propulsive (>{fmin}) {np.mean(fg[mm] > fmin) if mm.any() else np.nan:5.1%} | knots w/ net fwd force: n {fw.sum():4d}, table share median "
              f"{(f'{np.median(sh):6.1%}') if len(sh) else '  n/a'}")
for f in sys.argv[1:]:
    report(f.split("/")[-1], rows_dair(f) if f.endswith(".npy") else rows_ours(f))
