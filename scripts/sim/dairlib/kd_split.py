"""Final-QP force on the object = projection delta (inherited) + final-QP change (reallocated), per knot, split pusher /
table, grouped by k = number of carrying tip edges. Forces along the knot's planned motion, / mu m g. Aggregates over
knots with net forward final force > 0.05 mu m g. Prediction for the reallocation (min weighted norm, equal G):
table share = 1.27 / (1.27 + k)."""
import sys, numpy as np
def rows_ours(f):
    z = np.load(f, allow_pickle=True); mg = float(z["mumg"])
    return np.array([(r[0]/mg, r[1]/mg, r[9]/mg, r[10]/mg, r[6], r[8]) for ser in z["ser"] for r in ser])
def rows_dair(f):
    return np.array([(k["fe"]/k["mumg"], k["fg"]/k["mumg"], k["fe_d"]/k["mumg"], k["fg_d"]/k["mumg"],
                      float(np.mean(k["dl"] == 0)), k["dx"]) for r in np.load(f, allow_pickle=True) for k in r["KN"]])
def sh(g, e):
    t = g.sum() + e.sum(); return g.sum() / t if abs(t) > 1e-9 else np.nan
def report(name, a):
    fe, fg, fed, fgd, rel, dx = a.T; k = np.rint(4 * (1 - rel)).astype(int)
    fw = (fe + fg > 0.05) & (dx > 1e-4)
    print(f"== {name}: {fw.sum()} knots with net forward force")
    print("   k carrying | n    | table share: delta  final | reallocated (final-delta): pusher  table  table share  predicted | final table from delta")
    for lab, m in (("0 (released)", k == 0), ("1", k == 1), ("2", k == 2), ("3", k == 3), ("4", k == 4)):
        m = m & fw
        if m.sum() < 3:
            print(f"   {lab:12s} | {m.sum():4d} |"); continue
        dE, dG = fe[m] - fed[m], fg[m] - fgd[m]
        kk = int(lab[0])
        print(f"   {lab:12s} | {m.sum():4d} | {sh(fgd[m], fed[m]):12.0%} {sh(fg[m], fe[m]):6.0%} | {dE.sum()/m.sum():+15.3f} {dG.sum()/m.sum():+6.3f} "
              f"{sh(dG, dE):12.0%} {1.27/(1.27+kk):10.0%} | {fgd[m].sum()/fg[m].sum():8.0%}")
for f in sys.argv[1:]:
    report(f.split("/")[-1], rows_dair(f) if f.endswith(".npy") else rows_ours(f))
