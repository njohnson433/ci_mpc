#!/usr/bin/env python3
"""Aggregate the pa_replay mass x goal-distance grid (replay_rows_grid_m<m>_k<k>.npy) and test the m*d collapse.
   python3 pa_grid_summary.py <run dir>   -> <run dir>/grid_summary.json"""
import glob, json, re, sys
import numpy as np
run = sys.argv[1]
cases = np.load(f"{run}/cases.npz")
cells, pts = [], []
for f in sorted(glob.glob(f"{run}/replay_rows_grid_*.npy")):
    m, k = map(float, re.findall(r"_m([\d.]+?)_k([\d.]+?)\.npy", f)[0])
    rows = np.load(f, allow_pickle=True)
    n = len(rows)
    d0 = np.array([np.linalg.norm(cases["xdes"][i][7:9] - cases["X"][i][7:9, 0]) for i in range(n)])
    tr = np.array([r["ee_trav_mm"] for r in rows]); v = np.array([r["v_ee"] for r in rows]) * 1e3
    pl = np.array([r["plan_mm"] for r in rows]); fe = np.array([r["fe"] for r in rows]); fg = np.array([r["fg"] for r in rows])
    d = d0 * k * 1e3
    cells.append(dict(m=m, k=k, d_med=float(np.median(d)), fwd=float(np.mean(tr > 5)), trav=float(np.median(tr)),
                      v=float(np.median(v)), plan=float(np.median(pl)), plan_ratio=float(np.median(pl / np.maximum(d, 1e-6))),
                      fe=float(np.median(fe)), fg=float(np.median(fg))))
    pts += [dict(m=m, k=k, d=float(d[i]), md=float(m * d[i]), trav=float(tr[i]), plan=float(pl[i]), v=float(v[i]),
                 fe=float(fe[i]), fg=float(fg[i])) for i in range(n)]
json.dump(dict(cells=cells, pts=pts), open(f"{run}/grid_summary.json", "w"))
M = sorted({c["m"] for c in cells}); K = sorted({c["k"] for c in cells})
cell = {(c["m"], c["k"]): c for c in cells}
for key, lab, fmt in (("fwd", "share of plans with pusher travel > 5 mm", lambda x: f"{100 * x:4.0f}%"),
                      ("trav", "median pusher travel [mm]", lambda x: f"{x:5.1f}"),
                      ("plan_ratio", "median planned object travel / goal distance", lambda x: f"{x:5.2f}")):
    print(lab + "\n  m \\ k " + " ".join(f"{k:>6}" for k in K))
    for m in M:
        print(f"{m:7} " + " ".join(f"{fmt(cell[(m, k)][key]):>6}" for k in K))
fw = np.array([p["trav"] > 5 for p in pts], float)
def r2(x, nb=12):
    q = np.quantile(x, np.linspace(0, 1, nb + 1)); idx = np.clip(np.searchsorted(q, x, side="right") - 1, 0, nb - 1)
    pred = np.array([fw[idx == b].mean() for b in range(nb)])[idx]
    return 1 - np.sum((fw - pred) ** 2) / np.sum((fw - fw.mean()) ** 2)
for name, x in (("m*d", [p["md"] for p in pts]), ("m", [p["m"] for p in pts]), ("d", [p["d"] for p in pts]),
                ("m^2*d", [p["m"] ** 2 * p["d"] for p in pts]), ("m*d^2", [p["m"] * p["d"] ** 2 for p in pts])):
    print(f"binned R^2 of 'pusher forward' on log {name:6s}: {r2(np.log(x)):.3f}")
