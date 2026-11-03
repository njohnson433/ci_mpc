import os
import sys, pickle; sys.path.insert(0, '.')
import numpy as np
from lcs import ObjectGeometry, quat_to_mat, IPE, IPO, IQ
from scene import make_object
g = ObjectGeometry(make_object(os.environ.get("OBJ", "T"), float(os.environ.get("MASS", "0.05")))); r = 0.0195
pen, dob_p, dob_a, fz = [], [], [], []
for run in sys.argv[1:]:
    P = pickle.load(open(f"{run}/slip.pkl", "rb")); z = np.load(f"{run}/trace.npz"); t, ob = z["t"], z["obj"]
    for e in P["plans"]:
        xm = e["xmeas"]
        d0, _, _ = g.nearest_to_sphere(xm[IPE], quat_to_mat(xm[IQ]), xm[IPO])
        if d0 - r > 0.002: continue
        x1 = e["x1"]
        d1, _, _ = g.nearest_to_sphere(x1[IPE], quat_to_mat(x1[IQ]), x1[IPO])
        pen.append((d1 - r) * 1000)
        dob_p.append(np.linalg.norm(x1[IPO][:2] - e["x0"][IPO][:2]) * 1000)
        i1 = np.searchsorted(t, e["t"] + 0.075); i0 = np.searchsorted(t, e["t"])
        if i1 < len(t): dob_a.append(np.linalg.norm(ob[i1, :2] - ob[i0, :2]) * 1000)
        fz.append(e["lam0"].sum() < 0.01)
pen, fz = np.array(pen), np.array(fz)
print(f"planned gap at the next knot (mm, <0 = pusher inside the T in the plan): median {np.median(pen):.2f}, "
      f"p10 {np.percentile(pen, 10):.2f}; inside by > 1 mm: {np.mean(pen < -1)*100:.0f} %")
print(f"   ... in zero-force plans: median {np.median(pen[fz]):.2f} mm; with force: {np.median(pen[~fz]):.2f} mm")
print(f"object motion per step: planned median {np.median(dob_p):.2f} mm, actual {np.median(dob_a):.2f} mm")
