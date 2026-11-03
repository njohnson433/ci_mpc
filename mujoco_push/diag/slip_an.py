import os
import sys, pickle; sys.path.insert(0, '.')
import numpy as np
from lcs import ObjectGeometry, quat_to_mat, IPE, IPO, IQ
from scene import make_object
g = ObjectGeometry(make_object(os.environ.get("OBJ", "T"), float(os.environ.get("MASS", "0.05")))); MU = 0.42; DT = 0.075
rows = []
for run in sys.argv[1:]:
    P = pickle.load(open(f"{run}/slip.pkl", "rb")); F = P["forces"]
    z = np.load(f"{run}/trace.npz"); t, p, ob = z["t"], z["p"], z["obj"]
    for e in P["plans"]:
        xm = e["xmeas"]; R0 = quat_to_mat(xm[IQ]); po0 = xm[IPO]
        d, pc, n = g.nearest_to_sphere(xm[IPE], R0, po0)
        if d - 0.0195 > 0.002: continue                         # only loops in contact
        th = np.cross([0, 0, 1.0], n); th[2] = 0; th /= np.linalg.norm(th)
        rb = R0.T @ (pc - po0)
        def slip(pe0, pe1, q0, q1, o0, o1):
            dpo = (o1 + quat_to_mat(q1) @ rb) - (o0 + quat_to_mat(q0) @ rb)
            return th @ ((pe1 - pe0) - dpo), th @ (pe1 - pe0), n @ (pe1 - pe0)
        x0, x1 = e["x0"], e["x1"]
        sp, ep, np_ = slip(x0[IPE], x1[IPE], x0[IQ], x1[IQ], x0[IPO], x1[IPO])
        i0 = np.searchsorted(t, e["t"]); i1 = np.searchsorted(t, e["t"] + DT)
        if i1 >= len(t): continue
        sa, ea, na = slip(p[i0], p[i1], ob[i0, 3:7], ob[i1, 3:7], ob[i0, :3], ob[i1, :3])
        lam = e["lam0"]; fnp = lam.sum(); ftp = MU * np.hypot(lam[0] - lam[1], lam[2] - lam[3])
        w = (F[:, 0] >= e["t"]) & (F[:, 0] < e["t"] + DT); fna, fta = F[w, 1].mean(), F[w, 2].mean()
        rows.append((sp, sa, fnp, ftp / max(fnp, 1e-9), fna, fta / max(fna, 1e-9), ep, ea, np_, na))
R = np.array(rows) * np.array([1e3, 1e3, 1, 1, 1, 1, 1e3, 1e3, 1e3, 1e3])
sp, sa, fnp, rp, fna, ra, ep, ea, npn, nan_ = R.T
print(f"C3 loops in contact: {len(R)}")
thr = 2.0   # mm per 0.075 s = 27 mm/s
ps, as_ = np.abs(sp) > thr, np.abs(sa) > thr
print(f"planned slip > {thr} mm/step: {ps.mean()*100:.0f} %   actual slip > {thr} mm/step: {as_.mean()*100:.0f} %")
print(f"  plan stick & real stick {np.mean(~ps & ~as_)*100:.0f} % | plan stick & real SLIP {np.mean(~ps & as_)*100:.0f} % | "
      f"plan slip & real slip {np.mean(ps & as_)*100:.0f} % | plan slip & real stick {np.mean(ps & ~as_)*100:.0f} %")
print(f"  same slip direction when both slide: {np.mean(np.sign(sp[ps & as_]) == np.sign(sa[ps & as_]))*100:.0f} %")
print(f"|slip| median mm/step: planned {np.median(np.abs(sp)):.2f}  actual {np.median(np.abs(sa)):.2f}")
print(f"planned normal force median {np.median(fnp):.3f} N (zero-force plans {np.mean(fnp < 0.01)*100:.0f} %); "
      f"real normal force median {np.median(fna):.3f} N")
print(f"friction use |ft|/fn (mu {MU}): planned median {np.median(rp[fnp > 0.01]):.2f}, real median {np.median(ra[fna > 0.01]):.2f}, "
      f"real at the cone (>0.38) {np.mean(ra[fna > 0.01] > 0.38)*100:.0f} %")
print(f"pusher motion along the face mm/step: commanded median |{np.median(np.abs(ep)):.2f}|, actual |{np.median(np.abs(ea)):.2f}|;"
      f" into the face: commanded {np.median(npn):.2f}, actual {np.median(nan_):.2f}")
