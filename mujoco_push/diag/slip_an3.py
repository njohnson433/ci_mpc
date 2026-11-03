import os
import sys, pickle; sys.path.insert(0, '.')
import numpy as np
from lcs import ObjectGeometry, LCSFactory, PlannerParams, quat_to_mat, IPE, IPO, IQ
from scene import make_object
obj = make_object(os.environ.get("OBJ", "T"), float(os.environ.get("MASS", "0.05"))); g = ObjectGeometry(obj); pp = PlannerParams(m_obj=float(os.environ.get("MASS", "0.05")), inertia=None); fac = LCSFactory(g, pp)
P = pickle.load(open(sys.argv[1] + "/slip.pkl", "rb"))
prop, opp, fee, fgr, vmag = [], [], [], [], []
for e in P["plans"]:
    xm = e["xmeas"]
    d0, _, _ = g.nearest_to_sphere(xm[IPE], quat_to_mat(xm[IQ]), xm[IPO])
    if d0 - 0.0195 > 0.002: continue
    x0, x1 = e["x0"], e["x1"]; lam = e["lamall"]
    cts = fac.contacts(x0)
    Fg = np.zeros(3); Fe = np.zeros(3)
    for i, (ph, pt, n, mu, kind) in enumerate(cts):
        t1 = np.cross(n, [0, 0, 1.0]); t1 = t1 / np.linalg.norm(t1) if np.linalg.norm(t1) > 1e-6 else np.array([1.0, 0, 0])
        t2 = np.cross(n, t1)
        f = sum(lam[4*i + j] * (n + mu * dv) for j, dv in enumerate([t1, -t1, t2, -t2]))
        if kind == "ground": Fg += f
        else: Fe += f
    dv = x1[IPO][:2] - x0[IPO][:2]; vm = np.linalg.norm(dv)
    if vm < 1e-4: continue
    u = dv / vm
    fgr.append(Fg[:2] @ u); fee.append(Fe[:2] @ u); vmag.append(vm * 1000)
fgr, fee = np.array(fgr), np.array(fee)
print(f"contact loops with planned object motion: {len(fgr)}")
print(f"horizontal TABLE force on the T along its planned motion: median {np.median(fgr):+.3f} N; "
      f"pushes the T forward (> +0.01 N) in {np.mean(fgr > 0.01)*100:.0f} % of plans, opposes (< -0.01 N) in {np.mean(fgr < -0.01)*100:.0f} %")
print(f"PUSHER force on the T along its planned motion: median {np.median(fee):+.3f} N")
print(f"real kinetic friction would be -mu m g = {-0.46*0.05*9.81:.3f} N opposing the motion")
