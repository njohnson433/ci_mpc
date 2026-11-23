"""Stalled vs moving near-pin C3 samples: plan (pd) -> set-point (sp) -> measured tip (ee), along push direction."""
import glob, json, os, sys
import numpy as np
HALF = np.array([0.0195, 0.005]); RT = 0.003; K = 2500.0
def sdist(p, c, yaw):          # signed distance point -> pin rectangle
    d = p[:2] - c[:2]; cs, sn = np.cos(yaw), np.sin(yaw)
    l = np.array([cs*d[0]+sn*d[1], -sn*d[0]+cs*d[1]]); q = np.abs(l) - HALF
    return np.linalg.norm(np.maximum(q, 0)) + min(max(q[0], q[1]), 0.0)
rows = {}
for run in sys.argv[1:]:
    for pdir in sorted(glob.glob(f"{run}/push_*")):
        f = f"{pdir}/traj.npz"
        if not os.path.exists(f): continue
        S = json.load(open(f"{pdir}/summary.json")); g = S["args"]["goal"]
        if not g: continue
        gx, gy = (float(v) for v in g[0].split(",")[:2])
        d = np.load(f, allow_pickle=True); t = d["t"]; n = len(t)
        if n < 80: continue
        FF = d["ff"] if "ff" in d.files else np.zeros((n, 3)); ff_on = bool(np.any(np.abs(FF) > 1e-6)) or S["args"].get("ff_adapt") == "on"
        for i in range(n):
            if d["mode"][i] != 0 or d["track_age"][i] > 0.3: continue
            ob, yw, ee, sp, pd = d["obj"][i], d["yaw"][i], d["ee"][i], d["sp"][i], d["pd"][i]
            gap = sdist(ee, ob, yw) - RT
            if gap > 0.006 or ee[2] > 0.012: continue
            j = np.searchsorted(t, t[i] + 3.0)
            if j >= n: continue
            static = np.linalg.norm(d["obj"][j, :2] - ob[:2]) < 0.003
            u = np.array([gx, gy]) - ob[:2]; u /= np.linalg.norm(u) + 1e-9
            k0, k1 = max(i - 2, 0), min(i + 2, n - 1)
            vpd = (d["pd"][k1, :2] - d["pd"][k0, :2]) @ u / (t[k1] - t[k0])
            vee = (d["ee"][k1, :2] - d["ee"][k0, :2]) @ u / (t[k1] - t[k0])
            key = ("on" if ff_on else "off", "static" if static else "moving")
            rows.setdefault(key, []).append([1e3*vpd, 1e3*vee, 1e3*(sp[:2]-pd[:2])@u, 1e3*(sp[:2]-ee[:2])@u,
                                             1e3*(sdist(pd, ob, yw) - RT), 1e3*gap, float(FF[i, :2] @ u)])
names = ["plan v [mm/s]", "tip v [mm/s]", "sp-plan [mm]", "sp-tip [mm]", "plan gap [mm]", "tip gap [mm]", "ff [N]"]
for key in sorted(rows):
    A = np.array(rows[key]); print(f"ff {key[0]:3s} pin {key[1]:6s} n={len(A):5d} (x0.05 s)")
    for c, nm in enumerate(names):
        p10, p50, p90 = np.percentile(A[:, c], [10, 50, 90]); print(f"   {nm:15s} p10 {p10:7.2f}  med {p50:7.2f}  p90 {p90:7.2f}")
    print(f"   spring K(sp-tip) median {K*np.median(A[:,3])/1e3:.2f} N")
