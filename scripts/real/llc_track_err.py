"""LLC tip tracking error on pin-push runs, robot frame, no perception / tool-offset confound.

rec.npy (200 Hz): p = FK(q + q_off) + R OFF (true tip), sp = commanded true tip. The runner sends
tcp_cmd = sp - R_des OFF + dp with dp = FK_nom(q) - FK_true(q), so sp - p = the controller's own tip error
(translational + orientation-error x tool lever). Split C3 samples by tip distance to the tracked pin and pin motion
(as llc_chain.py), report the error along pin -> goal, sideways and z, and the spring force K e.
usage: python3 llc_track_err.py ~/ci_mpc_runs/real/mpc_free/pinpush_*
"""
import glob, json, os, sys
import numpy as np
HALF = np.array([0.0195, 0.005]); RT = 0.003; K = 2500.0


def sdist(p, c, yaw):
    d = p[:2] - c[:2]; cs, sn = np.cos(yaw), np.sin(yaw)
    l = np.array([cs*d[0]+sn*d[1], -sn*d[0]+cs*d[1]]); q = np.abs(l) - HALF
    return np.linalg.norm(np.maximum(q, 0)) + min(max(q[0], q[1]), 0.0)


rows, runs_used = {}, set()
for run in sys.argv[1:]:
    for pdir in sorted(glob.glob(f"{run}/push_*")):
        fr, ft = f"{pdir}/rec.npy", f"{pdir}/traj.npz"
        if not (os.path.exists(fr) and os.path.exists(ft)): continue
        if not os.path.exists(f"{pdir}/summary.json"): continue
        S = json.load(open(f"{pdir}/summary.json")); g = S["args"].get("goal")
        if not g: continue
        gx, gy = (float(v) for v in g[0].split(",")[:2])
        ff_on = S["args"].get("ff_adapt") == "on"
        R = np.load(fr); d = np.load(ft, allow_pickle=True); t = d["t"]
        if len(t) < 80 or len(R) < 400: continue
        runs_used.add(os.path.basename(run))
        tr, p, sp, tg, mode = R[:, 0], R[:, 1:4], R[:, 4:7], R[:, 7:10], R[:, 13]
        vsp = np.gradient(sp, tr, axis=0)
        for i in range(0, len(tr), 2):             # 100 Hz is plenty
            k = int(np.clip(np.searchsorted(t, tr[i]), 0, len(t) - 1))
            if abs(t[k] - tr[i]) > 0.06: continue
            e = sp[i] - p[i]
            if mode[i] == 0:
                if d["track_age"][k] > 0.3: continue
                ob, yw = d["obj"][k], d["yaw"][k]
                gap = sdist(p[i], ob, yw) - RT
                u = np.array([gx, gy]) - ob[:2]; u /= np.linalg.norm(u) + 1e-9
                if gap > 0.015: cls = "C3 free (gap>15mm)"
                elif gap <= 0.006 and p[i, 2] <= 0.012:
                    j = np.searchsorted(t, t[k] + 3.0)
                    if j >= len(t): continue
                    cls = "C3 near, pin " + ("static" if np.linalg.norm(d["obj"][j, :2] - ob[:2]) < 0.003 else "moving")
                else: continue
            elif mode[i] == -1:
                cls = "move/hold (integral on)"; u = np.array([1.0, 0.0])
            else: continue
            slow = np.linalg.norm(vsp[i]) < 0.002
            n = np.array([-u[1], u[0]])
            key = (("ffa " if ff_on else "ff0 ") + cls, "quasi-static sp" if slow else "sp moving")
            rows.setdefault(key, []).append([1e3*e[:2] @ u, 1e3*abs(e[:2] @ n), 1e3*e[2], 1e3*np.linalg.norm(e),
                                             1e3*np.linalg.norm(tg[i] - sp[i])])
print("runs:", " ".join(sorted(runs_used)))
names = ["e along push [mm]", "|e| sideways [mm]", "e z [mm]", "|e| 3D [mm]", "|plan-sp| [mm]"]
for key in sorted(rows):
    A = np.array(rows[key]); print(f"\n{key[0]} | {key[1]}  n={len(A)} ({len(A)/100:.0f} s)")
    for c, nm in enumerate(names):
        p10, p50, p90 = np.percentile(A[:, c], [10, 50, 90])
        print(f"   {nm:19s} p10 {p10:6.2f}  med {p50:6.2f}  p90 {p90:6.2f}")
    print(f"   spring along push K*e: median {K*np.median(A[:,0])/1e3:+.2f} N, p90 {K*np.percentile(A[:,0],90)/1e3:+.2f} N")
