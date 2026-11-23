import json, glob, re, os, numpy as np
R = "/home/njohnson/ci_mpc_runs/real/mpc_free"
runs = ["pinpush_1549", "pinpush_1607", "pinpush_1619", "pinpush_1640_2", "pinpush_1658", "pinpush_1724", "pinpush_1749", "pinpush_1826"]
def medfilt(a, w):
    out = np.empty_like(a)
    for i in range(len(a)):
        lo, hi = max(0, i - w), min(len(a), i + w + 1); out[i] = np.median(a[lo:hi], axis=0)
    return out
res = {"near": [], "far": []}; yaw = {"near": [], "far": []}; jumps = {"near": [0, 0], "far": [0, 0]}; ages = []; upd = []
for run in runs:
    for d in sorted(glob.glob(f"{R}/{run}/push_*")):
        if not re.search(r"push_\d+$", d) or not os.path.exists(d + "/traj.npz"): continue
        z = np.load(d + "/traj.npz", allow_pickle=True)
        if z["obj"].ndim != 2: continue
        t, o, yw, ee, age = z["t"], z["obj"][:, :2], z["yaw"], z["ee"], z["track_age"]
        if len(t) < 40: continue
        ok = age < 0.5
        ages += list(age[ok])
        dt = np.median(np.diff(t)); w = max(2, int(round(0.5 / dt)))          # +-0.5 s median = "slow truth"
        sm = medfilt(o, w); r = o - sm
        ys = medfilt(np.unwrap(yw)[:, None], w)[:, 0]; ry = np.unwrap(yw) - ys
        dist = np.linalg.norm(ee[:, :2] - o, axis=1)
        for key, sel in (("near", ok & (dist < 0.03)), ("far", ok & (dist >= 0.05))):
            res[key] += list(r[sel]); yaw[key] += list(ry[sel])
            st = np.linalg.norm(np.diff(o, axis=0), axis=1); sel2 = sel[1:] & sel[:-1]
            sm_st = np.linalg.norm(np.diff(sm, axis=0), axis=1)
            jumps[key][0] += int(np.sum((st - sm_st)[sel2] > 0.003)); jumps[key][1] += float(np.sum(np.diff(t)[sel2]))
        ch = np.r_[True, np.any(np.diff(o, axis=0) != 0, axis=1)]
        tt = t[ch & ok]; 
        if len(tt) > 3: upd += list(np.diff(tt))
out = {}
for key in ("near", "far"):
    r = np.array(res[key]); ry = np.array(yaw[key])
    rr = np.linalg.norm(r, axis=1)
    out[key] = dict(n=len(r), xy_std_mm=float(1e3 * r.std(0).mean()), xy_p95_mm=float(1e3 * np.percentile(rr, 95)),
                    yaw_std_deg=float(np.degrees(ry.std())), jumps_per_s=float(jumps[key][0] / max(jumps[key][1], 1e-9)))
    print(f"{key:4s} (tip {'< 30' if key == 'near' else '>= 50'} mm from the pin): {len(r)} samples | xy jitter std {out[key]['xy_std_mm']:.2f} mm/axis, p95 {out[key]['xy_p95_mm']:.1f} mm | yaw std {out[key]['yaw_std_deg']:.1f} deg | jumps > 3 mm {out[key]['jumps_per_s']:.2f} /s")
ages = np.array(ages); upd = np.array(upd); upd = upd[upd < 2]
out["latency_s"] = float(np.median(ages)); out["update_hz"] = float(1 / np.median(upd))
print(f"track age median {np.median(ages)*1e3:.0f} ms (p90 {np.percentile(ages,90)*1e3:.0f}) | track update rate median {1/np.median(upd):.1f} Hz")
json.dump(out, open("/home/njohnson/ci_mpc_runs/rl/tracker_model.json", "w"), indent=1)
