"""(2026-12-01) forecast-vs-real signature in Isaac C3+ logs (log.jsonl: sw.obj = observed pin, sw.ee = tip, hz = planned pin
horizon): per C3 cycle the forecast knot-1 pin jump, the forecast horizon travel, the REAL pin travel over the next 0.5 s,
and the tip-pin gap; "phantom stall" = C3, tip 0.5-12 mm off, real pin < 0.5 mm in 0.5 s, forecast jump > 2 mm.
  isaac_forecast.py RUN_DIR [RUN_DIR ...]   (RUN_DIR contains log.jsonl)"""
import sys, json, numpy as np
sys.path.insert(0, '/home/njohnson/franka_ros2_ws/src/ci_mpc/ci_mpc_planner')
from ci_mpc_planner import declutter as DC
exec(open(__file__.replace('isaac_forecast.py', 'hover.py')).read().split("def run")[0])
R_TIP = 0.0031
def gap(pt, pose): return 1e3 * (min(near_pt(np.asarray(pt[:2]), Q)[0] for Q in DC.pin_polys(tuple(pose))) - R_TIP)
rows = []
for d in sys.argv[1:]:
    L = [json.loads(l) for l in open(f"{d}/log.jsonl")]
    t = np.array([l['t'] for l in L]); O = [np.array(l['sw']['obj']) if l.get('sw') else None for l in L]
    for i, l in enumerate(L):
        if l['mode'] != 'c3' or not l.get('hz') or O[i] is None or not l.get('sw'):
            continue
        j = np.searchsorted(t, t[i] + 0.5)
        if j >= len(L) or O[j] is None:
            continue
        hz = np.array(l['hz']); o = O[i]
        jump = 1e3 * np.linalg.norm(hz[1, :2] - hz[0, :2]); fc = 1e3 * np.linalg.norm(hz[-1, :2] - hz[0, :2])
        real = 1e3 * np.linalg.norm(O[j][:2] - o[:2]); g = gap(l['sw']['ee'], o)
        e = l.get('ehz')                       # planned tip path: does it reach the REAL pin / the forecast pin (< 1 mm)?
        if e:
            E = np.array(e)
            r_real = float(min(gap(p_, o) for p_ in E[1:]) < 1.0)
            r_fc = float(min(gap(p_, (hz[k, 0], hz[k, 1], o[2])) for k, p_ in enumerate(E[1:len(hz)], 1)) < 1.0)
        else:
            r_real = r_fc = np.nan
        rows.append((g, jump, fc, real, l['sw']['ee'][2], r_real, r_fc))
R = np.array(rows)
low = R[:, 4] < 0.015
near = low & (R[:, 0] > 0.5) & (R[:, 0] < 12); cont = low & (R[:, 0] <= 0.5)
ph = near & (R[:, 3] < 0.5) & (R[:, 1] > 2)
print(f"{len(R)} C3 cycles (tip low {low.sum()}): tip 0.5-12 mm off the pin {100*near.sum()/max(low.sum(),1):.0f}%, in contact {100*cont.sum()/max(low.sum(),1):.0f}%")
for nm, m in (("tip 0.5-12 mm off", near), ("tip in contact", cont)):
    if m.sum(): print(f"  {nm}: forecast knot-1 jump p50 {np.median(R[m,1]):.1f} mm, forecast horizon {np.median(R[m,2]):.1f} mm, REAL pin in 0.5 s p50 {np.median(R[m,3]):.1f} mm (moving > 0.5 mm: {100*(R[m,3]>0.5).mean():.0f}%)")
hz_ok = low & ~np.isnan(R[:, 5])
if hz_ok.sum(): print(f"  planned tip path reaches the REAL pin {100*np.mean(R[hz_ok,5]):.0f}% / the forecast pin {100*np.mean(R[hz_ok,6]):.0f}% of low C3 plans ({hz_ok.sum()} with ehz)")
print(f"  phantom stall cycles (off the pin, forecast jump > 2 mm, real < 0.5 mm): {100*ph.sum()/max(low.sum(),1):.0f}% of low C3 cycles")
