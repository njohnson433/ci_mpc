"""Offline checks of ci_mpc_perception.tracking (synthetic box point clouds): python3 test/test_tracking.py"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ci_mpc_perception.tracking import Tracker, align_yaw, anchored_center, clusters, edge_support, fit_top, wrap  # noqa: E402

TZ = 0.2


def box_cloud(xy, yaw, size=(0.10, 0.10, 0.06), step=0.003, noise=0.0, cut=None, rng=None):
    """Top face + two visible sides; cut = (axis, keep_below) in the box frame removes part of the top (occlusion)."""
    rng = rng or np.random.default_rng(0)
    sx, sy, sz = size
    u, v = np.meshgrid(np.arange(-sx / 2, sx / 2, step), np.arange(-sy / 2, sy / 2, step))
    top = np.stack([u.ravel(), v.ravel(), np.full(u.size, sz)], 1)
    if cut is not None:
        ax, lim = cut
        top = top[top[:, ax] < lim]
    w, h = np.meshgrid(np.arange(-sy / 2, sy / 2, step), np.arange(0.006, sz, step))
    side = np.stack([np.full(w.size, -sx / 2), w.ravel(), h.ravel()], 1)
    P = np.vstack([top, side])
    c, s = math.cos(yaw), math.sin(yaw)
    P[:, :2] = P[:, :2] @ np.array([[c, s], [-s, c]]) + xy
    P[:, 2] += TZ
    return P + rng.normal(0, noise, P.shape) if noise else P


def check(name, ok, msg):
    print(f"{'OK  ' if ok else 'FAIL'} {name}: {msg}")
    return ok


ok = True
# 1. full view, rotated 20 deg, 1 mm noise
P = box_cloud(np.array([0.55, 0.05]), math.radians(20), noise=0.001)
cl = clusters(P[P[:, 2] > TZ + 0.006])
f = fit_top(cl[0])
ok &= check("full view", len(cl) == 1 and np.linalg.norm(f["xy"] - [0.55, 0.05]) < 0.002 and
            abs(wrap(f["yaw"] - math.radians(20))) < math.radians(2) and np.all(np.abs(f["ext"] - 0.1) < 0.006),
            f"err {np.linalg.norm(f['xy'] - [0.55, 0.05]) * 1e3:.2f} mm, yaw {math.degrees(f['yaw']):.1f}, ext {f['ext']}")
# 2. occluded: the fingers hide the far (+x) 3 cm of the top from the camera; table points are seen all around the box
#    except beyond the hidden edge -> anchored at the supported (-x) edge (the old "away from the fingers" rule was wrong)
yaw = math.radians(10)
c0 = np.array([0.5, 0.0])
P = box_cloud(c0, yaw, cut=(0, 0.02), noise=0.0005)
f = fit_top(P)
gx, gy = np.meshgrid(np.arange(0.38, 0.62, 0.004), np.arange(-0.12, 0.12, 0.004))
tab = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, TZ)], 1)
Rb = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
loc = (tab[:, :2] - c0) @ Rb
tab = tab[~((np.abs(loc[:, 1]) < 0.05) & (loc[:, 0] > -0.05)) & ~((np.abs(loc[:, 0]) < 0.05) & (np.abs(loc[:, 1]) < 0.05))]
ya, ext = align_yaw(f["yaw"], f["ext"], yaw)
xy, n, nu = anchored_center(f, ya, ext, np.array([0.1, 0.1]), edge_support(f, tab))
ok &= check("occluded, anchored", n == 1 and nu == 0 and np.linalg.norm(xy - c0) < 0.002,
            f"naive {np.linalg.norm(f['xy'] - c0) * 1e3:.1f} mm -> anchored {np.linalg.norm(xy - c0) * 1e3:.2f} mm")
xy2, n2, nu2 = anchored_center(f, ya, ext, np.array([0.1, 0.1]), None)
ok &= check("occluded, no edge evidence", n2 == 0 and nu2 == 1, "unresolved axis reported, not anchored")
# 3. yaw ambiguity for a 10 x 6 rect near 45 deg
yaw = math.radians(50)
P = box_cloud(np.array([0.5, 0.1]), yaw, size=(0.10, 0.06, 0.04))
f = fit_top(P)
ya, ext = align_yaw(f["yaw"], f["ext"], math.radians(40), np.array([0.10, 0.06]))
ok &= check("rect yaw", abs(wrap(ya - yaw)) < math.radians(2) and abs(ext[0] - 0.1) < 0.006,
            f"yaw {math.degrees(ya):.1f} (true 50), ext {ext}")
# 4. tracker: box moving 5 cm/s along x and turning 0.2 rad/s, two cameras at 30 Hz with 60 ms latency, out of order
rng = np.random.default_rng(1)
tr = Tracker()
R = np.diag([0.0015 ** 2, 0.0015 ** 2, math.radians(1.5) ** 2])
err, verr = [], []
events = []
for k in range(90):
    t = k / 30.0
    for cam, lag in (("a", 0.06), ("b", 0.09)):
        events.append((t + lag, t, cam))
events.sort()
for arrive, t, cam in events:
    x, yaw = 0.45 + 0.05 * t, 0.2 * t
    P = box_cloud(np.array([x, 0.0]), yaw, noise=0.0015, rng=rng)
    fits = [fit_top(c) for c in clusters(P[P[:, 2] > TZ + 0.006])]
    tr.step(t, [f for f in fits if f], R)
    if arrive > 1.0 and tr.tracks:
        tt, s, _ = list(tr.tracks.values())[0].estimate()
        err.append(np.hypot(s[0] - (0.45 + 0.05 * tt), s[1]))
        verr.append(abs(s[3] - 0.05))
ok &= check("tracker", len(tr.tracks) == 1 and np.median(err) < 0.0015 and np.median(verr) < 0.01,
            f"tracks {len(tr.tracks)}, pos err med {np.median(err) * 1e3:.2f} mm, vx err med {np.median(verr) * 1e3:.1f} mm/s")

# wrist_stale: the anchor camera (ZED) lost the box for > 0.5 s; a partial wrist view 25 mm from the frozen track must update
# it only when wrist_stale is on (real c3push_0942: correct camera_1 fits dropped as partial / wrist-gated)
def wrist_case(stale_s):
    tr = Tracker(anchor_cams=("zed",), wrist_gate=0.015, wrist_cams=("cam1",), wrist_stale=stale_s, wrist_gate_stale=0.04)
    R = np.diag([0.003 ** 2, 0.003 ** 2, 0.05 ** 2])
    for k in range(10):                                   # ZED sees the box at (0.5, 0) for 1 s
        tr.step(k * 0.1, [fit_top(box_cloud((0.5, 0.0), 0.0, size=(0.05, 0.05, 0.05)))], R, cam="zed")
    tid = next(iter(tr.tracks))
    tr.tracks[tid].size_cam["cam1"] = np.array([0.05, 0.05])
    P = box_cloud((0.5, 0.025), 0.0, size=(0.05, 0.05, 0.05), cut=None)  # box moved +25 mm in y, ZED blind
    P = P[P[:, 1] > 0.025 - 0.025 + 0.012]                 # fingers hide the near strip: partial top face
    f = fit_top(P)
    g = np.arange(-0.1, 0.1, 0.003)
    tb = np.stack(np.meshgrid(g + 0.5, g + 0.025), -1).reshape(-1, 2)
    tb = tb[~(np.all(np.abs(tb - [0.5, 0.025]) < 0.026, axis=1))]
    tb = tb[~((np.abs(tb[:, 0] - 0.5) < 0.04) & (tb[:, 1] < 0.012) & (tb[:, 1] > -0.03))]   # finger shadow: no table
    f["edges"] = edge_support(f, np.c_[tb, np.full(len(tb), TZ)])
    for k in range(10):
        tr.step(2.0 + k * 0.1, [dict(f)], R, cam="cam1", full_only=True)
    return tr.tracks[tid].estimate(3.0)[1][1], tr.stats
y_off, st_off = wrist_case(0.0)
y_on, st_on = wrist_case(0.5)
ok &= check("wrist_stale", abs(y_off) < 0.005 and abs(y_on - 0.025) < 0.005,
            f"track y off {y_off * 1e3:.1f} mm (partial {st_off.get('partial_dropped', 0)}, gated {st_off.get('wrist_gated', 0)}), "
            f"on {y_on * 1e3:.1f} mm (stale {st_on.get('wrist_stale', 0)})")
print("ALL OK" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
