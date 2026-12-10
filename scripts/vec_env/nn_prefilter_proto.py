"""exact prefilter for episode_rules.nearest_neighbour: same result, fewer polygon distances (prototype, not wired in)."""
import glob, json, math, sys, time
import numpy as np
sys.path.insert(0, "/home/njohnson/wt_vecenv/ci_mpc_planner")
from ci_mpc_planner import episode_rules as ER
from ci_mpc_planner.s1_episode import planar_yaw

_R = {}
def radius(kind):                      # bounding circle about the body origin (rotation invariant)
    if kind not in _R:
        _R[kind] = max(math.hypot(abs(cx) + hx, abs(cy) + hy) for cx, cy, hx, hy in ER.rects(kind))
    return _R[kind]

def _rects_w(kind, pose):           # (polygon, centre, radius) per rect, world frame; polygons exactly as ER._polys
    polys = ER._polys(kind, pose)
    c, s_ = math.cos(pose[2]), math.sin(pose[2])
    return [(P, (pose[0] + c * cx - s_ * cy, pose[1] + s_ * cx + c * cy), math.hypot(hx, hy))
            for P, (cx, cy, hx, hy) in zip(polys, ER.rects(kind))]

def nn_fast2(i, kinds, poses):
    pi = poses[i]
    Ri = _rects_w(kinds[i], pi)
    cand = []
    for j in range(len(kinds)):
        if j == i:
            continue
        lbb = math.hypot(poses[j][0] - pi[0], poses[j][1] - pi[1]) - radius(kinds[i]) - radius(kinds[j])
        cand.append((lbb, j))
    cand.sort()
    best = math.inf
    for lbb, j in cand:
        if lbb - 1e-9 > best:
            break
        pairs = sorted((math.hypot(cb[0] - ca[0], cb[1] - ca[1]) - ra - rb, k, A, B)
                       for k, ((A, ca, ra), (B, cb, rb)) in enumerate((a, b) for a in Ri for b in _rects_w(kinds[j], poses[j])))
        for l, _, A, B in pairs:
            if l - 1e-9 > best:
                break
            best = min(best, ER._poly_dist(A, B))
    return best

def nn_fast(i, kinds, poses):
    pi = poses[i]
    lb = sorted(((math.hypot(poses[j][0] - pi[0], poses[j][1] - pi[1]) - radius(kinds[i]) - radius(kinds[j]), j)
                 for j in range(len(kinds)) if j != i))
    best = math.inf
    for l, j in lb:
        if l - 1e-9 > best:            # no polygon pair of body j can be closer than l: skip (exact)
            break
        best = min(best, ER.body_distance(kinds[i], pi, kinds[j], poses[j]))
    return best

runs = sorted(glob.glob(sys.argv[1] + "/**/traj.npz", recursive=True))[: int(sys.argv[2])]
nT = nF = 0; tS = tF = 0.0; ndiff = 0; ndiff2 = 0; tG = 0.0; rect_n = None
for f in runs:
    rc = json.load(open(f.replace("traj.npz", "run_config.json")))
    kinds = ["pin"] * 6
    rect_n = {k: len(ER.rects(k)) for k in set(kinds)}
    d = np.load(f)
    for row in d["pins"][::6]:                       # 10 Hz
        P = [np.array([r[0], r[1], planar_yaw(r[3:7])]) for r in row.astype(float)]
        for k in range(len(kinds)):
            t0 = time.perf_counter(); a = ER.nearest_neighbour(k, kinds, P); t1 = time.perf_counter()
            b = nn_fast(k, kinds, P); t2 = time.perf_counter()
            c2 = nn_fast2(k, kinds, P); t3 = time.perf_counter()
            tS += t1 - t0; tF += t2 - t1; tG += t3 - t2; nT += 1; ndiff += (a != b); ndiff2 += (a != c2)
print(f"rects per kind {rect_n}; {nT} calls from {len(runs)} runs; bit-different results: {ndiff}")
print(f"current {1e6*tS/nT:.0f} us/call, prefiltered {1e6*tF/nT:.0f} us/call, speed-up {tS/tF:.1f}x")
print(f"rect-level prefilter: {1e6*tG/nT:.0f} us/call, speed-up {tS/tG:.1f}x, bit-different {ndiff2}")
