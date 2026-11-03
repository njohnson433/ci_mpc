import os
import sys, json, collections; sys.path.insert(0, '.')
import numpy as np
from lcs import ObjectGeometry, quat_to_mat
from scene import make_object
run = sys.argv[1]
z = np.load(f'{run}/trace.npz'); t, p, ob, mode = z['t'], z['p'], z['obj'], z['mode']
g = ObjectGeometry(make_object(os.environ.get('OBJ', 'T'), float(os.environ.get('MASS', '0.05')))); R_EE = 0.0195
step = 5                                            # analyze at 200 Hz
gap = np.full(len(t), np.nan); loc = np.zeros((len(t), 3))
for i in range(0, len(t), step):
    R = quat_to_mat(ob[i, 3:7]); po = ob[i, 0:3]
    d, q, n = g.nearest_to_sphere(p[i], R, po)
    gap[i] = d - R_EE; loc[i] = R.T @ (q - po)      # contact point in the object frame
idx = np.arange(0, len(t), step)
inc = gap[idx] < 0.002                              # in contact (<= 2 mm)
# contact episodes
eps = []; s = None
for k, c in enumerate(inc):
    if c and s is None: s = k
    if (not c or k == len(inc) - 1) and s is not None:
        e = k; ii = idx[s:e+1]
        if t[ii[-1]] - t[ii[0]] > 0.05:
            L = loc[ii]; slide = np.abs(np.diff(L[:, :2], axis=0)).sum()
            # which face / how close to a face end at the end of the episode
            end_mode = mode[ii[-1]]; after = idx[min(e + 1, len(idx) - 1)]
            eps.append(dict(t0=t[ii[0]], t1=t[ii[-1]], dur=t[ii[-1]] - t[ii[0]], slide_mm=slide * 1000,
                            start=np.round(L[0, :2] * 1000), end=np.round(L[-1, :2] * 1000),
                            mode_at_end='c3' if end_mode == 0 else 'repos', mode_after='c3' if mode[after] == 0 else 'repos'))
        s = None
print(f"{len(eps)} contact episodes")
def face_end_dist(xy):
    # distance of an object-frame point to the nearest convex corner of the T outline (mm)
    corners = np.array([[-100, 75], [100, 75], [-100, 25], [100, 25], [-25, 25], [25, 25], [-25, -125], [25, -125]], float)
    return np.min(np.linalg.norm(corners - xy, axis=1))
lost = 0
for e in eps:
    lost_c3 = e['mode_at_end'] == 'c3' and e['mode_after'] == 'c3'
    near_corner = face_end_dist(e['end']) < 12
    if lost_c3 and near_corner: lost += 1
    print(f"  {e['t0']:6.2f}-{e['t1']:6.2f} s  dur {e['dur']:4.2f}  slide {e['slide_mm']:5.1f} mm  start {e['start']}  end {e['end']}"
          f"  corner-dist {face_end_dist(e['end']):5.1f} mm  ends in {e['mode_at_end']}->{e['mode_after']}"
          f"{'  <-- LOST AT CORNER' if lost_c3 and near_corner else ''}")
print(f"lost contact at a corner while still in C3: {lost}/{len(eps)}")
# decisiveness from the control log
L = [json.loads(l) for l in open(f'{run}/log.jsonl')]
m = [l['mode'] for l in L]; tt = np.array([l['t'] for l in L])
sw = [i for i in range(1, len(m)) if m[i] != m[i-1]]
segs = np.split(np.arange(len(m)), sw)
c3d = [tt[s[-1]] - tt[s[0]] + 0.07 for s in segs if m[s[0]] == 'c3']
rpd = [tt[s[-1]] - tt[s[0]] + 0.07 for s in segs if m[s[0]] == 'repos']
print(f"mode switches: {len(sw)} in {tt[-1]:.0f} s ({len(sw) / tt[-1] * 60:.0f}/min)")
print(f"C3 bursts: n {len(c3d)}, median {np.median(c3d):.2f} s, total {sum(c3d):.1f} s ({sum(c3d) / tt[-1] * 100:.0f} %)")
print(f"repos: n {len(rpd)}, median {np.median(rpd):.2f} s, total {sum(rpd):.1f} s")
print("switch reasons:", dict(collections.Counter(l['reason'] for l in L if l['reason'])))
