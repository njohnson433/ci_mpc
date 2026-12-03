"""(src-mel 2026-12-03) Friction-magnitude-free quasi-static model: centre of friction (COF) at x_c on the pin axis, limit-surface radius c.
(a) LORO fixed (x_c, c); (b) CAUSAL online estimate per run: (x_c, c) chosen by the squared error of the run's EARLIER
push/still windows (earlier pushes only), prior = nominal (0, c0) until >= 3 earlier push windows. Single process."""
import sys, os, json, math, numpy as np
sys.path.insert(0, '/home/njohnson/franka_ros2_ws/src/ci_mpc/scripts/real'); sys.path.insert(0, '/home/njohnson/franka_ros2_ws/src/ci_mpc/ci_mpc_planner')
import clean_model_eval as M, contact_bias as CB
S = sys.argv[1]   # dir with clean_fg.json (clean_pushes.py --fg) and eval_s2.json (clean_model_eval.py --lcs-grid)
rows = [r for r in json.load(open(S + '/clean_fg.json')) if r['lab'] in ('push', 'still')]
d = json.load(open(S + '/eval_s2.json'))
T = np.array(d['target']); runs = np.array(d['runs']); pushes = np.array(d['pushes']); ip = np.array(d['ispush'])
W = []
for r in rows:
    z = np.load(r['pd'] + '/traj.npz', allow_pickle=True); P = np.c_[z['obj'][:, :2], np.unwrap(z['yaw'])]; E = z['ee'].astype(float)
    i = r['i']; o = P[i]; tip = E[i:i + 7].copy()
    g0, n0 = CB.gap_and_normal(tip[0, :2], tuple(map(float, o)))
    tip[:, :2] += max(0.0, -g0) * n0                     # de-penetrated (step 2)
    W.append((o, tip))

def step(pose, t0, t1, xc, c, mu=0.2):
    th = dict(dr=0.0, dw=0.0, dl=0.0)
    g, dd, n_out = M.gap_normal(t1, pose, th)
    if g > 0: return pose
    dv = t1 - t0; n_in = -n_out
    if dv @ n_in <= 0: return pose
    cpt = t1 - dd * n_out
    cs, sn = math.cos(pose[2]), math.sin(pose[2]); Rw = np.array([[cs, -sn], [sn, cs]])
    pb = Rw.T @ (cpt - pose[:2]) - np.array([xc, 0.0])   # contact point relative to the COF
    nb = Rw.T @ n_in; tb = np.array([-nb[1], nb[0]]); vb = Rw.T @ dv
    A = np.diag([1.0, 1.0, 1.0 / c ** 2]); Jc = np.array([[1.0, 0.0, -pb[1]], [0.0, 1.0, pb[0]]])
    f = np.linalg.solve(Jc @ A @ Jc.T, vb); fn, ft = f @ nb, f @ tb
    if fn > 0 and abs(ft) <= mu * fn: V = A @ Jc.T @ f
    else:
        fe = nb + math.copysign(mu, ft) * tb; Ve = A @ Jc.T @ fe; vn = (Jc @ Ve) @ nb
        if vn <= 1e-12: return pose
        V = Ve * ((vb @ nb) / vn)
    vo = V[:2] + np.array([0.0, -V[2] * xc])            # origin velocity = v_cof + w x (origin - cof), origin - cof = (-xc, 0)
    p = pose.copy(); p[:2] += Rw @ vo; p[2] += V[2]; return p

def pred(xc, c):
    out = []
    for o, tip in W:
        p = o.copy()
        for j in range(6): p = step(p, tip[j, :2], tip[j + 1, :2], xc, c)
        out.append(p - o)
    return np.array(out)

c0 = M.c_ls(0, 0)
XC = [-0.006, -0.003, 0.0, 0.003, 0.006, 0.009]
CS = [0.4, 0.6, 1.0, 1.6, 2.5]
G = {(xc, cs): pred(xc, cs * c0) for xc in XC for cs in CS}
E = {k: M.err(v, T) for k, v in G.items()}
base = E[(0.0, 1.0)]
def rep(name, e):
    dp = M.boot((e - base)[ip], pushes[ip]); da = M.boot(e - base, pushes)
    print(f"{name:34s} push {e[ip].mean():5.1f} still {e[~ip].mean():4.2f} all {e.mean():4.2f} | vs qs_nopen push {dp[0]:+5.1f} [{dp[1]:+.1f}, {dp[2]:+.1f}]; all {da[0]:+.2f} [{da[1]:+.2f}, {da[2]:+.2f}]")
rep("qs_nopen (x_c 0, c0)", base)
for k in sorted(E, key=lambda k: E[k].sum())[:5]:
    rep(f"in-sample x_c {1e3*k[0]:+.0f} mm c x{k[1]}", E[k])
# LORO
e_l = np.zeros(len(W)); pk = {}
for r in np.unique(runs):
    tr = runs != r; k = min(E, key=lambda k: E[k][tr].sum()); e_l[runs == r] = E[k][runs == r]; pk[r] = k
rep("LORO (x_c, c)", e_l); print("  picks", sorted(set(pk.values())))
# causal online per run: choose (x_c, c) on earlier pushes of the same run
pn = np.array([int(p.rsplit('_', 1)[-1]) for p in pushes])
e_c = np.zeros(len(W)); used = 0
for k_ in range(len(W)):
    prev = (runs == runs[k_]) & (pn < pn[k_])
    if (prev & ip).sum() >= 3:
        best = min(E, key=lambda k: E[k][prev].sum() + 1e-9 * abs(k[0]))
        used += 1
    else:
        best = (0.0, 1.0)
    e_c[k_] = E[best][k_]
rep("causal online (earlier pushes)", e_c); print(f"  adapted in {used}/{len(W)} windows")
