#!/usr/bin/env python3
"""Seeded layouts of the S1 object set (2026-12-08): 20 per object and task, identical for every method (paired).

    python3 scripts/isaac/object_set_scenes.py --dump layouts.json [--plot dir]

arrange(name, seed)  -> dict(start=(x, y, yaw), goal=(x, y, yaw)): one object, pushed to a pose (paper "arranging":
                        5 mm and 0.1 rad). Goal distance U[5, 15] cm, yaw change U[-90, 90] deg.
declutter(name, seed) -> dict(poses=[(x, y, yaw)] * N): N in {4..8} (fewer if they do not fit) touching copies of
                        the object (gap 1-2 mm to the one it is placed against, >= 1 mm to all others), packed outward
                        from the middle of the region (paper "decluttering": push apart until each can be grasped).
Constraints (both): every footprint inside REGION (= push_c3plus --declutter-region default), centre 0.32-0.70 m from the
robot base, clear of the pusher's start point (0.38, 0) by 3 cm. Footprints are the TRUE shapes (2D hulls of the collision
pieces for mesh objects, the primitives otherwise), so the bodies never start interpenetrating in Isaac.
Seeds: numpy default_rng(crc32(f"{task}:{name}:{seed}")) - independent of object order and of the other tasks.
"""
import argparse
import json
import math
import os
import sys
import zlib

import numpy as np
from scipy.spatial import ConvexHull

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "ci_mpc_planner"))
from ci_mpc_planner import declutter as DC  # noqa: E402
from ci_mpc_planner.c3plus import object_set as OS  # noqa: E402

REGION = (0.30, 0.70, -0.30, 0.30)
R_BASE = (0.32, 0.70)
EE_START, EE_CLEAR = (0.38, 0.0), 0.03
N_SEEDS = 20
# declutter layouts with more than this share of objects graspable at the start are redrawn (the task must need pushes;
# 2026-12-08: T / H chains otherwise started mostly graspable). Grasp rule = declutter generic shape (object_set).
MAX_START_GRASPABLE = 0.5
_FP = {}


def footprint(name):
    """true top-down footprint: list of convex polygons (k, 2) in the object frame."""
    if name not in _FP:
        M = OS.collision_meshes(name)
        if M is None:
            polys = [DC.rect(cx, cy, hx, hy, 0.0) for cx, cy, hx, hy in OS.footprint_rects(name)]
            if OS.spec(name).parts[0].kind == "cylinder":          # (no primitive cylinder objects in the set today)
                p = OS.spec(name).parts[0]
                t = np.linspace(0, 2 * math.pi, 24, endpoint=False)
                polys = [np.c_[p.pos[0] + p.size[0] * np.cos(t), p.pos[1] + p.size[0] * np.sin(t)]]
        else:
            polys = []
            for V, _ in M:
                P = V[:, :2]
                polys.append(P[ConvexHull(P).vertices])
        _FP[name] = polys
    return _FP[name]


def place(name, pose):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    return [P @ R.T + [x, y] for P in footprint(name)]


def _pad(polys):
    V = max(len(P) for P in polys)
    return np.stack([np.vstack([P, np.repeat(P[-1:], V - len(P), 0)]) for P in polys])


def gap(A, B):
    """min distance between two placed footprints (lists of convex polygons; 0 if any pair overlaps). Batched SAT +
    vertex-to-edge distances over all piece pairs (padded vertices = zero-length edges: never separating, harmless)."""
    A, B = _pad(A), _pad(B)                                   # (M, V, 2), (K, W, 2)

    def normals(P):
        e = np.roll(P, -1, axis=1) - P
        return np.stack([-e[..., 1], e[..., 0]], -1)
    sep = np.zeros((len(A), len(B)), bool)
    NA, NB = normals(A), normals(B)                           # (M, V, 2), (K, W, 2)
    # axes of A: project A on its own axes and B on A's axes
    pA = np.einsum("mud,mvd->muv", NA, A)                     # (M, U, V)
    pBA = np.einsum("mud,kvd->mkuv", NA, B)                   # (M, K, U, W)
    sep |= ((pA.max(-1)[:, None] < pBA.min(-1)) | (pBA.max(-1) < pA.min(-1)[:, None])).any(-1)
    pB = np.einsum("kud,kvd->kuv", NB, B)                     # (K, U, W)
    pAB = np.einsum("kud,mvd->mkuv", NB, A)                   # (M, K, U, V)
    sep |= ((pB.max(-1)[None] < pAB.min(-1)) | (pAB.max(-1) < pB.min(-1)[None])).any(-1)
    if not sep.all():
        return 0.0

    def vert_seg(P, Q):                                       # (M, K): vertices of P to edges of Q
        a = Q[None, :, None, :, :]                            # (1, K, 1, W, 2)
        ab = (np.roll(Q, -1, axis=1) - Q)[None, :, None]      # (1, K, 1, W, 2)
        pv = P[:, None, :, None, :]                           # (M, 1, V, 1, 2)
        t = np.clip(((pv - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-18), 0, 1)
        return np.linalg.norm(pv - (a + t[..., None] * ab), axis=-1).min(axis=(2, 3))
    return float(min(vert_seg(A, B).min(), vert_seg(B, A).min()))


def inside(A):
    P = np.vstack(A)
    return (P[:, 0].min() >= REGION[0] and P[:, 0].max() <= REGION[1] and P[:, 1].min() >= REGION[2]
            and P[:, 1].max() <= REGION[3])


def pose_ok(name, pose):
    A = place(name, pose)
    r = math.hypot(pose[0], pose[1])
    if not (inside(A) and R_BASE[0] <= r <= R_BASE[1]):
        return False
    ee = np.array(EE_START)
    return all(DC.poly_dist(P, DC.rect(ee[0], ee[1], EE_CLEAR, EE_CLEAR, 0.0)) > 0 for P in A)


def start_graspable(name, poses):
    DC.set_shape_object("pin" if name == "pin" else "os_" + name)
    try:
        ok = DC.graspable([np.asarray(p, float) for p in poses], DC.Gripper(margin=0.012))
    finally:
        DC.set_shape(None)
    return sum(ok) / len(ok)


def rng(task, name, seed):
    return np.random.default_rng(zlib.crc32(f"{task}:{name}:{seed}".encode()))


def arrange(name, seed):
    g = rng("arrange", name, seed)
    for _ in range(20000):
        s = (g.uniform(*REGION[:2]), g.uniform(*REGION[2:]), g.uniform(-math.pi, math.pi))
        if not pose_ok(name, s):
            continue
        d, th, dy = g.uniform(0.05, 0.15), g.uniform(-math.pi, math.pi), g.uniform(-math.pi / 2, math.pi / 2)
        t = (s[0] + d * math.cos(th), s[1] + d * math.sin(th), math.atan2(math.sin(s[2] + dy), math.cos(s[2] + dy)))
        if pose_ok(name, t):
            return dict(start=[round(v, 5) for v in s], goal=[round(v, 5) for v in t], dist=round(d, 4),
                        dyaw=round(dy, 4))
    raise RuntimeError(f"arrange {name} s{seed}: no layout")


def declutter(name, seed, gap_lo=0.001, gap_hi=0.002):
    g = rng("declutter", name, seed)
    n_req = int(g.integers(4, 9))
    for attempt in range(3000):
        c0 = (0.52 + g.uniform(-0.03, 0.03), g.uniform(-0.05, 0.05), g.uniform(-math.pi, math.pi))
        if not pose_ok(name, c0):
            continue
        poses, placed = [c0], [place(name, c0)]
        fails = 0
        while len(poses) < n_req and fails < 300:
            j = int(g.integers(len(poses)))
            phi, yaw = g.uniform(-math.pi, math.pi), g.uniform(-math.pi, math.pi)
            u = np.array([math.cos(phi), math.sin(phi)])
            lo, hi = 0.0, 0.6
            pj = np.array(poses[j][:2])
            # bisection on the distance along u until the gap to object j is in [gap_lo, gap_hi]
            q = None
            for _ in range(40):
                mid = (lo + hi) / 2
                cand = (pj[0] + mid * u[0], pj[1] + mid * u[1], yaw)
                gj = gap(place(name, cand), placed[j])
                if gj < gap_lo:
                    lo = mid
                elif gj > gap_hi:
                    hi = mid
                else:
                    q = cand
                    break
            if q is None or not pose_ok(name, q):
                fails += 1
                continue
            A = place(name, q)
            if any(gap(A, B) < gap_lo for k, B in enumerate(placed) if k != j):
                fails += 1
                continue
            poses.append(q)
            placed.append(A)
        if len(poses) >= 4:
            frac = start_graspable(name, poses)
            if frac > MAX_START_GRASPABLE:
                continue
            return dict(n_requested=n_req, poses=[[round(v, 5) for v in p] for p in poses],
                        start_graspable=round(frac, 3))
    raise RuntimeError(f"declutter {name} s{seed}: no layout (>= 4 objects, <= {MAX_START_GRASPABLE} graspable)")


def layouts(names=None, seeds=range(N_SEEDS)):
    out = {}
    for n in names or OS.NAMES:
        out[n] = dict(arrange=[arrange(n, s) for s in seeds], declutter=[declutter(n, s) for s in seeds])
    return out


def plot(L, d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(d, exist_ok=True)
    for n, T in L.items():
        fig, axs = plt.subplots(4, 10, figsize=(25, 11))
        for k, ax in enumerate(axs.flat):
            ax.set_aspect("equal")
            ax.set_xlim(REGION[0] - 0.02, REGION[1] + 0.02)
            ax.set_ylim(REGION[2] - 0.02, REGION[3] + 0.02)
            ax.add_patch(plt.Rectangle((REGION[0], REGION[2]), REGION[1] - REGION[0], REGION[3] - REGION[2], fill=False,
                                       ls=":"))
            ax.plot(*EE_START, "k+")
            ax.set_xticks([])
            ax.set_yticks([])
            if k < 20:
                a = T["arrange"][k]
                for P in place(n, a["start"]):
                    ax.fill(*P.T, color="tab:blue", alpha=0.6)
                for P in place(n, a["goal"]):
                    ax.fill(*P.T, color="tab:green", alpha=0.35)
                ax.set_title(f"arr s{k}", fontsize=7)
            else:
                dd = T["declutter"][k - 20]
                for i, p in enumerate(dd["poses"]):
                    for P in place(n, p):
                        ax.fill(*P.T, color="tab:orange" if i else "tab:red", alpha=0.6)
                ax.set_title(f"dec s{k - 20} N{len(dd['poses'])}", fontsize=7)
        fig.suptitle(n)
        fig.tight_layout()
        fig.savefig(os.path.join(d, f"{n}.png"), dpi=60)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="")
    ap.add_argument("--plot", default="")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    L = layouts(a.only)
    for n, T in L.items():
        Ns = [len(d["poses"]) for d in T["declutter"]]
        print(f"{n:10s} arrange dist {np.mean([x['dist'] for x in T['arrange']]) * 100:.1f} cm mean; declutter N "
              f"{min(Ns)}-{max(Ns)} (mean {np.mean(Ns):.1f}; requested mean "
              f"{np.mean([d['n_requested'] for d in T['declutter']]):.1f})")
    if a.dump:
        json.dump(L, open(a.dump, "w"), indent=0)
    if a.plot:
        plot(L, a.plot)


if __name__ == "__main__":
    main()
