"""Fine pin poses from wrist-Gemini depth (pin sorting, 2026-11-17). ZED gives coarse poses (pin_detect_zed.py), the
wrist cameras refine them when the tool is close (user plan): at 0.2-0.3 m their depth resolves the 10 mm heads.

fit(points_base, table_z, priors): points between 2.5 and 13 mm above the table near the priors -> EM: each point goes
to the pin whose CAD surface it is closest to (signed distance of head box U shank cylinder), then every pin's
(x, y, yaw) minimises a robust (soft-L1) surface distance of its points. The shank side is fixed by the prior (the
ZED gets it right); a pin with too few points keeps its prior and is flagged.

Pose convention = objects.make_object("pin"): +x towards the head, head centre +6 mm, shank centre -13.5 mm, axis at
table + 5 mm. Pure numpy / scipy.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares

HEAD_C, HEAD_H = 0.006, np.array([0.010, 0.005, 0.005])
SHANK_X0, SHANK_X1, SHANK_R = -0.023, -0.004, 0.004      # shank cylinder along x (end chamfer / taper ignored)
H_AX = 0.005


def to_local(P, pose, table_z):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    d = P[:, :2] - [x, y]
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], P[:, 2] - table_z - H_AX], 1)


def sdf_local(L):
    """Signed distance to the pin (union of the head box and the shank cylinder), pin frame."""
    q = np.abs(L - [HEAD_C, 0, 0]) - HEAD_H
    d_box = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)
    r = np.hypot(L[:, 1], L[:, 2]) - SHANK_R
    xm = 0.5 * (SHANK_X0 + SHANK_X1)
    ax = np.abs(L[:, 0] - xm) - 0.5 * (SHANK_X1 - SHANK_X0)
    w = np.stack([r, ax], 1)
    d_cyl = np.linalg.norm(np.maximum(w, 0), axis=1) + np.minimum(w.max(1), 0)
    return np.minimum(d_box, d_cyl)


def mask_tool(P, T_base_flange, tip_flange, axis_flange, radius, margin=0.003, past_tip=0.003):
    """Drop points of the held tool (tool_tip.yaml from tool_tip_calib.py / tool_tip_zed.py): within radius + margin of
    its axis, from the fingertips down to past_tip beyond the tip. In contact the tip sits in the pins' height band."""
    R, o = T_base_flange[:3, :3], T_base_flange[:3, 3]
    tip = R @ np.asarray(tip_flange) + o
    a = R @ np.asarray(axis_flange)
    v = P - tip
    t = v @ a                                              # <= 0 above the tip (axis points towards the tip)
    d = np.linalg.norm(v - np.outer(t, a), axis=1)
    return P[~((d < radius + margin) & (t < past_tip))]


def select(P, table_z, lo=0.0025, hi=0.013):
    z = P[:, 2] - table_z
    return P[(z > lo) & (z < hi)]


def fit(P, table_z, priors, iters=4, gate=0.02, min_pts=40, f_scale=0.001, yaw_gate=math.radians(25)):
    """P: (N, 3) base-frame points (any cameras). priors: list of (x, y, yaw). Returns (poses, info per pin)."""
    poses = [np.asarray(p, float).copy() for p in priors]
    Q = select(P, table_z)
    info = [dict(n=0, rms=np.nan, refined=False) for _ in poses]
    if len(Q) == 0:
        return poses, info
    for _ in range(iters):
        D = np.stack([sdf_local(to_local(Q, p, table_z), ) for p in poses], 1)   # (N, pins)
        own = np.argmin(np.abs(D), 1)
        dmin = np.abs(D[np.arange(len(Q)), own])
        for k, p0 in enumerate(poses):
            S = Q[(own == k) & (dmin < gate)]
            info[k]["n"] = len(S)
            if len(S) < min_pts:
                continue
            prior = np.asarray(priors[k], float)

            def res(z, S=S):
                pose = (z[0], z[1], z[2])
                return sdf_local(to_local(S, pose, table_z))
            sol = least_squares(res, p0, loss="soft_l1", f_scale=f_scale, x_scale=[0.005, 0.005, 0.1])
            dyaw = (sol.x[2] - prior[2] + math.pi) % (2 * math.pi) - math.pi
            if abs(dyaw) > yaw_gate or np.linalg.norm(sol.x[:2] - prior[:2]) > 0.025:
                continue                                   # implausible jump from the ZED prior: keep the old pose
            poses[k] = sol.x
            r = res(sol.x)
            info[k].update(rms=float(np.sqrt(np.mean(np.minimum(np.abs(r), 0.003) ** 2))), refined=True)
    return poses, info


# ----------------------------------------------------------------------------------------------- synthetic ray casting
def raycast_pins(T_bc, K, wh, poses, table_z, noise_px=0.08, baseline=0.018, rng=None):
    """Depth image [m] of pins (head box + shank cylinder) on the table plane, camera T_bc (base <- optical)."""
    w, h = wh
    fx, fy, cx, cy = K
    vv, uu = np.mgrid[0:h, 0:w]
    D = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu, float)], -1).reshape(-1, 3) @ T_bc[:3, :3].T
    o = T_bc[:3, 3]
    best = (table_z - o[2]) / D[:, 2]
    best[best <= 0] = np.inf
    for pose in poses:
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        po = np.array([x, y, table_z + H_AX])
        ol, Dl = (o - po) @ R, D @ R                          # pin-local ray
        lo, hi = np.array([HEAD_C, 0, 0]) - HEAD_H, np.array([HEAD_C, 0, 0]) + HEAD_H
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (lo - ol) / Dl, (hi - ol) / Dl
        tn, tf = np.nanmax(np.minimum(t1, t2), 1), np.nanmin(np.maximum(t1, t2), 1)
        hit = (tn < tf) & (tn > 0)
        best[hit] = np.minimum(best[hit], tn[hit])
        A = Dl[:, 1] ** 2 + Dl[:, 2] ** 2                     # cylinder along local x
        B = 2 * (ol[1] * Dl[:, 1] + ol[2] * Dl[:, 2])
        C = ol[1] ** 2 + ol[2] ** 2 - SHANK_R ** 2
        disc = B * B - 4 * A * C
        ok = disc > 0
        t = np.full(len(D), np.inf)
        t[ok] = (-B[ok] - np.sqrt(disc[ok])) / (2 * A[ok])
        xl = ol[0] + t * Dl[:, 0]
        t[(xl < SHANK_X0) | (xl > SHANK_X1) | (t <= 0)] = np.inf
        best = np.minimum(best, t)
    z = best.reshape(h, w)
    z[~np.isfinite(z)] = 0
    if rng is not None:
        sig = z ** 2 * noise_px / (fx * baseline)
        z = np.where(z > 0, z + rng.normal(size=z.shape) * sig, 0)
        z = np.round(z * 1000) / 1000
    return z
