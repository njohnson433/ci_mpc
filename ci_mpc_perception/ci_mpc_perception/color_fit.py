"""Box pose from a static camera's COLOUR image (src-eb, 2026-11-17).

Real c3push_0942-1013: with the pusher at the cube the ZED depth fit failed (fits rejected as slivers, track frozen 1-4 s,
2-4 cm off), while the colour image still showed the cube clearly (bright red on a white table). Offline on the c3push_1013
bag (scripts/real/seg2d_proto.py): a colour fit in 379 / 379 ZED frames incl. 72 / 72 contact frames, 2.7 mm median from
the accepted depth fits with the pusher away (yaw 8-12 deg apart, unresolved which is right).

Method: colour mask (HSV range, holes such as a drawn arrow closed) -> the connected component nearest the predicted box ->
pose (x, y, yaw) on the table whose projected box outline (8 corners, convex hull) best matches the mask: mask pixels outside
the outline cost 1, outline pixels that are not mask cost w_in < 1 (fingers / cables may cover the box). Nelder-Mead from the
track's prediction, a few yaw starts (90 deg symmetry). ~13 ms per 640x360 frame (1 core)."""
import math

import cv2
import numpy as np
from scipy.optimize import minimize

HUES = {"red": [(0, 10), (170, 180)], "green": [(40, 85)], "blue": [(100, 130)], "yellow": [(20, 35)]}


def color_mask(bgr, color="red", s_min=110, v_min=60, close=7):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h = hsv[..., 0]
    m = np.zeros(h.shape, bool)
    for lo, hi in HUES[color]:
        m |= (h >= lo) & (h < hi)
    m = (m & (hsv[..., 1] > s_min) & (hsv[..., 2] > v_min)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if close:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
    return m


def box_corners(x, y, yaw, L, W, z0, z1):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[x + c * a - s * b, y + s * a + c * b, z] for a in (-L / 2, L / 2) for b in (-W / 2, W / 2)
                     for z in (z0, z1)])


def project(P, T_wc, K):
    pc = (np.asarray(P, float) - T_wc[:3, 3]) @ T_wc[:3, :3]
    return np.stack([K[0] * pc[:, 0] / pc[:, 2] + K[2], K[1] * pc[:, 1] / pc[:, 2] + K[3]], 1)


def occluder_mask(depth, T_wc, K, init, size, z0, z1, margin=0.012):
    """Pixels where something is IN FRONT of the box (the hand passing between the camera and the box, c3push_1045
    retreats): the pixel's 3D point (depth in m, same pixel grid as the colour image) is closer than the box centre, above
    the table (z > z0 + margin) and outside the box volume dilated by margin (so neither the table in front of the box
    nor the box's own near faces count)."""
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w]
    z = depth
    P = np.stack([(u - K[2]) * z / K[0], (v - K[3]) * z / K[1], z], -1) @ T_wc[:3, :3].T + T_wc[:3, 3]
    c = np.array([init[0], init[1], (z0 + z1) / 2])
    d_box = float(((c - T_wc[:3, 3]) @ T_wc[:3, :3])[2])
    ca, sa = math.cos(init[2]), math.sin(init[2])
    dx, dy = P[..., 0] - init[0], P[..., 1] - init[1]
    lx, ly = ca * dx + sa * dy, -sa * dx + ca * dy
    inside = (np.abs(lx) < size[0] / 2 + margin) & (np.abs(ly) < size[1] / 2 + margin) & (P[..., 2] < z1 + margin)
    return (z > 0.05) & (z < d_box) & (P[..., 2] > z0 + margin) & ~inside


def fit_box_2d(mask, T_wc, K, init, size, z0, z1, w_in=0.3, min_px=40, max_jump_px=80,
               yaw_starts_deg=(-20, 0, 20, 40), occ=None, w_prior=0.0):
    """mask: HxW uint8/bool; init (x, y, yaw); size (L, W); z0 table, z1 box top (base z).
    occ: HxW bool, pixels hidden by something in front (occluder_mask): outline pixels there are not penalised.
    w_prior: cost per metre of distance from init (keeps a mostly hidden box from sliding onto its visible part).
    Returns dict(xy, yaw, cost, n_px, occ_frac) or None (no component near the prediction)."""
    mask = np.asarray(mask, np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return None
    uv0 = project([[init[0], init[1], (z0 + z1) / 2]], T_wc, K)[0]
    d = [np.linalg.norm(cen[i] - uv0) if st[i, 4] >= min_px else np.inf for i in range(1, n)]
    k = 1 + int(np.argmin(d))
    if not np.isfinite(d[k - 1]) or d[k - 1] > max_jump_px:
        return None
    # a finger / cable across the box splits its mask: merge every component whose centre is as close to the prediction
    # as the nearest one's + 40 px (two halves of one box), each >= min_px / 2
    keep = [i for i in range(1, n) if st[i, 4] >= min_px / 2 and np.linalg.norm(cen[i] - uv0) <= d[k - 1] + 40]
    x0 = min(st[i, 0] for i in keep); y0 = min(st[i, 1] for i in keep)
    x1 = max(st[i, 0] + st[i, 2] for i in keep); y1 = max(st[i, 1] + st[i, 3] for i in keep)
    pad = 25
    u0, v0 = max(0, x0 - pad), max(0, y0 - pad)
    m = np.isin(lab[v0:y1 + pad, u0:x1 + pad], keep)
    # a box-coloured pixel is the box, never an occluder (the occluder test uses the predicted pose, which can be off)
    vis = ~(occ[v0:y1 + pad, u0:x1 + pad] & ~(mask[v0:y1 + pad, u0:x1 + pad] > 0)) if occ is not None else np.ones(m.shape, bool)
    off = np.array([u0, v0], float)
    n_m = max(1, int(m.sum()))
    L, W = size

    def cost(p):
        uv = project(box_corners(p[0], p[1], p[2], L, W, z0, z1), T_wc, K) - off
        s = np.zeros(m.shape, np.uint8)
        cv2.fillConvexPoly(s, cv2.convexHull(np.round(uv).astype(np.int32)), 1)
        s = s.astype(bool)
        return ((np.count_nonzero(m & ~s) + w_in * np.count_nonzero(s & ~m & vis)) / n_m
                + w_prior * float(np.hypot(p[0] - init[0], p[1] - init[1])))

    best = None
    for dy in np.radians(yaw_starts_deg):
        p0 = np.array([init[0], init[1], init[2] + dy], float)
        r = minimize(cost, p0, method="Nelder-Mead",
                     options=dict(xatol=2e-4, fatol=1e-4,
                                  initial_simplex=[p0, p0 + [0.01, 0, 0], p0 + [0, 0.01, 0], p0 + [0, 0, math.radians(8)]]))
        if best is None or r.fun < best.fun:
            best = r
    yaw = (best.x[2] + math.pi / 4) % (math.pi / 2) - math.pi / 4
    uvb = project(box_corners(best.x[0], best.x[1], best.x[2], L, W, z0, z1), T_wc, K) - off
    sb = np.zeros(m.shape, np.uint8)
    cv2.fillConvexPoly(sb, cv2.convexHull(np.round(uvb).astype(np.int32)), 1)
    sil_px = max(1, int(np.count_nonzero(sb)))
    occ_frac = float(np.count_nonzero(sb.astype(bool) & ~vis) / sil_px)
    n_px = int(sum(st[i, 4] for i in keep))
    return dict(xy=np.array(best.x[:2]), yaw=float(yaw), cost=float(best.fun), n_px=n_px, occ_frac=occ_frac,
                vis_frac=float(min(1.0, n_px / sil_px)))


def top_face_points(xy, yaw, size, top, step=0.004):
    """Synthetic top-face points for the tracker's footprint association (Tracker._inside)."""
    L, W = size
    u, v = np.meshgrid(np.arange(-L / 2 + step / 2, L / 2, step), np.arange(-W / 2 + step / 2, W / 2, step))
    c, s = math.cos(yaw), math.sin(yaw)
    x = xy[0] + c * u.ravel() - s * v.ravel()
    y = xy[1] + s * u.ravel() + c * v.ravel()
    return np.stack([x, y, np.full(x.size, top)], 1)
