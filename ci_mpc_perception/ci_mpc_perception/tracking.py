"""Object tracking core for perception stage 3b (2026-11-13): depth images of several cameras -> planar object tracks
(x, y, yaw, velocities, top-face extents) for the C3+ push planner. Pure numpy / scipy / cv2 (no ROS), so it can be
tested offline; the ROS node is object_tracker.py.

Per camera frame:
  1. back-project the valid depth pixels (every `stride`-th) into the base frame with the camera pose at the image
     stamp (wrist cameras: FK + mount; static cameras: fixed extrinsics);
  2. keep points above the table (z in [table_z + z_min, table_z + z_max]) inside the table's xy extent, minus the
     robot (hand housing + closed fingers + bracket, as boxes / a cylinder in the hand frame, plus a margin);
  3. cluster on a 2D xy occupancy grid (connected components);
  4. per cluster, a box fit of the top face (points within `top_band` of its 98th height percentile): centre, yaw
     (mod 90 deg) and xy extents from the minimum-area rectangle. With a size prior (the track's extents, median of
     unoccluded views per camera), an axis seen shorter than the prior is anchored at the edge this camera sees
     table beyond (the real edge), not centred, so a partly hidden top face does not pull the centre.
Measurements of all cameras feed one constant-velocity Kalman filter per track (x, y, yaw, vx, vy, wz). Measurements
arrive late and out of order across cameras (render + depth latency), so the filter keeps a short window of
uncommitted measurements and replays them in stamp order whenever it is read.
Assumes objects lie flat (yaw only) and are box-like (stage 3b-1: boxes; meshes come with 3b-2).
"""
import math
import os

import cv2
import numpy as np
from scipy import ndimage


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def backproject(depth_m, K, T_wc, stride=2):
    """depth image [m] (0 = invalid), intrinsics (fx, fy, cx, cy), 4x4 camera-in-world -> (N, 3) world points."""
    z = depth_m[::stride, ::stride]
    vv, uu = np.mgrid[0:depth_m.shape[0]:stride, 0:depth_m.shape[1]:stride]
    ok = np.isfinite(z) & (z > 0)
    z, uu, vv = z[ok], uu[ok], vv[ok]
    fx, fy, cx, cy = K
    pc = np.stack([(uu - cx) * z / fx, (vv - cy) * z / fy, z], axis=1)
    return pc @ T_wc[:3, :3].T + T_wc[:3, 3]


# robot parts in the hand frame (fr3_hand, spacer URDF): (lo, hi) boxes; housing ends ~55 mm above the fingertips
HAND_BOXES = [((-0.045, -0.110, -0.075), (0.045, 0.110, 0.062)),     # hand housing + flange / link8
              ((-0.016, -0.026, 0.055), (0.016, 0.026, 0.120))]     # closed fingers (pads x +-8.8, y +-15.2 mm)
BRACKET = (0.16, -0.075, 0.05)                                       # cylinder r, z range around the hand z axis


def robot_mask(P, T_hand, margin=0.008):
    """True for points on the hand / fingers / camera bracket (T_hand = 4x4 hand-in-world)."""
    ph = (P - T_hand[:3, 3]) @ T_hand[:3, :3]
    m = np.zeros(len(P), bool)
    for lo, hi in HAND_BOXES:
        m |= np.all((ph > np.array(lo) - margin) & (ph < np.array(hi) + margin), axis=1)
    r, z0, z1 = BRACKET
    m |= (np.hypot(ph[:, 0], ph[:, 1]) < r + margin) & (ph[:, 2] > z0 - margin) & (ph[:, 2] < z1 + margin)
    return m


def capsule_mask(P, capsules):
    """True for points within r of any segment (p0, p1, r): the arm links (smoke 3, 2026-11-13: the wrist / forearm came
    within 15 cm of the table on far reaches and a hidden box track latched onto them, 30 cm off)."""
    m = np.zeros(len(P), bool)
    for p0, p1, r in capsules:
        d = np.asarray(p1) - np.asarray(p0)
        L2 = float(d @ d)
        s = np.clip(((P - p0) @ d) / L2, 0.0, 1.0) if L2 > 1e-12 else np.zeros(len(P))
        m |= np.linalg.norm(P - (np.asarray(p0) + s[:, None] * d), axis=1) < r
    return m


def object_points(P, table_z, table_lo, table_hi, T_hand=None, z_min=0.010, z_max=0.15, capsules=None):
    keep = ((P[:, 2] > table_z + z_min) & (P[:, 2] < table_z + z_max) & (P[:, 0] > table_lo[0]) & (P[:, 0] < table_hi[0])
            & (P[:, 1] > table_lo[1]) & (P[:, 1] < table_hi[1]))
    P = P[keep]
    if T_hand is not None and len(P):
        P = P[~robot_mask(P, T_hand)]
    if capsules and len(P):
        P = P[~capsule_mask(P, capsules)]
    return P


def clusters(P, cell=0.004, min_points=40, close_iter=3):
    """Connected components on an xy occupancy grid -> list of point arrays. close_iter closes gaps up to
    ~2 x close_iter cells (24 mm): the fingers hide a strip of the top face from the wrist cameras, which split the box
    into two clusters / tracks (smoke 2026-11-13)."""
    if len(P) < min_points:
        return []
    lo = P[:, :2].min(axis=0)
    ij = np.floor((P[:, :2] - lo) / cell).astype(int)
    grid = np.zeros(ij.max(axis=0) + 1, bool)
    grid[ij[:, 0], ij[:, 1]] = True
    grid = np.pad(grid, close_iter)
    grid = ndimage.binary_closing(grid, structure=np.ones((3, 3)), iterations=close_iter)[close_iter:-close_iter,
                                                                                        close_iter:-close_iter]
    lab, n = ndimage.label(grid, structure=np.ones((3, 3)))
    pl = lab[ij[:, 0], ij[:, 1]]
    out = [P[pl == k] for k in range(1, n + 1)]
    return [c for c in out if len(c) >= min_points]


def fit_top(P, top_band=0.006, min_face=20):
    """Top-face rectangle: dict(center xy, yaw in [-45, 45) deg, extent (along yaw, across), top z, n) or None."""
    top = np.percentile(P[:, 2], 98)
    # +- band, not just "above top - band": stray points above the face (real ZED, c3push_1158: 9 of 530 cluster points at
    # 70-100 mm over a 57 mm cube top while the hand was 12 cm away) stayed under the 98th percentile but all passed the
    # one-sided test, and the min-area rectangle around them read 52 x 92 mm, centre 23 mm off -> gate / oversize lost the
    # cube. Two-sided on that run: 44 x 52 mm, centre as from home. Isaac renders have no points above a face.
    face = P[np.abs(P[:, 2] - top) < top_band]
    if len(face) < min_face:
        return None
    (cx, cy), (w, h), ang = cv2.minAreaRect((face[:, :2] * 1000.0).astype(np.float32))
    a = math.radians(ang)
    yaw = (a + np.pi / 4) % (np.pi / 2) - np.pi / 4
    k = int(round((a - yaw) / (np.pi / 2)))
    ex, ey = (w, h) if k % 2 == 0 else (h, w)
    return dict(xy=np.array([cx, cy]) / 1000.0, yaw=yaw, ext=np.array([ex, ey]) / 1000.0, top=float(top), n=len(face),
                face=face)


def align_yaw(meas_yaw, ext, ref_yaw, size=None):
    """Resolve the 90 deg ambiguity: the candidate yaw + k pi/2 closest to ref_yaw (extents swapped for odd k); with a
    non-square size prior only candidates whose extents match it are allowed (then the ambiguity is pi)."""
    best = None
    for k in range(-2, 3):
        y = meas_yaw + k * np.pi / 2
        e = ext if k % 2 == 0 else ext[::-1]
        cost = abs(wrap(y - ref_yaw))
        if size is not None and abs(size[0] - size[1]) > 0.01 and np.any(np.abs(e - size) > 0.5 * abs(size[0] - size[1])):
            cost += 10.0
        if best is None or cost < best[0]:
            best = (cost, wrap(y), np.array(e))
    return best[1], best[2]


def edge_support(fit, table_pts, strip=0.015, min_pts=8):
    """Which top-face edges are real: an edge is supported if this camera sees table points in a strip just beyond it
    (the face really ends there); a hidden edge (fingers in the line of sight, or no depth) has none. Computed in the
    fit's own frame; returns [(unit normal xy, offset from fit centre along it, supported)] for the 4 edges."""
    c, a = fit["xy"], fit["yaw"]
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    local = (fit["face"][:, :2] - c) @ R
    tl = (table_pts[:, :2] - c) @ R if len(table_pts) else np.zeros((0, 2))
    out = []
    for i in range(2):
        j = 1 - i
        lo, hi = np.percentile(local[:, i], 1), np.percentile(local[:, i], 99)
        lo_j, hi_j = np.percentile(local[:, j], 5), np.percentile(local[:, j], 95)
        across = (tl[:, j] > lo_j) & (tl[:, j] < hi_j)
        for sgn, d in ((1.0, hi), (-1.0, -lo)):
            beyond = sgn * tl[:, i] - d
            out.append((sgn * R[:, i], d, int(np.sum(across & (beyond > 0.003) & (beyond < strip))) >= min_pts))
    return out


def anchored_center(fit, yaw, ext, size, edges=None, short_tol=0.006):
    """Centre from the top face with the size prior: on an axis seen > short_tol shorter than the prior, the face is
    cut by an occlusion; keep the edge that is supported (table seen beyond it) and put the centre size / 2 in from it.
    Both or neither edge supported: no anchoring on that axis (returned in n_unresolved).
    (2026-11-13 smoke: the earlier rule "keep the side away from the fingertips" was wrong for the wrist cameras: the
    fingers hide the FAR side of the box from them, which biased the estimate 40 mm toward the robot.)
    Returns (xy, n_anchored_axes, n_unresolved_axes)."""
    c = fit["xy"].copy()
    if size is None:
        return c, 0, 0
    R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    n = nu = 0
    for i in range(2):
        if ext[i] >= size[i] - short_tol:
            continue
        if not edges:
            nu += 1
            continue
        plus = max(edges, key=lambda e: e[0] @ R[:, i])
        minus = min(edges, key=lambda e: e[0] @ R[:, i])
        if plus[2] and not minus[2]:
            c = c + R[:, i] * (plus[1] - size[i] / 2)
            n += 1
        elif minus[2] and not plus[2]:
            c = c + R[:, i] * (-minus[1] + size[i] / 2)
            n += 1
        else:
            nu += 1
    return c, n, nu


def arrow_yaw(face_pts, top_z, T_wc, K, rgb, dark_frac=0.55, min_px=15, min_elong=1.3):
    """Full (360 deg) yaw of a dark arrow drawn on the box top face (src-eb, 2026-11-16; real cube: black marker on red).
    face_pts: the fit's top-face world points; top_z: face height; T_wc: camera pose; K: (fx, fy, cx, cy); rgb: HxWx3 uint8
    image pixel-aligned with the depth (RGB order). The face's image outline = convex hull of its projected points; arrow
    pixels = clearly darker than the face (and not red-dominant if the face is red); their positions come from the camera
    ray through the face PLANE (the real ZED depth puts the black marker 7-11 mm above the face). Axis = principal direction,
    sign = the end with the wider spread (the arrowhead). Returns (yaw, n_px, elongation) or None."""
    fx, fy, cx, cy = K
    pc = (np.asarray(face_pts, float) - T_wc[:3, 3]) @ T_wc[:3, :3]
    pc = pc[pc[:, 2] > 0.05]
    if len(pc) < 20:
        return None
    uv = np.stack([fx * pc[:, 0] / pc[:, 2] + cx, fy * pc[:, 1] / pc[:, 2] + cy], 1)
    h, w = rgb.shape[:2]
    # work in the face's bounding box only (the full-image version took the tracker from ~15 to ~43 ms per frame, Isaac)
    u0, v0 = max(0, int(np.floor(uv[:, 0].min())) - 2), max(0, int(np.floor(uv[:, 1].min())) - 2)
    u1, v1 = min(w, int(np.ceil(uv[:, 0].max())) + 3), min(h, int(np.ceil(uv[:, 1].max())) + 3)
    if u1 - u0 < 4 or v1 - v0 < 4:
        return None
    hull = cv2.convexHull(np.round(uv - [u0, v0]).astype(np.int32))
    poly = np.zeros((v1 - v0, u1 - u0), np.uint8)
    cv2.fillConvexPoly(poly, hull, 1)
    poly = cv2.erode(poly, np.ones((3, 3), np.uint8)).astype(bool)
    if poly.sum() < 30:
        return None
    img = rgb[v0:v1, u0:u1].astype(np.float32)
    val = img.max(-1)
    red = img[..., 0] - np.maximum(img[..., 1], img[..., 2])
    fv = float(np.median(val[poly]))
    dark = poly & (val < dark_frac * fv)
    fr = float(np.median(red[poly]))
    if fr > 30:                                   # red face: the marker is not red-dominant
        dark &= red < 0.5 * fr
    vd, ud = np.where(dark)
    if len(ud) < min_px:
        return None
    vd, ud = vd + v0, ud + u0                             # back to full-image pixel coordinates
    rays = np.stack([(ud - cx) / fx, (vd - cy) / fy, np.ones(len(ud))], 1) @ T_wc[:3, :3].T
    ok = np.abs(rays[:, 2]) > 1e-6
    lam = (top_z - T_wc[2, 3]) / rays[ok, 2]
    P = (T_wc[:3, 3] + lam[:, None] * rays[ok])[:, :2]
    c = P.mean(0)
    X = P - c
    ev, evec = np.linalg.eigh(X.T @ X / len(X))
    elong = math.sqrt(ev[1] / max(ev[0], 1e-12))
    if elong < min_elong:
        return None
    ax = evec[:, 1]
    sax = X @ ax
    perp = X @ np.array([-ax[1], ax[0]])
    hi = sax > np.median(sax)
    s_hi, s_lo = float(np.ptp(perp[hi])), float(np.ptp(perp[~hi]))
    if s_hi < s_lo:
        ax = -ax
    head_ratio = max(s_hi, s_lo) / max(min(s_hi, s_lo), 1e-6)     # how clearly one end (the head) is wider
    return math.atan2(ax[1], ax[0]), int(len(ud)), elong, head_ratio


class Track:
    """Constant-velocity Kalman filter on (x, y, yaw, vx, vy, wz) with a replay window for late measurements."""

    def __init__(self, tid, t, xy, yaw, ext, q_acc=(1.0, 10.0), window=0.25):
        self.id, self.q_acc, self.window = tid, q_acc, window
        self.x = np.array([xy[0], xy[1], yaw, 0.0, 0.0, 0.0])
        self.P = np.diag([1e-4, 1e-4, 1e-2, 0.01, 0.01, 0.01])
        self.t = t                      # committed state time
        self.pending = []               # (t, z(3), R(3x3)) not yet committed
        self.sizes = {}                 # camera -> recent full-view extents (each camera shrinks the top differently:
        self.size_cam = {}              # edge dropout ~2 px = 6 mm wrist / 13 mm ZED)
        self.last_ext = np.array(ext)
        self.last_seen = t
        self.last_meas = t              # last measurement actually added (last_seen also counts dropped partial views)
        self.n_meas = 1
        self.dropped_late = 0
        self.gated = []                 # consecutive yaw-gated measurements (aligned yaw)
        self.anchor_t, self.anchor_xy = -1e9, None   # last measurement from an anchor camera (static ZED)
        self.anchor_miss = []           # consecutive box-sized anchor fits outside the gate (track lost the box)

    @staticmethod
    def _predict(x, P, dt, q_acc):
        if dt <= 0:
            return x, P
        F = np.eye(6)
        F[0, 3] = F[1, 4] = F[2, 5] = dt
        G = np.array([[dt * dt / 2, 0, 0], [0, dt * dt / 2, 0], [0, 0, dt * dt / 2], [dt, 0, 0], [0, dt, 0], [0, 0, dt]])
        Qa = np.diag([q_acc[0] ** 2, q_acc[0] ** 2, q_acc[1] ** 2])
        return F @ x, F @ P @ F.T + G @ Qa @ G.T

    @staticmethod
    def _update_face(x, P, n, d, var):
        """1-D measurement of the box centre along the unit normal n (world xy): n . (x, y) = d (variance var). Used for
        the pusher contact (src-eb, 2026-11-16): the touched face is where the fingertip is."""
        H = np.zeros((1, 6))
        H[0, 0], H[0, 1] = n[0], n[1]
        y = d - float(H @ x)
        S = float(H @ P @ H.T) + var
        K = (P @ H.T) / S
        x = x + (K * y).ravel()
        x[2] = wrap(x[2])
        return x, (np.eye(6) - K @ H) @ P

    @staticmethod
    def _update_lin(x, P, H, z, R):
        y = z - H @ x
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        x = x + K @ y
        x[2] = wrap(x[2])
        return x, (np.eye(6) - K @ H) @ P

    @classmethod
    def _apply(cls, x, P, m):
        if m[1] == "face":
            n, d, var = m[2]
            return cls._update_face(x, P, n, d, var)
        if m[1] == "lin":
            H, z, R = m[2]
            return cls._update_lin(x, P, H, z, R)
        z, R = m[2]
        return cls._update(x, P, z, R)

    @staticmethod
    def _update(x, P, z, R):
        H = np.zeros((3, 6))
        H[0, 0] = H[1, 1] = H[2, 2] = 1.0
        y = z - H @ x
        y[2] = wrap(y[2])
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        x = x + K @ y
        x[2] = wrap(x[2])
        return x, (np.eye(6) - K @ H) @ P

    def arrow(self, t, yaw_arrow, n_px=None, head_ratio=None, tol=math.radians(20), n_need=3, n_need_180=6,
              min_ratio=1.3, min_px_frac=0.6):
        """The arrow picks the yaw branch (the face fits only give yaw mod 90 deg): if it says the track yaw is k x 90 deg off
        (residual < tol) n_need times in a row, rotate the track by k x 90 deg. Never moves the position."""
        # a partial arrow (hand over it: well below the usual pixel count) or an unclear head may CONFIRM the branch but never
        # rotate the track: in Isaac (ovn_b1 ON+T+A s1) such readings flipped the track by 180 deg 76 times
        typical = n_px
        if n_px is not None:
            hist = getattr(self, "arrow_px", [])
            typical = float(np.median(hist)) if len(hist) >= 5 else n_px
            if len(hist) < 5 or n_px >= min_px_frac * typical:      # partial readings do not enter the history
                self.arrow_px = (hist + [n_px])[-50:]
        confident = (head_ratio is None or head_ratio >= min_ratio) and (n_px is None or n_px >= min_px_frac * typical)
        _, x, _ = self.estimate(t)
        diff = wrap(yaw_arrow - x[2])
        k = int(round(diff / (np.pi / 2)))
        if abs(diff - k * np.pi / 2) > tol:
            self.arrow_k = []
            return "far"
        if k % 4 == 0:
            self.arrow_k = []
            self.arrow_ok = getattr(self, "arrow_ok", 0) + 1
            return "ok"
        if not confident:
            return "weak"
        need = n_need_180 if k % 4 == 2 else n_need
        self.arrow_k = (getattr(self, "arrow_k", []) + [k])[-need:]
        if len(self.arrow_k) == need and len(set(self.arrow_k)) == 1:
            dy = k * np.pi / 2
            self.x[2] = wrap(self.x[2] + dy)
            self.pending = [(m[0], m[1], (np.array([m[2][0][0], m[2][0][1], wrap(m[2][0][2] + dy)]), m[2][1]))
                            if m[1] == "pose" else m for m in self.pending]
            self.arrow_k = []
            return "flip"
        return "pending"

    def size(self, cam):
        return self.size_cam.get(cam)

    def add(self, t, xy, yaw, R, ext=None, full_view=False, cam=""):
        if t < self.t:
            self.dropped_late += 1
            return
        self.pending.append((t, "pose", (np.array([xy[0], xy[1], yaw]), R)))
        self.pending.sort(key=lambda m: m[0])
        self.last_cam = max(getattr(self, "last_cam", t), t)
        self.frozen = False
        self.last_seen = max(self.last_seen, t)
        self.last_meas = max(self.last_meas, t)
        self.n_meas += 1
        if ext is not None:
            self.last_ext = np.array(ext)
        if ext is not None and full_view:
            lst = self.sizes.setdefault(cam, [])
            lst.append(np.array(ext))
            del lst[:-60]
            if len(lst) >= 5:
                self.size_cam[cam] = np.median(np.array(lst), axis=0)
        self._commit()
        self.v_cam = self.estimate(t)[1][3:6].copy()       # velocities at this camera fit (contact-only hold reference)

    def _commit(self):
        """commit what is older than the window behind the newest measurement"""
        t_new = self.pending[-1][0]
        while self.pending and self.pending[0][0] < t_new - self.window:
            m = self.pending.pop(0)
            self.x, self.P = self._predict(self.x, self.P, m[0] - self.t, self.q_acc)
            self.x, self.P = self._apply(self.x, self.P, m)
            self.t = m[0]

    def freeze(self, t, max_age=0.6):
        """Separation (src-59 fake r2, 4ac8830 bug): quasi-static pushing stops the box the moment contact ends, but the KF
        coasted on the push velocity (~25 mm/s) for the 0.5 s before static_hold started and then froze a pose 26 mm off as
        FRESH. Reset to the pose at the last contact / camera time with zero velocity, at time t. Returns False (nothing
        reset) if that reference is older than 0.3 s: a drifted estimate must not be re-certified."""
        t_ref = max(getattr(self, "last_cam", -1e9), getattr(self, "last_contact", -1e9))
        if t - t_ref > max_age or t < self.t:
            return False
        _, x_ref, P_ref = self.estimate(t_ref)
        _, x_now, P_now = self.estimate(t)
        self.x = np.r_[x_ref[:3], 0.0, 0.0, 0.0]
        self.P = P_now.copy()
        self.P[3:, :] = 0.0
        self.P[:, 3:] = 0.0
        self.P[3, 3] = self.P[4, 4] = 1e-6
        self.P[5, 5] = 1e-4
        self.pending, self.t = [], t
        self.v_cam = np.zeros(3)
        self.frozen = True
        return True

    def static_hold(self, t, std_v=0.002, std_w=0.02):
        """The box was NOT touched (pusher away > 0.5 s, decided by the caller): it cannot move, so its last estimate stays
        valid while no camera sees it - zero-velocity pseudo-measurement, and the track counts as fresh (src-eb 2026-11-16,
        user: "it jitters up and down once we block the ZED": c3push_1315, the planner repositioned to the box's ZED side,
        the descending hand occluded the ZED, the track went stale, the runner retreated, the box became visible, the
        planner went back - 8 cycles). Also moves the contact coast reference (static_ref)."""
        if t < self.t:
            return False
        H = np.zeros((3, 6))
        H[0, 3] = H[1, 4] = H[2, 5] = 1.0
        self.pending.append((t, "lin", (H, np.zeros(3), np.diag([std_v ** 2, std_v ** 2, std_w ** 2]))))
        self.pending.sort(key=lambda m: m[0])
        self.last_seen = max(self.last_seen, t)
        self.last_meas = max(self.last_meas, t)
        self.static_ref = t
        self.v_cam = np.zeros(3)                           # a standing box: the contact-only hold starts from rest
        self._commit()
        return True

    def contact(self, t, p_xy, r, size, v_p=None, std=0.001, coast=2.0, span_tol=0.5, touch_tol=0.0015, approach=0.005,
                contact_only_after=0.2):
        """Pusher contact as a ONE-SIDED measurement (src-eb, 2026-11-16): if the fingertip (centre p_xy, radius r, velocity
        v_p) overlaps the predicted box footprint (size = full xy extents), the touched face is put where the fingertip is,
        along that face's normal. A fingertip just touching (gap < touch_tol) counts only while it moves INTO the face
        (normal speed > approach): a pusher leaving slowly otherwise dragged the estimate 14.7 mm with it at 50 Hz (src-59
        fake cp1). Accepted only within `coast` s of the last CAMERA measurement. While the track is contact-only (no camera
        fit for > contact_only_after s), pseudo-measurements hold the yaw rate and the tangential velocity near zero: one face
        constraint pins neither, and the velocity model spun / slid the box (fake cp2: yaw 12 -> -22 deg vs 5-8 true).
        Why: on the real FR3 every touch made the ZED track stale (c3push_1221) and the hand occludes the ZED in contact.
        Returns "" if applied, else the rejection reason (for the node's counters)."""
        if size is None:
            return "no_size"
        if t < self.t:
            return "late"
        # cheap pre-check on the committed state (no replay): far from the box -> "gap" (it ran at 50 Hz on every track).
        # "gap" is tested BEFORE the coast limit: a far pusher reported as "coast" was not "away" for the static hold, so an
        # occluded, untouched box went stale (src-59 fake s4, 1f4ee2a)
        if np.linalg.norm(np.asarray(p_xy, float) - self.x[:2]) > float(np.max(size)) + r + 0.05:
            return "gap"
        _, x, _ = self.estimate(t)
        c, s_ = math.cos(x[2]), math.sin(x[2])
        Rb = np.array([[c, -s_], [s_, c]])
        loc = Rb.T @ (np.asarray(p_xy, float) - x[:2])
        half = np.asarray(size, float) / 2
        # distance from the fingertip centre to the box outline (faces AND corners, src-59 fake (c): a press at the corner
        # was rejected as 'span', so neither contact nor hold applied and the track went stale)
        q = np.clip(loc, -half, half)                      # nearest outline point (box frame); = loc if inside
        dvec = loc - q
        dist = float(np.linalg.norm(dvec))
        if dist > 1e-9:                                    # centre outside the footprint: face or corner
            n_loc = dvec / dist
            pen = r - dist
            off = float(n_loc @ q)                         # outline point's offset along the normal (box frame)
        else:                                              # centre inside (deep): push out through the nearest face
            k = int(np.argmax(np.abs(loc) / half))
            n_loc = np.zeros(2)
            n_loc[k] = 1.0 if loc[k] >= 0 else -1.0
            pen = r + half[k] - abs(loc[k])
            off = half[k]
        if pen <= -touch_tol:
            return "gap"                                   # not near the box
        if t - max(getattr(self, "last_cam", self.last_meas), getattr(self, "static_ref", -1e9)) > coast:
            return "coast"
        n = Rb @ n_loc                                     # outward normal at the contact (towards the pusher), world
        if pen <= 0.0 and v_p is not None and float(n @ np.asarray(v_p, float)) > approach:
            # touching band: rejected only while the fingertip clearly LEAVES (outward > approach); a stationary press
            # must count (src-59 cp5 / cp6)
            return "touch_leaving"
        # constraint: n . (p - c - Rb q) = r  ->  n . c = n . p - off - r   (off = n_loc . q, rotation-invariant)
        d = float(n @ np.asarray(p_xy, float)) - off - r
        self.pending.append((t, "face", (n, d, std ** 2)))
        self.last_contact = t
        self.frozen = False
        if t - max(getattr(self, "last_cam", self.last_meas), getattr(self, "static_ref", -1e9)) > contact_only_after:
            # hold the yaw rate and the tangential velocity at their values at the last camera fit (not zero: an off-centre
            # push really rotates the box, fake cp5 / cp6 20-40 deg/s; free, the velocity model spun it the wrong way, cp2)
            tg = np.array([-n[1], n[0]])
            vc = getattr(self, "v_cam", np.zeros(3))         # (vx, vy, wz) at the last camera fit
            H = np.zeros((2, 6))
            H[0, 5] = 1.0
            H[1, 3], H[1, 4] = tg[0], tg[1]
            z = np.array([vc[2], float(tg @ vc[:2])])
            self.pending.append((t, "lin", (H, z, np.diag([0.1 ** 2, 0.01 ** 2]))))
        self.pending.sort(key=lambda m: m[0])
        self.last_seen = max(self.last_seen, t)
        self.last_meas = max(self.last_meas, t)
        self._commit()
        return ""

    def estimate(self, t_out=None):
        """(t, state) with the pending measurements replayed; predicted to t_out if given (else at the newest one)."""
        x, P, t = self.x.copy(), self.P.copy(), self.t
        for m in self.pending:
            x, P = self._predict(x, P, m[0] - t, self.q_acc)
            x, P = self._apply(x, P, m)
            t = m[0]
        if t_out is not None and t_out > t:
            x, P = self._predict(x, P, t_out - t, self.q_acc)
            t = t_out
        return t, x, P

    def predicted_yaw(self, t):
        return self.estimate(t)[1][2]


class Tracker:
    """Nearest-neighbour association of per-camera box measurements to tracks."""

    def __init__(self, gate=0.04, lost_after=3.0, q_acc=(0.3, 3.0), window=0.25, oversize=0.008, yaw_gate=0.26,
                 inside_margin=0.015, inside_frac=0.85, anchor_cams=(), anchor_window=0.5, anchor_tol=0.025,
                 anchor_reseat=0.15, anchor_reseat_n=3, wrist_gate=0.0, wrist_cams=(), wrist_stale=0.0,
                 wrist_gate_stale=0.04):
        self.gate, self.lost_after, self.q_acc, self.window = gate, lost_after, q_acc, window
        self.oversize, self.yaw_gate = oversize, yaw_gate
        self.inside_margin, self.inside_frac = inside_margin, inside_frac
        self.min_extent, self.merge_dist = 0.02, 0.03
        # anchor cameras (the static ZED): it sees the box from outside while the wrist pair, in contact, returns
        # box-sized fits 5-10 cm off that dragged the track away (smoke 4 goal 1, 2026-11-13: ZED near the true box in
        # most frames t 32-52 s, track 8-22 cm off). Wrist fits that disagree with a recent anchor fit are vetoed, and
        # n agreeing anchor fits outside the gate re-seat the track position.
        self.anchor_cams, self.anchor_window, self.anchor_tol = set(anchor_cams), anchor_window, anchor_tol
        self.anchor_reseat, self.anchor_reseat_n = anchor_reseat, anchor_reseat_n
        # wrist prediction gate (src-eb, 2026-11-16): a wrist-camera fit may update a track only if it agrees with the track's
        # prediction (xy within wrist_gate + 2 sigma of the predicted position, yaw within yaw_gate); 0 = off
        self.wrist_gate, self.wrist_cams = wrist_gate, set(wrist_cams)
        # wrist_stale [s] (src-eb, 2026-11-17, real c3push_0942-0956): in contact the arm hides the cube top from the static
        # anchor camera (ZED fits 12-35 % accepted, track frozen 1-4 s and 2-4 cm off), while camera_1 still sees it - but its
        # fits were dropped as partial views (140-171 per run) or by the wrist gate against the frozen, wrong track (37-79 %
        # within 15 mm). When the anchor camera has not updated the track for > wrist_stale s, wrist fits may update it with a
        # partial view (anchored / unresolved axes keep their inflated noise) and the gate widens to wrist_gate_stale.
        # 0 = off (unchanged behaviour).
        self.wrist_stale, self.wrist_gate_stale = wrist_stale, wrist_gate_stale
        self.tracks = {}
        self.next_id = 0
        self.stats = dict(meas=0, new=0, deleted=0, rejected_oversize=0, yaw_gated=0)

    def _inside(self, tr, t, f):
        """Fraction of the fit's top-face points inside the track's predicted footprint (size + margin)."""
        size = next(iter(tr.size_cam.values()), None)
        if size is None:
            return 0.0
        x = tr.estimate(t)[1]
        c, s_ = math.cos(x[2]), math.sin(x[2])
        loc = (f["face"][:, :2] - x[:2]) @ np.array([[c, -s_], [s_, c]])
        return float(np.mean(np.all(np.abs(loc) < size / 2 + self.inside_margin, axis=1)))

    def step(self, t, fits, R_cam, cam="", full_only=False, pusher_xy=None, spawn_clear=0.07):
        """fits: fit_top() results of one camera frame at stamp t; R_cam: 3x3 measurement noise (x, y, yaw).
        Association: a fit whose visible top-face points lie inside a track's predicted footprint belongs to it (works
        for partial views, whose raw centre can be 5 cm off: smoke 2 re-created the box track 333 times in 126 s with a
        centre-distance gate); else the nearest track centre within `gate`."""
        used = set()
        fits = [f for f in fits if f["ext"].min() >= self.min_extent]   # slivers (an edge strip): no orientation
        for f in fits:
            best, bd = None, self.gate
            # a fit next to the (low) hand is suspect (robot parts / edge pixels pass the box gate): it may only update a
            # track whose predicted footprint it lies in - no widened gate, no anchor re-seat, no spawn (c3push_1352)
            near_p = pusher_xy is not None and np.linalg.norm(f["xy"] - np.asarray(pusher_xy)) < spawn_clear
            # colour fits (object_tracker color_fit) are made FOR a track from the object's own colour blob, so the pusher-
            # proximity rule (robot parts passing the depth box gate) does not apply; they still never spawn (spawn_ok)
            near_p = near_p and not f.get("trusted", False)
            for tid, tr in self.tracks.items():
                if tid in used:
                    continue
                inside = self._inside(tr, t, f)
                d = np.linalg.norm(tr.estimate(t)[1][:2] - f["xy"])
                if inside >= self.inside_frac:
                    d = min(d, 0.0)            # footprint match wins over any centre-distance match
                # unseen > 0.3 s (occluded in contact): wider gate, so the box keeps its track (yaw history, sizes)
                # instead of a new one that starts its yaw in [-45, 45) deg (smoke 2 replay: re-created track spun)
                ts_ = next(iter(tr.size_cam.values()), None)
                box_sized = ts_ is not None and bool(np.all(np.abs(np.sort(f["ext"]) - np.sort(ts_)) < 0.015))
                if t - tr.last_seen > 0.3 and box_sized and not near_p:
                    d -= 0.06
                if near_p and inside < self.inside_frac:
                    continue
                if d < bd:
                    best, bd = tid, d
            if best is None and cam in self.anchor_cams and self.tracks and not near_p:
                tid_n = min(self.tracks, key=lambda k: np.linalg.norm(self.tracks[k].estimate(t)[1][:2] - f["xy"]))
                tr = self.tracks[tid_n]
                ts_ = next(iter(tr.size_cam.values()), None)
                if ts_ is not None and bool(np.all(np.abs(np.sort(f["ext"]) - np.sort(ts_)) < 0.015)) and \
                        np.linalg.norm(tr.estimate(t)[1][:2] - f["xy"]) < self.anchor_reseat:
                    tr.anchor_miss = [m for m in tr.anchor_miss if np.linalg.norm(m - f["xy"]) < 0.015] + [f["xy"].copy()]
                    if len(tr.anchor_miss) >= self.anchor_reseat_n:
                        xy_ = np.mean(tr.anchor_miss, axis=0)
                        tr.x[:2], tr.x[3:5] = xy_, 0.0
                        tr.P[:2, :2], tr.P[3:5, 3:5] = np.eye(2) * 1e-4, np.eye(2) * 1e-2
                        tr.pending, tr.t = [], max(tr.t, t)
                        tr.anchor_t, tr.anchor_xy, tr.anchor_miss = t, xy_, []
                        tr.last_seen = max(tr.last_seen, t)
                        self.stats["anchor_reseat"] = self.stats.get("anchor_reseat", 0) + 1
                    used.add(tid_n)
                    continue
            if best is None and self.anchor_cams and cam not in self.anchor_cams and \
                    os.environ.get("SPAWN_ANY", "0") != "1":
                # with a static anchor camera only it starts tracks: in contact the wrist pair sees fingers / box
                # fragments as box-sized clusters and spawned 4-8 extra tracks the planner's selection hopped between
                # (smoke 4 replay, goal 1)
                self.stats["spawn_blocked"] = self.stats.get("spawn_blocked", 0) + 1
                continue
            if best is None and near_p:
                # no new track within spawn_clear of the pusher (src-eb, c3push_1352): with the cube track briefly unmeasured
                # (hand over the ZED's view), fits next to the hand spawned tracks and the hand-over gave the cube's id to one
                # 8 cm away; the planner pushed that phantom and moved the real cube 5 cm the wrong way (also c3push_1319 45 s)
                self.stats["spawn_near_pusher"] = self.stats.get("spawn_near_pusher", 0) + 1
                continue
            if best is None and not f.get("spawn_ok", True):
                # object gate (object_tracker object_top / object_ext): a fit outside the expected box height / size may
                # update an existing track but never start one (c3push_1146: robot parts spawned tracks the planner
                # switched to; c3push_1154: dropping such fits outright also dropped the cube near the hand)
                self.stats["spawn_gated"] = self.stats.get("spawn_gated", 0) + 1
                continue
            if best is None:
                tid = self.next_id
                self.next_id += 1
                yaw, ext = align_yaw(f["yaw"], f["ext"], 0.0)
                self.tracks[tid] = Track(tid, t, f["xy"], yaw, ext, self.q_acc, self.window)
                self.stats["new"] += 1
                used.add(tid)
                continue
            tr = self.tracks[best]
            size = tr.size(cam)
            any_size = next(iter(tr.size_cam.values()), None)
            yaw_pred = tr.predicted_yaw(t)
            yaw, ext = align_yaw(f["yaw"], f["ext"], yaw_pred, size)
            ref_size = size if size is not None else any_size
            if ref_size is not None and ext.max() > ref_size.max() + self.oversize + (0 if size is not None else 0.006):
                # a partly hidden top face is not a rectangle; its min-area rectangle can be rotated (up to the
                # diagonal) with a yaw > 45 deg off, which the 90 deg symmetry turns into a quadrant flip (smoke 2,
                # 2026-11-13: camera_2 29 % of fits > 110 mm, planner saw the box 90 deg off 49 % of the time)
                self.stats["rejected_oversize"] += 1
                used.add(best)
                continue
            full = size is None or bool(np.all(ext > size - 0.006))
            # no own size prior yet: detect a cut face with another camera's (each camera shrinks the top a little
            # differently, so 6 mm extra tolerance) and anchor with it
            xy, n_anch, n_unres = anchored_center(f, yaw, ext, size if size is not None else any_size, f.get("edges"),
                                                  short_tol=0.006 if size is not None else 0.012)
            if size is None and any_size is not None and bool(np.any(ext < any_size - 0.012)):
                full = False
            stale = (self.wrist_stale > 0 and cam in self.wrist_cams and bool(self.anchor_cams)
                     and t - tr.anchor_t > self.wrist_stale)
            if stale:
                self.stats["wrist_stale"] = self.stats.get("wrist_stale", 0) + 1
            if full_only and (n_anch or n_unres or not full) and not stale:
                # wrist cameras: the fingers hide part of the box in contact and partial views stay 20-30 mm off even
                # after anchoring (smoke 3 replay); use them only when they see the whole top face
                tr.last_seen = max(tr.last_seen, t)
                self.stats["partial_dropped"] = self.stats.get("partial_dropped", 0) + 1
                used.add(best)
                continue
            if cam in self.anchor_cams:
                tr.anchor_t, tr.anchor_xy, tr.anchor_miss = t, np.array(xy, float), []
            elif tr.anchor_xy is not None and 0 <= t - tr.anchor_t < self.anchor_window:
                v = np.linalg.norm(tr.estimate(t)[1][3:5])
                if np.linalg.norm(np.asarray(xy) - tr.anchor_xy) > self.anchor_tol + v * (t - tr.anchor_t):
                    tr.last_seen = max(tr.last_seen, t)
                    self.stats["anchor_veto"] = self.stats.get("anchor_veto", 0) + 1
                    used.add(best)
                    continue
            if self.wrist_gate > 0 and cam in self.wrist_cams:
                _, xp_, Pp_ = tr.estimate(t)
                sig = math.sqrt(max(Pp_[0, 0], Pp_[1, 1]))
                if np.linalg.norm(np.asarray(xy) - xp_[:2]) > (self.wrist_gate_stale if stale else self.wrist_gate) + 2 * sig or \
                        abs(wrap(yaw - xp_[2])) > self.yaw_gate:
                    tr.last_seen = max(tr.last_seen, t)
                    self.stats["wrist_gated"] = self.stats.get("wrist_gated", 0) + 1
                    used.add(best)
                    continue
            R = R_cam.copy()
            if abs(wrap(yaw - yaw_pred)) > self.yaw_gate:
                tr.gated.append(yaw)
                g = np.array(tr.gated[-6:])
                gm = math.atan2(np.mean(np.sin(4 * g)), np.mean(np.cos(4 * g))) / 4   # mean mod 90 deg
                spread = np.max(np.abs(((g - gm) + np.pi / 4) % (np.pi / 2) - np.pi / 4))
                if len(tr.gated) >= 6 and spread < math.radians(5):
                    # the prediction drifted and the gate locks out every correct measurement (smoke 3: 457 gated,
                    # planner yaw 54 deg off): re-seat the yaw on the agreeing measurements
                    tr.x[2] = wrap(yaw_pred + (((gm - yaw_pred) + np.pi / 4) % (np.pi / 2) - np.pi / 4))
                    tr.x[5] = 0.0
                    tr.P[2, 2], tr.P[5, 5] = 1e-2, 1e-2
                    tr.pending = [(m[0], "pose", (np.array([m[2][0][0], m[2][0][1], tr.x[2]]), m[2][1])) if m[1] == "pose"
                                  else m for m in tr.pending]
                    tr.gated = []
                    self.stats["yaw_reseat"] = self.stats.get("yaw_reseat", 0) + 1
                else:
                    R[2, 2] = 1e2                  # yaw jump: position only
                    self.stats["yaw_gated"] += 1
            else:
                tr.gated = []
            if n_anch:
                R[:2, :2] *= 4.0                   # anchored centres are less certain
            if n_unres:
                R[:2, :2] *= 100.0                 # cut face, no evidence which side: position nearly ignored
            tr.add(t, xy, yaw, R, ext, full_view=full and n_anch == 0, cam=cam)
            if f.get("arrow") is not None:
                r_ = tr.arrow(t, f["arrow"], n_px=f.get("arrow_px"), head_ratio=f.get("arrow_ratio"))
                self.stats[f"arrow_{r_}"] = self.stats.get(f"arrow_{r_}", 0) + 1
            used.add(best)
            self.stats["meas"] += 1
        for tid in [k for k, tr in self.tracks.items() if t - tr.last_seen > self.lost_after]:
            del self.tracks[tid]
            self.stats["deleted"] += 1
        if self.anchor_cams and os.environ.get("TRACK_HANDOVER", "1") == "1":
            # hand-over: the box moved while occluded and came back outside the gate, so a new track picked it up while
            # the old one (followed by id by the planner) coasts on stale state until lost_after. Give the old id the
            # new track's state (D+camZrSA s0, 2026-11-13: 34 new tracks, re-seat never fired; D+camZrS s0 g0: planner
            # 13 cm off for 1.5 s with clean ZED fits)
            for a_ in sorted(self.tracks, key=lambda k: -self.tracks[k].n_meas):
                ta = self.tracks.get(a_)
                if ta is None or t - ta.last_meas < 0.3:
                    continue
                xa = ta.estimate(t)[1][:2]
                cand = [k for k, tb in self.tracks.items() if k != a_ and t - tb.last_meas < 0.1 and tb.n_meas >= 3
                        and np.linalg.norm(tb.estimate(t)[1][:2] - xa) < self.anchor_reseat]
                if not cand:
                    continue
                b_ = min(cand, key=lambda k: np.linalg.norm(self.tracks[k].estimate(t)[1][:2] - xa))
                tb = self.tracks.pop(b_)
                ta.x, ta.P, ta.t, ta.pending = tb.x.copy(), tb.P.copy(), tb.t, list(tb.pending)
                ta.last_seen, ta.last_meas = max(ta.last_seen, tb.last_seen), tb.last_meas
                ta.n_meas += tb.n_meas
                for cam_, lst in tb.sizes.items():
                    ta.sizes.setdefault(cam_, []).extend(lst)
                self.stats["handover"] = self.stats.get("handover", 0) + 1
        # duplicates (two tracks on one object, e.g. one started from a bad early fit): keep the better-supported one
        ids = sorted(self.tracks, key=lambda k: -self.tracks[k].n_meas)
        for i, a in enumerate(ids):
            if a not in self.tracks:
                continue
            xa = self.tracks[a].estimate(t)[1][:2]
            for b in ids[i + 1:]:
                if b in self.tracks and np.linalg.norm(self.tracks[b].estimate(t)[1][:2] - xa) < self.merge_dist:
                    del self.tracks[b]
                    self.stats["merged"] = self.stats.get("merged", 0) + 1
