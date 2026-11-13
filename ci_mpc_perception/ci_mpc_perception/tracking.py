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
     unoccluded views), an axis seen shorter than the prior is anchored at the side away from the occluder (the
     fingers), not centred, so a partly hidden top face does not pull the centre.
Measurements of all cameras feed one constant-velocity Kalman filter per track (x, y, yaw, vx, vy, wz). Measurements
arrive late and out of order across cameras (render + depth latency), so the filter keeps a short window of
uncommitted measurements and replays them in stamp order whenever it is read.
Assumes objects lie flat (yaw only) and are box-like (stage 3b-1: boxes; meshes come with 3b-2).
"""
import math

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


def object_points(P, table_z, table_lo, table_hi, T_hand=None, z_min=0.006, z_max=0.15):
    keep = ((P[:, 2] > table_z + z_min) & (P[:, 2] < table_z + z_max) & (P[:, 0] > table_lo[0]) & (P[:, 0] < table_hi[0])
            & (P[:, 1] > table_lo[1]) & (P[:, 1] < table_hi[1]))
    P = P[keep]
    if T_hand is not None and len(P):
        P = P[~robot_mask(P, T_hand)]
    return P


def clusters(P, cell=0.004, min_points=40):
    """Connected components on an xy occupancy grid -> list of point arrays."""
    if len(P) < min_points:
        return []
    lo = P[:, :2].min(axis=0)
    ij = np.floor((P[:, :2] - lo) / cell).astype(int)
    grid = np.zeros(ij.max(axis=0) + 1, bool)
    grid[ij[:, 0], ij[:, 1]] = True
    grid = ndimage.binary_closing(grid, iterations=1)
    lab, n = ndimage.label(grid, structure=np.ones((3, 3)))
    pl = lab[ij[:, 0], ij[:, 1]]
    out = [P[pl == k] for k in range(1, n + 1)]
    return [c for c in out if len(c) >= min_points]


def fit_top(P, top_band=0.006, min_face=20):
    """Top-face rectangle: dict(center xy, yaw in [-45, 45) deg, extent (along yaw, across), top z, n) or None."""
    top = np.percentile(P[:, 2], 98)
    face = P[P[:, 2] > top - top_band]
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


def anchored_center(fit, yaw, ext, size, occluder_xy=None, short_tol=0.006):
    """Centre from the top face with the size prior: an axis seen > short_tol shorter than the prior keeps the face
    side away from the occluder and puts the centre size / 2 in from it. Returns (xy, n_anchored_axes)."""
    c = fit["xy"].copy()
    if size is None:
        return c, 0
    R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    local = (fit["face"][:, :2] - c) @ R
    n = 0
    for i in range(2):
        if ext[i] < size[i] - short_tol:
            lo, hi = np.percentile(local[:, i], 1), np.percentile(local[:, i], 99)
            occ = 0.0 if occluder_xy is None else ((np.asarray(occluder_xy) - c) @ R)[i]
            mid = lo + size[i] / 2 if occ > 0 else hi - size[i] / 2   # occluder on + side: keep the - side (lo)
            c = c + R[:, i] * mid
            n += 1
    return c, n


class Track:
    """Constant-velocity Kalman filter on (x, y, yaw, vx, vy, wz) with a replay window for late measurements."""

    def __init__(self, tid, t, xy, yaw, ext, q_acc=(1.0, 10.0), window=0.25):
        self.id, self.q_acc, self.window = tid, q_acc, window
        self.x = np.array([xy[0], xy[1], yaw, 0.0, 0.0, 0.0])
        self.P = np.diag([1e-4, 1e-4, 1e-2, 0.01, 0.01, 0.1])
        self.t = t                      # committed state time
        self.pending = []               # (t, z(3), R(3x3)) not yet committed
        self.sizes = [np.array(ext)]
        self.size = None
        self.last_seen = t
        self.n_meas = 1
        self.dropped_late = 0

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

    def add(self, t, xy, yaw, R, ext=None, full_view=False):
        if t < self.t:
            self.dropped_late += 1
            return
        self.pending.append((t, np.array([xy[0], xy[1], yaw]), R))
        self.pending.sort(key=lambda m: m[0])
        self.last_seen = max(self.last_seen, t)
        self.n_meas += 1
        if ext is not None and full_view:
            self.sizes.append(np.array(ext))
            self.sizes = self.sizes[-60:]
            if len(self.sizes) >= 5:
                self.size = np.median(np.array(self.sizes), axis=0)
        # commit what is older than the window behind the newest measurement
        t_new = self.pending[-1][0]
        while self.pending and self.pending[0][0] < t_new - self.window:
            tm, z, Rm = self.pending.pop(0)
            self.x, self.P = self._predict(self.x, self.P, tm - self.t, self.q_acc)
            self.x, self.P = self._update(self.x, self.P, z, Rm)
            self.t = tm

    def estimate(self, t_out=None):
        """(t, state) with the pending measurements replayed; predicted to t_out if given (else at the newest one)."""
        x, P, t = self.x.copy(), self.P.copy(), self.t
        for tm, z, Rm in self.pending:
            x, P = self._predict(x, P, tm - t, self.q_acc)
            x, P = self._update(x, P, z, Rm)
            t = tm
        if t_out is not None and t_out > t:
            x, P = self._predict(x, P, t_out - t, self.q_acc)
            t = t_out
        return t, x, P

    def predicted_yaw(self, t):
        return self.estimate(t)[1][2]


class Tracker:
    """Nearest-neighbour association of per-camera box measurements to tracks."""

    def __init__(self, gate=0.04, lost_after=0.6, q_acc=(1.0, 10.0), window=0.25):
        self.gate, self.lost_after, self.q_acc, self.window = gate, lost_after, q_acc, window
        self.tracks = {}
        self.next_id = 0
        self.stats = dict(meas=0, new=0, deleted=0)

    def step(self, t, fits, R_cam, occluder_xy=None):
        """fits: fit_top() results of one camera frame at stamp t; R_cam: 3x3 measurement noise (x, y, yaw)."""
        used = set()
        for f in fits:
            best, bd = None, self.gate
            for tid, tr in self.tracks.items():
                if tid in used:
                    continue
                d = np.linalg.norm(tr.estimate(t)[1][:2] - f["xy"])
                if d < bd:
                    best, bd = tid, d
            if best is None:
                tid = self.next_id
                self.next_id += 1
                yaw, ext = align_yaw(f["yaw"], f["ext"], 0.0)
                self.tracks[tid] = Track(tid, t, f["xy"], yaw, ext, self.q_acc, self.window)
                self.stats["new"] += 1
                used.add(tid)
                continue
            tr = self.tracks[best]
            yaw, ext = align_yaw(f["yaw"], f["ext"], tr.predicted_yaw(t), tr.size)
            full = tr.size is None or bool(np.all(ext > tr.size - 0.006))
            xy, n_anch = anchored_center(f, yaw, ext, tr.size, occluder_xy)
            R = R_cam.copy()
            if n_anch:
                R[:2, :2] *= 4.0                   # anchored centres are less certain
            tr.add(t, xy, yaw, R, ext, full_view=full and n_anch == 0)
            used.add(best)
            self.stats["meas"] += 1
        for tid in [k for k, tr in self.tracks.items() if t - tr.last_seen > self.lost_after]:
            del self.tracks[tid]
            self.stats["deleted"] += 1
