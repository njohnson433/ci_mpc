#!/usr/bin/env python3
"""Board-on-table calibration: both wrist Gemini 305 cameras (eye-in-hand) + the static ZED 2i, one checkerboard.

The checkerboard lies flat on the table, still, in view of the ZED. The arm moves the wrist cameras over it
(mpc_free_space_session.sh boardcal: arm_id_real.py handeye with --he-plan, both Gemini drivers, zed_capture.py in the
background). Per placement of the board (one boardcal run each; move the board between runs):
  wrist chain   unknowns EE-T-cam_1, EE-T-cam_2 (shared by all placements) and base-T-board_k (one per placement),
                least squares on the corner reprojection of every wrist image (init: cv2.calibrateHandEye per camera).
  ZED           corners averaged over every ZED frame with the whole board (board and ZED are static; frames where
                the arm hides part of the board are dropped), PnP on the rectified left image (no distortion).
                base-T-zed = the pose that best reprojects those corners onto the wrist chain's boards (the ZED does
                not move the boards: its bias relative to the wrist chain stays visible).
Numbers (what the push needs, entry 2026-10-30 14:35: ZED-vs-wrist relative bias <= ~0.5 mm):
  - wrist chain spread: board corners in base from every image , per camera
  - camera_1 vs camera_2: the board from each camera's own solve, corner disagreement [mm]
  - ZED vs wrist (needs >= 2 placements): base-T-zed fitted without placement k, board k's corners from the ZED vs from
    the wrist chain: mean offset (= the relative bias, base x/y/z) and rms / max [mm]. With one placement this cannot be
    measured (the ZED pose is fitted to that same board), only the in-sample residual is printed.
Board: 9 x 12 squares of 30 mm = 8 x 11 inner corners (the 10-29 board). Corner order is made unique (dark cell
first): the ZED sees the board from the opposite side, where the detector may number the corners from the other end.
CALIB_BOARD=charuco: the rigid 11 x 8 ChArUco board (30 mm); charuco_a4: the paper one (see BOARD below).

  board_calib.py --plan [--board-xy 0.5,0] [--per-cam 12] > plan.json   wrist set-points (nominal mount geometry)
  board_calib.py RUN [RUN2 ...] [--out DIR]                               solve; RUN = <boardcal dir>/handeye
  board_calib.py --selftest                                               synthetic images + poses, known answer
Writes DIR/board_calib.json (all numbers) and DIR/zed_static_camera.yaml (static_cameras: - name: zed with
T_base_optical: left rectified optical frame, z forward / x right / y down, in the robot base frame).
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
MOUNT_CFG = os.path.join(HERE, "..", "..", "ci_mpc_perception", "config", "wrist_mount_2x_gemini_sim.yaml")
# Board (CALIB_BOARD env): "checker" (default): the 10-29 board, 9 x 12 squares of 30 mm = 8 x 11 inner corners.
# "charuco": the rigid 11 x 8 ChArUco board, 30 mm squares, 22 mm markers (21.8 mm measured), DICT_4X4_50, legacy
#   (pre-OpenCV-4.6) pattern = 10 x 7 inner corners with unique ids. ZED HD2K frame of it (2026-11-18): 70/70 corners,
#   frame-to-frame noise 0.04 px, 0.37 px rms after averaging (= 0.17 mm on the board; per-corner print / detection
#   scatter, bend < 0.25 mm); a 2x downsampled copy (~HD720): 0.43 px = 0.4 mm -> capture the ZED at HD2K.
# "charuco_a4": the paper 9 x 13 board, 20 mm squares, 15 mm markers, DICT_5X5_100 (squaresX = 9). Paper print, not
#   flat (ZED: 1.1 px rms, 3.7 px at one end) and its markers sit 2.5 mm from the corners: wrist use only, if at all.
# CHARUCO="SXxSY,square,marker,DICT[,legacy]" overrides the preset.
BOARD = os.environ.get("CALIB_BOARD", "checker")
_PRESETS = {"charuco": "11x8,0.030,0.022,DICT_4X4_50,legacy", "charuco_a4": "9x13,0.020,0.015,DICT_5X5_100"}
if BOARD in _PRESETS:
    _c = os.environ.get("CHARUCO", _PRESETS[BOARD]).split(",")
    CH_SQUARES = tuple(int(v) for v in _c[0].split("x"))
    SQ, CH_MARKER, CH_DICT = float(_c[1]), float(_c[2]), _c[3]
    CH_LEGACY = len(_c) > 4 and _c[4] == "legacy" or bool(os.environ.get("CHARUCO_LEGACY"))
    BOARD = "charuco"
    COLS, ROWS = CH_SQUARES[0] - 1, CH_SQUARES[1] - 1
    MIN_CORNERS = int(os.environ.get("CHARUCO_MIN_CORNERS", "12"))  # and >= 3 distinct rows and columns
elif BOARD == "checker":
    COLS, ROWS, SQ = 11, 8, 0.03
else:
    sys.exit(f"CALIB_BOARD={BOARD}: charuco or checker")
EE_TCP_Z = 0.1114      # EE TCP from the flange: Franka Hand 103.4 mm + 8 mm ring (old v1 profile); planning
SPACER = 0.003         # mount frame M = hand mounting face = flange + 3 mm bracket plate (user 2026-11-13)
R_HOME = np.diag([1.0, -1.0, -1.0])  # EE orientation at home (fr3 ready pose, EE x forward, z down)


# ---------------------------------------------------------------- geometry helpers
def Tmat(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.ravel(t)
    return T


def inv(T):
    R, t = T[:3, :3], T[:3, 3]
    return Tmat(R.T, -R.T @ t)


def vec2T(v):
    return Tmat(cv2.Rodrigues(np.asarray(v[:3], float))[0], v[3:6])


def T2vec(T):
    return np.r_[cv2.Rodrigues(T[:3, :3])[0].ravel(), T[:3, 3]]


def rot_err(R):
    return float(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def board_points():
    g = np.zeros((ROWS * COLS, 3))
    g[:, :2] = np.mgrid[0:COLS, 0:ROWS].T.reshape(-1, 2) * SQ
    return g


OBJ = board_points()
BOARD_CENTRE = OBJ.mean(0)


def vis(u):
    """(board points, image points) of the detected corners (u: N x 2, NaN rows = corner not seen)."""
    m = ~np.isnan(u[:, 0])
    return OBJ[m], u[m]


def pnp(u, K, D, **kw):
    """cv2.solvePnP on the detected corners only."""
    o, uu = vis(u)
    return cv2.solvePnP(o, np.ascontiguousarray(uu), K, D, **kw)


def rres(proj, u):
    """Reprojection residual (proj - u, flattened); corners not seen contribute 0 (fixed vector length)."""
    return np.nan_to_num(proj.reshape(-1, 2) - u).ravel()


def tf(T, P):
    return P @ T[:3, :3].T + T[:3, 3]


def nominal_mount(tcp_z=EE_TCP_Z, T_flange_ee=None):
    """EE-T-cam per wrist camera from the sim mount config (nominal: planning, labels, selftest).
    T_flange_ee: the EE frame in the flange frame (default: hand-style EE, yaw -45 deg, tcp_z along the axis).
    Mount frame M = flange + 8 mm ring, x along the (former) hand x = flange yaw -45 deg."""
    import yaml
    cfg = yaml.safe_load(open(MOUNT_CFG))
    c45, s45 = np.cos(-np.pi / 4), np.sin(-np.pi / 4)
    T_f_M = Tmat(np.array([[c45, -s45, 0], [s45, c45, 0], [0, 0, 1]]), [0, 0, SPACER])
    if T_flange_ee is None:
        T_flange_ee = Tmat(T_f_M[:3, :3], [0, 0, tcp_z])
    T_ee_M = inv(T_flange_ee) @ T_f_M
    out = {}
    for c in cfg["cameras"]:
        z, x = np.array(c["z_axis"], float), np.array(c["x_axis"], float)
        z /= np.linalg.norm(z)
        x -= z * (x @ z)
        x /= np.linalg.norm(x)
        out[c["name"]] = T_ee_M @ Tmat(np.c_[x, np.cross(z, x), z], c["position"])
    return out


NOM_K = np.array([[613.0, 0, 640], [0, 613.0, 400], [0, 0, 1]])  # Gemini 305 colour 1280x800 (10-29 factory fx 613.4)
NOM_SIZE = (1280, 800)


# ---------------------------------------------------------------- corner detection with a unique order
_CH = {}


def charuco_board():
    if not _CH:
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, CH_DICT))
        b = cv2.aruco.CharucoBoard(CH_SQUARES, SQ, CH_MARKER, d)
        if CH_LEGACY:  # boards generated with OpenCV < 4.6 (differs only for an even row count)
            b.setLegacyPattern(True)
        P = np.asarray(b.getChessboardCorners(), float) - [SQ, SQ, 0]
        assert np.abs(P - OBJ).max() < 1e-6, "ChArUco corner numbering != board_points()"
        prm = cv2.aruco.DetectorParameters()
        prm.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        cp = cv2.aruco.CharucoParameters()
        cp.minMarkers = 2  # a corner needs both neighbouring markers (default 2): no single-marker guesses
        _CH.update(board=b, det=cv2.aruco.CharucoDetector(b, cp, prm))
    return _CH


def detect(img):
    """Board corners N x 2 (N = ROWS*COLS, row-major) or None. Checker: every corner, ordered from the dark-cell end.
    ChArUco: NaN rows for corners not seen; None below MIN_CORNERS or fewer than 3 distinct rows / columns. Small
    boards (< 25 px squares) are detected on a 2x upsampled image as well (keep whichever finds more corners)."""
    if BOARD == "charuco":
        det = charuco_board()["det"]
        best = None
        for scale in (1, 2):
            im = img if scale == 1 else cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            cc, ci, _, _ = det.detectBoard(im)
            if ci is not None and (best is None or len(ci) > len(best[1])):
                # resize pixel centres: source x = (x' + 0.5) / scale - 0.5
                best = ((cc.reshape(-1, 2).astype(np.float64) + 0.5) / scale - 0.5, ci.ravel())
            if best is not None and scale == 1 and len(best[1]) >= 0.8 * ROWS * COLS:
                break
            if scale == 1 and best is not None:  # squares already large: upsampling does not help
                sq = np.median(np.linalg.norm(np.diff(best[0][:2], axis=0), axis=1)) if len(best[1]) > 1 else 0
                if sq > 25 and len(best[1]) >= MIN_CORNERS:
                    break
        if best is None or len(best[1]) < MIN_CORNERS:
            return None
        ids = best[1]
        if len(np.unique(ids // COLS)) < 3 or len(np.unique(ids % COLS)) < 3:
            return None
        u = np.full((ROWS * COLS, 2), np.nan)
        u[ids] = best[0]
        # re-refine every corner on the original image: OpenCV 4.12's CharucoDetector output is offset by ~+0.5 px in
        # x and y (synthetic boards, 2026-11-18: bias 0.47-0.50 px, after this 0.00-0.02 px, mean error 0.02-0.16 px).
        # Half-window 1.0 x the marker-to-corner gap (0.6-1.2 tie on real ZED frames, 1.5+ worse; synthetic: <= 1.0) along the shorter-looking square side: clear of the markers.
        g = u.reshape(ROWS, COLS, 2)
        # square size along the more foreshortened board axis (the markers are closest to the corners there)
        dd = [np.linalg.norm(np.diff(g, axis=ax), axis=2) for ax in (0, 1)]
        dd = [np.nanmedian(x) for x in dd if np.isfinite(x).any()]
        sq = float(min(dd)) if dd else 20.0
        margin = (SQ - CH_MARKER) / 2 / SQ  # marker-to-corner gap as a fraction of the square
        w = max(2, int(round(float(os.environ.get("CHARUCO_WIN", "1.0")) * margin * sq)))
        m = ~np.isnan(u[:, 0])
        r = cv2.cornerSubPix(img, u[m].astype(np.float32).reshape(-1, 1, 2), (w, w), (-1, -1),
                             (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.001)).reshape(-1, 2)
        moved = np.linalg.norm(r - u[m], axis=1)
        rr = r.astype(np.float64)
        rr[moved >= 1.5] = np.nan  # refinement ran off: a mis-interpolated corner (real ZED frame 11-18: 5 px off)
        u[m] = rr
        if n_seen(u) < MIN_CORNERS:
            return None
        return u
    ok, c = cv2.findChessboardCornersSB(img, (COLS, ROWS), flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if not ok:
        return None
    c = c.reshape(ROWS, COLS, 2).astype(np.float64)

    def cell(r, k):  # mean intensity around the centre of the cell between corners (r,k)..(r+1,k+1)
        p = c[r:r + 2, k:k + 2].reshape(4, 2)
        m = p.mean(0)
        pts = (m + 0.25 * (p - m)).round().astype(int)
        h, w = img.shape[:2]
        pts[:, 0], pts[:, 1] = pts[:, 0].clip(0, w - 1), pts[:, 1].clip(0, h - 1)
        return float(np.mean([img[y, x] for x, y in pts] + [img[int(round(m[1])), int(round(m[0]))]]))

    # cell (0,0) and its 180-deg partner (ROWS-2, COLS-2) have opposite colours on this board: dark one first
    if cell(0, 0) > cell(ROWS - 2, COLS - 2):
        c = c[::-1, ::-1]
    return c.reshape(-1, 2)


def rms_px(fun):
    """rms reprojection [px] over the corners actually seen (rres gives exact zeros for the others)."""
    r = (np.asarray(fun).reshape(-1, 2) ** 2).sum(1)
    r = r[r > 0]
    return float(np.sqrt(r.mean())) if len(r) else 0.0


def n_seen(u):
    return int((~np.isnan(u[:, 0])).sum())


# ---------------------------------------------------------------- static-pixel masks (fingers / bracket in view)
def static_masks(run_dir, out_npz, thresh=6.0, dilate=25):
    """Per wrist camera: pixels that barely change over all captured images (rigid to the camera: hand fingers,
    bracket) -> mask (True = blocked), dilated. Saved as npz {cam: mask}."""
    meta = json.load(open(os.path.join(run_dir, "poses.json")))
    masks = {}
    for c in meta.get("cams", []):
        ims = [cv2.imread(os.path.join(run_dir, p["imgs"][c]), cv2.IMREAD_GRAYSCALE) for p in meta["poses"]
               if p.get("imgs", {}).get(c)]
        if len(ims) < 8:
            continue
        sd = np.std(np.array(ims, np.float32), axis=0)
        m = (cv2.GaussianBlur(sd, (21, 21), 0) < thresh).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
        keep = np.zeros_like(m)
        for k in range(1, n):  # only sizeable blobs (fingers, bracket): drop small static texture patches
            if stats[k, cv2.CC_STAT_AREA] > 4000:
                keep[lab == k] = 1
        keep = cv2.dilate(keep, np.ones((dilate, dilate), np.uint8))
        masks[c] = keep.astype(bool)
        print(f"{c}: static region {keep.mean() * 100:.1f} % of the image", file=sys.stderr)
    np.savez_compressed(out_npz, **masks)
    return masks


# ---------------------------------------------------------------- planning
def plan(board_xy, per_cam, table_z=0.0, margin=None, box=0.35, seed=0, cams=None, board_yaw=None, p_home=None,
         r_home=None, masks=None):
    """Wrist set-points (TCP position + world rotation) where a camera sees the whole board.
    cams: EE-T-cam per camera (default: nominal mount); board_yaw: board x axis in base [rad] (default: either way)."""
    cams = cams or nominal_mount()
    if margin is None:  # whole board this far inside the image (ChArUco: partial views still count, plan closer)
        margin = 0.05 if BOARD == "charuco" else 0.15
    names = sorted(cams)
    # FK at Q_HOME (EE pointing down): 0.4784 m with the 111.9 mm TCP
    P_HOME = np.array([0.3069, 0.0, 0.4784 + 0.1119 - EE_TCP_Z]) if p_home is None else np.asarray(p_home, float)
    R_HOME = globals()["R_HOME"] if r_home is None else np.asarray(r_home, float)
    test_pts = []
    for yaw in ((0.0, np.pi / 2) if board_yaw is None else (board_yaw,)):  # unknown yaw: both orientations
        Rb = cv2.Rodrigues(np.array([0, 0, yaw]))[0]
        ext = np.array([[-SQ, -SQ, 0], [COLS * SQ, -SQ, 0], [COLS * SQ, ROWS * SQ, 0], [-SQ, ROWS * SQ, 0]]) - BOARD_CENTRE
        test_pts.append(ext @ Rb.T + [board_xy[0], board_xy[1], table_z])
    test_pts = np.vstack(test_pts)
    centre = np.array([board_xy[0], board_xy[1], table_z])

    def search(margin, box, angs, ylim, ex):
        cand = {n: [] for n in names}
        for z in (0.28, 0.33, 0.38, 0.43):
            for dx in np.arange(-0.2 - ex, 0.201 + ex, 0.05):
                for dy in np.arange(-0.2 - ex, 0.201 + ex, 0.05):
                    p = np.array([board_xy[0] + dx, board_xy[1] + dy, z])
                    if np.linalg.norm(p - P_HOME) > box or not (0.30 <= p[0] <= 0.65 and abs(p[1]) <= ylim):
                        continue
                    if np.hypot(p[0], p[1]) < 0.40 + 1.0 * (0.43 - z):  # low and close to the base folds the elbow
                        continue  # (joint 4 within 0.07 rad of its limit at (0.32, -0.07, 0.28), plan_ik_check.py)
                    for ax in angs:
                        for ay in angs:
                            for az in (-0.6, -0.3, 0, 0.3, 0.6):
                                R = cv2.Rodrigues(np.array([ax, ay, az], float))[0] @ R_HOME
                                T_be = Tmat(R, p)
                                for n in names:
                                    T_bc = T_be @ cams[n]
                                    if T_bc[2, 3] < table_z + 0.15:
                                        continue
                                    Pc = tf(inv(T_bc), test_pts)
                                    if (Pc[:, 2] < 0.15).any():
                                        continue
                                    u = Pc[:, :2] / Pc[:, 2:] * NOM_K[0, 0] + NOM_K[:2, 2]
                                    mx, my = margin * NOM_SIZE[0], margin * NOM_SIZE[1]
                                    if not ((u[:, 0] > mx) & (u[:, 0] < NOM_SIZE[0] - mx) & (u[:, 1] > my)
                                            & (u[:, 1] < NOM_SIZE[1] - my)).all():
                                        continue
                                    if masks and n in masks:  # board outline must not touch the static region
                                        mk = masks[n]
                                        canvas = np.zeros(mk.shape, np.uint8)
                                        for kk in range(0, len(u), 4):
                                            cv2.fillConvexPoly(canvas, u[kk:kk + 4].round().astype(np.int32), 1)
                                        if (canvas.astype(bool) & mk).any():
                                            continue
                                    ray = centre - T_bc[:3, 3]
                                    dist = np.linalg.norm(ray)
                                    if not 0.25 <= dist <= 0.65 or -ray[2] / dist < np.cos(np.radians(50)):
                                        continue
                                    cand[n].append((p, R, T_bc[:3, 3], T_bc[:3, 2]))
        return cand

    # widen the search step by step when a camera has too few views (board far to one side, 2026-11-18: camera_1 had
    # 1 / 6 candidates for a board at y +0.23 / +0.13); every plan still passes plan_ik_check (joint limits, clearance)
    A0, A1 = (-0.3, -0.15, 0, 0.15, 0.3), (-0.45, -0.3, -0.15, 0, 0.15, 0.3, 0.45)
    levels = [(margin, box, A0, 0.25, 0.0), (margin, box + 0.05, A1, 0.30, 0.05),
              (0.6 * margin, box + 0.10, A1, 0.32, 0.10)]
    for lv, prm in enumerate(levels):
        cand = search(*prm)
        short = {n: len(cand[n]) for n in names if len(cand[n]) < min(8, per_cam)}
        if not short:
            break
        if lv + 1 < len(levels):
            print(f"plan: too few views {short} (board at {board_xy}): widening the search (level {lv + 1})",
                  file=sys.stderr)
    chosen = []
    for n in names:
        C = cand[n]
        if len(C) < min(4, per_cam):  # after the widest search: fewer than 4 views is not worth a run
            sys.exit(f"plan: only {len(C)} candidate poses for {n} (board at {board_xy}): move the board towards the "
                     f"robot's centre line")
        k_cam = min(per_cam, len(C))
        if k_cam < per_cam:
            print(f"plan: {n}: only {len(C)} candidate poses, using all (wanted {per_cam})", file=sys.stderr)
        feat = np.array([np.r_[c[2] / 0.1, c[3] / 0.15, cv2.Rodrigues(c[1])[0].ravel() / 0.3] for c in C])
        sel = [int(np.argmin(np.linalg.norm(feat - feat.mean(0), axis=1)))]
        d = np.linalg.norm(feat - feat[sel[0]], axis=1)
        while len(sel) < k_cam:  # farthest-point sampling: spread positions, view directions, rotations
            i = int(np.argmax(d))
            sel.append(i)
            d = np.minimum(d, np.linalg.norm(feat - feat[i], axis=1))
        chosen += [(n, C[i][0], C[i][1]) for i in sel]
    order, cur, curR, left = [], P_HOME, R_HOME, list(range(len(chosen)))
    while left:  # nearest-neighbour tour from home
        j = min(left, key=lambda k: np.linalg.norm(chosen[k][1] - cur) + 0.15 * rot_err(chosen[k][2] @ curR.T))
        order.append(j)
        cur, curR = chosen[j][1], chosen[j][2]
        left.remove(j)
    poses = [{"p": P_HOME.tolist(), "R": R_HOME.tolist(), "for": "home (ZED clear view)"}]
    poses += [{"p": chosen[j][1].round(4).tolist(), "R": chosen[j][2].round(6).tolist(), "for": chosen[j][0]}
              for j in order]
    poses.append({"p": P_HOME.tolist(), "R": R_HOME.tolist(), "for": "home (ZED clear view)"})
    return {"board_xy": [float(v) for v in board_xy], "board_yaw": board_yaw, "table_z": table_z, "box": box, "poses": poses,
            "note": "absolute TCP set-points (EE = Desk profile frame); arm_id_real.py handeye --he-plan"}


# ---------------------------------------------------------------- loading a boardcal run
def load_run(d):
    meta = json.load(open(os.path.join(d, "poses.json")))
    cams = meta.get("cams") or ["camera"]
    run = {"dir": d, "cams": {}, "T_be": [np.array(p["T_base_ee"]) for p in meta["poses"]]}
    for c in cams:
        fn = os.path.join(d, f"camera_info_{c}.json") if "cams" in meta else os.path.join(d, "camera_info.json")
        info = json.load(open(fn))
        K, D = np.array(info["K"]).reshape(3, 3), np.array(info["D"], float)
        dets = []
        jc = os.path.join(os.path.dirname(os.path.abspath(d)), "joint_calib.json")
        moving = {int(k.split("_")[1]) for k, v in (json.load(open(jc)).get("still_mrad", {}).items()
                                                     if os.path.isfile(jc) else []) if k.startswith("pose_") and v > 1.0}
        for i, p in enumerate(meta["poses"]):
            if i in moving:  # arm still ringing at the capture (> 1 mrad joint p2p over 0.5 s)
                continue
            f = p["imgs"].get(c) if "imgs" in p else p["img"]
            if f is None:  # this camera had no (fresh) board image at this pose
                continue
            img = cv2.imread(os.path.join(d, f), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            if (img.shape[1], img.shape[0]) != (info["width"], info["height"]):
                sys.exit(f"{f}: image {img.shape[::-1]} != camera_info {info['width']}x{info['height']}")
            u = detect(img)
            if u is not None:
                dets.append((i, u))
        run["cams"][c] = {"K": K, "D": D, "dets": dets}
        print(f"{d}: {c}: board in {len(dets)}/{len(meta['poses'])} images"
              + (f" ({len(moving)} poses skipped: arm still moving)" if moving else ""), flush=True)
    run["T_flange_ee"] = np.array(meta["T_flange_ee"]) if "T_flange_ee" in meta else None
    sf = os.path.join(os.path.dirname(os.path.abspath(d)), "gemini_serials.txt")
    run["serials"] = dict(line.split()[:2] for line in open(sf) if line.strip()) if os.path.isfile(sf) else {}
    zd = os.path.join(os.path.dirname(os.path.abspath(d)), "zed")
    run["zed"] = load_zed(zd) if os.path.isdir(zd) else None
    if run["zed"] is None:
        print(f"{d}: no ZED frames ({zd})")
    run["zed_alt"] = {}  # e.g. zed_hd720: a few frames at the tracker's resolution after the arm run (same board)
    for zd2 in sorted(g for g in glob.glob(zd + "_*") if os.path.isdir(g)):
        z2 = load_zed(zd2)
        if z2 is not None:
            run["zed_alt"][os.path.basename(zd2)] = z2
    return run


def merge_runs(runs):
    """Several capture runs of the same board placement -> one run (poses concatenated, ZED from every run)."""
    out = {"dir": "+".join(r["dir"] for r in runs), "cams": {}, "T_be": [], "serials": {}, "zed_alt": {},
           "T_flange_ee": runs[0].get("T_flange_ee")}
    for r in runs:
        off = len(out["T_be"])
        out["T_be"] += r["T_be"]
        out["serials"].update(r.get("serials", {}))
        for c, v in r["cams"].items():
            o = out["cams"].setdefault(c, {"K": v["K"], "D": v["D"], "dets": []})
            o["dets"] += [(i + off, u) for i, u in v["dets"]]
        for k, z in r.get("zed_alt", {}).items():
            out["zed_alt"].setdefault(k, z)
    zs = [r["zed"] for r in runs if r.get("zed") is not None]
    if zs:  # pool the ZED corners of all runs (same board, same ZED): weight by frames
        n = sum(z["n"] for z in zs)
        Us, w = np.array([z["U"] for z in zs]), np.array([z["n"] for z in zs], float)[:, None, None]
        wv = w * ~np.isnan(Us)
        with np.errstate(invalid="ignore"):
            U = np.nansum(Us * w, 0) / wv.sum(0)
        ok, rv, tv = pnp(U, zs[0]["K"], None)
        jump = max(np.linalg.norm(tf(z["T_zb"], BOARD_CENTRE[None]) - tf(zs[0]["T_zb"], BOARD_CENTRE[None])) for z in zs)
        print(f"merged {len(runs)} runs as one placement; ZED board centre differs by up to {jump * 1000:.2f} mm between "
              f"runs{'  <- BOARD OR ZED MOVED?' if jump > 0.002 else ''}")
        out["zed"] = {**zs[0], "U": U, "T_zb": Tmat(cv2.Rodrigues(rv)[0], tv), "n": n}
    else:
        out["zed"] = None
    return out


def load_zed(d):
    calib = json.load(open(os.path.join(d, "zed_calib.json")))
    K = np.array([[calib["fx"], 0, calib["cx"]], [0, calib["fy"], calib["cy"]], [0, 0, 1]])
    from concurrent.futures import ThreadPoolExecutor  # cv2 releases the GIL: frames in parallel
    files = sorted(glob.glob(os.path.join(d, "zed_*.png")))
    with ThreadPoolExecutor(max(1, (os.cpu_count() or 4) - 4)) as ex:
        us = [u for u in ex.map(lambda f: detect(cv2.imread(f, cv2.IMREAD_GRAYSCALE)), files) if u is not None]
    print(f"{d}: ZED board in {len(us)}/{len(files)} frames", flush=True)
    return zed_from_corners(K, us, calib, d)


def zed_from_corners(K, us, calib, d=""):
    if len(us) < 3:
        print(f"ZED: board detected in only {len(us)} frames: no ZED pose")
        return None
    poses = []
    for u in us:
        ok, rv, tv = pnp(u, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
        poses.append(Tmat(cv2.Rodrigues(rv)[0], tv))
    ctr = np.array([tf(T, BOARD_CENTRE[None])[0] for T in poses])
    dev = np.linalg.norm(ctr - np.median(ctr, 0), axis=1)
    keep = dev < max(0.002, 4 * np.median(dev) + 1e-4)  # frames off by > 2 mm: board moved / bad detection
    import warnings
    with warnings.catch_warnings():  # corners never seen stay NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        U = np.nanmean([u for u, k in zip(us, keep) if k], 0)
    ok, rv, tv = pnp(U, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
    if BOARD == "charuco":  # a mis-interpolated ChArUco corner (5 px on a real ZED frame, 11-18): drop it
        rep = np.linalg.norm(cv2.projectPoints(OBJ, rv, tv, K, None)[0].reshape(-1, 2) - U, axis=1)
        bad = rep > max(1.5, 5 * np.nanmedian(rep))
        if bad.any():
            print(f"ZED: {int(bad.sum())} corner(s) off by > 1.5 px dropped")
            U = U.copy()
            U[bad] = np.nan
            ok, rv, tv = pnp(U, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
    T = Tmat(cv2.Rodrigues(rv)[0], tv)
    rep = cv2.projectPoints(OBJ, rv, tv, K, None)[0].reshape(-1, 2) - U
    print(f"ZED: {keep.sum()}/{len(us)} frames used, per-frame board centre std "
          f"{(ctr[keep].std(0) * 1000).round(2).tolist()} mm, board centre at {np.linalg.norm(tf(T, BOARD_CENTRE[None])[0]):.3f} m, "
          f"reprojection rms {np.sqrt(np.nanmean((rep ** 2).sum(1))):.3f} px, {n_seen(U)}/{len(U)} corners")
    return {"K": K, "U": U, "T_zb": T, "n": int(keep.sum()), "n_full": len(us), "calib": calib,
            "frame_std_mm": (ctr[keep].std(0) * 1000).tolist()}


# ---------------------------------------------------------------- wrist chain solve
def wrist_init(runs, cam):
    """EE-T-cam from cv2.calibrateHandEye on the placement with most views (board static within a placement)."""
    best = None
    for r in runs:
        c = r["cams"].get(cam)
        if c is None or len(c["dets"]) < 3:
            continue
        T_be, T_cb = [], []
        for i, u in c["dets"]:
            ok, rv, tv = pnp(u, c["K"], c["D"])
            T_be.append(r["T_be"][i])
            T_cb.append(Tmat(cv2.Rodrigues(rv)[0], tv))
        if best is None or len(T_be) > len(best[0]):
            best = (T_be, T_cb)
    if best is None:
        return None
    R, t = cv2.calibrateHandEye([T[:3, :3] for T in best[0]], [T[:3, 3] for T in best[0]],
                                [T[:3, :3] for T in best[1]], [T[:3, 3] for T in best[1]],
                                method=cv2.CALIB_HAND_EYE_HORAUD)
    return Tmat(R, t)


def board_init(run, cams, T_ec):
    Ps = []
    for cam in cams:
        c = run["cams"].get(cam)
        for i, u in (c["dets"] if c else []):
            ok, rv, tv = pnp(u, c["K"], c["D"])
            Ps.append(run["T_be"][i] @ T_ec[cam] @ Tmat(cv2.Rodrigues(rv)[0], tv))
    if not Ps:
        return None
    Rm = Ps[0][:3, :3]
    rv = np.mean([cv2.Rodrigues(P[:3, :3] @ Rm.T)[0].ravel() for P in Ps], 0)
    return Tmat(cv2.Rodrigues(rv)[0] @ Rm, np.mean([P[:3, 3] for P in Ps], 0))


def wrist_solve(runs, cams, fixed=None):
    """Joint least squares: EE-T-cam per camera + base-T-board per placement, corner reprojection [px].
    fixed: {cam: EE-T-cam} from a saved hand-eye: then only the boards are solved."""
    T_ec = {}
    for cam in cams:
        T = fixed[cam] if fixed else wrist_init(runs, cam)
        if T is None:
            raise RuntimeError(f"{cam}: fewer than 3 images with the board in every placement")
        T_ec[cam] = T
    T_bb = [board_init(r, cams, T_ec) for r in runs]
    use = [k for k, T in enumerate(T_bb) if T is not None]
    x0 = np.r_[[T2vec(T_ec[c]) for c in cams], [T2vec(T_bb[k]) for k in use]].ravel()
    if fixed:
        x_fix = x0[:6 * len(cams)].copy()
    obs = []  # (cam idx, placement slot, T_be, u, K, D)
    for s, k in enumerate(use):
        for ci, cam in enumerate(cams):
            c = runs[k]["cams"].get(cam)
            for i, u in (c["dets"] if c else []):
                obs.append((ci, s, runs[k]["T_be"][i], u, c["K"], c["D"]))
    nc = len(cams)

    def resid(x):
        if fixed:
            x = np.r_[x_fix, x]
        X = x.reshape(-1, 6)
        Tec = [vec2T(v) for v in X[:nc]]
        Tbb = [vec2T(v) for v in X[nc:]]
        out = []
        for ci, s, Tbe, u, K, D in obs:
            T_cb = inv(Tbe @ Tec[ci]) @ Tbb[s]
            rv = cv2.Rodrigues(T_cb[:3, :3])[0]
            out.append(rres(cv2.projectPoints(OBJ, rv, T_cb[:3, 3], K, D)[0], u))
        return np.concatenate(out)

    sol = least_squares(resid, x0[6 * nc:] if fixed else x0, x_scale="jac", method="lm")
    X = (np.r_[x_fix, sol.x] if fixed else sol.x).reshape(-1, 6)
    T_ec = {c: vec2T(X[i]) for i, c in enumerate(cams)}
    T_bb_out = [None] * len(runs)
    for s, k in enumerate(use):
        T_bb_out[k] = vec2T(X[nc + s])
    return T_ec, T_bb_out, rms_px(sol.fun)


def spread(runs, cam, T_ec, T_bb):
    """Board corners in base from every image (PnP + FK + hand-eye) vs the solved board: rms / max [mm]."""
    dev = []
    for k, r in enumerate(runs):
        c = r["cams"].get(cam)
        if c is None or T_bb[k] is None:
            continue
        ref = tf(T_bb[k], OBJ)
        for i, u in c["dets"]:
            ok, rv, tv = pnp(u, c["K"], c["D"])
            P = tf(r["T_be"][i] @ T_ec @ Tmat(cv2.Rodrigues(rv)[0], tv), OBJ)
            dev.append(np.linalg.norm(P - ref, axis=1))
    dev = np.array(dev)
    return {"n_images": len(dev), "corner_rms_mm": float(np.sqrt((dev ** 2).mean()) * 1000),
            "corner_max_mm": float(dev.max() * 1000)}


def corner_diff(Ta, Tb):
    d = tf(Ta, OBJ) - tf(Tb, OBJ)
    n = np.linalg.norm(d, axis=1)
    return {"mean_offset_mm": (d.mean(0) * 1000).round(3).tolist(), "rms_mm": float(np.sqrt((n ** 2).mean()) * 1000),
            "max_mm": float(n.max() * 1000)}


# ---------------------------------------------------------------- ZED pose
def zed_fit(runs, T_bb, ks, alt=None):
    """base-T-zed minimising the ZED corner reprojection onto the given placements' wrist-chain boards."""
    get = (lambda r: r["zed"]) if alt is None else (lambda r: r.get("zed_alt", {}).get(alt))
    ks = [k for k in ks if get(runs[k]) is not None and T_bb[k] is not None]
    if not ks:
        return None
    z0 = get(runs[ks[0]])
    x0 = T2vec(T_bb[ks[0]] @ inv(z0["T_zb"]))

    def resid(x):
        T_zb_ = inv(vec2T(x))
        out = []
        for k in ks:
            z = get(runs[k])
            T = T_zb_ @ T_bb[k]
            rv = cv2.Rodrigues(T[:3, :3])[0]
            out.append(rres(cv2.projectPoints(OBJ, rv, T[:3, 3], z["K"], None)[0], z["U"]))
        return np.concatenate(out)
    sol = least_squares(resid, x0, x_scale="jac", method="lm")
    return vec2T(sol.x), rms_px(sol.fun)


def solve_all(runs, fixed=None):
    cams = sorted({c for r in runs for c in r["cams"]})
    if fixed:
        missing = [c for c in cams if c not in fixed]
        if missing:
            raise RuntimeError(f"saved hand-eye has no camera for {missing} (serials {runs[0].get('serials')})")
    T_ec, T_bb, rep = wrist_solve(runs, cams, fixed)
    res = {"placements": [r["dir"] for r in runs], "cams": {}, "wrist_reproj_rms_px": rep,
           "handeye": "fixed (saved)" if fixed else "solved", "serials": runs[0].get("serials", {})}
    print(f"\nwrist chain ({'saved hand-eye, boards only' if fixed else 'joint hand-eye + boards'}, {len(cams)} cameras,"
          f" {len(runs)} placements): reprojection rms {rep:.3f} px")
    nom = nominal_mount(T_flange_ee=runs[0].get("T_flange_ee"))
    res["T_flange_ee"] = runs[0]["T_flange_ee"].tolist() if runs[0].get("T_flange_ee") is not None else None
    for c in cams:
        s = spread(runs, c, T_ec[c], T_bb)
        match = min(nom, key=lambda n: np.linalg.norm(nom[n][:3, 3] - T_ec[c][:3, 3])) if c.startswith("camera") else ""
        dn = np.linalg.norm(nom[match][:3, 3] - T_ec[c][:3, 3]) * 1000 if match else float("nan")
        res["cams"][c] = {"T_ee_cam": T_ec[c].tolist(), **s, "nearest_nominal": match, "nominal_dist_mm": dn}
        print(f"  {c}: spread rms {s['corner_rms_mm']:.2f} / max {s['corner_max_mm']:.2f} mm over {s['n_images']} images;"
              f" EE-T-cam t {(T_ec[c][:3, 3] * 1000).round(1).tolist()} mm (nearest nominal {match}, {dn:.1f} mm off)")
    if len(cams) == 2:  # each camera's own solve: where does each put the board?
        own = {}
        for c in cams:
            try:
                own[c] = wrist_solve(runs, [c], fixed)[1]
            except RuntimeError as e:
                print(f"  {c} alone: {e}")
        if len(own) == 2:
            res["cam_vs_cam"] = [corner_diff(own[cams[0]][k], own[cams[1]][k]) if own[cams[0]][k] is not None
                                 and own[cams[1]][k] is not None else None for k in range(len(runs))]
            for k, d in enumerate(res["cam_vs_cam"]):
                if d:
                    print(f"  placement {k}: {cams[0]} vs {cams[1]} board corners: offset {d['mean_offset_mm']} mm, "
                          f"rms {d['rms_mm']:.2f}, max {d['max_mm']:.2f} mm")
    res["T_base_board"] = [T.tolist() if T is not None else None for T in T_bb]
    zk = [k for k, r in enumerate(runs) if r["zed"] is not None]
    fit = zed_fit(runs, T_bb, zk)
    if fit is None:
        print("no ZED pose (no placement with ZED corners)")
        return res, None
    T_bz, zrep = fit
    res["T_base_zed_optical"] = T_bz.tolist()
    res["zed_reproj_rms_px"] = zrep
    res["zed"] = [{"n_frames": r["zed"]["n"], "frame_std_mm": r["zed"]["frame_std_mm"]} if r["zed"] else None
                  for r in runs]
    ins = [corner_diff(T_bz @ runs[k]["zed"]["T_zb"], T_bb[k]) for k in zk]
    res["zed_in_sample"] = ins
    print(f"\nZED (left rectified optical frame) in base: t {(T_bz[:3, 3]).round(4).tolist()} m, reprojection rms "
          f"{zrep:.3f} px over {len(zk)} placement(s)")
    for k, d in zip(zk, ins):
        print(f"  in-sample placement {k}: ZED vs wrist corners offset {d['mean_offset_mm']} mm, rms {d['rms_mm']:.2f}")
    for alt in sorted({a for r in runs for a in r.get("zed_alt", {})}):
        f2 = zed_fit(runs, T_bb, range(len(runs)), alt)
        if f2 is None:
            continue
        T2, rep2 = f2
        P = np.vstack([tf(T, OBJ) for T in T_bb if T is not None])  # workspace points: the boards
        dd = np.linalg.norm(tf(T2 @ inv(T_bz), P) - P, axis=1) * 1000
        res.setdefault("zed_alt", {})[alt] = {"T_base_zed_optical": T2.tolist(), "reproj_rms_px": rep2,
                                              "vs_main_on_boards_rms_mm": float(np.sqrt((dd ** 2).mean())),
                                              "vs_main_on_boards_max_mm": float(dd.max())}
        print(f"  {alt}: pose fitted from those frames differs from the main ZED pose by {np.sqrt((dd ** 2).mean()):.2f}"
              f" mm rms / {dd.max():.2f} max on the board corners (reprojection {rep2:.3f} px)")
    if len(zk) >= 2:
        cv = []
        for k in zk:
            T_k, _ = zed_fit(runs, T_bb, [j for j in zk if j != k])
            d = corner_diff(T_k @ runs[k]["zed"]["T_zb"], T_bb[k])
            d["placement"] = k
            cv.append(d)
            print(f"  HOLD-OUT placement {k}: ZED vs wrist board corners: bias {d['mean_offset_mm']} mm (base x/y/z), "
                  f"rms {d['rms_mm']:.2f}, max {d['max_mm']:.2f} mm")
        res["zed_holdout"] = cv
        b = max(np.linalg.norm(d["mean_offset_mm"][:2]) for d in cv)
        res["zed_holdout_max_xy_bias_mm"] = float(b)
        print(f"  -> worst hold-out in-plane bias {b:.2f} mm (push needs <= ~0.5 mm): "
              f"{'OK' if b <= 0.5 else 'ABOVE the 0.5 mm target'}")
    else:
        print("  one placement only: the ZED-vs-wrist bias is NOT measured (ZED fitted to the same board); "
              "run boardcal again with the board moved / turned for a hold-out number")
    return res, T_bz


def write_out(out, res, T_bz):
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, "board_calib.json"), "w"), indent=1)
    print(f"-> {os.path.join(out, 'board_calib.json')}")
    if T_bz is None:
        return
    rows = ",\n".join("        [" + ", ".join(f"{v: .6f}" for v in row) + "]" for row in T_bz)
    ho = res.get("zed_holdout_max_xy_bias_mm")
    with open(os.path.join(out, "zed_static_camera.yaml"), "w") as f:
        f.write(f"# board_calib.py {' '.join(res['placements'])}\n"
                f"# ZED 2i left rectified optical frame (z forward, x right, y down) in the robot base frame.\n"
                f"# ZED reprojection {res['zed_reproj_rms_px']:.3f} px; hold-out in-plane bias vs wrist chain: "
                f"{'%.2f mm' % ho if ho is not None else 'not measured (one placement)'}\n"
                f"static_cameras:\n  - name: zed\n    T_base_optical:\n      [\n{rows}\n      ]\n")
    print(f"-> {os.path.join(out, 'zed_static_camera.yaml')}")


# ---------------------------------------------------------------- saved hand-eye (fixed config, by camera serial)
HANDEYE_CFG = os.path.join(HERE, "..", "..", "ci_mpc_perception", "config", "wrist_gemini_handeye.yaml")


def save_handeye(path, res, note=""):
    import datetime
    lines = [f"# Wrist Gemini 305 hand-eye (EE = Desk profile frame of the session; optical frame z fwd / x right / y down).",
             f"# EE frame in the flange frame (T_flange_ee): {res.get('T_flange_ee')}",
             f"# board_calib.py {' '.join(res['placements'])}  ({datetime.date.today().isoformat()}) {note}",
             "cameras:"]
    for c, r in res["cams"].items():
        T = np.array(r["T_ee_cam"])
        rows = ", ".join("[" + ", ".join(f"{v: .6f}" for v in row) + "]" for row in T)
        lines += [f"  - serial: {res['serials'].get(c, 'unknown')}",
                  f"    topic_name: {c}",
                  f"    mount_position: {r.get('nearest_nominal', '')}   # nearest camera in wrist_mount_2x_gemini_sim.yaml",
                  f"    spread_rms_mm: {r['corner_rms_mm']:.2f}",
                  f"    T_ee_cam: [{rows}]"]
    open(path, "w").write("\n".join(lines) + "\n")
    print(f"-> hand-eye saved: {path}")


def load_handeye(path, serials):
    """{topic cam name: EE-T-cam} for the serials of this run (cameras matched by serial, not by topic name)."""
    import yaml
    by_serial = {str(c["serial"]): np.array(c["T_ee_cam"], float) for c in yaml.safe_load(open(path))["cameras"]}
    return {cam: by_serial[str(s)] for cam, s in serials.items() if str(s) in by_serial}


def board_from_view(T_be, T_ec, u, K, D):
    """base-T-board from one image (PnP) with a given EE-T-cam."""
    ok, rv, tv = pnp(u, K, D)
    return T_be @ T_ec @ Tmat(cv2.Rodrigues(rv)[0], tv)


def cam_rotation_from_moves(T_be_list, t_cb_list):
    """EE-T-cam rotation from pure EE translations: the board origin seen in the camera moves by -R_cb^T R_be^T dp.
    T_be_list[0] / t_cb_list[0] = reference view; >= 2 more views with independent translations. Kabsch."""
    R_be0 = T_be_list[0][:3, :3]
    A, B = [], []  # A: EE-frame displacement of the board relative to the camera mount, B: seen in the camera
    for T_be, t in zip(T_be_list[1:], t_cb_list[1:]):
        A.append(-(R_be0.T @ (T_be[:3, 3] - T_be_list[0][:3, 3])))
        B.append(t - t_cb_list[0])
    A, B = np.array(A), np.array(B)  # B_k = R_ce A_k  (R_ce = cam-R-EE)
    U, _, Vt = np.linalg.svd(B.T @ A)
    R_ce = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    fit = float(np.linalg.norm(B - A @ R_ce.T, axis=1).max())
    return R_ce.T, fit  # EE-R-cam, worst residual [m]


# ---------------------------------------------------------------- selftest
_TEX = {}


def render_board(K, T_cb, size, px_per_m=4000):
    """Synthetic grey image of the 9x12 board (white border) seen with camera-T-board."""
    n_c, n_r = COLS + 1, ROWS + 1  # squares
    b = int(0.02 * px_per_m)
    s = SQ * px_per_m
    if px_per_m not in _TEX:
        W, H = int(n_c * s) + 2 * b, int(n_r * s) + 2 * b
        tex = np.full((H, W), 235, np.uint8)
        if BOARD == "charuco":
            g = charuco_board()["board"].generateImage((W - 2 * b, H - 2 * b), marginSize=0)
            tex[b:b + g.shape[0], b:b + g.shape[1]] = np.where(g > 128, 235, 25).astype(np.uint8)
            n_r = 0  # squares drawn by OpenCV
        for r in range(n_r):
            for k in range(n_c):
                if (r + k) % 2 == 0:
                    y0, x0 = int(b + r * s), int(b + k * s)
                    tex[y0:int(b + (r + 1) * s), x0:int(b + (k + 1) * s)] = 25
        _TEX[px_per_m] = tex
    tex = _TEX[px_per_m]
    # texture pixel (x, y) -> board point: corner (0,0) of the inner grid is one square in from the outer corner
    # (texel i covers [i, i+1) / px_per_m: its centre is at (i + 0.5) / px_per_m)
    o = -(b / px_per_m + SQ) + 0.5 / px_per_m
    A = np.array([[1 / px_per_m, 0, o], [0, 1 / px_per_m, o], [0, 0, 1]])
    Hm = K @ np.c_[T_cb[:3, 0], T_cb[:3, 1], T_cb[:3, 3]] @ A
    img = cv2.warpPerspective(tex, Hm, size, flags=cv2.INTER_AREA, borderValue=120)
    return cv2.GaussianBlur(img, (3, 3), 0.7)


def selftest():
    rng = np.random.default_rng(1)
    ok = True
    # 1. detection order: the same board from opposite sides must give the same corner numbering
    K = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])
    errs = []
    for yaw in (0.2, np.pi + 0.2):
        R = cv2.Rodrigues(np.array([0.3, 0, yaw]))[0]  # board z points away from the camera (printed side seen)
        T_cb = Tmat(R, [0, 0, 0.7]) @ Tmat(np.eye(3), -BOARD_CENTRE)
        u = detect(render_board(K, T_cb, (1280, 720)))
        if u is None:
            print("selftest: board not detected in a synthetic image")
            return 1
        truth = cv2.projectPoints(OBJ, cv2.Rodrigues(T_cb[:3, :3])[0], T_cb[:3, 3], K, None)[0].reshape(-1, 2)
        errs.append(np.nanmax(np.abs(u - truth)))
    print(f"detection order from both sides: max corner error {max(errs):.3f} px (180-deg flip would be ~hundreds)")
    ok &= max(errs) < 1.0
    # 2. full chain: 2 placements, planned wrist poses, rendered images, ZED from the sim config's eye / target
    cams = nominal_mount()
    true_ec = {c: T @ vec2T(np.r_[rng.normal(0, 0.02, 3), rng.normal(0, 0.004, 3)]) for c, T in cams.items()}
    Kg = NOM_K.copy()
    eye, tgt = np.array([1.30, 0.40, 1.00]), np.array([0.50, 0.0, 0.20])
    zsize = (1920, 1080)
    if BOARD == "charuco" or os.environ.get("SELFTEST_ZED") == "real":  # the real ZED geometry (0.49 m above the
        # table, ~1 m from the board) at HD2K (fx 1656): 20 mm squares are too small for the old 1.1 m / HD1080 one
        eye, tgt, zsize = np.array([1.19, 0.44, 0.49]), np.array([0.50, 0.0, 0.0]), (2208, 1242)
    z = (tgt - eye) / np.linalg.norm(tgt - eye)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    T_bz = Tmat(np.c_[x, np.cross(z, x), z], eye)
    Kz = np.array([[1060.0, 0, 960], [0, 1060.0, 540], [0, 0, 1]]) if zsize[0] == 1920 else \
        np.array([[1656.0, 0, 1104], [0, 1656.0, 621], [0, 0, 1]])
    runs = []
    for k, (bx, by, byaw) in enumerate([(0.50, 0.0, 0.1), (0.47, 0.06, 1.5)]):
        # board on the table, printed side up: board z points down into the table
        T_bb = Tmat(cv2.Rodrigues(np.array([0, 0, byaw]))[0] @ np.diag([1.0, -1, -1]), [bx, by, 0.0]) \
            @ Tmat(np.eye(3), -BOARD_CENTRE)
        pl = plan((bx, by), 8)
        run = {"dir": f"synthetic_{k}", "cams": {c: {"K": Kg, "D": np.zeros(5), "dets": []} for c in cams},
               "T_be": []}
        for i, ps in enumerate(pl["poses"]):
            T_be = Tmat(np.array(ps["R"]), ps["p"])
            T_be_meas = T_be @ vec2T(np.r_[rng.normal(0, 0.0015, 3), rng.normal(0, 0.0004, 3)])  # FK / mount error
            run["T_be"].append(T_be_meas)
            for c in cams:
                T_cb = inv(T_be @ true_ec[c]) @ T_bb
                u = detect(render_board(Kg, T_cb, NOM_SIZE))
                if u is not None:
                    run["cams"][c]["dets"].append((i, u))
        us = [detect(render_board(Kz, inv(T_bz) @ T_bb, zsize, px_per_m=8000)) for _ in range(3)]
        run["zed"] = zed_from_corners(Kz, [u for u in us if u is not None], {})
        runs.append(run)
        print(f"placement {k}: board seen in " + ", ".join(f"{c} {len(run['cams'][c]['dets'])}/{len(pl['poses'])}"
                                                            for c in sorted(cams)))
    res, T_est = solve_all(runs)
    e_t = np.linalg.norm(T_est[:3, 3] - T_bz[:3, 3]) * 1000
    e_r = rot_err(T_est[:3, :3] @ T_bz[:3, :3].T) * 1000
    g = np.stack(np.meshgrid(np.linspace(0.35, 0.65, 7), np.linspace(-0.25, 0.25, 11), [0.0, 0.05, 0.1]), -1).reshape(-1, 3)
    e_ws = np.linalg.norm(tf(T_est @ inv(T_bz), g) - g, axis=1) * 1000  # what the tracker sees: push-area points
    print(f"ZED pose error vs truth: {e_t:.2f} mm / {e_r:.2f} mrad; over the push area (x 0.35-0.65, |y| <= 0.25, "
          f"z 0-0.1): rms {np.sqrt((e_ws ** 2).mean()):.2f} / max {e_ws.max():.2f} mm")
    for c in cams:
        Te = np.array(res["cams"][c]["T_ee_cam"])
        print(f"{c} EE-T-cam error {np.linalg.norm(Te[:3, 3] - true_ec[c][:3, 3]) * 1000:.2f} mm / "
              f"{rot_err(Te[:3, :3] @ true_ec[c][:3, :3].T) * 1000:.2f} mrad")
    if BOARD == "charuco":  # ZED numbers informative only (ChArUco is for the wrist hand-eye): judge the wrist chain
        e_he = max(np.linalg.norm(np.array(res["cams"][c]["T_ee_cam"])[:3, 3] - true_ec[c][:3, 3]) for c in cams)
        ok &= e_he < 0.003
    else:
        ok &= e_ws.max() < 3 and res.get("zed_holdout_max_xy_bias_mm", 99) < 1.0
    # 3. stage 3/4 with a saved hand-eye (the true one): boards + ZED only
    res2, T2 = solve_all(runs, fixed=true_ec)
    e2 = np.linalg.norm(T2[:3, 3] - T_bz[:3, 3]) * 1000
    print(f"fixed hand-eye: ZED pose error {e2:.2f} mm")
    ok &= e2 < 3 or BOARD == "charuco"
    # 4. board finding: camera rotation from three 3 cm EE translations (0.3 mm PnP noise)
    T_bb = runs[0]["T_be"][0] @ true_ec["camera_1"] @ Tmat(np.eye(3), [0.02, -0.03, 0.55])
    T_be0 = Tmat(R_HOME, [0.40, 0.10, 0.45])
    Tb, tc = [], []
    for d in ([0, 0, 0], [0.03, 0, 0], [0, 0.03, 0], [0, 0, 0.03]):
        T_be = Tmat(R_HOME, T_be0[:3, 3] + d)
        Tb.append(T_be)
        tc.append((inv(T_be @ true_ec["camera_1"]) @ T_bb)[:3, 3] + rng.normal(0, 0.0003, 3))
    R_ec, fit = cam_rotation_from_moves(Tb, tc)
    e_rot = rot_err(R_ec @ true_ec["camera_1"][:3, :3].T)
    print(f"camera rotation from moves: error {np.degrees(e_rot):.2f} deg (fit residual {fit * 1000:.2f} mm)")
    ok &= np.degrees(e_rot) < 3
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", help="<boardcal dir>/handeye (one per board placement)")
    p.add_argument("--out", default="", help="default: the first run's parent dir")
    p.add_argument("--plan", action="store_true")
    p.add_argument("--board-xy", default="0.5,0.0")
    p.add_argument("--per-cam", type=int, default=12)
    p.add_argument("--box", type=float, default=0.35, help="plan: max TCP distance from home [m]")
    p.add_argument("--fixed-handeye", default="", help="use this saved hand-eye (only boards + ZED solved)")
    p.add_argument("--save-handeye", default="",
                   help=f"write the solved hand-eye here if it passes --gate-mm (e.g. {HANDEYE_CFG})")
    p.add_argument("--gate-mm", type=float, default=2.5, help="save only if every camera's spread rms and the "
                   "camera_1-vs-camera_2 rms are below this [mm]")
    p.add_argument("--same-board", action="store_true", help="the runs are ONE board placement (board not moved "
                   "between them, e.g. camera_1 in one boardguide run, camera_2 in the next): merged before the solve")
    p.add_argument("--board-from-zed", default="", help="ZED frames dir (zed_capture.py): print the board centre in "
                   "base as 'x,y,yaw_deg' using --zed-pose (for BOARD_XY=zed)")
    p.add_argument("--make-masks", default="", help="<run>/handeye: write <run>/static_masks.npz (fingers in view)")
    p.add_argument("--zed-pose", default="", help="zed_static_camera.yaml or board_calib.json with T_base_zed_optical")
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args()
    if a.make_masks:
        static_masks(a.make_masks, os.path.join(os.path.dirname(os.path.abspath(a.make_masks)), "static_masks.npz"))
        return 0
    if a.board_from_zed:
        import contextlib
        with contextlib.redirect_stdout(sys.stderr):  # stdout = only the result line (read by the session script)
            z = load_zed(a.board_from_zed)
        if z is None:
            sys.exit("ZED does not see the whole board")
        if a.zed_pose.endswith(".json"):
            T_bz = np.array(json.load(open(a.zed_pose))["T_base_zed_optical"])
        else:
            import yaml
            T_bz = np.array(yaml.safe_load(open(a.zed_pose))["static_cameras"][0]["T_base_optical"])
        T = T_bz @ z["T_zb"]
        ctr = tf(T, BOARD_CENTRE[None])[0]
        print(f"{ctr[0]:.3f},{ctr[1]:.3f},{np.degrees(np.arctan2(T[1, 0], T[0, 0])):.1f}")
        print(f"board from ZED: centre {np.round(ctr, 3).tolist()} m, normal z {T[2, 2]:+.2f}", file=sys.stderr)
        return 0
    if a.selftest:
        return selftest()
    if a.plan:
        xy = [float(v) for v in a.board_xy.split(",")]
        json.dump(plan(xy, a.per_cam, box=a.box), sys.stdout, indent=1)
        return 0
    if not a.runs:
        p.error("give boardcal run dirs, --plan or --selftest")
    runs = [load_run(d) for d in a.runs]
    if a.same_board and len(runs) > 1:  # one placement captured in several sessions (board not moved)
        runs = [merge_runs(runs)]
    fixed = None
    if a.fixed_handeye:
        fixed = load_handeye(a.fixed_handeye, runs[0]["serials"])
        print(f"saved hand-eye {a.fixed_handeye}: {sorted(fixed)} (serials {runs[0]['serials']})")
    res, T_bz = solve_all(runs, fixed)
    out = a.out or os.path.dirname(os.path.abspath(a.runs[0]))
    write_out(out, res, T_bz)
    if not fixed:
        save_handeye(os.path.join(out, "wrist_gemini_handeye.yaml"), res)
        worst = max([r["corner_rms_mm"] for r in res["cams"].values()]
                    + [d["rms_mm"] for d in res.get("cam_vs_cam", []) if d])
        if a.save_handeye:
            if worst <= a.gate_mm and len(res["cams"]) == 2 and all(res["serials"].get(c) for c in res["cams"]):
                save_handeye(a.save_handeye, res, f"(gate: worst rms {worst:.2f} mm <= {a.gate_mm})")
            else:
                print(f"hand-eye NOT saved to {a.save_handeye}: worst rms {worst:.2f} mm (gate {a.gate_mm}) or "
                      f"cameras / serials missing ({res['serials']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
