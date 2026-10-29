#!/usr/bin/env python3
# Wrist-camera calibration from mpc_free_space_session.sh handeye (arm_id_real.py handeye): checkerboard corners in each
# image, board pose per image (solvePnP), hand-eye EE-T-camera (cv2.calibrateHandEye, eye-in-hand, all methods), and the
# stage-A step-4a accuracy number: the board pose in the base frame from every image (base-T-EE * EE-T-cam * cam-T-board)
# should be one pose; its spread (corner positions, rms / max over images) is the geometric error of the whole chain
# (intrinsics + hand-eye + robot kinematics).
#   handeye_calib.py <run>/handeye [--cols 11 --rows 8 --square 0.03] [--intrinsics factory|own]
#   handeye_calib.py --selftest          synthetic poses with a known EE-T-cam (no images)
# Board: 9x12 squares of 30 mm = 8 x 11 inner corners. Intrinsics: "factory" = the driver's camera_info (Orbbec
# factory calibration at the streamed resolution), "own" = cv2.calibrateCamera on these images (planar board, few
# viewpoints: weakly constrained, reported for comparison). Writes <dir>/handeye.json.
import argparse
import json
import os
import sys

import cv2
import numpy as np

METHODS = {"tsai": cv2.CALIB_HAND_EYE_TSAI, "park": cv2.CALIB_HAND_EYE_PARK, "horaud": cv2.CALIB_HAND_EYE_HORAUD,
           "andreff": cv2.CALIB_HAND_EYE_ANDREFF, "daniilidis": cv2.CALIB_HAND_EYE_DANIILIDIS}


def board_points(cols, rows, sq):
    g = np.zeros((rows * cols, 3), np.float32)
    g[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * sq
    return g


def Tmat(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.ravel(t)
    return T


def rot_err(R):
    return float(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def solve(T_be, T_cb, obj):
    """T_be: base-T-EE per image, T_cb: camera-T-board per image -> {method: result} with the board-in-base spread."""
    res = {}
    for name, m in METHODS.items():
        R, t = cv2.calibrateHandEye([T[:3, :3] for T in T_be], [T[:3, 3] for T in T_be],
                                    [T[:3, :3] for T in T_cb], [T[:3, 3] for T in T_cb], method=m)
        T_ec = Tmat(R, t)
        T_bb = [Tb @ T_ec @ Tc for Tb, Tc in zip(T_be, T_cb)]  # base-T-board per image
        P = np.array([(T[:3, :3] @ obj.T).T + T[:3, 3] for T in T_bb])  # images x corners x 3
        dev = np.linalg.norm(P - P.mean(0), axis=2)  # corner distance from its mean position
        per_img = np.sqrt((dev ** 2).mean(1))
        Rm = T_bb[0][:3, :3]
        res[name] = {"T_ee_cam": T_ec.tolist(), "corner_rms_mm": float(np.sqrt((dev ** 2).mean()) * 1000),
                     "corner_max_mm": float(dev.max() * 1000), "per_image_rms_mm": (per_img * 1000).round(2).tolist(),
                     "board_xyz_std_mm": (P.mean(1).std(0) * 1000).round(2).tolist(),
                     "board_rot_max_mrad": max(rot_err(T[:3, :3] @ Rm.T) for T in T_bb) * 1000,
                     "cam_offset_mm": (np.ravel(t) * 1000).round(1).tolist()}
    return res


def selftest():
    rng = np.random.default_rng(0)
    obj = board_points(11, 8, 0.03)
    T_ec = Tmat(cv2.Rodrigues(np.array([0.02, -0.03, 1.57]))[0], [0.05, -0.03, 0.06])
    T_bb = Tmat(np.diag([1.0, -1.0, -1.0]), [0.45, -0.15, 0.0])  # board on the table, camera looks down
    T_be, T_cb = [], []
    for _ in range(22):
        Te = Tmat(cv2.Rodrigues(np.r_[np.pi, 0, 0] + rng.uniform(-0.25, 0.25, 3))[0],
                  [0.31, 0.0, 0.49] + rng.uniform(-0.05, 0.05, 3))
        Tc = np.linalg.inv(T_ec) @ np.linalg.inv(Te) @ T_bb
        Tc[:3, 3] += rng.normal(0, 0.0003, 3)  # 0.3 mm PnP noise
        T_be.append(Te)
        T_cb.append(Tc)
    res = solve(T_be, T_cb, obj)
    ok = True
    for k, r in res.items():
        e_t = np.linalg.norm(np.array(r["T_ee_cam"])[:3, 3] - T_ec[:3, 3]) * 1000
        e_r = rot_err(np.array(r["T_ee_cam"])[:3, :3] @ T_ec[:3, :3].T) * 1000
        print(f"{k:10s} EE-T-cam error {e_t:.2f} mm / {e_r:.2f} mrad; corner spread rms {r['corner_rms_mm']:.2f} mm")
        ok &= e_t < 3 and e_r < 5
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dir", nargs="?")
    p.add_argument("--cols", type=int, default=11)
    p.add_argument("--rows", type=int, default=8)
    p.add_argument("--square", type=float, default=0.03)
    p.add_argument("--intrinsics", choices=["factory", "own"], default="factory")
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args()
    if a.selftest:
        return selftest()
    meta = json.load(open(os.path.join(a.dir, "poses.json")))
    info = json.load(open(os.path.join(a.dir, "camera_info.json")))
    obj = board_points(a.cols, a.rows, a.square)
    used, corners, size = [], [], None
    for ps in meta["poses"]:
        img = cv2.imread(os.path.join(a.dir, ps["img"]), cv2.IMREAD_GRAYSCALE)
        size = img.shape[::-1]
        ok, c = cv2.findChessboardCornersSB(img, (a.cols, a.rows), flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
        print(f"{ps['img']}: {'board' if ok else 'NO BOARD'}")
        if ok:
            used.append(ps)
            corners.append(c.astype(np.float32))
    if len(used) < 5:
        sys.exit(f"only {len(used)} images with the board")
    Kf, Df = np.array(info["K"]).reshape(3, 3), np.array(info["D"])
    if (info["width"], info["height"]) != size:
        sys.exit(f"camera_info {info['width']}x{info['height']} != images {size}")
    rms_own, Ko, Do, _, _ = cv2.calibrateCamera([obj] * len(corners), corners, size, None, None)
    K, D = (Kf, Df) if a.intrinsics == "factory" else (Ko, Do)
    T_cb, reproj = [], []
    for c in corners:
        ok, rv, tv = cv2.solvePnP(obj, c, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
        pr = cv2.projectPoints(obj, rv, tv, K, D)[0]
        reproj.append(float(np.sqrt(((pr - c) ** 2).sum(2).mean())))
        T_cb.append(Tmat(cv2.Rodrigues(rv)[0], tv))
    T_be = [np.array(ps["T_base_ee"]) for ps in used]
    res = solve(T_be, T_cb, obj)
    best = min(res, key=lambda k: res[k]["corner_rms_mm"])
    print(f"\n{len(used)}/{len(meta['poses'])} images; intrinsics {a.intrinsics}; PnP reprojection rms median "
          f"{np.median(reproj):.3f} px (max {max(reproj):.3f}); own calibrateCamera rms {rms_own:.3f} px, "
          f"fx/fy own {Ko[0, 0]:.1f}/{Ko[1, 1]:.1f} vs factory {Kf[0, 0]:.1f}/{Kf[1, 1]:.1f}")
    print("method       board corners in base: rms / max [mm]   board xyz std [mm]   rot max [mrad]   cam offset [mm]")
    for k, r in res.items():
        print(f"{k:12s} {r['corner_rms_mm']:6.2f} / {r['corner_max_mm']:6.2f}            {r['board_xyz_std_mm']}"
              f"   {r['board_rot_max_mrad']:6.2f}        {r['cam_offset_mm']}{'   <- best' if k == best else ''}")
    out = {"n_images": len(used), "images": [ps["img"] for ps in used], "board": [a.cols, a.rows, a.square],
           "intrinsics": a.intrinsics, "K": K.tolist(), "D": np.ravel(D).tolist(), "K_own": Ko.tolist(),
           "D_own": np.ravel(Do).tolist(), "rms_own_px": rms_own, "pnp_reproj_px": reproj, "ee_profile": meta["ee_profile"],
           "methods": res, "best": best, "T_ee_cam": res[best]["T_ee_cam"]}
    json.dump(out, open(os.path.join(a.dir, "handeye.json"), "w"), indent=1)
    print(f"-> {os.path.join(a.dir, 'handeye.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
