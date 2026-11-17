#!/usr/bin/env python3
"""Camera-based tool-tip calibration for a tool held in the closed gripper (e.g. a screwdriver as the C3+ pusher).

No arm motion and no joint states needed: the tool is rigid in the hand, the wrist Geminis are rigid on the flange
(hand-eye T_ee_cam in wrist_gemini_handeye.yaml, flange frame), and both optical axes point ~5 deg off a spot ~0.2 m
down the flange z axis, i.e. right at an axially held tool. Each camera's depth -> flange frame -> crop a cylinder
around the flange z axis below the fingertips -> keep the connected run of points from the fingertips down (stops at the
first empty z gap > 2 cm: the handle hides ~1 cm of shaft below it; the table / floor far below is dropped) -> robust cylinder fit (axis, radius) -> tip = the end of
the inlier points along the axis.

Two cameras see the shaft from opposite diagonals, so the joint fit is well-conditioned; each camera is also fitted
alone and the tip disagreement between them is the consistency check (hand-eye + depth bias).

Pose the arm so that >= 5 cm below the tool tip is empty (hand high above the table, tool pointing down). The arm can
stand still in any controller (or be in Desk's guiding mode with brakes closed).

Modes:
  --selftest              synthetic depth (shaft + cone tip + fingers + table) through the real camera poses -> fit
  --live [--frames 30]    ROS: /<cam>/depth/image_raw + camera_info, saves <out>/tool_frames.npz, then fits
  --npz FILE              fit saved frames

Output <out>/tool_tip.yaml: tip_flange [m] (the tool's end point), axis_flange (unit, towards the tip), radius,
pusher_centre_flange (= tip - radius * axis: the sphere centre for the C3+ pusher model), per-camera tips, scatter.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import yaml
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
HANDEYE = os.path.join(ROOT, "ci_mpc_perception", "config", "wrist_gemini_handeye.yaml")
# closed Franka fingertips end at hand z 0.1129 (push_scene FINGER_TIP), hand frame = flange + 3 mm bracket plate
FINGER_END_FLANGE = 0.1129 + 0.003


def backproject(depth_m, K, T, stride=1):
    z = depth_m[::stride, ::stride]
    vv, uu = np.mgrid[0:depth_m.shape[0]:stride, 0:depth_m.shape[1]:stride]
    ok = np.isfinite(z) & (z > 0)
    z, uu, vv = z[ok], uu[ok], vv[ok]
    fx, fy, cx, cy = K
    pc = np.stack([(uu - cx) * z / fx, (vv - cy) * z / fy, z], axis=1)
    return pc @ T[:3, :3].T + T[:3, 3]


def load_cams(path, depth_only=False):
    he = yaml.safe_load(open(path))
    assert he.get("ee_frame", "flange") == "flange"
    cams = {}
    for c in he["cameras"]:
        T = np.array(c["T_ee_cam"], float)
        if depth_only:
            T = T @ np.array(c["T_color_depth"], float)
        cams[c["topic_name"]] = T
    return cams


# ------------------------------------------------------------------------------------------------------------- fitting
def crop_tool(P, z_min, z_max, r_crop, gap):
    """Points near the flange z axis below the fingertips, cut at the first empty z gap (drops the table / floor)."""
    m = (P[:, 2] > z_min) & (P[:, 2] < z_max) & (np.hypot(P[:, 0], P[:, 1]) < r_crop)
    Q = P[m]
    if len(Q) < 20:
        return Q, None
    zs = np.sort(Q[:, 2])
    # the run must start near the fingers: first point within 3 cm of z_min, else the tool is not where we expect it
    if zs[0] > z_min + 0.03:
        return Q[:0], None
    jumps = np.nonzero(np.diff(zs) > gap)[0]
    z_cut = zs[jumps[0]] + 1e-6 if len(jumps) else zs[-1] + 1e-6
    return Q[Q[:, 2] <= z_cut], z_cut


def _axis_from(params):
    """params = (x0, y0, ax, ay, r): axis through (x0, y0, Z_REF) with direction ~ (ax, ay, 1)."""
    d = np.array([params[2], params[3], 1.0])
    return d / np.linalg.norm(d)


def fit_cylinder(Q, z_ref, r0=0.003, loss_scale=0.0015):
    """Robust cylinder fit to surface points (one- or two-sided). Returns (p0, axis, radius, residuals)."""
    c = Q.mean(0)
    _, _, Vt = np.linalg.svd(Q - c, full_matrices=False)
    d = Vt[0] if Vt[0, 2] > 0 else -Vt[0]
    if d[2] < math.cos(math.radians(20)):                     # not a vertical-ish line: start from the flange z axis
        d = np.array([0.0, 0.0, 1.0])
    d = d / d[2]
    x0 = np.clip(c[:2] + d[:2] * (z_ref - c[2]), -0.09, 0.09)
    r0 = float(np.clip(r0, 0.001, 0.02))

    def res(p):
        a = _axis_from(p)
        o = np.array([p[0], p[1], z_ref])
        v = Q - o
        return np.linalg.norm(v - np.outer(v @ a, a), axis=1) - p[4]

    sol = least_squares(res, [x0[0], x0[1], d[0], d[1], r0], loss="soft_l1", f_scale=loss_scale,
                        bounds=([-0.1, -0.1, -1, -1, 0.0005], [0.1, 0.1, 1, 1, 0.03]))
    p = sol.x
    return np.array([p[0], p[1], z_ref]), _axis_from(p), float(p[4]), res(p)


def run_end(t, win=0.001, min_frac=0.03, gap=0.0015):
    """End of the contiguous run of axial positions: drop sparse points (fewer than max(3, min_frac x the median
    1 mm-window count) neighbours within +-win/2: flying pixels), then walk from the fingers to the first gap > `gap`.
    A percentile would cut the tip itself: the cone / blade is < 1 % of the shaft's points."""
    ts = np.sort(t)
    cnt = np.searchsorted(ts, ts + win / 2) - np.searchsorted(ts, ts - win / 2)
    ts = ts[cnt >= max(3, min_frac * np.median(cnt))]
    jumps = np.nonzero(np.diff(ts) > gap)[0]
    return float(ts[jumps[0]] if len(jumps) else ts[-1])


def fit_tool(clouds, z_min=FINGER_END_FLANGE + 0.004, z_max=0.45, r_crop=0.03, gap=0.02, inlier=0.0025, tip_pct=99.5,
             lower_frac=0.6):
    """clouds: {cam: (N, 3) flange-frame points, all frames stacked}. Joint fit + per-camera fits."""
    crops = {}
    for k, P in clouds.items():
        Q, z_cut = crop_tool(P, z_min, z_max, r_crop, gap)
        crops[k] = Q
    allQ = np.concatenate([q for q in crops.values() if len(q)]) if any(len(q) for q in crops.values()) else np.zeros((0, 3))
    if len(allQ) < 50:
        return dict(ok=False, why=f"only {len(allQ)} tool points below the fingertips (tool in view? arm high enough?)",
                    n={k: len(q) for k, q in crops.items()})

    def one(Q):
        # the axis / radius from the LOWER part (the shaft; the handle near the fingers is thicker), then the tip
        zlo = Q[:, 2].min() + (1 - lower_frac) * np.ptp(Q[:, 2])
        S = Q[Q[:, 2] >= zlo]
        if len(S) < 30:
            S = Q
        p0, a, r, _ = fit_cylinder(S, z_ref=z_min)
        for _ in range(2):                                     # trim outliers, refit
            v = S - p0
            d = np.linalg.norm(v - np.outer(v @ a, a), axis=1) - r
            S = S[np.abs(d) < inlier]
            if len(S) < 30:
                break
            p0, a, r, _ = fit_cylinder(S, z_ref=z_min)
        v = Q - p0
        dist = np.linalg.norm(v - np.outer(v @ a, a), axis=1)
        inl = Q[np.abs(dist - r) < inlier]
        t = (inl - p0) @ a
        # tip: everything INSIDE the shaft radius (+ tol) counts, so a cone / blade narrowing to the end is kept
        t_all = (Q[dist < r + inlier] - p0) @ a
        t_tip = run_end(t_all)
        tip = p0 + a * t_tip
        return dict(tip=tip, axis=a, radius=r, n=len(Q), n_inlier=len(inl), shaft_len_seen=float(t_tip - t.min()),
                    rms=float(np.sqrt(np.mean((dist[np.abs(dist - r) < inlier] - r) ** 2))))

    joint = one(allQ)
    per = {k: one(q) for k, q in crops.items() if len(q) >= 50}
    tips = np.array([v["tip"] for v in per.values()])
    spread = float(np.linalg.norm(tips[0] - tips[1])) if len(tips) == 2 else float("nan")
    out = dict(ok=True, tip_flange=joint["tip"], axis_flange=joint["axis"], radius=joint["radius"],
               pusher_centre_flange=joint["tip"] - joint["radius"] * joint["axis"],
               n_points=joint["n"], n_inlier=joint["n_inlier"], rms=joint["rms"], shaft_len_seen=joint["shaft_len_seen"],
               per_camera={k: dict(tip=v["tip"], radius=v["radius"], n=v["n"], rms=v["rms"]) for k, v in per.items()},
               camera_tip_spread=spread)
    return out


def frame_scatter(frames, cams, **kw):
    """Tip per frame (both cameras of that frame) -> scatter; frames: list of {cam: (depth, K)}."""
    tips = []
    for fr in frames:
        clouds = {k: backproject(d, K, cams[k]) for k, (d, K) in fr.items() if k in cams}
        r = fit_tool(clouds, **kw)
        if r["ok"]:
            tips.append(r["tip_flange"])
    tips = np.array(tips)
    return tips, (tips.std(0) if len(tips) > 1 else np.full(3, np.nan))


# ----------------------------------------------------------------------------------------------------------- synthetic
def render_tool(T_fc, K, wh, tip, axis, r, cone_len, handle_r, handle_len, table_z, noise_px, baseline, rng):
    """Depth image [m] of: shaft cylinder (radius r) ending in a cone of length cone_len at `tip`, a handle cylinder from
    the fingertips down, the two closed finger blocks, and a plane at flange z = table_z. Ray casting in the flange frame."""
    w, h = wh
    fx, fy, cx, cy = K
    vv, uu = np.mgrid[0:h, 0:w]
    dc = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu, float)], -1).reshape(-1, 3)
    R, o = T_fc[:3, :3], T_fc[:3, 3]
    D = dc @ R.T                                               # ray dirs (flange), param = camera z depth
    best = np.full(len(D), np.inf)

    def cyl(p_a, a, rad, t_lo, t_hi):
        # |(o + s D - p_a) x a| = rad, s = depth
        w0 = o - p_a
        Dp = D - np.outer(D @ a, a)
        wp = w0 - (w0 @ a) * a
        A = np.einsum("ij,ij->i", Dp, Dp)
        B = 2 * Dp @ wp
        C = wp @ wp - rad ** 2
        disc = B * B - 4 * A * C
        ok = disc > 0
        s = np.full(len(D), np.inf)
        s[ok] = (-B[ok] - np.sqrt(disc[ok])) / (2 * A[ok])
        t = (o - p_a) @ a + s * (D @ a)
        s[(t < t_lo) | (t > t_hi) | (s <= 0)] = np.inf
        return s

    # shaft from the handle end to the cone base; cone approximated by stacked short cylinders
    t_len = (tip[2] - FINGER_END_FLANGE - 0.002) / axis[2]
    top = tip - axis * t_len                                   # shaft line through the tip, starting at the fingertips
    best = np.minimum(best, cyl(top, axis, r, handle_len, t_len - cone_len))
    for i in range(12):
        f0, f1 = i / 12, (i + 1) / 12
        best = np.minimum(best, cyl(top, axis, max(r * (1 - (f0 + f1) / 2), 2e-4), t_len - cone_len * (1 - f0),
                                    t_len - cone_len * (1 - f1)))
    best = np.minimum(best, cyl(top - axis * 0.03, axis, handle_r, 0, handle_len + 0.03))
    for sx in (-1, 1):                                         # finger blocks (flange frame, crude)
        lo = np.array([-0.0088, -0.0152 if sx < 0 else 0.0, 0.058])
        hi = lo + np.array([0.0176, 0.0152, FINGER_END_FLANGE - 0.058])
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (lo - o) / D, (hi - o) / D
        tn, tf = np.nanmax(np.minimum(t1, t2), 1), np.nanmin(np.maximum(t1, t2), 1)
        hit = (tn < tf) & (tn > 0)
        best[hit] = np.minimum(best[hit], tn[hit])
    with np.errstate(divide="ignore", invalid="ignore"):
        s_t = (table_z - o[2]) / D[:, 2]
    s_t[s_t <= 0] = np.inf
    best = np.minimum(best, s_t)
    z = best.reshape(h, w)
    z[~np.isfinite(z)] = 0
    sig = z ** 2 * noise_px / (fx * baseline)                  # stereo depth noise
    z = np.where(z > 0, z + rng.normal(size=z.shape) * sig, 0)
    return np.round(z * 1000) / 1000                           # uint16 mm quantisation


def view_angle_deg(cams, tip, axis):
    """Smallest angle between the tool axis and a camera -> tip ray. A tip blunter than this (cone half-angle larger)
    hides its apex behind the shaft end from every wrist camera: then the end found here is short by up to
    r / tan(half-angle) and the axial value must come from somewhere else (touch-off)."""
    angs = []
    for T in cams.values():
        v = tip - T[:3, 3]
        angs.append(math.degrees(math.acos(abs(v @ axis) / np.linalg.norm(v))))
    return min(angs)


def selftest(cams, a):
    """Checks what the wrist cameras CAN deliver: lateral tip offset, axis, radius (all well-observed), and the axial end
    for tips sharper than the view angle. A blunt tip is reported, not passed: its apex is physically hidden."""
    rng = np.random.default_rng(0)
    K = (430.0, 430.0, 424.0, 265.0)                           # ~ Gemini 305 colour 848x530 (registered depth)
    cases = [  # (tip, axis tilt deg, r, cone length, label)
        (np.array([0.0, 0.0, 0.215]), 0.0, 0.0025, 0.006, "axial 10 cm, cone 23 deg"),
        (np.array([-0.002, 0.005, 0.185]), 2.0, 0.002, 0.008, "short 7 cm, thin, 2 deg tilt, cone 14 deg"),
        (np.array([0.003, 0.002, 0.230]), 3.0, 0.003, 0.006, "PH2-like 11 cm, 3 deg tilt, cone 27 deg"),
        (np.array([0.004, -0.003, 0.245]), 4.0, 0.003, 0.004, "BLUNT 13 cm, 4 deg tilt, cone 37 deg"),
    ]
    ok_all = True
    for tip, tilt, r, cone, label in cases:
        ax = np.array([math.sin(math.radians(tilt)), 0.0, math.cos(math.radians(tilt))])
        frames = []
        for _ in range(a.frames):
            fr = {}
            for k, T in cams.items():
                fr[k] = (render_tool(T, K, (848, 530), tip, ax, r, cone, 0.012, 0.02, a.table_z, 0.08, 0.018, rng), K)
            frames.append(fr)
        clouds = {k: np.concatenate([backproject(f[k][0], K, cams[k], a.stride) for f in frames]) for k in cams}
        res = fit_tool(clouds)
        if not res["ok"]:
            print(f"[{label}] FAIL: {res['why']}")
            ok_all = False
            continue
        e = res["tip_flange"] - tip
        e_ax = float(e @ ax)
        e_lat = float(np.linalg.norm(e - e_ax * ax))
        ang = math.degrees(math.acos(min(1.0, abs(res["axis_flange"] @ ax))))
        half = math.degrees(math.atan2(r, cone))
        view = view_angle_deg(cams, tip, ax)
        visible = half < view - 5.0                            # near the limit the apex is only partly seen
        ok = e_lat < 0.5e-3 and ang < 0.5 and abs(res["radius"] - r) < 0.25e-3 and (not visible or -1.5e-3 < e_ax < 0.5e-3)
        ok_all &= ok
        print(f"[{label}] {'ok ' if ok else 'BAD'} lateral {e_lat * 1e3:.2f} mm, axial {e_ax * 1e3:+.2f} mm "
              f"({'apex visible' if visible else f'apex HIDDEN: half-angle {half:.0f} > view {view:.0f} deg'}), axis "
              f"{ang:.2f} deg, radius {res['radius'] * 1e3:.2f}/{r * 1e3:.2f} mm, cam spread "
              f"{res['camera_tip_spread'] * 1e3:.2f} mm")
    print(f"SELFTEST {'PASS' if ok_all else 'FAIL'} (lateral < 0.5 mm, axis < 0.5 deg, radius +-0.25 mm, axial -1.5..+0.5 mm "
          f"when the apex is visible)")
    return ok_all


# ---------------------------------------------------------------------------------------------------------------- live
def capture_live(cam_names, n_frames, timeout, depth_only):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image
    rclpy.init()
    node = rclpy.create_node("tool_tip_calib")
    info, frames, colors = {}, {k: [] for k in cam_names}, {k: [] for k in cam_names}
    itopic = "depth" if depth_only else "color"
    for k in cam_names:
        node.create_subscription(CameraInfo, f"/{k}/{itopic}/camera_info", lambda m, k=k: info.setdefault(k, m), 5)

        def cb(m, k=k):
            if len(frames[k]) < n_frames and k in info:
                assert m.encoding in ("16UC1", "mono16"), m.encoding
                d = np.frombuffer(m.data, np.uint16).reshape(m.height, m.width).astype(np.float64) / 1000.0
                frames[k].append(d)
        node.create_subscription(Image, f"/{k}/depth/image_raw", cb, qos_profile_sensor_data)

        def cb_col(m, k=k):                                     # colour for tool_tip_color.py / tool_tip_sam.py
            if len(colors[k]) < min(n_frames, 10) and m.encoding in ("rgb8", "bgr8"):
                im = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :m.width * 3]
                im = im.reshape(m.height, m.width, 3)
                colors[k].append(im[:, :, ::-1].copy() if m.encoding == "bgr8" else im.copy())
        node.create_subscription(Image, f"/{k}/color/image_raw", cb_col, qos_profile_sensor_data)
    t0 = time.time()
    while time.time() - t0 < timeout and (any(len(v) < n_frames for v in frames.values())
                                          or any(len(v) < min(n_frames, 10) for v in colors.values())):
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_node()
    rclpy.shutdown()
    got = {k: len(v) for k, v in frames.items()}
    if any(v == 0 for v in got.values()):
        sys.exit(f"no depth frames from {[k for k, v in got.items() if v == 0]} in {timeout} s (driver running? topics "
                 f"/<cam>/depth/image_raw, /<cam>/{itopic}/camera_info)")
    K = {k: np.array([info[k].k[0], info[k].k[4], info[k].k[2], info[k].k[5]]) for k in cam_names}
    if any(len(v) == 0 for v in colors.values()):
        print(f"WARNING: no colour frames from {[k for k, v in colors.items() if not v]} (colour-based fits impossible)")
    return frames, K, colors


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--selftest", action="store_true")
    g.add_argument("--live", action="store_true")
    g.add_argument("--npz")
    ap.add_argument("--handeye", default=HANDEYE)
    ap.add_argument("--cams", default="camera_1,camera_2")
    ap.add_argument("--depth-only", action="store_true", help="depth NOT registered to colour (driver depth_registration "
                    "false): depth camera_info + T_color_depth")
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--table-z", type=float, default=0.55, help="selftest: background plane, flange z [m]")
    ap.add_argument("--out", default=os.path.expanduser(f"~/ci_mpc_runs/real/tool/tooltip_{time.strftime('%m%d_%H%M')}"))
    a = ap.parse_args()
    cams = load_cams(a.handeye, a.depth_only)
    cams = {k: v for k, v in cams.items() if k in a.cams.split(",")}
    if a.selftest:
        a.frames = min(a.frames, 3)
        sys.exit(0 if selftest(cams, a) else 1)
    if a.live:
        frames, K, colors = capture_live(list(cams), a.frames, a.timeout, a.depth_only)
        os.makedirs(a.out, exist_ok=True)
        np.savez_compressed(os.path.join(a.out, "tool_frames.npz"),
                            **{f"{k}_depth": (np.array(v) * 1000).astype(np.uint16) for k, v in frames.items()},
                            **{f"{k}_color": np.array(v, np.uint8) for k, v in colors.items() if v},
                            **{f"{k}_K": K[k] for k in frames}, **{f"{k}_T": cams[k] for k in frames})
    else:
        Z = np.load(a.npz)
        frames = {k: list(Z[f"{k}_depth"].astype(np.float64) / 1000.0) for k in cams if f"{k}_depth" in Z}
        K = {k: Z[f"{k}_K"] for k in frames}
        a.out = os.path.dirname(os.path.abspath(a.npz))
    clouds = {k: np.concatenate([backproject(d, K[k], cams[k], a.stride) for d in v]) for k, v in frames.items()}
    res = fit_tool(clouds)
    if not res["ok"]:
        sys.exit(f"FIT FAILED: {res['why']} {res.get('n')}")
    n = min(len(v) for v in frames.values())
    per_frame = [{k: (frames[k][i], K[k]) for k in frames} for i in range(n)]
    tips, sd = frame_scatter(per_frame, cams)
    res["frame_scatter_std"] = sd
    tip = res["tip_flange"]
    print(f"tip (flange) {np.round(tip * 1e3, 2)} mm, axis {np.round(res['axis_flange'], 4)}, shaft radius "
          f"{res['radius'] * 1e3:.2f} mm, seen shaft {res['shaft_len_seen'] * 1e3:.0f} mm, fit rms {res['rms'] * 1e3:.2f} mm")
    print(f"camera_1 vs camera_2 tip spread {res['camera_tip_spread'] * 1e3:.2f} mm, per-frame std "
          f"{np.round(sd * 1e3, 2)} mm ({len(tips)} frames)")
    for k, v in res["per_camera"].items():
        print(f"  {k}: tip {np.round(v['tip'] * 1e3, 2)} mm, r {v['radius'] * 1e3:.2f} mm, n {v['n']}, rms {v['rms'] * 1e3:.2f} mm")
    warn = []
    if res["camera_tip_spread"] > 0.003:
        warn.append("cameras disagree > 3 mm (hand-eye or depth bias)")
    if np.nanmax(sd) > 0.001:
        warn.append("per-frame scatter > 1 mm")
    def tolist(x):
        return np.round(np.asarray(x, float), 6).tolist()
    doc = dict(created=time.strftime("%Y-%m-%d %H:%M"), frame="flange (fr3_link8)", handeye=os.path.abspath(a.handeye),
               tip_flange=tolist(tip), axis_flange=tolist(res["axis_flange"]), radius=round(res["radius"], 6),
               pusher_centre_flange=tolist(res["pusher_centre_flange"]),
               axial="LOWER BOUND: the wrist cameras see the tool at ~26 deg from its axis; a tip blunter than ~20 deg "
                     "half-angle (most screwdriver tips) hides its apex, the true end is 0.5-5 mm further along axis_flange "
                     "(selftest). Lateral offset / axis / radius are reliable.",
               camera_tip_spread=round(res["camera_tip_spread"], 6), frame_scatter_std=tolist(sd),
               per_camera={k: dict(tip=tolist(v["tip"]), radius=round(v["radius"], 6)) for k, v in res["per_camera"].items()},
               warnings=warn)
    os.makedirs(a.out, exist_ok=True)
    yaml.safe_dump(doc, open(os.path.join(a.out, "tool_tip.yaml"), "w"), sort_keys=False)
    print(("WARN: " + "; ".join(warn) + "\n") if warn else "", end="")
    print(f"saved {os.path.join(a.out, 'tool_tip.yaml')}")


if __name__ == "__main__":
    main()
