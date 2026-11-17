#!/usr/bin/env python3
"""Tool axis + radius from the two wrist Geminis' COLOUR images (replaces the depth fit of tool_tip_calib.py).

Why: on the real FR3 (tool_1336) the wrist DEPTH smeared the shaft sideways (across-shaft std 6-11 mm, cameras 46 mm
apart): stereo fattening of a thin object. The colour image resolves the shaft edges at ~0.5 mm/px.

Method, per camera (frames averaged): project a guess of the axis (flange frame) into the image; every 1 mm along it
sample the grey profile ACROSS it, find the two opposite-sign edges (shaft boundary: centre + width), robust 2D line
through the centres. That line + the optical centre is a plane containing the 3D axis; the two cameras' planes
intersect in the axis. Iterated twice (the new axis gives better profiles). Radius = edge width x range / f / 2.
Tip: the end of the run of edge detections, mapped onto the 3D axis = LOWER BOUND (the apex can hide behind the shaft
end from the wrist cameras; tool_tip_zed.py measures the length).

    tool_tip_color.py --selftest
    tool_tip_color.py --npz tool_frames.npz [--tool tool_tip.yaml]    (npz with <cam>_color, <cam>_K, <cam>_T)
"""
import argparse
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tool_tip_calib as ttc  # noqa: E402


def project(K, T_fc, P):
    """flange-frame points -> pixels, camera z (T_fc: camera in flange)."""
    Ti = np.linalg.inv(T_fc)
    pc = P @ Ti[:3, :3].T + Ti[:3, 3]
    return np.stack([K[0] * pc[:, 0] / pc[:, 2] + K[2], K[1] * pc[:, 1] / pc[:, 2] + K[3]], 1), pc[:, 2]


def bilinear(img, uv):
    h, w = img.shape
    u = np.clip(uv[..., 0], 0, w - 1.001)
    v = np.clip(uv[..., 1], 0, h - 1.001)
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    du, dv = u - u0, v - v0
    return (img[v0, u0] * (1 - du) * (1 - dv) + img[v0, u0 + 1] * du * (1 - dv) + img[v0 + 1, u0] * (1 - du) * dv
            + img[v0 + 1, u0 + 1] * du * dv)


def edge_pair(prof, s, w_min, w_max, min_grad):
    """Best (left, right) boundary in a 1D profile: opposite-sign gradients, separation within [w_min, w_max] px."""
    sm = np.convolve(np.pad(prof, 1, mode="edge"), np.ones(3) / 3, mode="valid")   # edge-padded: zero padding made
    g = np.gradient(sm)                                                               # fake edges at the profile ends
    ok = np.abs(g) > min_grad
    ok[:3] = ok[-3:] = False
    idx = np.nonzero(ok)[0]
    best = None
    for i in idx:
        for j in idx[(idx > i)]:
            sep = s[j] - s[i]
            if sep < w_min:
                continue
            if sep > w_max:
                break
            if np.sign(g[i]) == np.sign(g[j]):
                continue
            # the inside must differ from BOTH outsides in the same direction (a band, not a step)
            inside = prof[i + 1:j].mean() if j > i + 1 else prof[i]
            out_l, out_r = prof[max(0, i - 4):i].mean() if i > 0 else prof[0], prof[j + 1:j + 5].mean() if j + 1 < len(prof) else prof[-1]
            if np.sign(inside - out_l) != np.sign(inside - out_r):
                continue
            sc = abs(g[i]) + abs(g[j])
            if best is None or sc > best[0]:
                best = (sc, s[i], s[j])
    return best


def silhouette(img, K, T_fc, p0, d, t_range, r_guess, step=0.001, min_grad=3.0):
    """Edge centres / widths along the projected axis p0 + t d. Returns t, centre px (N, 2), width px, range."""
    ts = np.arange(t_range[0], t_range[1], step)
    P = p0 + np.outer(ts, d)
    uv, z = project(K, T_fc, P)
    du = np.gradient(uv, axis=0)
    du /= np.linalg.norm(du, axis=1, keepdims=True)
    nrm = np.stack([-du[:, 1], du[:, 0]], 1)
    out_t, out_c, out_w, out_z = [], [], [], []
    for k in range(len(ts)):
        r_px = r_guess * K[0] / z[k]
        S = 3 * r_px + 12
        s = np.arange(-S, S + 0.5, 0.5)
        prof = bilinear(img, uv[k] + s[:, None] * nrm[k])
        bp = edge_pair(prof, s, w_min=max(2.0, 0.5 * r_px), w_max=5 * r_px + 8, min_grad=min_grad)
        if bp is None:
            continue
        _, sl, sr = bp
        c = 0.5 * (sl + sr)
        out_t.append(ts[k])
        out_c.append(uv[k] + c * nrm[k])
        out_w.append(sr - sl)
        out_z.append(z[k])
    return np.array(out_t), np.array(out_c).reshape(-1, 2), np.array(out_w), np.array(out_z)


def robust_line(C, iters=200, tol=1.0, rng=None):
    rng = rng or np.random.default_rng(0)
    best = None
    for _ in range(iters):
        i, j = rng.choice(len(C), 2, replace=False)
        dvec = C[j] - C[i]
        if np.linalg.norm(dvec) < 5:
            continue
        n = np.array([-dvec[1], dvec[0]]) / np.linalg.norm(dvec)
        inl = np.abs((C - C[i]) @ n) < tol
        if best is None or inl.sum() > best.sum():
            best = inl
    X = C[best]
    m = X.mean(0)
    _, _, Vt = np.linalg.svd(X - m)
    return m, Vt[0], best


def plane_from_line(K, T_fc, m, dirv):
    """Plane (normal, point) in the flange frame through the optical centre and the image line m + s dirv."""
    def ray(p):
        return np.array([(p[0] - K[2]) / K[0], (p[1] - K[3]) / K[1], 1.0])
    n_c = np.cross(ray(m - 50 * dirv), ray(m + 50 * dirv))
    n_c /= np.linalg.norm(n_c)
    return T_fc[:3, :3] @ n_c, T_fc[:3, 3]


def intersect(planes, z_ref):
    (n1, o1), (n2, o2) = planes[:2]
    d = np.cross(n1, n2)
    d /= np.linalg.norm(d)
    if d[2] < 0:
        d = -d
    A = np.stack([n1, n2, [0, 0, 1.0]])
    b = np.array([n1 @ o1, n2 @ o2, z_ref])
    return np.linalg.solve(A, b), d, math.degrees(math.asin(min(1.0, abs(np.cross(n1, n2) @ np.cross(n1, n2)) ** 0.5)))


def fit_axis(imgs, Ks, Ts, z0=0.125, z1=0.33, r_guess=0.004, iters=3, verbose=True):
    """imgs/Ks/Ts: per camera (grey image averaged over frames, K (fx, fy, cx, cy), camera-in-flange 4x4)."""
    p0, d = np.array([0.0, 0.0, z0]), np.array([0.0, 0.0, 1.0])
    r = r_guess
    info = {}
    for it in range(iters):
        planes, per = [], {}
        for k in imgs:
            t, C, W, Z = silhouette(imgs[k], Ks[k], Ts[k], p0, d, (0.0, (z1 - z0) / d[2]), r)
            if len(C) < 20:
                return None, {"why": f"{k}: only {len(C)} shaft edge profiles found (tool in view? contrast?)"}
            m, dv, inl = robust_line(C)
            planes.append(plane_from_line(Ks[k], Ts[k], m, dv))
            per[k] = dict(t=t[inl], w=W[inl], z=Z[inl], n=int(inl.sum()), n_all=len(C),
                          resid_px=float(np.sqrt(np.mean(((C[inl] - m) @ np.array([-dv[1], dv[0]])) ** 2))))
        p0, d, ang = intersect(planes, z0)
        r = float(np.median(np.concatenate([0.5 * v["w"] * v["z"] / Ks[k][0] for k, v in per.items()])))
        info = dict(per=per, plane_angle_deg=ang)
    # visible end: last edge profile of the contiguous run, per camera, as t along the final axis
    ends = {}
    for k, v in info["per"].items():
        ts = np.sort(v["t"])
        jumps = np.nonzero(np.diff(ts) > 0.004)[0]
        ends[k] = float(ts[jumps[0]] if len(jumps) else ts[-1])
    t_end = max(ends.values())
    out = dict(p0=p0, axis=d, radius=r, tip=p0 + d * t_end, t_end_per_cam=ends,
               n_profiles={k: v["n"] for k, v in info["per"].items()},
               line_resid_px={k: v["resid_px"] for k, v in info["per"].items()},
               plane_angle_deg=info["plane_angle_deg"])
    if verbose:
        print(f"axis point (z {z0:.3f}) {np.round(p0 * 1e3, 2)} mm, dir {np.round(d, 4)}, radius {r * 1e3:.2f} mm, "
              f"visible end {np.round(out['tip'] * 1e3, 1)} mm; profiles {out['n_profiles']}, line resid px "
              f"{ {k: round(v, 2) for k, v in out['line_resid_px'].items()} }, plane angle {out['plane_angle_deg']:.0f} deg")
    return out, info


# ----------------------------------------------------------------------------------------------------------- synthetic
def render_color(T_fc, K, wh, tip, axis, r, cone, rng, shaft_v, bg_v, bg_std):
    """Grey image: textured background (bg_v +- bg_std), the tool (shaft_v, specular streaks), fingers dark."""
    import cv2
    d = ttc.render_tool(T_fc, K, wh, tip, axis, r, cone, 0.012, 0.02, 50.0, 0.0, 0.018, rng)
    w, h = wh
    img = cv2.GaussianBlur(rng.normal(bg_v, bg_std, (h, w)), (0, 0), 4.0)
    hit = (d > 0) & (d < 10)
    vv, uu = np.nonzero(hit)
    P = ttc.backproject(np.where(hit, d, 0), K, T_fc)
    z_f = P[:, 2]                                             # flange z of each tool pixel (rows match nonzero order)
    shade = np.where(z_f < ttc.FINGER_END_FLANGE + 0.002, 40.0, shaft_v + 25 * np.sin(uu * 0.35))
    img[vv, uu] = shade
    img = cv2.GaussianBlur(img, (0, 0), 0.7)
    return np.clip(img + rng.normal(0, 2.0, img.shape), 0, 255)


def selftest():
    cams = ttc.load_cams(ttc.HANDEYE)
    K = (409.0, 409.0, 424.0, 265.0)                         # real tool_1336 colour intrinsics (848x530)
    rng = np.random.default_rng(0)
    cases = [  # tip, tilt deg, r, cone, shaft grey, bg grey, label
        (np.array([0.0, 0.0, 0.287]), 0.0, 0.003, 0.006, 90, 160, "dark shaft on white, axial"),
        (np.array([0.004, -0.003, 0.287]), 3.0, 0.003, 0.006, 120, 160, "grey shaft, 4 mm off, 3 deg"),
        (np.array([-0.002, 0.004, 0.280]), 2.0, 0.0025, 0.008, 200, 150, "BRIGHT (shiny) shaft"),
        (np.array([0.003, 0.002, 0.290]), 4.0, 0.003, 0.006, 135, 155, "low contrast 20 grey levels"),
    ]
    ok_all = True
    for tip, tilt, r, cone, sv, bv, label in cases:
        ax = np.array([math.sin(math.radians(tilt)), 0.0, math.cos(math.radians(tilt))])
        imgs = {k: np.mean([render_color(T, K, (848, 530), tip, ax, r, cone, rng, sv, bv, 12.0) for _ in range(3)], 0)
                for k, T in cams.items()}
        res, info = fit_axis(imgs, {k: K for k in cams}, cams, verbose=False)
        if res is None:
            print(f"[{label}] FAIL: {info['why']}")
            ok_all = False
            continue
        # lateral error of the axis at the tip height, axis angle, radius
        t = (tip[2] - res["p0"][2]) / res["axis"][2]
        at_tip = res["p0"] + t * res["axis"]
        lat = float(np.linalg.norm(at_tip[:2] - tip[:2]))
        ang = math.degrees(math.acos(min(1.0, abs(res["axis"] @ ax))))
        e_end = float((res["tip"] - tip) @ ax)
        ok = lat < 0.5e-3 and ang < 0.5 and abs(res["radius"] - r) < 0.4e-3
        ok_all &= ok
        print(f"[{label}] {'ok ' if ok else 'BAD'} lateral at tip {lat * 1e3:.2f} mm, axis {ang:.2f} deg, radius "
              f"{res['radius'] * 1e3:.2f}/{r * 1e3:.2f} mm, visible end {e_end * 1e3:+.1f} mm (lower bound), profiles "
              f"{res['n_profiles']}")
    print(f"SELFTEST {'PASS' if ok_all else 'FAIL'} (lateral < 0.5 mm, axis < 0.5 deg, radius +-0.4 mm)")
    return ok_all


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--selftest", action="store_true")
    g.add_argument("--npz")
    ap.add_argument("--tool", default="", help="tool_tip.yaml to update (axis / lateral / radius from colour)")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    import yaml
    Z = np.load(a.npz)
    cams = [k for k in ("camera_1", "camera_2") if f"{k}_color" in Z]
    imgs = {k: Z[f"{k}_color"].astype(float).mean(0) for k in cams}
    Ks = {k: tuple(Z[f"{k}_K"]) for k in cams}
    Ts = {k: Z[f"{k}_T"] for k in cams}
    res, info = fit_axis(imgs, Ks, Ts)
    if res is None:
        sys.exit(f"FIT FAILED: {info['why']}")
    out = a.tool or os.path.join(os.path.dirname(os.path.abspath(a.npz)), "tool_tip.yaml")
    doc = yaml.safe_load(open(out)) if os.path.exists(out) else {}
    tl = lambda x: np.round(np.asarray(x, float), 6).tolist()  # noqa: E731
    doc.update(dict(frame="flange (fr3_link8)", method_lateral="wrist colour silhouettes (tool_tip_color.py)",
                    axis_point_flange=tl(res["p0"]), axis_flange=tl(res["axis"]), radius=round(res["radius"], 6),
                    color_visible_end_flange=tl(res["tip"]), color_profiles=res["n_profiles"],
                    color_line_resid_px={k: round(v, 3) for k, v in res["line_resid_px"].items()},
                    color_plane_angle_deg=round(res["plane_angle_deg"], 1)))
    if "zed_axial" not in doc:                                 # no ZED length yet: tip = visible end (lower bound)
        doc["tip_flange"] = tl(res["tip"])
        doc["axial"] = "LOWER BOUND (colour visible end); run tool_tip_zed.py"
    else:                                                      # keep the ZED length, move the tip onto the new axis
        z_tip = doc["tip_flange"][2]
        t = (z_tip - res["p0"][2]) / res["axis"][2]
        doc["tip_flange"] = tl(res["p0"] + t * res["axis"])
    doc["pusher_centre_flange"] = tl(np.array(doc["tip_flange"]) - res["radius"] * res["axis"])
    yaml.safe_dump(doc, open(out, "w"), sort_keys=False)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
