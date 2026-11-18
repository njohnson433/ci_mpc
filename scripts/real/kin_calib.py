#!/usr/bin/env python3
"""Two (or more) board placements: hand-eye with / without FR3 joint-offset calibration, judged on held-out placements.

Model: corner reprojection of every wrist image with base-T-EE = FK(q + delta) (fr3.urdf, flange EE frame as recorded
in poses.json), EE-T-cam per camera, base-T-board per placement. delta = offsets of joints 2..6 (joints 1 and 7 are
not identifiable: joint 1 = a board rotation about the base z axis, joint 7 = a hand-eye rotation about the flange axis).
For each held-out placement k (fit on the others):
  - hand-eye (+ delta) fixed, board k located by camera_1 alone and by camera_2 alone -> their corner disagreement
    (independent of the fit), and each image's board-in-base scatter around them
  - ZED pose fitted on the other placements' wrist boards -> ZED vs wrist board k: bias (base x/y/z), rms
Captures taken while the arm was ringing are skipped (joint_calib.json still_mrad > 1).
  kin_calib.py RUN_A RUN_B [...]      RUN = a boardcal dir (with handeye/, zed/, joint_calib.json)
Run in the ROS env with ~/.local/ros_numpy1 (pinocchio).
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import yaml
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import board_calib as bc  # noqa: E402
import plan_ik_check as pik  # noqa: E402

JOFF = [1, 2, 3, 4, 5]  # joint indices 2..6 (0-based)


def load(run):
    r = bc.load_run(os.path.join(run, "handeye"))
    meta = json.load(open(os.path.join(run, "handeye", "poses.json")))
    r["q"] = [np.array(p["q"]) for p in meta["poses"]]
    r["profile"] = meta.get("ee_profile", pik.DEFAULT_PROFILE)
    return r


class Model:
    def __init__(self, runs, cams, arm, offsets):
        self.runs, self.cams, self.arm, self.off = runs, cams, arm, offsets
        self.obs = []  # (placement, cam idx, q, u, K, D)
        for k, r in enumerate(runs):
            for ci, c in enumerate(cams):
                cc = r["cams"].get(c)
                for i, u in (cc["dets"] if cc else []):
                    self.obs.append((k, ci, r["q"][i], u, cc["K"], cc["D"]))

    def fk(self, q, delta):
        qq = q.copy()
        qq[JOFF] += delta
        p, R = self.arm.fk(qq)
        return bc.Tmat(R, p)

    def unpack(self, x, fixed_ec=None, fixed_delta=None):
        nc, nk = len(self.cams), len(self.runs)
        i = 0
        if fixed_ec is None:
            Tec = [bc.vec2T(x[6 * j:6 * j + 6]) for j in range(nc)]
            i = 6 * nc
        else:
            Tec = fixed_ec
        Tbb = [bc.vec2T(x[i + 6 * k:i + 6 * k + 6]) for k in range(nk)]
        i += 6 * nk
        if fixed_delta is not None:
            delta = fixed_delta
        elif self.off:
            delta = x[i:i + len(JOFF)]
        else:
            delta = np.zeros(len(JOFF))
        return Tec, Tbb, delta

    def resid(self, x, sel=None, **fx):
        Tec, Tbb, delta = self.unpack(x, **fx)
        out = []
        for n, (k, ci, q, u, K, D) in enumerate(self.obs):
            if sel is not None and n not in sel:
                continue
            T = bc.inv(self.fk(q, delta) @ Tec[ci]) @ Tbb[k]
            out.append(bc.rres(cv2.projectPoints(bc.OBJ, cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], K, D)[0], u))
        return np.concatenate(out)


def fit(model, x0, sel=None, **fx):
    s = least_squares(model.resid, x0, args=(sel,), kwargs=fx, method="lm", x_scale="jac")
    return s.x, bc.rms_px(s.fun)


def init_x(runs, cams, offsets, init_handeye=""):
    """start: a saved hand-eye (--init-handeye, e.g. zedcal runs) or board_calib's own per-run solutions (first run's
    hand-eye), every run's board from it"""
    if init_handeye:
        y = yaml.safe_load(open(init_handeye))
        T_ec = {c["topic_name"]: np.array(c["T_ee_cam"]) for c in y["cameras"]}
    else:
        first = next(r for r in runs if os.path.isfile(os.path.join(os.path.dirname(r["dir"]), "board_calib.json")))
        res0 = json.load(open(os.path.join(os.path.dirname(first["dir"]), "board_calib.json")))
        T_ec = {c: np.array(res0["cams"][c]["T_ee_cam"]) for c in cams}
    x = [bc.T2vec(T_ec[c]) for c in cams]
    x += [bc.T2vec(bc.board_init(r, cams, T_ec)) for r in runs]  # every board from that hand-eye
    x = np.concatenate(x)
    return np.r_[x, np.zeros(len(JOFF))] if offsets else x


def board_by_cam(model, k, ci, Tec, delta, T0):
    """board k from camera ci's images only (hand-eye + delta fixed) and each image's board-in-base corners"""
    obs = [(q, u, K, D) for (kk, cc, q, u, K, D) in model.obs if kk == k and cc == ci]
    if len(obs) < 2:
        return None, None

    def res(x):
        Tbb = bc.vec2T(x)
        out = []
        for q, u, K, D in obs:
            T = bc.inv(model.fk(q, delta) @ Tec[ci]) @ Tbb
            out.append(bc.rres(cv2.projectPoints(bc.OBJ, cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], K, D)[0], u))
        return np.concatenate(out)
    T = bc.vec2T(least_squares(res, bc.T2vec(T0), method="lm").x)
    per = []
    for q, u, K, D in obs:
        ok, rv, tv = bc.pnp(u, K, D)
        P = bc.tf(model.fk(q, delta) @ Tec[ci] @ bc.Tmat(cv2.Rodrigues(rv)[0], tv), bc.OBJ)
        per.append(np.linalg.norm(P - bc.tf(T, bc.OBJ), axis=1))
    return T, np.array(per)


def fix_flips(runs, handeye_yaml, arm):
    """Checker board only: an image whose detected corner order is rotated 180 deg (the dark-cell test can fail under
    glare: zedcal_1018 camera_2 image 11, board yaw -55 vs 125 deg) puts its board 180 deg off and wrecks the board /
    ZED fit (scatter 190 mm). With a saved hand-eye each image's board yaw in base is known: images ~180 deg from the
    run's majority get their corner order reversed (= the 180-deg relabelling); still inconsistent -> dropped."""
    if bc.BOARD != "checker" or not handeye_yaml:
        return
    import yaml
    off = np.zeros(7)
    off[:] = np.array(yaml.safe_load(open(handeye_yaml))["joint_offsets_rad"], float)
    fixed = bc.load_handeye(handeye_yaml, runs[0].get("serials", {}))

    def yaw_ctr(r, c, i, u):
        cc = r["cams"][c]
        ok, rv, tv = bc.pnp(u, cc["K"], cc["D"])
        p, R = arm.fk(r["q"][i] + off)
        T = bc.Tmat(R, p) @ fixed[c] @ bc.Tmat(cv2.Rodrigues(rv)[0], tv)
        return np.arctan2(T[1, 0], T[0, 0]), bc.tf(T, bc.BOARD_CENTRE[None])[0]

    for r in runs:
        ys = [(c, k, *yaw_ctr(r, c, i, u)) for c in r["cams"] if c in fixed for k, (i, u) in enumerate(r["cams"][c]["dets"])]
        if len(ys) < 3:
            continue
        z = np.exp(1j * np.array([y[2] for y in ys]))
        ref = np.angle(np.median(z.real) + 1j * np.median(z.imag))
        ctr_ref = np.median([y[3] for y in ys], 0)
        for c, k, y, ctr in ys:
            dc = np.linalg.norm(ctr - ctr_ref)
            if dc > 0.01:  # grid locked one square off (zedcal_1018 camera_2 image 11: centre 30 mm = 1 square off)
                i = r["cams"][c]["dets"][k][0]
                r["cams"][c]["dets"][k] = None
                print(f"{os.path.basename(os.path.dirname(r['dir']))}: {c} image {i}: board centre {dc * 1000:.0f} mm "
                      f"from the run's median (grid shifted / wrong pattern): dropped", flush=True)
                continue
            if abs(np.angle(np.exp(1j * (y - ref)))) < np.radians(90):
                continue
            i, u = r["cams"][c]["dets"][k]
            y2, _ = yaw_ctr(r, c, i, u[::-1].copy())
            if abs(np.angle(np.exp(1j * (y2 - ref)))) < np.radians(10):
                r["cams"][c]["dets"][k] = (i, u[::-1].copy())
                print(f"{os.path.basename(os.path.dirname(r['dir']))}: {c} image {i}: corner order was rotated 180 deg "
                      f"(board yaw {np.degrees(y):.0f} vs {np.degrees(ref):.0f} deg): re-ordered", flush=True)
            else:
                r["cams"][c]["dets"][k] = None
                print(f"{os.path.basename(os.path.dirname(r['dir']))}: {c} image {i}: board yaw {np.degrees(y):.0f} vs "
                      f"{np.degrees(ref):.0f} deg, not a 180-deg relabelling: dropped", flush=True)
        for c in r["cams"]:
            r["cams"][c]["dets"] = [d for d in r["cams"][c]["dets"] if d is not None]


def zed_only(a, runs):
    """Fixed wrist calibration: each run's board from the wrist cameras (FK with the joint offsets), ZED pose fitted on
    all runs, and every run held out once (ZED fitted on the others vs the wrist board)."""
    import yaml
    cfg = yaml.safe_load(open(a.calib))
    off = np.array(cfg["joint_offsets_rad"], float)[JOFF]
    serials = runs[0].get("serials", {})
    fixed = bc.load_handeye(a.calib, serials)
    cams = sorted(fixed)
    arm = pik.Arm(ee_profile=runs[0]["profile"])
    fix_flips(runs, a.calib, arm)
    m = Model(runs, cams, arm, False)
    Tec = [fixed[c] for c in cams]
    boards = []
    for k, r in enumerate(runs):
        T0 = bc.board_init(r, cams, fixed)
        by = [board_by_cam(m, k, ci, Tec, off, T0) for ci in range(len(cams))]
        ok = [b for b in by if b[0] is not None]
        P = np.mean([bc.tf(b[0], bc.OBJ) for b in ok], 0)  # wrist board corners (mean over cameras)
        # rigid board pose through those corners (Kabsch) for the ZED fit
        A_, B_ = bc.OBJ - bc.OBJ.mean(0), P - P.mean(0)
        U, _, Vt = np.linalg.svd(B_.T @ A_)
        Rb = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        boards.append(bc.Tmat(Rb, P.mean(0) - Rb @ bc.OBJ.mean(0)))
        msg = f"{os.path.basename(a.runs[k])}: wrist board from " + ", ".join(
            f"{cams[ci]} ({len(b[1])} img, scatter {np.sqrt((b[1] ** 2).mean()) * 1000:.2f} mm)" for ci, b in enumerate(by)
            if b[0] is not None)
        if len(ok) == 2:
            msg += f"; camera_1 vs camera_2 rms {bc.corner_diff(ok[0][0], ok[1][0])['rms_mm']:.2f} mm"
        print(msg, flush=True)
    fit = bc.zed_fit(runs, boards, range(len(runs)))
    if fit is None:  # e.g. ChArUco runs: the ZED cannot read the markers at HD720 (wrist data still usable for a refit)
        print("no ZED pose: the ZED saw the board in none of these runs (wrist data kept for a hand-eye refit)")
        return 1
    T_bz, zr = fit
    print(f"ZED pose (all {len(runs)} placements): t {np.round(T_bz[:3, 3], 4).tolist()} m, reprojection {zr:.3f} px")
    out = {"T_base_zed_optical": T_bz.tolist(), "reproj_px": zr, "heldout": []}
    for k in range(len(runs)):
        others = [j for j in range(len(runs)) if j != k]
        if not others:
            break
        T_k, _ = bc.zed_fit([runs[j] for j in others], [boards[j] for j in others], range(len(others)))
        d = bc.corner_diff(T_k @ runs[k]["zed"]["T_zb"], boards[k])
        out["heldout"].append({"run": a.runs[k], **d})
        print(f"  HOLD-OUT {os.path.basename(a.runs[k])}: ZED vs wrist board bias {d['mean_offset_mm']} mm (base x/y/z), "
              f"rms {d['rms_mm']:.2f}, in-plane |bias| {np.linalg.norm(d['mean_offset_mm'][:2]):.2f} mm", flush=True)
    rows = ",\n".join("        [" + ", ".join(f"{v: .6f}" for v in row) + "]" for row in T_bz)
    o = a.out or os.path.join(a.runs[-1], "zed_static_camera_kin.yaml")
    ho = max((np.linalg.norm(h["mean_offset_mm"][:2]) for h in out["heldout"]), default=float("nan"))
    open(o, "w").write(f"# kin_calib.py --calib {a.calib} {' '.join(a.runs)}\n# ZED 2i left rectified optical frame "
                       f"(z fwd, x right, y down) in the robot base frame; wrist chain with joint offsets.\n"
                       f"# reprojection {zr:.3f} px; worst hold-out in-plane bias {ho:.2f} mm\n"
                       f"static_cameras:\n  - name: zed\n    T_base_optical:\n      [\n{rows}\n      ]\n")
    json.dump(out, open(o.replace(".yaml", ".json"), "w"), indent=1)
    print(f"-> {o}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="")
    ap.add_argument("--calib", default="", help="ZED-only mode: saved wrist_gemini_handeye.yaml (hand-eye + joint "
                    "offsets, fixed); runs = placements seen by the SAME (unmoved) ZED")
    ap.add_argument("--init-handeye", default="", help="full mode: start from this wrist_gemini_handeye.yaml (needed for "
                    "zedcal runs, which have no board_calib.json)")
    ap.add_argument("--save-calib", default="", help="full mode: write the hand-eye + joint-offset fit into this yaml "
                    "(serials / format from --init-handeye) if every held-out camera_1-vs-camera_2 rms <= --gate-mm")
    ap.add_argument("--gate-mm", type=float, default=1.5)
    a = ap.parse_args()
    runs = [load(r) for r in a.runs]
    if a.calib:
        return zed_only(a, runs)
    cams = sorted({c for r in runs for c in r["cams"]})
    arm = pik.Arm(ee_profile=runs[0]["profile"])
    fix_flips(runs, a.init_handeye, arm)
    report = {"runs": a.runs, "models": {}}
    for offsets in (False, True):
        name = "hand-eye + joint offsets j2-j6" if offsets else "hand-eye only"
        m = Model(runs, cams, arm, offsets)
        x_all, rms_all = fit(m, init_x(runs, cams, offsets, a.init_handeye))
        Tec, Tbb, delta = m.unpack(x_all)
        out = {"fit_all_rms_px": rms_all, "joint_offsets_mrad": (delta * 1000).round(2).tolist(),
               "T_ee_cam": {c: Tec[i].tolist() for i, c in enumerate(cams)}, "heldout": []}
        print(f"\n=== {name}: all placements fit {rms_all:.2f} px"
              + (f", joint offsets j2-j6 [mrad] {np.round(delta * 1000, 2).tolist()}" if offsets else ""), flush=True)
        for k in range(len(runs)):
            others = [j for j in range(len(runs)) if j != k]
            sub = Model([runs[j] for j in others], cams, arm, offsets)
            n_tr = {c: sum(1 for o in sub.obs if o[1] == ci) for ci, c in enumerate(cams)}
            if min(n_tr.values()) < 5:
                print(f"  held-out placement {k}: skipped (training images per camera {n_tr} < 5)", flush=True)
                continue
            x0 = np.r_[np.concatenate([bc.T2vec(T) for T in Tec]), np.concatenate([bc.T2vec(Tbb[j]) for j in others]),
                       delta if offsets else []]
            xs, rms_tr = fit(sub, x0)
            Tec_k, Tbb_o, delta_k = sub.unpack(xs)
            T0 = Tbb[k]
            by = [board_by_cam(m, k, ci, Tec_k, delta_k, T0) for ci in range(len(cams))]
            line = {"heldout": k, "train_rms_px": rms_tr}
            msg = f"  held-out placement {k} ({os.path.basename(a.runs[k])}), trained on {others} ({rms_tr:.2f} px):"
            for ci, (Tb, per) in enumerate(by):
                if per is not None:
                    line[f"{cams[ci]}_scatter_rms_mm"] = float(np.sqrt((per ** 2).mean()) * 1000)
                    msg += f" {cams[ci]} scatter {line[f'{cams[ci]}_scatter_rms_mm']:.2f} mm ({len(per)} img);"
            if all(b[0] is not None for b in by) and len(by) == 2:
                d = bc.corner_diff(by[0][0], by[1][0])
                line["cam_vs_cam"] = d
                msg += f" camera_1 vs camera_2 board: offset {d['mean_offset_mm']} mm, rms {d['rms_mm']:.2f}"
            print(msg, flush=True)
            # ZED: pose from the training placements' wrist boards, tested on board k (wrist board from all cameras)
            Tb_wrist = [bc.vec2T(xs[6 * len(cams) + 6 * jj:6 * len(cams) + 6 * jj + 6]) for jj in range(len(others))]
            zfit = bc.zed_fit([runs[j] for j in others], Tb_wrist, range(len(others)))
            if zfit is not None and runs[k]["zed"] is not None:
                T_bz, zr = zfit
                Tk = [b[0] for b in by if b[0] is not None]
                if Tk:  # wrist board k: mean of the per-camera boards (corners)
                    Pw = np.mean([bc.tf(T, bc.OBJ) for T in Tk], 0)
                    Pz = bc.tf(T_bz @ runs[k]["zed"]["T_zb"], bc.OBJ)
                    dd = Pz - Pw
                    nn = np.linalg.norm(dd, axis=1)
                    line["zed_bias_mm"] = (dd.mean(0) * 1000).round(2).tolist()
                    line["zed_rms_mm"] = float(np.sqrt((nn ** 2).mean()) * 1000)
                    print(f"    ZED (fitted on {others}, {zr:.2f} px) vs wrist on held-out board: bias "
                          f"{line['zed_bias_mm']} mm (base x/y/z), rms {line['zed_rms_mm']:.2f} mm, in-plane |bias| "
                          f"{np.linalg.norm(dd.mean(0)[:2]) * 1000:.2f} mm", flush=True)
            out["heldout"].append(line)
        report["models"][name] = out
    o = a.out or os.path.join(a.runs[-1], "kin_calib.json")
    json.dump(report, open(o, "w"), indent=1)
    print(f"-> {o}")
    if a.save_calib:
        save_calib(a, report["models"]["hand-eye + joint offsets j2-j6"])


def save_calib(a, m):
    """write the offsets model into a wrist_gemini_handeye.yaml (same layout as --init-handeye), gated on held-out
    camera_1-vs-camera_2 agreement"""
    cvc = [h["cam_vs_cam"]["rms_mm"] for h in m["heldout"] if "cam_vs_cam" in h]
    if len(cvc) < 2 or max(cvc) > a.gate_mm:
        print(f"NOT saved: held-out cam-vs-cam rms {np.round(cvc, 2).tolist()} mm (need >= 2 placements, all <= "
              f"{a.gate_mm})")
        return
    if not a.init_handeye:
        sys.exit("--save-calib needs --init-handeye (serials and file layout)")
    import re
    s = open(a.init_handeye).read()
    off = [0.0] + [v / 1000 for v in m["joint_offsets_mrad"]] + [0.0]
    s = re.sub(r"joint_offsets_rad: \[[^\]]*\]", "joint_offsets_rad: [" + ", ".join(f"{v:.5f}" for v in off) + "]", s)
    lines, cur = s.split("\n"), None
    for i, ln in enumerate(lines):
        mm = re.search(r"topic_name: (camera_\d)", ln)
        if mm:
            cur = mm.group(1)
        if ln.strip().startswith("T_ee_cam:") and cur in m["T_ee_cam"]:
            rows = ", ".join("[" + ", ".join(f"{x: .6f}" for x in r) + "]" for r in m["T_ee_cam"][cur])
            lines[i] = ln[:ln.index("T_ee_cam:")] + "T_ee_cam: [" + rows + "]"
    s = "\n".join(lines)
    val = {f"heldout_{h['heldout']}": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in h.items()
                                        if isinstance(v, (int, float))} for h in m["heldout"]}
    s = re.sub(r"^validation: .*$", "validation: " + json.dumps(val), s, flags=re.M)
    s = re.sub(r"^ee_frame:", f"# refit (kin_calib.py --save-calib) on {[os.path.basename(r) for r in a.runs]}: held-out "
               f"cam-vs-cam {np.round(cvc, 2).tolist()} mm\nee_frame:", s, count=1, flags=re.M)
    open(a.save_calib, "w").write(s)
    print(f"saved hand-eye + joint offsets -> {a.save_calib}")


if __name__ == "__main__":
    main()
