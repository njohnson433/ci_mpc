#!/usr/bin/env python3
"""Pin-sorting session 1 on the real FR3 (no pushing): tool hand-over, tool-tip calibration, pin perception check.
Run through `mpc_free_space_session.sh tool <step> [args]` (robot at home, cartesian_impedance_controller holding, both
wrist Geminis with depth registered to colour, ZED capture every 0.5 s into <run>/zed, gripper node loaded).

Steps (one or several, in order: e.g. `tool grip tipcal zedtip pinscan`):
  grip     open the gripper, you insert the screwdriver (shaft straight down along the hand, handle in the fingers),
           press Enter, grasp at --grip-force; checks the grasp (width > 3 mm and the action succeeded)
  tipcal   at home (tip ~0.37 m above the table): tool_tip_calib.py --live -> <run>/tipcal/tool_tip.yaml (axis, lateral
           offset, radius; axial = LOWER BOUND). Prints the camera_1 vs camera_2 spread: > 3 mm = real depth on the shaft
           is not good enough for this method
  zedtip   per site (3 spots in front of the ZED x 2 hand yaws): tip --tip-h above the table, settle, then raised by
           --raise, settle. Logs pose + wall time; after the session (ZED stopped) `zedsolve` pairs the ZED frames by
           time and runs tool_tip_zed.py -> updates tool_tip.yaml with the ZED axial length
  pinscan  ZED pin detection on the newest ZED frame (pin_detect_zed, region --pin-region) -> hand over the pin
           cluster, tip --scan-h above the table, 2 hand yaws, wrist depth (tool masked) -> pin_fit -> ZED vs wrist per
           pin -> <run>/pinscan/pinscan.json
  tipcheck hover the tip --check-h (20 mm) above the table at --check-xy using the SHORTEST length estimate; you read
           the tip-table gap with a ruler and type it -> measured length (ground truth for SAM / depth / ZED)
  look     hover over the pin cluster (ZED detection or --look-xy) with the tip --look-h above the table, record
           wrist depth (30 frames) + colour (5) per camera to <run>/look/, hold until Enter (watch gemini_live.sh),
           then lift + home. With the tool already in the gripper: `tool look --tool <earlier run>/tipcal/tool_tip.yaml`
  push     scripted straight push of ONE isolated pin (stage A, no C3+): wrist-colour pin pose at the look pose ->
           tip 5 mm above the measured table, contact on the SQUARE HEAD only (user: never the threaded shank),
           --push-dist (2 cm) at --push-speed, low z stiffness; force / tracking / table guards; then re-measure
  zedcheck the first zedtip site again at the END (slip check: zedsolve compares its tip length with zedtip's)
  gatecheck (offline) re-run the tipcal quality gates on <out>/tipcal
  zedsolve (offline, after the ZED capture stopped) pair + solve the zedtip captures (+ the zedcheck pair separately)
  --dry-run  no ROS / robot: IK + safety of every planned pose (joint limits, hand / cameras >= 15 cm, tool tip >=
           --tool-clear above the table along the joint-linear moves), ZED pixel of each zedtip site

Moves: joint space only (Franka move_to_start, IK chained from the measured q; joint_calib_real.py's machinery). Safety
stops: move monitor (mode / timeout / tolerance), reflexes abort, tool-tip clearance checked before every move.
"""
import argparse
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "ci_mpc_perception"))
import plan_ik_check as pik  # noqa: E402

FLANGE_PROFILE = os.path.join(HERE, "desk_ee_none_flange.endeffector-profile.json")
HANDEYE = os.path.join(ROOT, "ci_mpc_perception", "config", "wrist_gemini_handeye.yaml")
CAMS_YAML = os.path.join(ROOT, "ci_mpc_perception", "config", "push_cams_real.yaml")
MTS = "move_to_start_example_controller"
FINGER_END = 0.1129 + 0.003                                  # closed fingertips, flange z [m]

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("steps", nargs="+", choices=["grip", "tipcal", "zedtip", "pinscan", "zedcheck", "tipcheck", "look", "push", "zedsolve", "pinverify",
                                                "gatecheck", "pinsee", "pinsee_solve"])
p.add_argument("--out", required=True, help="run dir (the session's <run>; ZED frames in <out>/zed)")
p.add_argument("--dry-run", action="store_true")
p.add_argument("--tool", default="", help="tool_tip.yaml (default: <out>/tipcal/tool_tip.yaml)")
p.add_argument("--table-z", type=float, default=0.01, help="table top, base z [m] for the clearance checks")
p.add_argument("--tool-clear", type=float, default=0.04, help="tool tip >= this above the table on every move [m]")
p.add_argument("--tip-len", type=float, default=0.0, help="OPTIONAL ruler length of the tool, tip below the flange [m]: "
               "one more independent estimate (no default: the tool changes). The safe length is the max of all "
               "independent estimates that passed the tipcal gates")
p.add_argument("--plan-len", type=float, default=0.35, help="--dry-run only: tool length assumed for planning [m]")
p.add_argument("--len-margin", type=float, default=0.01, help="added to the tool length for placement / clearance [m]")
p.add_argument("--tip-h", type=float, default=0.06, help="zedtip: tip height above the table [m]")
p.add_argument("--raise", dest="raise_h", type=float, default=0.08, help="zedtip: raise for the background image [m]")
p.add_argument("--sites", default="0.45,-0.05;0.50,0.05;0.42,0.10", help="zedtip tip xy sites [m]")
p.add_argument("--yaws", default="0,60", help="hand yaw offsets from home [deg]")
p.add_argument("--known-pins", default="", help="pinsee: the loop's last pin list (pins.json): known pins outside every "
               "ZED cluster get extra scan views")
p.add_argument("--pin-cluster-join", type=float, default=0.10, help="pinsee: ZED clusters whose box is within this of "
               "the main cluster's box are scanned too (pins pushed away from the pile) [m]")
p.add_argument("--pin-detector", default="auto", choices=["auto", "classic", "sam"],
               help="pinsee: auto = classical (pin_classic, CPU ~1 s), SAM only if not trusted / a blob of >= 3 pins")
p.add_argument("--sam-python", default=os.path.expanduser("~/venvs/sam/bin/python"),
               help="python with SAM 2 for tool_tip_sam.py (missing: colour edge fallback tool_tip_color.py)")
p.add_argument("--check-xy", default="0.50,0.0", help="tipcheck: hover spot x,y [m] (put the ruler there)")
p.add_argument("--check-h", type=float, default=0.020, help="tipcheck: tip height above the table by the SHORTEST "
               "length estimate [m]")
p.add_argument("--verify-pins", default="", help="pinverify: pin_update's pins_after.json with a 'verify' entry")
p.add_argument("--verify-tol", type=float, default=0.008, help="pinverify: sanity bound, max fit-vs-tracked offset [m]")
p.add_argument("--verify-agree", type=float, default=0.004, help="pinverify: max camera_1 vs camera_2 fit offset [m]")
p.add_argument("--verify-yaw", type=float, default=15.0, help="pinverify: max fit-vs-tracked yaw difference [deg]")
p.add_argument("--look-xy", default="", help="look: x,y of the spot to look at [m] (default: the ZED pin cluster centre)")
p.add_argument("--look-h", type=float, default=0.06, help="look: tip height above the table [m]")
p.add_argument("--look-yaw", type=float, default=0.0, help="look: hand yaw from home [deg]")
p.add_argument("--look-shift", type=float, default=0.0, help="look: move the hand this far [m] towards -x of the hand "
               "yaw so the tool is not over the cluster (the cameras still see it)")
p.add_argument("--push-dir", default="lateral", choices=["lateral", "lateral-", "axial"],
               help="push: lateral = across the pin onto a flat HEAD side face (+y of the pin), lateral- = the other side, "
                    "axial = onto the head's END face, towards the shank. Never the threaded shank (user)")
p.add_argument("--contact-x", type=float, default=0.006, help="push lateral: contact point along the pin axis, pin frame "
               "[m] (head spans -4..+16 mm; +6 = head centre; clipped to -1..+13 mm so the 3 mm tool stays on the head)")
p.add_argument("--push-dist", type=float, default=0.02, help="push: pin displacement wanted [m]")
p.add_argument("--push-speed", type=float, default=0.01, help="push: tip speed [m/s]")
p.add_argument("--push-h", type=float, default=0.005, help="push: tip height above the measured table [m] (pin 10 mm)")
p.add_argument("--push-kz", type=float, default=1200.0, help="push: z stiffness during descent / push [N/m]")
p.add_argument("--max-force", type=float, default=8.0, help="push: abort above this external force for 0.1 s [N]")
p.add_argument("--max-track", type=float, default=0.012, help="push: abort if the tip is this far from its set-point [m]")
p.add_argument("--zed-dwell", type=float, default=1.5, help="[s] still at each zedtip pose (ZED frames every 0.5 s)")
p.add_argument("--pin-region", default="0.35,0.65,-0.35,0.35", help="pinscan: x0,x1,y0,y1 base [m]")
p.add_argument("--scan-h", type=float, default=0.05, help="pinscan: tip height above the table [m]")
p.add_argument("--see-views", type=int, default=4, help="pinsee: wrist scan poses over the ZED cluster")
p.add_argument("--see-heights", default="0.10,0.13,0.16", help="pinsee: tool-tip heights above the table to search [m]")
p.add_argument("--pin-table-z", type=float, default=0.0033, help="pinsee: table top for the pin geometry (ZED plane) [m]")
p.add_argument("--zed-img", default="", help="pinsee --dry-run: ZED still for the coarse region (default: newest <out>/zed)")
p.add_argument("--zed-dir", default="", help="pinsee: ZED stills dir (default <out>/zed; the pinpush loop: <run>/zed)")
p.add_argument("--zed-fresh", type=float, default=0.0, help="pinsee: wait up to this long [s] for a ZED still newer than "
               "the start (the arm just left the ZED's view)")
p.add_argument("--grip-countdown", type=float, default=10.0, help="grip: > 0 = no Enter before the grasp: after the "
               "gripper opens, count down this many seconds (insert and hold the screwdriver), then grasp (user 2026-11-24). "
               "The Enter after the grasp (hand away before calibrating) stays. Default 10 s (user 2026-11-24); 0 = Enter before the grasp.")
p.add_argument("--grip-force", type=float, default=70.0, help="[N] Franka Hand: 70 N continuous rating (user, tool_1336: "
               "50 N may let the screwdriver move); > 70 warns, > 100 refused")
p.add_argument("--settle", type=float, default=1.0)
p.add_argument("--still", type=float, default=0.0005)
p.add_argument("--hold", default="cartesian_impedance_controller")
p.add_argument("--tol", type=float, default=0.1)
a = p.parse_args()
for _name in ("look_xy", "check_xy"):                          # fail BEFORE any robot step (tool_1525: --look-xy X,Y)
    _v = getattr(a, _name)
    if _v:
        try:
            assert len([float(x) for x in _v.split(",")]) == 2
        except (ValueError, AssertionError):
            p.error(f"--{_name.replace('_', '-')} must be two numbers in metres, e.g. 0.443,-0.022 (got '{_v}')")
os.makedirs(a.out, exist_ok=True)
TOOL = a.tool or os.path.join(a.out, "tipcal", "tool_tip.yaml")
arm = pik.Arm(pik.URDF, FLANGE_PROFILE)                       # EE = flange: set-points are flange poses
Q_OFF = np.array(yaml.safe_load(open(HANDEYE))["joint_offsets_rad"], float)
P_HOME, R_HOME = arm.fk(pik.Q_HOME)
log = {"args": vars(a), "moves": [], "zedtip": [], "t_start": time.time()}


def T_flange(q, offsets=True):
    pf, Rf = arm.fk(np.asarray(q) + (Q_OFF if offsets else 0.0))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rf, pf
    return T


def tool_tip():
    """(tip_flange, axis_flange, radius): calibrated if available, else the nominal straight tool (planning)."""
    if os.path.exists(TOOL):
        t = yaml.safe_load(open(TOOL))
        return np.array(t["tip_flange"], float), np.array(t["axis_flange"], float), float(t["radius"])
    return np.array([0.0, 0.0, a.plan_len]), np.array([0.0, 0.0, 1.0]), 0.003


def safe_tip():
    """The tip used for EVERY pose placement and clearance check: the LONGEST of the independent length estimates that
    passed the tipcal gates (SAM two-ray tip, the wrist depth points' end, the ZED, --tip-len if given) + --len-margin.
    tool_1357: a SAM calibration 57 mm short (hand in the images) put the real tip ~3 mm above the table in zedtip and
    into it in pinscan. A too-short estimate can only lift the tool now; no hard-coded tool length (tools change).
    No gated calibration yet -> only --dry-run may plan (with --plan-len); real moves that place the tool abort."""
    if not os.path.exists(TOOL):
        if a.dry_run:
            return np.array([0.0, 0.0, a.plan_len + a.len_margin])
        abort("no gated tool calibration yet: run tipcal first (nothing that places the tool may move before it)")
    t = yaml.safe_load(open(TOOL))
    if not a.dry_run and not t.get("gates_passed"):
        abort(f"{TOOL} did not pass the tipcal gates: refusing to place the tool with it")
    tip_f = np.array(t["tip_flange"], float)
    zs = [tip_f[2]] + [float(t[k]) for k in ("depth_end_flange_z", "sam_tip_z", "ruler_tip_z", "tipcheck_tip_z")
                       if t.get(k)]
    out = tip_f.copy()
    out[2] = max(zs) + a.len_margin
    return out


def Rz(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def flange_for_tip(xy, h, yaw_deg):
    """Flange set-point (p, R) putting the tool tip at (x, y, table + h), hand = home orientation turned by yaw."""
    R = Rz(yaw_deg) @ R_HOME
    tip_f = safe_tip()
    p_tip = np.array([xy[0], xy[1], a.table_z + h])
    return p_tip - R @ tip_f, R


def tip_height(q):
    """q in MODEL joints (= measured + joint offsets): the calibrated frame the tool calibration lives in."""
    T = T_flange(q, offsets=False)
    tip = safe_tip()
    return (T[:3, :3] @ tip + T[:3, 3])[2] - a.table_z


def length_estimates():
    """Independent tool-length estimates [m] (flange z of the tip) in the gated tool_tip.yaml."""
    t = yaml.safe_load(open(TOOL))
    e = {"SAM two-ray": t.get("sam_tip_z"), "wrist depth end": t.get("depth_end_flange_z"),
         "ZED side view": t["tip_flange"][2] if t.get("zed_axial") else None, "ruler (--tip-len)": t.get("ruler_tip_z"),
         "earlier tipcheck": t.get("tipcheck_tip_z")}
    return {k: float(v) for k, v in e.items() if v}


def plan_check(targets, q0, relaxed=False, tip_override=None, need_override=None):
    """pik.check (joint limits, TCP / fingertips / cameras >= 15 cm) + the tool tip along every joint-linear move.
    relaxed (retreats from a low pose): hand / cameras >= 5 cm and the tip never below min(--tool-clear, where it is
    now - 3 mm). tool_1357: the absolute 15 cm rule failed for the return HOME from the low scan pose -> abort left the
    arm parked with the tip near the table."""
    ok, qs = pik.check({"poses": [{"p": list(pp), "R": RR.tolist(), "for": n} for n, pp, RR in targets],
                        "table_z": a.table_z}, arm=arm, q0=q0, verbose=a.dry_run, clear=0.05 if relaxed else 0.15)
    need_tip = min(a.tool_clear, tip_height(q0) - 0.003) if relaxed else a.tool_clear
    tip_f = safe_tip()
    if tip_override is not None:
        tip_f, need_tip = tip_override, need_override
    print(f"  tool length for placement / clearance {tip_f[2] * 1000:.0f} mm (longest gated estimate + "
          f"{a.len_margin * 1000:.0f} margin{'; DRY RUN --plan-len' if not os.path.exists(TOOL) else ''})", flush=True)
    worst, q_prev = 9.0, q0
    for (n, _, _), q in zip(targets, qs):
        for s in np.linspace(0, 1, 41):
            qq = q_prev + s * (q - q_prev)
            T = T_flange(qq, offsets=False)
            worst = min(worst, (T[:3, :3] @ tip_f + T[:3, 3])[2] - a.table_z)
        q_prev = q
    tip_ok = worst >= need_tip - 1e-4
    print(f"  tool tip lowest {worst * 100:.1f} cm above the table along the moves (need >= {need_tip * 100:.1f}) "
          f"-> {'OK' if tip_ok else 'FAIL'}", flush=True)
    return ok and tip_ok, qs


def zedtip_targets():
    out = []
    for i, s in enumerate(a.sites.split(";")):
        xy = [float(v) for v in s.split(",")]
        for yaw in [float(v) for v in a.yaws.split(",")]:
            pA, R = flange_for_tip(xy, a.tip_h, yaw)
            pB = pA + np.array([0, 0, a.raise_h])
            out.append((f"site{i}_yaw{yaw:+.0f}_A", pA, R))
            out.append((f"site{i}_yaw{yaw:+.0f}_B", pB, R))
    return out


def zed_pixel(P):
    cfg = yaml.safe_load(open(CAMS_YAML))
    k = next(c for c in cfg["static_cameras"] if c["name"] == "zed")
    T = np.linalg.inv(np.array(k["T_base_optical"], float))
    w = 1280.0                                                 # HD720 (zed_capture default for this preset)
    f = (w / 2) / math.tan(math.radians(k["hfov_deg"]) / 2)
    pc = T[:3, :3] @ P + T[:3, 3]
    return f * pc[0] / pc[2] + w / 2, f * pc[1] / pc[2] + 360.0, pc[2]



def _die(msg):
    """abort() once the robot side exists (it lifts + goes home); a plain exit in --dry-run / offline."""
    f = globals().get("abort")
    if f is None or a.dry_run:
        sys.exit(f"ABORT: {msg}")
    f(msg)

def pinsee_plan(Ks, shape, zimg_path=None):
    """ZED coarse cluster (pin_scan.coarse_region) -> wrist scan views (pin_scan.scan_views / pick_views, IK-checked)."""
    import cv2
    import pin_detect_zed as PD
    import pin_scan as PS
    from tool_tip_calib import load_cams
    zdir = a.zed_dir or os.path.join(a.out, "zed")
    if zimg_path is None:
        def _imgs():
            return sorted(f for f in os.listdir(zdir) if f.startswith("zed_") and f.endswith(".png")) \
                if os.path.isdir(zdir) else []
        t_req, imgs = time.time(), _imgs()
        while a.zed_fresh > 0 and time.time() - t_req < a.zed_fresh and \
                not (imgs and os.path.getmtime(os.path.join(zdir, imgs[-1])) > t_req + 0.5):
            time.sleep(0.2)
            imgs = _imgs()
        if not imgs:
            _die("pinsee: no ZED frame in <out>/zed")
        zimg_path = os.path.join(zdir, imgs[-1])
    calib = os.path.join(os.path.dirname(zimg_path), "zed_calib.json")
    zimg = cv2.imread(zimg_path)
    for _ in range(10):                  # a frame still being written reads as None (pinpush_1722): retry briefly
        if zimg is not None:
            break
        time.sleep(0.1)
        zimg = cv2.imread(zimg_path)
    if zimg is None:
        _die(f"pinsee: cannot read the ZED frame {zimg_path}")
    zcam = PD.Cam(calib)
    region = [float(v) for v in a.pin_region.split(",")]
    clusters, _ = PS.coarse_region(zimg, zcam, a.pin_table_z, region)
    if not clusters:
        _die("pinsee: the ZED sees no pins in --pin-region")
    for c in clusters:
        print(f"pinsee: ZED cluster at ({c['centre'][0]:.3f}, {c['centre'][1]:.3f}), bbox x {c['bbox'][0]:.3f}..{c['bbox'][1]:.3f} "
              f"y {c['bbox'][2]:.3f}..{c['bbox'][3]:.3f} ({c['n_blobs']} blobs, {c['n_px']} px)", flush=True)
    cl = clusters[0]
    # every ZED cluster near the main one belongs to the task (pinpush_1142: pin 8 pushed > 5 cm from the rest became a
    # second ZED cluster, the scan only covered clusters[0] -> scans 2-4 found 8 of 9 pins, the run ended "8/8").
    # Views: the usual ones for the main cluster + 2 for each joined cluster (one box over both fitted 1 view only);
    # the solve uses the union box (ROI / kept filter).
    extra = []
    for c in clusters[1:]:
        b0, b1 = cl["bbox"], c["bbox"]
        gx = max(0.0, max(b0[0], b1[0]) - min(b0[1], b1[1]))
        gy = max(0.0, max(b0[2], b1[2]) - min(b0[3], b1[3]))
        if math.hypot(gx, gy) <= a.pin_cluster_join:
            extra.append(c)
            print(f"pinsee: ZED cluster at ({c['centre'][0]:.3f}, {c['centre'][1]:.3f}) joined (extra views)", flush=True)
        else:
            print(f"pinsee: ZED cluster at ({c['centre'][0]:.3f}, {c['centre'][1]:.3f}) is {math.hypot(gx, gy) * 100:.0f} cm "
                  f"from the main one (> --pin-cluster-join): NOT scanned", flush=True)
    # pins we already know (the loop's last list, --known-pins) that no ZED cluster covers get their own views
    # (pinpush_1216 scan 2: pin 8 tracked at (0.315, 0.045), outside the ZED box x >= 0.344 and not a ZED cluster of its
    # own -> the rescan found 8 of 9 pins)
    if a.known_pins and os.path.exists(a.known_pins):
        boxes = [cl["bbox"]] + [c["bbox"] for c in extra]
        for kp in json.load(open(a.known_pins)).get("pins", []):
            x_, y_ = float(kp["pose"][0]), float(kp["pose"][1])
            if any(b[0] + 0.01 <= x_ <= b[1] - 0.01 and b[2] + 0.01 <= y_ <= b[3] - 0.01 for b in boxes):
                continue
            bb = [x_ - 0.035, x_ + 0.035, y_ - 0.035, y_ + 0.035]
            near_ = [e for e in extra if e.get("known") and abs(e["centre"][0] - x_) < 0.05 and abs(e["centre"][1] - y_) < 0.05]
            if near_:                                         # share the views of a nearby known pin's box
                e = near_[0]
                b_ = e["bbox"]
                e["bbox"] = [min(b_[0], bb[0]), max(b_[1], bb[1]), min(b_[2], bb[2]), max(b_[3], bb[3])]
                e["centre"] = [(e["bbox"][0] + e["bbox"][1]) / 2, (e["bbox"][2] + e["bbox"][3]) / 2]
                boxes.append(e["bbox"])
            else:
                extra.append(dict(centre=[x_, y_], bbox=bb, n_px=0, n_blobs=1, known=True))
                boxes.append(bb)
            print(f"pinsee: known pin at ({x_:.3f}, {y_:.3f}) outside every ZED cluster -> extra views", flush=True)
    he = load_cams(HANDEYE)
    tip_f, ax_f, rad = tool_tip()
    tip_s = safe_tip()                                        # the LONGEST estimate: the tool drawn as long as it may be
    cands = PS.scan_views(cl["bbox"], a.pin_table_z, R_HOME, tip_s, ax_f, rad, he, Ks, shape=shape,
                          heights=[float(v) for v in a.see_heights.split(",")])

    def ok_ik(o):
        ok, _ = pik.check({"poses": [{"p": list(o["p"]), "R": o["R"].tolist(), "for": "scan"}], "table_z": a.table_z},
                          arm=arm, verbose=False, clear=0.15)
        return ok
    views = PS.pick_views(cands, a.see_views, 60.0, ok_ik)
    if not views:
        _die(f"pinsee: no scan pose sees the whole cluster clear of the tool ({len(cands)} candidates before IK)")
    for c in extra:
        cands_c = PS.scan_views(c["bbox"], a.pin_table_z, R_HOME, tip_s, ax_f, rad, he, Ks, shape=shape,
                                heights=[float(v) for v in a.see_heights.split(",")])
        v_c = PS.pick_views(cands_c, 2, 60.0, ok_ik)
        if not v_c:
            _die(f"pinsee: no scan pose sees the joined cluster at ({c['centre'][0]:.3f}, {c['centre'][1]:.3f}) "
                 f"({len(cands_c)} candidates before IK)")
        views += v_c
        bb = cl["bbox"]
        b1 = c["bbox"]
        bb = [min(bb[0], b1[0]), max(bb[1], b1[1]), min(bb[2], b1[2]), max(bb[3], b1[3])]
        cl = dict(cl, bbox=bb, centre=[(bb[0] + bb[1]) / 2, (bb[2] + bb[3]) / 2], n_px=cl["n_px"] + c["n_px"],
                  n_blobs=cl["n_blobs"] + c["n_blobs"])
    # visit in hand-yaw order: joint 7 turns one way only (azimuth order chained +135 -> -120 deg: joint limit)
    views.sort(key=lambda o: o["yaw"])
    for i, o in enumerate(views):
        print(f"  view {i}: {o['cam']} hand yaw {o['yaw']:+.0f} deg, tip {o['h'] * 100:.0f} cm up, flange "
              f"({o['p'][0]:.3f}, {o['p'][1]:.3f}, {o['p'][2]:.3f}), {o['dist']:.2f} m away, {o['px_per_mm']:.2f} px/mm, "
              f"elevation {o['elev_deg']:.0f} deg ({len(cands)} candidates)", flush=True)
    return cl, views, zimg_path


# ------------------------------------------------------------------------------------------------------------ dry run
if a.dry_run:
    print(f"tool: {'calibrated ' + TOOL if os.path.exists(TOOL) else f'nominal straight, --plan-len {a.plan_len * 100:.0f} cm below the flange (dry run only)'}")
    if "zedtip" in a.steps:
        tg = zedtip_targets()
        print(f"zedtip: {len(tg)} set-points")
        ok, _ = plan_check(tg + [("home", P_HOME, R_HOME)], pik.Q_HOME)
        tip_f, _, _ = tool_tip()
        for n, pp, RR in tg[::2]:
            u, v, d = zed_pixel(RR @ tip_f + pp)
            print(f"  {n}: tip at ZED pixel ({u:.0f}, {v:.0f}) of 1280x720, {d:.2f} m away"
                  f"{'' if 40 < u < 1240 and 40 < v < 680 else '  <-- OUTSIDE / at the edge'}")
        print(f"zedtip plan: {'OK' if ok else 'FAIL'}")
    if "pinscan" in a.steps:
        x0, x1, y0, y1 = [float(v) for v in a.pin_region.split(",")]
        for cx, cy in ((x0 + 0.05, 0.0), (x1 - 0.05, 0.0), (0.5, y0 + 0.08), (0.5, y1 - 0.08), (0.5, 0.25)):
            tg = [(f"scan_{cx:.2f}_{cy:.2f}_yaw{y_:+.0f}",) + flange_for_tip((cx, cy), a.scan_h, y_) for y_ in (0, 90)]
            ok, qs = plan_check(tg, pik.Q_HOME)
            # retreat (lift 8 cm + home, relaxed) from the last scan pose, and from that pose 6 cm LOWER (tool_1357)
            for drop in (0.0, 0.06):
                pf, Rf = tg[-1][1] - np.array([0, 0, drop]), tg[-1][2]
                okq, ql = pik.check({"poses": [{"p": list(pf), "R": Rf.tolist(), "for": "low"}], "table_z": a.table_z},
                                    arm=arm, q0=qs[-1], verbose=False, clear=0.0)
                okr, _ = plan_check([("lift", pf + np.array([0, 0, 0.08]), Rf), ("home", P_HOME, R_HOME)], ql[0],
                                    relaxed=True)
                print(f"  retreat from the scan pose{f' {drop * 100:.0f} cm lower' if drop else ''}: "
                      f"{'OK' if okr else 'FAIL'}")
                ok = ok and okr
            print(f"pinscan over ({cx:.2f}, {cy:.2f}): {'OK' if ok else 'FAIL'}")
    if "pinverify" in a.steps:
        # pinpush_0901: from a push's clear pose (tip ~3 cm up) -> lift (relaxed) -> look pose (strict)
        for cx, cy in ((0.40, 0.0), (0.45, 0.08), (0.36, -0.08)):
            p0, R0 = flange_for_tip((cx, cy), 0.031, a.look_yaw)
            ok0, q0s = pik.check({"poses": [{"p": list(p0), "R": R0.tolist(), "for": "push_end"}], "table_z": a.table_z},
                                 arm=arm, q0=pik.Q_HOME, verbose=False, clear=0.0)
            h0 = tip_height(q0s[0])
            p_up = p0 + np.array([0.0, 0.0, max(a.tool_clear, a.look_h) + 0.01 - h0])
            okl, ql = plan_check([("verify_lift", p_up, R0)], q0s[0], relaxed=True)
            okv, _ = plan_check([("verify",) + flange_for_tip((cx, cy), a.look_h, a.look_yaw)], ql[0])
            okd, _ = plan_check([("verify",) + flange_for_tip((cx, cy), a.look_h, a.look_yaw)], q0s[0])
            print(f"pinverify from ({cx:.2f}, {cy:.2f}), tip {h0 * 100:.1f} cm: lift {'OK' if okl else 'FAIL'}, "
                  f"look {'OK' if okv else 'FAIL'} (direct, old: {'OK' if okd else 'FAIL'})")
    if "look" in a.steps:
        c = np.array([float(v) for v in (a.look_xy or "0.50,0.25").split(",")])
        yaw = math.radians(a.look_yaw)
        xy = c - a.look_shift * np.array([math.cos(yaw), math.sin(yaw)])
        pf, Rf = flange_for_tip(xy, a.look_h, a.look_yaw)
        ok, qs = plan_check([("look", pf, Rf)], pik.Q_HOME)
        okr, _ = plan_check([("lift", pf + np.array([0, 0, 0.08]), Rf), ("home", P_HOME, R_HOME)], qs[0], relaxed=True)
        print(f"look plan over ({c[0]:.2f}, {c[1]:.2f}), shift {a.look_shift:.2f}: {'OK' if ok and okr else 'FAIL'}")
    if "push" in a.steps:
        c = np.array([float(v) for v in (a.look_xy or "0.45,0.0").split(",")])
        for yaw_pin in (0.0, 0.7, -1.2):
            pin0 = np.array([c[0], c[1], yaw_pin])
            cy, sy = math.cos(yaw_pin), math.sin(yaw_pin)
            ex, ey = np.array([cy, sy]), np.array([-sy, cy])
            if a.push_dir == "axial":
                dirv, contact = -ex, pin0[:2] + ex * 0.016
            else:
                sgn = -1.0 if a.push_dir == "lateral" else 1.0
                cx_ = float(np.clip(a.contact_x, -0.001, 0.013))
                dirv = sgn * ey
                contact = pin0[:2] + ex * cx_ - dirv * 0.005
            start = contact - dirv * (0.003 + 0.008)
            loc = np.array([[cy, sy], [-sy, cy]]) @ (contact - pin0[:2])          # contact in the pin frame
            on_head = -0.004 + 0.003 <= loc[0] <= 0.016 and abs(loc[1]) <= 0.0051 or (a.push_dir == "axial")
            pf, Rf = flange_for_tip(c, a.look_h, a.look_yaw)
            pa, Ra = flange_for_tip(start, 0.04, a.look_yaw)
            ok, qs = plan_check([("push_look", pf, Rf), ("push_above", pa, Ra)], pik.Q_HOME)
            print(f"push dry run, pin yaw {math.degrees(yaw_pin):+.0f} deg: contact in the pin frame "
                  f"({loc[0] * 1000:+.1f}, {loc[1] * 1000:+.1f}) mm -> {'HEAD' if on_head else 'NOT THE HEAD!'}; "
                  f"joint moves {'OK' if ok else 'FAIL'}")
    if "pinsee" in a.steps:
        import glob
        from tool_tip_calib import load_cams
        ci_files = sorted(glob.glob(os.path.expanduser("~/ci_mpc_runs/real/mpc_free/zedcal_*/handeye/camera_info_camera_1.json")))
        Ks, shape = {}, (530, 848)                              # the tool preset's colour stream
        for k in load_cams(HANDEYE):
            ci = json.load(open(ci_files[-1].replace("camera_1", k)))
            sc = shape[1] / ci["width"]
            Ks[k] = [ci["K"][0] * sc, ci["K"][4] * sc, ci["K"][2] * sc, ci["K"][5] * sc]
        cl, views, _ = pinsee_plan(Ks, shape, a.zed_img or None)
        tg = [(f"see_{i}", o["p"], o["R"]) for i, o in enumerate(views)]
        ok, qs = plan_check(tg, pik.Q_HOME)
        okr, _ = plan_check([("lift", tg[-1][1] + np.array([0, 0, 0.08]), tg[-1][2]), ("home", P_HOME, R_HOME)], qs[-1],
                            relaxed=True)
        print(f"pinsee plan: {len(views)} views, moves {'OK' if ok else 'FAIL'}, retreat {'OK' if okr else 'FAIL'}")
    if "tipcheck" in a.steps and os.path.exists(TOOL):
        est = length_estimates()
        L_min, L_max = min(est.values()), max(est.values())
        t = yaml.safe_load(open(TOOL))
        tp = np.array(t["tip_flange"], float); tp[2] = L_min
        tw = tp.copy(); tw[2] = L_max
        xy = [float(v) for v in a.check_xy.split(",")]
        ph = np.array([xy[0], xy[1], a.table_z + a.check_h]) - R_HOME @ tp
        print("tipcheck estimates " + ", ".join(f"{k} {v * 1000:.1f}" for k, v in est.items())
              + f" mm -> span {(L_max - L_min) * 1000:.1f} mm, worst-case gap {(a.check_h - (L_max - L_min)) * 1000:.1f} mm")
        ok, _ = plan_check([("above", ph + np.array([0, 0, 0.08]), R_HOME), ("hover", ph, R_HOME)], pik.Q_HOME,
                           tip_override=tw, need_override=0.008)
        print(f"tipcheck plan: {'OK' if ok else 'FAIL'}")
    sys.exit(0)

if a.steps in (["zedsolve"], ["gatecheck"], ["pinsee_solve"]):
    pass                                                       # offline: no ROS below
else:
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image, JointState

    rclpy.init()
    node = Node("tool_session_real")
    st = {"q": None, "t": None, "hist": [], "grip_w": None}
    wrist = {k: {"msg": None, "t": None, "info": None, "col": None, "tc": None} for k in ("camera_1", "camera_2")}

    def on_js(m):
        if all(f"fr3_joint{i}" in m.name for i in range(1, 8)):
            st["q"] = np.array([m.position[m.name.index(f"fr3_joint{i}")] for i in range(1, 8)])
            st["t"] = time.monotonic()
            st["hist"].append((st["t"], st["q"]))
            while st["hist"] and st["hist"][0][0] < st["t"] - 1.0:
                st["hist"].pop(0)

    def on_grip(m):
        if "fr3_finger_joint1" in m.name:
            st["grip_w"] = sum(m.position[m.name.index(n)] for n in m.name if "finger_joint" in n)

    node.create_subscription(JointState, "/joint_states", on_js, 50)
    node.create_subscription(JointState, "/franka_gripper/joint_states", on_grip, 10)
    try:                                                      # push step: active Desk TCP, external force, robot mode
        from franka_msgs.msg import FrankaRobotState

        def on_rs(m):
            st["mode"] = m.robot_mode
            pe, oe = m.f_t_ee.pose.position, m.f_t_ee.pose.orientation
            st["f_t_ee"] = (np.array([pe.x, pe.y, pe.z]), np.array([oe.x, oe.y, oe.z, oe.w]))
            w = m.o_f_ext_hat_k.wrench.force
            st["f_ext"] = np.array([w.x, w.y, w.z])
        node.create_subscription(FrankaRobotState, "/franka_robot_state_broadcaster/robot_state", on_rs, 10)
    except ImportError:
        pass
    from ci_mpc_msgs.msg import MpcCommand
    from rclpy.qos import qos_profile_sensor_data as _qs
    PUB_CMD = node.create_publisher(MpcCommand, "/cartesian_impedance_controller/mpc_command", _qs)
    for k, c in wrist.items():
        node.create_subscription(Image, f"/{k}/depth/image_raw", lambda m, c=c: c.update(msg=m, t=time.monotonic()),
                                 qos_profile_sensor_data)
        node.create_subscription(Image, f"/{k}/color/image_raw", lambda m, c=c: c.update(col=m, tc=time.monotonic()),
                                 qos_profile_sensor_data)
        node.create_subscription(CameraInfo, f"/{k}/color/camera_info",
                                 lambda m, c=c: c.update(info=m) if c["info"] is None else None, qos_profile_sensor_data)
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    flags = {"sigint": False}
    signal.signal(signal.SIGINT, lambda *_: flags.__setitem__("sigint", True))


LOG_FILE = os.path.join(a.out, f"tool_session_{'_'.join(a.steps)}_{time.strftime('%H%M%S')}.json")


def wait_enter():
    """input() that Ctrl-C can end (user, tool_1451: the session could not be stopped at the look prompt; my SIGINT
    handler only set a flag and input() kept waiting). Returns the typed line, or None on Ctrl-C (the caller then lifts
    and goes home; a 2nd Ctrl-C during that retreat stops for good)."""
    import select
    while True:
        if flags["sigint"]:
            flags["sigint"] = False
            print("\nCtrl-C: lifting the tool and going home (Ctrl-C again to stop where it is)", flush=True)
            return None
        r, _, _ = select.select([sys.stdin], [], [], 0.2)
        if r:
            return sys.stdin.readline()


def save_log():
    json.dump(log, open(LOG_FILE, "w"), indent=1, default=lambda o: np.asarray(o).tolist())


RETREATING = {"on": False}


def abort(msg):
    print("ABORT: " + msg, flush=True)
    save_log()
    # never leave the arm parked low (tool_1357): one relaxed lift + home, unless this abort came from that retreat
    if not RETREATING["on"] and a.steps not in (["zedsolve"], ["gatecheck"], ["pinsee_solve"]) and not a.dry_run:
        RETREATING["on"] = True                               # set FIRST: tool_1408 looped (tip_height -> safe_tip ->
        try:                                                  # abort -> tip_height ...) with an ungated calibration
            if st.get("q") is not None and os.path.exists(TOOL) and yaml.safe_load(open(TOOL)).get("gates_passed") \
                    and tip_height(st["q"] + Q_OFF) < 0.10:
                flags["sigint"] = False                       # tool_1451: the retreat was cancelled by the same Ctrl-C
                print("ABORT: tool tip below 10 cm: lifting 8 cm and going home first (Ctrl-C again: stop here)", flush=True)
                retreat_home()
        except SystemExit:
            pass
        except Exception as e:                                # noqa: BLE001
            print(f"ABORT: retreat failed ({e}); the arm holds where it is", flush=True)
    try:
        rclpy.try_shutdown()
    except Exception:
        pass
    sys.exit(2)


def sh(cmd, timeout=30):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout + r.stderr).strip()


# ----------------------------------------------------------------- joint moves (joint_calib_real.py's move_to machinery)
TWO_STEP = os.environ.get("LLC_TWO_STEP") == "1"   # hold controller in joint-POSITION mode (session sets it, 2026-11-25)
POSITION = os.environ.get("LLC_POSITION") == "1"   # joint moves through OUR controller (joint_move.py), no move_to_start


def stop_mts():
    if TWO_STEP:          # torque -> position: stop move_to_start, let the robot go idle, then start the hold controller
        sh(["ros2", "control", "set_controller_state", MTS, "inactive"], 15)
        time.sleep(0.6)
        sh(["ros2", "control", "set_controller_state", a.hold, "active"], 15)
        sh(["ros2", "control", "unload_controller", MTS], 15)
        return
    rc, _ = sh(["ros2", "control", "switch_controllers", "--deactivate", MTS, "--activate", a.hold, "--strict"], 15)
    if rc != 0:
        sh(["ros2", "control", "set_controller_state", MTS, "inactive"], 15)
    sh(["ros2", "control", "unload_controller", MTS], 15)


def move_to(q, name):
    if flags["sigint"]:
        abort("stopped by Ctrl-C")
    if st["q"] is not None and np.abs(q - st["q"]).max() < 0.005:
        return
    if POSITION:          # our controller moves the joints itself (no controller switch)
        npz = os.path.join(a.out, "moves", f"{name}.npz")
        os.makedirs(os.path.dirname(npz), exist_ok=True)
        r = subprocess.run([sys.executable, "-u", os.path.join(HERE, "joint_move.py"),
                            "--target=" + ",".join(f"{v:.5f}" for v in q), "--out", npz, "--timeout", "60",
                            "--tol", str(min(a.tol, 0.01))], capture_output=True, text=True, timeout=90)
        line = [ln for ln in (r.stdout + r.stderr).splitlines() if ln.startswith("move")]
        log["moves"].append({"name": name, "target": q.tolist(), "rc": r.returncode, "monitor": line})
        if r.returncode != 0:
            abort(f"{name}: joint move failed (exit {r.returncode}): {' | '.join(line) or (r.stdout + r.stderr)[-300:]}")
        return
    rc, out = sh(["ros2", "control", "set_controller_state", a.hold, "inactive"], 15)
    if rc != 0:
        abort(f"{name}: could not deactivate {a.hold}: {out[-200:]}")
    yml = os.path.join(a.out, "mts.yaml")
    open(yml, "w").write(f"{MTS}:\n  ros__parameters:\n    robot_type: fr3\n"
                         "    k_gains: [600.0, 600.0, 600.0, 600.0, 250.0, 150.0, 50.0]\n"
                         "    d_gains: [30.0, 30.0, 30.0, 30.0, 10.0, 10.0, 5.0]\n"
                         f"    start_joint_configuration: [{', '.join(f'{v:.5f}' for v in q)}]\n")
    npz = os.path.join(a.out, "moves", f"{name}.npz")
    os.makedirs(os.path.dirname(npz), exist_ok=True)
    mon = subprocess.Popen([sys.executable, "-u", os.path.join(HERE, "move_monitor.py"),
                            "--target=" + ",".join(f"{v:.5f}" for v in q), "--out", npz, "--switch-to", a.hold,
                            "--timeout", "60", "--tol", str(a.tol)] + (["--two-step"] if TWO_STEP else []),
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True)
    time.sleep(1.0)
    rc, out = sh(["ros2", "run", "controller_manager", "spawner", MTS, "-c", "/controller_manager", "-t",
                  "franka_example_controllers/MoveToStartExampleController", "--param-file", yml], 30)
    if rc != 0:
        mon.send_signal(signal.SIGINT)
        mon.wait(10)
        stop_mts()
        abort(f"{name}: move_to_start spawner failed: {out[-300:]}")
    try:
        mout, _ = mon.communicate(timeout=90)
    except subprocess.TimeoutExpired:
        mon.kill()
        stop_mts()
        abort(f"{name}: move monitor hung")
    line = [ln for ln in mout.splitlines() if ln.startswith("move")]
    log["moves"].append({"name": name, "target": q.tolist(), "rc": mon.returncode, "monitor": line})
    if mon.returncode != 0:
        stop_mts()
        abort(f"{name}: move failed (monitor exit {mon.returncode}): {' | '.join(line) or mout[-300:]}")
    sh(["ros2", "control", "unload_controller", MTS], 15)
    if any("modes" in ln and ("4" in ln.split("modes")[1] or "5" in ln.split("modes")[1]) for ln in line):
        abort(f"{name}: robot left Move mode during the move: {line}")
    print(f"{name}: {line[-1] if line else 'moved'}", flush=True)


def wait_still(name, timeout=6.0):
    time.sleep(a.settle)
    t_end = time.monotonic() + timeout
    while time.monotonic() < t_end:
        h = [q for t, q in list(st["hist"]) if t > time.monotonic() - 0.5]
        if len(h) > 20 and float(np.ptp(np.array(h), axis=0).max()) <= a.still:
            return True
        time.sleep(0.05)
    print(f"{name}: arm not still after {a.settle + timeout:.0f} s: continuing", flush=True)
    return False


def go(targets, relaxed=False, tip_override=None, need_override=None):
    """Check the whole chain from the measured q, then move through it; yields (name, q_measured) at each pose."""
    # plan in the CALIBRATED frame: model joints = measured + joint offsets; command = model - offsets.
    # tool_1423 tipcheck: the nominal model put the flange 10 mm higher than the calibrated one at the hover pose
    # (309.0 vs 298.8 mm): every low pose was ~1 cm lower than planned (masked by a too-high --table-z).
    q0 = st["q"] + Q_OFF
    ok, qs = plan_check(targets, q0, relaxed, tip_override, need_override)
    if not ok:
        abort(f"plan check failed for {[n for n, _, _ in targets]}")
    for (n, _, _), q in zip(targets, qs):
        move_to(q - Q_OFF, n)
        wait_still(n)
        yield n, st["q"].copy()


# ------------------------------------------------------------------------------------------------------------- steps
def retreat_home():
    """Lift the tool 8 cm straight up from wherever it is, then home (relaxed checks: never lower than now)."""
    T = T_flange(st["q"])                                     # true (calibrated) pose
    up = T[:3, 3] + np.array([0.0, 0.0, 0.08])
    list(go([("lift", up, T[:3, :3]), ("home", P_HOME, R_HOME)], relaxed=True))


def step_grip():
    if a.grip_force > 100:
        abort(f"--grip-force {a.grip_force:.0f} N > 100 N: beyond what this script allows (hand: 70 N continuous)")
    if a.grip_force > 70:
        print(f"grip: WARNING {a.grip_force:.0f} N is above the hand's 70 N continuous rating", flush=True)
    rc, out = sh(["ros2", "action", "send_goal", "/franka_gripper/move", "franka_msgs/action/Move",
                  "{width: 0.08, speed: 0.05}"], 30)
    if rc != 0 or "SUCCEEDED" not in out:
        abort(f"gripper open failed: {out[-200:]}")
    if a.grip_countdown > 0:
        print("\n>>> Insert the screwdriver: handle between the fingers, shaft straight DOWN along the hand, tip free.\n"
              ">>> Hold it in place: the gripper closes at %.0f N in %.0f s (Ctrl-C to stop)." % (a.grip_force, a.grip_countdown),
              flush=True)
        for k_ in range(int(np.ceil(a.grip_countdown)), 0, -1):  # Ctrl-C only sets flags["sigint"] (handler above)
            print(f"    closing in {k_} s", flush=True)
            for _ in range(10):
                if flags["sigint"]:
                    flags["sigint"] = False
                    abort("stopped by Ctrl-C before the grasp")
                time.sleep(0.1)
    else:
        print("\n>>> Insert the screwdriver: handle between the fingers, shaft straight DOWN along the hand, tip free.\n"
              ">>> Hold it in place, then press Enter (the gripper closes at %.0f N)." % a.grip_force, flush=True)
        if wait_enter() is None:
            abort("stopped by Ctrl-C before the grasp")
    rc, out = sh(["ros2", "action", "send_goal", "/franka_gripper/grasp", "franka_msgs/action/Grasp",
                  "{width: 0.02, epsilon: {inner: 0.02, outer: 0.06}, speed: 0.03, force: %.1f}" % a.grip_force], 30)
    time.sleep(0.5)
    w = st["grip_w"]
    log["grip"] = {"action_ok": rc == 0 and "SUCCEEDED" in out, "width": w}
    if rc != 0 or "SUCCEEDED" not in out or w is None or w < 0.003:
        abort(f"grasp failed (width {w}): {out[-200:]}")
    print(f"grip: holding the tool, finger opening {w * 1000:.1f} mm", flush=True)
    print("\n>>> The gripper holds the tool. TAKE YOUR HAND AWAY from the tool and out of the cameras' view,\n"
          ">>> then press Enter (nothing is measured or moved before that; tool_1357: a hand in the images ruined the\n"
          ">>> calibration).", flush=True)
    if wait_enter() is None:
        abort("stopped by Ctrl-C after the grasp")
    time.sleep(1.0)                                            # let the arm / tool settle after the hand left



def dump_yaml(t, path):
    """yaml.safe_dump that survives numpy scalars / arrays and never leaves a truncated file (tool_1555, 2026-11-23:
    tipcheck wrote np.float64 -> RepresenterError after open(path, "w") had emptied tool_tip.yaml -> zedsolve crashed)."""
    def plain(v):
        if isinstance(v, dict):
            return {k: plain(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [plain(x) for x in v]
        if isinstance(v, np.ndarray):
            return plain(v.tolist())
        if isinstance(v, np.generic):
            return v.item()
        return v
    txt = yaml.safe_dump(plain(t), sort_keys=False)       # fails BEFORE touching the file
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(txt)
    os.replace(tmp, path)

def step_tipcal():
    if np.abs(st["q"] - pik.Q_HOME).max() > 0.05:
        list(go([("home", P_HOME, R_HOME)]))
    d = os.path.join(a.out, "tipcal")
    r = subprocess.run([sys.executable, "-u", os.path.join(HERE, "tool_tip_calib.py"), "--live", "--frames", "30",
                        "--out", d], capture_output=True, text=True, timeout=120)
    print(r.stdout[-2500:] + r.stderr[-800:], flush=True)
    log["tipcal"] = {"rc": r.returncode, "out": r.stdout[-2500:]}
    npz = os.path.join(d, "tool_frames.npz")
    if not os.path.exists(npz):
        abort("tool_tip_calib captured nothing")
    # depth fit = coarse only (tool_1336: smeared 6-11 mm sideways); the axis / lateral offset come from COLOUR
    if os.path.exists(a.sam_python):
        cmd = [a.sam_python, "-u", os.path.join(HERE, "tool_tip_sam.py"), "--npz", npz]
    else:
        print(f"tipcal: no SAM python at {a.sam_python}: colour edge fallback (tool_tip_color.py)", flush=True)
        cmd = [sys.executable, "-u", os.path.join(HERE, "tool_tip_color.py"), "--npz", npz]
    r2 = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    print(r2.stdout[-2500:] + r2.stderr[-1500:], flush=True)
    log["tipcal"]["colour"] = {"cmd": cmd[1:3], "rc": r2.returncode, "out": r2.stdout[-2500:]}
    if r2.returncode != 0 or not os.path.exists(os.path.join(d, "tool_tip.yaml")):
        abort("colour tool fit failed (see the overlays in tipcal/)")
    gate_tipcal(d, npz)


def depth_dense_end(npz):
    """Flange z where the tool's depth points end (contiguous run near the flange z axis; robust to stray points)."""
    from tool_tip_calib import backproject, load_cams, run_end
    Z = np.load(npz)
    cams = load_cams(HANDEYE)
    zs = []
    for k in ("camera_1", "camera_2"):
        if f"{k}_depth" not in Z:
            continue
        for dimg in Z[f"{k}_depth"][:10]:
            P = backproject(dimg.astype(float) / 1000.0, Z[f"{k}_K"], cams[k], 2)
            m = (np.hypot(P[:, 0], P[:, 1]) < 0.02) & (P[:, 2] > FINGER_END) & (P[:, 2] < 0.45)
            zs.append(P[m, 2])
    z = np.concatenate(zs) if zs else np.zeros(0)
    return run_end(z, win=0.002, gap=0.004) if len(z) > 200 else float("nan")


def gate_tipcal(d, npz):
    """Hard quality gates on the colour tool fit; any failure aborts (no later step moves the arm)."""
    t = yaml.safe_load(open(os.path.join(d, "tool_tip.yaml")))
    why = []
    sam = t.get("sam", {})
    for k in ("camera_1", "camera_2"):
        cov = (sam.get(k) or {}).get("cover")
        if cov is None or cov < 0.6:
            why.append(f"{k}: SAM mask covers {cov} of the axis prompts (< 0.6: hand / wrong object?)")
    gap = t.get("sam_ray_gap")
    if gap is None or gap > 0.003:
        why.append(f"two-ray gap {gap} m > 3 mm (the cameras do not see the same tip)")
    r_mask = t.get("radius_mask", t.get("radius"))
    if r_mask is None or r_mask > 0.008:
        why.append(f"mask radius {r_mask} m > 8 mm (handle / hand in the mask)")
    z_d = depth_dense_end(npz)
    z_t = t["tip_flange"][2]
    # INDEPENDENT estimates must agree (no hard-coded tool length: the tool changes)
    if not (z_d == z_d) or abs(z_t - z_d) > 0.015:
        why.append(f"SAM tip z {z_t * 1000:.0f} mm vs wrist depth end {z_d * 1000:.0f} mm (> 15 mm apart)")
    if a.tip_len > 0 and abs(z_t - a.tip_len) > 0.03:
        why.append(f"SAM tip z {z_t * 1000:.0f} mm vs your --tip-len {a.tip_len * 1000:.0f} mm (> 30 mm apart)")
    log["tipcal"]["gates"] = why
    t["gates_passed"] = not why
    t["sam_tip_z"] = round(z_t, 6)
    t["depth_end_flange_z"] = round(z_d, 6) if z_d == z_d else None
    t["ruler_tip_z"] = a.tip_len if a.tip_len > 0 else None
    dump_yaml(t, os.path.join(d, "tool_tip.yaml"))
    if why:
        abort("tool calibration REJECTED (no moves follow):\n  - " + "\n  - ".join(why)
              + "\n  overlays: tipcal/sam_camera_1.png, sam_camera_2.png")
    print(f"tipcal: gates passed (tip z {z_t * 1000:.1f} mm, depth end {z_d * 1000:.1f} mm, ray gap {gap * 1000:.2f} mm)",
          flush=True)


def step_zedtip():
    if not os.path.exists(TOOL):
        abort(f"zedtip needs the wrist calibration first ({TOOL}): run tipcal")
    tg = zedtip_targets()
    for n, q in go(tg):
        t0 = time.time()
        time.sleep(a.zed_dwell)
        log["zedtip"].append({"name": n, "q": q.tolist(), "T_base_flange": T_flange(q).tolist(), "t0": t0,
                              "t1": time.time()})
        save_log()
    retreat_home()
    print(f"zedtip: {len(log['zedtip'])} poses logged; pairs + solve after the ZED stops (zedsolve)", flush=True)


def step_tipcheck():
    """Ground truth for the tool length (user idea after tool_1412: ZED 282.3 vs SAM / depth 288.2 mm). Placed with the
    SHORTEST estimate L_min at --check-h -> the real tip is at check_h + L_min - L_true. Clearance assumes the LONGEST
    estimate: tip >= 8 mm above the table along the whole move (approach from 8 cm straight above)."""
    est = length_estimates()
    if len(est) < 2:
        abort(f"tipcheck needs >= 2 length estimates, have {est} (run zedtip + zedsolve, or give --tip-len)")
    L_min, L_max = min(est.values()), max(est.values())
    print("tipcheck: length estimates " + ", ".join(f"{k} {v * 1000:.1f} mm" for k, v in est.items()), flush=True)
    if L_max - L_min > 0.012 or a.check_h - (L_max - L_min) < 0.008:
        abort(f"tipcheck: estimates span {(L_max - L_min) * 1000:.1f} mm: with --check-h {a.check_h * 1000:.0f} mm the "
              f"tip could be < 8 mm above the table (raise --check-h or fix the calibration)")
    t = yaml.safe_load(open(TOOL))
    tip_place = np.array(t["tip_flange"], float)
    tip_place[2] = L_min
    tip_worst = tip_place.copy()
    tip_worst[2] = L_max
    xy = [float(v) for v in a.check_xy.split(",")]
    p_tip = np.array([xy[0], xy[1], a.table_z + a.check_h])
    p_hover = p_tip - R_HOME @ tip_place
    targets = [("tipcheck_above", p_hover + np.array([0, 0, 0.08]), R_HOME), ("tipcheck_hover", p_hover, R_HOME)]
    tz_meas = None
    for n, q in go(targets, tip_override=tip_worst, need_override=0.008):
        if n == "tipcheck_above":                             # table height from wrist depth (20 frames, median bin)
            P, _ = wrist_cloud(n_frames=20)
            tz_meas = table_height(P, a.table_z)
            print(f"tipcheck: table z from the wrist cameras {tz_meas * 1000:.1f} mm (--table-z {a.table_z * 1000:.1f})",
                  flush=True)
    print(f"\n>>> The tip hovers at x {xy[0]:.2f}, y {xy[1]:.2f}. Planned gap {a.check_h * 1000:.0f} mm with the SHORTEST "
          f"estimate ({L_min * 1000:.1f} mm),\n>>> {(a.check_h - (L_max - L_min)) * 1000:.0f} mm if the longest "
          f"({L_max * 1000:.1f} mm) is right.\n>>> Measure the gap between the tool tip and the table (ruler / calipers, "
          f"tip's lowest point), type it in mm and press Enter (empty = skip).", flush=True)
    ans = wait_enter()
    ans = "" if ans is None else ans.strip().lower().replace(",", ".").replace("mm", "").strip()  # "17mm", "17,5"
    if ans:
        try:
            gap = float(ans) / 1000.0
        except ValueError:
            gap = None
            print(f"tipcheck: '{ans}' is not a number: skipped", flush=True)
        if gap is not None:
            # length in the CALIBRATED frame from the MEASURED pose and the MEASURED table (tool_1423: the planned
            # pose / assumed table were 10 / 7 mm off; L = L_min + h - gap gave 282 instead of ~279 mm)
            T = T_flange(st["q"])
            tz = tz_meas if tz_meas is not None else a.table_z
            b_ = T[2, 3] + T[2, 0] * tip_place[0] + T[2, 1] * tip_place[1]
            L_true = (tz + gap - b_) / T[2, 2]
            print(f"tipcheck: measured tool length {L_true * 1000:.1f} mm (gap {gap * 1000:.1f} mm). Error of each "
                  f"estimate: " + ", ".join(f"{k} {(v - L_true) * 1000:+.1f} mm" for k, v in est.items()), flush=True)
            t["tipcheck_tip_z"] = round(L_true, 6)
            t["tipcheck_gap_mm"] = round(gap * 1000, 2)
            t["tipcheck_table_z"] = round(tz, 5)
            t["tipcheck_estimates"] = {k: round(v, 6) for k, v in est.items()}
            dump_yaml(t, TOOL)
            log["tipcheck"] = {"gap": gap, "L_true": L_true, "estimates": est}
    retreat_home()


def step_zedcheck():
    """Slip check: the first zedtip site again (same pose), logged as check_*; zedsolve compares the tip lengths."""
    if not os.path.exists(TOOL):
        abort(f"zedcheck needs {TOOL}")
    tg = [(("check_" + n), pp, RR) for n, pp, RR in zedtip_targets()[:2]]
    for n, q in go(tg):
        t0 = time.time()
        time.sleep(a.zed_dwell)
        log["zedtip"].append({"name": n, "q": q.tolist(), "T_base_flange": T_flange(q).tolist(), "t0": t0,
                              "t1": time.time()})
        save_log()
    retreat_home()
    print("zedcheck: 1 pair logged", flush=True)


def step_zedsolve():
    import cv2
    if a.steps != ["zedsolve"]:
        save_log()
    logs = [json.load(open(os.path.join(a.out, f))) for f in sorted(os.listdir(a.out))
            if f.startswith("tool_session_") and f.endswith(".json")]
    logs = [g for g in logs if g.get("zedtip")]
    if not logs:
        sys.exit("zedsolve: no tool_session_*.json with zedtip poses in --out")
    lg = {"zedtip": [e for g in logs for e in g["zedtip"]]}
    fj = os.path.join(a.out, "zed", "frames.json")
    if os.path.exists(fj):
        fr = json.load(open(fj))
    else:                                                     # mid-session (capture still running): file times
        zd = os.path.join(a.out, "zed")
        fr = {"calib": json.load(open(os.path.join(zd, "zed_calib.json"))),
              "frames": [{"img": f, "wall": os.path.getmtime(os.path.join(zd, f))}
                         for f in sorted(os.listdir(zd)) if f.startswith("zed_") and f.endswith(".png")]}
        print(f"zedsolve: mid-session, {len(fr['frames'])} ZED frames timed by their file times", flush=True)
    frames = fr["frames"]
    pairs, d = [], os.path.join(a.out, "zedtip")
    os.makedirs(d, exist_ok=True)
    by = {e["name"]: e for e in lg["zedtip"]}

    def pick(e):
        c = [f for f in frames if e["t0"] + 0.3 <= f["wall"] <= e["t1"]]
        return c[-1] if c else None
    for n, e in by.items():
        if not n.endswith("_A") or n[:-2] + "_B" not in by:
            continue
        fa, fb = pick(e), pick(by[n[:-2] + "_B"])
        if fa is None or fb is None:
            print(f"{n}: no ZED frame inside the dwell window", flush=True)
            continue
        pairs.append({"img_tool": os.path.join("..", "zed", fa["img"]), "img_bg": os.path.join("..", "zed", fb["img"]),
                      "T_base_flange": e["T_base_flange"], "name": n[:-2]})
    main = [q for q in pairs if not q["name"].startswith("check_")]
    check = [q for q in pairs if q["name"].startswith("check_")]
    json.dump(main, open(os.path.join(d, "pairs.json"), "w"), indent=1)
    json.dump(fr["calib"], open(os.path.join(d, "zed_calib.json"), "w"), indent=1)
    print(f"zedsolve: {len(main)} pairs (+ {len(check)} slip-check) -> {d}", flush=True)
    before = yaml.safe_load(open(TOOL))
    r = subprocess.run([sys.executable, "-u", os.path.join(HERE, "tool_tip_zed.py"), "--pairs", d, "--tool", TOOL,
                        "--ref-len", str(safe_tip()[2] - a.len_margin)], capture_output=True, text=True, timeout=300)
    print(r.stdout[-3000:] + r.stderr[-1000:], flush=True)
    if check:                                                 # same solve on a COPY of the yaml: compare tip lengths
        dc = os.path.join(a.out, "zedcheck")
        os.makedirs(dc, exist_ok=True)
        json.dump(check, open(os.path.join(dc, "pairs.json"), "w"), indent=1)
        json.dump(fr["calib"], open(os.path.join(dc, "zed_calib.json"), "w"), indent=1)
        dump_yaml(before, os.path.join(dc, "tool_tip.yaml"))
        rc = subprocess.run([sys.executable, "-u", os.path.join(HERE, "tool_tip_zed.py"), "--pairs", dc, "--tool",
                             os.path.join(dc, "tool_tip.yaml"), "--ref-len", str(safe_tip()[2] - a.len_margin)],
                            capture_output=True, text=True, timeout=300)
        print(rc.stdout[-800:], flush=True)
        try:
            t_main = np.array(yaml.safe_load(open(TOOL))["tip_flange"])
            t_chk = np.array(yaml.safe_load(open(os.path.join(dc, "tool_tip.yaml")))["tip_flange"])
            ax = np.array(yaml.safe_load(open(TOOL))["axis_flange"])
            dz = float((t_chk - t_main) @ ax) * 1e3
            print(f"SLIP CHECK: tip at the end of the session {dz:+.2f} mm along the axis vs zedtip "
                  f"({'OK' if abs(dz) < 2.0 else 'THE TOOL MOVED IN THE GRIPPER'}; threshold 2 mm)", flush=True)
        except Exception as e:                                # noqa: BLE001
            print(f"SLIP CHECK: could not compare ({e})", flush=True)


def wrist_cloud(n_frames=5):
    """Fresh depth frames from both wrist cameras -> base-frame points (flange FK with joint offsets x hand-eye)."""
    from tool_tip_calib import backproject, load_cams
    he = load_cams(HANDEYE)
    T_bf = T_flange(st["q"])
    pts, t_req = [], time.monotonic()
    for k, c in wrist.items():
        got = 0
        t_end = time.monotonic() + 6.0
        last = None
        while got < n_frames and time.monotonic() < t_end:
            m = c["msg"]
            if m is not None and c["t"] > t_req and m is not last and c["info"] is not None:
                last = m
                z = np.frombuffer(bytes(m.data), np.uint16).reshape(m.height, m.width).astype(np.float64) / 1000.0
                K = c["info"].k
                pts.append(backproject(z, (K[0], K[4], K[2], K[5]), T_bf @ he[k], 2))
                got += 1
            time.sleep(0.03)
        if got == 0:
            print(f"pinscan: no depth from {k}", flush=True)
    return (np.concatenate(pts) if pts else np.zeros((0, 3))), T_bf


def table_height(P, z_nom):
    """Table z from the wrist cloud: the densest 1 mm height bin within +-15 mm of the nominal table."""
    z = P[np.abs(P[:, 2] - z_nom) < 0.015, 2]
    if len(z) < 500:
        return z_nom
    h, e = np.histogram(z, bins=np.arange(z_nom - 0.015, z_nom + 0.015, 0.001))
    i = int(np.argmax(h))
    return float(np.median(z[(z >= e[i] - 0.001) & (z < e[i + 1] + 0.001)]))


def wrist_color(k, n=5):
    """Median of n fresh colour frames of wrist camera k as BGR (pin_detect_zed's input), or None."""
    c, t_req, got, last = wrist[k], time.monotonic(), [], None
    t_end = time.monotonic() + 5.0
    while len(got) < n and time.monotonic() < t_end:
        m = c["col"]
        if m is not None and c["tc"] > t_req and m is not last:
            last = m
            im = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :m.width * 3].reshape(m.height, m.width, 3)
            got.append(im[:, :, ::-1] if m.encoding == "rgb8" else im)
        time.sleep(0.03)
    return np.median(np.stack(got), 0).astype(np.uint8) if got else None


def raw_wrist(n_depth=30, n_col=5):
    """Fresh raw frames per wrist camera: depth (uint16 mm) and colour (BGR) + K, for offline analysis."""
    out = {}
    for k, c in wrist.items():
        deps, cols, t_req = [], [], time.monotonic()
        last_d = last_c = None
        t_end = time.monotonic() + 8.0
        while (len(deps) < n_depth or len(cols) < n_col) and time.monotonic() < t_end:
            m = c["msg"]
            if m is not None and c["t"] > t_req and m is not last_d and len(deps) < n_depth:
                last_d = m
                deps.append(np.frombuffer(bytes(m.data), np.uint16).reshape(m.height, m.width).copy())
            mc = c["col"]
            if mc is not None and c["tc"] > t_req and mc is not last_c and len(cols) < n_col:
                last_c = mc
                im = np.frombuffer(bytes(mc.data), np.uint8).reshape(mc.height, mc.step)[:, :mc.width * 3]
                im = im.reshape(mc.height, mc.width, 3)
                cols.append(im[:, :, ::-1].copy() if mc.encoding == "rgb8" else im.copy())
            time.sleep(0.02)
        ci = c["info"]
        out[k] = dict(depth=np.array(deps, np.uint16), color=np.array(cols, np.uint8),
                      K=np.array([ci.k[0], ci.k[4], ci.k[2], ci.k[5]]) if ci is not None else np.zeros(4))
        print(f"look: {k}: {len(deps)} depth + {len(cols)} colour frames", flush=True)
    if all(len(v["depth"]) == 0 for v in out.values()):
        abort("no wrist camera frames: the Gemini drivers are not streaming (another camera driver still running? "
              "check `ps -eo pid,cmd | grep component_container`) - lifting and going home")
    return out


def zed_cluster():
    """Pin cluster centre from the newest ZED frame (pin_detect_zed), or None."""
    import cv2
    import pin_detect_zed as PD
    zdir = os.path.join(a.out, "zed")
    imgs = sorted(f for f in os.listdir(zdir) if f.startswith("zed_") and f.endswith(".png")) if os.path.isdir(zdir) else []
    if not imgs:
        return None, []
    img = cv2.imread(os.path.join(zdir, imgs[-1]))
    cam = PD.Cam(os.path.join(zdir, "zed_calib.json"))
    x0, x1, y0, y1 = [float(v) for v in a.pin_region.split(",")]
    roi = PD.roi_from_region(cam, (x0, x1, y0, y1), a.table_z, img.shape[:2])
    poses, _, _ = PD.detect(img, cam, a.table_z, roi, verbose=False)
    poses = [p for p in poses if x0 <= p[0] <= x1 and y0 <= p[1] <= y1]
    return (np.mean([p[:2] for p in poses], 0) if poses else None), poses


# ------------------------------------------------------------------------------------------------- scripted push
GAINS_K = [2500.0, 2500.0, 2500.0, 130.0, 130.0, 45.0]           # controller_configs/push_gains_Dhalf.yaml (real-tested)
GAINS_D = [168.5, 107.0, 115.5, 3.2, 5.6, 3.4]


def quat_to_R(qv):
    x, y, z, w = qv
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R_to_quat(R):
    tr = np.trace(R)
    if tr > 0:
        S = math.sqrt(tr + 1.0) * 2
        return np.array([(R[2, 1] - R[1, 2]) / S, (R[0, 2] - R[2, 0]) / S, (R[1, 0] - R[0, 1]) / S, 0.25 * S])
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    S = math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
    q = np.zeros(4)
    q[i] = 0.25 * S
    q[j] = (R[j, i] + R[i, j]) / S
    q[k] = (R[k, i] + R[i, k]) / S
    q[3] = (R[k, j] - R[j, k]) / S
    return q


def best_tip():
    """Tip for PUSHING (not the conservative safe_tip): ruler tipcheck > ZED; abort without one of them."""
    t = yaml.safe_load(open(TOOL))
    tip = np.array(t["tip_flange"], float)
    ax = np.array(t["axis_flange"], float)
    if t.get("tipcheck_tip_z"):
        return tip + ax * ((float(t["tipcheck_tip_z"]) - tip[2]) / ax[2]), "ruler"
    if t.get("zed_axial"):
        return tip, "ZED"
    abort("push needs a ruler (tipcheck) or ZED tool length (SAM / depth read 6-8 mm long: the tip would miss the pin)")


class PushAbort(Exception):
    pass


def stream(path, T, kz, integral, tip_f, table_z, log_rows, label):
    """Stream EE set-points at 200 Hz so the TRUE tool tip follows path(u in 0..1) (base frame) over T s; the hand keeps
    the orientation it had when the stream started. Guards: robot mode, force, tracking, tip above the table."""
    if "f_t_ee" not in st:
        raise PushAbort("no franka robot_state (F_T_EE): cannot stream")
    T_fe = np.eye(4)
    T_fe[:3, :3], T_fe[:3, 3] = quat_to_R(st["f_t_ee"][1]), st["f_t_ee"][0]
    R_hand = T_flange(st["q"])[:3, :3]
    K = list(GAINS_K)
    D = list(GAINS_D)
    K[2] = kz
    D[2] = GAINS_D[2] * math.sqrt(kz / GAINS_K[2])
    t0, f_hi = time.monotonic(), None
    while True:
        if flags["sigint"]:
            raise PushAbort("Ctrl-C")
        tn = time.monotonic() - t0
        u = min(1.0, tn / T)
        h = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5                 # min-jerk
        p_tip = path(h)
        q = st["q"].copy()
        Tt, Tn = T_flange(q) @ T_fe, T_flange(q, offsets=False) @ T_fe   # true / controller-model EE at q
        # desired TRUE EE pose: flange such that R_hand @ tip_f + p_flange = p_tip, then the Desk TCP
        T_fd = np.eye(4)
        T_fd[:3, :3], T_fd[:3, 3] = R_hand, p_tip - R_hand @ tip_f
        T_ed = T_fd @ T_fe
        dp, dR = Tn[:3, 3] - Tt[:3, 3], Tn[:3, :3] @ Tt[:3, :3].T
        p_cmd, R_cmd = T_ed[:3, 3] + dp, dR @ T_ed[:3, :3]
        m = MpcCommand()
        m.header.stamp = node.get_clock().now().to_msg()
        m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(c) for c in p_cmd)
        qx, qy, qz, qw = R_to_quat(R_cmd)
        m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = qx, qy, qz, qw
        m.stiffness, m.damping, m.integral_enabled = K, D, bool(integral)
        PUB_CMD.publish(m)
        # guards on the MEASURED true tip
        Tf = T_flange(q)
        tip_meas = Tf[:3, :3] @ tip_f + Tf[:3, 3]
        f = float(np.linalg.norm(st.get("f_ext", np.zeros(3))))
        err = float(np.linalg.norm(tip_meas - p_tip))
        log_rows.append([tn, *p_tip, *tip_meas, *st.get("f_ext", np.zeros(3)), st.get("mode", -1)])
        if st.get("mode") not in (None, 2):                    # 2 = Move (franka_msgs RobotMode)
            raise PushAbort(f"{label}: robot left Move mode (mode {st.get('mode')}: reflex?)")
        if f > a.max_force:
            f_hi = tn if f_hi is None else f_hi
            if tn - f_hi > 0.1:
                raise PushAbort(f"{label}: external force {f:.1f} N > {a.max_force} N for 0.1 s")
        else:
            f_hi = None
        if err > a.max_track and tn > 0.3:
            raise PushAbort(f"{label}: tip {err * 1000:.1f} mm from its set-point (> {a.max_track * 1000:.0f})")
        if tip_meas[2] < table_z + 0.001:
            raise PushAbort(f"{label}: tip {1000 * (tip_meas[2] - table_z):.1f} mm above the table (< 1 mm)")
        if u >= 1.0 and tn > T + 0.4:
            return tip_meas
        time.sleep(0.005)


def detect_pin_wrist(prior_xy, d, tag):
    """Wrist-colour pin poses at the current pose (both cameras, tool + fingers masked), table z from wrist depth.
    Returns (pin nearest to prior_xy (x, y, yaw) or None, all poses, table z)."""
    import cv2
    import pin_detect_zed as PD
    from tool_tip_calib import load_cams
    from ci_mpc_perception import pin_fit as PF
    he = load_cams(HANDEYE)
    tip_f, ax_f, rad = tool_tip()
    P, T_bf = wrist_cloud(n_frames=20)
    tz = table_height(PF.mask_tool(P, T_bf, tip_f, ax_f, rad), a.table_z)
    per = []
    for k in ("camera_1", "camera_2"):
        im, ci = wrist_color(k), wrist[k]["info"]
        if im is None or ci is None:
            continue
        wc = PD.Cam.from_KT((ci.k[0], ci.k[4], ci.k[2], ci.k[5]), T_bf @ he[k])
        ign = PD.robot_ignore_mask(wc, im.shape[:2], T_bf, tip_f, ax_f, rad)
        roi = PD.roi_from_region(wc, (prior_xy[0] - 0.08, prior_xy[0] + 0.08, prior_xy[1] - 0.08, prior_xy[1] + 0.08), tz,
                                 im.shape[:2])
        try:
            det, _, _ = PD.detect(im, wc, tz, roi, ignore=ign, verbose=False)
        except Exception as e:                                # noqa: BLE001
            print(f"  {tag} {k}: detection failed ({e})", flush=True)
            continue
        PD.overlay(im, wc, det, tz, roi, os.path.join(d, f"{tag}_{k}.png"))
        per += [(k, np.array(p_)) for p_ in det]
    if not per:
        return None, [], tz
    near = [(k, p_) for k, p_ in per if np.linalg.norm(p_[:2] - prior_xy) < 0.03]
    if not near:
        return None, per, tz
    ref = min(near, key=lambda kp: np.linalg.norm(kp[1][:2] - prior_xy))[1]
    same = [p_ for _, p_ in near if np.linalg.norm(p_[:2] - ref[:2]) < 0.008]
    xy = np.mean([p_[:2] for p_ in same], 0)
    yaws = [p_[2] for p_ in same]
    yaw = math.atan2(np.mean(np.sin(yaws)), np.mean(np.cos(yaws)))
    return np.array([xy[0], xy[1], yaw]), per, tz


def step_push():
    tip_best, src = best_tip()
    d = os.path.join(a.out, "push")
    os.makedirs(d, exist_ok=True)
    if a.look_xy:
        c = np.array([float(v) for v in a.look_xy.split(",")])
    else:
        c, poses = zed_cluster()
        if c is None:
            abort("push: the ZED found no pin: give --look-xy x,y")
    # 1. measure the pin from the look pose
    pf, Rf = flange_for_tip(c, a.look_h, a.look_yaw)
    for n, q in go([("push_look", pf, Rf)]):
        pin0, allp, tz = detect_pin_wrist(c, d, "before")
    if pin0 is None:
        retreat_home()
        abort(f"push: no pin found by the wrist cameras within 3 cm of ({c[0]:.3f}, {c[1]:.3f})")
    # the contact point depends on WHICH end is the head: both cameras must see the pin and agree on its head direction
    # (a head/shank swap would put the tool on the threaded shank, which the user ruled out)
    mine = [(k, p_) for k, p_ in allp if np.linalg.norm(p_[:2] - pin0[:2]) < 0.008]
    cams_seen = {k for k, _ in mine}
    dyaw = [abs((p_[2] - pin0[2] + math.pi) % (2 * math.pi) - math.pi) for _, p_ in mine]
    if len(cams_seen) < 2 or max(dyaw) > math.radians(30):
        retreat_home()
        abort(f"push: pin seen by {sorted(cams_seen)}, head-direction spread {math.degrees(max(dyaw)):.0f} deg: need both "
              f"cameras agreeing within 30 deg (else the tool could hit the shank)")
    others = [p_ for _, p_ in allp if np.linalg.norm(p_[:2] - pin0[:2]) > 0.012]
    if any(np.linalg.norm(p_[:2] - pin0[:2]) < 0.04 for p_ in others):
        retreat_home()
        abort("push: another pin within 4 cm: the scripted push is for ONE isolated pin")
    print(f"push: pin at ({pin0[0]:.4f}, {pin0[1]:.4f}), yaw {math.degrees(pin0[2]):.1f} deg; table z {tz * 1000:.1f} mm; "
          f"tool length {tip_best[2] * 1000:.1f} mm ({src})", flush=True)
    # 2. geometry: contact on the SQUARE HEAD only
    cy, sy = math.cos(pin0[2]), math.sin(pin0[2])
    ex, ey = np.array([cy, sy]), np.array([-sy, cy])           # pin body x (towards the head), body y
    r_tool = tool_tip()[2]
    if a.push_dir == "axial":
        dirv = -ex                                             # onto the head END face (x = +16 mm), towards the shank
        contact = pin0[:2] + ex * 0.016
    else:
        sgn = -1.0 if a.push_dir == "lateral" else 1.0         # lateral: tool on the +y side pushing towards -y
        cx_ = float(np.clip(a.contact_x, -0.001, 0.013))
        dirv = sgn * ey
        contact = pin0[:2] + ex * cx_ - dirv * 0.005           # the flat head side face (head half width 5 mm)
    start = contact - dirv * (r_tool + 0.008)                  # 8 mm free run-up before touching
    end = contact - dirv * r_tool + dirv * a.push_dist
    h = tz + a.push_h
    print(f"push: {a.push_dir} {a.push_dist * 1000:.0f} mm; start ({start[0]:.4f}, {start[1]:.4f}), contact "
          f"({contact[0]:.4f}, {contact[1]:.4f}), end ({end[0]:.4f}, {end[1]:.4f}), tip {a.push_h * 1000:.0f} mm above "
          f"the table", flush=True)
    # 3. approach (joint move, conservative length) above the start, then stream down, push, lift
    pa, Ra = flange_for_tip(start, 0.04, a.look_yaw)
    rows = []
    try:
        for n, q in go([("push_above", pa, Ra)]):
            pass
        p0 = (lambda T_: T_[:3, :3] @ tip_best + T_[:3, 3])(T_flange(st["q"]))
        top = np.array([start[0], start[1], h + 0.03])
        stream(lambda u: p0 + (top - p0) * u, max(1.5, np.linalg.norm(top - p0) / 0.02), 2500.0, True, tip_best, tz,
               rows, "align")
        low = np.array([start[0], start[1], h])
        stream(lambda u: top + (low - top) * u, 0.03 / 0.005, a.push_kz, False, tip_best, tz, rows, "descent")
        endp = np.array([end[0], end[1], h])
        L = float(np.linalg.norm(endp - low))
        stream(lambda u: low + (endp - low) * u, L / a.push_speed, a.push_kz, False, tip_best, tz, rows, "push")
        up = endp + np.array([0, 0, 0.04])
        stream(lambda u: endp + (up - endp) * u, 0.04 / 0.02, a.push_kz, False, tip_best, tz, rows, "lift")
        outcome = "done"
    except PushAbort as e:
        outcome = f"ABORT {e}"
        print(f"push: {outcome} -> lifting", flush=True)
        flags["sigint"] = False
        try:
            here = (lambda T_: T_[:3, :3] @ tip_best + T_[:3, 3])(T_flange(st["q"]))
            if st.get("mode") in (None, 2):
                stream(lambda u: here + np.array([0, 0, 0.04]) * u, 2.0, 2500.0, False, tip_best, tz - 0.05, rows, "abort_lift")
        except PushAbort as e2:
            print(f"push: abort lift stopped ({e2})", flush=True)
    R_ = np.array(rows)
    np.savez_compressed(os.path.join(d, "push_stream.npz"), rows=R_, pin0=pin0, start=start, end=end, contact=contact,
                        table_z=tz, tip=tip_best, cols="t, tip_cmd xyz, tip_meas xyz, f_ext xyz, mode")
    if len(R_):
        print(f"push: max |f_ext| {np.abs(np.linalg.norm(R_[:, 7:10], axis=1)).max():.1f} N, min tip height "
              f"{(R_[:, 6].min() - tz) * 1000:.1f} mm, max tracking error "
              f"{np.linalg.norm(R_[:, 4:7] - R_[:, 1:4], axis=1).max() * 1000:.1f} mm", flush=True)
    # 4. re-measure (only if the arm can still move)
    if outcome == "done" or st.get("mode") in (None, 2):
        exp = pin0[:2] + dirv * a.push_dist
        pf2, Rf2 = flange_for_tip(exp, a.look_h, a.look_yaw)
        for n, q in go([("push_look_after", pf2, Rf2)], relaxed=True):
            pin1, _, _ = detect_pin_wrist(exp, d, "after")
        if pin1 is not None:
            mv = pin1[:2] - pin0[:2]
            print(f"push RESULT ({outcome}): pin moved {np.linalg.norm(mv) * 1000:.1f} mm (along the push "
                  f"{mv @ dirv * 1000:+.1f}, across {(mv @ np.array([-dirv[1], dirv[0]])) * 1000:+.1f}), turned "
                  f"{math.degrees((pin1[2] - pin0[2] + math.pi) % (2 * math.pi) - math.pi):+.1f} deg; wanted "
                  f"{a.push_dist * 1000:.0f} mm along", flush=True)
        else:
            print(f"push RESULT ({outcome}): pin not found after the push near ({exp[0]:.3f}, {exp[1]:.3f})", flush=True)
        log["push"] = dict(outcome=outcome, pin0=pin0.tolist(), pin1=None if pin1 is None else pin1.tolist())
        retreat_home()
    else:
        log["push"] = dict(outcome=outcome, pin0=pin0.tolist())
        abort(f"push: {outcome}; the robot is not in Move mode: recover it (error recovery) before anything else")


VERIFY_RC = [0]


def step_pinverify():
    """Quick check after a contact stop (2026-11-23, user on pinpush_1658 push 6: the track was right, the full rescan
    cost ~80 s). pin_update.py --out pins_after.json lists the touching pins + the contact point ("verify"); one look
    pose over that point (tip --look-h up), 3 colour frames per wrist camera, and the tracker's single-pin fit
    (pin_detect_zed.refine) warm-started at each listed pin's TRACKED pose (other pins masked), median per camera.
    Verified when every listed pin fits in BOTH cameras, they agree within --verify-agree, and the fit is within the
    sanity bounds --verify-tol / --verify-yaw of the track -> <out>/verify/pins.json (the 2-camera mean pose, sigma =
    the clean-track prior) and exit 0; else exit 3 (the loop then does the full scan).
    The arm stays at the look pose (the next push starts from there)."""
    import cv2
    import pin_detect_zed as PD
    from tool_tip_calib import load_cams
    pj = json.load(open(a.verify_pins))
    ver = pj.get("verify") or {}
    idx = [int(i) for i in ver.get("pins", [])]
    if not idx:
        print("pinverify: nothing to verify", flush=True)
        VERIFY_RC[0] = 3
        return
    poses = [np.asarray(p["pose"], float) for p in pj["pins"]]
    c = np.asarray(ver.get("xy") or np.mean([poses[i][:2] for i in idx], axis=0), float)
    t_ = yaml.safe_load(open(TOOL))
    tip_f, ax_f, rad = (np.array(t_["tip_flange"], float), np.array(t_["axis_flange"], float), float(t_["radius"]))
    tz = a.pin_table_z
    d = os.path.join(a.out, "verify")
    os.makedirs(d, exist_ok=True)
    # pinpush_0901 (2026-11-24): the push ends at its clear pose with the tip ~3 cm up; the direct joint-linear move to
    # the look pose started below --tool-clear (4 cm) -> plan check FAIL -> abort. Lift straight up first (relaxed: the
    # tip never below where it is now - 3 mm), as the retreats do, then the normal (strict) move to the look pose.
    q0 = st["q"] + Q_OFF
    h0 = tip_height(q0)
    if h0 < max(a.tool_clear, a.look_h) + 0.005:
        T0 = T_flange(q0, offsets=False)
        p_up = T0[:3, 3] + np.array([0.0, 0.0, max(a.tool_clear, a.look_h) + 0.01 - h0])
        print(f"pinverify: tip {h0 * 100:.1f} cm above the table -> lift {(p_up[2] - T0[2, 3]) * 100:.1f} cm first",
              flush=True)
        list(go([("verify_lift", p_up, T0[:3, :3])], relaxed=True))
    pf, Rf = flange_for_tip(c, a.look_h, a.look_yaw)
    res = {i: [] for i in idx}
    kern = np.ones((9, 9), np.uint8)
    for n, q in go([("verify", pf, Rf)]):
        T_bf = T_flange(q)
        frames = raw_wrist(n_depth=1, n_col=3)
        he = load_cams(HANDEYE)
        for k, fr in frames.items():
            if not len(fr["color"]) or not np.any(fr["K"]):
                continue
            cam = PD.Cam.from_KT(fr["K"], T_bf @ he[k])
            shape = fr["color"][-1].shape[:2]
            ign = PD.robot_ignore_mask(cam, shape, T_bf, tip_f, ax_f, rad).astype(bool)
            cv2.imwrite(os.path.join(d, f"{k}.png"), fr["color"][-1])
            for i in idx:
                oth = [poses[j] for j in range(len(poses)) if j != i]
                om = np.zeros(shape, bool)
                if oth:
                    hm, sm = PD.render(cam, oth, tz, shape, np.zeros(2))
                    om = cv2.dilate((hm | sm).astype(np.uint8), kern).astype(bool)
                    th, ts = PD.render(cam, [poses[i]], tz, shape, np.zeros(2))
                    om &= ~cv2.dilate((th | ts).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
                fk = []
                for img in fr["color"]:
                    try:
                        pr, inf = PD.refine(img, cam, poses[i], tz, ignore=ign | om)
                    except Exception as e:                   # noqa: BLE001
                        print(f"pinverify: {k} pin {i}: fit failed ({e})", flush=True)
                        continue
                    if inf.get("ok"):
                        fk.append(np.asarray(pr, float))
                if fk:
                    res[i].append((k, np.median(np.array(fk), axis=0)))
    ok_all, out_pins, rep = True, [dict(p) for p in pj["pins"]], {}
    for i in idx:
        fits = res[i]
        dxy = [float(np.linalg.norm(p_[:2] - poses[i][:2])) for _, p_ in fits]
        dyw = [abs(math.degrees(math.atan2(math.sin(p_[2] - poses[i][2]), math.cos(p_[2] - poses[i][2]))))
               for _, p_ in fits]
        # the fit is a fresh measurement (1658 push 6, offline: pin 1 track 3.9 mm off the scan, 2-camera fit mean 1.1 mm,
        # cameras 3.2 mm apart): require BOTH cameras, agreeing within --verify-agree; the distance to the track is only
        # a sanity bound (--verify-tol)
        agree = len(fits) == 2 and float(np.linalg.norm(fits[0][1][:2] - fits[1][1][:2])) <= a.verify_agree
        good = agree and max(dxy) <= a.verify_tol and max(dyw) <= a.verify_yaw
        rep[i] = dict(cams=[k for k, _ in fits], d_mm=[round(1e3 * v, 2) for v in dxy], dyaw_deg=[round(v, 1) for v in dyw],
                      agree=agree, ok=good)
        print(f"pinverify: pin {i}: {len(fits)} camera fit(s), offset {', '.join(f'{1e3 * v:.1f} mm' for v in dxy) or '-'}"
              f", yaw {', '.join(f'{v:.0f} deg' for v in dyw) or '-'} -> {'OK' if good else 'NOT verified'}", flush=True)
        if good:
            pm = np.mean([p_ for _, p_ in fits], axis=0)
            out_pins[i] = dict(out_pins[i], pose=pm.tolist(), source="verified", sigma_mm=2.2, n_views=len(fits))
            out_pins[i].pop("p_out", None)
            out_pins[i].pop("out_mm", None)
        ok_all &= good
    json.dump(dict(pj, pins=out_pins, verify=dict(ver, result=rep, ok=ok_all), source="verified"),
              open(os.path.join(d, "pins.json"), "w"), indent=1)
    print(f"pinverify: {'VERIFIED' if ok_all else 'NOT verified -> full scan'} -> {d}/pins.json", flush=True)
    VERIFY_RC[0] = 0 if ok_all else 3


def step_look():
    """Hover over the pins and record what the wrist cameras see (user: can the depth map show the pin contours)."""
    from tool_tip_calib import load_cams
    if a.look_xy:
        c = np.array([float(v) for v in a.look_xy.split(",")])
    else:
        c, poses = zed_cluster()
        if c is None:
            abort("look: the ZED found no pins: give --look-xy x,y")
        print(f"look: ZED found {len(poses)} pins, cluster centre ({c[0]:.3f}, {c[1]:.3f})", flush=True)
    yaw = math.radians(a.look_yaw)
    xy = c - a.look_shift * np.array([math.cos(yaw), math.sin(yaw)])
    pf, Rf = flange_for_tip(xy, a.look_h, a.look_yaw)
    d = os.path.join(a.out, "look")
    os.makedirs(d, exist_ok=True)
    for n, q in go([("look", pf, Rf)]):
        T_bf = T_flange(q)
        frames = raw_wrist()
        he = load_cams(HANDEYE)
        np.savez_compressed(os.path.join(d, f"look_{time.strftime('%H%M%S')}.npz"), q=q, T_bf=T_bf, cluster=c,
                            tip_safe=safe_tip(), **{f"{k}_{f}": v[f] for k, v in frames.items() for f in v},
                            **{f"{k}_T": T_bf @ he[k] for k in frames})
        print(f"\n>>> Looking at ({c[0]:.3f}, {c[1]:.3f}), tip ~{a.look_h * 100:.0f} cm above the table (+ up to "
              f"{(safe_tip()[2] - tool_tip()[0][2]) * 1000:.0f} mm safety margin). Frames saved in {d}.\n"
              f">>> Watch it live: scripts/real/gemini_live.sh (2nd terminal). Press Enter (or Ctrl-C) to lift and go home.",
              flush=True)
        wait_enter()
    retreat_home()


def step_pinscan():
    import cv2
    import pin_detect_zed as PD
    from ci_mpc_perception import pin_fit as PF
    from tool_tip_calib import load_cams
    zdir = os.path.join(a.out, "zed")
    imgs = sorted(f for f in os.listdir(zdir) if f.startswith("zed_") and f.endswith(".png"))
    if not imgs:
        abort("pinscan: no ZED frame in <out>/zed")
    calib = os.path.join(zdir, "zed_calib.json")
    img = cv2.imread(os.path.join(zdir, imgs[-1]))
    cam = PD.Cam(calib)
    x0, x1, y0, y1 = [float(v) for v in a.pin_region.split(",")]
    roi = PD.roi_from_region(cam, (x0, x1, y0, y1), a.table_z, img.shape[:2])
    poses, stz, _ = PD.detect(img, cam, a.table_z, roi)
    poses = [p for p in poses if x0 <= p[0] <= x1 and y0 <= p[1] <= y1]
    d = os.path.join(a.out, "pinscan")
    os.makedirs(d, exist_ok=True)
    PD.overlay(img, cam, poses, a.table_z, roi, os.path.join(d, "zed_overlay.png"))
    print(f"pinscan: ZED found {len(poses)} pins in {imgs[-1]} (head IoU {stz['head_iou']:.2f})", flush=True)
    if not poses:
        abort("pinscan: no pins found by the ZED (pins in --pin-region? arm in the way?)")
    c = np.mean([p[:2] for p in poses], 0)
    tip_f, ax_f, rad = tool_tip()
    he = load_cams(HANDEYE)
    res = {"zed": [list(map(float, p)) for p in poses], "views": []}
    for yaw in (0.0, 90.0):
        pf, Rf = flange_for_tip(c, a.scan_h, yaw)
        for n, q in go([(f"scan_yaw{yaw:+.0f}", pf, Rf)]):
            P, T_bf = wrist_cloud(n_frames=20)
            P = PF.mask_tool(P, T_bf, tip_f, ax_f, rad)
            tz = table_height(P, a.table_z)                  # depth: table height only (noisy per point, mean is fine)
            view = {"yaw": yaw, "table_z_wrist": tz, "cams": {}}
            for k in ("camera_1", "camera_2"):
                im = wrist_color(k)
                ci = wrist[k]["info"]
                if im is None or ci is None:
                    print(f"  yaw {yaw:+.0f}: no colour from {k}", flush=True)
                    continue
                cv2.imwrite(os.path.join(d, f"wrist_{k}_yaw{yaw:+.0f}.png"), im)
                wc = PD.Cam.from_KT((ci.k[0], ci.k[4], ci.k[2], ci.k[5]), T_bf @ he[k])
                ign = PD.robot_ignore_mask(wc, im.shape[:2], T_bf, tip_f, ax_f, rad)
                roi_w = PD.roi_from_region(wc, (c[0] - 0.08, c[0] + 0.08, c[1] - 0.08, c[1] + 0.08), tz, im.shape[:2])
                try:
                    wp, wst, _ = PD.detect(im, wc, tz, roi_w, ignore=ign, verbose=False)
                except Exception as e:                       # noqa: BLE001
                    print(f"  yaw {yaw:+.0f} {k}: detection failed ({e})", flush=True)
                    continue
                PD.overlay(im, wc, wp, tz, roi_w, os.path.join(d, f"wrist_{k}_yaw{yaw:+.0f}_overlay.png"))
                view["cams"][k] = {"poses": [list(map(float, p)) for p in wp], "head_iou": wst["head_iou"]}
                print(f"  yaw {yaw:+.0f} {k}: {len(wp)} pins, head IoU {wst['head_iou']:.2f}", flush=True)
            # match each ZED pin to the nearest detection per camera (<= 20 mm)
            view["pins"] = []
            for i, pz in enumerate(poses):
                m = {}
                for k, v in view["cams"].items():
                    cand = [np.array(p) for p in v["poses"]]
                    if cand:
                        j = int(np.argmin([np.linalg.norm(p[:2] - pz[:2]) for p in cand]))
                        if np.linalg.norm(cand[j][:2] - pz[:2]) < 0.02:
                            m[k] = cand[j]
                ent = {"pin": i, "per_cam": {k: v.tolist() for k, v in m.items()}}
                if m:
                    w = np.mean([v[:2] for v in m.values()], 0)
                    ent.update(wrist_xy=w.tolist(), d_zed_mm=float(np.linalg.norm(w - pz[:2]) * 1e3))
                if len(m) == 2:
                    ent["d_cam1_cam2_mm"] = float(np.linalg.norm(m["camera_1"][:2] - m["camera_2"][:2]) * 1e3)
                view["pins"].append(ent)
                print(f"  yaw {yaw:+.0f}: pin {i}: " + (f"wrist vs ZED {ent['d_zed_mm']:5.1f} mm" if m else "not seen by the wrist")
                      + (f", camera_1 vs camera_2 {ent['d_cam1_cam2_mm']:4.1f} mm" if len(m) == 2 else ""), flush=True)
            # depth fit kept for comparison only (tool_1336: too noisy at this range)
            fine, info = PF.fit(P, tz, poses)
            view["depth_fit"] = [list(map(float, p)) for p in fine]
            np.savez_compressed(os.path.join(d, f"cloud_yaw{yaw:+.0f}.npz"), P=P.astype(np.float32), T_bf=T_bf, q=q)
            res["views"].append(view)
    retreat_home()
    for i in range(len(poses)):
        w = [v["pins"][i]["wrist_xy"] for v in res["views"] if "wrist_xy" in v["pins"][i]]
        if len(w) == 2:
            print(f"  pin {i}: wrist yaw 0 vs yaw 90 view {np.linalg.norm(np.subtract(w[0], w[1])) * 1e3:.1f} mm", flush=True)
    json.dump(res, open(os.path.join(d, "pinscan.json"), "w"), indent=1)
    log["pinscan"] = res
    print(f"pinscan -> {d}/pinscan.json", flush=True)



def step_pinsee():
    """ZED coarse cluster -> wrist scan poses (tool beside the cluster) -> colour from both Geminis at each -> home ->
    SAM 2 masks per view (pin_sam_segment.py, SAM venv) -> CAD fit + fusion (pin_fit.py) -> <out>/pinsee/pins.json."""
    import subprocess
    import cv2
    import pin_detect_zed as PD
    import pin_fit as PF
    from tool_tip_calib import load_cams
    d = os.path.join(a.out, "pinsee")
    os.makedirs(d, exist_ok=True)
    t_end = time.monotonic() + 10
    while any(v["info"] is None for v in wrist.values()) and time.monotonic() < t_end:
        time.sleep(0.1)
    infos = {k: v["info"] for k, v in wrist.items() if v["info"] is not None}
    if not infos:
        abort("pinsee: no wrist colour camera_info")
    miss = [k for k in wrist if k not in infos]
    if miss:
        # pinpush_0901: camera_1 stopped answering over USB ('Device response size(0)' in camera_1.log) and the scan
        # planner crashed with KeyError 'camera_1'; the scan needs both wrist cameras -> stop with the reason
        abort(f"pinsee: no camera_info from {miss} for 10 s (wrist camera dropped? see the session's {miss[0]}.log; "
              f"replug / restart the camera)")
    Ks = {k: [ci.k[0], ci.k[4], ci.k[2], ci.k[5]] for k, ci in infos.items()}
    shape = (infos[next(iter(infos))].height, infos[next(iter(infos))].width)
    if np.abs(st["q"] - pik.Q_HOME).max() > 0.05:
        # declutter loop: the push ended at its clear pose; home first, then the scan chain (dry-run tested from home)
        list(go([("home", P_HOME, R_HOME)], relaxed=True))
    cl, views, zimg_path = pinsee_plan(Ks, shape)
    he = load_cams(HANDEYE)
    shots = []
    targets = [(f"see_{i}", o["p"], o["R"]) for i, o in enumerate(views)]
    for (n, q) in go(targets):
        T_bf = T_flange(q)
        for k, ci in infos.items():
            im = wrist_color(k)
            if im is None:
                print(f"  {n}: no colour from {k}", flush=True)
                continue
            f = os.path.join(d, f"{n}_{k}.png")
            cv2.imwrite(f, im)
            shots.append(dict(view=n, cam=k, img=f, K=Ks[k], D=list(ci.d), T=(T_bf @ he[k]).tolist(), q=q.tolist(),
                              T_bf=T_bf.tolist()))
        print(f"  {n}: captured", flush=True)
    json.dump(dict(cluster=cl, zed_img=zimg_path, shots=shots), open(os.path.join(d, "shots.json"), "w"), indent=1)
    # solve (+ the declutter loop's plan, $PINSEE_THEN) WHILE the arm moves home (user 2026-11-19: hide the 3-6 s plan
    # and the solve behind the move). One niced process, 2 threads: the reflexes of 10-27 / 11-16 came from CPU load ~15
    # (Isaac + MPC), not from one solver. Inline solve at home as the fallback if the background one fails.
    import shlex
    pj_ = os.path.join(d, "pins.json")
    if os.path.exists(pj_):
        os.remove(pj_)
    solve_cmd = [sys.executable, "-u", os.path.abspath(__file__)] + \
        ["pinsee_solve" if x_ == "pinsee" else x_ for x_ in sys.argv[1:]]
    chain = "nice -n 10 " + " ".join(shlex.quote(x_) for x_ in solve_cmd)
    if os.environ.get("PINSEE_THEN"):
        chain += " && " + os.environ["PINSEE_THEN"]
    env_ = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
    print(f"pinsee: {len(shots)} wrist images + ZED {os.path.basename(zimg_path)}; solving"
          f"{' + planning' if os.environ.get('PINSEE_THEN') else ''} while the arm moves "
          f"({os.environ.get('PINSEE_END', 'home')})", flush=True)
    t0 = time.monotonic()
    bg = subprocess.Popen(["bash", "-c", chain], env=env_)
    if os.environ.get("PINSEE_END", "home") == "hover":
        # declutter loop (user 2026-11-19: "do we even need to move back home?"): no lift + home; one IK-checked
        # joint-space move to the home height and orientation over the cluster, the next push starts from there
        # (its approach is a Cartesian line + orientation blend: from a scan pose, hand yaw up to +-120 deg = joint 7
        # near its limit, that blend is not limit-checked -> the hand turns back in the checked move here)
        c_ = np.asarray(cl["centre"], float)
        # at the LAST SCAN POSE's height (tool tip ~10-16 cm over the table), not the home height: at home height
        # (tip 31 cm) the hover looked like going home and the push still came down from 31 cm (pinpush_1420)
        z_h = float(T_flange(st["q"])[2, 3])
        hov = [("hover", np.array([c_[0] - 0.05, c_[1], z_h]), R_HOME)]
        if plan_check(hov, st["q"] + Q_OFF, True, None, None)[0]:
            list(go(hov, relaxed=True))
        else:                                                # hover not IK-feasible from here: the old way
            print("pinsee: hover pose fails the plan check -> home", flush=True)
            retreat_home()
    else:
        retreat_home()
    t_home = time.monotonic() - t0
    rc_ = bg.wait()
    print(f"pinsee: {os.environ.get('PINSEE_END', 'home')} after {t_home:.1f} s, solve{' + plan' if os.environ.get('PINSEE_THEN') else ''} done after "
          f"{time.monotonic() - t0:.1f} s (rc {rc_})", flush=True)
    if not os.path.exists(pj_):
        print("pinsee: background solve failed -> solving here", flush=True)
        pinsee_solve(d)
    else:
        try:
            pj = json.load(open(pj_))
            log["pinsee"] = dict(n=len(pj["pins"]), ok=pj["ok"], detector=pj.get("detector"))
        except (OSError, ValueError):
            pass


def _pinsee_sam(d):
    """SAM 2 masks (GPU, one process per scan) + CAD fit per view, then _pinsee_finish."""
    import subprocess
    import cv2
    import pin_detect_zed as PD
    import pin_fit as PF
    cv2.setNumThreads(2)                                      # the fit renders with OpenCV: keep the CPU free
    meta = json.load(open(os.path.join(d, "shots.json")))
    cl = meta["cluster"]
    views, used = [], []
    tz = a.pin_table_z
    allshots = list(meta["shots"])
    allshots.append(dict(view="zed", cam="zed", img=meta["zed_img"], zed=True))
    jobs, prep = [], []
    for sh in allshots:
        if sh.get("zed"):
            cam = PD.Cam(os.path.join(os.path.dirname(sh["img"]), "zed_calib.json"))
            K, D = list(cam.K), []
        else:
            cam = PD.Cam.from_KT(sh["K"], np.array(sh["T"]))
            K, D = sh["K"], sh["D"]
        img = cv2.imread(sh["img"])
        roi = PD.roi_from_region(cam, cl["bbox"], tz, img.shape[:2], margin_px=30)
        tag = f"{sh['view']}_{sh['cam']}"
        seg = os.path.join(d, f"seg_{tag}.npz")
        j_ = dict(img=sh["img"], roi=",".join(map(str, roi)), out=seg)
        if D and any(abs(v) > 0 for v in D):
            j_.update(K=",".join(f"{v:.6f}" for v in K), D=",".join(f"{v:.8g}" for v in D))
        jobs.append(j_)
        prep.append((sh, cam, roi, tag, seg))
    json.dump(jobs, open(os.path.join(d, "sam_jobs.json"), "w"), indent=1)
    # ONE SAM process for the whole scan (model loaded once: 61 s -> ~30 s for 9 views on tool_1101), GPU, nice 10,
    # 2 CPU threads
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    env.pop("PYTHONPATH", None)
    r = subprocess.run(["nice", "-n", "10", a.sam_python, "-u", os.path.join(HERE, "pin_sam_segment.py"),
                        "--jobs", os.path.join(d, "sam_jobs.json")], capture_output=True, text=True, timeout=600, env=env)
    print("\n".join(l_ for l_ in r.stdout.splitlines() if "loaded" in l_ or "FAILED" in l_), flush=True)
    for sh, cam, roi, tag, seg in prep:
        if not os.path.exists(seg):
            print(f"  {tag}: SAM failed: {(r.stderr or '').strip()[-300:]}", flush=True)
            continue
        kept, stv = PF.detect_view(cam, dict(np.load(seg)), tz)
        # only pins inside the ZED cluster box (+ 2 cm) count: a wide wrist view also sees things at its edge
        # (tool_1101: 2 single-view "pins" 5-10 cm outside the box made the gate refuse a 6/6, 8/8-view result)
        bx = cl["bbox"]
        out_ = [k_ for k_ in kept if not (bx[0] - 0.02 <= k_["pose"][0] <= bx[1] + 0.02 and
                                         bx[2] - 0.02 <= k_["pose"][1] <= bx[3] + 0.02)]
        kept = [k_ for k_ in kept if all(k_ is not o_ for o_ in out_)]
        if out_:
            print(f"  {tag}: ignored {len(out_)} detection(s) outside the cluster box", flush=True)
        PF.overlay(dict(np.load(seg))["img_ud"], cam, kept, tz, roi, os.path.join(d, f"fit_{tag}.png"))
        print(f"  {tag}: {stv['n_pins']} pins, explained {stv['explained']:.2f}, mean IoU {stv['mean_iou']:.2f}", flush=True)
        views.append(dict(zed=bool(sh.get("zed")), kept=kept))
        used.append(dict(tag=tag, stats=stv, pins=[dict(pose=[float(t) for t in k_["pose"]], iou=k_["iou"]) for k_ in kept]))
    # pins = clusters seen by >= 2 WRIST views (the ZED, 0.7 px/mm and pins smeared by their height, only confirms);
    # single-view detections are dropped as noise but counted (many of them = the views disagree -> not trusted)
    wv = [v["kept"] for v in views if not v["zed"]]
    zed = [k_ for v in views if v["zed"] for k_ in v["kept"]]
    return _pinsee_finish(d, cl, wv, zed, used, "sam")


def _pinsee_finish(d, cl, wv, zed, used, method):
    """fusion (>= 2 wrist views, robust) + trust gate -> pins.json; returns ok."""
    import pin_fit as PF
    n_wrist = len(wv)
    allf = PF.fuse(wv)
    fused = [f for f in allf if f["n_views"] >= 2]
    singles = [f for f in allf if f["n_views"] < 2]
    for i, f in enumerate(fused):
        p = f["pose"]
        f["zed_confirmed"] = any(np.linalg.norm(np.subtract(z["pose"][:2], p[:2])) < 0.015 for z in zed)
        f["uncertain"] = f["spread_mm"] > 6.0
        print(f"pin {i}: ({p[0]:.4f}, {p[1]:.4f}, {math.degrees(p[2]):6.1f} deg) seen in {f['n_views']}/{n_wrist} wrist "
              f"views, spread {f['spread_mm']:.1f} mm{', ZED too' if f['zed_confirmed'] else ''}"
              f"{'  <-- pose UNCERTAIN' if f['uncertain'] else ''}", flush=True)
    for f in singles:
        p = f["pose"]
        print(f"  dropped: single-view detection at ({p[0]:.4f}, {p[1]:.4f})", flush=True)
    ok = bool(fused) and n_wrist >= 2 and len(singles) <= max(1, len(fused) // 4)
    json.dump(dict(cluster=cl, views=used, pins=fused, dropped=singles, ok=ok, detector=method),
              open(os.path.join(d, "pins.json"), "w"), indent=1)
    print(f"pinsee [{method}]: {len(fused)} pins ({sum(f['uncertain'] for f in fused)} uncertain), {len(singles)} single-view "
          f"detections dropped, {n_wrist} wrist views -> {'OK' if ok else 'NOT TRUSTED (planner must not declare done)'}"
          f" -> {d}/pins.json", flush=True)
    log["pinsee"] = dict(n=len(fused), ok=ok, detector=method)
    return ok


def _pinsee_classic(d):
    """pin_classic (user, 2026-11-19): flat-field division + threshold + CAD fit, CPU ~1 s per scan.
    Returns (ok, max pins in one blob); ok False also when the gate fails."""
    import cv2
    import pin_detect_zed as PD
    import pin_classic as PCL
    import pin_fit as PF
    cv2.setNumThreads(2)
    meta = json.load(open(os.path.join(d, "shots.json")))
    cl, tz, bx = meta["cluster"], a.pin_table_z, meta["cluster"]["bbox"]
    wv, used, max_n, vinfo = [], [], 0, []
    for sh in meta["shots"]:
        cam = PD.Cam.from_KT(sh["K"], np.array(sh["T"]))
        img = PCL.undistort(cv2.imread(sh["img"]), sh["K"], sh["D"])
        roi = PD.roi_from_region(cam, bx, tz, img.shape[:2], margin_px=30)
        tag = f"{sh['view']}_{sh['cam']}"
        kept, info = PCL.detect_classic(cam, img, roi, tz)
        max_n = max(max_n, info["max_n"])
        vinfo.append((cam, info))
        kept = [k_ for k_ in kept if bx[0] - 0.02 <= k_["pose"][0] <= bx[1] + 0.02 and bx[2] - 0.02 <= k_["pose"][1] <= bx[3] + 0.02]
        PF.overlay(img, cam, kept, tz, roi, os.path.join(d, f"cfit_{tag}.png"))
        cv2.imwrite(os.path.join(d, f"cmask_{tag}.png"), info["mask"].astype(np.uint8) * 255)
        rej_ = f", {info['rejected']} multi-pin blob(s) unresolved here" if info["rejected"] else ""
        print(f"  {tag}: {len(kept)} pins (classic), largest blob {info['max_n']} pin(s){rej_}", flush=True)
        wv.append(kept)
        used.append(dict(tag=tag, stats=dict(n_pins=len(kept), max_n=info["max_n"]),
                         pins=[dict(pose=[float(t) for t in k_["pose"]], iou=k_["iou"]) for k_ in kept]))
    # a pin the classical result misses leaves unexplained pin pixels in (nearly) every view: 7-8 / 8 views >= 0.5 pin
    # area when one fused pin is dropped, vs <= 2 / 8 on all 17 saved scans (glare, tool edge) -> SAM only then
    # (was: any blob of >= 3 pins -> SAM; pinpush_1217 scan 2 / 1241: classical = SAM within 1.6 mm anyway)
    fused_ = [np.array(f["pose"]) for f in PF.fuse(wv) if f["n_views"] >= 2]
    unc_ = [PCL.uncovered(c_, i_, fused_, tz, region=bx) for c_, i_ in vinfo]
    n_unc = sum(u_ >= 0.5 for u_ in unc_)
    print(f"pinsee: classical coverage: {n_unc}/{len(unc_)} views with >= 0.5 pin of unexplained pin pixels "
          f"(max {max(unc_, default=0):.2f})", flush=True)
    if n_unc >= 4 and a.pin_detector == "auto":
        print("pinsee: the classical pins do not explain the images (a pin missing?) -> SAM", flush=True)
        return False
    return _pinsee_finish(d, cl, wv, [], used, "classic")


def pinsee_solve(d):
    """Offline half of pinsee (also: tool_session_real.py pinsee_solve --out <run>): --pin-detector auto = classical
    (~1 s CPU), SAM (~30 s GPU) only when the classical result is not trusted or a blob holds >= 3 pins."""
    if a.pin_detector in ("classic", "auto"):
        if _pinsee_classic(d) or a.pin_detector == "classic":
            return
        print("pinsee: classical result not used -> SAM", flush=True)
    _pinsee_sam(d)


# -------------------------------------------------------------------------------------------------------------- main
if a.steps not in (["zedsolve"], ["gatecheck"], ["pinsee_solve"]):
    t_end = time.monotonic() + 20
    while st["q"] is None and time.monotonic() < t_end:
        time.sleep(0.1)
    if st["q"] is None:
        abort("no /joint_states")
    # pinsee / pinverify start wherever the declutter loop left the arm (pinpush_1742: pinverify after push 1 aborted
    # here and the loop fell back to the full scan)
    if np.abs(st["q"] - pik.Q_HOME).max() > 0.05 and a.steps not in (["pinsee"], ["pinverify"]):
        abort("start is not at home: run it from the session script")
    # pinsee alone may start anywhere (the declutter loop: after a push, at the clear pose): go() plan-checks the whole
    # chain from the measured q and ends at home
for s_ in a.steps:
    print(f"=== {s_}", flush=True)
    {"grip": step_grip, "tipcal": step_tipcal, "zedtip": step_zedtip, "pinscan": step_pinscan,
     "zedcheck": step_zedcheck, "tipcheck": step_tipcheck, "look": step_look, "push": step_push,
     "zedsolve": step_zedsolve, "pinsee": step_pinsee, "pinverify": step_pinverify,
     "pinsee_solve": lambda: pinsee_solve(os.path.join(a.out, "pinsee")),
     "gatecheck": lambda: (log.setdefault("tipcal", {}), gate_tipcal(os.path.join(a.out, "tipcal"),
                                                                      os.path.join(a.out, "tipcal", "tool_frames.npz")))}[s_]()
    save_log()
print("RESULT DONE", flush=True)
if a.steps not in (["zedsolve"], ["gatecheck"], ["pinsee_solve"]):
    rclpy.try_shutdown()
if "pinverify" in a.steps and VERIFY_RC[0]:
    sys.exit(VERIFY_RC[0])
