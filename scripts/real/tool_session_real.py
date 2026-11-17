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
  zedsolve (offline, after the ZED capture stopped) pair + solve the zedtip captures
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

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("steps", nargs="+", choices=["grip", "tipcal", "zedtip", "pinscan", "zedsolve"])
p.add_argument("--out", required=True, help="run dir (the session's <run>; ZED frames in <out>/zed)")
p.add_argument("--dry-run", action="store_true")
p.add_argument("--tool", default="", help="tool_tip.yaml (default: <out>/tipcal/tool_tip.yaml)")
p.add_argument("--table-z", type=float, default=0.01, help="table top, base z [m] for the clearance checks")
p.add_argument("--tool-clear", type=float, default=0.04, help="tool tip >= this above the table on every move [m]")
p.add_argument("--tip-len", type=float, default=0.23, help="planning only, before tipcal: tip below the flange [m]")
p.add_argument("--tip-h", type=float, default=0.06, help="zedtip: tip height above the table [m]")
p.add_argument("--raise", dest="raise_h", type=float, default=0.08, help="zedtip: raise for the background image [m]")
p.add_argument("--sites", default="0.45,-0.05;0.50,0.05;0.42,0.10", help="zedtip tip xy sites [m]")
p.add_argument("--yaws", default="0,60", help="hand yaw offsets from home [deg]")
p.add_argument("--zed-dwell", type=float, default=1.5, help="[s] still at each zedtip pose (ZED frames every 0.5 s)")
p.add_argument("--pin-region", default="0.35,0.65,-0.35,0.35", help="pinscan: x0,x1,y0,y1 base [m]")
p.add_argument("--scan-h", type=float, default=0.05, help="pinscan: tip height above the table [m]")
p.add_argument("--grip-force", type=float, default=70.0, help="[N] Franka Hand: 70 N continuous rating (user, tool_1336: "
               "50 N may let the screwdriver move); > 70 warns, > 100 refused")
p.add_argument("--settle", type=float, default=1.0)
p.add_argument("--still", type=float, default=0.0005)
p.add_argument("--hold", default="cartesian_impedance_controller")
p.add_argument("--tol", type=float, default=0.1)
a = p.parse_args()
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
    return np.array([0.0, 0.0, a.tip_len]), np.array([0.0, 0.0, 1.0]), 0.003


def Rz(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def flange_for_tip(xy, h, yaw_deg):
    """Flange set-point (p, R) putting the tool tip at (x, y, table + h), hand = home orientation turned by yaw."""
    R = Rz(yaw_deg) @ R_HOME
    tip_f, _, _ = tool_tip()
    p_tip = np.array([xy[0], xy[1], a.table_z + h])
    return p_tip - R @ tip_f, R


def plan_check(targets, q0):
    """pik.check (joint limits, TCP / fingertips / cameras >= 15 cm) + the tool tip along every joint-linear move."""
    ok, qs = pik.check({"poses": [{"p": list(pp), "R": RR.tolist(), "for": n} for n, pp, RR in targets],
                        "table_z": a.table_z}, arm=arm, q0=q0, verbose=a.dry_run)
    tip_f, _, _ = tool_tip()
    worst, q_prev = 9.0, q0
    for (n, _, _), q in zip(targets, qs):
        for s in np.linspace(0, 1, 41):
            qq = q_prev + s * (q - q_prev)
            T = T_flange(qq, offsets=False)
            worst = min(worst, (T[:3, :3] @ tip_f + T[:3, 3])[2] - a.table_z)
        q_prev = q
    tip_ok = worst >= a.tool_clear - 1e-4
    print(f"  tool tip lowest {worst * 100:.1f} cm above the table along the moves (need >= {a.tool_clear * 100:.0f}) "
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


# ------------------------------------------------------------------------------------------------------------ dry run
if a.dry_run:
    print(f"tool: {'calibrated ' + TOOL if os.path.exists(TOOL) else f'nominal straight, tip {a.tip_len * 100:.0f} cm below the flange'}")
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
            ok, _ = plan_check(tg + [("home", P_HOME, R_HOME)], pik.Q_HOME)
            print(f"pinscan over ({cx:.2f}, {cy:.2f}): {'OK' if ok else 'FAIL'}")
    sys.exit(0)

if "zedsolve" in a.steps and len(a.steps) == 1:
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
    wrist = {k: {"msg": None, "t": None, "info": None} for k in ("camera_1", "camera_2")}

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
    for k, c in wrist.items():
        node.create_subscription(Image, f"/{k}/depth/image_raw", lambda m, c=c: c.update(msg=m, t=time.monotonic()),
                                 qos_profile_sensor_data)
        node.create_subscription(CameraInfo, f"/{k}/color/camera_info",
                                 lambda m, c=c: c.update(info=m) if c["info"] is None else None, qos_profile_sensor_data)
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    flags = {"sigint": False}
    signal.signal(signal.SIGINT, lambda *_: flags.__setitem__("sigint", True))


LOG_FILE = os.path.join(a.out, f"tool_session_{'_'.join(a.steps)}_{time.strftime('%H%M%S')}.json")


def save_log():
    json.dump(log, open(LOG_FILE, "w"), indent=1, default=lambda o: np.asarray(o).tolist())


def abort(msg):
    print("ABORT: " + msg, flush=True)
    save_log()
    try:
        rclpy.try_shutdown()
    except Exception:
        pass
    sys.exit(2)


def sh(cmd, timeout=30):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout + r.stderr).strip()


# ----------------------------------------------------------------- joint moves (joint_calib_real.py's move_to machinery)
def stop_mts():
    rc, _ = sh(["ros2", "control", "switch_controllers", "--deactivate", MTS, "--activate", a.hold, "--strict"], 15)
    if rc != 0:
        sh(["ros2", "control", "set_controller_state", MTS, "inactive"], 15)
    sh(["ros2", "control", "unload_controller", MTS], 15)


def move_to(q, name):
    if flags["sigint"]:
        abort("stopped by Ctrl-C")
    if st["q"] is not None and np.abs(q - st["q"]).max() < 0.005:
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
                            "--timeout", "60", "--tol", str(a.tol)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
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


def go(targets):
    """Check the whole chain from the measured q, then move through it; yields (name, q_measured) at each pose."""
    q0 = st["q"].copy()
    ok, qs = plan_check(targets, q0)
    if not ok:
        abort(f"plan check failed for {[n for n, _, _ in targets]}")
    for (n, _, _), q in zip(targets, qs):
        move_to(q, n)
        wait_still(n)
        yield n, st["q"].copy()


# ------------------------------------------------------------------------------------------------------------- steps
def step_grip():
    if a.grip_force > 100:
        abort(f"--grip-force {a.grip_force:.0f} N > 100 N: beyond what this script allows (hand: 70 N continuous)")
    if a.grip_force > 70:
        print(f"grip: WARNING {a.grip_force:.0f} N is above the hand's 70 N continuous rating", flush=True)
    rc, out = sh(["ros2", "action", "send_goal", "/franka_gripper/move", "franka_msgs/action/Move",
                  "{width: 0.08, speed: 0.05}"], 30)
    if rc != 0 or "SUCCEEDED" not in out:
        abort(f"gripper open failed: {out[-200:]}")
    print("\n>>> Insert the screwdriver: handle between the fingers, shaft straight DOWN along the hand, tip free.\n"
          ">>> Hold it in place, then press Enter (the gripper closes at %.0f N)." % a.grip_force, flush=True)
    input()
    rc, out = sh(["ros2", "action", "send_goal", "/franka_gripper/grasp", "franka_msgs/action/Grasp",
                  "{width: 0.02, epsilon: {inner: 0.02, outer: 0.06}, speed: 0.03, force: %.1f}" % a.grip_force], 30)
    time.sleep(0.5)
    w = st["grip_w"]
    log["grip"] = {"action_ok": rc == 0 and "SUCCEEDED" in out, "width": w}
    if rc != 0 or "SUCCEEDED" not in out or w is None or w < 0.003:
        abort(f"grasp failed (width {w}): {out[-200:]}")
    print(f"grip: holding the tool, finger opening {w * 1000:.1f} mm", flush=True)


def step_tipcal():
    if np.abs(st["q"] - pik.Q_HOME).max() > 0.05:
        list(go([("home", P_HOME, R_HOME)]))
    d = os.path.join(a.out, "tipcal")
    r = subprocess.run([sys.executable, "-u", os.path.join(HERE, "tool_tip_calib.py"), "--live", "--frames", "30",
                        "--out", d], capture_output=True, text=True, timeout=120)
    print(r.stdout[-2500:] + r.stderr[-800:], flush=True)
    log["tipcal"] = {"rc": r.returncode, "out": r.stdout[-2500:]}
    if r.returncode != 0 or not os.path.exists(os.path.join(d, "tool_tip.yaml")):
        abort("tool_tip_calib failed")


def step_zedtip():
    if not os.path.exists(TOOL):
        abort(f"zedtip needs the wrist calibration first ({TOOL}): run tipcal")
    tg = zedtip_targets() + [("home", P_HOME, R_HOME)]
    for n, q in go(tg):
        if n == "home":
            continue
        t0 = time.time()
        time.sleep(a.zed_dwell)
        log["zedtip"].append({"name": n, "q": q.tolist(), "T_base_flange": T_flange(q).tolist(), "t0": t0,
                              "t1": time.time()})
        save_log()
    print(f"zedtip: {len(log['zedtip'])} poses logged; pairs + solve after the ZED stops (zedsolve)", flush=True)


def step_zedsolve():
    import cv2
    logs = [json.load(open(os.path.join(a.out, f))) for f in sorted(os.listdir(a.out))
            if f.startswith("tool_session_") and f.endswith(".json")]
    logs = [g for g in logs if g.get("zedtip")]
    if not logs:
        sys.exit("zedsolve: no tool_session_*.json with zedtip poses in --out")
    lg = logs[-1]
    fr = json.load(open(os.path.join(a.out, "zed", "frames.json")))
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
    json.dump(pairs, open(os.path.join(d, "pairs.json"), "w"), indent=1)
    json.dump(fr["calib"], open(os.path.join(d, "zed_calib.json"), "w"), indent=1)
    print(f"zedsolve: {len(pairs)} pairs -> {d}", flush=True)
    r = subprocess.run([sys.executable, "-u", os.path.join(HERE, "tool_tip_zed.py"), "--pairs", d, "--tool", TOOL],
                       capture_output=True, text=True, timeout=300)
    print(r.stdout[-3000:] + r.stderr[-1000:], flush=True)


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


def step_pinscan():
    import cv2
    import pin_detect_zed as PD
    from ci_mpc_perception import pin_fit as PF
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
    res = {"zed": [list(map(float, p)) for p in poses], "views": []}
    for yaw in (0.0, 90.0):
        pf, Rf = flange_for_tip(c, a.scan_h, yaw)
        for n, q in go([(f"scan_yaw{yaw:+.0f}", pf, Rf)]):
            P, T_bf = wrist_cloud()
            P = PF.mask_tool(P, T_bf, tip_f, ax_f, rad)
            tz = table_height(P, a.table_z)
            fine, info = PF.fit(P, tz, poses)
            np.savez_compressed(os.path.join(d, f"cloud_yaw{yaw:+.0f}.npz"), P=P.astype(np.float32), T_bf=T_bf, q=q)
            diffs = []
            for k, (pz, pw, inf) in enumerate(zip(poses, fine, info)):
                dp = float(np.linalg.norm(pw[:2] - pz[:2]))
                dy = math.degrees((pw[2] - pz[2] + math.pi) % (2 * math.pi) - math.pi)
                diffs.append({"pin": k, "wrist": list(map(float, pw)), "d_mm": dp * 1e3, "dyaw_deg": dy,
                              "n": inf["n"], "rms_mm": inf["rms"] * 1e3 if inf["rms"] == inf["rms"] else None,
                              "refined": inf["refined"]})
                print(f"  yaw {yaw:+.0f}: pin {k}: ZED vs wrist {dp * 1e3:5.1f} mm, {dy:+5.1f} deg, n {inf['n']}"
                      f"{'' if inf['refined'] else ' (NOT refined: too few points / implausible jump)'}", flush=True)
            res["views"].append({"yaw": yaw, "table_z_wrist": tz, "pins": diffs})
    list(go([("home", P_HOME, R_HOME)]))
    for k in range(len(poses)):
        w = [v["pins"][k]["wrist"] for v in res["views"] if v["pins"][k]["refined"]]
        if len(w) == 2:
            print(f"  pin {k}: wrist yaw 0 vs 90 view {np.linalg.norm(np.subtract(w[0][:2], w[1][:2])) * 1e3:.1f} mm",
                  flush=True)
    json.dump(res, open(os.path.join(d, "pinscan.json"), "w"), indent=1)
    log["pinscan"] = res
    print(f"pinscan -> {d}/pinscan.json", flush=True)


# -------------------------------------------------------------------------------------------------------------- main
if a.steps != ["zedsolve"]:
    t_end = time.monotonic() + 20
    while st["q"] is None and time.monotonic() < t_end:
        time.sleep(0.1)
    if st["q"] is None:
        abort("no /joint_states")
    if np.abs(st["q"] - pik.Q_HOME).max() > 0.05:
        abort("start is not at home: run it from the session script")
for s_ in a.steps:
    print(f"=== {s_}", flush=True)
    {"grip": step_grip, "tipcal": step_tipcal, "zedtip": step_zedtip, "pinscan": step_pinscan,
     "zedsolve": step_zedsolve}[s_]()
    save_log()
print("RESULT DONE", flush=True)
if a.steps != ["zedsolve"]:
    rclpy.try_shutdown()
