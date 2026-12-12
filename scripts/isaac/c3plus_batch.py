#!/usr/bin/env python3
"""Parallel Isaac C3+ box-push runs (scripts/isaac/push_c3plus.py via run_impedance_test.sh).

    python3 scripts/isaac/c3plus_batch.py --out ~/ci_mpc_runs/isaac_c3plus/val_aq --parallel 4

Each run = one config x one seed over the goal list (default: mujoco_push/sweep/configs_combo GOALS, reset per goal,
5 mm / 0.05 rad, 60 s sim per goal: the MuJoCo combo_box benchmark). Every instance gets its own ROS_DOMAIN_ID (60 +
slot) and its own sync dir; camera bracket geometry without rendering (CAMERA_NO_RENDER: spacer, colliders, mass).
- parallelism re-read from <out>/max_parallel before each start; finished runs (summary.json) are skipped;
- <out>/jobs.json (config -> args), <out>/batch.log; "FAIL <run>" on a non-zero exit or a missing summary.
Isaac is not deterministic (identical runs differ), so compare configs over several seeds. The plan latency in sim
time = solve wall time x RTF, and the RTF depends on how many instances share the GPU: compare configs only within one
batch, and run batches alone.
"""
import argparse
import json
import math
import os
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

CONFIGS = {
    "baseline": [],
    "A+Q": ["--set", "c3.admm_iter=1", "--set", "cp.g_ratio=20.0"],
    "A": ["--set", "c3.admm_iter=1"],
    # 3 ADMM rounds with the same final penalty as A (G0 x 3): rho_scale = 3^(1/3). Separates "smaller final G" from
    # "fewer projections" (PROGRESS 2026-11-06)
    "R144": ["--set", "c3.rho_scale=1.4422"],
    # around R144 (2026-11-06): rho_scale at 3 rounds (final G = rho^3: 1, 1.73, 3, 5.2 x G0), + Q, and 5 rounds at the
    # same final G as R144 (rho 3^(1/5))
    "R100": ["--set", "c3.rho_scale=1.0"],
    "R120": ["--set", "c3.rho_scale=1.2"],
    "R173": ["--set", "c3.rho_scale=1.73"],
    "R144+Q": ["--set", "c3.rho_scale=1.4422", "--set", "cp.g_ratio=20.0"],
    "I5R125": ["--set", "c3.admm_iter=5", "--set", "c3.rho_scale=1.2457"],
    # above R173 (rho_sweep 2026-11-07: R173 0.82 >= R144 0.76 > R120 0.70 >> R100 0.25; baseline rho 3 = 0.30): is the
    # optimum between 1.73 and 3? final G = 8 / 15.6 x G0
    "R200": ["--set", "c3.rho_scale=2.0"],
    "R250": ["--set", "c3.rho_scale=2.5"],
    # goals 5/7 fail with the box past r 0.73 from the base: dairlib radius_lim 0.75 rejects every sample on the faces that
    # push it back; the FR3 (spacer, hand down, table z 0.2) reaches r 0.78 at all yaws, none at 0.80 (2026-11-07 IK)
    "R173+RL78": ["--set", "c3.rho_scale=1.73", "--set", "cp.radius_lim=(0.28,0.78)"],
    # + null-space posture spring in the impedance controller (opt-in nullspace_posture_stiffness, Nm/rad): the stuck
    # resets (reach78b reset_events) had the self-motion drifted to joint limits (q4 at -0.12, q3/q5 at +-2.9)
    "R173+RL78+P5": ["--set", "c3.rho_scale=1.73", "--set", "cp.radius_lim=(0.28,0.78)"],
    "R173+RL78+P20": ["--set", "c3.rho_scale=1.73", "--set", "cp.radius_lim=(0.28,0.78)"],
    # posture batch 2026-11-07: K 0 0.84, K 5 0.94, K 20 0.98 -> one step up (K 50), and K 20 without the radius change
    "R173+RL78+P50": ["--set", "c3.rho_scale=1.73", "--set", "cp.radius_lim=(0.28,0.78)"],
    "R173+P20": ["--set", "c3.rho_scale=1.73"],
}
# push defaults since 2026-11-07 (PROGRESS: posture2, 97/100 on combo_box): rho 1.73, radius_lim 0.78, posture K 20
DEFAULT = ["--set", "c3.rho_scale=1.73", "--set", "cp.radius_lim=(0.28,0.78)"]
# shape benchmark (2026-11-09): the same goals / settings with other planner objects (mujoco_push/objects.py; the sim
# builds the same parts: PUSH_OBJECT)
for _k in ("rect", "T", "L"):
    CONFIGS[f"D+{_k}"] = DEFAULT + ["--object", _k]
CONFIGS["D+box"] = list(DEFAULT)
# perception stage 3a (2026-11-09): the defaults with a degraded object state (push_c3plus ObsModel; success still on
# ground truth). L = camera-like delay (100 ms, 15 Hz, true velocity); V = velocity from finite differences of exact
# poses at 30 Hz; N2 = 2 mm / 2 deg noise + fd velocity; CAM = N2 + L (a plausible 2-camera pipeline); N5 = 5 mm / 5 deg
OBS = {"L": ["--obs-latency", "0.1", "--obs-rate", "15"],
       "V": ["--obs-rate", "30", "--obs-vel", "fd", "--obs-tau", "0.1"],
       "N2": ["--obs-pos-std", "0.002", "--obs-yaw-std", "0.035", "--obs-rate", "30", "--obs-vel", "fd", "--obs-tau", "0.1"],
       "CAM": ["--obs-pos-std", "0.002", "--obs-yaw-std", "0.035", "--obs-latency", "0.1", "--obs-rate", "15",
               "--obs-vel", "fd", "--obs-tau", "0.1"],
       "N5": ["--obs-pos-std", "0.005", "--obs-yaw-std", "0.087", "--obs-rate", "30", "--obs-vel", "fd", "--obs-tau", "0.1"]}
for _k, _v in OBS.items():
    CONFIGS[f"D+obs{_k}"] = DEFAULT + _v
CC = os.path.join(HERE, "controller_configs")
CONFIG_ENV = {   # per-config environment overrides (on top of ENV)
    "R173+RL78+P5": dict(CONTROLLER_CONFIG=os.path.join(CC, "isaac_sim_controllers_spacer8_posture5.yaml")),
    "R173+RL78+P20": dict(CONTROLLER_CONFIG=os.path.join(CC, "isaac_sim_controllers_spacer3_posture20.yaml")),
    "R173+RL78+P50": dict(CONTROLLER_CONFIG=os.path.join(CC, "isaac_sim_controllers_spacer8_posture50.yaml")),
    "R173+P20": dict(CONTROLLER_CONFIG=os.path.join(CC, "isaac_sim_controllers_spacer3_posture20.yaml")),
}
# 3 mm bracket plate from 2026-11-13 22:30 (was the 8 mm misread; results before that use spacer8)
P20 = dict(CONTROLLER_CONFIG=os.path.join(CC, "isaac_sim_controllers_spacer3_posture20.yaml"))
CONFIG_ENV["D+box"] = P20
for _k in ("rect", "T", "L"):
    CONFIG_ENV[f"D+{_k}"] = dict(P20, PUSH_OBJECT=_k)
for _k in OBS:
    CONFIG_ENV[f"D+obs{_k}"] = P20
# distributed ground support (2026-11-09): T / L stalled ~12 mm short (0.22 / 0.56) - the 3-point support triangle
# models the friction at the extremities; LCS plant with distributed support reproduces the stall, corners fixes it
for _k in ("T", "L", "box"):
    CONFIGS[f"D+{_k}c"] = DEFAULT + (["--object", _k] if _k != "box" else []) + ["--set", "pp.ground_support=corners"]
    CONFIG_ENV[f"D+{_k}c"] = dict(P20, PUSH_OBJECT=_k) if _k != "box" else P20
# far goals + clutter (2026-11-09, clutter_tasks.py): per seed 8 goals 25-32 cm away; D+clutter adds 3 free clutter
# bodies (mug / tool / rect) on the straight push paths that the planner does not model. Same seed = same goals.
import clutter_tasks  # noqa: E402

CONFIGS["D+far"] = list(DEFAULT)
CONFIGS["D+clutter"] = list(DEFAULT)
CONFIG_ENV["D+far"] = P20
CONFIG_ENV["D+clutter"] = P20
# clutter-aware planning (2026-11-09): R = object-level router (c3plus.router) waypoints around the clutter;
# RA = R + the clutter as static obstacle contacts in the LCS / sampler (--clutter-aware)
CONFIGS["D+clutterR"] = DEFAULT + ["--route"]
CONFIGS["D+clutterRA"] = DEFAULT + ["--route", "--clutter-aware"]
CONFIG_ENV["D+clutterR"] = P20
CONFIG_ENV["D+clutterRA"] = P20
# Rxy: router waypoints steer the position only (final yaw throughout, advance within 4 cm) - R stopped and turned to a
# 45-deg grid yaw at each of 7-11 waypoints and timed out (seed 0: 1/8 vs blind 5/8)
CONFIGS["D+clutterRxy"] = DEFAULT + ["--route", "--route-mode", "xy"]
CONFIG_ENV["D+clutterRxy"] = P20
# Push Anything multi-object LCS (arXiv 2510.19974 §IV-B): M1 = the nearest clutter item in the planner state as a free
# body (object-object contact; the sampler picks the box or the item uniformly, then a face by area)
CONFIGS["D+clutterM1"] = DEFAULT + ["--multi", "1"]
CONFIG_ENV["D+clutterM1"] = P20


# perception stage 3b-1 (2026-11-13): the planner sees the camera pipeline (wrist Gemini pair + static ZED, depth noise,
# ci_mpc_perception object_tracker) instead of the true box state; success still on ground truth. Rendering on.
CAMS = os.path.join(ROOT, "ci_mpc_perception/config/push_cams_sim.yaml")
CONFIGS["D+cam"] = DEFAULT + ["--obs-source", "perception", "--perception-config", CAMS]
CONFIG_ENV["D+cam"] = dict(P20, CAMERA_CONFIG=CAMS, CAMERA_NO_RENDER="")
# tracker on the static ZED only (smoke 5, 2026-11-13: 2/2 vs 1/2 with the wrist pair fused in)
CONFIGS["D+camZ"] = CONFIGS["D+cam"]
CONFIG_ENV["D+camZ"] = dict(CONFIG_ENV["D+cam"], PERC_CAMERAS="zed")
# ... with the ZED at its real calibrated pose (src-5d boardcal_1721, preliminary; 17 deg grazing view)
CAMS_ZR = os.path.join(ROOT, "ci_mpc_perception/config/push_cams_sim_zedreal.yaml")
CONFIGS["D+camZr"] = DEFAULT + ["--obs-source", "perception", "--perception-config", CAMS_ZR]
CONFIG_ENV["D+camZr"] = dict(P20, CAMERA_CONFIG=CAMS_ZR, CAMERA_NO_RENDER="", PERC_CAMERAS="zed")
# square box goal up to its 90 deg symmetry (planner goal + success): the quadrant is not observable from images, and
# D+camZr s0 (absolute goal yaw) lost 9/10 to quadrant slips that sent the planner on an extra 90 deg rotation
SYM = ["--set", "cp.yaw_symmetry=1.5707963267948966"]
CONFIGS["D+camZrS"], CONFIG_ENV["D+camZrS"] = CONFIGS["D+camZr"] + SYM, CONFIG_ENV["D+camZr"]
CONFIGS["D+boxS"], CONFIG_ENV["D+boxS"] = DEFAULT + SYM, P20
# + ZED re-seat (D+camZrS s0 g0: clean ZED fits 13 cm from the planner's stale track for 1.5 s after an occlusion)
CONFIGS["D+camZrSA"], CONFIG_ENV["D+camZrSA"] = CONFIGS["D+camZrS"], dict(CONFIG_ENV["D+camZrS"], PERC_ANCHOR="zed")
# + track hand-over (tracking.Tracker, active with anchor cams; the re-seat alone never fired: 34 new tracks in s0)
CONFIGS["D+camZrSH"], CONFIG_ENV["D+camZrSH"] = CONFIGS["D+camZrS"], dict(CONFIG_ENV["D+camZrS"], PERC_ANCHOR="zed",
                                                                          TRACK_HANDOVER="1")
# + yaw-rate limit in the planner's unwrap (1.5 rad/s): a 33 deg occluded-view transient moved the quadrant once
# smoother tracker (process noise 1/3 of the default 0.3 m/s^2, 3 rad/s^2)
CONFIGS["D+camZrSHQ"], CONFIG_ENV["D+camZrSHQ"] = CONFIGS["D+camZrSH"], dict(CONFIG_ENV["D+camZrSH"], PERC_QACC="0.1,1.0")
CONFIGS["D+camZrSHY"], CONFIG_ENV["D+camZrSHY"] = CONFIGS["D+camZrSH"], dict(CONFIG_ENV["D+camZrSH"], PERC_YAW_RATE="1.5")

# 5 cm PLA cube for the real FR3 (2026-11-16). R = the real runner's settings (push_c3plus_real.py): repos_speed 0.10,
# z_push = H/2, workspace = its region +- 5 cm, 90 s timeout (also scored at 60 s), yaw goal up to 90 deg, and the robot's
# push damping (half D: the 37 Hz buzz fix). A = 10 cm box reference (known 30/30 with the sim settings), B = cube true
# pose, C = cube ZED-fed (today's zedcal_1032 pose, hand-over), D = C on near goals (6-12 cm, the first real pushes).
REAL = SYM + ["--set", "cp.repos_speed=0.1", "--set", "cp.ws_lo=(0.25,-0.35)", "--set", "cp.ws_hi=(0.75,0.35)",
              "--timeout", "90",
              # db98003 (real runner, after the c3push_1140 table hit): start at z_push + 0.01, vertical limit 0.05 m/s
              "--max-speed-z", "0.05",
              # fd3c7f9: hand-yaw rate limit 0.6 rad/s (planner yaw steps buzzed joint 7 on the real arm)
              "--max-rot-speed", "0.6"]
P20H = dict(CONTROLLER_CONFIG=os.path.join(CC, "isaac_sim_controllers_spacer3_posture20_Dhalf.yaml"),
            PUSH_FIXED_GAINS=os.path.join(ROOT, "scripts/real/controller_configs/push_gains_Dhalf.yaml"))
CUBE = ["--object", "box:0.05x0.05x0.05", "--set", "cp.z_push=0.025", "--start", "0.38", "0", "0.035"]
CAMS_Z16 = os.path.join(ROOT, "ci_mpc_perception/config/push_cams_sim_zed1032.yaml")
# + the real runner's retreat out of the ZED view on a stale track (4346a1b)
CAM16 = ["--obs-source", "perception", "--perception-config", CAMS_Z16, "--retreat-z", "0.13"]
CAM16_ENV = dict(CAMERA_CONFIG=CAMS_Z16, CAMERA_NO_RENDER="", PERC_CAMERAS="zed", PERC_ANCHOR="zed", TRACK_HANDOVER="1",
                 # real runner's object gate for the cube (89a9156): top = sim table 0.20 + 0.05 +- 15 mm, sides 30-75 mm
                 PERC_OBJ_TOP="0.235,0.265", PERC_OBJ_EXT="0.03,0.075")
CONFIGS["R+boxS"], CONFIG_ENV["R+boxS"] = DEFAULT + REAL + ["--set", "cp.z_push=0.03", "--start", "0.38", "0", "0.04"], P20H
CONFIGS["R+cube5S"], CONFIG_ENV["R+cube5S"] = DEFAULT + REAL + CUBE, dict(P20H, PUSH_SIZE="0.05,0.05,0.05")
CONFIGS["R+cube5camS"] = DEFAULT + REAL + CUBE + CAM16
CONFIG_ENV["R+cube5camS"] = dict(P20H, PUSH_SIZE="0.05,0.05,0.05", **CAM16_ENV)
CONFIGS["R+cube5camSN"] = CONFIGS["R+cube5camS"] + ["--goals-from", "configs_near_cube"]
CONFIG_ENV["R+cube5camSN"] = CONFIG_ENV["R+cube5camS"]
# video of D (run with --seeds 0 only): off-screen scene camera
CONFIGS["R+cube5camSNv"] = CONFIGS["R+cube5camSN"]
CONFIG_ENV["R+cube5camSNv"] = dict(CONFIG_ENV["R+cube5camSN"],
                                   VIDEO=os.path.expanduser("~/ci_mpc_runs/isaac_c3plus/cube5/video_D_s0.mp4"))


# --- overnight 2026-11-16 (src-eb): real tracker fusion mirror + planner speed-up + contact coast + wrist cameras ---
# T = the real tracker settings of today's successful pushes (c3push_1319 / 1408 / 1410 / 1411): pusher contact as a
# one-sided face measurement + static hold / freeze + no spawn next to the low pusher (PERC_CONTACT), predicted-footprint
# fit (PERC_ROI). P = src-59's planner speed-up (eval_workers 4) with the cycle-count / predict-clamp fixes; Pc = the same
# clamp on the serial planner (control). C3 / C4 = contact coast 3 / 4 s (real: 2 s; 1411 retreated 7x on it). W1 / W2 =
# + wrist camera_1 / both with the 15 mm prediction gate (sim cameras are perfect: upper bound of their value).
# Runner details NOT mirrored in Isaac: plan cross-fade, height-first, box guard, leash, retreat back-off.
T_ENV = dict(PERC_CONTACT="1", PERC_ROI="0.008")
P_ARGS = ["--set", "cp.eval_workers=4", "--set", "cp.predict_clamp_dt=0.1", "--set", "cp.progress_loops=45"]
for _g, _sfx in (("configs_near_cube", "N"), ("configs_near_cube_ho", "H")):
    _base = DEFAULT + REAL + CUBE + CAM16 + ["--goals-from", _g]
    _env = dict(P20H, PUSH_SIZE="0.05,0.05,0.05", **CAM16_ENV)
    for _name, _args, _envx in (("", [], {}), ("+T", [], T_ENV),
                                ("+T+P", P_ARGS, T_ENV),
                                ("+T+Pc", ["--set", "cp.predict_clamp_dt=0.1"], T_ENV),
                                ("+T+C3", [], dict(T_ENV, PERC_COAST="3.0")),
                                ("+T+C4", [], dict(T_ENV, PERC_COAST="4.0")),
                                ("+T+W1", [], dict(T_ENV, PERC_CAMERAS="zed,camera_1", PERC_WRIST_GATE="0.015")),
                                ("+T+W2", [], dict(T_ENV, PERC_CAMERAS="zed,camera_1,camera_2", PERC_WRIST_GATE="0.015")),
                                # A = arrow on the top face (black on a red cube, like the real one): the tracker reads it
                                # from the ZED colour image, yaw tracked and planned over 360 deg (goal yaws now count fully)
                                # S = known-size anchoring of ZED face fits (ovn_b1 analysis: estimate 5.5 mm towards the ZED)
                                ("+T+S", [], dict(T_ENV, PERC_SIZE="0.05,0.05")),
                                # K = also retreat after 4 s without a camera fit (ovn_ho OH+T+S s0: hand hid the box 68 s)
                                ("+T+S+K", ["--cam-stale", "4"], dict(T_ENV, PERC_SIZE="0.05,0.05")),
                                ("+T+A", ["--set", "cp.yaw_symmetry=6.283185307179586"],
                                 dict(T_ENV, PUSH_OBJECT="box:0.05x0.05x0.05", PUSH_ARROW="1", PERC_ARROW="1"))):
        CONFIGS[f"O{_sfx}{_name}"] = _base + _args
        CONFIG_ENV[f"O{_sfx}{_name}"] = dict(_env, **_envx)


# --- end-game levers (src-59, 2026-11-16, PROGRESS "why today's real C3+ pushes differed"): on the real arm the main
# push lands within 7-29 mm in 2.5-6 s, then each try ends on the 16-loop progress check after ~1.7 s, followed by a
# 3-4 s repos (61-69 % of the solves in the long runs); end-game plans barely enter the face and often touch a corner.
# One lever each, on top of ON+T (held-out OH+T analogues for the winners only):
#   E1 progress window x2 | E2 softer progress rule (cost must fall 25 % instead of 50 %) | E3 lower repos waypoint
#   (7.5 cm instead of 10.6 cm above the table: the 5 cm cube's top + 2.5 cm) | E4 samples kept 1 cm off the face ends
#   | E5 start 6 cm behind the cube instead of 12 cm (first c3 episode never reached it on the real arm: ~6 s lost)
END_GAME = {"+T+E1": ["--set", "cp.progress_loops=32"],
            "+T+E2": ["--set", "cp.progress_drop=0.25"],
            "+T+E3": ["--set", "cp.repos_height=0.075"],
            "+T+E4": ["--set", "cp.face_margin=0.01"],
            "+T+E5": ["--start", "0.44", "0", "0.035"]}
for _sfx in ("N", "H"):
    for _name, _args in END_GAME.items():
        CONFIGS[f"O{_sfx}{_name}"] = CONFIGS[f"O{_sfx}+T"] + _args
        CONFIG_ENV[f"O{_sfx}{_name}"] = dict(CONFIG_ENV[f"O{_sfx}+T"])
        # + known-size anchoring (ovn_b2: ON+T+S well ahead of ON+T) -> ON/OH+T+S+E1..E5
        _sname = _name.replace("+T+", "+T+S+")
        CONFIGS[f"O{_sfx}{_sname}"] = CONFIGS[f"O{_sfx}+T+S"] + _args
        CONFIG_ENV[f"O{_sfx}{_sname}"] = dict(CONFIG_ENV[f"O{_sfx}+T+S"])


REAL_SCENES = ["pinpush_1134", "pinpush_1200", "pinpush_1214", "pinpush_1254"]
# 11-21 (2026-11-24, held-out check of cp.repos_eval_contact): the other distinct real scan-1 clusters (mean nearest-pin
# distance >= 2 cm to every earlier layout), never used for tuning
REAL_SCENES += ["pinpush_0853", "pinpush_1106", "pinpush_1142", "pinpush_1148", "pinpush_1216", "pinpush_1232",
                "pinpush_1244", "pinpush_1537", "pinpush_1757", "pinpush_1809", "pinpush_1905"]

# seeds 100-151 (opt-in, src-f1 2026-11-25): the other 52 real clusters with a fused wrist scan (6-10 pins), not in
# REAL_SCENES; for push-outcome data (high-level planner learning), not for held-out claims
EXTRA_SCENES = [
    "pinpush_0901", "pinpush_0908", "pinpush_0929", "pinpush_0931", "pinpush_0933", "pinpush_0937", "pinpush_0944",
    "pinpush_0946", "pinpush_0950", "pinpush_1016", "pinpush_1114", "pinpush_1150", "pinpush_1152", "pinpush_1217",
    "pinpush_1241", "pinpush_1257", "pinpush_1304", "pinpush_1310", "pinpush_1313", "pinpush_1321", "pinpush_1335",
    "pinpush_1345", "pinpush_1359", "pinpush_1420", "pinpush_1425", "pinpush_1540", "pinpush_1546", "pinpush_1549",
    "pinpush_1607", "pinpush_1611", "pinpush_1612", "pinpush_1619", "pinpush_1630", "pinpush_1635",
    "pinpush_1640_2", "pinpush_1647", "pinpush_1654", "pinpush_1658", "pinpush_1723", "pinpush_1724",
    "pinpush_1741", "pinpush_1742", "pinpush_1749", "pinpush_1754", "pinpush_1819", "pinpush_1826",
    "pinpush_1834_2", "pinpush_1837", "pinpush_1840", "pinpush_1842", "pinpush_1848", "pinpush_1852"]


def declutter_scene(s):
    """pin declutter scenes: seeds 0-5 = the src-eb held-out scenes (pin_lcs/heldout/scene<s>.json, 5 pins each),
    6 = the real zed_snap_1055 cluster (5 pins). Pin 0 = the slider, the rest PUSH_CLUTTER pins (22.6 g)."""
    if s >= 1000:   # generated pin piles (scripts/h1/scenes.py, 2026-12-09): scene s - 1000 of the saved file
        P = json.load(open(os.path.join(HERE, "..", "h1", "scenes", "generated.json")))["scenes"][str(s - 1000)]
    elif s >= 100:    # extra real clusters (EXTRA_SCENES)
        P = [q["pose"] for q in json.load(open(os.path.expanduser(
            f"~/ci_mpc_runs/real/mpc_free/{EXTRA_SCENES[s - 100]}/scan_1/pinsee/pins.json")))["pins"]]
    elif s >= 7:      # 7-10 (11-21: held-out real clusters, see REAL_SCENES): REAL clusters, fused wrist-scan poses (2026-11-18): 1134 (6), 1200 (6), 1214 (8), 1254 (8)
        run = REAL_SCENES[s - 7]
        P = [q["pose"] for q in json.load(open(os.path.expanduser(
            f"~/ci_mpc_runs/real/mpc_free/{run}/scan_1/pinsee/pins.json")))["pins"]]
    else:
        f = (os.path.expanduser(f"~/ci_mpc_runs/pin_lcs/heldout/scene{s}.json") if s < 6 else
             os.path.expanduser("~/ci_mpc_runs/real/pins/zed_snap_1055/pins.json"))
        P = json.load(open(f))["poses"]
    env = dict(PUSH_XY=f"{P[0][0]:.4f},{P[0][1]:.4f}", PUSH_YAW=f"{math.degrees(P[0][2]):.2f}",
               PUSH_CLUTTER=";".join(f"pin:{p[0]:.4f},{p[1]:.4f},{math.degrees(p[2]):.2f}:0.0226" for p in P[1:]))
    return [], env


def seed_extra(c, s):
    """(extra args, extra env) for config c, seed s: per-seed goal sets / clutter layouts."""
    c = SEED_ALIAS.get(c, c)
    if c.startswith("OS_"):          # S1 object set (2026-12-08): object_set_configs.py layouts
        return object_set_configs.seed_extra(c, s)
    if c.startswith("PD"):
        return declutter_scene(s)
    if c in ("D+far", "D+clutter", "D+clutterR", "D+clutterRA", "D+clutterM1", "D+clutterRxy"):
        env = {"PUSH_CLUTTER": clutter_tasks.env_string(clutter_tasks.layout(s))} if c != "D+far" else {}
        return clutter_tasks.goal_args(clutter_tasks.far_goals(s)), env
    return [], {}


# --- pin sorting (2026-11-17): C3+ pin push with the calibrated screwdriver (rod r 3.1 mm, tip 276.9 mm below fr3_hand =
# 279.9 below the flange, ruler-checked). Planner = the fake-robot V6 settings (scripts/real/pin_sweep.py): z_push 8 mm
# (tip ~5 mm), Q x100, progress 48, sample buffer 1.5 / clearance 1.2 cm, yaw tol 0.2; real runner limits (z 5 cm/s, hand
# yaw 0.6 rad/s; NOT the real 10 cm/s xy cap: the Isaac node has none) and the measured pin_tracker noise / rate / delay.
# planner model = the real runner's (pinpush preset): --mass 0.0226 --mu-ee 0.2 (first smoke run without them: planner
# mass 0.05 / mu_ee 0.42 vs the sim's 0.0226 / 0.2 -> C3 kept the pusher 2-16 mm off the pin, 1/8 goals)
PIN = DEFAULT + ["--object", "pin", "--mass", "0.0226", "--mu-ee", "0.2", "--ee-radius", "0.0031", "--pusher-offset", "0.1704", "--start", "0.38", "0", "0.03",
                 "--goals-from", "configs_pin", "--timeout", "90", "--set", "cp.z_push=0.008", "--set", "cp.w_Q=8000.0",
                 "--set", "cp.w_Q_pos=5000.0", "--set", "cp.repos_height=0.04", "--set", "cp.progress_loops=48",
                 "--set", "cp.buffer_distance=0.015", "--set", "cp.sample_clearance=0.012", "--set", "cp.ang_tol=0.2",
                 "--set", "cp.repos_speed=0.1", "--max-speed-z", "0.05", "--max-rot-speed", "0.6",
                 "--obs-pos-std", "0.0007", "--obs-yaw-std", "0.0175", "--obs-latency", "0.05", "--obs-rate", "9"]
PIN_ENV = dict(P20H, PUSH_PUSHER="rod", PUSH_OBJECT="pin", PUSH_MASS="0.0226", PUSH_MU="0.46,0.2",
               PUSH_ROD="0.0031,0.12,0.2769", PUSH_XY="0.5,0", PUSH_YAW="0")
CONFIGS["P+pin"], CONFIG_ENV["P+pin"] = PIN, PIN_ENV
CONFIGS["P+pinHO"], CONFIG_ENV["P+pinHO"] = PIN + ["--goals-from", "configs_pin_ho"], PIN_ENV
# repositioning levers (2026-11-17 night): smoke P+pin (mass / mu fixed) reached +x straight from the start but C3 kept
# the pusher off the pin on most other goals (re-approach needed; real pinpush_1646 re-approached for 80 s). One lever each.
CONFIGS["P+pin_buf05"], CONFIG_ENV["P+pin_buf05"] = PIN + ["--set", "cp.buffer_distance=0.005"], PIN_ENV
CONFIGS["P+pin_clr06"], CONFIG_ENV["P+pin_clr06"] = PIN + ["--set", "cp.sample_clearance=0.006"], PIN_ENV
CONFIGS["P+pin_Q20"], CONFIG_ENV["P+pin_Q20"] = PIN + ["--set", "cp.w_Q=1600.0", "--set", "cp.w_Q_pos=1000.0"], PIN_ENV
CONFIGS["P+pin_prog96"], CONFIG_ENV["P+pin_prog96"] = PIN + ["--set", "cp.progress_loops=96"], PIN_ENV
CONFIGS["P+pin_samp8"], CONFIG_ENV["P+pin_samp8"] = PIN + ["--samples", "8"], PIN_ENV
# fake sweep winner (held-out 21/24 vs V6 17/24): progress_loops 32
CONFIGS["P+pin_prog32"], CONFIG_ENV["P+pin_prog32"] = PIN + ["--set", "cp.progress_loops=32"], PIN_ENV
# pin DECLUTTER in Isaac (2026-11-17, user: "build the Isaac declutter scene"): 5 free pins (seed = scene, declutter_scene),
# push_c3plus --declutter: high-level planner (declutter.plan_push from the true poses) -> C3+ pushes the chosen pin with
# the screwdriver rod -> re-plan, no resets, until every pin is graspable (8 pushes / 900 s sim max). Neighbours are
# real bodies (knocked = knocked); the planner sees only the pushed pin (as the real runner).
PD = PIN + ["--declutter", "8"]
CONFIGS["PD"], CONFIG_ENV["PD"] = PD, PIN_ENV
CONFIGS["PD32"], CONFIG_ENV["PD32"] = PD + ["--set", "cp.progress_loops=32"], PIN_ENV
CONFIGS["PD32c"], CONFIG_ENV["PD32c"] = PD + ["--set", "cp.progress_loops=32", "--declutter-select", "centroid"], PIN_ENV
# 2026-11-18 real-robot learnings, one lever per step (each config = the previous + one change):
#  G   : today's GRASP RULE (12 mm margin, head only; declutter.py default) - last night's PD runs used the runner default
#        --grasp-margin 0.004 with shank grasps, i.e. a much looser "graspable"
#  Gh  : + touch-down samples on the square head only (cp.sample_parts, pinpush_1134: shank contacts moved the pin < 2 mm)
#  Ghk : + neighbour pins as sampler obstacles at TRUE size (obs_r_min / obstacle_clearance 4 mm, not in the LCS)
#  Ghk8: + admm 8 (ROOT CAUSE pinpush_1214: admm 3 leaves ground complementarity unconverged, the plan "propels" the pin
#        without contact in 98 % of plans; 8 rounds: 4 %) + 2 eval workers to keep the cycle time
#  Ghk8b: + closer touch-downs (buffer 10 mm, clearance 8 mm; converged C3 does not commit to contact from 15 mm)
PDG = PD + ["--set", "cp.progress_loops=32", "--grasp-margin", "0.012"]
LADDER = [("G", []),
          ("Gh", ["--set", "cp.sample_parts=(0,)"]),
          ("Ghk", ["--clutter-aware", "--obs-r-min", "0.004", "--set", "cp.obstacle_clearance=0.004",
                   "--set", "pp.n_obstacle=0"]),
          ("Ghk8", ["--admm", "8", "--set", "cp.eval_workers=2"]),
          ("Ghk8b", ["--set", "cp.buffer_distance=0.010", "--set", "cp.sample_clearance=0.008"])]
_acc = list(PDG)
for _name, _extra in LADDER:
    _acc = _acc + _extra
    CONFIGS["PD" + _name], CONFIG_ENV["PD" + _name] = list(_acc), PIN_ENV
# the root-cause lever alone on top of the current rules (is admm 8 the main effect, or the obstacles / head samples?)
CONFIGS["PDG8"], CONFIG_ENV["PDG8"] = PDG + ["--admm", "8", "--set", "cp.eval_workers=2"], PIN_ENV
# after the PDGhk8b smoke (scene 7: 0/8 pushes reached, viol 2.2, 16 repos/push - converged C3 no longer commits to
# contact): the middle ground (offline replay admm 5-6: 8-17 % phantom plans, real-contact travel 2.5-8.4 mm) and admm 8
# with the closer touch-downs only (is the buffer what lets converged C3 reach contact?)
CONFIGS["PDG5"], CONFIG_ENV["PDG5"] = PDG + ["--admm", "5", "--set", "cp.eval_workers=2"], PIN_ENV
# declutter cost (user: grasp position over orientation; slight spin penalty): position-only, spin q 0.005, tip-velocity
# q 3, N 12 - offline real pushes now beat no push by 11-19 % (pose cost: they lost by +109 %)
CONFIGS["PDGc"], CONFIG_ENV["PDGc"] = PDG + ["--declutter-cost"], PIN_ENV
CONFIGS["PDGc8"], CONFIG_ENV["PDGc8"] = PDG + ["--declutter-cost", "--admm", "8", "--set", "cp.eval_workers=2"], PIN_ENV
# executor ablation (2026-11-19): PDGc8's loop + planner, the push executed by a classical line pusher instead of C3+
# (reference: is the miss C3+'s or the task's?)
CONFIGS["PDGc8L"], CONFIG_ENV["PDGc8L"] = CONFIGS["PDGc8"] + ["--executor", "line"], PIN_ENV
# progress-rule sweep (2026-11-19): 99 % of PDGc8's repositions (1248/1262, 18 per push) came from the progress rule
# (no 50 % cost drop in 32 solves ~2.2 s) -> commit longer / ask less
CONFIGS["PDGc8d2"], CONFIG_ENV["PDGc8d2"] = CONFIGS["PDGc8"] + ["--set", "cp.progress_drop=0.2"], PIN_ENV
CONFIGS["PDGc8p64"], CONFIG_ENV["PDGc8p64"] = CONFIGS["PDGc8"] + ["--set", "cp.progress_loops=64"], PIN_ENV
CONFIGS["PDGc8d1p64"], CONFIG_ENV["PDGc8d1p64"] = CONFIGS["PDGc8"] + ["--set", "cp.progress_drop=0.1",
                                                                    "--set", "cp.progress_loops=64"], PIN_ENV
# push force from the observed pin motion (src-f1 2026-11-20, ForceAdapt; no object mass) and the two rogue-push safety
# checks (hold on unconverged C3 plans; stop when the pin moves 2 cm away from its best goal error), each vs PDGc8d1p64
CONFIGS["PDGffa"], CONFIG_ENV["PDGffa"] = CONFIGS["PDGc8d1p64"] + ["--ff-adapt", "on"], PIN_ENV
CONFIGS["PDGsafe"], CONFIG_ENV["PDGsafe"] = CONFIGS["PDGc8d1p64"] + ["--conv-gate", "on", "--away-stop", "0.02"], PIN_ENV
# nominal planner mass (2026-11-23, src-40132): DAIRLab's Push Anything controller models every "anything" object at
# 1.0 kg; on their own Push-T (pa_pusht.py) the planned pusher path drops from ~52 to ~3.6 mm per horizon at the pin's
# 22.6 g. --mass is the PLANNER's model only; the Isaac pin stays PUSH_MASS 0.0226. One lever each vs PDGc8d1p64 / PDGffa.
CONFIGS["PDGM1"], CONFIG_ENV["PDGM1"] = CONFIGS["PDGc8d1p64"] + ["--mass", "1.0"], PIN_ENV
CONFIGS["PDGffaM1"], CONFIG_ENV["PDGffaM1"] = CONFIGS["PDGffa"] + ["--mass", "1.0"], PIN_ENV
# multi-object C3+ (Push Anything multi LCS, 2026-11-23 user: neighbour awareness): the nearest other pin as a free body
# in the planner state; never closed-loop tested (11-19 offline: unconverged, phantom neighbour motion). One lever vs PDGffa.
CONFIGS["PDGffaMulti"], CONFIG_ENV["PDGffaMulti"] = CONFIGS["PDGffa"] + ["--multi", "1"], PIN_ENV
# quasi-dynamic C3+ planner model (src-f1 2026-11-21, lcs.py PlannerParams.quasi_dynamic: pusher impedance, no object
# inertia carried; u = commanded displacement); same ADMM 8 as the base
# robot stack of 2026-11-23 (src-f1): cma1 learned values (ForceAdapt up 2.5 / v_hi 25 mm/s, commitment), C3+ picks the
# first contact (start_repos), planned-pin-motion executor (+ unpushable-candidate filter, measured-z descent check),
# ForceAdapt on believed contact along the normal; progress window ~8 s at Isaac's ~0.1 s replanning = 80 loops
CONFIGS["PDGexec"], CONFIG_ENV["PDGexec"] = CONFIGS["PDGffa"] + [
    "--set", "cp.progress_loops=80", "--set", "cp.c3_to_repos_frac=0.9", "--set", "cp.repos_to_repos_frac_pos=0.9",
    "--set", "cp.c3_min_clearance=0.003", "--set", "cp.start_repos=True", "--set", "cp.exec_pin_motion=True",
    "--set", "cp.c3_vertical_first=0.002", "--set", "cp.repos_target_check=True", "--set", "cp.repos_vertical_descent=True",   # descent guards: opt-in since 2026-11-23 21:50 (night1); c3_z_measured dropped (push_env: alone 56 vs 94 % reached)
    "--ffa", "up=2.5", "--ffa", "v_hi=0.025", "--ffa", "gap=0.0015", "--ffa", "normal_dir=1"], PIN_ENV
# problem 2 (src-f1 2026-11-24): designed approach on the lean baseline; parameters DERIVED (approach.derive) from
# Isaac's measured conditions: obs noise 0.7 mm, no tool error, t_detect 0.15 s
CONFIGS["PDGapp"], CONFIG_ENV["PDGapp"] = CONFIGS["PDGffa"] + [
    "--set", "cp.start_repos=True", "--set", "cp.approach_designed=True", "--set", "cp.repos_vertical_descent=True", "--set", "cp.standoff_clear=0.00297", "--set", "cp.standoff_dist=0.00297", "--set", "cp.approach_gap=0.00099", "--set", "cp.approach_speed=0.00660", "--set", "cp.approach_cone=0.00000"], PIN_ENV
CONFIGS["PDGqd"], CONFIG_ENV["PDGqd"] = CONFIGS["PDGc8d1p64"] + ["--set", "pp.quasi_dynamic=True"], PIN_ENV
# problem 1 (2026-11-24, docs/research/propulsion_artifact_proof.md): honest C3+ = no table complementarity (limit-surface
# mobility) + plan states = exact rollout of the plan's inputs. One lever vs PDGc8d1p64 / PDGffa (ADMM 8 as there).
LS_SETS = ["--set", "pp.quasi_dynamic=True", "--set", "pp.ground_model=limit_surface", "--set", "pp.ls_v_nom=0.1",
           "--set", "c3.x_from_rollout=True"]
CONFIGS["PDGls"], CONFIG_ENV["PDGls"] = CONFIGS["PDGc8d1p64"] + LS_SETS, PIN_ENV
CONFIGS["PDGlsffa"], CONFIG_ENV["PDGlsffa"] = CONFIGS["PDGffa"] + LS_SETS, PIN_ENV
# problem 2 x problem 1 (src-f1 11-24): designed approach on the HONEST stack (PDGls, no ForceAdapt); push_env with
# Isaac settings: PDGls 100 % 22 s repos 2.8 vs this 100 % 12 s repos 2.2
CONFIGS["PDGappls"], CONFIG_ENV["PDGappls"] = CONFIGS["PDGls"] + [
    "--set", "cp.start_repos=True", "--set", "cp.approach_designed=True", "--set", "cp.repos_vertical_descent=True", "--set", "cp.standoff_clear=0.00297", "--set", "cp.standoff_dist=0.00297", "--set", "cp.approach_gap=0.00099", "--set", "cp.approach_speed=0.00660", "--set", "cp.approach_cone=0.00000"], PIN_ENV
# harness fix (2026-11-24, hab1 s8): joint-limit-aware hand yaw on repositioning (push_c3plus --yaw-q7-guard); the robot
# runner never re-yaws a tool tip on repos. "G" = the same config with the guard on.
# Push Anything's own recipe on the pin task (user 11-24: compare PDGls with Push Anything, no ForceAdapt): every object
# modelled at 1 kg, ADMM 3, rho_scale 3, N 7 (runner defaults), the planned contact force sent as feed-forward; same task
# cost (--declutter-cost) and loop as PDGc8d1p64 / PDGls.
CONFIGS["PDGpa"], CONFIG_ENV["PDGpa"] = PDG + ["--declutter-cost", "--set", "cp.eval_workers=2", "--mass", "1.0",
                                               "--set", "c3.rho_scale=3.0", "--ff-force", "on"], PIN_ENV
# repos candidates scored in contact (ci-mpc-45 11-24, robot honest runs: out-of-contact candidate costs are flat ->
# tip lands in front / beside 70-87 % near the pin): candidates within 30 mm scored with the tip 1 mm into the face
CONFIGS["PDGlsRC"], CONFIG_ENV["PDGlsRC"] = CONFIGS["PDGls"] + ["--set", "cp.repos_eval_contact=0.001"], PIN_ENV
# + the current tip scored in contact too (ci-mpc-45 11-25, rc_held: RC's 'cheaper sample' switches 2.9-3.0 per push vs
# 0.1 without RC, from comparing a candidate in contact with the current tip out of contact)
CONFIGS["PDGlsRCC"], CONFIG_ENV["PDGlsRCC"] = CONFIGS["PDGlsRC"] + ["--set", "cp.repos_eval_contact_curr=True"], PIN_ENV
# + the learned candidate-selection preference for spots BEHIND the pin only (src-f1 11-25: pol4 CMA learned side_cos > 0 in
# both its final mean and best gen; alone on top of the hand rules, push_env held-out 14 x 8 CRN: cost -9.1 [-16.1, -2.0],
# success 66 -> 81 %, repos/push 1.5 -> 3.9). policy_c / policy_r = the hand rules (equivalence 16/16), policy_s =
# (side_cos 1.26, gap 0, travel 0): a candidate behind (cos +1) costs x 0.28, in front (cos -1) x 3.5
SIDE = ["--set", "cp.policy_c=(-1.0,2.0,2.0,2.0,0.0,0.0,0.0,0.0,0.0,0.0)", "--set", "cp.policy_r=(-1.0,2.0,0.0,0.0,0.0,0.0)",
        "--set", "cp.policy_s=(1.26,0.0,0.0)"]
CONFIGS["PDGlsRCside"], CONFIG_ENV["PDGlsRCside"] = CONFIGS["PDGlsRC"] + SIDE, PIN_ENV
# ADMM 16 on the robot stack (2026-11-26 c3_replay.sensitivity: at the robot's slow approach states ADMM 8 is unconverged,
# spurious contact, ~no motion; 16 / 32 give a fast free approach; closed-loop push_env A/B neutral for the honest stack)
CONFIGS["PDGlsRCsideA16"], CONFIG_ENV["PDGlsRCsideA16"] = CONFIGS["PDGlsRCside"] + ["--admm", "16"], PIN_ENV
# convergence-based ADMM stop (C3Options admm_tol, 48ba04e): at the robot's slow states tol 1 stops at a median 17 rounds
CONFIGS["PDGlsRCsideTOL1"], CONFIG_ENV["PDGlsRCsideTOL1"] = CONFIGS["PDGlsRCside"] + [
    "--set", "c3.admm_tol=1.0", "--set", "c3.admm_iter=32"], PIN_ENV
# the robot's ACTUAL pinpush stack (2026-11-25 runs 1842 / 1848: no --declutter-cost -> N 7, default cost; honest pp sets):
# PDGlsRCside has --declutter-cost (N 12 position cost), so the A16 / TOL1 Isaac batches tested a different stack
_RN7 = [x for x in CONFIGS["PDGlsRCside"] if x != "--declutter-cost"]
CONFIGS["PDGlsRCsideN7"], CONFIG_ENV["PDGlsRCsideN7"] = _RN7, PIN_ENV
CONFIGS["PDGlsRCsideN7A16"], CONFIG_ENV["PDGlsRCsideN7A16"] = _RN7 + ["--admm", "16"], PIN_ENV
# LCS scaling single levers (src-pa 2026-11-26, DAIRLab analysis: scale s ∝ mass -> ADMM weights ∝ 1/m^2; the pin is
# ~1900x stiffer than their 1 kg model, so plans never drive the pusher forward). Robot default N7A16 + one lever each.
CONFIGS["PDGlsRCsideN7A16NOSC"], CONFIG_ENV["PDGlsRCsideN7A16NOSC"] = _RN7 + ["--admm", "16", "--set", "c3.scale_lcs=False"], PIN_ENV
CONFIGS["PDGlsRCsideN7A16FIX"], CONFIG_ENV["PDGlsRCsideN7A16FIX"] = _RN7 + ["--admm", "16", "--set", "c3.scale_fixed=0.043"], PIN_ENV
# PLAIN C3+ (lambda for the ground contacts kept, as DAIRLab): the robot default N7A16 with ONLY the four LS_SETS
# overrides removed (dynamic model, ground friction cones in the complementarity, x from the QP) -> the formulation
# whose propulsion artefact the DAIRLab analysis is about; + the LCS-scaling levers (src-pa 2026-11-26).
def _drop_sets(args, sets):
    drop = {sets[i + 1] for i in range(0, len(sets), 2)}
    out, i = [], 0
    while i < len(args):
        if args[i] == "--set" and i + 1 < len(args) and args[i + 1] in drop:
            i += 2
            continue
        out.append(args[i])
        i += 1
    return out
_C3N7 = _drop_sets(_RN7, LS_SETS)
assert len(_RN7) - len(_C3N7) == len(LS_SETS)
CONFIGS["PDGc3pN7A16"], CONFIG_ENV["PDGc3pN7A16"] = _C3N7 + ["--admm", "16"], PIN_ENV
CONFIGS["PDGc3pN7A16FIX"], CONFIG_ENV["PDGc3pN7A16FIX"] = _C3N7 + ["--admm", "16", "--set", "c3.scale_fixed=0.043"], PIN_ENV
CONFIGS["PDGc3pN7A16NOSC"], CONFIG_ENV["PDGc3pN7A16NOSC"] = _C3N7 + ["--admm", "16", "--set", "c3.scale_lcs=False"], PIN_ENV
# scale_fixed sweep around the FIX baseline (src-pa 2026-11-27): one step down / up (x0.5 / x2)
CONFIGS["PDGc3pN7A16FIX02"], CONFIG_ENV["PDGc3pN7A16FIX02"] = _C3N7 + ["--admm", "16", "--set", "c3.scale_fixed=0.02"], PIN_ENV
CONFIGS["PDGc3pN7A16FIX09"], CONFIG_ENV["PDGc3pN7A16FIX09"] = _C3N7 + ["--admm", "16", "--set", "c3.scale_fixed=0.09"], PIN_ENV
# propulsion levers on top of FIX (src-pa 2026-11-30, PROGRESS ~19:00): push-line contact candidate in the sampler;
# lam >= 0 in the ADMM QP (no pulling tip edges -> more than one carrying edge for the final-QP lock)
_FIX = _C3N7 + ["--admm", "16", "--set", "c3.scale_fixed=0.043"]
CONFIGS["PDGc3pN7A16FIXNN"], CONFIG_ENV["PDGc3pN7A16FIXNN"] = _FIX + ["--set", "c3.lam_nonneg=True"], PIN_ENV
# FIX without the learned "prefer behind" candidate weight (src-pa 2026-12-01): policy_s (1.26, 0, 0) came from the
# pol4 CMA on the honest LS stack, ADMM 8, PER-MASS LCS scale, in push_env (failed calibration); never trained or
# tested on FIX. One lever: does FIX still need it? policy_c / policy_r stay (they equal the hand rules).
CONFIGS["PDGc3pN7A16FIXNOS"], CONFIG_ENV["PDGc3pN7A16FIXNOS"] = _FIX + ["--set", "cp.policy_s=()"], PIN_ENV
# MULTI-OBJECT C3+ on FIX (src-pa 2026-12-01, scripts/sim/multi_pin/scale_multi.py at the 1345 push start): with the fixed
# scale the 2-body ADMM converges (ADMM 16 viol 0.54 vs single 0.58; per-mass: 26.7 at ADMM 8, QP failure at 16) and the
# pin is planned forward (17 vs -5 mm). Phantom neighbour motion remains in the plan (12.6 mm, exact rollout 1.5 mm).
# Arm 1 = Push Anything defaults (nearest neighbour in the LCS, uniform object sampling, no stay cost);
# arm 2 = + neighbour x, y held with the pushed pin's position weight (extra_stay 1).
CONFIGS["PDGc3pN7A16FIXM1"], CONFIG_ENV["PDGc3pN7A16FIXM1"] = _FIX + ["--multi", "1"], PIN_ENV
CONFIGS["PDGc3pN7A16FIXM1S"], CONFIG_ENV["PDGc3pN7A16FIXM1S"] = _FIX + ["--multi", "1", "--set", "cp.extra_stay=1.0"], PIN_ENV
# robot pinpush_0941 (2026-12-01): with uniform object sampling C3 spent ~70 s at the goal-less neighbour -> contacts on
# the pushed pin only (the neighbour stays in the LCS).
CONFIGS["PDGc3pN7A16FIXM1P"], CONFIG_ENV["PDGc3pN7A16FIXM1P"] = _FIX + ["--multi", "1", "--set", "cp.sample_objects=primary"], PIN_ENV
# PUSH ANYTHING EXACTLY + corrected LCS scale (user 2026-12-01: "same as Push Anything, only s adjusted"). Every planner
# weight / solver / switching / sampling value back to DAIRLab's anything params (= ControllerParams / C3Options
# defaults): Q 80 / 50 (was x100), w_G x1 (was --g-scale 0.1), ADMM 3, rho 3, progress 0.5 / 16, buffer 35 / clearance
# 27 mm, repos height 0.1064 / speed 0.18, no learned policies, no repos_eval_contact, all faces. KEPT (physics / task /
# safety, not planner tuning): pin geometry + 22.6 g, mu_ee 0.2, z_push 8 mm (pin height), goal tolerances, workspace
# radius, perception noise model, declutter loop. + c3.scale_fixed=0.043.
# Sampling distances = PA's SURFACE gaps (their 27 / 35 mm are pusher-centre distances with a 19.5 mm sphere ->
# 7.5 / 15.5 mm) + our tip radius 3.06 mm -> clearance 10.6 / buffer 18.6 mm, one rule for every object (2026-12-01).
_PAS = ["--admm", "3", "--g-scale", "1.0", "--set", "c3.rho_scale=3.0", "--set", "cp.w_Q=80.0", "--set", "cp.w_Q_pos=50.0",
        "--set", "cp.progress_drop=0.5", "--set", "cp.progress_loops=16", "--set", "cp.buffer_distance=0.0186",
        "--set", "cp.sample_clearance=0.0106", "--set", "cp.repos_height=0.1064", "--set", "cp.repos_speed=0.18",
        "--set", "cp.repos_eval_contact=-1.0", "--set", "cp.policy_c=()", "--set", "cp.policy_r=()", "--set", "cp.policy_s=()",
        "--set", "cp.sample_parts=()", "--set", "c3.scale_fixed=0.043"]
CONFIGS["PDGc3pPAS"], CONFIG_ENV["PDGc3pPAS"] = _C3N7 + _PAS, PIN_ENV
# PASs0 (2026-12-04, user: "1:1 comparison with PA's 3 ADMM rounds"): PAS with PA's own per-mass s rule
# (scale_fixed 0 -> s = ||A||/||D|| from the true 22.6 g pin, 9.7e-4). PAS vs PASs0 = the 11-26 A/B (9/166 vs 80/114 at
# 16 rounds and our tuned weights) repeated with PA's released planner settings; only s differs.
CONFIGS["PDGc3pPASs0"], CONFIG_ENV["PDGc3pPASs0"] = _C3N7 + _PAS + ["--set", "c3.scale_fixed=0.0"], PIN_ENV
# multi-object Push Anything + s (user 2026-12-01: "multi object"): PA's multi-object model = nearest neighbour in the LCS,
# uniform object sampling, every object with a goal at the same weight (our neighbours' goal = their current pose ->
# extra_stay 1), object-object mu 0.3 (PA mu_per_pair_type; ours had mu_oo 0 -> mu_ground 0.46), u_lam_oo 0.5 (default).
# Sampling: PA samples only objects NOT on target (generate_samples.cc) -> neighbours whose goal is their pose are not
# sampled = sample_objects primary.
CONFIGS["PDGc3pPASM1"], CONFIG_ENV["PDGc3pPASM1"] = _C3N7 + _PAS + ["--multi", "1", "--set", "cp.extra_stay=1.0",
                                                                    "--set", "pp.mu_oo=0.3", "--set", "cp.sample_objects=primary"], PIN_ENV
# ROBOT-MATCHED Push Anything + s (user 2026-12-01: "Isaac must run the robot setup"): the robot runner's extra settings on
# top of PAS / PASM1 (pinpush_1352 summary planner_sets / args): the other pins as sampler obstacles (clutter-aware, disc
# r_min 4 mm, not LCS walls: pp.n_obstacle 0, obstacle_clearance -1 = PA convention), neighbour guard 1.5 mm, graspable
# stop, timeout 120 s, pos_tol 5 mm, yaw_symmetry 2 pi, the robot workspace box; multi: neighbours frozen at the push start
# (scan poses, untracked). Not matched: perception (wrist tracker vs obs noise 0.7 mm).
_ROBOT = ["--clutter-aware", "--obs-r-min", "0.004", "--set", "pp.n_obstacle=0", "--set", "cp.obstacle_clearance=-1.0",
          "--neighbour-guard", "0.0015", "--stop-graspable", "--timeout", "120", "--set", "cp.pos_tol=0.005",
          "--set", "cp.yaw_symmetry=6.283185307179586", "--set", "cp.ws_lo=(0.22,-0.38)", "--set", "cp.ws_hi=(0.78,0.38)"]
# planning latency as measured on the robot (--min-plan-latency, sim s): single 0.10 (pinpush_1225), multi 0.30 (1352)
CONFIGS["PDGc3pPASR"], CONFIG_ENV["PDGc3pPASR"] = CONFIGS["PDGc3pPAS"] + _ROBOT + ["--min-plan-latency", "0.10"], PIN_ENV
CONFIGS["PDGc3pPASM1R"], CONFIG_ENV["PDGc3pPASM1R"] = (CONFIGS["PDGc3pPASM1"] + _ROBOT +
                                                       ["--multi-static", "--min-plan-latency", "0.30"], PIN_ENV)
# + the learned "prefer behind" candidate weight (Isaac NOS A/B 2026-12-01: without it FIX finished 27 vs 49 / 62 scenes;
# robot 1438 / 1352: PA + s ranked spots in front cheaper). Multi-object first (user focus).
CONFIGS["PDGc3pPASM1RS"], CONFIG_ENV["PDGc3pPASM1RS"] = CONFIGS["PDGc3pPASM1R"] + ["--set", "cp.policy_s=(1.26,0.0,0.0)"], PIN_ENV
# + object-object pairs seeded at their measured gap (c3.seed_oo, 2026-12-01; 1604: knot-1 forecast toward the neighbour)
CONFIGS["PDGc3pPASM1RSO"], CONFIG_ENV["PDGc3pPASM1RSO"] = CONFIGS["PDGc3pPASM1RS"] + ["--set", "c3.seed_oo=True"], PIN_ENV
# + clearance to every pin from OUR pose error instead of PA's 7.5 mm surface gap (user 2026-12-01: 10.6 mm is too far in
# clutter): tip radius 3.04 + 3 sigma relative pose error 4.4 mm (approach.py) = 7.5 mm centre; behind-the-pin samples
# +25-50 % on the 1225 / 1438 / 1626 / 1643_2 states (docs/research/push_anything_on_pins.md, row 2).
CONFIGS["PDGc3pPASM1RSOC"], CONFIG_ENV["PDGc3pPASM1RSOC"] = CONFIGS["PDGc3pPASM1RSO"] + ["--set", "cp.sample_clearance=0.0075"], PIN_ENV
# + landing distance from the same pose-error rule: tip surface 5 mm (>= 3 sigma 4.4 mm) from the pushed pin, centre 8 mm
# (PA: 15.5 mm surface gap for their sphere). 1524: plans reaching the real pin 80 % when C3 starts 0-6 mm away vs 3-26 %
# beyond 6 mm; behind-the-pin samples 1643_2 98 -> 129, 1626 44 -> 110, 1225 93 -> 122, 1438 133 -> 117.
CONFIGS["PDGc3pPASM1RSOCL"], CONFIG_ENV["PDGc3pPASM1RSOCL"] = CONFIGS["PDGc3pPASM1RSOC"] + ["--set", "cp.buffer_distance=0.008"], PIN_ENV
# PUSH ANYTHING'S EXACT OBJECT MODEL (2026-12-01): PA plans every object as 1 kg with I diag(0.003, 0.003, 0.006)
# (*_controller.sdf) although its simulated objects weigh 0.05 kg (I_zz 0.9-2.0e-4); with that model its own per-mass s
# rule applies (scale_fixed off). Robot-matched multi, pose-error clearance / landing (7.5 / 8 mm), no policy_s, no
# seed_oo. Replays: forecast toward the goal (knot-1 cos +0.84..+1.00 vs -0.5), planned tip +2..+17 mm, real-pin reach
# 1459 p5 0 -> 100 %, p6 20 -> 70 %, 1604 p1 20 -> 40 %. The modelled neighbours get the same model (push_c3plus obj_model).
CONFIGS["PDGc3pPAMR"], CONFIG_ENV["PDGc3pPAMR"] = (CONFIGS["PDGc3pPASM1R"] + ["--set", "pp.m_obj=1.0", "--set", "pp.inertia=(0.003,0.003,0.006)",
                                                   "--set", "c3.scale_fixed=0.0", "--set", "cp.sample_clearance=0.0075",
                                                   "--set", "cp.buffer_distance=0.008"], PIN_ENV)
# s window in closed loop (2026-12-01, docs/research/s_sweep_2026-12-01.txt): replays put the 1 kg / PA model's
# knot-1 forecast jump at 1-3 mm for s <= 0.13 and 9-19 mm at s 1.49 (PA's own per-mass value); small s plans pull
# the tip back. Same PA model, s fixed:
for _s in ("0.043", "0.13", "0.4"):
    CONFIGS["PDGc3pPAMRs" + _s.replace("0.", "")], CONFIG_ENV["PDGc3pPAMRs" + _s.replace("0.", "")] = \
        CONFIGS["PDGc3pPAMR"] + ["--set", "c3.scale_fixed=" + _s], PIN_ENV
# R1844 = the robot setting of pinpush_1844 (2026-12-01; 33 / 46 robot pushes over 8 runs): PASM1RSOCL + reach check on
# samples + vertical descent. S1 of docs/research/sim_validation_plan_2026-12-01.md: closed-loop s window.
# The reach map (*.npz) is not synced to Euler (run_batch.sh excludes *.npz), so reach_margin() was +inf there and every
# reach check a no-op; R1844 points DECLUTTER_REACH_MAP at the repo copy, else at a copy in the runs data dir
# (Euler: $SCRATCH/isaac_runs/data, = ~/ci_mpc_runs in the container). Only these arms: the default path stays absent on
# Euler, so all other arms keep running without the map.
_RMAP = os.path.join(ROOT, "ci_mpc_planner", "config", "reach_map_pin.npz")
_RMAP = _RMAP if os.path.exists(_RMAP) else os.path.expanduser("~/ci_mpc_runs/reach_map_pin.npz")
R1844_ENV = dict(PIN_ENV, DECLUTTER_REACH_MAP=_RMAP)
CONFIGS["PDGc3pR1844"], CONFIG_ENV["PDGc3pR1844"] = (CONFIGS["PDGc3pPASM1RSOCL"] + ["--set", "cp.reach_min=0.15",
                                                     "--set", "cp.c3_vertical_first=0.002"], R1844_ENV)
for _s in ("0.005", "0.015", "0.13", "0.4", "1.49"):
    _k = "PDGc3pR1844s" + _s.replace(".", "")
    CONFIGS[_k], CONFIG_ENV[_k] = CONFIGS["PDGc3pR1844"] + ["--set", "c3.scale_fixed=" + _s], R1844_ENV
# TWO-SCALE RULE (2026-12-07, paper C3; c3.scale_eta): forces lam at the per-mass heuristic s_lam = ||A|| / ||D||, gap
# variables eta at a constant s_eta. Same released weights / 3 rounds / sampling as the R1844 s window:
#   R1844s0 = heuristic s for both (the per-mass rule), R1844eX = two-scale with s_eta X. Offline: the plan's tip / pin
#   path changes <= 0.54 mm over a 5 g .. 1 kg model (heuristic 21 mm, s 0.043 19 mm, s 0.4 5 mm).
# M1 = the same arms with a 1 kg planner model of the same pin (--mass is the planner's model; the Isaac pin stays 22.6 g).
CONFIGS["PDGc3pR1844s0"], CONFIG_ENV["PDGc3pR1844s0"] = CONFIGS["PDGc3pR1844"] + ["--set", "c3.scale_fixed=0.0"], R1844_ENV
for _s in ("0.015", "0.043", "0.13", "0.4", "1.49"):
    _k = "PDGc3pR1844e" + _s.replace(".", "")
    CONFIGS[_k], CONFIG_ENV[_k] = CONFIGS["PDGc3pR1844s0"] + ["--set", "c3.scale_eta=" + _s], R1844_ENV
# ablation: projection compensated (c3.scale_eta_comp, U_lam x (s_lam / s_eta)^2): only the G weights see two scales
CONFIGS["PDGc3pR1844e04C"], CONFIG_ENV["PDGc3pR1844e04C"] = CONFIGS["PDGc3pR1844e04"] + ["--set", "c3.scale_eta_comp=True"], R1844_ENV
for _k in [k for k in list(CONFIGS) if k.startswith("PDGc3pR1844s") or k.startswith("PDGc3pR1844e")]:
    CONFIGS[_k.replace("R1844", "R1844M1")], CONFIG_ENV[_k.replace("R1844", "R1844M1")] = CONFIGS[_k] + ["--mass", "1.0"], R1844_ENV
# M1 caveat (12-08): --mass models only the TARGET at 1 kg; the modelled neighbour keeps its own 22.6 g (push_c3plus
# clutter geoms), so M1 = a 1 kg pin among 22.6 g neighbours. A1 = EVERY object at 1 kg: an explicit pp.inertia (the
# pin's geometric inertia at 1 kg) makes push_c3plus model all objects with it (obj_model), as PAMR does.
_A1 = ["--mass", "1.0", "--set", "pp.inertia=(0.0000143980,0.000128716,0.000128716)"]
for _k in ("PDGc3pR1844s0", "PDGc3pR1844s04", "PDGc3pR1844e013", "PDGc3pR1844e04", "PDGc3pR1844e149"):
    CONFIGS[_k.replace("R1844", "R1844A1")], CONFIG_ENV[_k.replace("R1844", "R1844A1")] = CONFIGS[_k] + _A1, R1844_ENV
# s_eta one step above the 22.6 g sweep's best (1.49)
CONFIGS["PDGc3pR1844e447"], CONFIG_ENV["PDGc3pR1844e447"] = CONFIGS["PDGc3pR1844s0"] + ["--set", "c3.scale_eta=4.47"], R1844_ENV
# H1 family (2026-12-09, S1 rebuild): the R1844 base (released weights, 3 ADMM rounds, our sampling, reach map) under
# --protocol h1 (attempt = one planner goal; success = true pose within 5 mm AND 0.1 rad within 90 s; no graspable
# stop / neighbour guard; push_c3plus.py). ONLY the scaling differs between the arms:
#   PDH1p      part scale s = ||A|| / ||D|| from the true mass (c3.scale_fixed = 0)
#   PDH1s<v>   fixed s = v for lam and eta
#   PDH1e<v>   two-scale: lam at the part scale, eta at c_eta = v (c3.scale_eta)
# cp.ang_tol 0.1: the controller's own goal tolerance follows the criterion (it only decides when C3+ holds).
H1_FLAGS = ["--protocol", "h1", "--set", "cp.ang_tol=0.1", "--artifact-travel"]
H1_S = ["0.005", "0.015", "0.043", "0.13", "0.4", "1.49", "0.075", "0.23", "0.7", "0.27", "0.6", "0.9", "2.6", "4.47"]
H1_E = ["0.043", "0.13", "0.4", "1.49", "4.47", "0.23", "0.7", "2.6"]
CONFIGS["PDH1p"], CONFIG_ENV["PDH1p"] = CONFIGS["PDGc3pR1844s0"] + H1_FLAGS, R1844_ENV
for _s in H1_S:
    CONFIGS["PDH1s" + _s.replace(".", "")], CONFIG_ENV["PDH1s" + _s.replace(".", "")] = (
        CONFIGS["PDGc3pR1844"] + ["--set", "c3.scale_fixed=" + _s] + H1_FLAGS, R1844_ENV)
for _s in H1_E:
    CONFIGS["PDH1e" + _s.replace(".", "")], CONFIG_ENV["PDH1e" + _s.replace(".", "")] = (
        CONFIGS["PDGc3pR1844s0"] + ["--set", "c3.scale_eta=" + _s] + H1_FLAGS, R1844_ENV)
# S1 family (2026-12-10, user spec): every PDH1<x> as PDS1<x> under --s1-lockstep (12-10 stop-and-go; plain lockstep since
# 12-12: plan every K knot intervals from the current state, latency compensation OFF, no stop; physics steps only on
# request: LOCKSTEP=1 + PHYSICS_HZ in the sim; the controller must have the mpc_command ack: Euler CTRL_OVERLAY=1).
# Same K for all H1 configs (default 4); PDS1pK<k> = part scale at other K (smoke comparison K = 1, 2, 4).
# progress window 5.1 s of executed pushing (user 2026-12-10: the old 16 solves x 0.317 s, independent of K)
SG_FLAGS = ["--s1-lockstep", "--set", "cp.use_predicted_x0=False", "--set", "cp.progress_window_s=5.1",
            "--sg-first-contact", "c3plus", "--sg-hand-yaw", "face"]          # PDS1 / OS_decS: the old sim rules
# PDS2 family (user 2026-12-10): the sim adopts the ROBOT's planner configuration of the latest s 0.13 hardware runs
# (pinpush_1402..1706, effective values from summary.json planner_sets + the runner's direct overrides: it forces
# pp.n_obstacle = 0 with other pins present, = R1844's value) and the robot runner's behaviour (first contact
# by the runner approach, hand-yaw cost); same stop-and-go fixes. Differences to R1844 (= the robot of 12-01):
ROBOT_1706 = ["--set", "c3.lam_nonneg=True", "--set", "c3.lam_off_gap=0.010", "--set", "c3.ground_dissipative=True",
              "--set", "cp.repos_speed=0.1", "--set", "cp.repos_height=0.03",
              "--set", "cp.eval_workers=4", "--set", "cp.close_gap=True", "--set", "cp.rank_rollout=qs",
              "--set", "cp.rank_cost=position", "--ee-radius", "0.003184"]
SG2_FLAGS = ["--s1-lockstep", "--set", "cp.use_predicted_x0=False", "--set", "cp.progress_window_s=5.1",
             "--sg-first-contact", "runner", "--sg-hand-yaw", "cost"]
# "ours" (user 2026-12-10): PDS2 = switch_on_infeasible (an inf current cost no longer blocks every cost switch,
# controller.c3_cost_switch) + the HPIPM QP backend (hpipm-int 191c0a6) as soon as it supports PDS2's QP: 191c0a6 raises
# NotImplementedError for lam_nonneg / lam_off_gap / ground_dissipative (all three on in ROBOT_1706), so PDS2 stays on osqp
# until then (add "c3.qp_solver=hpipm" to PDS2_OURS and define the _HO variant). Released-system configs keep osqp + the
# released rule. sg_smoke3 / sg_det4 / sg_det5 / sg_calls3 ran PDS2 BEFORE this (osqp + released rule) = PDS2*_OO now.
# c3.final_zero_tol stays 0 (exact "delta_lam == 0" test) everywhere, PDS2 included (user 12-10, solver session's
# margin study: with HPIPM the active set already gives exact zeros; 1e-4 would zero 715 of 37,765 genuine forces).
# sg_hp4's PDS2pK4Diag / PDS2s013K4Diag ran with 1e-4 (superseded). PDS2_OURS[2:4] = hpipm only (the _HO variant).
PDS2_OURS = ["--set", "cp.switch_on_infeasible=True", "--set", "c3.qp_solver=hpipm"]
for _k in [k for k in list(CONFIGS) if k.startswith("PDH1")]:
    CONFIGS["PDS1" + _k[4:]], CONFIG_ENV["PDS1" + _k[4:]] = CONFIGS[_k] + SG_FLAGS, dict(CONFIG_ENV[_k], LOCKSTEP="1")
for _src, _dst in (("PDH1p", "PDS2p"), ("PDH1s013", "PDS2s013")):
    CONFIGS[_dst] = CONFIGS[_src] + ROBOT_1706 + SG2_FLAGS + PDS2_OURS
    CONFIGS[_dst + "_OO"] = CONFIGS[_src] + ROBOT_1706 + SG2_FLAGS                         # osqp + released rule
    CONFIGS[_dst + "_HO"] = CONFIGS[_src] + ROBOT_1706 + SG2_FLAGS + PDS2_OURS[2:4]        # hpipm + released rule
    # the measured tool radius in the sim rod too (PUSH_ROD radius,length,offset)
    CONFIG_ENV[_dst] = dict(CONFIG_ENV[_src], LOCKSTEP="1", PUSH_ROD="0.003184" + CONFIG_ENV[_src]["PUSH_ROD"][6:])
for _kk in ("1", "2", "4"):
    for _b in ("PDS1p", "PDS1s013", "PDS2p", "PDS2s013"):
        CONFIGS[_b + "K" + _kk], CONFIG_ENV[_b + "K" + _kk] = CONFIGS[_b] + ["--sg-k", _kk], CONFIG_ENV[_b]
    for _b in ("PDS2p", "PDS2s013"):
        for _v in ("_OO", "_HO"):
            CONFIGS[_b + "K" + _kk + _v], CONFIG_ENV[_b + "K" + _kk + _v] = CONFIGS[_b + _v] + ["--sg-k", _kk], CONFIG_ENV[_b]
for _k in ("PDS1p", "PDS1s013", "PDS1s04", "PDS2pK4", "PDS2s013K4", "PDS2pK4_OO", "PDS2pK4_HO", "PDS2s013K4_OO",
           "PDS2s013K4_HO"):   # debug printout (--sg-diag) + pickled requests with the planner snapshot
    CONFIGS[_k + "Diag"], CONFIG_ENV[_k + "Diag"] = CONFIGS[_k] + ["--sg-diag"], CONFIG_ENV[_k]
# hpipm vs osqp at the best s (user 12-10): PDS2 at s 0.13 with qp_solver osqp (fixed rule, final_zero_tol 0)
CONFIGS["PDS2s013K4_OSQP"], CONFIG_ENV["PDS2s013K4_OSQP"] = (CONFIGS["PDS2s013K4"] + ["--set", "c3.qp_solver=osqp"],
                                                            CONFIG_ENV["PDS2s013K4"])
# standoff sweep (user 12-10): runner-approach standoff behind the head face {8, 12, 16, 25} mm (retries 0.8x / 0.6x),
# PDS2 s 0.13 K 4; replicates _R<r> (--sg-rep: other latency / noise / sampler draws on the same scene)
for _mm in ("08", "12", "16", "25"):
    for _r in range(3):
        CONFIGS[f"PDS2s013K4_SH{_mm}_R{_r}"] = CONFIGS["PDS2s013K4"] + ["--sg-start-head", f"0.0{_mm}", "--sg-rep", str(_r)]
        CONFIG_ENV[f"PDS2s013K4_SH{_mm}_R{_r}"] = CONFIG_ENV["PDS2s013K4"]
# fidelity references for the vec sim (user 12-10): PDS2s013K4 (hpipm, final_zero_tol 0, K 4, 25 mm) on FIDELITY_SCENES
import numpy as np  # noqa: E402
FIDELITY_SCENES = [int(v) for v in np.random.default_rng(0).permutation(
    json.load(open(os.path.join(HERE, "..", "h1", "scenes", "tuning.json")))["batch_seeds"])[:10]]
# PLANNER INTEGRATION (2026-12-08, PROGRESS step B): contact sampling restricted to the high level's push direction
# (cp.sample_cone deg around pin centre -> goal), on the best fixed s (R1844s04). K = cone in degrees.
for _c in ("30", "60", "90"):
    CONFIGS["PDGc3pR1844s04K" + _c], CONFIG_ENV["PDGc3pR1844s04K" + _c] = CONFIGS["PDGc3pR1844s04"] + ["--set", "cp.sample_cone=" + _c + ".0"], R1844_ENV
# rollout-scored high level (declutter_rollout.plan_push_rollout, --declutter-select rollout): plan_push's top-12 re-scored
# on the multi-pin rollout (predicted pins left + w per mm of predicted neighbour shove), hard path_clear off; on R1844s04.
CONFIGS["PDGc3pR1844s04HR"], CONFIG_ENV["PDGc3pR1844s04HR"] = CONFIGS["PDGc3pR1844s04"] + ["--declutter-select", "rollout"], R1844_ENV
CONFIGS["PDGc3pR1844s04HR30"], CONFIG_ENV["PDGc3pR1844s04HR30"] = CONFIGS["PDGc3pR1844s04HR"] + ["--rollout-w-shove", "30"], R1844_ENV
CONFIGS["PDGc3pR1844s04HRA"], CONFIG_ENV["PDGc3pR1844s04HRA"] = CONFIGS["PDGc3pR1844s04HR"] + ["--rollout-reaim"], R1844_ENV
CONFIGS["PDGc3pR1844s04HRAK60"], CONFIG_ENV["PDGc3pR1844s04HRAK60"] = CONFIGS["PDGc3pR1844s04HRA"] + ["--set", "cp.sample_cone=60.0"], R1844_ENV
# S8 (touching neighbours, robot 0 / 3 on 12-01: 1812 p5, 1829 p4, 1854 p2): T = neighbours tracked (drop --multi-static:
# the planner / sampler see the clutter's live true poses = perfect neighbour tracking, PA's full object state).
CONFIGS["PDGc3pR1844T"], CONFIG_ENV["PDGc3pR1844T"] = [x for x in CONFIGS["PDGc3pR1844"] if x != "--multi-static"], R1844_ENV
# R1844TS04 (12-04, src-99): 2x2 cell live neighbours x s 0.4; ran from a copy of the pinned Euler tree (ci_mpc_t04, s13)
CONFIGS["PDGc3pR1844TS04"], CONFIG_ENV["PDGc3pR1844TS04"] = [x for x in CONFIGS["PDGc3pR1844s04"] if x != "--multi-static"], R1844_ENV
# R1844D (src-99 2026-12-02, offline on pinpush_0937_2 stall states): R1844 + s 0.13 + neighbour-only lam cut 10 mm +
# dissipative table friction (c3.ground_dissipative); closed-loop check next to S1's R1844s013.
CONFIGS["PDGc3pR1844D"], CONFIG_ENV["PDGc3pR1844D"] = (CONFIGS["PDGc3pR1844"] + [
    "--set", "c3.scale_fixed=0.13", "--set", "c3.lam_off_gap=0.010", "--set", "c3.ground_dissipative=True"], R1844_ENV)
# R1844U (src-pa 2026-12-02, user): R1844 (s 0.043) + table-only projection weight u_lam_ground 0.5 (u_lam / u_eta = 1 on
# the pin-table pairs, PA 1000): offline the projection then picks sliding instead of sticking (slide share 1 -> 23 %),
# real pushes from behind the middle 23 -> 49 %. Read out against R1844 / S1's s arms. Its one robot test (1341) was
# confounded (tool shifted 3.6 mm, pre-timing-fix stack).
CONFIGS["PDGc3pR1844U"], CONFIG_ENV["PDGc3pR1844U"] = (CONFIGS["PDGc3pR1844"] + ["--set", "c3.u_lam_ground=0.5"],
                                                       R1844_ENV)
# R1844DS04 (2026-12-03, after S1: s 0.4 best, +0.14 paired vs 0.043): R1844D's lam cut + dissipative ground at s 0.4,
# i.e. does D add anything once s is at its optimum. R1844DCG (src-99 12-03, robot time sink = C3 landing 5-7 mm behind
# the pin): R1844D + cp.close_gap (after each repos, approach the measured pin to contact before C3; d7c1ed1).
_D = ["--set", "c3.lam_off_gap=0.010", "--set", "c3.ground_dissipative=True"]
CONFIGS["PDGc3pR1844DS04"], CONFIG_ENV["PDGc3pR1844DS04"] = (CONFIGS["PDGc3pR1844"] + ["--set", "c3.scale_fixed=0.4"]
                                                             + _D, R1844_ENV)
CONFIGS["PDGc3pR1844DCG"], CONFIG_ENV["PDGc3pR1844DCG"] = (CONFIGS["PDGc3pR1844D"] + ["--set", "cp.close_gap=True"],
                                                           R1844_ENV)
# R1844DCGC (src-99 12-03, user rule Isaac = robot setup): R1844DCG + the robot's 5 cm push cap (DECLUTTER_MAX_PUSH, acts
# in DC.plan_push, which --declutter uses). Read out against R1844DCG.
CONFIGS["PDGc3pR1844DCGC"], CONFIG_ENV["PDGc3pR1844DCGC"] = (CONFIGS["PDGc3pR1844DCG"],
                                                             dict(R1844_ENV, DECLUTTER_MAX_PUSH="0.05"))
# Push Anything's own solver / switching settings + only our corrected LCS scale (src-pa 2026-11-30, user: "exactly like
# Push Anything but with our s"). DAIRLab anything params (docs/research/dairlib_anything_params): ADMM 3, rho_scale 3,
# N 7, progress drop 0.5 over 16 loops, hand switching rules (no learned policy_c / policy_r / policy_s), no
# repos_eval_contact. KEPT from ours (task / safety, not planner algorithm): pin geometry + mass 22.6 g, mu_ee 0.2,
# buffer_distance / sample_clearance (theirs 0.035 / 0.027 m cannot fit pin clutter), declutter goals / cost, limits.
_PA = ["--admm", "3", "--set", "c3.rho_scale=3.0", "--set", "cp.progress_drop=0.5", "--set", "cp.progress_loops=16",
       "--set", "cp.repos_eval_contact=-1.0", "--set", "cp.policy_c=()", "--set", "cp.policy_r=()", "--set", "cp.policy_s=()"]
CONFIGS["PDGc3pPAFIX"], CONFIG_ENV["PDGc3pPAFIX"] = _C3N7 + _PA + ["--set", "c3.scale_fixed=0.043"], PIN_ENV
CONFIGS["PDGc3pPA"], CONFIG_ENV["PDGc3pPA"] = _C3N7 + _PA, PIN_ENV                  # same, per-mass scale (control)
# landing-aware declutter goals on the C3+ FIX baseline (src-f1 2026-11-27): FIX + plan_push expected pins left over
# FIX's own landing residuals (training clusters s100-151, fix_data_p1/p2)
CONFIGS["PDGc3pN7A16FIXLAND"], CONFIG_ENV["PDGc3pN7A16FIXLAND"] = CONFIGS["PDGc3pN7A16FIX"] + [
    "--declutter-landing", "data/landing_residuals_isaac_fix.json"], PIN_ENV
# same, yaw residual relative to the rotation done so far (a missed push does not rotate the pin in place; FIXLAND
# chose 30-deg-rotated targets 61 % vs 18 % because its misses "rotated" the unmoved pin to the target yaw)
CONFIGS["PDGc3pN7A16FIXLANDP"], CONFIG_ENV["PDGc3pN7A16FIXLANDP"] = CONFIGS["PDGc3pN7A16FIX"] + [
    "--declutter-landing", "data/landing_residuals_isaac_fix_prog.json"], PIN_ENV
CONFIGS["PDGlsRCsideN7TOL1"], CONFIG_ENV["PDGlsRCsideN7TOL1"] = _RN7 + [
    "--set", "c3.admm_tol=1.0", "--set", "c3.admm_iter=32"], PIN_ENV
# landing-aware declutter goals (src-f1 2026-11-26, high-level planner from the Euler night_data pushes): the robot default
# (N7A16) + plan_push scoring EXPECTED pins left over the measured landing residuals (training clusters s100-151 only)
CONFIGS["PDGlsRCsideN7A16LAND"], CONFIG_ENV["PDGlsRCsideN7A16LAND"] = _RN7 + [
    "--admm", "16", "--declutter-landing", "data/landing_residuals_isaac.json"], PIN_ENV
# same, residuals matched to the robot stack: N7A16's own landings on the training clusters s100-151 (n7a16_data_p1)
CONFIGS["PDGlsRCsideN7A16LAND7"], CONFIG_ENV["PDGlsRCsideN7A16LAND7"] = _RN7 + [
    "--admm", "16", "--declutter-landing", "data/landing_residuals_isaac_n7a16.json"], PIN_ENV
# rollout cost-to-go in the sampling layer (deep dive 2026-11-25): PDGlsRCside + cp.ctg_score
CONFIGS["PDGlsRCsideCTG"], CONFIG_ENV["PDGlsRCsideCTG"] = CONFIGS["PDGlsRCside"] + ["--set", "cp.ctg_score=True"], PIN_ENV
# tracking root cause (deep dive 2026-11-25): tip-pin friction 0.6 instead of 0.2 (steering cone +-31 instead of +-11 deg),
# in the sim AND in C3's model (its later --mu-ee wins over PIN's 0.2)
CONFIGS["PDGlsRCsideMU6"], CONFIG_ENV["PDGlsRCsideMU6"] = CONFIGS["PDGlsRCside"] + ["--mu-ee", "0.6"], dict(PIN_ENV, PUSH_MU="0.46,0.6")
# step A (deep dive 2026-11-25): C3 tracks the run plan's straight line as a time-indexed reference (10 mm/s from contact; pushes average 5-7 mm/s incl. repositioning, 40 mm/s while moving)
CONFIGS["PDGlsRCsideREF"], CONFIG_ENV["PDGlsRCsideREF"] = CONFIGS["PDGlsRCside"] + ["--set", "cp.ref_speed=0.01"], PIN_ENV
# contact ground truth for the deep dive (2026-11-25): PDGlsRCside + PhysX contact reports of the pushed pin
CONFIGS["PDGlsRCsideCL"], CONFIG_ENV["PDGlsRCsideCL"] = list(CONFIGS["PDGlsRCside"]), dict(PIN_ENV, PUSH_CONTACT_LOG="RUNDIR")
CONFIGS["PDGlsRCCside"], CONFIG_ENV["PDGlsRCCside"] = CONFIGS["PDGlsRCC"] + SIDE, PIN_ENV
# robot 11-25 problems (src-f1): N = neighbour pins as obstacle discs in C3+'s LCS / sampler, live poses each replan
# (--clutter-aware, real pin size r_min 4 mm; 11-17 negative was on the phantom stack); Z5 = push height 5 mm = the
# shank axis (robot 0931: stalls gone at 5 mm, n = 3)
CONFIGS["PDGlsRCsideN"], CONFIG_ENV["PDGlsRCsideN"] = CONFIGS["PDGlsRCside"] + ["--clutter-aware", "--obs-r-min", "0.004"], PIN_ENV
CONFIGS["PDGlsRCsideZ5"], CONFIG_ENV["PDGlsRCsideZ5"] = CONFIGS["PDGlsRCside"] + ["--set", "cp.z_push=0.005"], PIN_ENV
# Franka position control as the LLC (user 11-24): same planner as PDGls, controller llc_mode joint_position (emulated
# Franka joint impedance in Isaac)
JP_ENV = dict(PIN_ENV, CONTROLLER_CONFIG=os.path.join(CC, "isaac_sim_controllers_spacer3_posture20_jointpos.yaml"))
CONFIGS["PDGlsJP"], CONFIG_ENV["PDGlsJP"] = list(CONFIGS["PDGls"]), JP_ENV
CONFIGS["PDGlsRCJP"], CONFIG_ENV["PDGlsRCJP"] = list(CONFIGS["PDGlsRC"]), JP_ENV
for _c in ("PDGffa", "PDGls", "PDGlsffa", "PDGc8L", "PDGappls", "PDGc8d1p64", "PDGpa", "PDGlsRC"):
    CONFIGS[_c + "G"], CONFIG_ENV[_c + "G"] = CONFIGS[_c] + ["--yaw-q7-guard", "0.15"], PIN_ENV
# phased (user: position cost first, pose cost at the end, as Push Anything): switch at 8 mm instead of 5 cm
CONFIGS["PDGcp"], CONFIG_ENV["PDGcp"] = PDG + ["--declutter-cost", "phased", "--set", "cp.ang_tol=0.35"], PIN_ENV
# the old cost with only the object-relative switch (user: same cost, adapted switch): offline a real push still loses
# (+74 % vs +112 % with the 5 cm switch; declutter cost -11 %) - how far does the switch alone get in closed loop?
CONFIGS["PDGs"], CONFIG_ENV["PDGs"] = PDG + ["--set", "cp.switch_frac=0.2"], PIN_ENV
CONFIGS["PDGcp8"], CONFIG_ENV["PDGcp8"] = (PDG + ["--declutter-cost", "phased", "--set", "cp.ang_tol=0.35", "--admm", "8",
                                                  "--set", "cp.eval_workers=2"], PIN_ENV)
CONFIGS["PDG8b"], CONFIG_ENV["PDG8b"] = PDG + ["--admm", "8", "--set", "cp.eval_workers=2",
                                              "--set", "cp.buffer_distance=0.010", "--set", "cp.sample_clearance=0.008"], PIN_ENV
# both winners (Isaac clr06 11/16 vs base 8/16 on seeds 0-1; fake prog32 held-out 21/24)
CONFIGS["P+pin_clr06_prog32"], CONFIG_ENV["P+pin_clr06_prog32"] = \
    PIN + ["--set", "cp.sample_clearance=0.006", "--set", "cp.progress_loops=32"], PIN_ENV

# ============================== OBJECT SET (S1 object-set baseline, 2026-12-08; session "objset") ==============================
# OS_<arr|dec><B|A|Ap>_<object>: 9 objects x 2 tasks x 3 arms, seeds 0-19 = object_set_layouts.json; built in
# object_set_configs.py (B = PDGc3pR1844s04, A = PASM1R + Push Anything's 1 kg model / per-mass s, Ap = PASM1R true mass).
import object_set_configs  # noqa: E402

object_set_configs.add_configs(CONFIGS, CONFIG_ENV, R1844_ENV)
# S1 stop-and-go on the object set (2026-12-10, smoke: settle times of rolling objects, tipping): OS_decS_<obj> =
# OS_decP_<obj> (part scale) under the H1 protocol + stop-and-go. TRAIN split only (held-out objects stay out of H1).
for _k in [k for k in list(CONFIGS) if k.startswith("OS_decP_")]:
    _o = _k[len("OS_decP_"):]
    if object_set_configs.OS.OBJECTS.get(_o, {}).get("split") == "train":
        CONFIGS["OS_decS_" + _o], CONFIG_ENV["OS_decS_" + _o] = (CONFIGS[_k] + H1_FLAGS + SG_FLAGS,
                                                                dict(CONFIG_ENV[_k], LOCKSTEP="1"))
        # fixed s 0.13 (pushes happen; part scale mostly touches and stops)
        CONFIGS["OS_decSF013_" + _o], CONFIG_ENV["OS_decSF013_" + _o] = (
            CONFIGS["OS_decF013_" + _o] + H1_FLAGS + SG_FLAGS, dict(CONFIG_ENV["OS_decF013_" + _o], LOCKSTEP="1"))
# single-mustard push scene (user 2026-12-10, tipping check; no layouts file): the mustard alone at (0.5, 0), yaw 0, three
# fixed goals (5 cm forward, 8 cm sideways, back); name without "PD" / "OS_" so seed_extra adds no scene
CONFIGS["SG_mustard_F013"] = CONFIGS["OS_decSF013_ycb_mustard"] + ["--sg-goals", "0.55,0.0,0.0;0.55,0.08,0.0;0.50,0.08,0.0"]
CONFIG_ENV["SG_mustard_F013"] = dict(CONFIG_ENV["OS_decSF013_ycb_mustard"], PUSH_XY="0.5,0", PUSH_YAW="0")
CONFIG_ENV["SG_mustard_F013"].pop("PUSH_CLUTTER", None)
# ============================== END OBJECT SET ==============================

COMMON = ["--goals-from", "configs_combo", "--reset-per-goal", "--timeout", "60",
          "--set", "cp.pos_tol=0.005", "--set", "cp.ang_tol=0.05"]
ENV = dict(PUSH="1", PUSH_PUSHER="fingers", PUSH_SIZE="0.10,0.10,0.06", PUSH_MASS="0.05", PUSH_MU="0.46,0.42",
           PUSH_TABLE="0.6,0.8", PUSH_XY="0.5,0", PUSH_YAW="0",
           CAMERA_CONFIG=os.path.join(ROOT, "ci_mpc_perception/config/wrist_mount_2x_gemini_sim.yaml"),
           CAMERA_NO_RENDER="1",
           CONTROLLER_CONFIG=os.path.join(HERE, "controller_configs/isaac_sim_controllers_spacer3.yaml"),
           CHECKER=os.path.join(HERE, "push_c3plus.py"),
           # night1 (2026-11-23): uncapped BLAS in the C3+ eval-pool workers ran each at 330-460 % CPU, load 39 on
           # 32 cores with 3 instances (RTF 0.37 vs qd2 0.26) -> one BLAS / OpenMP thread per process
           OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")


# physics checks for the cube mass sweep (user 12-10): PHYS_<rest|push>_<alone|layout>_m<g> on cube_wood (arranging
# layout 0 = alone, declutter layout 0 = with its copies); stop-and-go lockstep, --physics-check instead of an episode
SEED_ALIAS = {}
for _mode, _task, _g in (("rest", "arr", 5), ("rest", "arr", 1000), ("rest", "dec", 5), ("rest", "dec", 1000),
                         ("push", "arr", 5), ("push", "arr", 1000)):
    _b = object_set_configs.add_mass_variant(CONFIGS, CONFIG_ENV, f"OS_{_task}B_cube_wood", _g)
    _n = f"PHYS_{_mode}_{'alone' if _task == 'arr' else 'layout'}_m{_g}"
    CONFIGS[_n] = CONFIGS[_b] + H1_FLAGS + SG_FLAGS + ["--physics-check", _mode]
    CONFIG_ENV[_n] = dict(CONFIG_ENV[_b], LOCKSTEP="1")
    SEED_ALIAS[_n] = _b


# ===== H1 COARSE PASS (user 12-10): configs from the shared definition ci_mpc_planner/h1_coarse.py (the vec sim
# imports the same module). Pin: PDS2H1_<v> on PDH1p; objects: OS_decH1<v>r<rep>_<obj>[__m<g>] on OS_decP_<obj> (object
# args, true mass, z_push, yaw symmetry, declutter shape) + the PDS2 deltas; per-object reach map; replicates --sg-rep.
from ci_mpc_planner import h1_coarse as H1C  # noqa: E402

QP_INTENT = {}


def _h1c_sets(c3, cp):
    return [x for k, v in c3.items() for x in ("--set", f"c3.{k}={v}")] + \
        [x for k, v in cp.items() for x in ("--set", f"cp.{k}={v}")]


for _obj, _g in H1C.units():
    for _v, _c3, _cp in H1C.variants(_obj):
        for _r in range(H1C.N_REPS_PIN if _obj == "pin" else H1C.N_REPS_OBJECT):
            _n = H1C.config_name(_obj, None, _v, _r)
            if _n not in CONFIGS:
                _base, _env = (CONFIGS["PDH1p"], CONFIG_ENV["PDS2p"]) if _obj == "pin" else \
                    (CONFIGS[f"OS_decP_{_obj}"] + H1_FLAGS, CONFIG_ENV[f"OS_decP_{_obj}"])
                CONFIGS[_n] = (_base + ROBOT_1706 + SG2_FLAGS + ["--sg-k", "4"] + _h1c_sets(_c3, _cp)
                               + (["--sg-rep", str(_r)] if _r else [])
                               + (["--sg-start-head", f"{H1C.STANDOFF}"] if H1C.STANDOFF else []))
                CONFIG_ENV[_n] = dict(_env, LOCKSTEP="1", PUSH_ROD="0.003184" + _env["PUSH_ROD"][6:],
                                      DECLUTTER_REACH_MAP=H1C.reach_map(_obj))
                QP_INTENT[_n] = _c3.get("qp_solver", "osqp")
            if _g is not None:
                _m = object_set_configs.add_mass_variant(CONFIGS, CONFIG_ENV, _n, _g)
                QP_INTENT[_m] = QP_INTENT[_n]
H1C_RUNS = H1C.batch_runs()
# ABLATION CHAIN under the H1 / S1 protocol (user 2026-12-10, item 3; prepared, not launched): from
# ci_mpc_planner/h1_ablation.py (shared with the vec sim). ABL_<step>_<scale>: released settings + cumulative steps,
# protocol identical in every step (reach map on, stop-and-go K 4, runner approach, hpipm).
from ci_mpc_planner import h1_ablation as H1A  # noqa: E402
for _k in range(len(H1A.STEPS)):
    for _t, _sv in H1A.scales():
        _n = H1A.config_name(_k, _t)
        CONFIGS[_n] = _C3N7 + H1A.argv(_k, _sv)
        CONFIG_ENV[_n] = dict(R1844_ENV, LOCKSTEP="1", PUSH_ROD="0.003184" + R1844_ENV["PUSH_ROD"][6:])
        QP_INTENT[_n] = "hpipm"
H1A_RUNS = H1A.batch_runs()
# SPAWN CHECK (user 12-12): every H1 tuning layout spawned in single-env, no pushing: the episode config of the
# object (s 0.13 replicate 0; scene from the batch seed via SEED_ALIAS) with --physics-check rest (arm still above the
# table, 10 s); poses.jsonl (CONTACT_LOG=1) vs the layout -> scripts/h1/spawn_check.py
for _obj in H1C.OBJECTS:
    _b = H1C.config_name(_obj, None, "s013", 0)
    CONFIGS["SPAWN_" + _obj] = CONFIGS[_b] + ["--physics-check", "rest"]
    CONFIG_ENV["SPAWN_" + _obj] = dict(CONFIG_ENV[_b])
    SEED_ALIAS["SPAWN_" + _obj] = _b


def _qp_intent(name):
    """the INTENDED qp_solver of a stop-and-go config (user 12-10): hpipm for PDS2 ("ours") except the intentional osqp
    references (_OO = osqp + released rule, _OSQP = PDS2 on osqp); osqp for every older family. push_c3plus fails if
    the effective planner cfg differs (or c3.final_zero_tol != 0)."""
    if name in QP_INTENT:
        return QP_INTENT[name]
    if name.startswith("PDS2") and "_OO" not in name and "_OSQP" not in name:
        return "hpipm"
    return "osqp"


for _obj in H1C.OBJECTS:                      # SPAWN checks keep their episode config's solver (hpipm)
    QP_INTENT["SPAWN_" + _obj] = _qp_intent(SEED_ALIAS["SPAWN_" + _obj])


# plain lockstep (user 2026-12-12, replaces the 12-10 stop-and-go): every S1 config runs the sim at the shared physics
# rate (s1_episode.EpisodeConfig.physics_dt = 0.01 s: 100 Hz physics = app updates = controller update_rate, one physics
# step per control step); the vec sim uses the same constant. Runs before this commit used stop-and-go at 240 Hz physics.
from ci_mpc_planner import s1_episode as _SE  # noqa: E402

S1_PHYSICS_HZ = str(int(round(1.0 / _SE.EpisodeConfig().physics_dt)))
for _k in [k for k, v in CONFIGS.items() if "--s1-lockstep" in v]:
    CONFIGS[_k] = CONFIGS[_k] + ["--expect-qp-solver", _qp_intent(_k)]
    CONFIG_ENV[_k] = dict(CONFIG_ENV.get(_k, {}), PHYSICS_HZ=S1_PHYSICS_HZ)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--cpus", default="", help="taskset CPU list for the Isaac runs (e.g. 0-15 next to a pinned queue)")
    ap.add_argument("--domain-base", type=int, default=60, help="ROS_DOMAIN_ID = base + slot (another batch next to "
                    "this one needs a different base)")
    ap.add_argument("--job-timeout", type=float, default=5400.0, help="wall seconds per run")
    ap.add_argument("--shard", default="", help="I/N: every config of every N-th seed starting at I (one GPU per "
                    "Slurm array task on Euler, scripts/isaac/euler/run_batch.sh): all configs of a seed share a node, so "
                    "scene-paired A/B comparisons never mix hardware; default = all runs")
    ap.add_argument("--shard-by", choices=["seed", "run"], default="seed", help="run (opt-in, 2026-12-09: 1 run per "
                    "Slurm task, --time <= 3 h): shard I/N gets the (config, seed) runs I, I+N, ... of the seed-major "
                    "list, so configs of one seed may run on different nodes / GPU types")
    ap.add_argument("--manifest", default="", help="sweep manifest json (2026-12-10): {'runs': [{'config', 'seed', "
                    "'executor'}]}; only the runs assigned to --executor are run (before --shard)")
    ap.add_argument("--executor", default=os.environ.get("S1_EXECUTOR", ""), help="executor name of this batch "
                    "(local / euler): --manifest filter + S1_EXECUTOR in every run's environment (run_config.json)")
    a = ap.parse_args()
    if any("--s1-lockstep" in CONFIGS[c] for c in a.configs):     # S1 / H1 runs: run_env.REQUIRED (user 2026-12-10)
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "ci_mpc_planner"))
        from ci_mpc_planner import run_env
        run_env.require("c3plus_batch")
    out = os.path.abspath(os.path.expanduser(a.out))
    os.makedirs(out, exist_ok=True)
    mp_file = os.path.join(out, "max_parallel")
    if not os.path.exists(mp_file):
        open(mp_file, "w").write(f"{a.parallel}\n")
    json.dump({c: COMMON + CONFIGS[c] + [f"{k}={v}" for k, v in CONFIG_ENV.get(c, {}).items()] for c in a.configs}, open(os.path.join(out, "jobs.json"), "w"), indent=1)
    jobs = [(c, s) for s in a.seeds for c in a.configs]
    if a.manifest:                       # fixed, recorded executor assignment (sweeps split over Euler + local)
        man = json.load(open(os.path.expanduser(a.manifest)))
        mine = {(r["config"], int(r["seed"])) for r in man["runs"] if r["executor"] == a.executor}
        jobs = [j for j in jobs if (j[0], int(j[1])) in mine]
        order = {(r["config"], int(r["seed"])): i for i, r in enumerate(man["runs"])}
        jobs.sort(key=lambda j: order[(j[0], int(j[1]))])       # manifest order (shuffled: shard <-> config independent)
        json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=0)
    if a.shard:
        si, sn = (int(v) for v in a.shard.split("/"))
        # by SEED (2026-11-26): the old (config, seed)[si::sn] split bound each config to fixed shards, and Euler
        # assigns any GPU type to an array task (3090 / 4090 / Quadro RTX 6000 seen in one pass) -> configs ran on
        # different hardware within a pass
        if a.shard_by == "run":
            jobs = jobs[si::sn]
        else:
            keep = set(a.seeds[si::sn])
            jobs = [j for j in jobs if j[1] in keep]
    todo = [j for j in jobs if not os.path.exists(os.path.join(out, j[0], f"s{j[1]}", "summary.json"))]
    log = open(os.path.join(out, "batch.log"), "a")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    say(f"[batch] {len(jobs)} runs, {len(jobs) - len(todo)} done, {len(todo)} to go -> {out}")
    running, free_slots, t0, n_ok, n_fail = {}, list(range(16)), time.time(), 0, 0

    def max_par():
        try:
            return max(1, int(open(mp_file).read().strip()))
        except (OSError, ValueError):
            return a.parallel

    while todo or running:
        for key, (p, ts, fh, slot, rd) in list(running.items()):
            rc = p.poll()
            if rc is None and time.time() - ts > a.job_timeout:
                p.kill()
                rc = -9
            if rc is not None:
                fh.close()
                del running[key]
                free_slots.append(slot)
                ok = rc == 0 and os.path.exists(os.path.join(rd, "summary.json"))
                n_ok += ok
                n_fail += not ok
                tail = ""
                if ok:
                    r = json.load(open(os.path.join(rd, "summary.json")))["results"]
                    tail = f" {sum(x['success'] for x in r)}/{len(r)} goals"
                say(f"[batch] {time.strftime('%H:%M:%S')} {'done' if ok else 'FAIL'} {key} rc={rc}{tail} "
                    f"(ok {n_ok}, fail {n_fail}, running {len(running)}, left {len(todo)}, "
                    f"{(time.time() - t0) / 60:.1f} min)")
        while todo and len(running) < max_par() and free_slots:
            c, s = todo.pop(0)
            slot = free_slots.pop(0)
            rd = os.path.join(out, c, f"s{s}")
            os.makedirs(rd, exist_ok=True)
            xargs, xenv = seed_extra(c, s)
            common = COMMON[2:] if xargs else COMMON      # per-seed --goal-seq replaces --goals-from configs_combo
            env = dict(os.environ, **{**ENV, **CONFIG_ENV.get(c, {}), **xenv}, ROS_DOMAIN_ID=str(a.domain_base + slot), S1_EXECUTOR=a.executor,
                       LOG=os.path.join(rd, "isaac.log"))
            if env.get("PUSH_CONTACT_LOG") == "RUNDIR":    # ground-truth contact log into the run's own dir
                env["PUSH_CONTACT_LOG"] = rd
            cmd = (["taskset", "-c", a.cpus] if a.cpus else []) + [os.path.join(HERE, "run_impedance_test.sh"), "--out", rd,
                                                                    "--seed", str(s), *common, *CONFIGS[c], *xargs]
            fh = open(os.path.join(rd, "run.log"), "w")
            fh.write(" ".join(cmd) + "\n")
            fh.flush()
            p = subprocess.Popen(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=env)
            running[f"{c}/s{s}"] = (p, time.time(), fh, slot, rd)
            time.sleep(20)          # stagger Isaac boots
        time.sleep(5)
    say(f"[batch] ALL DONE ok {n_ok} fail {n_fail} in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
