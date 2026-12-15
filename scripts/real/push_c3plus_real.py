#!/usr/bin/env python3
"""C3+ box pushing on the REAL FR3, camera-fed (static ZED -> object_tracker), Push Anything sampling + local C3+.

Real-robot version of scripts/isaac/push_c3plus.py (2026-11-16). The planner (solver process, w_init / w_cycle), the
camera track selection (PerceptionSource), the plan interpolation and the hand-yaw rule are imported from it unchanged.
What differs from Isaac:
  - wall clock (time.monotonic) instead of sim time; no box resets, goals are chained from wherever the box ends up;
  - the box pose comes ONLY from the camera pipeline (ZED depth from zed_publisher.py -> object_tracker, joint_stamp
    header), also for the at-goal test (there is no ground truth); the start pose of the box is the track found at start;
  - table height measured from the ZED (or --table-z), with a flatness / height check that refuses a stale ZED pose
    (2026-11-16: the ZED had been moved since its 11-13 calibration; the table came out tilted 7 deg and 9-16 cm high);
  - FR3 joint offsets (wrist_gemini_handeye.yaml, src-5d kin_calib): the planner's pusher position uses FK(q + offsets),
    the frame the ZED pose was calibrated in; commands are mapped back to the controller's nominal model frame
    (model_source franka = libfranka kinematics without offsets), else the pusher would sit ~5-8 mm off the box;
  - safety (any of these -> lift 5 cm, hold, exit 2): robot leaves Move mode / state frozen 0.3 s, pusher lags the
    set-point > --max-lag, external force > --max-force for 0.1 s (Franka O_F_ext_hat_K), box track lost > --perc-abort
    or box outside the region, Ctrl-C. Set-points are clipped to the region, a z floor above the table and the reach
    annulus, and rate-limited to --max-speed. Without a command for 50 ms the controller holds (mpc_timeout), so killing
    this script is safe.

Modes:
  perceive  no commands: table height + box track readout for --perceive-time s (needs joint_states for the tracker)
  hold      + start-up guard, move the pusher to the start pose above the box, hold 5 s, lift
  push      + the C3+ pushing loop over the goals

Run from mpc_free_space_session.sh c3push (bring-up, home, gripper closed, zed_publisher) or by hand against
fake_push_robot.py (same topics) on an isolated ROS_DOMAIN_ID:
  push_c3plus_real.py --mode push --object box:0.10x0.10x0.06 --goal-rel 0.08,0.05,30 --out ~/ci_mpc_runs/real/c3push/x
EE frame: the controller tracks the Desk profile TCP (desk_ee_hand_2x_gemini_v2: 106.4 mm, yaw -45 deg) = fr3_hand_tcp of
fr3_spacer3.urdf; checked at start (--ee-profile).
"""
import os

# one BLAS / OpenMP thread (set before numpy loads; inherited by spawned children): numpy's threaded BLAS ran the first
# fake test at ~2700 % CPU, load ~20, and caused communication_constraints_violation reflexes on a real-FR3 zedcal run
# in parallel (src-9b, 2026-11-16 09:46). Same rule as the Isaac tracker / push solver (2026-10-30, 2026-11-13).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import ast
import concurrent.futures as cf
import json
import math
import multiprocessing as mp
import os
import signal
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts", "isaac"))
import push_c3plus as pc  # noqa: E402  (puts mujoco_push / ci_mpc_planner on sys.path)
from c3plus import C3Options  # noqa: E402
from controller import ControllerParams  # noqa: E402
from lcs import IPE, IPO, IQ, PlannerParams, yaw_of  # noqa: E402
from objects import make_object  # noqa: E402
from push_c3plus import (ARM, PAD_HALF, TCP_Z, TIP_Z, PerceptionSource, R_yaw, face_yaw, interp,  # noqa: E402
                         mat_to_quat, slerp, w_cycle, w_init, w_reset_goal, wrap)

MODES = {0: "other", 1: "idle", 2: "move", 3: "guiding", 4: "reflex", 5: "user stopped", 6: "automatic error recovery"}
# Isaac defaults (c3plus_batch.py DEFAULT + COMMON + D+camZrSH): the sim's best camera-fed config
PLANNER_DEFAULTS = ["c3.rho_scale=1.73", "cp.radius_lim=(0.28,0.78)", "cp.pos_tol=0.005", "cp.ang_tol=0.05"]


class Abort(Exception):
    pass


Q_LO = np.array([-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159])   # FR3 joint position limits
Q_HI = np.array([2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159])


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["perceive", "hold", "push"], default="push")
    ap.add_argument("--out", default=os.path.expanduser(f"~/ci_mpc_runs/real/c3push/run_{time.strftime('%H%M%S')}"))
    ap.add_argument("--goal", action="append", default=[], metavar="X,Y,YAW_DEG", help="absolute goal (base frame)")
    ap.add_argument("--goal-rel", action="append", default=[], metavar="DX,DY,DYAW_DEG",  # negative first value: --goal-rel=-0.06,0.1,45
                    help="goal relative to the box pose found at start (base-frame offsets); write --goal-rel=-0.06,... when DX < 0")
    ap.add_argument("--object", default="box:0.10x0.10x0.06", help="planner object: box:LxWxH (measured full extents, m)")
    ap.add_argument("--mass", type=float, default=0.05, help="planner object mass [kg] (sim default 0.05)")
    ap.add_argument("--mu-ee", type=float, default=0.42)
    ap.add_argument("--mu-ground", type=float, default=0.46)
    ap.add_argument("--set", action="append", default=[], metavar="cp.KEY=VAL", help="planner overrides (after defaults)")
    ap.add_argument("--N", type=int, default=7)
    ap.add_argument("--admm", type=int, default=3)
    ap.add_argument("--multi", type=int, default=0, help="Push Anything multi-object C3+ (2026-11-23, user: robot data on "
                    "neighbour awareness): the K nearest other pins (static, from the scan) as free bodies in the planner "
                    "state; 0 = off (sampler keep-out only). Never closed-loop validated (11-19 offline: unconverged)")
    ap.add_argument("--declutter-cost", nargs="?", const="position", default="", choices=["", "position", "phased"],
                    help="position: position-only, slight spin penalty, tip-velocity weight 3, N 12; phased: position "
                    "phase until 8 mm from the goal, then a light pose phase (push_c3plus.DECLUTTER_*_CP)")
    ap.add_argument("--viol-warn", type=float, default=10.0, help="warn when the median last-round ADMM violation of 30 "
                    "C3 solves exceeds this (pinpush_1214, admm 3: ~50; admm 10: ~0 phantom plans)")
    ap.add_argument("--g-scale", type=float, default=0.1)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repos-speed", type=float, default=0.10, help="planner repositioning speed [m/s] (sim 0.18)")
    ap.add_argument("--period", type=float, default=0.07, help="replanning period [s]")
    ap.add_argument("--cmd-rate", type=float, default=200.0, help="set-point rate [Hz]")
    ap.add_argument("--fixed-gains", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "controller_configs",
                    "push_gains_Dhalf.yaml"), help="yaml with stiffness / damping lines, sent in every command. DEFAULT "
                    "push_gains_Dhalf.yaml (mpc_real K, half its D): the controller's critical D put 68-133 Nms/rad on j4 "
                    "(Franka move_to_start: 30) and the joint drives rang at 37 Hz when moving; with half D the buzz is gone "
                    "at 0.06 m/s (c3push_1118: hf tau_d j4 0.19 vs 3.2-3.6 Nm). Empty string = zeros = controller K / D")
    ap.add_argument("--move-speed", type=float, default=0.06, help="move_to peak set-point speed [m/s] (0.03 was only a "
                    "workaround for the 37 Hz buzz before the half-D gains fixed it)")
    ap.add_argument("--move-ff", action="store_true", help="move_to sends the min-jerk set-point velocity as twist "
                    "feed-forward (without it the controller damping drags against the move: 9-15 mm lag on the 37 cm "
                    "descent to the start, c3push_1102, with a 37 Hz j2/j4/j6 buzz that grows with joint speed)")
    ap.add_argument("--timeout", type=float, default=90.0, help="per goal [s]")
    ap.add_argument("--yaw-air", type=float, default=0.03, help="turn the hand only above z_push + this [m]")
    ap.add_argument("--start-z", type=float, default=-1.0, help="pusher centre height above the table at start [m]; "
                    "< 0 (default): z_push + 0.01, i.e. move_to (min-jerk) brings the pusher down to the push height 12 cm "
                    "behind the box. With 0.10 the planner's first plan dropped the set-point 7.5 cm at ~0.18 m/s: lag 44 mm, "
                    "the 18 N force clamp swallowed the damping, the pusher overshot 15 mm into the table -> cartesian_reflex "
                    "(c3push_1140)")
    ap.add_argument("--max-speed-z", type=float, default=0.05, help="vertical set-point speed limit [m/s] (the planner's "
                    "lifts / descents near the table; 10-29 pushes descended at 0.03)")
    ap.add_argument("--start-back", type=float, default=0.12, help="start this far from the box towards the base [m]")
    ap.add_argument("--ws-margin", type=float, default=0.08,
                    help="planner pusher workspace = --region + this [m]. A far-face contact sample sits ~7 cm beyond the box "
                         "centre (half side + pusher + 3.5 cm standoff); with 5 cm (before 2026-11-17) a box near the region edge "
                         "could not be pushed away from the edge (c3push_1106 / 1314)")
    ap.add_argument("--start-side", choices=("base", "push"), default="base",
                    help="base = start --start-back from the box towards the robot base (radial); push = behind the box "
                         "relative to the first goal, so the first push already points at the goal (c3push_1106: the "
                         "radial start put the pusher behind a box that had to move sideways)")
    # workspace / perception
    ap.add_argument("--region", default="0.30,0.70,-0.30,0.30", help="x0,x1,y0,y1: where the box may be / go [m]")
    ap.add_argument("--table-z", default="auto", help="table top in base z [m], or auto (from the ZED)")
    ap.add_argument("--table-z-expect", type=float, default=0.004, help="auto: refuse if the ZED table is not within "
                    "--table-z-tol of this (zedcal_1032 refit pose + depth scale, 2026-11-16: table +2.6..5.9 mm, the "
                    "checkerboard surface +9.7 mm from image geometry; the 11-13 chain said ~+0.01)")
    ap.add_argument("--table-z-tol", type=float, default=0.02)
    ap.add_argument("--table-tilt-max", type=float, default=1.0, help="auto: refuse above this table tilt [deg]")
    ap.add_argument("--camera-config", default=os.path.join(ROOT, "ci_mpc_perception", "config", "push_cams_real.yaml"))
    ap.add_argument("--zed", default="zed", help="static camera name (topics /<name>/depth/image_raw, camera_info)")
    ap.add_argument("--wrist-fusion", "--wrist-fallback", dest="wrist_fusion", action="store_true",
                    help="also track with the wrist Geminis (session GEMINI_DEPTH=1, depth only): poses from "
                    "wrist_gemini_handeye.yaml (the config's mount entries have the two cameras SWAPPED, 22 cm / 180 deg); a "
                    "wrist fit may only update a track it agrees with (--wrist-gate + 2 sigma, yaw gate), never start one, "
                    "and is vetoed by a disagreeing ZED fit < 0.5 s old (src-eb tracker fusion, 2026-11-16)")
    ap.add_argument("--wrist-gate", type=float, default=0.015, help="[m] wrist fit vs track prediction")
    ap.add_argument("--size-anchor", action="store_true", help="tracker object_size = the box footprint: a ZED face fit "
                    "shorter than it is anchored at the camera-side edge (Isaac: estimate 5.5 mm towards the ZED, 4.2 -> 1.2 mm "
                    "median error offline; real ZED faces read larger, so mostly inactive - check on the robot first)")
    ap.add_argument("--arrow", action="store_true", help="the box has a dark arrow drawn on its top face (real: black marker "
                    "on the red cube): the tracker reads it from the ZED colour image (session ZED_RGB=1) and the yaw is "
                    "tracked / planned over 360 deg instead of mod 90 (goal yaws then mean where the arrow points)")
    ap.add_argument("--tracker", choices=("object", "cube", "pin", "external"), default="object",
                    help="cube = cube_tracker (colour fit in every camera, one filter; session ZED_RGB=1 GEMINI_DEPTH=1); "
                         "object = object_tracker (depth box fits); pin = pin_tracker.py (wrist colour, needs --tool and "
                         "--pin-hint); external = start no tracker, read /perception/tracks (fake_push_robot.py --track)")
    ap.add_argument("--color-fit", choices=("off", "fallback", "always"), default="off",
                    help="tracker colour fit from the ZED colour image (session ZED_RGB=1; object_tracker color_fit): "
                         "fallback = only when the depth fit misses the tracked box (pusher at the cube)")
    ap.add_argument("--color-name", default="red", help="box colour for --color-fit (color_fit.HUES)")
    ap.add_argument("--wrist-cams", default="camera_1,camera_2", help="wrist cameras the tracker uses with --wrist-fusion "
                    "(match the session's GEMINI_CAMS)")
    ap.add_argument("--wrist-depth-only", action="store_true", help="Geminis run depth-only (session GEMINI_DEPTH=only): "
                    "tracker maps depth with T_color_depth from the hand-eye yaml")
    ap.add_argument("--contact-push", action="store_true", help="tracker: the pusher fingertip (FK) is a one-sided measurement "
                    "of the touched face (pushes the box estimate, pulls <= 1.5 mm, only within 2 s of the last camera fit), "
                    "so contact keeps the track fresh instead of stale (c3push_1221: every touch triggered a retreat)")
    ap.add_argument("--tracker-stride", type=int, default=1, help="object_tracker stride (1 at zed_publisher decimate 2)")
    ap.add_argument("--box-hint", default="", help="x,y: pick the track nearest this if several are on the table")
    ap.add_argument("--near-miss", type=float, default=0.0015, help="declutter: pins short of the grasp margin by less "
                    "than this are pushed only after every clearly blocked pin [m]")
    ap.add_argument("--grasp-margin", type=float, default=0.012, help="declutter: free space required around the "
                    "finger footprints for a pin to count as graspable [m] (perception error margin)")
    ap.add_argument("--sp-guards", choices=["auto", "on", "off"], default="auto", help="set-point editing guards (never "
                    "descend onto the box, descend-first, pin keep-out, height-first): auto = off for --object pin (user "
                    "2026-11-20: too many heuristics; pinpush_1016 descend-first held C3+ back 100-700 times per push), on "
                    "for boxes. The safety aborts (force, table, lag, joint limit, watchdog) are not affected")
    ap.add_argument("--first-contact", choices=["runner", "c3plus"], default="runner", help="who picks the first contact: "
                    "runner = descend at the runner's start point and start C3 there (head-face start, else a fallback "
                    "that may be turned up to 90 deg from the push: pinpush_1619 pushes 1-3 started beside the pin and "
                    "hovered 7-10 s); c3plus = wait at reposition height above that point, C3+ (cp.start_repos) scores "
                    "its own samples and repositions to the best one before the first contact")
    ap.add_argument("--executor", choices=["c3", "line"], default="c3", help="who executes the push: c3 = C3+ (default); "
                    "line = REFERENCE baseline (user 2026-11-24; C3+ stays the controller): the classical push-through-the-"
                    "centre line pusher of Isaac PDGc8L (push_c3plus._line_step: up, over to a standoff 3.5 cm behind the "
                    "pin on the pin -> goal line, vertical descent, push along the line steering back onto it through the "
                    "tracked pin centre, re-approach when > --line-lat off or past the pin). Pushes through the set-point: "
                    "ForceAdapt / ff-force are turned off. The runner's stop rules and safety aborts are unchanged")
    ap.add_argument("--line-v", type=float, default=0.04, help="--executor line: push speed [m/s] (Isaac PDGc8L 0.04)")
    ap.add_argument("--line-k", type=float, default=3.0, help="--executor line: lateral steering gain [1/s]")
    ap.add_argument("--line-lat", type=float, default=0.006, help="--executor line: lateral offset -> re-approach [m]")
    ap.add_argument("--line-lead", type=float, default=0.002, help="--executor line: max set-point lead ahead of the "
                    "measured tip along the push [m] (K 2500 N/m: 2 mm = 5 N, below the force abort); <= 0: no cap (Isaac)")
    ap.add_argument("--line-clear", type=float, default=0.002, help="--executor line: the standoff point's tool disc keeps "
                    "this from every pin footprint (tries 3.5 / 4.5 / 2.5 / 5.5 cm behind) [m]; 0 = always 3.5 cm (Isaac)")
    ap.add_argument("--line-fixdir", choices=["on", "off"], default="on", help="--executor line: keep the push line it "
                    "descended on (re-approach recomputes it) and stop pushing once the pin is past the goal along it; off = "
                    "live pin -> goal direction (Isaac PDGc8L; fake check: 20-40 re-approaches near the goal)")
    ap.add_argument("--flat-push", choices=["auto", "on", "off"], default="auto", help="hold the tip at z_push while C3+ "
                    "is in contact mode (planar pushing; lift / descend only in C3+'s reposition path, which lands at "
                    "sample points that clear every pin outline): auto = on for --object pin")
    ap.add_argument("--declutter-select", choices=["score", "centroid", "hybrid"], default="score", help="declutter: next pin = "
                    "best-scoring push over all pins, or the ungraspable pin furthest from the cluster centroid")
    ap.add_argument("--w-sep", type=float, default=1.0, help="declutter goal: reward per mm of gap between the target "
                    "pose and every other pin, capped at --sep-cap (user 2026-11-19: the high-level planner maximises the "
                    "distance to the other pins; the push itself stops once graspable, --no-stop-graspable). 0 = shortest "
                    "valid push (old)")
    ap.add_argument("--sep-cap", type=float, default=0.03, help="declutter: per-pin cap of the separation reward [m]")
    ap.add_argument("--no-stop-graspable", action="store_true", help="declutter: do NOT end the push as soon as the "
                    "tracked pin is graspable (margin + --stop-buffer) vs the other scanned pins; run to the goal instead")
    ap.add_argument("--stop-buffer", type=float, default=0.002, help="declutter stop: extra grasp margin [m]")
    ap.add_argument("--track-neighbours", type=float, default=0.0, help="[m] --tracker pin: also track the pins within "
                    "this of the pushed pin (wrist cameras) and feed their LIVE poses to the planner's multi-object state, "
                    "the sampler's clearance, the runner's touch-down checks and the declutter neighbour / graspable "
                    "rules (2026-12-01: neighbours frozen at the scan pose; Push Anything assumes every object's state). "
                    "A neighbour without a fit keeps its last pose. 0 = off (scan poses)")
    ap.add_argument("--gated-tracker", choices=("off", "on"), default="off", help="physics-gated pin filter between the "
                    "tracker and the planner (gated_pin_filter.py, src-pa 2026-12-03): a pin the tip does not touch cannot "
                    "move, the tip cannot be inside the pin, track jumps rejected, tip-to-pin offset estimated. The raw "
                    "track is logged (traj obj_raw); stop rules and planner use the filtered pose")
    ap.add_argument("--gated-gate", type=float, default=0.004, help="--gated-tracker: contact margin on the corrected "
                    "tip-pin gap [m]")
    ap.add_argument("--gated-b-learn", choices=("off", "on"), default="off", help="--gated-tracker: learn the tip-to-pin "
                    "offset online (off = keep --gated-b0; pinpush_1114_2: it drifted to 4.6 mm, unvalidated)")
    ap.add_argument("--gated-b0", default="0,0", help="--gated-tracker: initial tip-to-pin offset x,y [m] (true tip = "
                    "measured tip + b)")
    ap.add_argument("--neighbour-overlap", type=float, default=0.0, help="declutter: > 0 = stop the push (-> rescan) only "
                    "when the pushed pin INTERPENETRATES another pin by more than this [m] (tracker swap; real pins cannot "
                    "overlap); contact and touching starts are allowed (Push Anything pushes objects in contact). Replaces "
                    "--neighbour-guard's gap rule. 0 = the gap rule (default)")
    ap.add_argument("--tracker-hold", type=float, default=0.0, help="[m] pin_tracker --hold-gate: while the tip is far from the pin, fits farther than this from the held pose are replaced by it (pinpush_1647_2: the track slid onto a touching neighbour at the look pose); 0 = off")
    ap.add_argument("--room-stop", choices=("off", "on"), default="off", help="declutter make-room steps (blocker / loosening, pin already graspable): stop as soon as the rest of the plan is valid (pin_plan.rest_valid) with the pin where it is "
                    "(instead of running to the exact target)")
    ap.add_argument("--neighbour-contact", choices=("stop", "continue"), default="stop", help="declutter, with --neighbour-overlap: 'continue' = an overlap that appears while the tip is in contact with the pushed pin (tip gap <= --neighbour-contact-gap) does not stop the push (pile contact); with the tip away it stops as before")
    ap.add_argument("--neighbour-contact-gap", type=float, default=0.005, help="[m] tip-pin gap that counts as pushing for --neighbour-contact continue (measured contact shows 0-3 mm)")
    ap.add_argument("--neighbour-guard", type=float, default=0.0015, help="declutter: stop the push (-> rescan) when "
                    "the tracked pin's footprint is closer than this to another scanned pin (contact, or the tracker slid "
                    "onto that pin: pinpush_1152) [m]; <= 0 = off")
    ap.add_argument("--push-plan", default="", help="declutter: execute the first step of this pin_plan.py plan (same pin "
                    "list as --pins-json) instead of planning here; no steps = nothing to do")
    ap.add_argument("--loosen-tol", type=float, default=0.008, help="declutter plan: goal tolerance of a loosening step "
                    "(it has no graspable stop) [m]")
    ap.add_argument("--blocker-stop", choices=["target", "freed"], default="target", help="declutter blocker steps (pin "
                    "already graspable): target = run to the target within --loosen-tol (default); freed = stop when the "
                    "pins it frees (freed_by) are graspable, once the pin moved >= 5 mm; blockers that free none keep "
                    "target. Port of declutter_e2e 88d3285 (e2e A/B: target 118/125, freed 119/125, blocker push median "
                    "4.3 vs 1.9 s)")
    ap.add_argument("--blocker-timeout", type=float, default=0.0, help="declutter blocker steps' timeout [s] (0 = --timeout)")
    ap.add_argument("--ff-force", choices=["off", "on"], default="off", help="send C3+'s planned contact force (Command.f, "
                    "horizontal part) as the controller's feed-forward wrench (MpcCommand.wrench -> F_ff_). Without it the "
                    "planned force is dropped and the tip only pushes with K x set-point lag (2026-11-20: median ~1 N toward "
                    "the pin, about the FR3's residual breakaway 0.74-0.9 N; the pin static 57 %% of the C3 contact time). "
                    "Only in C3 mode with the tip at push height; zero in every other publish (moves, holds, lifts, aborts)")
    ap.add_argument("--sp-bias-comp", type=float, default=0.0, help="[m] opt-in (ci-mpc-45 11-24): estimate the steady "
                    "set-point - measured tip offset in FREE space (tip >= 15 mm from the pin, set-point slow; robot ~2.3 mm "
                    "in +x, the impedance never integrates it out) and add it to every command, so the tip goes where the "
                    "planner sends it; the estimate is clipped to this norm. 0 = off")
    ap.add_argument("--push-integral", choices=["off", "on"], default="off",
                    help="controller integral (MpcCommand.integral_enabled) also during C3 / repositioning, not only in "
                         "hold: removes the impedance steady offset (~2.3 mm, 11-24/11-25) so the tip reaches C3's "
                         "set-point; bounded by the controller's integrator_limits (2.5 N xy). 2026-11-25")
    ap.add_argument("--ff-adapt", choices=["off", "on"], default="off", help="push force from the OBSERVED object "
                    "motion (push_c3plus.ForceAdapt): k rises while in contact (C3+'s contact gap) and the object makes "
                    "no progress, falls fast when it moves faster than 10 mm/s; sent as the controller feed-forward along "
                    "C3+'s planned push direction (contact normal when that is ~0), capped by --ff-max. No object mass "
                    "needed. Replaces --ff-force when on")
    ap.add_argument("--conv-gate", choices=["off", "on"], default="off", help="do not execute a C3 plan whose last ADMM "
                    "violation exceeds --viol-warn: hold the tip instead (pinpush_1359 push 7: an unconverged plan drove "
                    "the pin 9 cm toward the base)")
    ap.add_argument("--away-stop", type=float, default=0.0, help="stop the push (reason 'away') when the object's goal "
                    "error grows this far above its minimum in this push [m]; 0 = off")
    ap.add_argument("--ffa", action="append", default=[], metavar="KEY=VAL",
                    help="--ff-adapt: ForceAdapt overrides (up, tau, v_lo, v_hi, gap, win, win_fast), e.g. --ffa up=2.5 "
                         "(2026-11-23: CMA-ES cma1 learned up 1.9-3.0 N/s, v_hi 23-30 mm/s)")
    ap.add_argument("--ff-max", type=float, default=5.0, help="--ff-force: safety clip of |F_xy| [N], well below "
                    "--max-force (unconverged C3 plans can carry large forces; the abort must not trip on our own push)")
    ap.add_argument("--keep-free", action="store_true", help="declutter: never pick a push that makes a graspable pin "
                    "ungraspable")
    ap.add_argument("--pin-hint", default="", help="--tracker pin: x,y[,yaw_deg] of the pin to track (e.g. from tool look / "
                    "push); also used as --box-hint. 'auto' (needs --zed-stills): the ZED finds the pins and, without "
                    "--goal / --goal-rel, the declutter planner (ci_mpc_planner.declutter.plan_push) picks the pin AND its "
                    "goal; with a goal given, the most isolated pin. x,y with --zed-stills: snapped to the nearest ZED pin "
                    "(<= 4 cm), so a rough hint is enough")
    ap.add_argument("--pins-json", default="", help="pin mode: plan on this scan (tool_session_real.py pinsee "
                    "<run>/pinsee/pins.json: SAM + CAD fit, >= 2 wrist views per pin) instead of the ZED detection; "
                    "refuses if the scan is not trusted")
    ap.add_argument("--zed-stills", default="", help="--object pin: directory of zed_publisher.py --save-dir stills "
                    "(HD720 grey + zed_calib.json; the pinpush preset passes it): pin detection for --pin-hint")
    ap.add_argument("--zed-margin", type=float, default=0.0, help="--object pin: ZED pin detection over the region + this "
                    "[m]; pins in the margin are obstacles only (0: a wider area made detection hang, 2026-11-17)")
    ap.add_argument("--zed-roi", default="", help="--object pin: x0,x1,y0,y1 ZED detection area instead of the region "
                    "(+ --zed-margin); detection over the whole region takes ~75 s, around the cluster a few s")
    ap.add_argument("--zed-fresh", type=float, default=0.0, help="--object pin: wait (<= this many s) for a ZED still "
                    "newer than the runner start (push loop: the arm is out of the ZED view by then)")
    ap.add_argument("--clear-pose", default="", help="--object pin: x,y,z pusher centre [m] to go to after the push "
                    "(out of the ZED view for the next detection; the pinpush loop passes the home position)")
    ap.add_argument("--max-pin-offset", type=float, default=0.015, help="--object pin: abort before contact when the wrist "
                    "track is farther than this from the chosen (ZED) pin [m] (pinpush_1646: wrong pin, 42 mm)")
    ap.add_argument("--hand-yaw", choices=["auto", "cost", "fixed", "face"], default="auto", help="hand yaw: "
                    "cost = hand_yaw.py (joint travel + joint-limit barrier + wrist-camera view of the pin + turn), "
                    "chosen at the look and start poses, held during the push; fixed = keep the start yaw; face = turn "
                    "the pad to the contacted face (flat pad); auto = cost with --tool, else face")
    ap.add_argument("--joint-margin", type=float, default=0.12, help="watchdog: abort (lift) when a joint gets this close "
                    "to its FR3 position limit [rad] (pinpush_0950: joint 7 past its limit -> reflex)")
    ap.add_argument("--start-head", type=float, default=0.025, help="--object pin: start this far from the head face "
                    "that best opposes the push (C3+ touches the head only); 0 = the old start behind the pin centre [m]")
    ap.add_argument("--look-back", type=float, default=0.03, help="--object pin: the look pose this far behind the pin "
                    "(opposite the push), then beside it if no track; 0 = straight over it (shaft can hide it) [m]")
    ap.add_argument("--look-z", type=float, default=0.06, help="--object pin: before tracking, the pusher goes this high "
                    "[m] above the table over the pin so both wrist cameras see it (tool session look / pinscan: 5-6 cm "
                    "worked); 0 = track from the current pose")
    ap.add_argument("--perceive-time", type=float, default=20.0)
    ap.add_argument("--perc-hold", type=float, default=1.0, help="box track older than this -> hold the pusher [s]")
    ap.add_argument("--cam-stale", type=float, default=0.0, help="also hold / retreat when the box had no CAMERA fit for "
                    "this long [s] (contact / static-hold updates keep the track stamp fresh while the hand hides the box; "
                    "Isaac ovn_ho: frozen 68 s). 0 = off; must exceed the contact coast (2 s), e.g. 4")
    ap.add_argument("--no-viz", dest="viz", action="store_false", help="don't publish the live viewer topics "
                    "(/c3plus/viz/*, /perception/viz*; scripts/real/c3_viz.py, view with scripts/real/viewer.sh)")
    ap.add_argument("--perc-abort", type=float, default=6.0, help="box track older than this AFTER the retreat -> abort [s]")
    ap.add_argument("--z-first", type=float, default=0.01, help="if the set-point has to change height by more than this "
                    "[m], change height first and hold xy (down-then-over / up-then-over). With only the 0.05 m/s vertical "
                    "limit, a plan resumed from the retreat height went diagonally down and the fingertips landed on the "
                    "cube's top edge (c3push_1221: -16 N z abort); <= 0 = off")
    ap.add_argument("--plan-blend", type=float, default=0.12, help="cross-fade from the old to a new plan over this [s] "
                    "(smoothstep) instead of switching instantly: solves take ~120 ms on the robot PC (> --period 0.07), "
                    "and consecutive plans disagreed by up to 13.8 mm at the switch (c3push_1202: 30 set-point steps > 5 mm "
                    "in 15 s, set-point clipped by the speed limit / leash in 47 %% of samples); 0 = off")
    ap.add_argument("--retreat-z", type=float, default=0.13, help="stale box track: lift the pusher to table + this, then "
                    "move it to the start side of the last box estimate (--start-back along the radial), out of the ZED's "
                    "line of sight; <= 0 = old behaviour (freeze in place). c3push_1202: the pusher ended on the ZED side of "
                    "the cube and freezing there kept the hand in the line of sight until the 6 s abort (src-3f/af)")
    # robot / frames
    ap.add_argument("--urdf", default=os.path.expanduser("~/ci_mpc_assets/fr3_spacer3.urdf"))
    ap.add_argument("--ee-profile", default=os.path.join(HERE, "desk_ee_hand_2x_gemini_v2.endeffector-profile.json"))
    ap.add_argument("--joint-offsets", default=os.path.join(ROOT, "ci_mpc_perception", "config", "wrist_gemini_handeye.yaml"),
                    help="yaml with joint_offsets_rad (src-5d kin_calib), or none")
    ap.add_argument("--ee-radius", type=float, default=PAD_HALF)
    ap.add_argument("--pusher-offset", type=float, default=TIP_Z - PAD_HALF - TCP_Z)
    ap.add_argument("--tool", default="", help="tool_tip.yaml (tool_tip_calib.py / tool_tip_zed.py): pusher = the held "
                    "tool (pin sorting: a screwdriver). Overrides --pusher-offset / --ee-radius with the calibrated 3D "
                    "pusher centre (flange frame -> TCP frame) and shaft radius. Lower --z-floor / --table-guard with it.")
    ap.add_argument("--z-push", type=float, default=-1.0, help="pusher centre height above the table for pushes [m]; "
                    "< 0: clip(H / 2, ee_radius + 6 mm, 31 mm) (box rule)")
    # safety
    ap.add_argument("--max-speed", type=float, default=0.20, help="set-point speed limit [m/s]")
    ap.add_argument("--max-lag", type=float, default=0.04, help="abort if the pusher is this far from the set-point [m]")
    ap.add_argument("--max-lag-time", type=float, default=0.25, help="... for this long [s]")
    ap.add_argument("--max-force", type=float, default=15.0, help="abort above this external force for --max-force-time "
                    "[N] (was 25 N / 0.1 s: can never beat Franka's ~20 N cartesian_reflex, c3push_1140 hit -19.7 N)")
    ap.add_argument("--max-force-time", type=float, default=0.05, help="[s]")
    ap.add_argument("--max-rot-speed", type=float, default=0.6, help="hand orientation set-point rate limit [rad/s]: the "
                    "planner's yaw changes (repos, face_yaw) arrive as 25-70 deg steps; unlimited, they whipped joint 7 to "
                    "3.9 rad/s (> its 2.6 limit) and excited the 37 Hz buzz again (c3push_1146: 3.4 Nm hf tau_d j4). "
                    "10-29 pushes: --w-max 0.4")
    ap.add_argument("--leash", type=float, default=0.006, help="per axis, the commanded set-point stays within this of the "
                    "measured pusher [m] (6 mm x K 2500 = 15 N < the controller's 18 N clamp, which otherwise swallows the "
                    "damping: c3push_1140 lagged 44 mm and overshot 15 mm into the table); velocity ff is zeroed on a "
                    "leashed axis; <= 0 = off")
    ap.add_argument("--table-guard", type=float, default=0.012, help="abort + lift if the pusher centre, or its predicted "
                    "stop at 3 m/s^2, is below table + this [m]; <= 0 = off")
    ap.add_argument("--gripper-max-width", type=float, default=0.002, help="refuse to start if /franka_gripper/joint_states "
                    "reports a wider opening [m] (pusher = closed fingertips); < 0 = skip the check")
    ap.add_argument("--z-floor", type=float, default=0.012, help="pusher centre at least this above the table [m]")
    ap.add_argument("--reach", default="0.25,0.80", help="pusher xy radius limits from the base axis [m]")
    ap.add_argument("--log-yaw-inputs", action="store_true", help="(opt-in, 2026-12-10; prepared, NOT deployed) log every "
                    "hand-yaw cost choice with its inputs to summary.json hand_yaw_inputs: stage (look / start), the joint "
                    "state q passed to the chooser, pusher target, pin pose, current yaw, chosen yaw and every candidate's "
                    "cost: lets the sim port (s1_planner.RobotApproach) be checked one-to-one on hardware runs")
    ap.add_argument("--fix-ee-velocity", action="store_true", help="(opt-in, 2026-12-10; part of the prepared robot "
                    "stop-and-go mode, NOT deployed) pusher velocity from J(q) dq with pin.computeJointJacobians: fk() read "
                    "data.J after forwardKinematics only, which leaves J = 0, so the planner's pusher velocity was always 0 "
                    "(same bug as the Isaac runner, PROGRESS 2026-12-10). Default off = unchanged behaviour")
    ap.add_argument("--stop-and-go", action="store_true", help="(opt-in, 2026-12-10; prepared, NOT deployed) the S1 / H1 "
                    "stop-and-go execution of the sim (s1_episode rules): SETTLE (hold the last set-point, zero velocity, "
                    "integral off, until the tip < settle v_pusher and the tracked pin < settle v_obj, at most settle_max) "
                    "-> PLAN from that settled state (latency compensation off: needs --set cp.use_predicted_x0=False; "
                    "cp.progress_window_s counts executed pushing) -> EXECUTE --sg-k knot intervals from the moment the "
                    "plan arrives -> SETTLE ... H1 rules: goal = 5 mm AND cp.ang_tol on a settled state, --timeout 90, "
                    "no graspable stop / neighbour guard / away stop (asserted)")
    ap.add_argument("--sg-k", type=int, default=4, help="--stop-and-go: knot intervals executed per plan")
    ap.add_argument("--preset", default="", help="(opt-in, 2026-12-15) robot_preset.py preset, e.g. h1_pin_best: the "
                    "planner settings and runner args of a sim run_config (the source of truth), plus that preset's listed "
                    "intentional deviations. Command-line --set entries are dropped (printed); use --preset-set")
    ap.add_argument("--preset-set", action="append", default=[], metavar="cp.KEY=VAL", help="--preset: a deliberate "
                    "planner deviation on top of the preset (recorded in summary.json args)")
    ap.add_argument("--preset-arg", action="append", default=[], metavar="ARG=VAL", help="--preset: a deliberate runner "
                    "argument deviation (e.g. start_head=0.025), applied after the preset and printed")
    ap.add_argument("--dump-planner-cfg", default="", help="write the effective planner cfg (planner_cfg, args) as JSON "
                    "and exit BEFORE any ROS / robot connection (no motion); the other pins are assumed present (declutter "
                    "loop). robot_preset.py diff compares it with the sim run_config")
    ap.add_argument("--sg-settle", default="0.001,0.002,0.5", help="--stop-and-go: v_obj [m/s], v_pusher [m/s], max [s]")
    return ap.parse_args(argv)


def _descendants(pid):
    """All descendant PIDs of pid (from /proc), deepest first."""
    kids = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            ppid = int(open(f"/proc/{d}/stat").read().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            continue
        kids.setdefault(ppid, []).append(int(d))
    out, stack = [], [pid]
    while stack:
        p_ = stack.pop()
        for c_ in kids.get(p_, []):
            out.append(c_)
            stack.append(c_)
    return out[::-1]


def planner_cfg(a, over, table_z, other_polys, zinfo):
    """the planner cfg dict for the solver process (w_init); also applies the runner's pin / neighbour rules to over
    (in place, as before 2026-12-15). Shared by the push and --dump-planner-cfg."""
    cfg = dict(object=a.object, mass=a.mass, mu_ee=a.mu_ee, mu_ground=a.mu_ground, ee_radius=a.ee_radius, N=a.N,
               admm=a.admm, samples=a.samples, seed=a.seed, g_scale=a.g_scale, over=over, aware=bool(other_polys),
               route=False, route_mode="pose", multi=int(a.multi), table_z=table_z, obs_r_min=0.004,
               executor=a.executor, line_v=a.line_v, line_k=a.line_k, line_lat=a.line_lat, period=a.period,
               line_lead=(a.line_lead if a.line_lead > 0 else None), line_clear=a.line_clear,
               line_others=[list(o_) for o_ in zinfo.get("others", [])], line_fixdir=a.line_fixdir == "on")
    # the other pins (static, from the scan / ZED) as planner obstacles: sampler rejects touch-downs on them, the LCS
    # sees them as fixed discs
    if other_polys and not any(v.startswith("cp.obstacle_clearance") for v in a.set):
        over["cp"]["obstacle_clearance"] = 0.004     # 12 mm (+ disc inflation) blocked every side in a cluster
    if a.object == "pin" and not any(v.startswith("cp.sample_parts") for v in a.set):
        over["cp"]["sample_parts"] = (0,)            # touch-downs on the square head only (pinpush_1134 analysis)
    if other_polys and not any(v.startswith("pp.n_obstacle") for v in a.set):
        # neighbours only as a sampler keep-out (+ the set-point guard), NOT as fixed walls in the LCS: fake robot on
        # the pinpush_1114 scan, pin 1: LCS walls -> TIMEOUT (27-34 repositions), sampler-only -> reached 23 s, 5 repos
        over["pp"]["n_obstacle"] = 0
    return cfg


def main():
    a = parse_args()
    if a.preset:
        import robot_preset
        robot_preset.apply(a, a.preset)
    if a.stop_and_go:
        # H1 rules of the sim (user 2026-12-10): attempt = one goal, 5 mm + ang_tol on a settled state within --timeout;
        # no task-level stop rules; latency compensation off; the C3 executor only
        assert a.executor == "c3", "--stop-and-go: C3 executor only"
        assert any(v.replace(" ", "") == "cp.use_predicted_x0=False" for v in a.set), \
            "--stop-and-go needs --set cp.use_predicted_x0=False (no latency compensation)"
        assert a.no_stop_graspable and a.neighbour_guard <= 0 and a.away_stop <= 0, \
            "--stop-and-go (H1 rules): --no-stop-graspable --neighbour-guard 0 (and no --away-stop)"
        a.plan_blend = 0.0                      # every plan starts from rest at its own knot 0: no blending
        a.conv_gate = "off"
    if a.sp_guards == "auto":
        a.sp_guards = "off" if a.object == "pin" else "on"
    if a.flat_push == "auto":
        a.flat_push = "on" if a.object == "pin" else "off"
    if a.first_contact == "c3plus" and a.executor == "c3":
        a.set = list(a.set) + ["cp.start_repos=True"]
    if a.executor == "line" and (a.ff_adapt == "on" or a.ff_force == "on"):
        print("push_c3plus_real: --executor line pushes through its set-point (lead cap --line-lead): ForceAdapt / "
              "ff-force turned OFF", flush=True)
        a.ff_adapt, a.ff_force = "off", "off"
    if a.executor == "line" and not any(v.startswith("cp.position_only") for v in a.set):
        # the line pusher steers position only (no yaw control); declutter pushes stop on graspable / loosen tol anyway.
        # Fake check: 3 of 8 single goals timed out within 5-7 mm with the pin turned 35-60 deg by the transverse push
        a.set = list(a.set) + ["cp.position_only=True"]
    if a.sp_guards == "off":
        a.z_first = 0.0                  # height-first edit off for pins (C3+'s reposition path orders up / over / down)
    if a.hand_yaw == "auto":
        a.hand_yaw = "cost" if a.tool else "face"
    FIXED_K, FIXED_D = [0.0] * 6, [0.0] * 6
    if a.fixed_gains:
        for line in open(a.fixed_gains):
            t_ = line.strip()
            if t_.startswith("stiffness:"):
                FIXED_K = [float(v) for v in json.loads(t_.split(":", 1)[1].split("#")[0])]
            elif t_.startswith("damping:"):
                FIXED_D = [float(v) for v in json.loads(t_.split(":", 1)[1].split("#")[0])]
        assert len(FIXED_K) == 6 and len(FIXED_D) == 6 and any(FIXED_D), f"stiffness / damping not found in {a.fixed_gains}"
        print(f"push_c3plus_real: fixed gains from {a.fixed_gains}: K {FIXED_K} D {FIXED_D}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    region = [float(v) for v in a.region.split(",")]
    reach = [float(v) for v in a.reach.split(",")]
    spec = make_object(a.object, a.mass)
    if a.object == "pin":
        # pin sorting (2026-11-17): the planner uses the pin's parts (head box + shank); the runner's box-only code
        # (keep-out zone, viewer, size check) gets the pin FOOTPRINT box 39 x 10 x 10 mm. No yaw symmetry (head / shank).
        from types import SimpleNamespace
        p0 = SimpleNamespace(kind="box", size=(0.0195, 0.005, 0.005), pos=(-0.0035, 0.0, 0.0))
        H = 0.010
        sym = 2 * np.pi
        pc.OBJ_PARTS = [((float(q_.pos[0]), float(q_.pos[1])), tuple(q_.size[:2])) for q_ in spec.parts]
    else:
        p0 = spec.parts[0]
        assert len(spec.parts) == 1 and p0.kind == "box", "real runner: single boxes or --object pin"
        H = 2 * p0.size[2]
        sym = np.pi / 2 if abs(p0.size[0] - p0.size[1]) < 1e-6 else np.pi
        if a.arrow:                              # arrow on the top face: yaw observable over 360 deg (planner + tracker)
            sym = 2 * np.pi
        pc.OBJ_PARTS = [((0.0, 0.0), tuple(p0.size[:2]))]

    # ---- planner settings: Isaac defaults, real-robot adjustments, then --set
    if a.tool:                                   # shaft radius now (z_push rule, guards); centre later (needs the URDF)
        import yaml                              # main() imports yaml further down: without this, yaml is unbound here
        a.ee_radius = float(yaml.safe_load(open(a.tool))["radius"])
    z_push = float(np.clip(H / 2, a.ee_radius + 0.006, 0.031)) if a.z_push < 0 else a.z_push
    if z_push < a.z_floor + 1e-9:
        sys.exit(f"z_push {z_push * 1e3:.1f} mm <= --z-floor {a.z_floor * 1e3:.1f} mm: the floor clamp would hold the "
                 f"pusher above its push height (lower --z-floor / --table-guard for the tool)")
    sets = PLANNER_DEFAULTS + [f"cp.yaw_symmetry={sym}", f"cp.z_push={z_push}", f"cp.repos_speed={a.repos_speed}",
                               f"cp.ws_lo=({region[0] - a.ws_margin},{region[2] - a.ws_margin})",
                               f"cp.ws_hi=({region[1] + a.ws_margin},{region[3] + a.ws_margin})"] + a.set
    over = {"cp": {}, "c3": {}, "pp": {}}
    for s in sets:
        k, v = s.split("=", 1)
        grp, key = k.split(".", 1)
        try:
            v = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            pass
        over[grp][key] = v
    if a.declutter_cost:
        from push_c3plus import apply_declutter_cost
        apply_declutter_cost(a, over)
        print(f"push_c3plus_real: declutter cost ({a.declutter_cost}), N {a.N}", flush=True)
    for grp, cls in (("cp", ControllerParams), ("c3", C3Options), ("pp", PlannerParams)):
        bad = set(over[grp]) - set(cls.__dataclass_fields__)
        assert not bad, f"--set: unknown {grp} fields {bad}"

    def travel(base):
        # travel height rule (= sim, pin_approach.travel_z, user 2026-12-11; prepared, not deployed): travel moves stay
        # >= object top H + rod radius + 10 mm; returns base itself when it is already high enough (pins: 30 mm > 23 mm)
        need = H + a.ee_radius + 0.010
        return need if need > base else base
    _rh = over["cp"].get("repos_height", ControllerParams().repos_height)
    if travel(_rh) is not _rh:
        over["cp"]["repos_height"] = travel(_rh)
        print(f"push_c3plus_real: travel height rule: repos_height {_rh * 1e3:.1f} -> {travel(_rh) * 1e3:.1f} mm", flush=True)
    cp_ = ControllerParams(**over["cp"])
    z_push = cp_.z_push
    if a.dump_planner_cfg:
        tz_ = float(a.table_z) if a.table_z != "auto" else None
        cfg_ = planner_cfg(a, over, tz_, [True], {})
        json.dump(dict(planner_cfg=cfg_, args=vars(a), defaults=vars(parse_args([])),
                       loop_env={k: v for k, v in os.environ.items() if k.startswith(("PIN_", "DECLUTTER_"))}),
                  open(a.dump_planner_cfg, "w"), indent=1, default=str)
        print(f"push_c3plus_real: planner cfg -> {a.dump_planner_cfg} (no ROS, no motion)", flush=True)
        return 0

    import pinocchio as pin
    import rclpy
    import yaml
    from ci_mpc_msgs.msg import MpcCommand
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image, JointState
    try:
        from franka_msgs.msg import FrankaRobotState
    except ImportError:
        FrankaRobotState = None

    # ---- kinematics: nominal (= the controller's model) and corrected (joint offsets, = the camera calibration frame)
    full = pin.buildModelFromUrdf(a.urdf)
    model = pin.buildReducedModel(full, [j for j in range(1, full.njoints) if full.names[j] not in ARM], pin.neutral(full))
    data = model.createData()
    fid, flange = model.getFrameId("fr3_hand_tcp"), model.getFrameId("fr3_link8")
    q_off = np.zeros(7)
    if a.joint_offsets.lower() != "none":
        q_off = np.array(yaml.safe_load(open(a.joint_offsets))["joint_offsets_rad"], float)
    # EE profile check: the controller tracks the profile TCP; this script commands fr3_hand_tcp of the URDF
    tcp = json.load(open(a.ee_profile))["tcp"]
    F_T_EE = pin.SE3(pin.rpy.rpyToMatrix(*(tcp["rotation"][k] for k in ("roll", "pitch", "yaw"))),
                     np.array([tcp["translation"][k] for k in ("x", "y", "z")]))
    pin.framesForwardKinematics(model, data, pin.neutral(model))
    d_ee = (data.oMf[flange] * F_T_EE).actInv(data.oMf[fid])
    if np.linalg.norm(d_ee.translation) > 1e-3 or np.linalg.norm(pin.log3(d_ee.rotation)) > 1e-2:
        sys.exit(f"EE profile {os.path.basename(a.ee_profile)} != {os.path.basename(a.urdf)} fr3_hand_tcp "
                 f"({np.round(d_ee.translation * 1e3, 1).tolist()} mm): every command would be off")

    # pusher centre in the TCP (fr3_hand_tcp) frame: default on the TCP z axis (closed fingertips); --tool: the calibrated
    # tool (flange-frame pusher centre -> TCP frame through the URDF's flange -> fr3_hand_tcp transform)
    OFF = np.array([0.0, 0.0, a.pusher_offset])
    yawc = None                                    # --hand-yaw cost: hand_yaw.YawChooser
    if a.tool:
        tl = yaml.safe_load(open(a.tool))
        T_f_tcp = data.oMf[flange].actInv(data.oMf[fid])                 # tcp in flange (neutral q; fixed joints)
        pcf = np.array(tl["pusher_centre_flange"], float)
        if tl.get("tipcheck_tip_z"):               # ruler-verified length (tool_1423: ZED within 1 mm, SAM / depth 6-8 long)
            tipf, axf = np.array(tl["tip_flange"], float), np.array(tl["axis_flange"], float)
            tipf = tipf + axf * ((float(tl["tipcheck_tip_z"]) - tipf[2]) / axf[2])
            pcf = tipf - float(tl["radius"]) * axf
            print(f"push_c3plus_real: tool length from the ruler tipcheck: tip {tipf[2] * 1e3:.1f} mm below the flange",
                  flush=True)
        OFF = T_f_tcp.actInv(pcf)
        a.ee_radius = float(tl["radius"])
        if a.hand_yaw == "cost":
            import hand_yaw as HY
            import plan_ik_check as pik
            yawc = HY.YawChooser(pik.Arm(pik.URDF, a.ee_profile), OFF,
                                 (np.array(tl["tip_flange"], float), np.array(tl["axis_flange"], float),
                                  float(tl["radius"])), HY.load_handeye(), HY.INTR_DEFAULT, 0.0)
        print(f"push_c3plus_real: tool {a.tool}: pusher centre (TCP frame) {np.round(OFF * 1e3, 2).tolist()} mm, radius "
              f"{a.ee_radius * 1e3:.2f} mm{'; ' + '; '.join(tl['warnings']) if tl.get('warnings') else ''}", flush=True)
        if "LOWER BOUND" in str(tl.get("axial", "")):
            print("push_c3plus_real: WARNING tool axial length is the wrist LOWER BOUND (run tool_tip_zed.py): the tip may "
                  "be up to ~5 mm lower than modelled", flush=True)

    def fk(q, dq=None):
        if dq is None:
            pin.framesForwardKinematics(model, data, q)
            return data.oMf[fid].copy(), None
        pin.forwardKinematics(model, data, q, dq)
        if a.fix_ee_velocity:
            pin.computeJointJacobians(model, data, q)      # fills data.J (getFrameJacobian reads it)
        pin.updateFramePlacements(model, data)
        return data.oMf[fid].copy(), pin.getFrameJacobian(model, data, fid, pin.LOCAL_WORLD_ALIGNED) @ dq

    rclpy.init()
    node = rclpy.create_node("push_c3plus_real")
    st = {"q": None, "dq": np.zeros(7), "js_t": None, "tau": None, "tau_t": None, "mode": None,
          "f_ext": np.zeros(3), "f_hi_t": None}

    def on_js(m):
        if not all(n in m.name for n in ARM):
            return
        idx = [m.name.index(n) for n in ARM]
        st["q"] = np.array([m.position[i] for i in idx])
        st["dq"] = np.array([m.velocity[i] for i in idx]) if len(m.velocity) == len(m.name) else np.zeros(7)
        st["js_t"] = time.monotonic()
        tau = tuple(m.effort[i] for i in idx) if len(m.effort) == len(m.name) else None
        if tau is None or tau != st["tau"]:     # measured torques are never bit-identical; frozen after a reflex
            st["tau"], st["tau_t"] = tau, time.monotonic()

    def on_rs(m):
        st["mode"] = m.robot_mode
        st["f_t_ee"] = np.array([m.f_t_ee.pose.position.x, m.f_t_ee.pose.position.y, m.f_t_ee.pose.position.z])
        st["m_ee"] = m.inertia_ee.inertia.m
        w = m.o_f_ext_hat_k.wrench.force
        st["f_ext"] = np.array([w.x, w.y, w.z])

    node.create_subscription(JointState, "/joint_states", on_js, qos_profile_sensor_data)
    if FrankaRobotState is not None:
        node.create_subscription(FrankaRobotState, "/franka_robot_state_broadcaster/robot_state", on_rs, 10)
    pub = node.create_publisher(MpcCommand, "/cartesian_impedance_controller/mpc_command", qos_profile_sensor_data)

    def spin(sec=0.0):
        t_end = time.monotonic() + sec
        rclpy.spin_once(node, timeout_sec=0.0005)
        while time.monotonic() < t_end:
            rclpy.spin_once(node, timeout_sec=0.001)

    t0w = time.monotonic()
    # 20 s (pinpush_1313: a fresh node right after the scan process exited saw no /joint_states in 5 s although the
    # broadcaster published throughout - DDS discovery, not the robot)
    while st["q"] is None and time.monotonic() - t0w < 20.0:
        spin(0.05)
    if st["q"] is None:
        sys.exit("no /joint_states with the 7 FR3 joints within 20 s")
    if time.monotonic() - t0w > 5.0:
        print(f"push_c3plus_real: /joint_states only after {time.monotonic() - t0w:.1f} s (DDS discovery)", flush=True)

    def ee():
        """(pusher centre true [base], velocity, R true, dp model-true, R model R_true^T) at the current joint state."""
        q, dq = st["q"], st["dq"]
        Mt, Jv = fk(q + q_off, dq)
        Mn, _ = fk(q)
        R = Mt.rotation
        p = Mt.translation + R @ OFF
        w = Jv[3:]
        v = Jv[:3] + np.cross(w, R @ OFF)
        return p, v, R, Mn.translation - Mt.translation, Mn.rotation @ R.T

    # the ACTIVE Desk end-effector profile, as the robot reports it (F_T_EE, EE mass), must be --ee-profile: the controller
    # tracks its TCP and libfranka compensates its mass (wrong profile = every command off / the arm sags or lifts)
    t0w = time.monotonic()
    while "f_t_ee" not in st and FrankaRobotState is not None and time.monotonic() - t0w < 3.0:
        spin(0.05)
    prof_mass = json.load(open(a.ee_profile))["inertial"]["mass"]
    if "f_t_ee" in st and np.any(st["f_t_ee"]):
        d_t = float(np.linalg.norm(st["f_t_ee"] - F_T_EE.translation))
        d_m = abs(st["m_ee"] - prof_mass)
        print(f"push_c3plus_real: robot's active EE: TCP {np.round(st['f_t_ee'] * 1e3, 1).tolist()} mm, mass {st['m_ee']:.3f} kg "
              f"(--ee-profile {os.path.basename(a.ee_profile)}: {np.round(F_T_EE.translation * 1e3, 1).tolist()} mm, "
              f"{prof_mass:.3f} kg)", flush=True)
        if d_t > 1e-3 or d_m > 0.02:
            sys.exit(f"REFUSED: the Desk end-effector profile active on the robot is not {os.path.basename(a.ee_profile)} "
                     f"(TCP off by {d_t * 1e3:.1f} mm, mass by {d_m:.3f} kg): activate it in Desk (Settings > End effector)")
    else:
        print("push_c3plus_real: WARNING robot state reports no EE frame (fake robot?): Desk profile not checked", flush=True)
    p_now, _, R_now, dp_mt, _ = ee()
    print(f"push_c3plus_real: pusher centre {np.round(p_now, 4).tolist()} m (joint offsets "
          f"{'on' if q_off.any() else 'off'}: nominal - corrected {np.round(dp_mt * 1e3, 1).tolist()} mm), "
          f"robot mode {MODES.get(st['mode'], st['mode'])}", flush=True)

    # ---- table height from the ZED (one depth frame), flatness / height check
    zcfg = yaml.safe_load(open(a.camera_config))
    zk = next(k for k in zcfg["static_cameras"] if k["name"] == a.zed)
    T_bz = np.array(zk["T_base_optical"], float)
    zbuf = {}
    node.create_subscription(CameraInfo, f"/{a.zed}/color/camera_info", lambda m: zbuf.__setitem__("info", m), 10)
    node.create_subscription(Image, f"/{a.zed}/depth/image_raw", lambda m: zbuf.__setitem__("depth", m), 2)
    t0w = time.monotonic()
    while not ("info" in zbuf and "depth" in zbuf) and time.monotonic() - t0w < 15.0:
        spin(0.05)
    if "depth" not in zbuf or "info" not in zbuf:
        sys.exit(f"no /{a.zed}/depth/image_raw + camera_info within 15 s (zed_publisher.py running? same ROS_DOMAIN_ID?)")
    m, k = zbuf["depth"], zbuf["info"].k
    dimg = np.frombuffer(m.data, np.uint16).reshape(m.height, m.width).astype(float) / 1000.0
    vv, uu = np.mgrid[0:m.height, 0:m.width]
    ok = dimg > 0
    pcam = np.stack([(uu[ok] - k[2]) * dimg[ok] / k[0], (vv[ok] - k[5]) * dimg[ok] / k[4], dimg[ok]], 1)
    P = pcam @ T_bz[:3, :3].T + T_bz[:3, 3]
    inreg = (P[:, 0] > region[0]) & (P[:, 0] < region[1]) & (P[:, 1] > region[2]) & (P[:, 1] < region[3])
    S = P[inreg & (np.abs(P[:, 2] - a.table_z_expect) < 0.15)]
    table = dict(n=int(len(S)))
    if len(S) > 500:
        h, e = np.histogram(S[:, 2], bins=np.arange(a.table_z_expect - 0.15, a.table_z_expect + 0.15, 0.002))
        pk = e[h.argmax()] + 0.001
        T_ = S[np.abs(S[:, 2] - pk) < 0.006]
        A = np.c_[T_[:, 0], T_[:, 1], np.ones(len(T_))]
        c, *_ = np.linalg.lstsq(A, T_[:, 2], rcond=None)
        tilt = float(np.degrees(np.arctan(np.hypot(c[0], c[1]))))
        zc = float(c @ [np.mean(region[:2]), np.mean(region[2:]), 1.0])
        # the peak picks one slice of a tilted plane; the spread over the region tells the truth
        table.update(z=zc, tilt_deg=tilt, peak=float(pk), rms_mm=float(1e3 * np.std(T_[:, 2] - A @ c)), n_plane=int(len(T_)))
    print(f"push_c3plus_real: ZED table in the region: {table}", flush=True)
    if a.table_z == "auto":
        if "z" not in table or abs(table["z"] - a.table_z_expect) > a.table_z_tol or table["tilt_deg"] > a.table_tilt_max:
            sys.exit(f"REFUSED: the ZED does not see a flat table at z {a.table_z_expect:+.3f} +- {a.table_z_tol} m in the "
                     f"region (got {table}). The ZED pose in {os.path.basename(a.camera_config)} is stale (camera moved?): "
                     f"run mpc_free_space_session.sh zedcal, or pass --table-z to override")
        table_z = table["z"]
    else:
        table_z = float(a.table_z)
    json.dump(dict(table=table, table_z=table_z), open(os.path.join(a.out, "table.json"), "w"), indent=1)
    if yawc is not None:
        yawc.table_z = table_z

    # ---- object tracker (ZED only, hand-over on: the sim's D+camZrSH)
    from ament_index_python.packages import get_package_prefix
    exe = os.path.join(get_package_prefix("ci_mpc_perception"), "lib", "ci_mpc_perception", "object_tracker")
    lo, hi = [region[0] - 0.05, region[2] - 0.05], [region[1] + 0.05, region[3] + 0.05]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", TRACK_HANDOVER="1")
    plog = open(os.path.join(a.out, "perception.log"), "w")
    cube_args = [sys.executable, "-m", "ci_mpc_perception.cube_tracker", "--ros-args",
                 "-p", f"config:={a.camera_config}", "-p", f"handeye:={a.joint_offsets}", "-p", f"urdf_path:={a.urdf}",
                 "-p", f"cameras:=[{a.zed}{(',' + a.wrist_cams) if a.wrist_fusion else ''}]", "-p", f"table_z:={table_z}",
                 "-p", f"region:=[{region[0]}, {region[1]}, {region[2]}, {region[3]}]",
                 "-p", f"size:=[{2 * p0.size[0]}, {2 * p0.size[1]}, {H}]", "-p", f"color:={a.color_name}",
                 "-p", f"pusher_r:={a.ee_radius}", "-p", f"pusher_z:={TCP_Z + OFF[2]}",
                 "-p", f"debug_log:={os.path.join(a.out, 'perception_meas.jsonl')}"]
    zinfo = {}                       # ZED pin detection / declutter choice -> summary.json
    if a.object == "pin" and a.pins_json:
        # fused wrist + ZED pins from the scan (tool_session_real.py pinsee: SAM instance masks, CAD fit, >= 2 wrist views
        # per pin). pinpush_1042: the ZED-only detection lost 2 of 6 touching pins and declared "all graspable".
        pj = json.load(open(a.pins_json))
        if not pj.get("ok"):
            sys.exit(f"REFUSED: {a.pins_json}: the pin scan is not trusted (see its views); not planning on it")
        zp = [np.asarray(p_["pose"], float) for p_ in pj["pins"]]
        mreg = region
        print(f"push_c3plus_real: scan {a.pins_json}: {len(zp)} pins " +
              "; ".join(f"({p_[0]:.3f}, {p_[1]:.3f}, {np.degrees(p_[2]):.0f} deg)" for p_ in zp), flush=True)
    elif a.object == "pin" and a.zed_stills:
        # ZED pin poses (pin_detect_zed on the newest HD720 still: the tool session's pinscan path, ZED regression 5/5)
        import cv2
        import pin_detect_zed as PD
        t_run = time.time()

        def stills():
            return sorted(f for f in os.listdir(a.zed_stills) if f.startswith("zed_") and f.endswith(".png"))
        imgs = stills()
        while a.zed_fresh > 0 and time.time() - t_run < a.zed_fresh and \
                not (imgs and os.path.getmtime(os.path.join(a.zed_stills, imgs[-1])) > t_run + 0.5):
            time.sleep(0.2)
            imgs = stills()
        if not imgs:
            sys.exit(f"REFUSED: no ZED still in {a.zed_stills}")
        zimg = cv2.imread(os.path.join(a.zed_stills, imgs[-1]))
        zcam = PD.Cam(os.path.join(a.zed_stills, "zed_calib.json"), a.camera_config)
        # detect over the region + 6 cm: pins just outside are obstacles for the declutter plan (zed_snap_1055: a 5th pin
        # at y 0.311 next to the cluster), only pins inside the region may be pushed
        # (+ 6 cm hung pin_detect_zed: > 2 min on zed_snap_1055, region only ~seconds) -> --zed-margin, default 0
        mreg = (region[0] - a.zed_margin, region[1] + a.zed_margin, region[2] - a.zed_margin, region[3] + a.zed_margin)
        if a.zed_roi:
            mreg = tuple(float(v) for v in a.zed_roi.split(","))
        zroi = PD.roi_from_region(zcam, mreg, table_z, zimg.shape[:2])
        zp, _, _ = PD.detect(zimg, zcam, table_z, zroi, verbose=False)
        zp = [np.asarray(p_, float) for p_ in zp if mreg[0] <= p_[0] <= mreg[1] and mreg[2] <= p_[1] <= mreg[3]]
        print(f"push_c3plus_real: ZED {imgs[-1]}: {len(zp)} pins " +
              "; ".join(f"({p_[0]:.3f}, {p_[1]:.3f}, {np.degrees(p_[2]):.0f} deg)" for p_ in zp), flush=True)
    if a.object == "pin" and (a.pins_json or a.zed_stills):
        inreg = [i_ for i_, p_ in enumerate(zp) if region[0] <= p_[0] <= region[1] and region[2] <= p_[1] <= region[3]]
        zinfo["zed_pins"] = [p_.tolist() for p_ in zp]
        zinfo["pin_source"] = a.pins_json or "zed"
        if a.pin_hint == "auto":
            if not inreg:
                sys.exit("REFUSED: --pin-hint auto: the ZED found no pin in the region")
            if a.goal or a.goal_rel:
                gap = {i_: min([np.linalg.norm(zp[i_][:2] - q_[:2]) for j_, q_ in enumerate(zp) if j_ != i_] or [1.0])
                       for i_ in inreg}
                pick = zp[max(gap, key=gap.get)]
                print(f"push_c3plus_real: auto: the most isolated pin ({max(gap.values()) * 1e3:.0f} mm to the next)",
                      flush=True)
            else:
                from ci_mpc_planner import declutter as DC
                why = {}
                g_ = DC.Gripper(margin=a.grasp_margin)
                plan = None
                if a.push_plan:                  # the run's plan (pin_plan.py): its next step, no planning here
                    pp_ = json.load(open(a.push_plan))
                    if not np.allclose(np.asarray(pp_["pins"], float), np.asarray(zp, float), atol=1e-6):
                        sys.exit(f"REFUSED: {a.push_plan} was made for a different pin list than {a.pins_json}")
                    if pp_["steps"]:
                        st_ = pp_["steps"][0]
                        plan = DC.Push(st_["pin"], np.asarray(st_["target"], float), 0.0, st_["n_left"])
                        segs_ = st_.get("segments") or []
                        if len(segs_) > 1:
                            # same-pin sequence (pin_plan --seq, user 2026-11-25): the earlier legs are goals before the
                            # step's target, pushed in one go (no new approach); graspable stops only on the last leg,
                            # any other stop ends the whole sequence
                            for t_ in segs_[:-1]:
                                a.goal.append(f"{t_[0]:.4f},{t_[1]:.4f},{np.degrees(t_[2]):.1f}")
                            zinfo["segments"] = len(segs_)
                            print(f"push_c3plus_real: same-pin sequence of {len(segs_)} legs: " + " -> ".join(
                                f"({t_[0]:.3f}, {t_[1]:.3f})" for t_ in segs_), flush=True)
                        if st_.get("kind") == "loosen":
                            # a loosening step (plan_search) never makes its pin graspable: no graspable stop, the
                            # push ends at its target within --loosen-tol (neighbour guard still on)
                            zinfo["loosen"] = True
                            over["cp"]["pos_tol"] = a.loosen_tol
                            print(f"push_c3plus_real: loosening step: runs to its target (+-{a.loosen_tol * 1e3:.0f} mm)",
                                  flush=True)
                        elif DC.is_graspable(int(st_["pin"]), zp, g_):
                            # a BLOCKER step (its pin is already graspable; it moves out of the way for a later step):
                            # runs to its target like a loosening step - with the graspable stop it ended at once,
                            # pushed nothing and the next plan picked it again (e2e rt1: 12 of 82 pushes, 2026-11-19)
                            zinfo["loosen"] = zinfo["blocker"] = True
                            over["cp"]["pos_tol"] = a.loosen_tol
                            print(f"push_c3plus_real: blocker step (pin already graspable): runs to its target "
                                  f"(+-{a.loosen_tol * 1e3:.0f} mm)", flush=True)
                        print(f"push_c3plus_real: plan step 1 of {len(pp_['steps'])}: pin #{st_['id']} (list index "
                              f"{st_['pin']}) "
                              f"({pp_['replanned']})", flush=True)
                        if zinfo.get("loosen") and len(pp_["steps"]) > 1 and a.room_stop == "on":
                            # make-room step (user 2026-12-03, pinpush_1618 push 5: a graspable pin ran 62 s to its
                            # exact target; the rest of the plan was valid after 1.0 s): stop once the REST of the plan
                            # is valid with this pin where it is now (pin_plan.rest_valid, the planner's own check)
                            import pin_plan  # noqa: F401  (imported here, not mid-push)
                            zinfo["room"] = dict(i0=int(st_["pin"]), rest=pp_["steps"][1:],
                                                 fl=int(pp_.get("final_left") or 0),
                                                 zp=[[float(v) for v in q] for q in zp])
                    else:
                        why = {"plan": "no steps"}
                # near misses last (pinpush_1254: a pin 0.2 mm short of the 12 mm margin got a 3 cm push while 5
                # pins were truly blocked): pins short by < --near-miss may only move once no clearly blocked pin is left
                clr_ = [DC.grasp_clearance(i_, zp, g_)[0] for i_ in range(len(zp))]
                blocked_ = [i_ for i_ in inreg if clr_[i_] < g_.margin - a.near_miss]
                mov_ = [i_ for i_ in inreg if clr_[i_] >= g_.margin or i_ in blocked_] if blocked_ else inreg
                if not a.push_plan:
                    plan = DC.plan_push(zp, g_, reach=((region[0], region[1]), (region[2], region[3])), why=why,
                                        movable=mov_, tool_r=a.ee_radius, select=a.declutter_select,
                                        keep_free=a.keep_free, w_sep=a.w_sep, r_cap=a.sep_cap)
                if plan is None and blocked_ and mov_ != inreg and not a.push_plan:
                    plan = DC.plan_push(zp, g_, reach=((region[0], region[1]), (region[2], region[3])), why=why,
                                        movable=inreg, tool_r=a.ee_radius, select=a.declutter_select,
                                        keep_free=a.keep_free, w_sep=a.w_sep, r_cap=a.sep_cap)
                if plan is None:
                    n_ok = sum(DC.graspable(zp, g_))
                    print(f"push_c3plus_real: auto: nothing to push ({n_ok}/{len(zp)} pins graspable; rejections {why})",
                          flush=True)
                    json.dump(dict(args=vars(a), **zinfo, results=[], aborted=None, nothing_to_do=True,
                                   n_graspable=int(n_ok), n_pins=len(zp), why_none=why),
                              open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=float)
                    return 0
                pick = zp[plan.pin]
                a.goal.append(f"{plan.target[0]:.4f},{plan.target[1]:.4f},{np.degrees(plan.target[2]):.1f}")
                zinfo["declutter"] = dict(pin=plan.pin, target=plan.target.tolist(), n_left=plan.n_left, score=plan.score)
                print(f"push_c3plus_real: auto: declutter push pin {plan.pin} -> ({plan.target[0]:.3f}, "
                      f"{plan.target[1]:.3f}, {np.degrees(plan.target[2]):.0f} deg), "
                      f"{np.linalg.norm(plan.target[:2] - pick[:2]) * 100:.1f} cm; {plan.n_left} pins left ungraspable",
                      flush=True)
            a.pin_hint = f"{pick[0]:.4f},{pick[1]:.4f},{np.degrees(pick[2]):.1f}"
            zinfo["others"] = [p_.tolist() for p_ in zp if p_ is not pick]
        elif a.pin_hint and zp:
            h_ = np.array([float(v) for v in a.pin_hint.split(",")[:2]])
            j_ = min(inreg or range(len(zp)), key=lambda i_: np.linalg.norm(zp[i_][:2] - h_))
            d_ = float(np.linalg.norm(zp[j_][:2] - h_))
            if d_ <= 0.04:
                a.pin_hint = f"{zp[j_][0]:.4f},{zp[j_][1]:.4f},{np.degrees(zp[j_][2]):.1f}"
                zinfo["others"] = [p_.tolist() for i_, p_ in enumerate(zp) if i_ != j_]
                print(f"push_c3plus_real: hint snapped {d_ * 1e3:.0f} mm to the ZED pin", flush=True)
            else:
                print(f"push_c3plus_real: WARNING no ZED pin within 4 cm of the hint (nearest {d_ * 1e3:.0f} mm): "
                      f"hint used as given", flush=True)
        if a.pin_hint:
            print(f"push_c3plus_real: pin to push: {a.pin_hint}", flush=True)
    if a.tracker == "pin":
        assert a.tool and a.pin_hint and a.pin_hint != "auto", \
            "--tracker pin needs --tool and --pin-hint x,y[,yaw_deg] (or auto with --zed-stills)"
        oth = ";".join(f"{o[0]:.4f},{o[1]:.4f},{np.degrees(o[2]):.1f}" for o in zinfo.get("others", []))
        tracker = subprocess.Popen([sys.executable, "-u", os.path.join(HERE, "pin_tracker.py"), "--hint", a.pin_hint,
                                    *(["--others", oth] if oth else []),
                                    *(["--hold-gate", str(a.tracker_hold)] if a.tracker_hold > 0 else []),
                                    *(["--track-others", str(a.track_neighbours),
                                       "--log-nb", os.path.join(a.out, "nb_tracks.jsonl")] if (oth and a.track_neighbours > 0) else []),
                                    "--table-z", str(table_z), "--tool", a.tool,
                                    "--log", os.path.join(a.out, "pin_tracks.jsonl")],
                                   stdout=plog, stderr=subprocess.STDOUT, env=env)
    elif a.tracker == "external":
        tracker = subprocess.Popen(["sleep", "infinity"])       # placeholder process: the runner checks tracker liveness
    else:
        tracker = None
    tracker = tracker if tracker is not None else \
        subprocess.Popen(cube_args, stdout=plog, stderr=subprocess.STDOUT, env=env) if a.tracker == "cube" else \
        subprocess.Popen([exe, "--ros-args", "-p", f"config:={a.camera_config}", "-p", f"table_z:={table_z}",
                                "-p", f"table_lo:={lo}", "-p", f"table_hi:={hi}", "-p", "joint_stamp:=header",
                                "-p", f"cameras:=[{a.zed}{(',' + a.wrist_cams) if a.wrist_fusion else ''}]",
                                "-p", f"anchor_cams:=[{a.zed}]",
                                *(["-p", f"handeye:={a.joint_offsets}", "-p", f"depth_only:={'true' if a.wrist_depth_only else 'false'}",
                                   "-p", f"wrist_gate:={a.wrist_gate}", "-p", "stride_wrist:=4", "-p", "wrist_every:=3"] if a.wrist_fusion else []),
                                *(["-p", "arrow:=true"] if a.arrow else []),
                                *(["-p", f"color_fit:={a.color_fit}", "-p", f"color_name:={a.color_name}",
                                   "-p", f"color_size:=[{2 * p0.size[0]}, {2 * p0.size[1]}, {H}]"] if a.color_fit != "off" else []),
                                *(["-p", f"object_size:=[{2 * p0.size[0]}, {2 * p0.size[1]}]"] if a.size_anchor else []),
                                *(["-p", "viz:=true", "-p", f"viz_log:={os.path.join(a.out, 'perception_dash.jsonl')}"]
                                  if a.viz else []),
                                *(["-p", "contact_push:=true", "-p", f"contact_r:={a.ee_radius}",
                                   "-p", f"pusher_z:={TCP_Z + OFF[2]}"] if a.contact_push else []),
                                # c3push_1146: half the ZED fits were the robot's own fingertips / hand leaking through the
                                # mask (tracker FK without joint offsets, ~7 mm at the hand); the stale cube track got
                                # re-selected onto the fingers and the planner chased them. Gate fits by top height and side
                                # length, and mask the arm with the calibrated joint offsets (src-3f/af, object_tracker.py)
                                "-p", f"object_top:=[{table_z + H - 0.015}, {table_z + H + 0.015}]",
                                "-p", "roi_fit:=0.008",   # fit tracked boxes inside their predicted footprint + 8 mm (c3push_1307)
                                "-p", f"object_ext:=[{0.6 * 2 * min(p0.size[:2])}, {1.5 * 2 * max(p0.size[:2])}]",
                                "-p", f"joint_offsets:={q_off.tolist()}",
                                "-p", f"stride:={a.tracker_stride}", "-p", f"urdf_path:={a.urdf}",
                                "-p", f"debug_log:={os.path.join(a.out, 'perception_meas.jsonl')}"],
                               stdout=plog, stderr=subprocess.STDOUT, env=env)
    from vision_msgs.msg import Detection3DArray
    dets = {}
    node.create_subscription(Detection3DArray, "/perception/detections",
                             lambda m: dets.update({d.id: (d.bbox.size.x, d.bbox.size.y) for d in m.detections}), 10)
    # z = the box CENTRE (planner state: object position = centre, as Isaac: table_z + half height); the first version
    # passed table_z + H (the top): the planner saw the cube 25 mm too high (found 2026-11-16 before any real push)
    probe = PerceptionSource(node, [0.0, 0.0], table_z + H / 2, 0.0, sym)

    pool = None
    out = dict(args=vars(a), planner_sets=sets, table_z=table_z, table=table, results=[], aborted=None, **zinfo)
    outer = {}                                  # late-bound runner state for finish() (keep-out counter)

    def finish(code):
        if pool is not None:
            # pinpush_1254: with cp.eval_workers the solver process owns a nested worker pool that never exits, a
            # waiting shutdown hung the runner after the push (user had to Ctrl-C): do not wait, terminate the workers
            procs = list(getattr(pool, "_processes", {}).values())
            # pinpush_1304: killing only the solver process left ITS eval workers (grandchildren) alive and the exit
            # still hung -> kill the whole tree below each solver process first (children before parents)
            tree = []
            for pr_ in procs:
                tree += _descendants(pr_.pid)
            for pid_ in tree:
                try:
                    os.kill(pid_, signal.SIGKILL)
                except OSError:
                    pass
            pool.shutdown(wait=False, cancel_futures=True)
            for pr_ in procs:
                try:
                    pr_.kill()
                except Exception:                                  # noqa: BLE001
                    pass
                pr_.join(2.0)
        tracker.terminate()
        try:
            tracker.wait(5)
        except subprocess.TimeoutExpired:
            tracker.kill()
        json.dump(out, open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=float)
        print(f"push_c3plus_real: wrote {os.path.join(a.out, 'summary.json')}", flush=True)
        node.destroy_node()
        rclpy.try_shutdown()
        return code

    box_xy, box_yaw, sel, goals = None, 0.0, None, []
    look = a.object == "pin" and a.look_z > 0 and bool(a.pin_hint)

    spin_box = {"fn": spin}       # acquire() spins through this (pin look pose: spin + keep streaming the pose)

    def acquire():
        """Wait for the object track, then goals. Returns None, or an exit code (the caller finishes)."""
        nonlocal box_xy, box_yaw, sel, goals
        # wait for box tracks in the region (needs a few ZED frames)
        t0w, tr = time.monotonic(), {}
        while time.monotonic() - t0w < 30.0:
            spin_box["fn"](0.05)
            tr = {kk: v for kk, v in probe.fresh().items()
                  if region[0] <= v[1][0] <= region[1] and region[2] <= v[1][1] <= region[3]}
            if tr and time.monotonic() - t0w > 3.0:
                break
        if not tr:
            print(f"push_c3plus_real: FAIL no box track in the region {region} within 30 s (see {plog.name})", flush=True)
            return (3)
        if len(tr) > 1 and not (a.box_hint or a.pin_hint):
            print("push_c3plus_real: FAIL several tracks on the table, pass --box-hint x,y: " +
                  ", ".join(f"{kk} {np.round(v[1], 3).tolist()}" for kk, v in tr.items()), flush=True)
            return (3)
        hint_ = a.box_hint or ",".join(a.pin_hint.split(",")[:2])
        ref = np.array([float(v) for v in hint_.split(",")]) if hint_ else None
        sel = min(tr, key=lambda kk: 0 if ref is None else np.linalg.norm(tr[kk][1] - ref))
        box_xy, box_yaw = tr[sel][1].copy(), float(tr[sel][2])
        size = dets.get(sel)
        print(f"push_c3plus_real: box track {sel} at {np.round(box_xy, 4).tolist()}, yaw {np.degrees(box_yaw):.1f} deg "
              f"(mod {np.degrees(sym):.0f}); tracker size {None if size is None else np.round(size, 3).tolist()} vs "
              f"--object {np.round(2 * np.array(p0.size), 3).tolist()}", flush=True)
        if size is not None and max(size) > 0 and abs(sorted(size)[1] - 2 * max(p0.size[:2])) > 0.02:
            print("push_c3plus_real: WARNING the tracked box size differs > 2 cm from --object", flush=True)
        out["box_start"] = dict(xy=box_xy.tolist(), yaw=box_yaw, track=sel, size=size)

        if a.mode == "perceive":
            t0w, hist = time.monotonic(), []
            while time.monotonic() - t0w < a.perceive_time:
                spin_box["fn"](0.1)
                f = probe.fresh()
                if sel in f:
                    hist.append([time.monotonic() - t0w, *f[sel][1], f[sel][2]])
            h_ = np.array(hist)
            if len(h_):
                out["perceive"] = dict(n=len(h_), xy_std_mm=(1e3 * h_[:, 1:3].std(0)).tolist(),
                                       yaw_std_deg=float(np.degrees(np.std(h_[:, 3]))), mean=h_[:, 1:].mean(0).tolist())
                print(f"push_c3plus_real: perceive {len(h_)} readings over {a.perceive_time:.0f} s: xy std "
                      f"{np.round(1e3 * h_[:, 1:3].std(0), 2).tolist()} mm, yaw std {np.degrees(np.std(h_[:, 3])):.2f} deg",
                      flush=True)
            return (0)

        # ---- goals
        goals = []
        for g in a.goal:
            x_, y_, yd = (float(v) for v in g.split(","))
            goals.append((np.array([x_, y_]), np.radians(yd)))
        for g in a.goal_rel:
            dx, dy, dyd = (float(v) for v in g.split(","))
            goals.append((box_xy + [dx, dy], box_yaw + np.radians(dyd)))
        if a.mode == "push" and not goals:
            print("push_c3plus_real: FAIL no --goal / --goal-rel", flush=True)
            return (1)
        for g, gy in goals:
            if not (region[0] <= g[0] <= region[1] and region[2] <= g[1] <= region[3]):
                print(f"push_c3plus_real: FAIL goal {np.round(g, 3).tolist()} outside the region {region}", flush=True)
                return (1)
        print("push_c3plus_real: goals " + "; ".join(f"({g[0]:.3f}, {g[1]:.3f}, {np.degrees(gy):.0f} deg)" for g, gy in goals),
              flush=True)

        return None

    if not look:
        rc_ = acquire()
        if rc_ is not None:
            return finish(rc_)

    # ---- set-point stream with clipping, rate limit, model-frame mapping; watchdog
    s = {"sp": p_now.copy(), "t_pub": time.monotonic(), "lag_t": None, "watch": False, "aborting": False}
    outer["s"] = s
    keep_tgt, other_polys = None, []
    if a.object == "pin":
        from ci_mpc_planner import declutter as DC_
        keep_tgt = DC_.pin_polys
        if zinfo.get("others"):           # the other pins' outlines: planning checks (start pose) and the C3+ sampler
            other_polys = [poly for o_ in zinfo["others"] for poly in DC_.pin_polys(o_)]
    # (2026-11-20 prune: the pin set-point keep-out and descend-first guards are gone - off for pins since 81f82f5, they
    # held C3+ back 100-700 times per push in pinpush_1016; neighbours are handled by the sampler, the start check and
    # the neighbour stop)

    def _poly_gap(pt, P):
        """distance from point pt (xy) to convex polygon P (4 x 2); 0 inside."""
        e = np.roll(P, -1, 0) - P
        cr = e[:, 0] * (pt[1] - P[:, 1]) - e[:, 1] * (pt[0] - P[:, 0])
        if np.all(cr >= 0) or np.all(cr <= 0):
            return 0.0
        tt = np.clip(((pt - P) * e).sum(1) / (e * e).sum(1), 0, 1)
        return float(np.min(np.linalg.norm(P + tt[:, None] * e - pt, axis=1)))
    rec = []    # t, pusher true (3), set-point (3), plan target (3), f_ext (3), mode code

    def clip_sp(p):
        q = np.array(p, float)
        q[0] = np.clip(q[0], region[0] - 0.10, region[1] + 0.10)
        q[1] = np.clip(q[1], region[2] - 0.10, region[3] + 0.10)
        r = np.hypot(q[0], q[1])
        if r < reach[0] or r > reach[1]:
            q[:2] *= np.clip(r, *reach) / max(r, 1e-6)
        q[2] = max(q[2], table_z + a.z_floor)
        return q

    def check():
        """watchdog: raise Abort on robot mode / frozen state / lag / force."""
        if not s["watch"] or s["aborting"]:
            return
        tn = time.monotonic()
        if st["mode"] is not None and st["mode"] != 2:
            raise Abort(f"robot left Move mode: {MODES.get(st['mode'], st['mode'])} (reflex? see launch.log)")
        if tn - (st["js_t"] or tn) > 0.3 or (st["tau"] is not None and tn - (st["tau_t"] or tn) > 0.3):
            raise Abort("robot state frozen / no /joint_states for 0.3 s (reflex? communication_constraints_violation?)")
        if a.joint_margin > 0 and st["q"] is not None:
            q_, dq_ = st["q"], st["dq"] if st.get("dq") is not None else np.zeros(7)
            lo_, hi_ = q_ - Q_LO, Q_HI - q_
            # close to a limit AND moving towards it (a joint that starts close but moves away is fine)
            bad_ = ((lo_ < a.joint_margin) & (dq_ < -0.02)) | ((hi_ < a.joint_margin) & (dq_ > 0.02)) | \
                (np.minimum(lo_, hi_) < 0.02)
            if bad_.any():
                j_ = int(np.argmax(bad_))
                raise Abort(f"joint {j_ + 1} {min(lo_[j_], hi_[j_]):.2f} rad from its limit (< {a.joint_margin}) and moving "
                            f"towards it ({dq_[j_]:+.2f} rad/s): stop before the reflex")
        p, *_ = ee()
        lag = float(np.linalg.norm(p - s["sp"]))
        # sustained only: Isaac (cam3mm, 6 runs) had the pusher > 40 mm behind the plan in 0.9 % of samples (max 78 mm,
        # replan jumps; median 2.6 mm), a block / collision persists
        if lag > a.max_lag:
            s["lag_t"] = s["lag_t"] or tn
            if tn - s["lag_t"] > a.max_lag_time:
                raise Abort(f"pusher {lag * 1e3:.0f} mm from the set-point for {a.max_lag_time} s (blocked / collision?)")
        else:
            s["lag_t"] = None
        if a.table_guard > 0:
            pg, vg, *_ = ee()
            z_stop = pg[2] - (vg[2] ** 2 / (2 * 3.0) if vg[2] < 0 else 0.0)
            if z_stop < table_z + a.table_guard:
                raise Abort(f"table guard: pusher centre {1e3 * (pg[2] - table_z):.1f} mm above the table (predicted stop "
                            f"{1e3 * (z_stop - table_z):.1f} mm) < {1e3 * a.table_guard:.0f} mm")
        f = float(np.linalg.norm(st["f_ext"]))
        if f > a.max_force:
            s["f_hi_t"] = s.get("f_hi_t") or tn
            if tn - s["f_hi_t"] > a.max_force_time:
                raise Abort(f"external force {f:.1f} N > {a.max_force} N for {a.max_force_time} s")
        else:
            s["f_hi_t"] = None

    def publish(target, v, R_des, integral, mode_code=-1, ff=None):
        tn = time.monotonic()
        dt = min(max(tn - s["t_pub"], 1e-4), 0.05)
        s["t_pub"] = tn
        tgt = clip_sp(target)
        step = tgt - s["sp"]
        # never descend onto the box: below its top + clearance, the pusher's xy must be outside the box footprint dilated
        # by the fingertip radius + 5 mm (box pose = the planner's current estimate). If a descent is blocked there, first
        # move OUT of the zone along the nearest face normal (z held), then descend outside, and the planner moves in
        # horizontally (src-59 review: blocked z + height-first otherwise deadlocked above a contact pose after a retreat)
        escaping = False
        # pin (2026-11-17, fake test): the guard only for a pusher still ABOVE the pin's top (a real descent onto it).
        # At push height the plan's z wobbles by fractions of a mm, every tiny "descent" pushed the pusher out of the
        # dilated footprint and it stopped ~4 mm short of the 10 mm pin forever (0/3 fake pushes, pin never touched).
        # Boxes: unchanged (real-robot tested).
        above_ok = a.object != "pin" or s["sp"][2] - a.ee_radius > table_z + H
        if tgt[2] < s["sp"][2] - 1e-4 and s.get("box") is not None and above_ok and a.sp_guards == "on":
            bxy_, byaw_ = s["box"]
            c_, sn_ = np.cos(byaw_), np.sin(byaw_)
            d_ = s["sp"][:2] - bxy_
            loc = np.array([c_ * d_[0] + sn_ * d_[1], -sn_ * d_[0] + c_ * d_[1]])
            if a.object == "pin":
                loc = loc - np.asarray(p0.pos[:2])                # footprint centre 3.5 mm from the COM (shank side)
            zone = np.asarray(p0.size[:2], float) + a.ee_radius + 0.005
            if np.all(np.abs(loc) < zone) and tgt[2] < table_z + H + a.ee_radius + 0.01:
                # exit on the TARGET's side (else the later horizontal move-in would cross the box); target inside the
                # zone too: nearest face
                dt_ = tgt[:2] - bxy_
                tloc = np.array([c_ * dt_[0] + sn_ * dt_[1], -sn_ * dt_[0] + c_ * dt_[1]])
                if a.object == "pin":
                    tloc = tloc - np.asarray(p0.pos[:2])
                ref = tloc if np.any(np.abs(tloc) >= zone - 0.006) else loc
                k_ = int(np.argmax(np.abs(ref) / zone))
                out = loc.copy()
                out[k_] = np.copysign(zone[k_] + 0.002, ref[k_] if ref[k_] != 0 else 1.0)
                if a.object == "pin":
                    out = out + np.asarray(p0.pos[:2])
                esc = bxy_ + np.array([c_ * out[0] - sn_ * out[1], sn_ * out[0] + c_ * out[1]])
                step = np.r_[esc - s["sp"][:2], 0.0]
                escaping = True
        if not escaping and a.z_first > 0 and abs(step[2]) > a.z_first:
            step[:2] = 0.0                     # height first, xy waits
        n = float(np.linalg.norm(step))
        lim = a.max_speed * dt
        if n > lim:
            step *= lim / n
        if abs(step[2]) > a.max_speed_z * dt:
            step *= a.max_speed_z * dt / abs(step[2])
        s["sp"] = s["sp"] + step
        # orientation rate limit (axis-angle step from the last commanded orientation towards R_des)
        if s.get("R") is None:
            s["R"] = R_des.copy()
        dR_ = R_des @ s["R"].T
        ang = float(np.arccos(np.clip((np.trace(dR_) - 1.0) / 2.0, -1.0, 1.0)))
        amax = a.max_rot_speed * dt
        if ang > amax and ang > 1e-9:
            axis = np.array([dR_[2, 1] - dR_[1, 2], dR_[0, 2] - dR_[2, 0], dR_[1, 0] - dR_[0, 1]]) / (2 * np.sin(ang))
            if not np.all(np.isfinite(axis)) or np.linalg.norm(axis) < 0.5:   # ang ~ pi: any axis perpendicular, use z
                axis = np.array([0.0, 0.0, 1.0])
            axis /= np.linalg.norm(axis)
            Kx = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
            R_des = (np.eye(3) + np.sin(amax) * Kx + (1 - np.cos(amax)) * Kx @ Kx) @ s["R"]
        s["R"] = R_des.copy()
        vv_ = np.asarray(v, float).copy()
        if np.linalg.norm(vv_) > a.max_speed:
            vv_ = vv_ * a.max_speed / np.linalg.norm(vv_)
        if a.leash > 0:
            p_meas, *_ = ee()
            lo, hi = p_meas - a.leash, p_meas + a.leash
            leashed = (s["sp"] < lo) | (s["sp"] > hi)
            s["sp"] = np.clip(s["sp"], lo, hi)
            vv_[leashed] = 0.0
        p_m, _, _, dp, dR = ee()
        tcp_true = s["sp"] - R_des @ OFF
        if a.sp_bias_comp > 0:
            # free-space estimate of the equilibrium offset (EMA, tau 1 s), frozen near the pin / while the set-point moves
            far = s.get("box") is None or np.linalg.norm(p_m[:2] - np.asarray(s["box"][0])[:2]) > 0.015
            slow = float(np.linalg.norm(step)) / dt < 0.01
            b_ = s.get("sp_bias", np.zeros(2))
            if far and slow:
                # the command already carries b_: integrate the REMAINING error (sp - measured), gain 1/s ->
                # b_ converges to the offset with the tip on the set-point
                b_ = b_ + min(1.0, dt / 1.0) * (s["sp"] - p_m)[:2]
                nb_ = float(np.linalg.norm(b_))
                if nb_ > a.sp_bias_comp:
                    b_ = b_ * a.sp_bias_comp / nb_
            s["sp_bias"] = b_
            tcp_true = tcp_true + np.r_[b_, 0.0]
        tcp_cmd, R_cmd = tcp_true + dp, dR @ R_des
        m_ = MpcCommand()
        m_.header.stamp = node.get_clock().now().to_msg()
        m_.pose.position.x, m_.pose.position.y, m_.pose.position.z = (float(c) for c in tcp_cmd)
        qx, qy, qz, qw = mat_to_quat(R_cmd)
        m_.pose.orientation.x, m_.pose.orientation.y, m_.pose.orientation.z, m_.pose.orientation.w = qx, qy, qz, qw
        m_.twist.linear.x, m_.twist.linear.y, m_.twist.linear.z = (float(c) for c in vv_)
        m_.stiffness = FIXED_K
        m_.damping = FIXED_D
        m_.integral_enabled = bool(integral)
        if ff is not None:                   # --ff-force: feed-forward force (base frame); default zero
            m_.wrench.force.x, m_.wrench.force.y, m_.wrench.force.z = (float(c) for c in ff)
        pub.publish(m_)
        p, *_ = ee()
        rec.append([tn - t_start, *p, *s["sp"], *tgt, *st["f_ext"], mode_code])

    def move_to(p1, R1, speed=None, settle=0.8):
        """min-jerk set-point line to p1 (true pusher centre, base frame) + slerp to R1, integral on."""
        speed = a.move_speed if speed is None else speed
        p_, _, R_, *_ = ee()
        p_a, q_a, q_b = s["sp"].copy(), mat_to_quat(R_), mat_to_quat(R1)
        T = max(1.5, float(np.linalg.norm(np.asarray(p1) - p_a)) / speed * 1.875)   # min-jerk peak = 1.875 x mean
        t0 = time.monotonic()
        while time.monotonic() - t0 < T + settle:
            spin(0.004)
            check()
            u = min(1.0, (time.monotonic() - t0) / T)
            h = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
            hd = (30 * u ** 2 - 60 * u ** 3 + 30 * u ** 4) / T if (a.move_ff and u < 1.0) else 0.0
            publish(p_a + (np.asarray(p1) - p_a) * h, (np.asarray(p1) - p_a) * hd, quat_to_R(slerp(q_a, q_b, h)), True)

    def quat_to_R(qd):
        xq, yq, zq, wq = qd
        return np.array([[1 - 2 * (yq * yq + zq * zq), 2 * (xq * yq - zq * wq), 2 * (xq * zq + yq * wq)],
                         [2 * (xq * yq + zq * wq), 1 - 2 * (xq * xq + zq * zq), 2 * (yq * zq - xq * wq)],
                         [2 * (xq * zq - yq * wq), 2 * (yq * zq + xq * wq), 1 - 2 * (xq * xq + yq * yq)]])

    def lift_and_hold(reason):
        """abort / end: pusher 5 cm up (if the robot still moves), hold 1 s."""
        s["aborting"] = True
        if reason and st["mode"] in (None, 2):
            try:
                p_, _, R_, *_ = ee()
                s["sp"] = p_.copy()
                t0 = time.monotonic()
                while time.monotonic() - t0 < 1.5:
                    spin(0.004)
                    publish(p_ + [0, 0, 0.05 * min(1.0, (time.monotonic() - t0) / 1.0)], np.zeros(3), R_, True)
            except Exception as e:  # noqa: BLE001
                print(f"push_c3plus_real: lift failed: {e}", flush=True)

    t_start = time.monotonic()
    log_fh = open(os.path.join(a.out, "log.jsonl"), "w")
    tj = {kk: [] for kk in ("t", "goal", "t_goal", "obj", "yaw", "ee", "sp", "pd", "mode", "pos_err", "ang_err", "psi",
                            "q", "track_age", "f_ext", "f_plan", "ff", "obj_raw", "gpf_contact", "gpf_b", "gpf_gap")}
    obs = None
    if a.gripper_max_width >= 0:
        gw = {}
        node.create_subscription(JointState, "/franka_gripper/joint_states",
                                 lambda m: gw.__setitem__("w", float(sum(m.position))), 10)
        t0w = time.monotonic()
        while "w" not in gw and time.monotonic() - t0w < 3.0:
            spin(0.05)
        if "w" not in gw:
            sys.exit("REFUSED: no /franka_gripper/joint_states within 3 s (gripper node not loaded? GRIPPER=1); "
                     "--gripper-max-width -1 skips the check")
        print(f"push_c3plus_real: gripper width {gw['w'] * 1e3:.1f} mm", flush=True)
        if gw["w"] > a.gripper_max_width:
            sys.exit(f"REFUSED: gripper open {gw['w'] * 1e3:.1f} mm > {a.gripper_max_width * 1e3:.1f} mm: the pusher is the "
                     f"closed fingertips (close it: ros2 action send_goal /franka_gripper/move ... width 0)")
    try:
        # start-up guard: holding the current pose must not move the arm (EE frame / offset mapping mismatch)
        _, _, R0, *_ = ee()
        t0 = time.monotonic()
        while time.monotonic() - t0 < 1.0:
            spin(0.004)
            publish(p_now, np.zeros(3), R0, True)
        jump = float(np.linalg.norm(ee()[0] - p_now))
        print(f"push_c3plus_real: start-up hold: arm moved {jump * 1e3:.1f} mm", flush=True)
        if jump > 0.003:
            raise Abort(f"arm moved {jump * 1e3:.1f} mm when the hold started: EE frame / joint-offset mapping wrong "
                        f"(--ee-profile must be the active Desk profile)")
        s["watch"] = True

        psi0 = float(np.arctan2(R0[1, 0], R0[0, 0]))
        if look:
            # pin (2026-11-17, any position): over the pin (ZED / hint) so both wrist cameras see it, then the tracker
            hxy = np.array([float(v) for v in a.pin_hint.split(",")[:2]])
            # NOT straight over the pin (pinpush_0944 push 2: the shaft covered the pin in BOTH wrist views, the tool
            # mask hid it, no track in 30 s): --look-back behind it (opposite the push = the start side), then
            # --look-back to the side if that fails
            tg_ = (zinfo.get("declutter") or {}).get("target")
            d_ = (np.asarray(tg_[:2], float) - hxy) if tg_ is not None else np.zeros(2)
            d_ = d_ / np.linalg.norm(d_) if np.linalg.norm(d_) > 1e-6 else np.array([1.0, 0.0])
            looks = [hxy - a.look_back * d_, hxy + a.look_back * np.r_[-d_[1], d_[0]]] if a.look_back > 0 else [hxy]
            p_look = np.r_[looks[0], table_z + a.look_z]
            s["box"] = (hxy, 0.0)
            if yawc is not None:
                hint_ = [float(v) for v in a.pin_hint.split(",")]
                p_h_, _, R_h_, *_ = ee()
                q_y_ = st["q"].copy()
                pin_y_ = (hint_[0], hint_[1], math.radians(hint_[2]) if len(hint_) > 2 else 0.0)
                psi_c, rows_ = yawc.choose(q_y_, p_look, pin_y_, psi0,
                                           tick=lambda: (spin(0.0), publish(s["sp"], np.zeros(3), R_h_, True)))
                if a.log_yaw_inputs:
                    out.setdefault("hand_yaw_inputs", []).append(dict(
                        stage="look", q=np.asarray(q_y_, float).tolist(), p=np.asarray(p_look, float).tolist(),
                        pin=list(pin_y_), psi_now=float(psi0), psi=None if psi_c is None else float(psi_c),
                        rows=[(float(r_["psi"]), float(r_["cost"]), r_.get("why", "")) for r_ in rows_]))
                if psi_c is None:
                    raise Abort("hand yaw: no feasible yaw at the look pose (IK / joint limits)")
                rb_ = min(rows_, key=lambda r_: r_["cost"])
                print(f"push_c3plus_real: hand yaw (cost) at the look pose {np.degrees(psi_c):.0f} deg (was "
                      f"{np.degrees(psi0):.0f}): joint margin {rb_['margin']:.2f} rad, view "
                      f"{', '.join(f'{k} {v:.2f}' for k, v in rb_.get('vis', {}).items())}", flush=True)
                out["hand_yaw_look_deg"] = float(np.degrees(psi_c))
                psi0 = psi_c
            p_, *_ = ee()
            move_to(np.r_[p_[:2], max(p_[2], p_look[2])], R_yaw(psi0))
            move_to(p_look, R_yaw(psi0))
            print(f"push_c3plus_real: look pose {a.look_back * 1e3:.0f} mm behind the pin {np.round(p_look, 3).tolist()}",
                  flush=True)
            # keep streaming the look pose while acquire() waits for the track (the watchdog needs fresh set-points)
            t_acq = time.monotonic()
            _orig_spin = spin

            def spin_hold(sec=0.0):
                t_end = time.monotonic() + sec
                while True:
                    _orig_spin(0.0)
                    check()
                    publish(p_look, np.zeros(3), R_yaw(psi0), True)
                    if time.monotonic() >= t_end:
                        break
                    time.sleep(0.004)
            spin_box["fn"] = spin_hold
            rc_ = acquire()
            if rc_ == 3 and len(looks) > 1:
                p_look = np.r_[looks[1], table_z + a.look_z]
                move_to(p_look, R_yaw(psi0))
                print(f"push_c3plus_real: no track -> look pose beside the pin {np.round(p_look, 3).tolist()}", flush=True)
                rc_ = acquire()
            spin_box["fn"] = _orig_spin
            if rc_ == 0:                       # --mode perceive: done
                lift_and_hold("end")
                log_fh.close()
                return finish(0)
            if rc_ is not None:
                raise Abort(f"no pin track at the look pose after {time.monotonic() - t_acq:.0f} s" if rc_ == 3 else
                            f"acquire ended with code {rc_}")
            off_ = float(np.linalg.norm(box_xy - hxy))
            out["pin_offset_mm"] = 1e3 * off_
            if off_ > a.max_pin_offset:
                raise Abort(f"the wrist track is {off_ * 1e3:.0f} mm from the chosen pin (> {a.max_pin_offset * 1e3:.0f} mm): "
                            f"locked on a different pin? no contact made")
            print(f"push_c3plus_real: wrist track {off_ * 1e3:.1f} mm from the ZED pin: ok", flush=True)
        u_ = box_xy / max(np.linalg.norm(box_xy), 1e-6)
        back = a.start_back
        if a.object == "pin" and a.start_back == 0.12:
            # pins (pinpush_1134 push 2): a 12 cm start 18 mm up made the first C3 phase sweep 10 cm across the table at
            # push height, the tip passed OVER a neighbour pin at 7 mm (arm lag beat the keep-out set-point guard) -> start
            # 4 cm from the pin, 30 mm up, never over another pin
            back = a.start_back = 0.04
            if a.start_z < 0:
                a.start_z = 0.03

        own_polys = keep_tgt((box_xy[0], box_xy[1], box_yaw)) if keep_tgt is not None else []

        def start_clear(xy):
            # >= 15 mm from every other pin, and (pins) clear of the pushed pin itself by the tip radius + the sampler
            # clearance: the vertical descent at the start must not land on the pin (closer starts are tried for pins)
            if own_polys and min(_poly_gap(np.asarray(xy), P_) for P_ in own_polys) <= a.ee_radius + float(
                    over["cp"].get("sample_clearance", 0.008)):
                return False
            return not other_polys or min(_poly_gap(np.asarray(xy), P_) for P_ in other_polys) > 0.015
        # pins: the fallback start (no clear head face) goes behind the pin RELATIVE TO THE PUSH, base side last (the base-side
        # default put 8 of 12 fallback starts on the wrong side today, pinpush_1257 push 6 pushed its pin 9 mm into pin 7)
        side_push = a.start_side == "push" or a.object == "pin"
        if side_push and goals and np.linalg.norm(goals[0][0] - box_xy) > 0.01:
            # behind the box relative to the goal; closer (down to 5 cm) or turned (up to 90 deg) until the start pose is in
            # the workspace and reach (c3push_1314: cube at y -0.255, the 12 cm start at -0.374 was outside -> base side)
            u_p = (goals[0][0] - box_xy) / np.linalg.norm(goals[0][0] - box_xy)
            ws_lo, ws_hi = np.array(over["cp"].get("ws_lo", (0.25, -0.35))), np.array(over["cp"].get("ws_hi", (0.75, 0.35)))
            found = None
            for dang in (0, 20, -20, 45, -45, 70, -70, 90, -90):
                c_, s_ = np.cos(np.radians(dang)), np.sin(np.radians(dang))
                u_t = np.array([c_ * u_p[0] - s_ * u_p[1], s_ * u_p[0] + c_ * u_p[1]])
                # start_back down to 5 cm (boxes, 12 cm start) or down to 2.5 cm (pins: 4 cm start; the old 5 cm floor made
                # this range EMPTY for pins, so every pin fell through to the base side)
                for b_ in np.arange(a.start_back, min(a.start_back, 0.05) - 0.0249 if a.object == "pin" else 0.0499, -0.005):
                    s_p = box_xy - b_ * u_t
                    r_p = float(np.linalg.norm(s_p))
                    if np.all(s_p > ws_lo + 0.01) and np.all(s_p < ws_hi - 0.01) and reach[0] + 0.01 < r_p < reach[1] - 0.01 \
                            and start_clear(s_p):
                        found = (u_t, b_, dang)
                        break
                if found:
                    break
            if found:
                u_, back = found[0], found[1]
                if found[2] or back < a.start_back - 1e-9:
                    print(f"push_c3plus_real: --start-side push: start {back * 100:.0f} cm behind the box, turned "
                          f"{found[2]} deg from the push direction (workspace / reach)", flush=True)
            else:
                print("push_c3plus_real: --start-side push: no start behind the box in the workspace, base side", flush=True)
        if not start_clear(box_xy - back * u_):           # base side blocked by a pin: any clear direction
            for dang in range(0, 360, 15):
                c_, s_ = np.cos(np.radians(dang)), np.sin(np.radians(dang))
                u_t = np.array([c_ * u_[0] - s_ * u_[1], s_ * u_[0] + c_ * u_[1]])
                if start_clear(box_xy - back * u_t):
                    u_ = u_t
                    break
        start = np.r_[box_xy - back * u_, table_z + travel(a.start_z if a.start_z >= 0 else z_push + 0.01)]
        if a.object == "pin" and a.start_head > 0 and goals:
            # start behind a HEAD face (pinpush_1106 push 2: the start 4 cm behind the pin along the push lay on the shank
            # side, C3+ may only touch the head (sample_parts head) -> the tip waited 13 s 5 mm past the shank end, no
            # contact, until a progress reposition). Faces of the square head (body frame, head centre (6, 0) mm, half
            # 10 x 5): end face +x and the two sides +-y (the -x side joins the shank). The face whose outward normal
            # opposes the push direction best (pushing on it moves the pin towards the goal); start --start-head from
            # the face centre along its normal; the start must be >= 15 mm from every other pin (start_clear) and the
            # approach line start -> face must clear every other pin by the tip radius + 2 mm (the pusher's swept path,
            # same check the planner gets for its push paths).
            d_ = np.asarray(goals[0][0], float) - box_xy
            d_ = d_ / max(np.linalg.norm(d_), 1e-9)
            cy_, sy_ = np.cos(box_yaw), np.sin(box_yaw)
            Rb_ = np.array([[cy_, -sy_], [sy_, cy_]])
            faces_ = [((0.016, 0.0), (1.0, 0.0)), ((0.006, 0.005), (0.0, 1.0)), ((0.006, -0.005), (0.0, -1.0))]
            best_ = None
            for (fc_, fn_) in faces_:
                c_w = box_xy + Rb_ @ np.asarray(fc_)
                n_w = Rb_ @ np.asarray(fn_)
                score_ = -float(n_w @ d_)                      # 1 = pushing straight towards the goal
                if score_ < 0.3:
                    continue
                # touch-down clearance = C3+'s own sampler clearance (cp.sample_clearance) beyond the tip radius, not a
                # fixed 15 mm (pinpush_1142: the 0.98-aligned face's start was 7.4 mm from a pin -> every push fell back
                # to the shank-side start); closer starts tried before giving up
                clr_td = a.ee_radius + float(over["cp"].get("sample_clearance", 0.008))
                # retry ladder scaled with the standoff (user 2026-12-10, = the sim's pin_approach.HEAD_LADDER 1 / 0.8 /
                # 0.6 x start_head): 25 mm -> 25 / 20 / 15 mm exactly as before; 12 mm -> 12 / 9.6 / 7.2 mm (the old
                # fixed list skipped 20 / 15 > start_head, i.e. 12 mm had no retries)
                from ci_mpc_planner.pin_approach import HEAD_LADDER as _HL
                for dist_ in tuple(round(f_ * a.start_head, 9) for f_ in _HL):
                    sp_ = c_w + dist_ * n_w
                    td_ok = not other_polys or min(_poly_gap(sp_, P_) for P_ in other_polys) > clr_td
                    path_ok = all(min(_poly_gap(c_w + (a.ee_radius + k_ * (dist_ - a.ee_radius) / 8) * n_w, P_)
                                      for P_ in other_polys) > a.ee_radius + 0.002 for k_ in range(9)) if other_polys else True
                    if td_ok and path_ok:
                        if best_ is None or score_ > best_[0]:
                            best_ = (score_, sp_, n_w, dist_)
                        break
            if best_ is not None:
                start = np.r_[best_[1], start[2]]
                print(f"push_c3plus_real: start behind the head face (push alignment {best_[0]:.2f}), "
                      f"{best_[3] * 1e3:.0f} mm from the face", flush=True)
            else:
                print("push_c3plus_real: no clear start behind a head face -> start behind the pin", flush=True)
        # round tool tip (--tool): the hand yaw does not change the contact -> keep the start yaw (pinpush_0950 push 4:
        # face_yaw turned the hand to -115 deg, joint 7 went 0.01 rad past its limit -> joint_velocity_violation reflex)
        if a.hand_yaw == "cost" and yawc is not None:
            _, _, R_h_, *_ = ee()
            q_y_ = st["q"].copy()
            psi, rows_ = yawc.choose(q_y_, start, (box_xy[0], box_xy[1], box_yaw), psi0,
                                     tick=lambda: (spin(0.0), publish(s["sp"], np.zeros(3), R_h_, True)))
            if a.log_yaw_inputs:
                out.setdefault("hand_yaw_inputs", []).append(dict(
                    stage="start", q=np.asarray(q_y_, float).tolist(), p=np.asarray(start, float).tolist(),
                    pin=[float(box_xy[0]), float(box_xy[1]), float(box_yaw)], psi_now=float(psi0),
                    psi=None if psi is None else float(psi),
                    rows=[(float(r_["psi"]), float(r_["cost"]), r_.get("why", "")) for r_ in rows_]))
            if psi is None:
                raise Abort("hand yaw: no feasible yaw at the start pose (IK / joint limits)")
            rb_ = min(rows_, key=lambda r_: r_["cost"])
            print(f"push_c3plus_real: hand yaw (cost) at the start {np.degrees(psi):.0f} deg: joint margin "
                  f"{rb_['margin']:.2f} rad, view {', '.join(f'{k} {v:.2f}' for k, v in rb_.get('vis', {}).items())}",
                  flush=True)
        else:
            psi = psi0 if a.hand_yaw == "fixed" else face_yaw(box_xy, box_yaw, start[:2], psi0)
        # up first (never sweep low over the table), then over to the start pose
        p_, *_ = ee()
        move_to(np.r_[p_[:2], max(p_[2], start[2])], R_yaw(psi))
        move_to(start, R_yaw(psi))
        if a.first_contact == "c3plus" or a.executor == "line":
            # C3+ picks the first contact (or the line executor makes its own standoff + vertical descent): hover at reposition height (its repos path lands at a sample that clears
            # every pin outline), no descent here
            rh = float(over["cp"].get("repos_height", 0.04))
            start = np.r_[start[:2], table_z + max(rh, start[2] - table_z)]
            move_to(start, R_yaw(psi))
        elif a.flat_push == "on" and start[2] > table_z + z_push + 0.001:
            # planned vertical descent at the start point (clear of every pin: start_clear) instead of the descend-first
            # guard: C3+ then starts at push height and only moves in x, y
            move_to(np.r_[start[:2], table_z + z_push], R_yaw(psi), speed=0.03)
        p_, *_ = ee()
        print(f"push_c3plus_real: at start {np.round(p_, 4).tolist()} (target {np.round(start, 4).tolist()}), hand yaw "
              f"{np.degrees(psi):.0f} deg", flush=True)
        if a.mode == "hold":
            t0 = time.monotonic()
            while time.monotonic() - t0 < 5.0:
                spin(0.004)
                check()
                publish(start, np.zeros(3), R_yaw(psi), True)
            out["hold"] = dict(err_mm=float(1e3 * np.linalg.norm(ee()[0] - start)))
            print(f"push_c3plus_real: hold error {out['hold']['err_mm']:.1f} mm", flush=True)
            lift_and_hold("end")
            log_fh.close()
            np.save(os.path.join(a.out, "rec.npy"), np.array(rec))
            return finish(0)

        # ---- planner (solver in a spawned process, as in Isaac)
        cfg = planner_cfg(a, over, table_z, other_polys, zinfo)
        # --multi needs full body states (push_c3plus._multi_state: pos incl. height, velocities, mass): the scan pins are
        # static -> zero velocity, centre at table + the pin's half height (5 mm), the planner's object mass
        clutter = [dict(kind="pin", pos=[o_[0], o_[1], table_z + 0.005 if a.multi > 0 else 0.0],
                        quat_wxyz=[math.cos(o_[2] / 2), 0.0, 0.0, math.sin(o_[2] / 2)],
                        lin_vel=[0.0, 0.0, 0.0], ang_vel=[0.0, 0.0, 0.0], mass=float(a.mass))
                   for o_ in zinfo.get("others", [])] if other_polys else None
        pool = cf.ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"), initializer=w_init,
                                      initargs=(cfg,))
        # the probe has been subscribed since start (a new PerceptionSource has no tracks yet: track age inf -> abort)
        obs = probe
        obs.reset(None, box_xy, box_yaw)
        obs.sel = sel

        gpf, gst = None, dict(last=None, raw=None)
        if a.gated_tracker == "on":
            import gated_pin_filter as GPF_
            gpf = GPF_.GatedPinFilter(gate=a.gated_gate, b0=[float(v_) for v_ in a.gated_b0.split(",")],
                                      r_tip=float(a.ee_radius), k_b=0.15 if a.gated_b_learn == "on" else 0.0)
            print(f"push_c3plus_real: gated pin filter ON (gate {a.gated_gate * 1e3:.1f} mm, b0 {a.gated_b0}, b learning "
                  f"{a.gated_b_learn})", flush=True)

        def state():
            p, v, _, _, _ = ee()
            po, qo, lo_, ao = obs.update()
            if gpf is not None:                  # physics-gated pin filter (--gated-tracker on)
                po = np.asarray(po, float).copy()
                zraw = (float(po[0]), float(po[1]), float(yaw_of(np.asarray(qo, float))))
                tip_r = np.asarray(p, float) - [0, 0, table_z]
                key_ = (round(zraw[0], 7), round(zraw[1], 7), round(zraw[2], 6))
                if key_ != gst["last"]:          # a new tracker measurement
                    gst["last"], gst["raw"] = key_, zraw
                    fp = gpf.step(time.monotonic(), zraw, tip_r, age=obs.age(), push_mode=bool(s.get("mode_c3")))
                else:
                    gpf.predict(tip_r)
                    fp = gpf.p.copy()
                po[0], po[1] = fp[0], fp[1]
                qo = np.array([math.cos(fp[2] / 2), 0.0, 0.0, math.sin(fp[2] / 2)])
                if not gpf.contact:              # untouched: no velocity
                    lo_, ao = np.zeros(3), np.zeros(3)
            x = np.zeros(19)
            x[0:3] = p - [0, 0, table_z]
            x[3:7] = qo
            x[7:10] = np.asarray(po) - [0, 0, table_z]
            x[10:13] = v
            x[13:16] = ao
            x[16:19] = lo_
            return x

        def track_age():
            # seconds since the selected track was last MEASURED (its stamp, system clock = ZED SDK stamps), not since the
            # tracker last republished it: a frozen, unmeasured track looked fresh for up to 3 s (c3push_1207, src-3f/af
            # 406733a)
            # a dead tracker reads as a stale track: abort with the real cause (c3push_1214: object_tracker KeyError on
            # a gate-rejected fit, the runner retreated and reported "box track lost")
            if tracker.poll() is not None:
                raise Abort(f"object_tracker exited (code {tracker.returncode}), see perception.log")
            return obs.age()

        viz = None
        if a.viz:
            from c3_viz import C3Viz
            viz = C3Viz(node, table_z, (p0.size[0], p0.size[1], H / 2), region, a.ee_radius, a.perc_hold,
                        log_path=os.path.join(a.out, "dash.jsonl"))
        dc_others = [np.asarray(o_, float) for o_ in zinfo.get("others", [])] if (a.object == "pin" and
                                                                                   zinfo.get("declutter")) else []
        dc_grip, dc_gap0, dc_need = None, None, []
        if dc_others:
            from ci_mpc_planner import declutter as DC_
            dc_grip = DC_.Gripper(margin=a.grasp_margin)
            h0_ = [float(v) for v in a.pin_hint.split(",")]
            pin0_ = np.array([h0_[0], h0_[1], math.radians(h0_[2])])
            dc_gap0 = DC_.min_pin_dist(0, [pin0_] + dc_others)
            dc_need = DC_.freed_by(pin0_, np.asarray(zinfo["declutter"]["target"], float), dc_others, dc_grip)
            print(f"push_c3plus_real: declutter stop rules: graspable (margin {a.grasp_margin * 1e3:.0f} + "
                  f"{a.stop_buffer * 1e3:.0f} mm){' OFF' if a.no_stop_graspable else ''}; neighbour guard "
                  f"{('overlap > %.1f mm only' % (a.neighbour_overlap * 1e3)) if a.neighbour_overlap > 0 else ('%.1f mm' % (a.neighbour_guard * 1e3))}"
                  f" (start gap {dc_gap0 * 1e3:.1f} mm); also wait for "
                  f"{len(dc_need)} pin(s) this push frees", flush=True)
            if zinfo.get("blocker") and a.blocker_stop == "freed" and dc_need:
                # --blocker-stop freed (as declutter_e2e): the graspable stop (pin + the pins it frees) instead of the
                # run-to-target rule, once the pin moved >= 5 mm (blockers drifted into the 120 s timeout: 1216 push 5,
                # 1257 push 4). The at-goal tolerance stays --loosen-tol (the worker is already configured).
                zinfo["blocker_freed"] = True
                print(f"push_c3plus_real: blocker step: stops when the {len(dc_need)} pin(s) it frees are graspable "
                      f"(after >= 5 mm)", flush=True)
        t_lim_ = a.blocker_timeout if (zinfo.get("blocker") and a.blocker_timeout > 0) else a.timeout
        ffa_kw = {k: float(v) for k, v in (kv.split("=", 1) for kv in a.ffa)}
        assert set(ffa_kw) <= {"up", "tau", "v_lo", "v_hi", "gap", "win", "win_fast", "normal_dir"}, \
            f"--ffa: unknown keys {set(ffa_kw)}"
        ffa = pc.ForceAdapt(kmax=a.ff_max, **ffa_kw) if a.ff_adapt == "on" else None
        if ffa is not None and ffa_kw:
            print(f"[ff-adapt] overrides {ffa_kw}", flush=True)
        s["ee"], s["err_min"], s["n_gated"] = (None, None), float("inf"), 0
        gi = 0
        pool.submit(w_reset_goal, *goals[0]).result()
        if dc_others and not a.no_stop_graspable and not zinfo.get("loosen"):
            # the graspable shortfall (same rule as the graspable stop below): logged per solve (log.jsonl sw.shortfall)
            pool.submit(pc.w_set_progress, dict(others=[o_.tolist() for o_ in dc_others], margin=a.grasp_margin,
                                                stop_buffer=a.stop_buffer, need=list(dc_need))).result()
        t_goal0 = time.monotonic()
        # cp.progress_window_s > 0 (the H1 preset): seconds of executed pushing for the progress window = time since the
        # goal started minus stale-track holds (the sim: t_push, solve pauses excluded; the robot moves while solving)
        pw = dict(t0=t_goal0, held=0.0, h0=None)
        fut, fut_t, last_solve = None, None, None
        x = state()
        cmd = dict(mode="hold", t=np.array([time.monotonic()]), p=x[IPE][None].copy(), f=np.zeros((1, 3)))
        psi_pending, held, retreat_T, blend = None, False, 0.0, None
        next_solve = next_pub = next_tj = time.monotonic()
        # --stop-and-go phase machine (settle -> solve -> exec); exec_clock = executed pushing [s] for the progress window
        sgv = [float(v_) for v_ in a.sg_settle.split(",")]
        sg = dict(phase="settle", t0=time.monotonic(), hold=x[IPE].copy(), t_end=None, exec_clock=0.0, n=0,
                  settle_s=0.0, exec_s=0.0, solve_s=0.0, cap_hits=0) if a.stop_and_go else None
        if sg is not None:
            cmd = dict(mode="hold", t=np.array([time.monotonic()]), p=sg["hold"][None].copy(), f=np.zeros((1, 3)))
            sg_log = open(os.path.join(a.out, "sg_cycles.jsonl"), "w")
        nb_seen = set()
        while gi < len(goals):
            rclpy.spin_once(node, timeout_sec=0.0005)
            t = time.monotonic()
            check()
            s["mode_c3"] = cmd["mode"] == "c3"
            x = state()
            if a.track_neighbours > 0 and zinfo.get("others"):
                # live neighbour poses (pin_tracker nb<j>, j = index in zinfo["others"]): planner clutter (multi state +
                # sampler clearance), the runner's touch-down checks (other_polys) and the declutter rules (dc_others)
                for j_, ((_, nxy, nyaw, nv, nw), nage) in obs.neighbours().items():
                    if j_ >= len(zinfo["others"]):
                        continue
                    if j_ not in nb_seen:
                        nb_seen.add(j_)
                        print(f"push_c3plus_real: neighbour {j_} tracked at {np.round(nxy, 4).tolist()} "
                              f"(scan {np.round(zinfo['others'][j_][:2], 4).tolist()})", flush=True)
                    live = nage < 1.0
                    if clutter is not None:
                        c_ = clutter[j_]
                        c_["pos"][0], c_["pos"][1] = float(nxy[0]), float(nxy[1])
                        c_["quat_wxyz"] = [math.cos(nyaw / 2), 0.0, 0.0, math.sin(nyaw / 2)]
                        c_["lin_vel"] = [float(nv[0]), float(nv[1]), 0.0] if live else [0.0, 0.0, 0.0]
                        c_["ang_vel"] = [0.0, 0.0, float(nw) if live else 0.0]
                    if dc_others:
                        dc_others[j_] = np.array([nxy[0], nxy[1], nyaw])
                    if other_polys:
                        other_polys[2 * j_:2 * j_ + 2] = DC_.pin_polys((nxy[0], nxy[1], nyaw))
            age = track_age()
            s["box"] = (x[IPO][:2].copy(), float(yaw_of(x[IQ])))
            if age > a.perc_abort + (retreat_T if held else 0.0):
                raise Abort(f"box track lost for {age:.1f} s")
            bxy = x[IPO][:2]
            if not (region[0] - 0.03 <= bxy[0] <= region[1] + 0.03 and region[2] - 0.03 <= bxy[1] <= region[3] + 0.03):
                raise Abort(f"box at {np.round(bxy, 3).tolist()} left the region")
            stale = obs.stale(a.perc_hold, a.cam_stale)
            if stale and not held:          # stale box: no new solves; retreat out of the ZED's view
                held = True
                pw["h0"] = t
                p0_ = x[IPE].copy()
                if a.retreat_z > 0:
                    u_r = bxy / max(np.linalg.norm(bxy), 1e-6)
                    # back off 8 mm horizontally away from the box first: a retreat that starts in contact would otherwise
                    # slide up the face still pressing a few N (in-contact set-point inside the box, K 2500) and drag the
                    # 50 g cube up with mu 0.42 (src-59 review, fake --blind-contact runs)
                    u_b = p0_[:2] - bxy
                    u_b = u_b / np.linalg.norm(u_b) if np.linalg.norm(u_b) > 1e-6 else -u_r
                    pb_ = np.r_[p0_[:2] + 0.008 * u_b, p0_[2]]
                    p1_ = np.r_[pb_[:2], max(p0_[2], a.retreat_z)]
                    p2_ = np.r_[bxy - a.start_back * u_r, p1_[2]]
                    tb_ = t + 0.25
                    t1_ = tb_ + max(0.2, (p1_[2] - p0_[2]) / (0.8 * a.max_speed_z))
                    t2_ = t1_ + max(0.2, float(np.linalg.norm(p2_[:2] - p1_[:2])) / 0.08)
                    cmd = dict(mode="hold", t=np.array([t, tb_, t1_, t2_]), p=np.stack([p0_, pb_, p1_, p2_]),
                               f=np.zeros((4, 3)))
                    retreat_T = t2_ - t
                    if viz is not None:
                        viz.event(f"box track {age:.1f} s old: retreat out of the camera view", "warn")
                    print(f"push_c3plus_real: box track {age:.1f} s old: retreating out of the camera view to "
                          f"{np.round(p2_, 3).tolist()} ({retreat_T:.1f} s)", flush=True)
                else:
                    cmd = dict(mode="hold", t=np.array([t]), p=p0_[None], f=np.zeros((1, 3)))
                    retreat_T = 0.0
                    print(f"push_c3plus_real: box track {age:.1f} s old: holding", flush=True)
                    if viz is not None:
                        viz.event(f"box track {age:.1f} s old: holding", "warn")
            elif not stale and held:
                held = False
                pw["held"] += t - (pw["h0"] if pw["h0"] is not None else t)
                pw["h0"] = None
            if fut is not None and fut.done():
                r = fut.result()
                last_solve, fut = t - fut_t, None
                pstat = None
                if r.get("ee_gap") is not None:
                    s["ee"] = (r["ee_gap"], r.get("ee_normal"))
                if dc_others:                    # declutter push: graspable -> done; neighbour -> stop + rescan
                    pstat, pgap = DC_.push_status((x[IPO][0], x[IPO][1], float(yaw_of(x[IQ]))), dc_others, dc_grip,
                                                  start_gap=dc_gap0, stop_buffer=a.stop_buffer,
                                                  guard=a.neighbour_guard if a.neighbour_guard > 0 else -1.0,
                                                  need=dc_need,
                                                  overlap_tol=a.neighbour_overlap if a.neighbour_overlap > 0 else None)
                    if pstat == "graspable" and (a.no_stop_graspable or
                                                 (zinfo.get("loosen") and not zinfo.get("blocker_freed"))):
                        pstat = None
                    if pstat == "graspable" and zinfo.get("segments") and gi < len(goals) - 1:
                        pstat = None                 # same-pin sequence: graspable counts on the last leg only
                    if pstat == "graspable" and zinfo.get("blocker_freed") and \
                            np.linalg.norm(x[IPO][:2] - pin0_[:2]) < 0.005:
                        pstat = None                 # a blocker must have moved >= 5 mm (no instant stop)
                    if pstat is None and zinfo.get("room") and t - s.get("room_t", -1.0) > 0.3:
                        s["room_t"] = t
                        import pin_plan as PP_
                        rm_ = zinfo["room"]
                        Q_ = [np.asarray(q, float) for q in rm_["zp"]]
                        q0_ = Q_[rm_["i0"]].copy()
                        if "room0" not in s:          # rest already valid at the start: the push is for something
                            s["room0"] = PP_.rest_valid(Q_, rm_["rest"], dc_grip, a.ee_radius, rm_["fl"])[0]  # else
                        Q_[rm_["i0"]] = np.array([x[IPO][0], x[IPO][1], float(yaw_of(x[IQ]))])
                        if not s["room0"] and np.linalg.norm(Q_[rm_["i0"]][:2] - q0_[:2]) >= 0.003 and \
                                PP_.rest_valid(Q_, rm_["rest"], dc_grip, a.ee_radius, rm_["fl"])[0]:
                            pstat, pgap = "room", float("nan")
                    if pstat == "neighbour" and a.neighbour_contact == "continue":
                        # user 2026-12-03 (pinpush_1544_2, a pile of crossing pins: 3 pushes in a row stopped on
                        # 'neighbour', each followed by a 70 s scan): an overlap that appears WHILE the tip pushes the
                        # pin is real pile contact (Push Anything pushes objects in contact) -> keep pushing; with the
                        # tip away from the pin the pin cannot have moved -> a pose error -> stop + rescan as before
                        g_t_ = DC_.point_outline_dist(x[IPE][:2], (x[IPO][0], x[IPO][1], float(yaw_of(x[IQ])))) \
                            - float(a.ee_radius)
                        if x[IPE][2] < 0.015 and g_t_ <= a.neighbour_contact_gap:
                            if not s.get("nb_contact_logged"):
                                s["nb_contact_logged"] = True
                                print(f"push_c3plus_real: pin overlaps a neighbour while pushed (tip gap "
                                      f"{g_t_ * 1e3:.1f} mm): pile contact, continuing", flush=True)
                            pstat = None
                    if pstat is not None:
                        out["stop"] = dict(reason=pstat, gap_mm=float(1e3 * pgap), t=float(t - t_goal0))
                        if pstat == "room":
                            print(f"push_c3plus_real: STOP push: the rest of the plan is now valid (room made) after "
                                  f"{t - t_goal0:.1f} s", flush=True)
                        else:
                          print(f"push_c3plus_real: STOP push: pin {'graspable' if pstat == 'graspable' else 'within '}"
                              f"{'' if pstat == 'graspable' else f'{pgap * 1e3:.1f} mm of another pin (contact or track swap)'} "
                              f"after {t - t_goal0:.1f} s", flush=True)
                if a.away_stop > 0 and pstat is None and not r["at_goal"]:
                    s["err_min"] = min(s["err_min"], float(r["pos_err"]))
                    if r["pos_err"] > s["err_min"] + a.away_stop:
                        pstat = "away"
                        out["stop"] = dict(reason="away", gap_mm=None, t=float(t - t_goal0))
                        print(f"push_c3plus_real: STOP push: object moved away from its goal ({r['pos_err'] * 1e3:.0f} mm, "
                              f"best {s['err_min'] * 1e3:.0f} mm) after {t - t_goal0:.1f} s", flush=True)
                if r["at_goal"] or pstat is not None or t - t_goal0 > t_lim_:
                    okg = bool(r["at_goal"]) or pstat in ("graspable", "room")
                    out["results"].append(dict(goal=gi, success=okg, time=t - t_goal0, pos_err=r["pos_err"],
                                               ang_err=r["ang_err"], target=[*goals[gi][0].tolist(), goals[gi][1]]))
                    print(f"push_c3plus_real: goal {gi} {'reached' if okg else 'TIMEOUT'} in {t - t_goal0:.1f} s, err "
                          f"{r['pos_err'] * 1e3:.1f} mm / {np.degrees(r['ang_err']):.1f} deg (camera)", flush=True)
                    if viz is not None:
                        viz.event(f"goal {gi + 1} {'reached' if okg else 'TIMEOUT'} in {t - t_goal0:.1f} s, err "
                                  f"{r['pos_err'] * 1e3:.1f} mm / {np.degrees(r['ang_err']):.1f} deg",
                                  "good" if okg else "bad")
                    gi += 1
                    if sg is not None:
                        out.setdefault("stop_and_go", []).append(dict(goal=gi - 1, cycles=sg["n"], settle_s=sg["settle_s"],
                                                                      exec_s=sg["exec_s"], solve_s=sg["solve_s"],
                                                                      settle_cap_hits=sg["cap_hits"]))
                        sg.update(phase="settle", t0=t, hold=x[IPE].copy(), n=0, settle_s=0.0, exec_s=0.0, solve_s=0.0,
                                  cap_hits=0, exec_clock=0.0)
                        cmd = dict(mode="hold", t=np.array([t]), p=sg["hold"][None].copy(), f=np.zeros((1, 3)))
                    if gi >= len(goals) or (zinfo.get("segments") and pstat is not None):
                        break                        # a stop (neighbour, away, graspable) ends a same-pin sequence
                    pool.submit(w_reset_goal, *goals[gi]).result()
                    t_goal0, last_solve, next_solve = time.monotonic(), None, time.monotonic()
                    pw = dict(t0=t_goal0, held=0.0, h0=None)
                    if ffa is not None:
                        ffa.reset()
                    s["err_min"] = float("inf")
                elif held and sg is not None:
                    sg.update(phase="settle", t0=t)
                elif not held:
                    if viz is not None:
                        viz.plan(r, last_solve)
                    blend = (cmd, t) if a.plan_blend > 0 else None
                    if a.conv_gate == "on" and r.get("mode") == "c3" and r.get("viol") and \
                            float(r["viol"][-1]) > a.viol_warn:
                        # unconverged C3 plan: hold the tip instead of executing it
                        s["n_gated"] += 1
                        if s["n_gated"] == 1:
                            print(f"push_c3plus_real: conv gate: holding (ADMM violation {float(r['viol'][-1]):.1f} > "
                                  f"{a.viol_warn:g})", flush=True)
                        cmd, blend = dict(mode="hold", t=np.array([t]), p=x[IPE][None].copy(), f=np.zeros((1, 3))), None
                    elif sg is not None:
                        # execute K knot intervals from NOW (the plan was made from the settled state; the world held
                        # still while it was solved): knot 0 at t
                        tk_ = np.asarray(r["t"], float)
                        K_ = min(a.sg_k, len(tk_) - 1)
                        cmd = dict(r, t=tk_ - tk_[0] + t)
                        sg["solve_s"] += t - sg["t0"]
                        sg.update(phase="exec", t_exec0=t, t_end=t + float(tk_[K_] - tk_[0]), n=sg["n"] + 1)
                    else:
                        cmd = r
                    if r["mode"] == "repos" and r["repos_target"] is not None and a.hand_yaw == "face":
                        psi_new = face_yaw(x[IPO][:2], yaw_of(x[IQ]), r["repos_target"][:2], psi0)
                        if abs(wrap(psi_new - psi)) > np.radians(2):
                            psi_pending = psi_new
                    log_fh.write(json.dumps(dict(t=fut_t - t_start, goal=gi, mode=r["mode"], pos_err=r["pos_err"],
                                                 ang_err=r["ang_err"], wall_ms=r["wall_ms"], solve=last_solve,
                                                 reason=r["reason"], curr=r["curr"], best=r["best"], psi=psi,
                                                 track_age=age,
                                                 viol=(float(r["viol"][-1]) if r.get("viol") else None),
                                                 sw=r.get("sw"), ee_gap=r.get("ee_gap"),
                                                 sp_bias=(np.round(s["sp_bias"], 5).tolist() if s.get("sp_bias") is not None
                                                          else None),
                                                 ffa_k=(round(float(ffa.k), 3) if ffa is not None else None),
                                                 f_plan=([round(float(c), 4) for c in np.asarray(r["f"])[0]]
                                                         if r.get("f") is not None and len(r["f"]) else None))) + "\n")
                    # complementarity health (pinpush_1214 root cause: unconverged ADMM let ground friction "propel"
                    # the pin in the plan): warn when the last ADMM round is still far from consensus
                    if r.get("viol") and r["mode"] == "c3":
                        s["viol_hist"] = (s.get("viol_hist") or [])[-29:] + [float(r["viol"][-1])]
                        if len(s["viol_hist"]) == 30 and np.median(s["viol_hist"]) > a.viol_warn and \
                                not s.get("viol_warned"):
                            s["viol_warned"] = True
                            print(f"push_c3plus_real: WARNING C3 complementarity not converged (median ADMM "
                                  f"violation {np.median(s['viol_hist']):.1f} over 30 solves > {a.viol_warn}): plans "
                                  f"may move the object without contact - raise --admm", flush=True)
            # a held (stale-track) run must still reach its goal timeout: the timeout is evaluated on a solve result, and
            # with no solves while held a run hung until the batch job limit (ovn_b1 ON/s0, src-eb 2026-11-16)
            if sg is not None and not held:
                if sg["phase"] == "exec" and t >= sg["t_end"]:
                    # stop: hold the last commanded set-point (sim: s1_episode), settle, then plan again
                    sg["exec_s"] += sg["t_end"] - sg["t_exec0"]
                    sg["exec_clock"] += sg["t_end"] - sg["t_exec0"]
                    sg["hold"] = np.asarray(interp(cmd, sg["t_end"])[0], float).copy()
                    cmd = dict(mode="hold", t=np.array([t]), p=sg["hold"][None].copy(), f=np.zeros((1, 3)))
                    sg.update(phase="settle", t0=t)
                if sg["phase"] == "settle" and fut is None:
                    v_tip = float(np.linalg.norm(x[10:13]))
                    v_obj = float(np.linalg.norm(x[16:18]))         # tracked pin, planar
                    calm = v_tip < sgv[1] and v_obj < sgv[0]
                    if calm or t - sg["t0"] >= sgv[2]:
                        sg["settle_s"] += t - sg["t0"]
                        sg["cap_hits"] += int(not calm)
                        sg_log.write(json.dumps(dict(t=t - t_start, goal=gi, cycle=sg["n"], settle_s=t - sg["t0"],
                                                     cap=not calm, v_tip_mm_s=1e3 * v_tip, v_obj_mm_s=1e3 * v_obj,
                                                     exec_clock=sg["exec_clock"])) + "\n")
                        fut, fut_t = pool.submit(w_cycle, x, t, None, None, clutter, sg["exec_clock"]), t
                        sg.update(phase="solve", t0=t)
            elif fut is None and t >= next_solve and (not held or t - t_goal0 > t_lim_):
                ec_ = t - pw["t0"] - pw["held"] if cp_.progress_window_s > 0 else None
                fut, fut_t = pool.submit(w_cycle, x, t, last_solve, None, clutter, ec_), t
                next_solve = t + a.period
            if t >= next_pub:
                p, v = interp(cmd, t)
                if blend is not None and not held:
                    w_ = (t - blend[1]) / a.plan_blend
                    if w_ >= 1.0:
                        blend = None
                    else:
                        w_ = w_ * w_ * (3 - 2 * w_)
                        p_o, v_o = interp(blend[0], t)
                        p = (1 - w_) * np.asarray(p_o) + w_ * np.asarray(p)
                        v = (1 - w_) * np.asarray(v_o) + w_ * np.asarray(v)
                if psi_pending is not None and x[IPE][2] > z_push + a.yaw_air:
                    psi, psi_pending = psi_pending, None
                mc = {"c3": 0, "repos": 1}.get(cmd["mode"], -1)
                if a.flat_push == "on" and cmd["mode"] == "c3" and not held:
                    # planar pushing: C3+'s contact plan in x, y; the tip stays at push height (its plan's z bobbed
                    # 4-25 mm and fought the descend-first guard, pinpush_1016 push 1: 15 s next to the pin)
                    p = np.r_[np.asarray(p, float)[:2], z_push]
                    v = np.r_[np.asarray(v, float)[:2], 0.0]
                # C3+'s planned force at t (first-order hold of the knots, as mujoco_push's interp), horizontal part
                f_plan = np.zeros(3)
                if cmd.get("f") is not None and len(cmd["f"]):
                    i_f = int(np.clip(np.searchsorted(cmd["t"], t, side="right") - 1, 0, len(cmd["f"]) - 1))
                    f_plan[:2] = np.asarray(cmd["f"][i_f], float)[:2]
                ff = np.zeros(3)
                if ffa is not None:
                    if cmd["mode"] == "repos":
                        ffa.reset()
                    act_ = cmd["mode"] == "c3" and not held and x[IPE][2] < z_push + 0.003 and age < 0.5
                    ffa.update(t, act_, s["ee"][0], x[IPO][:2], goals[gi][0])
                    if act_:
                        ff = ffa.force(f_plan[:2], s["ee"][1])
                        nf = float(np.linalg.norm(ff))
                        ff = ff * min(1.0, a.ff_max / nf) if nf > 1e-9 else ff
                elif a.ff_force == "on" and cmd["mode"] == "c3" and not held and x[IPE][2] < z_push + 0.003:
                    nf = float(np.linalg.norm(f_plan[:2]))
                    ff[:2] = f_plan[:2] * (min(1.0, a.ff_max / nf) if nf > 1e-9 else 0.0)
                integ_ = cmd["mode"] == "hold" or a.push_integral == "on"
                if sg is not None and sg["phase"] in ("settle", "solve") and not held:
                    integ_, ff = False, np.zeros(3)       # sim settle: brake on the set-point, integral / ff off
                publish(np.asarray(p) + [0, 0, table_z], v, R_yaw(psi), integ_, mc, ff=ff)
                next_pub = max(next_pub + 1.0 / a.cmd_rate, t)
                if t >= next_tj:
                    g, gyaw = goals[gi]
                    for kk, val in (("t", t - t_start), ("goal", gi), ("t_goal", t - t_goal0), ("obj", x[IPO].copy()),
                                    ("yaw", float(yaw_of(x[IQ]))), ("ee", x[IPE].copy()), ("sp", s["sp"] - [0, 0, table_z]),
                                    ("pd", np.asarray(p, float)), ("mode", mc),
                                    ("pos_err", float(np.linalg.norm(x[IPO][:2] - g))),
                                    ("ang_err", float(abs(wrap(yaw_of(x[IQ]) - gyaw)))), ("psi", psi),
                                    ("q", st["q"].copy()), ("track_age", min(age, 99.0)), ("f_ext", st["f_ext"].copy()),
                                    ("f_plan", f_plan.copy()), ("ff", ff.copy()),
                                    ("obj_raw", np.array(gst["raw"] if gst["raw"] is not None else [np.nan] * 3, float)),
                                    ("gpf_contact", bool(gpf.contact) if gpf is not None else False),
                                    ("gpf_b", gpf.b.copy() if gpf is not None else np.zeros(2)),
                                    ("gpf_gap", float(gpf.g) if gpf is not None else float("nan"))):
                        tj[kk].append(val)
                    next_tj = t + 0.05
                    if viz is not None:
                        viz.state(x[IPO], x[IQ], x[IPE], s["sp"], g, gyaw, gi, len(goals), tj["pos_err"][-1],
                                  tj["ang_err"][-1], min(age, 99.0), st["f_ext"], held, t - t_start, cmd["mode"])
        if sg is not None:
            sg_log.close()
        lift_and_hold("end")
        if a.clear_pose:                     # out of the ZED view for the next detection (pinpush loop)
            s["aborting"] = False
            pc_ = np.array([float(v) for v in a.clear_pose.split(",")])
            p_, _, R_, *_ = ee()
            s["sp"] = p_.copy()
            move_to(np.r_[p_[:2], max(p_[2], pc_[2])], R_)
            move_to(pc_, R_)
            print(f"push_c3plus_real: at the clear pose {np.round(ee()[0], 3).tolist()}", flush=True)
        code = 0
    except (Abort, KeyboardInterrupt) as e:
        msg = str(e) if isinstance(e, Abort) else "Ctrl-C"
        print(f"push_c3plus_real: ABORT: {msg}", flush=True)
        if locals().get("viz") is not None:
            locals()["viz"].event(f"ABORT: {msg}", "bad")
        out["aborted"] = msg
        lift_and_hold(msg)
        code = 2
    log_fh.close()
    if locals().get("viz") is not None:
        locals()["viz"].close()
    np.savez(os.path.join(a.out, "traj.npz"), **{kk: np.array(v) for kk, v in tj.items()})
    np.save(os.path.join(a.out, "rec.npy"), np.array(rec))
    if obs is not None:
        out["perception"] = obs.stats
    n_ok = sum(r["success"] for r in out["results"])
    print(f"SUMMARY real c3plus box: {n_ok}/{len(goals)} goals ({len(out['results'])} attempted)"
          f"{', ABORTED: ' + out['aborted'] if out['aborted'] else ''} -> {a.out}", flush=True)
    return finish(code)


if __name__ == "__main__":
    sys.exit(main())
