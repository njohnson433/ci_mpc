# FR3 steel-pin declutter pipeline: patch inventory (state 2026-11-23 ~22:00)

Read-only analysis. Sources: `docs/PROGRESS.md` (pin task 2026-11-17 11:00 to 2026-11-23 21:43, plus the box-era
entries 11-13 to 11-16 for patches that are still active), `git log --since=2026-11-10` (470 commits, about 300 of them
since 11-17), `ControllerParams` / `C3Options` / `PlannerParams` in `ci_mpc_planner/ci_mpc_planner/c3plus/`, the argparse
options of `push_c3plus_real.py`, `pin_plan.py`, `pin_update.py` and `tool_session_real.py`, and the env switches in
`declutter_loop.sh` and `declutter.py`.

Dates are PROGRESS entry headers (MM-DD ~HH:MM). Run ids are `pinpush_HHMM` (the robot) or Isaac configs.
"Root cause" is my judgment and is tagged with a cluster id from the "Root-cause clusters" section (RC1 to RC11).

## Terms used below

- **Robot stack names.**
  - **preset** = the `pinpush` defaults in `mpc_free_space_session.sh`: `--object pin --mass 0.0226 --z-push 0.008 --mu-ee 0.2 --max-speed 0.10 --timeout 120 --max-force 8 cp.w_Q=8000 cp.w_Q_pos=5000 cp.repos_height=0.04 cp.progress_loops=48 cp.buffer_distance=0.015 cp.sample_clearance=0.012 cp.ang_tol=0.2`.
  - **1549 stack** = preset + `--declutter-cost --admm 8 cp.progress_drop=0.1 cp.progress_loops=64 cp.eval_workers` + `--ff-adapt on` (3 N at the time).
  - **cma1 / 1619 stack** = 1549 + `c3_to_repos_frac 0.9`, `repos_to_repos_frac_pos 0.9`, `progress_loops 48`, `c3_min_clearance 0.003`, `--ffa up=2.5 v_hi=0.025`, ff_max 5.
  - **executor stack (1658 / 1749)** = cma1 + `--first-contact c3plus` + `cp.exec_pin_motion` + `--ffa gap=0.0015 normal_dir=1` (+ the 4 descent guards, explicit since e36e7b8).
- **Isaac configs:**
  - PDGc8 = declutter cost + ADMM 8;
  - PDGc8d1p64 = PDGc8 + progress_drop 0.1 / loops 64 (the Isaac baseline);
  - PDGffa = PDGc8d1p64 + ForceAdapt;
  - PDGexec = PDGffa + the executor stack.
- **Test environments:**
  - **e2e** = `scripts/sim/declutter_e2e.sh`: the offline loop, with a perfect tracker and the kinematic QSPin plant;
  - **push_env** = the RL env, `scripts/rl/push_env.py`;
  - **fake** = `fake_push_robot.py`.

---

## (1) High-level planner / task sequencing

The code is `ci_mpc_planner/declutter.py`, `scripts/real/pin_plan.py`, `scripts/real/declutter_loop.sh`, and the declutter parts of `push_c3plus_real.py`.

| ID | Patch / flag | Commit | Default / users | Trigger (run) | What it does | Evidence | Root cause compensated |
|---|---|---|---|---|---|---|---|
| H1 | Graspability rule: Franka pre-grasp footprint, head-only (`Gripper.shank_grasp=False`) | 27a7b60, 2d45e97 | ON everywhere | user decision 11-18 12:00 | A pin is graspable only across the square head. | tool_1101: 5/6 -> 2/6 graspable. | Task definition (not a patch). |
| H2 | Grasp margin 4 -> 8 -> 12 mm (`Gripper.margin`, `--grasp-margin 0.012`) | 91395b6, e62befb | ON (robot, e2e, Isaac) | user "too slim" after pinpush_1150 (11-18 14:05) | Free space required around the finger pads. | 8 mm: LCS 6/6 vs 4 mm 5/6 (11-17 21:00); 12 mm adds about 1 push (1150). | Perception error (RC3), handled as a fixed safety margin. |
| H3 | Swept-path check (path clear by 2 mm, min(2 mm, start gap) for touching pins) | 27a7b60, 5eb9293 | ON | first plan pushed pin 3 70 mm through pin 4 (11-17 12:45) | Rejects pushes whose straight swept footprint hits pins. | Needed for touching pins (11-17 15:00). | The planner assumes a straight-line push (RC8). |
| H4 | Skip pushes that already failed (< 20 % progress) | 46326fb | ON (planner) | LCS loop repeated one push 3x (11-17 15:00) | Failed pushes are not re-picked. | The LCS loop no longer repeats. | No execution-outcome memory (RC8). |
| H5 | Separation reward `w_sep 1.0`, capped `r_cap 3 cm` (`--w-sep`, `--sep-cap`) | 91395b6 -> 9d161a8 | ON (robot, pin_plan), Isaac flag | pinpush_1152 (11-19 12:30): pushed pin ended next to others | Goal = maximise gap to other pins (capped). | LCS held-out: fewer pushes / less shoving (11-17 21:30), but hybrid+sep FAILED new clusters 5/6 vs 6/6 (C3+ could not finish longer pushes). Re-adopted 11-19 together with the graspable stop. | No neighbour awareness in C3+ (RC7) plus no execution-risk model (RC8). |
| H6 | `--declutter-select score\|centroid\|hybrid` (runner) and `DECLUTTER_SELECT` (pin_plan) | d774421, f345cfd | score (default); centroid / hybrid opt-in | user (11-17 21:00, 11-23 pinpush_1749 "inside -> out") | Picks the pin order: score vs outside-in. | Centroid 3/6 vs greedy 6/6 on LCS (11-17); on 5 real scans outside-in needs 1-3 more pushes or dead-ends (1612: 4 blocked, 1749: 7) (11-23 20:10). | No execution-difficulty model: inner pins fail more on the robot (RC8). |
| H7 | `keep-free` | d774421 | off | - | Never make a graspable pin ungraspable. | none | RC8. |
| H8 | Near-miss ordering `--near-miss 0.0015` | e477f0e | ON (runner, pin_plan) | pinpush_1254: pin 0.2 mm short of the margin got pushed (11-18 16:05) | Pins short by < 1.5 mm go after the clearly blocked ones. | Anecdotal. | Fixed margin vs perception noise (RC3). |
| H9 | Run plan: numbered pins, full sequence per trusted scan, step re-check on the tracked list, replan only if invalid (`PIN_PLAN=1`, `--push-plan`) | 6a3675a | ON (robot) | user (11-19 13:40) | Executes step 1 of a sequence plan. | 1241: plan kept 4x, replanned once. | Execution off target means the plan needs re-checking (RC8). |
| H10 | `--ref-pins` / `--done` (stable numbering over rescans; drop the executed step) | b104328 | ON | pinsee renumbered pin #4 as #7 (pinpush_1241) | Keeps pin ids stable. | - | Bookkeeping bug. |
| H11 | Head-only access check (`access_ok head_only`, strip behind the head, half width tool_r + 2 mm) | b9b80ec | ON | pinpush_1345 push 1: 120 s with no pusher spot (11-19 17:10) | Planner access matches C3+'s head-only sampling (M10 `sample_parts`). | Replans 1345 / 1321 / 1310 / 1241: 0 blocked. | C3+ restricted to the head by a sampler patch (M10), so the planner has to mirror it (RC6). |
| H12 | Planner `best` = greedy + beam `plan_search` when greedy leaves pins blocked (`--planner`) | 6fa132d, 5611d13, a007076 | best (default) | pinpush_1321: only 2 pushes planned, 4 blocked (11-19 16:30) | Multi-push sequences, loosen steps. | 33/34 vs greedy 32/34 sorted (planner-only). | Greedy myopia: a real planner improvement. |
| H13 | Loosen steps run to target (`--loosen-tol 0.008`, no graspable stop) | a007076 | ON | search plans (11-19 16:50) | Prep pushes do not stop early. | - | RC8. |
| H14 | "Stuck" vs "done" reporting plus a confirm scan | b76350c | ON | 1321: "DONE" with pins blocked (11-19 16:30) | Honest loop end. | - | Bug. |
| H15 | Neighbour stop -> rescan (not a miss); whole-rest check of every plan | 3d4954a | ON | e2e batch 1: two neighbour stops ended runs (11-19 17:40) | Loop semantics. | Pins 15/31 -> 20/31 in e2e. | RC7 / RC3. |
| H16 | Graspable stop (`push_status`: stop once graspable with margin + `--stop-buffer 0.002`) | 9d161a8 | ON (robot), Isaac `--stop-graspable` | pinpush_1152: push wandered 120 s after the pin was free, spun 60 -> 276 deg | Ends the push on the task criterion, not the goal pose. | 1152 replay: 35.5 s instead of 120 s. Stop-buffer sweep 2-4.5 mm: no sim difference (11-20 evening). | C3+ goal pose is not the task goal; C3+ overshoots / spins (RC1). |
| H17 | Blocker steps wait for the pins they free (`declutter.freed_by`) | eb917aa | ON | pinpush_1217: pushes 3/6/8 stopped after 0.4-1.3 s | - | Replay: no instant stops. | Stop rule (H16) side effect: a patch on a patch. |
| H18 | Freed pins use the plain margin | b77cedb | ON | pinpush_1345 push 2: ~100 mm overshoot | - | Replay stop at 7.7 s. | Patch on H16. |
| H19 | Blocker steps run to target (+-8 mm) | ddbccac | ON (robot + e2e) | rt1: 12/82 C3+ pushes ended at once and were re-picked (11-20 00:00) | - | - | Patch on H16 / H17. |
| H20 | `--blocker-stop target\|freed`, `--blocker-timeout` | 88d3285, afc6a6e | target (default) | blockers drift and time out (1216 push 5) | - | e2e: freed 119 vs target 118/125 (tie). | RC1 (blocker pushes drift). |
| H21 | Plan-aware graspable stop (`--plan-aware-stop`) | 89f13ba, 37dce81; pruned a181bda | REMOVED (lost) | 1142 plan churn | Stop only if the rest of the plan stays valid. | e2e: on 119/125 vs off 125/125. | RC8. |
| H22 | Uncertainty-based rescans (`pin_update.py --max-risk 0.25`, per-pin sigma, Monte Carlo decision risk) | bc936c0 -> 4b62873 | ON (robot) | 1016: 4 rescans, 2 useless (11-20 12:30) | Rescan only if a scan would change a decision with p > 0.25. | e2e: scans -51 % (95 -> 47), pins 85 -> 83/89. | Tracker error / swaps (RC3). |
| H23 | Ending decisions always on a scan; robust final check (`--check-robust`, `--p-done 0.9`; `STRICT_MARGIN 0.0133`) | ae3ccb8 | ON | e2e 1106 seed 1: "all graspable" with one blocked | Borderline pins get one more push at a 13.3 mm margin. | e2e 107/107, 14/14. | Scan noise at the margin (RC3). |
| H24 | `W_LEFT 1000` (was 100) | 655ba93 | ON | "do nothing" (400) beat a 4-push plan (635) | Cost bug. | e2e 85/89. | Bug (not a patch). |
| H25 | Inner-pin cost `W_IN 120` (`DECLUTTER_W_IN`), plus target depth | 655ba93, 8e66716 | ON | 1016: centre pin pushed 10 cm through the pile twice; 1244 push 5 inward | Soft cost on pushing inner pins / into the pile. | e2e best + W_LEFT + inner 89/89 (12/12) vs 85/89. | No execution-risk model: dense-core pushes fail on the robot (RC8). |
| H26 | Kinematic reach map (`DECLUTTER_REACH_MAP`, `DECLUTTER_REACH_MARGIN 0.15`) | e48ef38, 17e426f | ON | pinpush_1232: joint-4 watchdog abort (target margin 0.14) | Targets need joint margin >= 0.15 rad. | e2e: off 125, 0.15 119, 0.20 118/125 (sim has no arm, so it can only lose there). | Arm kinematics not in the planner (RC9). |
| H27 | Fixed push-target x_min | (temp copy) | DROPPED (lost) | 1216 | - | 0.30 143/143 vs 0.33 134/143. | RC9. |
| H28 | `DECLUTTER_NO_VACATED`, `DECLUTTER_TOOL_CLEAR`, `DECLUTTER_W_SEP`, `W_INWARD`, select outin / outin_blocked_only, `--planner outin` | fbb0199, ebfcdfb; pruned a181bda | REMOVED | 1106 crossing paths | - | e2e: all lose or tie (106 vs 101-105/107). | RC8. |
| H29 | Same-pin push merge (`DECLUTTER_MERGE=1`) | 231bd2e | ON | 1549 scan 1 | Merges consecutive same-pin pushes. | 7 -> 6 pushes, 0 blocked. | Planner artefact. |
| H30 | Avoid list (`DECLUTTER_AVOID=1`, `--avoid`) | 13db761 | OFF (opt-in) | 1310 s2 / 1549: the same neighbour-stopped push was replanned 4x | Do not replan the same pin / target (15 mm). | "sim-neutral" (11-23 16:35); not used on the robot -> 1630 pushed a jammed pin 3x. | No execution-outcome memory (RC8). |
| H31 | `DECLUTTER_CLOSE_START` (close-start pins pushed only if the push opens the gap) | 26b84c0 | OFF | pinpush_1549: 5/14 pushes guard-stopped within 0.2-0.9 s, start gap 1.7-1.9 mm | - | Rejects 1549 pushes 5/6/8; no A/B logged. | The neighbour guard (H34) is too tight for touching starts (RC3 + RC7). |
| H32 | Look-ahead first push (`DECLUTTER_LOOKAHEAD=1`, `_K=5`) | e845b76 | OFF (used in 1749) | 1658: #9 chosen before the cheap #1 | First step by full-sequence cost. | Sequence 413 vs 427; e2e A/B pending; planning 26 s vs 6 s. | Greedy myopia (a real improvement) plus RC8. |
| H33 | `PIN_LOOP` push cap (8; 16 in some runs), 2-miss stop, push timeout 120 s | session, preset | ON | - | Bound the loop. | Cap matters for real executors: C3+ 68 -> 93 % at cap 8 -> 16 (e2e, 11-20 03:30). | RC1: pushes take long or fail. |
| H34 | **Neighbour guard** `--neighbour-guard 0.0015` = min(1.5 mm, start gap - 1 mm) -> stop + rescan | 9d161a8 | ON (robot), Isaac flag | 1152 track slid onto pin 6 | Stops on contact or a track swap. | Turned off for 1244 -> a track swap swept a pin through the pile -> back on (11-20 13:15). e2e A/B: neutral (125/125 both). 1549: 8/14 pushes ended on it. | Tracker swaps (RC3) plus C3+ blind to neighbours (RC7). |
| H35 | `DECLUTTER_GUARD_CLOSE` | 26b84c0, fix 21b62ae | OFF | 1549 pushes 4/7/10 tripped on ~1 mm jitter | Trips only near real contact for close starts. | First version: 61 instant stops in e2e (fixed). | Patch on H34 (RC3). |
| H36 | Re-target during the push (`--retarget`, e2e) | 71d6289; removed 25d10f0 | REMOVED | 1425 push 2 | - | Tie 47/91 vs 47/91. | RC7. |
| H37 | Cost-based push stop + plan repair | branch `cost-stop` | NOT LANDED | - | - | 240/250 live vs 236/250 repair; cost-stop v1 96/125. | RC1 (stop rules cannot fix pushes that do not deliver force). |
| H38 | `--clear-pose` home between pushes dropped for scan mode; scan ends hovering (`PIN_SCAN_END=hover`, `PINSEE_THEN` background plan) | e477f0e, 3ee3687, 0bd55ad | ON | user (1254), throughput | Saves ~8-9 s per scan. | - | Throughput (no root). |
| H39 | `PIN_VERIFY=1`: wrist check of touching pins instead of a full rescan (pin_update rc 3; `tool_session pinverify`, `--verify-tol/agree/yaw`) | ba212d9, 7236155 | OFF (not used in 1749) | 1749: 3 rescans with home moves, ~80 s each | ~10 s look at the touching pins. | Offline 1658 push 6: pin 1 2-cam mean 1.1 mm vs track 3.9 mm off; untested on the robot. | Contact makes the track untrustworthy (RC3). |
| H40 | `DECLUTTER_LEARN_SIGMA=1` (online error model, `--learn`) | 5629208 | OFF (recording ON) | user idea 11-21 | Mixture sigma per situation from scan-after-push truth. | Learned track 2.15 mm vs fixed 2.2; "constants were already right". | RC3. |

## (2) Perception and state estimation, including calibration

| ID | Patch / flag | Commit | Default / users | Trigger (run) | What it does | Evidence | Root cause compensated |
|---|---|---|---|---|---|---|---|
| S1 | Wrist depth abandoned -> wrist COLOUR (tool tip SAM two-ray, pin CAD silhouette fit) | 2a73e4c | ON | tool_1336: depth tip 46 mm cam-to-cam, across-shaft std 6-11 mm (11-17 13:40) | - | Two-ray lateral 0.41-0.82 mm (synthetic). | Sensor limit at 0.3 m (a real fix). |
| S2 | ZED = coarse region only; **pinsee** wrist scan (4 poses, tool beside the cluster), >= 2 wrist views per pin, ZED box filter (+2 cm) | 6c9af78, d12455d, ae08430, 6272428 | ON (`PIN_SCAN=1`) | pinpush_1042: ZED missed 2 of 6 touching pins and reported "done" at 0 pushes | - | tool_1101: 6/6 in 8/8 views, 1.8-2.4 mm. | ZED resolution 0.7 px/mm (a real fix). |
| S3 | Classical pin detector (flat-field + threshold + CAD fit), `--pin-detector auto` (SAM fallback) | bb80265, 8f36a6d, 0d6f560 | auto | SAM 30-46 s per scan | - | 11/11 scans same pins as SAM, median 0.7-1.1 mm, ~25x faster. | Speed (a real fix). |
| S4 | Multi-view fusion outlier drop (> 5 mm / > 12 deg); skip edge-clipped fits | cac6184 | ON | scan 1200: one edge view pulled the axis 7.2 deg | - | Axis max 7.2 -> 2.9 deg. | Per-view outliers (RC3). |
| S5 | SAM fallback only on unexplained pin pixels in >= 4 views; robust k-means splits (IoU >= 0.70, overlap <= 20 %) | 0d6f560 | ON | 1217 / 1241: SAM on every 3-pin blob | - | 49/50 multi-pin blobs kept; 17/17 scans classical. | Touching pins merge in images (RC3). |
| S6 | Scan nearby ZED clusters (`--pin-cluster-join 0.10`), `--known-pins` extra views | c2feab8, a52fed3 | ON | 1142: a pushed-away pin was lost; 1216: pin near the base lost (1 view) | - | 1142 rescans: 9 pins, no SAM. | Scan coverage (RC3). |
| S7 | `pin_tracker.py` live wrist-colour tracker (refine ~6 ms, fused cameras) | 71a7867 | ON | - | - | Jitter 0.67 / 0.45 mm in the open. | (Base component.) |
| S8 | Tracker first lock <= 12 mm of the hint, other pins masked, relocation <= 3 cm and closer to the estimate than to any other pin; runner abort if the track is > `--max-pin-offset 0.015` from the chosen pin | 6a13f08 | ON | pinpush_1646: locked a neighbour 42 mm away and pushed it | - | Aborts seen (1619 push 5: 17 mm; 1749 push 12: 24 mm). | Track identity under clutter (RC3). |
| S9 | Relocation keeps the head direction (seed nearest the estimate's yaw, drop if > 60 deg) | b104328 | ON | pinpush_1241 push 6: head/shank swapped twice -> 8.4 N abort | - | - | Head/shank ambiguity under occlusion (RC3). |
| S10 | Remove the post-relocation yaw gate (after the head-flip choice) | 06451f6 | ON | pinpush_1335 push 7: a real 80 deg spin rejected 37/38 times -> track lost | - | Replay 35/38 accepted (was 1/38). | Patch on S9 (RC3). |
| S11 | Look pose `--look-back 0.03` behind the pin, `--look-z 0.06` | 53d4af4, 0568d68 | ON | pinpush_0944: the shaft hid the pin in both wrist views | - | - | Tool occludes the wrist cameras (RC3). |
| S12 | Hand yaw by cost (`--hand-yaw auto` = cost with --tool: joint travel + limit barrier + wrist view of the pin) | 4ae7adc (fixed yaw 9d6573d) | auto | pinpush_0950 push 4: 290 deg turn -> j7 reflex | - | Fake: margin 0.52. | Arm kinematics + occlusion (RC9, RC3). |
| S13 | Hold set-point streamed during the hand-yaw choice | 7e62f25 | ON | 1106: 12 "no MPC command > 50 ms" | - | - | Bug / infra. |
| S14 | Per-pin sigmas (scan max(1, spread/2); tracked 2.2; touching / neighbour stop 6; stale 6; contact formula) | 4b62873 | ON | 1016 | Drives the rescan risk. | Measured: clean RMS 3.5 mm, contact 8.3 mm (11-20 evening): sigmas under-set. | RC3. |
| S15 | Tracker confidence / camera disagreement as a "perception bad" signal | not built | - | user 11-20 | - | Camera-disagreement stop fired on 41-100 of 110 pushes, caught the 1244 swap only ~22 s in. | RC3 (no internal signal; both cameras agree while both are wrong). |
| S16 | Sigma-based neighbour guard | not built | - | - | - | Same 28-29 trips as fixed 1.5 mm on 107 pushes. | RC3. |
| S17 | **ZED extrinsic re-calibration** (zedcal, multi-placement, `push_cams_real.yaml`) | 7581835 / 10a206f (11-16), bc992af, d8b2f2a (11-17), 470f4ee, 3e5db78 (11-18), f8850f7 (11-19), 7fce822 (11-23) | manual | ZED moved / turned: 4 deg (11-17), 24 cm off over the push area (11-18), 2.5 deg (11-19), 6.6 deg (11-23) | Re-installs the pose. | 1549 hold-out 2.1 mm (target 0.5-1). | Unstable camera mount, no online extrinsic check (RC4). |
| S18 | Rigid ChArUco board, cornerSubPix re-refinement (OpenCV 4.12 +0.5 px bias), auto board search fallback, widened view search | 75e902b, adb173b, c495f8c, 6a1db9a, 44e54ef | ON for calibration | 11-18 calibration | - | Cam-vs-cam held-out 0.37-0.53 mm. | Calibration quality (a real fix). |
| S19 | Tool length: `safe_tip()` = max of gated independent estimates + `--len-margin 0.01`; `gate_tipcal` (SAM cover >= 0.6, ray gap <= 3 mm, radius <= 8 mm, ...); hands-off second Enter | 4821241, ea1308c, 2aea2dc | ON (tool session) | tool_1357: hand in the images -> tip estimate 57 mm short -> near table contact (11-17 14:05) | - | tool_1357 rejected on 4-5 counts. | Calibration fragility (RC4); safety. |
| S20 | `tipcheck` ruler ground truth; placement in the CALIBRATED frame (was nominal FK, ~10 mm low) | 36127af (+ 11-17 14:50 fix) | ON (tool session) | tool_1423 | - | ZED within +-1 mm of the ruler; tool_1555 0.2 mm. | RC4. |
| S21 | Tool tip from the ZED axial method preferred over SAM / wrist depth | f586a32, f8850f7 | ON | wrist SAM +3 mm steady bias, depth +4..+12 mm | - | - | RC4. |
| S22 | Tool re-calibration per re-grip (tool_0924 / 0937 / 1037 / 1112 / 1142 / 1305 / 1543 / 1555) | - | manual | length varies 3-7 mm per grip (269.5 ... 276.4 mm) | - | tool_0924 let the tip touch the table. | Tool held by friction in a parallel gripper (RC4). Hardware fix (Ø10 rod + pockets) designed, not printed (11-20 15:00). |
| S23 | Table check: `--table-z-expect 0.004 +- 0.02`, `--table-tilt-max 1.0` | 10a206f (box era) | ON | pinpush_1612 push 4 refused: tilt 1.0003 deg | - | Normal ZED tilt is 0.84-1.23 deg -> 1.5 proposed, not changed. | RC4: the threshold sits at the ZED pose noise level. |
| S24 | Wrist camera re-subscribe (3x / 30 s); session requires wrist frames before motion | 6a1db9a, 3da4c98, 6085f6e | ON | Gemini stalls (DDS buffers suspected, then refuted) | - | - | Driver stall cause open (RC11). |
| S25 | ZED frames written atomically; pinsee retries an unreadable frame | a0f85bc | ON | pinpush_1722 crash | - | - | Infra (RC11). |
| S26 | Online perception error model (`--learn`) | 5629208 | recording ON, use OFF | - | See H40. | - | RC3. |
| S27 | Box-era tracker patches still in the code but unused by pins (object_tracker gates, freeze at separation, static_hold, contact-push, roi_fit, size-anchor, arrow, colour fit) | 11-13..11-17 | box only | c3push_11xx | - | - | RC3 for boxes (listed for completeness, not counted). |

## (3) C3+ model / solver

These live in `c3plus.py` (`C3Options`, `c3.*`), `lcs.py` (`PlannerParams`, `pp.*`) and the cost part of `controller.py`.

| ID | Patch / flag | Commit | Default / users | Trigger (run) | What it does | Evidence | Root cause compensated |
|---|---|---|---|---|---|---|---|
| M1 | Pin object from CAD (head box + shank box, `Part.support`, supports on the head only), `--mass 0.0226`, `--mu-ee 0.2` | 8831c62, dc3d8d8 | ON | new task | - | Isaac smoke without mass / mu: C3 hovered 2-16 mm off (1/8). | Model fidelity (a real fix). |
| M2 | `z_push 0.008` (box default 31 mm) | preset; ce23ac5 (pin_tune guard) | ON | LCS: pusher passed over the pin; pin_tune decl gen 0 moved 0 mm in all 176 episodes | - | - | Box defaults (bug class). |
| M3 | **Cost scale `w_Q 8000 / w_Q_pos 5000` (x100)** | preset (11-17 13:30) | ON (robot preset) | LCS: timid plans, pusher creeping ~4 mm/s | - | LCS: x100 6/6, x30 4/5, x300 1/3 (non-monotone). | Quadratic cost tuned for 0.2 m box errors (re-scaling, legitimate). But measured on the planner's own LCS, and it is what made the phantom pin velocity "worth" planning: the 11-23 propulsion test shows the unscaled cost plans +0.3 mm/s instead of +11 mm/s (RC1). |
| M4 | **ADMM 3 -> 8** (`--admm 8`) | 62e7592, b3b5c9b (warn) | robot since 1254, Isaac PDGc8* | pinpush_1214: plans move the pin 7.6 mm with no contact, 98 % phantom plans | More ADMM rounds. | Phantom plans 98 % -> 4 % offline; Isaac PDGc8 9/11 vs PDG 5/11 (pooled 17/22 vs 11/22). | RC1 (unconverged table complementarity). But 11-23 still finds phantom table friction at ADMM 8 (0.5 % of physical friction; plans 5.4 mm vs actual 0.1 mm). Converging fully gives "no push" (dead zone). |
| M5 | **Declutter cost** (`--declutter-cost`: position-only, spin penalty 0.005, tip-velocity q 3, N 12) | 0e89ab0 | ON (robot, PDGc8*) | fixed-mode test: a real push LOSES in C3's own cost (spin / quaternion terms, +9738) (11-18 18:30) | - | Works only with ADMM 8: PDGc 1/11 vs PDGc8 9/11. | Cost mismatch (legitimate) on top of RC1. |
| M6 | Phased declutter cost (`phased`), `cp.switch_frac` (object-relative switch 0.2) | eff31fe, 7375ab8 | OFF | the 39 mm pin sat inside the 5 cm switch | - | PDGcp8 8/11 vs PDGc8 9/11; PDGs 5/11 = base. | Cost; no gain. |
| M7 | `C3Plus.solve(warm=...)` ADMM warm start / push-seeded delta | 8ebefde, c680bc4 | OFF | "converged C3 does not commit" | - | Warm start LOCKS the contact mode (seeded contact share 1.0 in every round, also for a goal behind) -> rejected (11-21 14:30). | RC1 (local ADMM / dead zone). |
| M8 | `C3Options.face_slab` | (11-18) | OFF | 1214 | Limits tangential offset to the face extent. | Phantom plans 98 -> 96 %: no effect. | RC1. |
| M9 | Runner logs `viol` per solve, `--viol-warn 10` | b3b5c9b | ON (log / warn) | 1214 | - | - | RC1 diagnostics. |
| M10 | `cp.sample_parts=(0,)` head-only contact samples | bc936c0 | robot pin runs (set by the runner for pins) | pinpush_1134: 5 of 11 C3 phases on the shank moved the pin < 2 mm | - | Fake 1134: 2/2 reached. | The model treats the shank as contactable but unsupported; head-only pushes actually move the pin (RC6 / RC1). |
| M11 | Neighbours as obstacle discs for the SAMPLER only (`obs_r_min 0.004`, `cp.obstacle_clearance 0.004`, `pp.n_obstacle 0`) | a05683b, 3c5d5d1 | ON (robot pins) | pinpush_1114: repos touch-down landed on pin 3 (11 N) | - | Fake: sampler-only 3/3 vs LCS walls timeout. | C3+ does not model neighbours (RC7). |
| M12 | `cp.w_neighbour` ranking term | d1e60d9 | OFF (0) | 1425 push 2 | - | e2e 30k ties 21/31 vs 20/31; 100k worse. | RC7. |
| M13 | Multi-object C3+ (`--multi K`, `pp.ee_contacts="all"`, `mu_oo`, `c3.u_lam_oo`, `c3.lam_nonneg`, `lam_off_gap`) | 6a4f026, 328a1b6, bd453b6, ec8d061 | OFF; tried pinpush_1724, Isaac PDGffaMulti | user: neighbour awareness à la Push Anything | - | ADMM viol 22-27 vs 1.2 single; untouched neighbour moves 9-14 mm in the plan; DAIRLab pyc3 identical (11-19 21:30); robot 1724 1/4, tip path 469-1131 mm. | RC1 amplified (second light body). |
| M14 | Per-contact LCS scaling `c3.scale_vec` | 53a0250 | OFF | light-pin conditioning hypothesis | - | REFUTED: ADMM 16 plans ~0 mm for all scalings (11-21 12:30). | RC1 (model, not numerics). |
| M15 | `pp.quasi_dynamic` (Pang 2023; pusher impedance, u = displacement) | 5147405, b70010f | OFF; Isaac PDGqd | 11-21 root test | - | Offline honest plans, but closed loop: push_env qd8 58 % vs 56 % (tie), qd3 36 %; Isaac PDGqd 59/69 vs base 61/69, 6/11 vs 7/11 (loses). | RC1 attempt. |
| M16 | `pp.ee_friction` (arm residual friction at the pusher) | 5188016 | OFF | 11-20 force scale | - | Offline: plans 0 N (cheaper to sit still). | RC2 attempt. |
| M17 | Planner mass 1 kg / 0.18 kg (Push Anything nominal mass) | f14da7c, 2916a50, 8791aae, 2ae5f8f | OFF; Isaac PDGM1 / PDGffaM1 (nm1), robot pinpush_1647 | DAIRLab Push-T: mass drives the pusher path | - | push_env: 45 % vs 43 % (n 60, +-6); nm1 PDGM1 0/8 reached, 11.2 repos/push -> dropped. 1 kg + planned-force ff: 47 % vs 45 % (no gain). | RC1 attempt (mass changes the pusher path, not the physics). |
| M18 | `pp.ground_model="fixed_load"`, `oo_points=2` | d60d3be | OFF | planar multi-pin spec | - | Criterion 1 physics PASS, criterion 2 FAIL (phantom neighbour 11-35 mm from its own friction variables). | RC1 (multi-object). |
| M19 | **`pp.ground_model="limit_surface"`, `ls_v_nom`** | 5470731 | OFF | after M18 | Table friction out of the complementarity. | Single pin: converged C3+ now pushes (COULOMB +21-24 mm of 30); multi-pin plan states still phantom 10-30 mm. | RC1: the most principled fix so far. |
| M20 | `c3.u_lam_mode="F"` / `u_lam_kappa` | 5470731 | OFF | projected-active pair 16 mm away | - | Only kappa 100 at ADMM 32 honest (0.55 s, budget 0.35 s). | RC1. |
| M21 | `c3.x_from_rollout` + `relin` (plan X = exact re-linearised LCP rollout of U) | 1fff48c, 71d8c12 | OFF; agreed runner flag set | multi-pin phantom states | - | On 20 pinpush_1724 states: true pin +3.8-4.8 mm vs 0.0 in all 20 for the robot stack; neighbour 0.00 mm; 60 ms vs 120 ms. Criterion 4 (closed loop) not run. | RC1: honest states by construction. |
| M22 | `cp.eval_workers` (process pool), `cp.predict_clamp_dt` | 20d343d, 686a2bb | eval_workers 2-4 on robot / Isaac; predict_clamp_dt OFF | box era speed | - | Solve 240 -> 86 ms (1214 fake). | Throughput; pool caused serial fallback (ebd2f0c, b70010f) and BLAS oversubscription (df377ee). |
| M23 | `final_scaling 1000` on pusher pair (DAIRLab default) | port 11-09 | ON | 11-23 check | - | Does not reach table contacts (in DAIRLab either). | RC1 (not a fix). |
| M24 | `pp.pusher_half_width` (two-sphere pad) | 6179d19 | OFF (box era) | c3push | - | Worse on LCS. | - |

## (4) Executor / mode-switching heuristics (controller.py `cp.*`, plus runner start / approach logic)

| ID | Patch / flag | Commit | Default / users | Trigger (run) | What it does | Evidence | Root cause compensated |
|---|---|---|---|---|---|---|---|
| E1 | `progress_loops` 16 -> 48 (V6) -> 32 (11-18) -> 64 + `progress_drop 0.1` (11-20) -> 48 (cma1) -> 80 (PDGexec) | preset, 21b6d4f | robot: 48 (preset) / 64 (1549) / 48 (1619+); Isaac 64 / 80 | timid plans / repos thrash | Progress rule timer. | Fake prog32 21/24 vs V6 17/24; Isaac declutter 32 vs 48 flipped twice (48 "win" was noise); Isaac d1p64 2.7x pushes reached, repos halved. Cost switching NEVER fires (best/curr 0.79-0.97, 1619 and 1549): only this timer ends a useless C3 phase. | RC1: the plan believes it works, so only a timer can tell it is not. |
| E2 | `progress_metric distance\|task`, `progress_window_s` | 1adc3f2 et al.; pruned a181bda | REMOVED | "learn the switch" step 1 | - | Distance rule fires at the first possible moment in 8/8 pushes = a timer; the task signal is a cliff. | RC1. |
| E3 | Switch fractions `c3_to_repos_frac 0.9`, `repos_to_repos_frac_pos 0.9` (cma1); robot 1607 ran the `_pos` variant by mistake | 43758a9 (--ffa), runs | cma1 / executor stack | CMA-ES cma1 | Commitment. | cma1 held-out -7.3 [-14.6, +0.7] (n.s.); about half of the gain came from 3 mm clearances. | RC1 (switching tuned around a non-pushing plan). |
| E4 | Repositioning tuning: `repos_height 0.04`, `buffer_distance 0.015 / 0.010`, `sample_clearance 0.012 / 0.008 / 0.003`, `c3_min_clearance 0.003` | preset, runs, cma1 | robot | stalls; buffer 6 < clearance 12 rejected every sample | - | 1214 fake: buf10 / clr8 best timeout 8.9 mm; cma1 clearance 3 mm = lower bound. | RC1: a reposition = another attempt or kick (patch audit 11-20). |
| E5 | `ang_tol 0.2` (default 0.1), `pos_tol` | preset | robot | head-only sideways pushes rotate the pin | - | Fake ang_tol 0.5 2/2 (not adopted). | Goal pose vs task (RC1 / H16). |
| E6 | `--max-speed 0.10` (was 0.03) | preset | robot | fake 0/1: max-speed 0.03 was the blocker | - | V6 reached in 71.8 s. | Execution limit vs C3+ short fast moves. |
| E7 | **First contact / start pose by the runner:** start 4 cm from the target, 30 mm up, >= 15 mm from other pins | bc936c0 | ON (`--first-contact runner`) | 1134 push 2 swept over pin 1 | - | - | C3+ does not own the approach (RC6). |
| E8 | Head-face start `--start-head 0.025`, approach line clear by r + 2 mm | 92ce5fb | ON | pinpush_1106 push 2: 13 s at the shank end, no contact | - | Fake 1106 push 2: old timed out, head start reached (44.6 s). | RC6 (runner picks contact; the model is head-only by patch M10). |
| E9 | Fallback start behind the pin w.r.t. the push (was `--start-side base`) | eabad2f | ON | 8 of 12 fallbacks on the WRONG side (1257 push 6 pushed 9 mm the wrong way) | - | Fake: cos -0.94 -> +1.00. | Bug in RC6 patch E7. |
| E10 | `cp.start_repos` / `--first-contact c3plus`, `n_samples_first 12` | e0313e3 | OFF (default runner); executor stack ON | pinpush_1619: hover beside the pin for 7-10 s (fallback start) | C3+ sampler picks the first contact. | push_env 1619 starts: successful pushes 3.4x faster (13.2 -> 3.9 s), success 53 -> 56 % (noise). | RC6, moved into C3+ (a real improvement). |
| E11 | **`cp.exec_pin_motion`** planned-pin-motion executor (`exec_press 1 mm`, `exec_min_push 0.5 mm`, `exec_infeasible_n 3`) | 0b750d4 | OFF; executor stack, PDGexec | 1640_2: plans move the pin by phantom forces while the tip backs off | Tip set-point = contact anchor carried by the planned pin pose. | push_env 1619: 66 % vs 56 % (noise +-9); repos x3. 1658: 5/9 graspable, pushes 1.8-3.2 s. | RC1: executes the plan's (phantom) object motion kinematically instead of its tip path. |
| E12 | `exec_filter_candidates` (unpushable candidates scored unusable) | 2ecc908 | ON when E11 | 1658 push 2: 44 'infeasible side' + 32 progress switches, tip in front 93 % | - | Env: 44 % vs 42 % (no effect, env cannot model it). | RC1 (sampler rates phantom-force front positions good) on top of E11. |
| E13 | `exec_push_cone_deg 40`, `exec_switch_pushable` | 71d8c12 | ON when E11 | 1749: 44 infeasible-side switches; candidates tested 8-10 mm off the pin saw corner normals | Direction test; repos -> C3 only where pushable. | Env 1749 starts: repos/push 6.1 -> 2.0, stall 50 -> 17 %, success 41 -> 34 % (noise +-9). | Patch on E11 / E12 (RC1). |
| E14 | `exec_approach_speed 0.008`, `exec_max_speed 0.025` | 7af9142 | ON when E11 | 1658: impact launches 15-37 mm/s from a 5-8 mm set-point jump (ff 0 N) | Close the gap slowly, cap following. | push_env with restitution: peak pin 70-87 -> 24-41 mm/s. | Set-point jumps created by E11's anchor (RC5). |
| E15 | `cp.c3_z_measured` (repos -> C3 height check on the measured tip) | 2ecc908 | opt-in since e36e7b8; executor stack, PDGexec | 1658 push 9: switch at 18.4 mm measured (predicted ~0.17 s ahead) -> landed on the pin top, 9.5 N abort; 1607 push 3 same | - | - | Mode switch on the predicted state + executor descends diagonally (RC5). |
| E16 | `cp.c3_vertical_first 0.002` | 45e262a | opt-in (executor stack) | 1749 push 10: runner hold lifted the tip, C3 resumed at 17 mm -> down + sideways onto the pin (-7.2 N) | Vertical descent first in C3. | - | RC5. |
| E17 | `cp.repos_target_check` + debounce (`repos_check_margin 3 mm`, `repos_check_n 3`) | 45e262a, 52301d5 | opt-in (executor stack) | 1749 push 4 landing at -7.8 N; the first version thrashed in pinpush_1826 (23 target drops, 397/433 solves in repos, pin 1.1 mm) | Re-validate the repos target vs the current pin pose. | Replay 1826: 23 -> 0 drops. Process failure: it went to the robot without an env check. | Tracker jitter (RC3) plus pin moving during repos (RC5): a patch on a patch. |
| E18 | `cp.repos_vertical_descent` (short repos: over at height, then straight down) + zmin clamp fix | 52301d5, 0a17cf5 | opt-in (executor stack) | 1749 push 4 diagonal descent; 52301d5 bug kept the tip at 19 mm in pinpush_1837 (nothing pushed) | - | Env 1749: success 38 %, repos 2.4. | RC5; the clamp bug was introduced by the patch itself. |
| E19 | Descent guards made opt-in (night1 baseline != qd2 PDGffa) | e36e7b8 | the 4 guards (E15-E18) OFF by default | night1 tainted: PDGffa 18/29 vs qd2 26/29 | - | - | Guards changed the Isaac baseline silently (process). |
| E20 | Learned decision rule `cp.policy_c` / `policy_r` (10 + 6 features, init = hand rules) | 7e3cac3 | OFF (prepared, CMA chain) | user: replace hard-coded switching | - | Equivalence 4/4 episodes; not trained (night chain). | Learns around RC1 rather than fixing it. |
| E21 | **Runner set-point guards**: "never descend onto the box" (pin only above pin), descend-first guard (set-point height -> real tip height -> until 1.5 mm of push height -> only below pin top + 15 mm), 1241 "no deeper over the target pin / rise", rise only below the pin top, descent clearance r + 3.5 mm, pin keep-out (table + 14 mm within ee_r + 3 mm -> hold at +16 mm) | 10ec93e, bb88e8e, 8c84c1e, 9d6573d, b104328, cf9bab8, 3c5d5d1 | REMOVED for pins (`--sp-guards auto`=off, 81f82f5; code removed 25d10f0) | pinpush_1200 (10.6 N), 1304 (-8.7 N), 0950 push 1, 1241 push 6, 1425 push 3 (guard ratchet to 16 cm, then 11.7 N), 1114 (11 N) | Edit set-points to avoid landing on pins. | Each fixed one landing and caused the next (1016: guard held C3+ back 98-679 times per push; 1425: ratcheted the arm up). | RC5 (C3+ plans descend + translate at once; approach not modelled) plus RC3 (pin pose error near the tip). Now partly re-introduced as E15-E18 inside the controller. |
| E22 | `--flat-push auto` (tip held at z_push in C3 contact mode; planned vertical descent at the start) | 81f82f5 | ON for pins | bobbing / guard fights | - | Fake 1016: guard holds 119 -> 0, same motion. | RC5 (C3+ z motion in contact). |
| E23 | `--z-first 0.01`, `--plan-blend 0.12`, `--max-speed-z 0.05`, start at z_push + 0.01, `--max-rot-speed 0.6` | 4986391, 689b7f2, db98003, fd3c7f9 (box era) | ON | c3push_1221 diagonal descent onto the cube; jerky plan switches; 1140 table hit; joint-7 whip 3.9 rad/s | Set-point shaping. | - | Set-point discontinuities between consecutive plans / modes (RC5). |
| E24 | Fixed hand yaw for the round tool; hand yaw by cost | 9d6573d, 4ae7adc | ON | 0950 push 4 reflex | - | - | RC9. |
| E25 | Conv-gate (`--conv-gate`: hold on unconverged plans), `--away-stop` | 9d3e889 | OFF (lost) | pinpush_1359 push 7 rogue (viol 15-177) | - | Isaac PDGsafe 52/61, 6/10 vs base 61/69, 7/11; reached 31 % vs 49 %. | RC1. |
| E26 | Switch-decision logging (`sw` in log.jsonl), `ee_gap` / `ffa_k` logging | 8040893, 34be385 | ON | data for learned rules | - | Enabled the 11-23 analyses. | (Diagnostics.) |
| E27 | `--declutter-select centroid` in the runner (unused by the session) | d774421 | score | - | - | - | See H6. |

## (5) Force / LLC layer

| ID | Patch / flag | Commit | Default / users | Trigger (run) | What it does | Evidence | Root cause compensated |
|---|---|---|---|---|---|---|---|
| F1 | LLC = matteo f8d5fe2 hold behaviour (v4_matteo), half-D gains (`push_gains_Dhalf.yaml`, K 2500), posture spring 20 | 3e56eb4, a15d00c, 2c2efba, 81e4b36 | ON (robot) | hold ringing (5.9 mrad), 37 Hz moving buzz (box era) | - | Ring 0.03 vs 5.9 mrad. | Controller extras caused ringing (a real fix). |
| F2 | `--ff-force` (planned contact force -> MpcCommand.wrench) | acfbbd1 | OFF | the runner never filled the wrench | - | C3+ plans 0.02 N median: useless alone (11-20 15:00). | RC2 / RC1 (planned forces are tiny / phantom). |
| F3 | `--c3-integral` (Cartesian integral in C3 at push height) | e963978 -> removed db498d3 | REMOVED | arm residual stiction | - | 1359: contact force 3.2 vs 2.3 N, stick-slip breakaways into neighbours, rogue push -> LOSS. | RC2. |
| F4 | **ForceAdapt** `--ff-adapt on` (k rises at `up` N/s while in contact and no progress; falls on > v_hi; kmax = `--ff-max`) | 9d3e889 | OFF by flag; ON in every robot run since 1549, Isaac PDGffa / PDGexec | "tip at the pin, pin not moving": static 57 % of contact time; plans 0.02 N vs FR3 breakaway 0.74-0.9 N | Adds force from the observed pin motion. | Isaac ffa1: 62/69, 9/11 vs 61/69, 7/11; reached 80 vs 49 %, sim time -44 %. qd2: 64/69, 9/11, 84 % reached. Robot 1549 8/8, static 54 % vs 64-71 %. push_env shows no gain (stall bias). | RC2 (position plan cannot specify a sub-mm press) over RC1 (plan parks the tip at the believed outline). The best-evidenced patch in the stack. |
| F5 | `--ff-max` 3 -> 5 N | 57cf12b | 5 N | 3 N clip bound 18 % of active time (Isaac), 1549 push 3 | - | Isaac 5 N vs 3 N: 64 vs 62/69, 9/11 both, more pushes and sim time (no clear gain). 1619: 7.5 / 4.0 / 2.0 s at the 5 N ceiling with the pin static (jam). | RC2. |
| F6 | `--ffa KEY=VAL` (cma1: `up 2.5`, `v_hi 0.025`) | 43758a9 | cma1 / executor stacks | CMA-ES | - | Consistent in all cma1 winners (up 1.9-3.0, v_hi 23-30). | RC2 tuning. |
| F7 | ForceAdapt `gap 0.0015` + `normal_dir 1` | e0313e3 | executor stack, PDGexec | 1619: the 6 mm gate counted phantom contact in 66-94 % of solves and ramped to 5 N across 4-6 mm gaps along flipping force directions | Ramp only on believed contact, along the contact normal. | push_env neutral (does not model it); 1658 hover gone. | Patch on F4 caused by RC1 (phantom contact forces / directions). |
| F8 | Force abort `--max-force 8` (preset; box default 15 N / 50 ms) | d39a6a8, preset | ON | - | Safety. | Aborts: 1200 10.6 N, 1304 8.7, 1241 8.4, 1425 11.7, 1216 11.8, 1607 8.2, 1640_2 9.1, 1658 9.5 N. | Safety; the 8 aborts are mostly RC5 landings, plus RC3. |
| F9 | Leash 6 mm, `--max-lag`, table guard (`--table-guard 0.004` pins), `--z-floor 0.006` | d39a6a8, preset | ON | box era (18 N clamp ate the damping) | - | - | Safety. |
| F10 | Approach speed caps in the executor | 7af9142 | see E14 | - | - | - | RC5. |
| F11 | Analysis: LLC not too soft (along-push error -0.09 mm median); position LLC would not fix the stall | 8db2427 | (analysis) | 11-21 / 11-23 | - | Stall = the plan parks at the outline. | Refutes "LLC" as the root; confirms RC1 / RC2. |
| F12 | Residual LLC sideways error 1.0-1.8 mm, +-1.5 mm replan-rate jitter (5.8 Hz) | - | OPEN | 11-23 | - | - | Replan-rate set-point jitter (RC5), not patched. |

## (6) Safety / infra

| ID | Patch / flag | Commit | Default / users | Trigger (run) | What it does | Root cause / note |
|---|---|---|---|---|---|---|
| I1 | Joint-limit watchdog `--joint-margin 0.12` (direction-aware) | 4ae7adc | ON | 0950 j7 reflex; 1232 joint-4 abort | RC9 safety. |
| I2 | Tool session: retreat_home (lift 8 cm then home), abort lifts first, Ctrl-C = lift + home, abort-recursion fix | caaedb0, 353411c, 616789e, 2aea2dc | ON | tool_1357 near contact; Ctrl-C ignored | Safety. |
| I3 | Every tool-session chain checked before moving (joint margin >= 0.25, TCP / fingers / cameras >= 15 cm, tip >= 4 cm) | d39e2bb | ON | - | Safety. |
| I4 | Runner refuses on the wrong Desk EE profile; gripper-width check (disabled for pins: -1) | 564960e, d39a6a8 | ON | box era | Safety. |
| I5 | ZED table check (z, tilt <= 1.0 deg) | 10a206f | ON | 1612 push 4 refused at 1.0003 deg | RC4 (threshold at noise level, see S23). |
| I6 | Atomic, numpy-safe `tool_tip.yaml` writes (`dump_yaml`) | a79d016 | ON | tool_1555 tipcheck crash emptied the yaml | Infra bug. |
| I7 | Atomic ZED frames | a0f85bc | ON | pinpush_1722 | Infra bug. |
| I8 | Never reuse a run dir (suffix _2, _3) | f2d8dba | ON | pinpush_1627 picked 11-17 ZED frames | Infra bug. |
| I9 | `PU_RC=${PIPESTATUS[0]}` read first | 506e198 | ON | pinpush_1310: planned on an untrusted list | Infra bug (own). |
| I10 | /joint_states wait 20 s + one retry (`JS_RETRY`) | a007076 | ON | pinpush_1313 / 1321 | DDS discovery (RC11). |
| I11 | Kill the solver's process tree; no-wait pool shutdown | 8c84c1e, 56b78da, e477f0e | ON | runner hang (1254), Isaac 49 min hang | Pool infra (side effect of M22). |
| I12 | BLAS / OpenMP threads = 1 for all batch children | df377ee | ON (Isaac batch) | night1 load 39-42 on 32 cores, RTF 0.37 | Pool infra (M22). |
| I13 | CPU pinning: franka stack on CPUs 28-31 | c9cdd9b | ON | c3push_1259 communication reflex | Robot RT on a non-RT kernel (RC11). |
| I14 | Process rules: no robot during Isaac / heavy jobs; every controller change gets a closed-loop env check on logged starts before a robot command | memory, 11-23 19:20 | rule | 1826 / 1837 shipped without env check; 12:32 sweep overlapped a robot run | Process (RC10). |
| I15 | Rule freeze (no new rules without a robot-level win; losers deleted; one change per robot run) | 11-20 14:30 | rule | 164 commits / 103 runner flags / 62 ControllerParams with no real improvement | Process. |
| I16 | Replay / video / dashboard tooling | f4c3161, d117157, c4a7ab1 | ON | - | Diagnostics. |
| I17 | push_env patches (validation infra): LCS pin plant + tip height state (`plant="lcs"`), fitted tracker model + jumps, restitution (impact launch), landing stop, clutter_aware / stop_rules, solve latency | 7c6257d, 4259293, eb97033, 089e9c3 | push_env | env reached 0-6 % vs Isaac 56-84 %; stall-off bias 14 points | RC10: the env still cannot show stalls / landings / front loops. |
| I18 | e2e sim patches: pin-pin push-out, QSPin, `--executor ideal\|line\|c3`, E2E_REAL hook | 3d4954a, ddbccac | e2e | - | RC10: perfect tracker, kinematic pin. |
| I19 | DDS `rmem_max` 64 MB (not persistent) | manual 11-18 | manual | Gemini stalls | Corrected: NOT the cause; the stall cause is open. |

---

## Root-cause clusters

Count = patches (incl. removed / opt-in / tested) whose main purpose is to compensate for that root. Some patches appear in two clusters; the primary cluster is listed first.

### RC1. C3+ plans are not physical for a 22.6 g pin (phantom table friction / dead zone): ~38 patches

Mechanism (PROGRESS 11-18 15:40, 11-21 12:30, 11-23 entries):
- With the dynamic LCS, the unconverged ADMM leaves the table friction edges balanced: 0.5 % of physical kinetic friction (median, 120 plans).
- So the plan's pin slides on a ~0.003 N nudge (planned 5.4 mm per 0.9 s, actual 0.1 mm; 97 % of plans show > 2 mm planned vs < 1 mm actual).
- Converged, the dead zone (stuck below mu m g = 0.10 N, runaway above) gives "no push".
- The plan's pusher force is ~0 x mu m g in every variant. C3+ therefore believes its plan works: cost switching never fires (best/curr 0.79-0.97).

Patches that stack on it:
- **Solver / cost (12):** M3 cost x100, M4 ADMM 8, M5 declutter cost, M6 phased / switch_frac, M7 warm start, M8 face_slab, M9 viol warn, M13 multi, M14 scale_vec, M15 quasi_dynamic, M17 nominal mass, M23 final x1000 check.
- **Executor timers / rules (11):** E1 progress_loops (5 values over 6 days), E2 progress metrics, E3 switch fractions, E4 repos height / buffer / clearance tuning, E5 ang_tol, E11 exec_pin_motion, E12 candidate filter, E13 push cone + pushable switch, E20 learned policy, E25 conv-gate / away-stop, F7 ForceAdapt gate / normal.
- **Task layer (6):** H16 graspable stop (C3+ overshoots / spins), H17 / H18 / H19 / H20 stop fix-ups, H33 caps / timeouts, H37 cost stop.
- **Real attempts at the root (5):** M15 quasi_dynamic (loses / ties), M18 fixed_load (fails criterion 2), M19 limit_surface (single pin fixed, offline), M20 u_lam F, M21 x_from_rollout (criteria 2-3 met offline, closed loop not run).
- **Stacking:** E11 -> E12 -> E13 -> E14 (and F7) form a 4-deep chain. Each fixes the side effect of executing phantom plans more literally. H16 -> H17 -> H18 -> H19 -> H20 is a 5-deep chain of stop-rule fixes. The CMA-ES runs (pin_tune, cma1) tuned E1 / E3 / E4 around this root.

### RC2. No force channel: a position plan cannot specify a sub-mm press: 6 patches

Mechanism:
- The force that moves the pin (0.1 N + arm residual ~0.8 N) is 0.04-0.4 mm of spring at K 2500.
- That is below the perception / tool accuracy (tracker 0.7-0.9 mm, tool 3-7 mm).

Patches:
- F2 ff-force, F3 c3-integral (removed), **F4 ForceAdapt**, F5 ff-max 5, F6 cma1 ffa values, M16 ee_friction.

Strongly coupled to RC1: the plan parks the tip at the believed outline because it believes the pin already moves. ForceAdapt is the only patch with a repeated Isaac win (2 A/Bs) and a safe robot record.

### RC3. Tracking error near / in contact (tool occlusion, swaps, head flips, jitter 0.9 mm/axis + 0.25 jumps/s within 30 mm of the tip): ~24 patches

Patches:
- **Guards / stops:** H34 neighbour guard, H35 GUARD_CLOSE, H31 CLOSE_START (partly).
- **Rescan logic:** H22 uncertainty rescans, H23 robust final check, H39 PIN_VERIFY, H40 / S26 learned sigma.
- **Margins:** H2 margin 12 mm, H8 near-miss, H16 stop buffer.
- **Tracker:** S4 fusion outlier drop, S5 split rules, S6 coverage, S8 lock radius + max-pin-offset, S9 head-direction relocation, S10 yaw-gate removal, S11 look pose, S12 hand yaw (wrist view), S14 sigma table; S15 / S16 tested, not built.
- **Executor:** E17 repos_target_check debounce.
- **Partly:** E21 guards.

Stacking:
- S8 -> S9 -> S10: each relocation gate fixes the previous one's failure.
- H34 -> H35 / H31 (guard trips at once for close starts) -> E17 (thrash on jitter) -> debounce.

The tracker has no self-confidence signal: both cameras agree while both are wrong (11-20 evening).

### RC4. Calibration drift (ZED mount, tool re-grip, frames): ~10 patches + recurring manual work

Patches:
- S17 ZED re-installed 7 times in 8 days (11-16, 11-17 x2, 11-18 x2, 11-19, 11-23; up to 6.6 deg / 24 cm over the table);
- S18 board / corner fixes;
- S19 safe_tip + gates + hands-off Enter;
- S20 tipcheck / calibrated frame;
- S21 ZED tip preferred;
- S22 tool re-calibration per grip (3-7 mm);
- S23 / I5 table tilt threshold at the noise level;
- the open 1.8-2.1 mm plan-start vs measured-tip offset.

There is no online check that the ZED pose is still valid, apart from the tilt and table-z refusal.

### RC5. Set-point discontinuities / approach not modelled (mode switches on predicted state, plan-to-plan jumps, diagonal descents): ~14 patches

Patches:
- E14 approach / max speed, E15 c3_z_measured, E16 c3_vertical_first, E17 repos target check, E18 repos_vertical_descent (+ its zmin clamp bug), E19 opt-in switch, E21 the 6-version runner set-point guard family (removed), E22 flat push, E23 z-first / plan-blend / vertical limit / rot-speed;
- F8 is where they end (8 of the force aborts are landings on a pin top / edge);
- F12 replan-rate jitter is open.

Stacking:
- The runner guard family was removed on 11-20 for causing as many problems as it fixed (1016 hold counts, 1425 ratchet).
- On 11-23 four new descent guards were added inside the controller; those changed the Isaac baseline (night1 tainted) and are now opt-in.

### RC6. Contact selection and start pose live outside C3+ (head-only contact is a sampler restriction): 7 patches

Patches:
- M10 sample_parts head-only, H11 head-only access check (mirrors M10), E7 close high start, E8 head-face start, E9 fallback-side bug, E10 start_repos (moves it into C3+), S11 look pose (partly).

The root is that the model allows shank contacts that do not move the pin, and the runner rather than the planner owns the approach.

### RC7. C3+ is blind to neighbours (single-object LCS; multi-object unconverged): ~11 patches

Patches:
- M11 sampler obstacle discs, M12 w_neighbour (off), M13 multi (fails), H5 w_sep, H36 retarget (removed), H34 neighbour guard (also RC3), H31 / H35, H15 neighbour-stop semantics, H30 avoid list, H6 outside-in order.

The user's 11-19 design decision (the high-level planner owns neighbour distance) makes this partly intentional. But no layer predicts pin-pin contact during a push: C3+ steered the tip 3-7 mm into neighbours in 1244 / 1106 (open).

### RC8. The high-level planner has no execution-risk model (it assumes every push lands exactly): ~16 patches

Patches:
- H3 swept path, H4 skip failed, H6 select modes, H9 re-check / replan, H13 loosen, H19 / H20 blocker rules, H21 plan-aware stop (lost), H25 inner cost, H28 robustness options (lost), H29 merge, H30 avoid list, H32 look-ahead, H33 caps, H37 cost stop / repair, plus the user's outside-in question (11-23 20:10: "the model has no execution difficulty", push-risk fit proposed, not built).

Evidence that this is real:
- The ideal executor gets 8/8 where C3+ gets 2/8 on the same plan (11-20 00:00).
- Inner pins fail more on the robot (1749 push 4, 1630, 1742 push 1).

### RC9. Arm kinematics not in the planner: 5 patches

H26 reach map, H27 x_min (lost), S12 / E24 hand yaw, I1 joint watchdog, E23 rot-speed limit.

### RC10. Validation environments cannot show the real failure modes: process rules + ~6 sim patches

Evidence:
- The e2e tracker never swaps: the neighbour-guard-off "win" was refuted by 1244.
- push_env stall-off bias is 14 points; it does not model landings or front loops (E12 / E13 / E14 env-neutral).
- The fake robot's ellipsoidal limit surface is too forgiving.
- Isaac is non-deterministic (6/11 scene flips).

Patches: I14, I15, I17, I18, H21 / H27 (lost only because the sim cannot show the benefit).

### RC11. Infra fragility: ~10 patches

I6-I13, S24, S25, I19. Each was triggered by a single incident; none hides a control problem.

### Counts (primary cluster)

| cluster | patches | still active by default on the robot | removed / lost / opt-in-only |
|---|---|---|---|
| RC1 phantom plan / dead zone | ~38 | ~16 (ADMM 8, cost x100, declutter cost, progress / switch / repos values, graspable-stop family, caps; plus the executor chain in the executor stack) | ~22 |
| RC3 tracking near contact | ~24 | ~18 | ~6 |
| RC8 no execution-risk planner | ~16 | ~9 | ~7 |
| RC5 set-point / approach | ~14 | ~6 (flat push, z-first, blend, vertical limit, rot limit; executor caps in the executor stack) | ~8 (runner guards removed; 4 descent guards opt-in) |
| RC7 neighbour-blind C3+ | ~11 | ~5 | ~6 |
| RC4 calibration drift | ~10 | ~10 | 0 |
| RC11 infra | ~10 | ~10 | 0 |
| RC6 contact / start outside C3+ | 7 | 5 (6 in the executor stack) | 1 |
| RC2 no force channel | 6 | 3 (ForceAdapt, ff-max 5, ffa values) | 3 |
| RC9 kinematics | 5 | 4 | 1 |
| RC10 validation gap | ~6 + rules | - | - |

Reading:
- RC1 + RC2 together are ~44 patches. They are one physical story: the planner neither predicts nor commands the press that moves a light pin.
- RC3 + RC5 (~38) are the second story: where the tip actually is relative to a pin it can hardly see.
- RC5's descent guards exist partly because E11 executes phantom plans literally, and RC3's E17 because the executor needs a stable target.

---

## Refuted / retracted ideas

| Idea | When | Verdict / mechanism |
|---|---|---|
| "Mass magnifies phantom forces; Push Anything works because its objects are 10-100x heavier; multi-object failure = light-pin dead zone" | told 11-19..11-23, RETRACTED 11-23 | A 1 kg object gets the same 1-2 % table friction. Mass only changes the planned pusher PATH (1 kg: +34-105 mm/s forward; pin: -8..-22, backing off). |
| Nominal planner mass 1 kg as a fix | 11-23 | push_env 45 vs 43 % (n 60, +-6), more timeouts (35 -> 50 %); Isaac nm1 PDGM1 0/8 reached -> dropped. |
| Push Anything recipe (1 kg + planned-force feed-forward) | 11-23 | push_env 47 % vs 45 % (identical at 3 N and 5 N: the plan's force is tiny). |
| Per-contact LCS scaling (`scale_vec`) | 11-21 12:30 | Refuted: model problem (step-like force -> motion), not numerics. |
| Quasi-dynamic planner model as the root fix | 11-21 | Honest offline, but closed loop ties (push_env qd8 58 vs 56 %) or loses (Isaac 59/69 vs 61/69; qd3 36 %). The offline "true rollout" fed forces while the runner executes positions. |
| ADMM warm start / push-seeded mode | 11-18, 11-21 14:30 | Warm start locks the contact mode (contact share 1.0 for goals ahead, behind, sideways); cold start stays (= DAIRLab). |
| Port bug in our C3+ | 11-19 21:30 | DAIRLab pyc3 gives identical plans (single +5.3 mm; two-pin neighbour 9.5 mm both). |
| DAIRLab multi-object params fix convergence | 11-19 20:40 | Violation 17-37, phantom neighbour 7-15 mm. |
| Final-QP x1000 suppresses table forces | 11-23 | Only reaches pusher-pair lam 0-3, in DAIRLab and ours. |
| face_slab | 11-18 | 98 -> 96 % phantom plans. |
| fixed_load ground model removes phantom motion | 11-23 18:05 | Removes normal variables only; the phantom force lives in the friction complementarity. |
| "Arm friction holds the tip back" (ff-off stalls) | corrected 11-21 16:00 | The tip tracks its set-point along the push (-0.07 mm); the plan commands rest at the outline. |
| LLC too soft / position LLC would fix the stall | 11-21, 11-23 | Along-push error median -0.09 mm (slightly ahead); stall is the plan. The earlier 1.7-2.2 mm "static offset" was frame / tool correction. |
| `--c3-integral` | 11-20 | Robot loss (stick-slip breakaways, rogue push); flag removed. |
| `--ff-force` alone | 11-20 | Plans 0.02 N; changes nothing. |
| ff ceiling 5 N clearly better than 3 N | 11-21 | Not shown (64 vs 62/69, more pushes, more sim time). |
| `--conv-gate` / `--away-stop` | 11-20 20:30 | Isaac PDGsafe loses (6/10 vs 7/11; reached 31 vs 49 %). |
| Plan-aware graspable stop | 11-20 12:45 | e2e 119 vs 125/125; removed. |
| Planner robustness options (NO_VACATED, TOOL_CLEAR, w_sep 0.3, W_INWARD, outin) | 11-20 | All lose or tie; pruned (a181bda). |
| Fixed push-target x_min | 11-20 | 134 vs 143/143; dropped for the reach map. |
| Re-target during push | 11-19 23:00 | Tie 47/91; removed. |
| Neighbour ranking term w_neighbour | 11-19 22:30 | 30k ties, 100k worse; default 0. |
| hybrid + separation selection | 11-17 21:30 | Fails new held-out clusters (5/6 vs 6/6). |
| Cost-based stop + plan repair | 11-20 16:30 | Not landed (240/250 vs 236/250; v1 96/125). |
| Neighbour guard OFF | 11-20 13:15 | Wrong: pinpush_1244 swap swept a pin through the pile; guard back on. |
| Tracker confidence / camera disagreement as a stop | 11-20 evening | Does not predict error; contact does. |
| Sigma-based neighbour guard | 11-20 evening | Same trips as fixed 1.5 mm. |
| Learned sigma model reduces rescans | 11-21 | Constants were already right (2.15 vs 2.2 mm). |
| Stop buffer > 2 mm (sim) | 11-20 | No sim difference; robot-only question. |
| progress_loops 48 "win" in Isaac | 11-18 03:15 | Noise (3 runs: 32 better 17/21 vs 15/21). |
| progress_loops 32 = "2.3 s at 14 Hz" | 11-20 10:30 | Wrong: robot runs at 4-6 Hz, 32 loops = 5-7 s. |
| admm-3 CMA tuning carries to admm 8 | 11-18 16:40 | No (cma_mean reached 54 -> 16/96). |
| pin_tune decl retune | 11-19 11:15 | Killed: +4/48 vs +14 from the cost change; the cheap sim cannot rank PDGc8 vs PDG. |
| Phased declutter cost | 11-19 01:55 | No better than position cost. |
| Learn-the-switch (stay / switch classifier) | 11-20 11:30 | Parked: switching is not where robot pushes are lost (repos 5-14 % of push time in 1016). |
| Multi-object C3+ on the robot | 11-23 18:00 | pinpush_1724 1/4 vs single-object 7/12 (1549) / 5/9 (1658). |
| ee_friction in the LCS | 11-20 | Plans 0 N (cheaper to sit still). |
| DDS socket buffers caused the Gemini stalls | 11-18 10:30 | Corrected: stalls persist at 64 MB. |
| Fingertip pad pusher model | 11-17 13:20 | Worse on LCS (box era). |
| Wrist depth for tool tip / pins | 11-17 13:40 | Too noisy at 0.3 m; colour instead. |
| Sim fit of real pin pushes | 11-17 21:00 | Not identifiable: +-3 mm pusher-pin geometry error swamps contact parameters. |

---

## Open known issues (not patched, or patched only by an untested / opt-in change)

1. **Phantom plans on the robot stack.** In all 20 logged 1724 states the robot stack's true pin progress is 0.0 mm while plans claim +7.8. The limit-surface + rollout fix (M19 + M21) exists offline only: criterion 4 (closed loop, Isaac, robot) has not run. The multi-pin ADMM violation is still 9-48.
2. **night1 Isaac batch tainted** (descent guards default-on + BLAS oversubscription). PDGexec vs PDGffa has no clean comparison yet; night2 is not started.
3. **Repos target check (E17).** The debounced version is not robot-tested. 1826 was stopped "very bad".
4. **1749: why does a candidate that scored pushable fail the pushability test after landing?** 44 infeasible-side switches. The push cone (E13) is env-checked only (success -7 points, noise +-9).
5. **Jammed pin re-picked.** The planner has no memory: 1630 pushed one pin 3x. DECLUTTER_AVOID exists but is opt-in.
6. **A push held at the ff cap with no progress runs ~30 s to the timeout** (1630, 1607 push 2, 1619 at the 5 N ceiling with the pin static). There is no jam detector.
7. **Pushes start with the pin touching a neighbour**, so the guard trips at once (1549: 5 of 14). CLOSE_START / GUARD_CLOSE are opt-in with no A/B.
8. **Plan start vs measured tip offset of 1.8-2.1 mm** (frame / tool correction), plus the tip circle overlapping the tracked outline by 2-4 mm. The contact geometry may be off by the hover size.
9. **Tracker near the tip:** 0.9 mm / axis jitter, 2.8 deg yaw, 0.25 jumps > 3 mm per s. There is no confidence signal, and the pin_update sigmas are under-set (clean 2.2 vs measured 3.5 mm; contact 6 vs 8.3 mm).
10. **Tracker drift during the approach** (1257 push 8: +20 mm before contact). Open since 11-20.
11. **C3+ tip overlaps neighbours by 3-7 mm** during C3 (1244, 1106). Open since 11-20.
12. **ZED mount instability:** 7 re-installs in 8 days. 1549 hold-out 2.1 mm (target 0.5-1). There is no online extrinsic check, and the table-tilt default (1.0 deg) sits at the noise level; 1.5 is proposed but not changed.
13. **Tool length varies 3-7 mm per re-grip.** The Ø10 rod / pocket tool is designed but not printed. Pusher-pin friction mu_ee 0.2 has never been measured.
14. **Push order** (outside-in vs score) is unresolved on the robot. A push-risk / difficulty model fitted from robot logs is proposed (RC8), not built.
15. **LLC sideways error of 1.0-1.8 mm** and +-1.5 mm jitter at the 5.8 Hz replan rate. This matters for contact location on a 10 mm pin.
16. **push_env cannot judge executor fixes** (landings, front loops, stalls biased 14 points). Robot replay calibration (robot_replay_calib.py) is prepared, not run. The learned policy (E20) is untrained.
17. **Gemini stall cause** unknown (workaround: re-subscribe).
18. **Process:** 45e262a and 52301d5 reached the robot without a closed-loop check, and the 52301d5 clamp bug produced a zero-push run (1837). The rule now exists (I14) but nothing enforces it.
