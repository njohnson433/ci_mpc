# Next hardware session: checklist (prepared 2026-12-10, nothing deployed)

Scope: (A) measure the tip-to-tracking offset and fix whatever it turns out to be; (B) first robot runs in the S1 / H1
stop-and-go mode with the sim's rules. Owner of the prep: H1 session. Everything below is opt-in; defaults unchanged.

## 0. Before anything touches the robot
- [ ] No Isaac / heavy local job running (`uptime`, `nvidia-smi`, `ps` for isaac / push_c3plus / pin_sweep); Euler only.
- [ ] No other robot / ros2_control session (`ps -eo pid,cmd | grep -E "ros2_control|controller_manager|franka"`).
      Known leftover: a `move_to_start` spawner from pinpush_1647_2 (PID 2057471 on 12-10, waiting for a controller
      manager that is gone) - ask the user before killing it.
- [ ] `~/.ci_mpc_robot.lock` is written by the session (local sims refuse to start while it exists).
- [ ] Wrist Gemini colour stream OFF (it killed the 1 kHz link on 11-16); check cameras first on any link loss.
- [ ] Code: perception-3b at or after fb09a50; `python3 -m pytest ci_mpc_planner/test -q` green on the workstation.

## A. Tip-to-tracking offset (measure first, fix only what the measurement shows)
Status of the "~8 mm": the 12-02 onset gaps (+6..+7 mm, per-run fits up to +8 / +10 mm) were later found to be
contaminated by tracker jitter near the tool (PROGRESS 2026-12-03: on clean contacts the tip-to-outline offset was
1.5-3 mm, and fitted session offsets did NOT help on clean pushes). So the size is open; it decides 8 vs 12 mm standoff.
1. [ ] Tool calibration, fresh (`mpc_free_space_session.sh tool`: grip -> tipcal (`tool_tip_calib.py --live`) ->
       zedtip (`tool_tip_zed.py --pairs`)). Record tip_flange, radius, camera spread; compare with tool_1040.
2. [ ] ZED extrinsic check: 2-3 ChArUco placements (zedcal, as 2026-12-01) -> hold-out ZED-vs-wrist in-plane bias.
       Refit only if > 1 mm (RECALIBRATE whenever the ZED was touched).
3. [ ] Controlled contact set on ONE isolated pin (nothing within 6 cm): 8 slow single pushes, 4 directions x 2 hand
       yaws, line executor (clean, straight contacts):
       `mpc_free_space_session.sh pinpush --tool <new tool_tip.yaml> --pin-hint auto --goal-rel <+-0.03,0 | 0,+-0.03>,0
        --executor line --line-v 0.01 --gated-tracker on --log-yaw-inputs` (one run per push; rescan between pushes).
4. [ ] Offline, same evening: `scripts/real/contact_bias.py <the 8 run dirs> --out tipoff.json` -> offset b in the
       WORLD frame (camera / ZED bias) and in the FLANGE frame (tool calibration, rotates with the hand yaw), with event
       counts; `scripts/real/wrist_gap.py <runs>` -> wrist-detected vs ZED-tracked gap at the same events.
5. [ ] Decide (write the numbers into PROGRESS):
       - |b| <= 2 mm in both frames: no fix; the 8 mm standoff can be reconsidered (touch-down clearance 4.8 mm).
       - b_world consistent across directions, wrist agrees with the tip: ZED extrinsic -> refit (zedcal), repeat 3-4
         on 4 pushes.
       - b_flange consistent across hand yaws: tool calibration -> redo 1 (tipcal + zedtip), repeat 3-4.
       - neither consistent: tracker noise, not an offset -> no calibration change; note it.

## B. Robot stop-and-go with the H1 rules (push_c3plus_real.py --stop-and-go)
What it does (fb09a50): SETTLE (hold the last set-point, zero velocity, integral and feed-forward off) until the tip
< 2 mm/s and the tracked pin < 1 mm/s, at most 0.5 s -> PLAN from that settled state (no latency compensation; the
progress window counts executed pushing, 5.1 s) -> EXECUTE 4 knot intervals (0.3 s) from the moment the plan arrives ->
SETTLE ... Goal = 5 mm AND 0.1 rad (pin: no symmetry), 90 s. Graspable stop, neighbour guard and away stop are off
(asserted), as in the sim. Logs: `sg_cycles.jsonl` (settle time, cap hit, speeds, executed-push clock), summary.json
`stop_and_go` (cycles, settle / exec / solve seconds per goal) and `hand_yaw_inputs` (joint state q, inputs and every
candidate cost at each hand-yaw choice).
Fake-robot dry run (`scripts/real/sg_fake_check.py`): code path verified (reached, no abort, HPIPM solves ~13 ms,
settle -> plan -> 4 knots cycles). NOT verified on the fake: the settle wait itself (the fake publishes zero joint
velocities and the external track has no velocity, so every settle ended at once) - first thing to watch on the robot.
1. [ ] Args on top of the 12-03 robot configuration (pinpush_1706 planner sets, `--first-contact runner --hand-yaw cost`):
       `--stop-and-go --sg-k 4 --sg-settle 0.001,0.002,0.5 --set cp.use_predicted_x0=False --set cp.progress_window_s=5.1
        --set cp.ang_tol=0.1 --timeout 90 --no-stop-graspable --neighbour-guard 0 --room-stop off
        --start-head 0.012 --set c3.qp_solver=hpipm --set c3.final_zero_tol=0.0 --set cp.switch_on_infeasible=True
        --fix-ee-velocity --log-yaw-inputs`
       (standoff 12 mm unless part A cleared 8 mm. Retries 12 / 9.6 / 7.2 mm: the runner's retry ladder now scales
       with --start-head like the sim's (1 / 0.8 / 0.6 x); before, 12 mm had NO retries (fixed list 25 / 20 / 15,
       entries above start-head skipped). 25 mm behaviour unchanged.)
2. [ ] Goal selection as in the sim (PlanPushGoalSetter = plan_push, score, margin 12 mm, reach map): `PIN_PLAN=0` (no
       pin_plan sequence planning) and `--w-sep 0 --near-miss 0` (robot defaults 1.0 / 1.5 mm differ from the sim).
3. [ ] First: ONE isolated pin, 2 goals 3 cm away, hands near the stop button. Watch: settle times (sg_cycles.jsonl:
       cap hits mean the tracker velocity never drops below 1 mm/s -> raise v_obj, do not touch the planner), no
       creep during the solve (the robot holds; solves ~0.1-0.4 s), knot execution smooth (no jump at plan start).
4. [ ] Then the 3-pin and 5-pin piles of the S1 pin scenes (scripts/h1/scenes, e.g. real clusters 7-10), 3 runs each.
5. [ ] After each run: `scripts/h1/compare_robot_sim.py`-style check is NOT written yet; for now copy the run dirs to
       `~/ci_mpc_runs/real/mpc_free/` as usual and note goals / attempts / settle stats in PROGRESS.

## C. After the session
- [ ] Robot lock removed; Euler / local sims may resume.
- [ ] PROGRESS entry: part A numbers and the decision; part B goals, attempts, settle stats, aborts.
