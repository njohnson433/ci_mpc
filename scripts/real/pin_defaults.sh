# pinpush runner defaults (sourced by mpc_free_space_session.sh and by preset_dryrun.sh, so a dry run gets the SAME
# argv as the robot). Needs D (run dir). PIN_PRESET (opt-in, 2026-12-15, e.g. h1_pin_best): + --preset, which
# replaces the planner --set list and the mapped runner args with the sim run_config (scripts/real/robot_preset.py).
# C3+ pin push defaults (fake robot V6, 2026-11-17: reached; see PROGRESS): the user adds --tool, --pin-hint, --goal-rel
PIN_DEFAULTS=(--object pin --mass 0.0226 --tracker pin --gripper-max-width -1 --z-push 0.008 --z-floor 0.006
              --table-guard 0.004 --mu-ee 0.2 --max-speed 0.10 --timeout 120 --max-force 8.0
              --set cp.w_Q=8000.0 --set cp.w_Q_pos=5000.0 --set cp.repos_height=0.04 --set cp.progress_loops=48
              --set cp.buffer_distance=0.015 --set cp.sample_clearance=0.012 --set cp.ang_tol=0.2
              --zed-stills "$D/zed")
[ -n "${PIN_PRESET:-}" ] && PIN_DEFAULTS+=(--preset "$PIN_PRESET")
