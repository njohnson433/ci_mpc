#!/bin/bash
# WORKSTATION: assemble the build payload for the Euler Isaac image (isaac_euler.def) in $OUT (default
# ~/ci_mpc_runs/euler_isaac/payload): workspace sources of the 11 packages the Isaac runs need (colcon --packages-up-to
# cartesian_impedance_control ci_mpc_perception ci_mpc_planner ci_mpc_msgs ci_mpc_sim_gripper messages_fr3
# franka_description), the installed libfranka 0.21.3 files (dpkg -L, same binary as here), the Isaac Lab source tree at
# its current commit (no .venv: the image runs `uv sync --frozen --extra isaacsim` from its uv.lock), and the run inputs
# (ci_mpc_assets, scene json files). The ci_mpc code itself is NOT baked in beyond the colcon packages: run_batch.sh
# bind-mounts the current code at run time.
set -euo pipefail
OUT=${OUT:-$HOME/ci_mpc_runs/euler_isaac/payload}
WS=$HOME/franka_ros2_ws/src
rm -rf "$OUT"; mkdir -p "$OUT/src/ci_mpc" "$OUT/data"
for p in cartesian_impedance_control franka_description franka_hardware franka_msgs franka_robot_state_broadcaster \
         franka_semantic_components messages_fr3; do
  rsync -a --exclude .git --exclude build --exclude install --exclude log --exclude __pycache__ "$WS/$p" "$OUT/src/"
done
for p in ci_mpc_msgs ci_mpc_perception ci_mpc_planner ci_mpc_sim_gripper; do
  rsync -a --exclude __pycache__ "$WS/ci_mpc/$p" "$OUT/src/ci_mpc/"
done
# libfranka: the exact installed files (a .deb on this machine)
dpkg -L libfranka | while read -r f; do [ -f "$f" ] || [ -L "$f" ] && echo "$f"; done > "$OUT/libfranka.list"
tar -czf "$OUT/libfranka_files.tgz" -T "$OUT/libfranka.list" 2>/dev/null
# Isaac Lab source at HEAD (+ uncommitted changes, if any, as a patch)
git -C "$HOME/IsaacLab" archive --format=tar --prefix=IsaacLab/ HEAD | tar -x -C "$OUT"
git -C "$HOME/IsaacLab" diff HEAD > "$OUT/IsaacLab.patch"
git -C "$HOME/IsaacLab" rev-parse HEAD > "$OUT/IsaacLab.commit"
# run inputs
rsync -a "$HOME/ci_mpc_assets" "$OUT/data/"
mkdir -p "$OUT/data/ci_mpc_runs"
( cd "$HOME/ci_mpc_runs" && find pin_lcs/heldout real/pins real/mpc_free -path '*pinsee/pins.json' -o -path 'pin_lcs/heldout/*.json' \
    -o -path 'real/pins/*/pins.json' 2>/dev/null | rsync -a --files-from=- . "$OUT/data/ci_mpc_runs/" )
du -sh "$OUT" "$OUT"/*
