#!/bin/bash
# 2026-11-13: perception stage 3a first (user: camera-fed planner is the goal), then the leftovers of
# queue_push_rxy.sh (shapes corner support, clutter Rxy). Batches resume (skip runs with a summary.json).
HERE="$(cd "$(dirname "$0")" && pwd)"
B=~/ci_mpc_runs/isaac_c3plus
log() { echo "$(date '+%F %T') $*" >> ~/ci_mpc_runs/push_queue3.log; }
log "push obs"
mkdir -p $B/obs
python3 "$HERE/isaac/c3plus_batch.py" --out $B/obs --configs D+box D+obsL D+obsV D+obsN2 D+obsCAM D+obsN5 --parallel 3 \
  > $B/obs.out 2>&1
log "push shapes corner support (Tc Lc boxc)"
python3 "$HERE/isaac/c3plus_batch.py" --out $B/shapes --configs D+Tc D+Lc D+boxc --parallel 3 >> $B/shapes.out 2>&1
log "push clutter Rxy"
mkdir -p $B/clutter_rxy
python3 "$HERE/isaac/c3plus_batch.py" --out $B/clutter_rxy --configs D+clutterRxy --parallel 3 > $B/clutter_rxy.out 2>&1
log "push queue done"
