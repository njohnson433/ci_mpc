#!/bin/bash
# 2026-11-09: CI-MPC benchmark = contact-rich rearrangement (push/clutter), not assembly (user decision). Replaces
# queue_posture_resume.sh: no H1/H2/H3 re-runs; wait for the in-flight queue_cross_task_posture.sh (H3) to finish,
# then the push batches one at a time (GPU shared with a foreign IsaacLab job): clutter smoke run (1 instance: new scene
# code), shapes (resumes), far goals vs far goals + clutter (clutter_tasks.py), perception 3a.
#   setsid nohup scripts/queue_push_after_cross.sh > ~/ci_mpc_runs/push_queue.log 2>&1 < /dev/null &
HERE=$(cd "$(dirname "$0")" && pwd)
log() { echo "$(date '+%F %T') $*"; }
until grep -q "cross-task queue done" ~/ci_mpc_runs/cross_posture.log 2>/dev/null; do sleep 60; done
B=~/ci_mpc_runs/isaac_c3plus
log "clutter smoke"
python3 "$HERE/isaac/c3plus_batch.py" --out $B/clutter --configs D+clutter --seeds 0 --parallel 1 > $B/clutter_smoke.out 2>&1
log "push shapes"
python3 "$HERE/isaac/c3plus_batch.py" --out $B/shapes --configs D+box D+rect D+T D+L --parallel 3 >> $B/shapes.out 2>&1
log "push far + clutter"
python3 "$HERE/isaac/c3plus_batch.py" --out $B/clutter --configs D+far D+clutter --parallel 3 > $B/clutter.out 2>&1
log "push obs"
mkdir -p $B/obs
python3 "$HERE/isaac/c3plus_batch.py" --out $B/obs --configs D+box D+obsL D+obsV D+obsN2 D+obsCAM D+obsN5 --parallel 3 \
  > $B/obs.out 2>&1
log "push queue done"
