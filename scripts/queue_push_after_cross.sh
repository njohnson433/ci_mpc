#!/bin/bash
# 2026-11-09: CI-MPC benchmark = contact-rich rearrangement (push/clutter), not assembly (user decision).
# Push batches one at a time (GPU shared with a foreign IsaacLab job). Restarted 13:5x while the shapes batch ran
# (WAIT_PID = its c3plus_batch.py): then far goals vs clutter (blind / router / router + obstacle contacts), then
# perception 3a.
#   WAIT_PID=<pid> setsid nohup scripts/queue_push_after_cross.sh > ~/ci_mpc_runs/push_queue2.log 2>&1 < /dev/null &
HERE=$(cd "$(dirname "$0")" && pwd)
log() { echo "$(date '+%F %T') $*"; }
B=~/ci_mpc_runs/isaac_c3plus
[ -n "$WAIT_PID" ] && while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
log "push shapes (resume check)"
python3 "$HERE/isaac/c3plus_batch.py" --out $B/shapes --configs D+box D+rect D+T D+L --parallel 3 >> $B/shapes.out 2>&1
log "push far + clutter (blind / R / RA / M1)"
python3 "$HERE/isaac/c3plus_batch.py" --out $B/clutter --configs D+far D+clutter D+clutterR D+clutterRA D+clutterM1 --parallel 3 \
  > $B/clutter.out 2>&1
log "push obs"
mkdir -p $B/obs
python3 "$HERE/isaac/c3plus_batch.py" --out $B/obs --configs D+box D+obsL D+obsV D+obsN2 D+obsCAM D+obsN5 --parallel 3 \
  > $B/obs.out 2>&1
log "push queue done"
