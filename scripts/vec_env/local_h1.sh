#!/bin/bash
# Local workstation as an extra H1 executor (user 2026-12-12): one vec launch at a time, <= 24 CPUs (taskset), nice 19,
# leaves ~8 threads / ~16 GB to the owner's session. Takes a not-yet-started launch from the queued Euler arrays,
# cancels exactly that array index on Euler FIRST (so no launch runs in both places), then runs it like the Euler job
# script (same launch json, same pinned code copy, 3 lockstep processes, --skip-done, BLAS caps, Haswell OpenBLAS).
# Records executor = local: SLURM_JOB_PARTITION=local in the run's exec_env + executor.json in every run dir + .node log.
# Results go straight into ~/ci_mpc_runs/vec_env/h1/<batch>/runs (collect rsyncs Euler -> local without --delete) and
# are pushed to Euler's runs dir so status / resubmit see them as done.
# Held tasks (scontrol hold: a unit paused, e.g. the test-stage off_table rule) are never picked.
# Stops when no h1c2n / h1c2w / h1c2t / h1t task is pending on Euler (coarse pass complete) or when $STOP_FILE exists.
# FORCE="<batch> <array> <idx>" runs that launch first, even if it is running on Euler (e.g. stuck on a slow node).
# Usage: local_h1.sh "<batch>:<array> ..." (preference order), e.g. "h1c2n:24559725 h1c2n:24559752 h1c2w:24456383"
set -uo pipefail
ARRAYS="$1"
CPUS=${CPUS:-0-23}; PROCS=3; W=$(( (24 - 4) / PROCS ))
B=~/ci_mpc_runs/vec_env/h1; HOSTE=euler; S=/cluster/scratch/gimenol
STOP_FILE=${STOP_FILE:-$B/LOCAL_STOP}
py=~/IsaacLab/.venv/bin/python
eu() { ssh $HOSTE "$1" 2>/dev/null | grep -v "group ID"; }
log() { echo "$(date '+%F %T') $*"; }

pick() {   # -> "batch array idx": the last-queued pending index of the array with the most pending tasks, nut (h1c2n)
  local ba b a n best="" bn=0 i  # arrays before wrench (h1c2w) arrays
  for pass in h1c2n h1c2w h1c2t h1t; do
    for ba in $ARRAYS; do
      b=${ba%%:*}; a=${ba##*:}; [ $b = $pass ] || continue
      n=$(eu "squeue -j $a -h -r -t PD -o '%K %r'" | grep -vc Held)
      [ $n -gt $bn ] && { bn=$n; best="$b $a"; }
    done
    [ -n "$best" ] && break
  done
  [ -z "$best" ] && return
  i=$(eu "squeue -j ${best#* } -h -r -t PD -o '%K %r'" | grep -v Held | cut -d' ' -f1 | sort -n | tail -1)
  echo "$best $i"
}

while true; do
  [ -e "$STOP_FILE" ] && { log "stop file $STOP_FILE -> exit"; exit 0; }
  [ -e ~/.ci_mpc_robot.lock ] && { log "robot lock present -> wait"; sleep 300; continue; }
  b=; a=; i=
  if [ -n "${FORCE:-}" ]; then read -r b a i <<< "$FORCE"; FORCE=; log "FORCE $b ${a}_${i} (running or pending on Euler: cancelled, rerun here with --skip-done)"
  else read -r b a i < <(pick); fi
  [ -z "${i:-}" ] && { log "no pending h1 launches in [$ARRAYS] -> coarse pass complete here, exit"; exit 0; }
  eu "scancel ${a}_${i}"; sleep 5
  st=$(eu "sacct -j ${a}_${i} -X -n -P -o State,Start" | head -1)
  case "$st" in
    CANCELLED*"|None"|CANCELLED*"|Unknown") ;;
    *) log "WARN ${a}_${i} state '$st' (may have started on Euler before the cancel); running locally anyway, --skip-done" ;;
  esac
  L=$(printf L%03d $i); CODE=$(ls -d $B/$b/code_* | head -1); LJ=$B/$b/launches/$L.json
  LOGD=$B/$b/logs_local; mkdir -p $LOGD $B/$b/runs
  N=$(python3 -c "import json;print(len(json.load(open('$LJ'))))")
  { echo "launch $L executor local (cancelled Euler task ${a}_${i}, state $st) host $(hostname) start $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg) cpus $CPUS code $(basename $CODE)"
    lscpu | grep "Model name"; nvidia-smi --query-gpu=name --format=csv,noheader; } > $LOGD/$L.node
  log "start $b $L ($N jobs, Euler task ${a}_${i} cancelled)"
  PIDS=""
  for p in $(seq 0 $((PROCS - 1))); do
    ( for t in 1 2 3; do
        t0=$(date +%s); LG=$LOGD/${L}p$p.log
        cd $CODE && SLURM_JOB_PARTITION=local SLURM_JOB_ID=local_$L SLURM_ARRAY_JOB_ID=$a SLURM_ARRAY_TASK_ID=$i \
          OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
          nice -n 19 taskset -c $CPUS $py scripts/vec_env/sg_vec.py --jobs $LJ --layout h1 --skip-done --part $p/$PROCS \
          --n $N --workers $W --out $B/$b/runs --tag $L.p$p.local > $LG 2>&1
        r=$?
        if [ $r = 139 ] && [ $(( $(date +%s) - t0 )) -lt 300 ]; then mv $LG $LG.crash$t; echo "p$p startup crash, retry $t" >> $LOGD/$L.node; sleep 30; continue; fi
        exit $r
      done ) &
    PIDS="$PIDS $!"; sleep 20
  done
  bad=0
  while true; do
    alive=0; for P in $PIDS; do kill -0 $P 2>/dev/null && alive=1; done
    [ $alive = 1 ] || break
    if grep -q "PhysX error" $LOGD/$L*.log 2>/dev/null; then echo "PhysX error in $L: killed" >> $LOGD/$L.node; bad=1
      for P in $PIDS; do pkill -TERM -P $P; kill $P; done 2>/dev/null; break; fi
    sleep 15
  done
  rc=0; for P in $PIDS; do wait $P; r=$?; [ $r -gt $rc ] && rc=$r; done
  echo "end $(date +%T) rc $rc physx_error $bad" >> $LOGD/$L.node
  python3 - "$LJ" "$B/$b/runs" "$L" "$a" "$i" "$rc" <<'EOF'
import json, os, sys, socket
lj, runs, L, a, i, rc = sys.argv[1:]
for j in json.load(open(lj)):
    d = os.path.join(runs, j["config"], f"s{j['seed']}")
    if os.path.isdir(d):
        json.dump(dict(executor="local", host=socket.gethostname(), launch=L, cancelled_euler_task=f"{a}_{i}", rc=int(rc)),
                  open(os.path.join(d, "executor.json"), "w"))
EOF
  # push this launch's runs + logs to Euler (status / resubmit must see them as done)
  python3 -c "import json;[print(f\"{j['config']}/s{j['seed']}\") for j in json.load(open('$LJ'))]" > $LOGD/$L.dirs
  rsync -az --files-from=<(while read d; do [ -d $B/$b/runs/$d ] && echo $d; done < $LOGD/$L.dirs) -r $B/$b/runs/ $HOSTE:$S/isaac_runs/vec_env/h1/$b/runs/ 2>&1 | grep -v "group ID"
  rsync -az $LOGD/ $HOSTE:$S/isaac_runs/vec_env/h1/$b/logs_local/ 2>&1 | grep -v "group ID"
  done_n=$(while read d; do [ -f $B/$b/runs/$d/summary.json ] && echo x; done < $LOGD/$L.dirs | wc -l)
  log "end $b $L rc $rc physx_error $bad: $done_n/$N runs with summary.json"
  [ $rc != 0 ] || [ $bad = 1 ] && log "ALERT $b $L failed locally (rc $rc, physx $bad)"
done
