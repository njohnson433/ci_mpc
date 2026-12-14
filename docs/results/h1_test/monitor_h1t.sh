#!/bin/bash
# H1 test-stage monitor (user 12-13). Every 30 min: sync h1t runs Euler -> workstation (no --delete), classify off_table
# per attempt (off_table.py); if any (unit, arm) has > 5 % off_table attempts (judged once it has >= 20 attempts), HOLD
# that unit's PENDING array tasks (scontrol hold = no new launches; running tasks and code untouched) and print PAUSE.
# Prints ALERT on NaN poses / unreadable runs and on FAILED / TIMEOUT / OUT_OF_MEMORY tasks.
B=~/ci_mpc_runs/vec_env/h1/h1t; E=~/ci_mpc_runs/vec_env/h1/test_eval; S=/cluster/scratch/gimenol/isaac_runs/vec_env/h1/h1t
eu() { ssh euler "$1" 2>&1 | grep -v "group ID"; }
touch $B/held_units.txt; declare -A SEEN
while true; do
  rsync -az euler:$S/runs/ $B/runs/ 2>&1 | grep -v "group ID"
  rsync -az --include='*.node' --include='*.log' --exclude='*' euler:$S/logs/ $B/logs/ 2>&1 | grep -v "group ID"
  # launches that ended with runs missing (e.g. bad GPU node, rc 0) and CUDA / Traceback errors (12-13 L005, L008)
  python3 $E/launch_check.py $B 2>&1 | while read -r l; do [ -z "${SEEN[$l]:-}" ] && echo "$l"; done
  while read -r l; do SEEN[$l]=1; done < <(python3 $E/launch_check.py $B 2>&1)
  nice -n 19 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 $E/off_table.py $B/runs --quiet --json $E/off_table_h1t.json > $E/off_table_h1t.txt 2>&1
  grep -E "^(ERROR|NAN|Traceback)" $E/off_table_h1t.txt | sed 's/^/ALERT /'
  python3 $E/pause_check.py $E/off_table_h1t.json $B/plan.json $B/held_units.txt > $E/pause_last.txt 2>&1 || echo "ALERT pause_check failed: $(tail -1 $E/pause_last.txt)"
  grep "^OFFTABLE" $E/pause_last.txt | while read -r l; do [ -z "${SEEN[$l]:-}" ] && echo "$l"; done
  while read -r l; do SEEN[$l]=1; done < <(grep "^OFFTABLE" $E/pause_last.txt)
  ARR=$(paste -sd, $B/arrays.txt)
  grep "^PAUSE" $E/pause_last.txt | while IFS='|' read -r u idx; do
    u=${u#PAUSE }; n=0
    for a in $(cat $B/arrays.txt); do
      for i in $(eu "squeue -j $a -h -r -t PD -o %K"); do
        case ",$idx," in *",$i,"*) eu "scontrol hold ${a}_${i}" >/dev/null; n=$((n+1));; esac
      done
    done
    echo "$u" >> $B/held_units.txt
    echo "PAUSE unit '$u': off_table over 5 % -> held $n pending tasks ($(date +%T))"
  done
  # crashed tasks (user 12-13: a crash on an off_table event -> hold that object's remaining launches): hold the
  # object's pending launches on ANY task crash, then the cause is checked by hand (released if not off_table)
  new=""; while read -r l; do [ -z "${SEEN[$l]:-}" ] && { SEEN[$l]=1; new="$new ${l%%|*}"; echo "ALERT task $l"; }; done \
    < <(eu "sacct -j $ARR -X -n -P -o JobID,State" | grep -E "FAILED|TIMEOUT|OUT_OF_ME|NODE_FAIL")
  [ -n "$new" ] && python3 $E/crash_hold.py $B/plan.json "$new" | while IFS='|' read -r o idx; do
    o=${o#HOLDOBJ }; n=0
    for a in $(cat $B/arrays.txt); do for i in $(eu "squeue -j $a -h -r -t PD -o %K"); do
      case ",$idx," in *",$i,"*) eu "scontrol hold ${a}_${i}" >/dev/null; n=$((n+1));; esac; done; done
    echo "HOLD object '$o' after a task crash: held $n pending tasks ($(date +%T)); check the crash cause"
  done
  q=$(eu "squeue -j $ARR -h -r | wc -l"); nd=$(find $B/runs -mindepth 3 -maxdepth 3 -name summary.json | wc -l)
  echo "$(date +%H:%M) runs done $nd/3840, tasks queued/running $q"
  [ "$q" = 0 ] && [ -e $B/ALL_SUBMITTED ] && ! pgrep -f "vec_env/local_h1.sh" >/dev/null && { echo "DONE all tasks finished"; exit 0; }
  sleep 1800
done
