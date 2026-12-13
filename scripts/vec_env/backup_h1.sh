#!/bin/bash
# Back up the H1 coarse-pass results off Euler scratch (purged after 15 days / 2 weeks, no backup; user 2026-12-12).
# Copies only COMPLETE run dirs (<config>/s<seed> with summary.json) + the runs/ top-level files (manifest.json,
# VOID.md) + plan.json, from $SCRATCH/isaac_runs/vec_env/h1/<batch>/ to
#   A) the workstation      ~/ci_mpc_runs/vec_env/h1/<batch>/runs/
#   B) Euler project space  /cluster/project/meboldt/vec_env_h1_backup/<batch>/runs/  (backed up, snapshots)
# Never deletes anything (no --delete, nothing on scratch touched). Verifies both copies against scratch:
# run counts per batch + one checksum per run dir (md5 over the sorted "md5  relpath" list of its files).
# Sums lists: <dest>/<batch>/sums.txt (one line "dir hash" per run dir); report: ~/ci_mpc_runs/vec_env/h1/backup/.
# Usage: backup_h1.sh [batch ...]   (default: all)
set -uo pipefail
BATCHES=${*:-"h1c1 h1c2 h1c2w h1c2n h1c2t h1t oc1 ocw ocw2"}
H=euler; SR=/cluster/scratch/gimenol/isaac_runs/vec_env/h1; PR=/cluster/project/meboldt/vec_env_h1_backup
LR=~/ci_mpc_runs/vec_env/h1; REP=$LR/backup; mkdir -p $REP
T=$(date +%Y%m%d_%H%M); OUT=$REP/round_$T.txt
eu() { ssh $H "$1" 2>&1 | grep -v "group ID"; }
SUMS='while read d; do (cd "$d" && find . -type f ! -name sums.txt -print0 | sort -z | xargs -0 -r md5sum | md5sum | cut -c1-32 | sed "s|^|$d |"); done'
echo "backup round $T" > $OUT
eu "mkdir -p $PR"
for b in $BATCHES; do
  # 1. complete run dirs on scratch (relative to runs/)
  eu "cd $SR/$b/runs && find . -mindepth 3 -maxdepth 3 -name summary.json | sed 's|^\./||; s|/summary.json$||' | sort" > $REP/$b.dirs
  n=$(grep -c . $REP/$b.dirs)
  eu "mkdir -p $PR/$b/runs"; scp -q $REP/$b.dirs $H:$PR/$b/backup_dirs.txt 2>&1 | grep -v "group ID"
  # 2. B: scratch -> project (on Euler)
  eu "mkdir -p $PR/$b/runs && cp -p $SR/$b/plan.json $PR/$b/ 2>/dev/null; cd $SR/$b/runs && rsync -a --files-from=$PR/$b/backup_dirs.txt -r ./ $PR/$b/runs/ && find . -maxdepth 1 -type f -exec cp -p {} $PR/$b/runs/ \;"
  # 3. A: scratch -> workstation
  mkdir -p $LR/$b/runs
  rsync -az --files-from=$REP/$b.dirs -r $H:$SR/$b/runs/ $LR/$b/runs/ 2>&1 | grep -v "group ID"
  rsync -az --exclude='*/' $H:$SR/$b/runs/ $LR/$b/runs/ 2>&1 | grep -v "group ID"   # top-level files
  # 4. verify: same dir list, per-dir checksums at all three places
  eu "cd $SR/$b/runs && $SUMS < $PR/$b/backup_dirs.txt" | sort > $REP/$b.sums.scratch
  eu "cd $PR/$b/runs && $SUMS < $PR/$b/backup_dirs.txt > $PR/$b/sums.txt; sort $PR/$b/sums.txt" > $REP/$b.sums.project
  (cd $LR/$b/runs && eval "$SUMS" < $REP/$b.dirs) | sort > $REP/$b.sums.local; cp $REP/$b.sums.local $LR/$b/sums.txt
  np=$(eu "cd $PR/$b/runs && find . -mindepth 3 -maxdepth 3 -name summary.json | wc -l")
  nl=$(find $LR/$b/runs -mindepth 3 -maxdepth 3 -name summary.json | wc -l)
  dp=$(diff $REP/$b.sums.scratch $REP/$b.sums.project | grep -c '^[<>]'); dl=$(diff $REP/$b.sums.scratch $REP/$b.sums.local | grep -c '^[<>]')
  ns=$(grep -c . $REP/$b.sums.scratch)
  echo "$b scratch_complete $n sums_scratch $ns | project runs $np checksum_mismatch $dp | local runs $nl checksum_mismatch $dl" | tee -a $OUT
done
grep -q "mismatch [1-9]" $OUT && echo "VERIFY FAIL" | tee -a $OUT || echo "VERIFY OK" | tee -a $OUT
