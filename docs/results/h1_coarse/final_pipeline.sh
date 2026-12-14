#!/bin/bash
# H1 coarse pass, final evaluation (run after the backup loop's FINAL round: nut h1c2n + T replacements h1c2t done).
# Working copies (hard links) of the verified backups, read-only validation, hand-check labels, incidents, tables,
# final selection (pre-registered rule), test-stage sizing (user 12-12) and the test manifest. Nothing is launched.
set -uo pipefail
E=~/ci_mpc_runs/vec_env/h1/coarse_eval; H=~/ci_mpc_runs/vec_env/h1; W=~/wt_vecenv
PY=~/IsaacLab/.venv/bin/python
export OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
N="nice -n 19"
log() { echo "$(date '+%F %T') $*"; }
for b in h1c2n h1c2t; do
  rm -rf $E/work/$b; mkdir -p $E/work/$b
  cp -al $H/$b/runs $E/work/$b/runs
  log "$b work copy: $(ls -d $E/work/$b/runs/*/s* | wc -l) run dirs"
done
cd /tmp && $N python3 $E/validate_ro.py $E/work/h1c2n/runs $E/work/h1c2t/runs | tee $E/validate_final.txt
cd $W && $N $PY scripts/h1/label_sg.py $E/work/h1c2n/runs $E/work/h1c2t/runs > $E/label_final.log 2>&1; log "label rc $? $(tail -1 $E/label_final.log)"
for b in h1c1 h1c2 h1c2w h1c2n h1c2t; do
  cd $W && $N $PY scripts/vec_env/euler_h1.py incidents $b > $E/incidents_$b.txt 2>&1; log "incidents $b rc $? $(tail -1 $E/incidents_$b.txt)"
done
C="$E/work/h1c1 $E/work/h1c2 $E/work/h1c2w $E/work/h1c2n $E/work/h1c2t"
cd /tmp && $N $PY $E/eval_coarse.py $C --out $E > $E/eval_final.log 2>&1; log "eval rc $?"
cd /tmp && $N $PY $W/scripts/h1/select_h1.py $C --out $E/selection_final.json > $E/selection_final.txt 2>&1; log "select rc $?"
cat $E/selection_final.txt | grep -v INCOMPLETE | head -20; grep -c INCOMPLETE $E/selection_final.txt
cd /tmp && $N $PY $E/sizing_h1.py $C --sel $E/selection_final.json --out $E/sizing_final.json > $E/sizing_final.txt 2>&1; log "sizing rc $?"
cat $E/sizing_final.txt
cd /tmp && $N $PY $W/scripts/h1/power_h1.py $C --sel $E/selection_final.json --out $E/power_final.json > $E/power_final.txt 2>&1; log "power rc $?"
cd /tmp && $N $PY $E/mass_sweep_stats.py > $E/mass_sweep_final.txt 2>&1; log "mass sweep rc $?"
cd /tmp && $N $PY $E/plot_coarse.py > $E/plot_final.log 2>&1; log "plot rc $?"
cd $W && $N $PY scripts/vec_env/h1_test_manifest.py --sel $E/selection_final.json --sizing $E/sizing_final.json \
  --out ~/ci_mpc_runs/vec_env/h1t_manifest.json > $E/test_manifest.txt 2>&1; log "test manifest rc $?"
cat $E/test_manifest.txt
log "FINAL PIPELINE DONE"
