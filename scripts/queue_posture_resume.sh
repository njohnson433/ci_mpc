#!/bin/bash
# Cross-task held-out check of the null-space posture spring (CLAUDE.md "Don't overfit to the peg"): K 20 Nm/rad
# (cartesian_impedance_control bd47fa4, nullspace_posture_stiffness) was chosen on the Isaac C3+ box push
# (PROGRESS 2026-11-07: 0.84 -> 0.97). Before it becomes a default for the assembly tasks / the real robot: same
# tasks / offsets / seeds as queue_cross_task_c3.sh (H1 peg conditions, H2 gear, H3 AutoMate), nominal scene, two
# arms with identical planner flags (today's plain probe arm = queue_cross_task_c3.sh "plain"):
#   plain:   isaac_pick_place.yaml (no posture term)
#   posture: isaac_pick_place_posture20.yaml (the same + nullspace_posture_stiffness 20)
# H4 (offline GPU sampling MPC) has no impedance controller: not affected.
# queue_posture_resume.sh (2026-11-09): after queue_cross_task_posture.sh finishes, re-run its runs that have no res.json
# (a concurrent push batch over-filled the GPU at ~10:20: Isaac OOM crashes in both arms), then the push batches one at
# a time (shapes, perception 3a). Same tasks / offsets / seeds / arms as the original.
#   setsid nohup scripts/queue_posture_resume.sh ~/ci_mpc_runs/cross_posture > ~/ci_mpc_runs/cross_posture_resume.log 2>&1 < /dev/null &
HERE=$(cd "$(dirname "$0")" && pwd)
export WRIST_FT=1
OUT=$1
mkdir -p "$OUT"
MODEL=$HERE/../ci_mpc_planner/models/probe_likelihood_v3_both.npz
COMMON=(--timeout-contact 150 --max-probes 25)
NEW=(--track-height 5 --centering-bound 0.008 --stuck-dither 0.0008)
CFG_DIR=$HERE/../ci_mpc_sim_gripper/config
ccfg() { [ "$1" = posture ] && echo "$CFG_DIR/isaac_pick_place_posture20.yaml" || echo "$CFG_DIR/isaac_pick_place.yaml"; }
log() { echo "$(date '+%F %T') $*"; }
until grep -q "cross-task queue done" ~/ci_mpc_runs/cross_posture.log 2>/dev/null; do sleep 60; done
export SKIP_DONE=1   # peg_benchmark.sh: keep runs with res.json
offsets() {  # n random offsets "dx,dy" [mm], r 1-4 mm, as heldout_h1.sh / heldout_h2.sh
  python3 -c "
import numpy as np
r = np.random.default_rng($1)
print(' '.join(f'{a:.2f},{b:.2f}' for a, b in (r.uniform(1, 4) * np.array([np.cos(t), np.sin(t)]) for t in r.uniform(0, 2 * np.pi, $2))))"
}
bench() {  # bench OUT env... -- options...
  local out=$1; shift
  local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  env "${envs[@]}" PARALLEL=3 DOMAIN_BASE=80 taskset -c 16-31 "$HERE/peg_benchmark.sh" "$out" probe "${COMMON[@]}" "$@"
}
h1() {  # name seed env... -- options...
  local name=$1 seed=$2; shift 2
  local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  for arm in plain posture; do
    log "H1 $name $arm"
    bench "$OUT/H1_$arm/$name" OFFSETS="$(offsets "$seed" 3)" CONTROLLER_CONFIG="$(ccfg $arm)" "${envs[@]}" -- \
      "$@" "${NEW[@]}" --belief-model "$MODEL" > "$OUT/H1_$arm/$name.txt" 2>&1
  done
}
mkdir -p "$OUT/H1_plain" "$OUT/H1_posture" "$OUT/H2_plain" "$OUT/H2_posture"
h1 friction_0.5 11 PEG_FRICTION=0.5 --
h1 friction_1.0 12 PEG_FRICTION=1.0 --
h1 hole_tilt_2deg 13 PEG_HOLE_TILT=2.0 --
h1 grasp_offset 14 -- --grasp-offset=1.5,1.0
h1 hole_elsewhere 15 PEG_HOLE_XY=0.45,-0.05 --
for arm in plain posture; do
  log "H2 nominal $arm"
  bench "$OUT/H2_$arm/nominal" DEMO="$HERE/demo_gear.sh" OFFSETS="$(offsets 21 5)" CONTROLLER_CONFIG="$(ccfg $arm)" -- \
    "${NEW[@]}" > "$OUT/H2_$arm/nominal.txt" 2>&1
done
ASSEMBLIES="00016 00021 00028 00211 00301 00319 00388 00499 00638 00652 00700 01041"
jobs_=()
k=0
for a in $ASSEMBLIES; do
  off=$(python3 -c "
import numpy as np
r = np.random.default_rng(300 + $k); t = r.uniform(0, 2 * np.pi); m = r.uniform(1, 4)
print(f'{m * np.cos(t):.2f},{m * np.sin(t):.2f}')")
  for arm in plain posture; do jobs_+=("$a $off $arm"); done
  k=$((k + 1))
done
i=0
for j in "${jobs_[@]}"; do
  read -r a off arm <<< "$j"
  d="$OUT/H3_$arm/$a"; mkdir -p "$d"
  [ -f "$d/res.json" ] && continue
  while [ "$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)" -lt 7 ]; do sleep 20; done
  log "H3 $a $arm offset $off"
  (AUTOMATE=$a CONTROLLER_CONFIG="$(ccfg $arm)" LOG="$d/isaac.log" ROS_DOMAIN_ID=$((80 + i % 3)) taskset -c 16-31 \
     timeout 2400 "$HERE/demo_automate.sh" --headless --offset "$off" --strategy probe "${COMMON[@]}" "${NEW[@]}" \
     --log-dir "$d" --out "$d/res.json" > "$d/run.out" 2>&1) &
  i=$((i + 1)); sleep 15
  [ $((i % 3)) -eq 0 ] && wait
done
wait
log "cross-task queue done"
python3 - "$OUT" <<'PY'
import glob, json, sys
out = sys.argv[1]
for task in ("H1", "H2", "H3"):
    for arm in ("plain", "posture"):
        fs = sorted(glob.glob(f"{out}/{task}_{arm}/**/res.json", recursive=True))
        R = [json.load(open(f)) for f in fs]
        ok = [r["success"] for r in R]
        ct = sorted(r["contact_phase_s"] for r in R if r["success"])
        med = ct[len(ct) // 2] if ct else float("nan")
        print(f"{task} {arm:7s}: {sum(ok)}/{len(ok)} inserted, median contact {med:.1f} s (successes)")
PY

# push batches, alone on the GPU (besides foreign jobs): shapes (resumes, failed runs have no summary.json), then 3a
B=~/ci_mpc_runs/isaac_c3plus
log "push shapes"
python3 "$HERE/isaac/c3plus_batch.py" --out $B/shapes --configs D+box D+rect D+T D+L --parallel 3 >> $B/shapes.out 2>&1
log "push obs"
mkdir -p $B/obs
python3 "$HERE/isaac/c3plus_batch.py" --out $B/obs --configs D+box D+obsL D+obsV D+obsN2 D+obsCAM D+obsN5 --parallel 3 \
  > $B/obs.out 2>&1
log "resume queue done"
