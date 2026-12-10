#!/bin/bash
# WORKSTATION: run vec_env sg_vec.py jobs on ONE Euler GPU node, sequentially, in the Isaac image (job name vec_NAME).
#   scripts/vec_env/euler_vec.sh NAME 'RUN1_NAME|sg_vec args' 'RUN2_NAME|sg_vec args' ...
# Code: this worktree (vec-env) -> $SCRATCH/isaac_code/vec_env (own dir; the owner's code dirs are not touched).
# Results: $SCRATCH/isaac_runs/vec_env/NAME/<run>/ + node.txt (CPU model, cores, load before / after each run).
# Env: CPUS (32), MEM_PER_CPU (3G), TIME (03:00:00), GPU_TYPE (any RT-capable; A100 + known bad nodes excluded).
set -euo pipefail
NAME=$1; shift
HOST=${EULER_HOST:-euler}
CPUS=${CPUS:-32}; MEM_PER_CPU=${MEM_PER_CPU:-3G}; TIME=${TIME:-03:00:00}; GPU_TYPE=${GPU_TYPE-}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
S=$(ssh "$HOST" 'echo $SCRATCH' 2>/dev/null)
SIF=$S/isaac_build/isaac_euler.sif
CODE=$S/isaac_code/vec_env_$NAME                        # per job: a later sync never changes a running job
OUT=$S/isaac_runs/vec_env/$NAME
ssh "$HOST" "mkdir -p $CODE $OUT $S/isaac_runs/data/vec_env/ref/PDGc3pR1844s04/s0" 2>/dev/null
NPZ_INC=$(cd "$ROOT" && git ls-files '*.npz' | grep -v '^docs/' | sed 's|^|--include=/|' | tr '\n' ' ')
rsync -az --delete --exclude .git --exclude __pycache__ $NPZ_INC --exclude 'mujoco_push/runs' --exclude 'mujoco_push/assets' \
  --exclude docs --exclude hardware --exclude '*.mp4' --exclude '*.npz' "$ROOT/" "$HOST:$CODE/"
# the physics-settings reference sg_vec compares against (~/ci_mpc_runs inside the job = $S/isaac_runs/data)
rsync -az ~/ci_mpc_runs/vec_env/ref/PDGc3pR1844s04/s0/physics_settings.json "$HOST:$S/isaac_runs/data/vec_env/ref/PDGc3pR1844s04/s0/"
EXCLUDE=eu-g3-062
if [ -z "$GPU_TYPE" ]; then
  A100=$(ssh "$HOST" "sinfo -h -N -o '%N %G'" 2>/dev/null | awk '/a100/ {print $1}' | sort -u | paste -sd, -)
  [ -n "$A100" ] && EXCLUDE=$EXCLUDE,$A100
fi
RUNS=""
for r in "$@"; do RUNS="$RUNS $(printf '%q' "$r")"; done
ssh "$HOST" bash -s 2>/dev/null <<EOS
cat > $OUT/job.sbatch <<'EOJ'
#!/bin/bash
#SBATCH --job-name=vec_$NAME
#SBATCH --gpus=${GPU_TYPE:+$GPU_TYPE:}1
#SBATCH --cpus-per-task=$CPUS
#SBATCH --mem-per-cpu=$MEM_PER_CPU
#SBATCH --time=$TIME
#SBATCH --output=$OUT/job_%j.out
#SBATCH --exclude=$EXCLUDE
set -uo pipefail
ulimit -u 65536 || true
H=$S/isaac_home
K=""
for i in 1 2 3; do K=\$(apptainer exec $SIF cat /opt/kit_dir) && break; sleep 30; done
[ -n "\$K" ] || { echo "container start failed on \$(hostname)"; exit 1; }
GL_BINDS=""
for f in /usr/share/vulkan/icd.d/nvidia_icd.json /etc/vulkan/icd.d/nvidia_icd.json /usr/share/glvnd/egl_vendor.d/10_nvidia.json; do
  [ -f \$f ] && GL_BINDS="\$GL_BINDS --bind \$f:\$f"
done
node() { echo "\$(date +%T) \$1 host \$(hostname) load \$(cut -d' ' -f1-3 /proc/loadavg) allowed_cpus \$(nproc)" >> $OUT/node.txt; }
{ echo "job \$SLURM_JOB_ID host \$(hostname)"; lscpu | grep -E "Model name|^CPU\(s\)|Socket|Thread|NUMA node\(s\)"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; } > $OUT/node.txt
for spec in $RUNS; do
  rn=\${spec%%|*}; ra=\${spec#*|}
  node "start \$rn"
  apptainer exec --nv --home \$H:/home/njohnson \$GL_BINDS --bind /scratch --bind $CODE:/opt/franka_ros2_ws/src/ci_mpc \
    --bind \$H/kit/cache:\$K/cache --bind \$H/kit/data:\$K/data --bind \$H/kit/logs:\$K/logs --bind $S \
    $SIF bash -c "export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 && cd /opt/franka_ros2_ws/src/ci_mpc && /opt/IsaacLab/.venv/bin/python scripts/vec_env/sg_vec.py --out $OUT/\$rn --tag \$rn \$ra" \
    > $OUT/\$rn.log 2>&1
  node "end \$rn rc \$?"
  grep -E "^\[sg\] done" $OUT/\$rn.log >> $OUT/node.txt || true
done
EOJ
sbatch $OUT/job.sbatch
EOS
