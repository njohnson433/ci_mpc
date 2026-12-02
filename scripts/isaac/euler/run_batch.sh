#!/bin/bash
# WORKSTATION: run scripts/isaac/c3plus_batch.py inside the Euler Isaac image on a GPU node.
#   scripts/isaac/euler/run_batch.sh NAME [c3plus_batch args...]     e.g.  GPUS=4 run_batch.sh night1 --configs PDGlsRCside --seeds $(seq 0 21)
# Multi-GPU = a Slurm array: GPUS=N -> N tasks, each ONE GPU (Slurm isolates it, so Isaac only sees that card) with
# CPUS cores, running c3plus_batch --shard i/N --parallel 3 (3 Isaac instances per GPU = the workstation's sweet spot);
# tasks on one node get distinct ROS domain ranges. All tasks write into the same out dir (distinct config/seed runs).
# Env: GPUS (1), NSHARDS (= GPUS) / ARRAY (0-(GPUS-1)): rerun selected shards, e.g. ARRAY=0 NSHARDS=6, GPU_TYPE (default nvidia_geforce_rtx_4090 = the workstation card; GPU_TYPE= for any; avoid A100: no RT cores
#      for the camera rendering), CPUS (12 per task / GPU: 3 Isaac instances, each with its C3+ planner on the CPU), PAR (3 instances per GPU), MEM_PER_CPU (4G),
#      TIME (04:00:00), EXCLUDE (nodes to avoid, e.g. eu-lo-g3-059: GPU device lost / ECC + wrong FP64 results 2026-11-26), SIF ($SCRATCH/isaac_build/isaac_euler.sif).
# Results: $SCRATCH/isaac_runs/NAME (fetch: rsync euler:<that>/ ~/ci_mpc_runs/euler/NAME/).
# The current ci_mpc code is synced to $SCRATCH/isaac_code/ci_mpc and bind-mounted over the image's copy (Python / planner
# changes need no rebuild; C++ controller changes do: build.sh). HOME inside = $SCRATCH/isaac_home (Isaac caches persist).
set -euo pipefail
NAME=$1; shift
ARGS=$(printf ' %q' "$@")
HOST=${EULER_HOST:-euler}
GPUS=${GPUS:-1}; NSHARDS=${NSHARDS:-$GPUS}; ARRAY=${ARRAY:-0-$((GPUS - 1))}; GPU_TYPE=${GPU_TYPE-nvidia_geforce_rtx_4090}; CPUS=${CPUS:-12}; PAR=${PAR:-3}; MEM_PER_CPU=${MEM_PER_CPU:-4G}; TIME=${TIME:-04:00:00}
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
S=$(ssh "$HOST" 'echo $SCRATCH')
SIF=${SIF:-$S/isaac_build/isaac_euler.sif}
# CODE_DIR (opt-in, default ci_mpc): code dir under $S/isaac_code, e.g. a separate tree for an arm that needs newer code
# while queued batches stay pinned to the shared one (2026-12-02)
CODE=$S/isaac_code/${CODE_DIR:-ci_mpc}
ssh "$HOST" "mkdir -p $S/isaac_code $CODE $S/isaac_runs/$NAME $S/isaac_home"
rsync -az --delete --exclude .git --exclude __pycache__ --exclude 'mujoco_push/runs' \
  --exclude 'mujoco_push/assets' --exclude docs --exclude hardware --exclude '*.mp4' --exclude '*.npz' \
  "$ROOT/" "$HOST:$CODE/"
# scene inputs (pins.json / heldout scenes): straight from the payload / the local runs dir (no in-image seeding)
DATA=${DATA:-$HOME/ci_mpc_runs/euler_isaac/payload/data/ci_mpc_runs}
rsync -az "$DATA/" "$HOST:$S/isaac_runs/data/"
EXCL_LINE=""; [ -n "${EXCLUDE:-}" ] && EXCL_LINE="#SBATCH --exclude=$EXCLUDE"
ssh "$HOST" bash -s <<EOS
cat > $S/isaac_runs/$NAME/job.sbatch <<'EOJ'
#!/bin/bash
#SBATCH --job-name=isaac_$NAME
#SBATCH --array=$ARRAY
#SBATCH --gpus=${GPU_TYPE:+$GPU_TYPE:}1
#SBATCH --cpus-per-task=$CPUS
#SBATCH --mem-per-cpu=$MEM_PER_CPU
#SBATCH --time=$TIME
#SBATCH --output=$S/isaac_runs/$NAME/job_%A_%a.out
$EXCL_LINE
set -euo pipefail
# per-user thread limit on the compute nodes is 4096 (soft; hard ~2M) and counts ALL of this user's threads on the node:
# 4 tasks x 3 Isaac instances on one node hit it (night_ab_p3 11-25: std::system_error at Kit startup, 3767 threads)
ulimit -u 65536 || true
H=$S/isaac_home
mkdir -p \$H/.local/bin \$H/kit/cache \$H/kit/data \$H/kit/logs $S/isaac_runs/data
# workstation layout inside HOME
ln -sfn /opt/IsaacLab \$H/IsaacLab
ln -sfn /opt/franka_ros2_ws \$H/franka_ros2_ws
ln -sfn /opt/data/ci_mpc_assets \$H/ci_mpc_assets
[ -e \$H/ci_mpc_runs ] || ln -s $S/isaac_runs/data \$H/ci_mpc_runs
# uv wrapper: run_impedance_test.sh starts Isaac under env -i, which drops UV_NO_SYNC (the venv is read-only) and
# LD_LIBRARY_PATH, through which apptainer --nv exposes the driver (/.singularity.d/libs: libGLX_nvidia for the Vulkan
# ICD, libcuda); without it Isaac's renderer fails with vkCreateInstance ERROR_INCOMPATIBLE_DRIVER
printf '#!/bin/sh\nexport UV_NO_SYNC=1 UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/tmp/uv-cache\nexport LD_LIBRARY_PATH="\${LD_LIBRARY_PATH:+\$LD_LIBRARY_PATH:}/.singularity.d/libs"\nexport ROS_LOCALHOST_ONLY=1\nexec /usr/local/bin/uv "\$@"\n' > \$H/.local/bin/uv
chmod +x \$H/.local/bin/uv
K=\$(apptainer exec $SIF cat /opt/kit_dir)
# ROS 2 DDS discovers peers ACROSS NODES on the cluster network: night_ab 11-25, pass 2's checkers loaded controllers
# into pass 1's simulators on other nodes (same domain ids) -> "Error loading controller", sim never stepped. Hence
# ROS_LOCALHOST_ONLY=1 on both sides (Isaac via the uv wrapper, env -i strips it) + distinct domains on a node:
# ROS domain per PHYSICAL GPU (unique on a node: one task per GPU), offset 100: the array-index scheme (10 + task * 10)
# collided across arrays / with other users on shared nodes (night_ab 11-25: every task-0 run failed to load the
# joint_state_broadcaster on domains 10-12)
GPU_IDX=\${SLURM_JOB_GPUS:-\${SLURM_STEP_GPUS:-\$SLURM_ARRAY_TASK_ID}}
DOMAIN_BASE=\$(( 100 + (\${GPU_IDX%%,*} % 13) * 10 ))
echo "GPU \$GPU_IDX -> ROS_DOMAIN_ID base \$DOMAIN_BASE"
nvidia-smi --query-gpu=name,memory.total --format=csv
# --nv mounts the driver libraries but not the Vulkan ICD / EGL vendor files: without them Isaac's renderer fails
# (vkCreateInstance ERROR_INCOMPATIBLE_DRIVER, "Failed to create any GPU devices") and extensions cascade-fail.
# /scratch = Slurm's node-local TMPDIR (run_impedance_test.sh mktemp -d).
GL_BINDS=""
for f in /usr/share/vulkan/icd.d/nvidia_icd.json /etc/vulkan/icd.d/nvidia_icd.json /usr/share/glvnd/egl_vendor.d/10_nvidia.json; do
  [ -f \$f ] && GL_BINDS="\$GL_BINDS --bind \$f:\$f"
done
# HOME inside = /home/$USER of the workstation (njohnson): scripts and USD files carry absolute /home/njohnson/... paths
apptainer exec --nv --home \$H:/home/njohnson \$GL_BINDS --bind /scratch \
  --bind $CODE:/opt/franka_ros2_ws/src/ci_mpc \
  --bind \$H/kit/cache:\$K/cache --bind \$H/kit/data:\$K/data --bind \$H/kit/logs:\$K/logs \
  --bind $S \
  $SIF bash -c "export ROS_LOCALHOST_ONLY=1 && cd /opt/franka_ros2_ws/src/ci_mpc && python3 scripts/isaac/c3plus_batch.py --out $S/isaac_runs/$NAME --parallel $PAR --shard \$SLURM_ARRAY_TASK_ID/$NSHARDS --domain-base \$DOMAIN_BASE$ARGS"
EOJ
sbatch $S/isaac_runs/$NAME/job.sbatch
EOS
