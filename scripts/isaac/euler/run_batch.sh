#!/bin/bash
# WORKSTATION: run scripts/isaac/c3plus_batch.py inside the Euler Isaac image on a GPU node.
#   scripts/isaac/euler/run_batch.sh NAME [c3plus_batch args...]     e.g.  GPUS=4 run_batch.sh night1 --configs PDGlsRCside --seeds $(seq 0 21)
# Multi-GPU = a Slurm array: GPUS=N -> N tasks, each ONE GPU (Slurm isolates it, so Isaac only sees that card) with
# CPUS cores, running c3plus_batch --shard i/N --parallel PAR (default 1: Euler profile 12-09, RTF 0.41 / 0.24 / 0.17 per
# instance at 1 / 2 / 3 per GPU, the GPU busy with the hidden viewport's rendering);
# tasks on one node get distinct ROS domain ranges. All tasks write into the same out dir (distinct config/seed runs).
# Env: GPUS (1), NSHARDS (= GPUS) / ARRAY (0-(GPUS-1)): rerun selected shards, e.g. ARRAY=0 NSHARDS=6, GPU_TYPE (default any
#      RT-capable type, A100 nodes excluded; e.g. nvidia_geforce_rtx_3090 to pin one type), CPUS (6), PAR (1 instance per
#      task), MEM_PER_CPU (2731M = 16 GB at 6 CPUs), SHARD_BY (seed | run),
#      NO_RENDER (1: no viewport rendering; 0 = render), TIME (03:00:00), EXCLUDE (nodes to avoid, e.g. eu-lo-g3-059: GPU device lost / ECC + wrong FP64 results 2026-11-26), SIF ($SCRATCH/isaac_build/isaac_euler.sif).
# Results: $SCRATCH/isaac_runs/NAME (fetch: rsync euler:<that>/ ~/ci_mpc_runs/euler/NAME/).
# The current ci_mpc code is synced to $SCRATCH/isaac_code/ci_mpc and bind-mounted over the image's copy (Python / planner
# changes need no rebuild; C++ controller changes do: build.sh). HOME inside = $SCRATCH/isaac_home (Isaac caches persist).
set -euo pipefail
NAME=$1; shift
ARGS=$(printf ' %q' "$@"); [ $# -eq 0 ] && ARGS=""
HOST=${EULER_HOST:-euler}
# Defaults since 2026-12-09 (user decision after the resource profile, PROGRESS "night, 3"): 1 run per task, 6 CPUs,
# 16 GB, any RT-capable GPU (A100 nodes excluded: no RT cores), <= 3 h (QoS gpuhe/4: per user 996 GB / 346 CPUs / 48 GPUs;
# > 4 h = gpuhe/24: 523 GB / 181 CPUs / 25 GPUs). Old layout: GPU_TYPE=nvidia_geforce_rtx_4090 CPUS=12 PAR=3 MEM_PER_CPU=4G.
# SHARD_BY=run (with GPUS = NSHARDS = number of runs): one (config, seed) run per array task; default = by seed.
GPUS=${GPUS:-1}; NSHARDS=${NSHARDS:-$GPUS}; ARRAY=${ARRAY:-0-$((GPUS - 1))}; GPU_TYPE=${GPU_TYPE-}; CPUS=${CPUS:-6}; PAR=${PAR:-1}; MEM_PER_CPU=${MEM_PER_CPU:-2731M}; TIME=${TIME:-03:00:00}
SHARD_BY=${SHARD_BY:-seed}
# NO_RENDER (default 1 since 2026-12-09, render-off test PROGRESS "night, 5"): headless Isaac without viewport rendering
# (no effect on physics / control; 60 frames per sim-s kept); NO_RENDER=0 restores the rendering viewport
NO_RENDER=${NO_RENDER:-1}; NR_ENV=""; [ "$NO_RENDER" = 1 ] && NR_ENV=" NO_RENDER=1"
# executor + code state of every run (run_config.json; local runs: run_local.py sets the same two)
COMMIT=$(git -C "$(cd "$(dirname "$0")/../../.." && pwd)" rev-parse --short=12 HEAD)
git -C "$(cd "$(dirname "$0")/../../.." && pwd)" diff --quiet HEAD -- ci_mpc_planner scripts/isaac scripts/h1 mujoco_push ci_mpc_msgs || COMMIT="$COMMIT+dirty"
NR_ENV="$NR_ENV S1_EXECUTOR=euler S1_CODE_COMMIT=$COMMIT"
# CONTACT_LOG=1 (opt-in, 2026-12-11): PhysX ground-truth contacts of every object body -> <run dir>/contacts.jsonl
[ "${CONTACT_LOG:-0}" = 1 ] && NR_ENV="$NR_ENV PUSH_CONTACT_LOG=RUNDIR"
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
S=$(ssh "$HOST" 'echo $SCRATCH')
SIF=${SIF:-$S/isaac_build/isaac_euler.sif}
# CODE_DIR (opt-in, default ci_mpc): code dir under $S/isaac_code, e.g. a separate tree for an arm that needs newer code
# while queued batches stay pinned to the shared one (2026-12-02)
CODE=$S/isaac_code/${CODE_DIR:-ci_mpc}
ssh "$HOST" "mkdir -p $S/isaac_code $CODE $S/isaac_runs/$NAME $S/isaac_home"
# *.npz results stay local, but the git-tracked .npz inputs (reach_map_pin.npz, ...) must go: until 2026-12-10 they did
# not, and the planner silently ran without its reach map on Euler
NPZ_INC=$(cd "$ROOT" && git ls-files '*.npz' | grep -v '^docs/' | sed 's|^|--include=/|' | tr '\n' ' ')
rsync -az --delete --exclude .git --exclude __pycache__ --exclude 'mujoco_push/runs' $NPZ_INC \
  --exclude 'mujoco_push/assets' --exclude docs --exclude hardware --exclude '*.mp4' --exclude '*.npz' \
  "$ROOT/" "$HOST:$CODE/"
for f in $(cd "$ROOT" && git ls-files '*.npz' | grep -v '^docs/'); do
  ssh "$HOST" "test -f $CODE/$f" || { echo "run_batch: $f did not reach $CODE"; exit 1; }
done
# scene inputs (pins.json / heldout scenes): straight from the payload / the local runs dir (no in-image seeding)
DATA=${DATA:-$HOME/ci_mpc_runs/euler_isaac/payload/data/ci_mpc_runs}
rsync -az "$DATA/" "$HOST:$S/isaac_runs/data/"
# any GPU type: keep off the A100 nodes (no RT cores for Isaac's renderer); EXCLUDE_A100=0 disables this
if [ -z "$GPU_TYPE" ] && [ "${EXCLUDE_A100:-1}" = 1 ]; then
  A100=$(ssh "$HOST" "sinfo -h -N -o '%N %G'" | awk '/a100/ {print $1}' | sort -u | paste -sd, -)
  [ -n "$A100" ] && EXCLUDE=${EXCLUDE:+$EXCLUDE,}$A100
fi
# bad nodes, always excluded (BAD_NODES= to clear): eu-g3-062 hung every task at container start for 2 h (h1_tune 12-10,
# 11 tasks; already avoided by hand 11-26)
BAD_NODES=${BAD_NODES-eu-g3-062}
[ -n "$BAD_NODES" ] && EXCLUDE=${EXCLUDE:+$EXCLUDE,}$BAD_NODES
# STAGE_SIF=1 (opt-in): copy the 10.9 GB image to node-local \$TMPDIR at job start (apptainer's squashfuse mount of the
# shared copy timed out once in 744 tasks, h1_tune task 47); default: retry the first container start 3x, 30 s apart
STAGE_SIF=${STAGE_SIF:-0}; TMP_LINE=""; [ "$STAGE_SIF" = 1 ] && TMP_LINE="#SBATCH --tmp=16G"
# CTRL_OVERLAY=1 (opt-in): the controller built by build_ctrl.sh ($SCRATCH/isaac_ctrl/install) over the image's copy
# (needed for the S1 stop-and-go runner: /cartesian_impedance_controller/mpc_command_ack)
CTRL_BIND=""; [ "${CTRL_OVERLAY:-0}" = 1 ] && CTRL_BIND="--bind $S/isaac_ctrl/install/cartesian_impedance_control:/opt/franka_ros2_ws/install/cartesian_impedance_control"
EXCL_LINE=""; [ -n "${EXCLUDE:-}" ] && EXCL_LINE="#SBATCH --exclude=$EXCLUDE"
# NO_ARRAY=1 (opt-in, 2026-12-10): a plain job (one task, shard 0/1) instead of an array: Euler ignores the requested GPU
# type for array tasks (11-26, 12-10: a quadro_rtx_6000 request ran on a 4090), so pinned-GPU checks use this
# GPU type: Euler DROPS the type from --gpus=<type>:1 (sacct ReqTRES gres/gpu=1; 12-10: quadro / 4090 requests ran on
# 4090 / 3090) and --gres=gpu:<type>:1 is rejected; a GPU type can only be pinned by NODELIST=<node> (works for the gpu.4h
# nodes, e.g. eu-g3-064 quadro_rtx_6000, eu-lo-g3-028 rtx_2080_ti; NOT for the gpuhe-only 3090 / 4090 nodes)
GPU_LINE="#SBATCH --gpus=${GPU_TYPE:+$GPU_TYPE:}1"
[ -n "${NODELIST:-}" ] && GPU_LINE="$GPU_LINE
#SBATCH --nodelist=$NODELIST"
ARRAY_LINE="#SBATCH --array=$ARRAY"; OUT_PAT="job_%A_%a.out"
[ "${NO_ARRAY:-0}" = 1 ] && { ARRAY_LINE=""; OUT_PAT="job_%j.out"; NSHARDS=1; }
# PY_ENTRY (opt-in, 2026-12-10): run one standalone Isaac script (path relative to ci_mpc, e.g.
# scripts/isaac/collider_probe.py) via isaac_ros.sh --python with "--out <run dir>" + the extra args, instead of
# c3plus_batch (use with NO_ARRAY=1)
RUN_CMD="python3 scripts/isaac/c3plus_batch.py --out $S/isaac_runs/$NAME --parallel $PAR --shard \${SLURM_ARRAY_TASK_ID:-0}/$NSHARDS --shard-by $SHARD_BY --domain-base \$DOMAIN_BASE$ARGS"
[ -n "${PY_ENTRY:-}" ] && RUN_CMD="env -i HOME=\\\$HOME USER=\\\$USER PATH=\\\$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin OMNI_KIT_ACCEPT_EULA=YES ROS_DOMAIN_ID=\\\$DOMAIN_BASE OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 bash scripts/isaac_ros.sh --python /opt/franka_ros2_ws/src/ci_mpc/$PY_ENTRY --out $S/isaac_runs/$NAME$ARGS"
ssh "$HOST" bash -s <<EOS
cat > $S/isaac_runs/$NAME/job.sbatch <<'EOJ'
#!/bin/bash
#SBATCH --job-name=isaac_$NAME
$ARRAY_LINE
$GPU_LINE
#SBATCH --cpus-per-task=$CPUS
#SBATCH --mem-per-cpu=$MEM_PER_CPU
#SBATCH --time=$TIME
#SBATCH --output=$S/isaac_runs/$NAME/$OUT_PAT
$EXCL_LINE
$TMP_LINE
set -euo pipefail
# same BLAS kernels on every machine (user 2026-12-10): without it numpy's OpenBLAS picks AVX-512 kernels on Euler's AMD
# nodes and even the OSQP path differs from the workstation; apptainer passes the host environment into the container
export OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1   # + 1 BLAS / OpenMP thread per process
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
L_SIF=$SIF
if [ "$STAGE_SIF" = 1 ]; then cp $SIF \$TMPDIR/isaac_euler.sif && L_SIF=\$TMPDIR/isaac_euler.sif || echo "SIF staging failed, shared copy"; fi
K=""
for i in 1 2 3; do K=\$(apptainer exec \$L_SIF cat /opt/kit_dir) && break; echo "container start failed (try \$i)"; sleep 30; done
[ -n "\$K" ] || { echo "container start failed 3x on \$(hostname)"; exit 1; }
# ROS 2 DDS discovers peers ACROSS NODES on the cluster network: night_ab 11-25, pass 2's checkers loaded controllers
# into pass 1's simulators on other nodes (same domain ids) -> "Error loading controller", sim never stepped. Hence
# ROS_LOCALHOST_ONLY=1 on both sides (Isaac via the uv wrapper, env -i strips it) + distinct domains on a node:
# ROS domain per PHYSICAL GPU (unique on a node: one task per GPU), offset 100: the array-index scheme (10 + task * 10)
# collided across arrays / with other users on shared nodes (night_ab 11-25: every task-0 run failed to load the
# joint_state_broadcaster on domains 10-12)
GPU_IDX=\${SLURM_JOB_GPUS:-\${SLURM_STEP_GPUS:-\${SLURM_ARRAY_TASK_ID:-0}}}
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
  --bind $CODE:/opt/franka_ros2_ws/src/ci_mpc $CTRL_BIND \
  --bind \$H/kit/cache:\$K/cache --bind \$H/kit/data:\$K/data --bind \$H/kit/logs:\$K/logs \
  --bind $S \
  \$L_SIF bash -c "export ROS_LOCALHOST_ONLY=1$NR_ENV && cd /opt/franka_ros2_ws/src/ci_mpc && $RUN_CMD"
EOJ
sbatch $S/isaac_runs/$NAME/job.sbatch
EOS
