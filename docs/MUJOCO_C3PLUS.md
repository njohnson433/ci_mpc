# MuJoCo FR3 + Push Anything C3+ simulation (`mujoco_push/`)

Self-contained Python reimplementation of the **Push Anything** controller (Bui et al. 2026,
`docs/research/push_anything_ci_mpc.pdf`): sampling-based CI-MPC with **C3+**, here on the FR3 in MuJoCo.
It needs no ROS and no Isaac. It is separate from the stage A/B peg pipeline and is planar pushing only.

## Setup

```bash
python3 -m venv ~/venvs/mjc3
~/venvs/mjc3/bin/pip install mujoco numpy scipy osqp matplotlib imageio imageio-ffmpeg   # mujoco 3.17.0, osqp 1.1.3
mujoco_push/fetch_assets.sh          # MuJoCo Menagerie franka_fr3 (57 MB, git-ignored)
cd mujoco_push && ~/venvs/mjc3/bin/python test_lcs_c3.py      # LCS / C3+ checks -> ALL OK
```

## Run

```bash
cd mujoco_push
~/venvs/mjc3/bin/python run.py --object T --goals 3 --viewer --realtime   # interactive viewer
~/venvs/mjc3/bin/python run.py --object box --goals 5 --video runs/box.mp4 # offscreen video (GLFW; EGL fails here)
```

- Objects: `box`, `rect`, `cylinder`, `T` (Push-T), `L`.
- Model mismatch: `--plan-mu-ground`, `--plan-mass`.
- Latency: `--latency` (a new plan takes effect this many sim seconds later).
- Ablations: `--N`, `--admm`, `--samples`, `--no-ff`.
- Logs: `runs/<obj>_s<seed>/{summary.json,log.jsonl}`.

## What maps to what

| Push Anything / dairlib | here |
|---|---|
| Franka + spherical EE, OSC (Kp 200 / Kd 20, rot 800 / 40, accel ±10) | `scene.py`: Menagerie FR3 with torque motors (±87 / ±12 Nm) and a 19.5 mm sphere on a 10 cm rod. `osc.py`: task-space inverse dynamics + nullspace posture + feed-forward force J^T(u − m_ee g). |
| LCS: EE point mass 0.057 kg + object, Anitescu, 2 friction directions, 1 EE-object + 3 object-ground pairs (n_x 19, n_λ 20) | `lcs.py` (`LCSFactory.build`). Analytic primitive geometry instead of meshes. The 3 ground points are picked to maximize the COM's margin inside the support triangle. |
| C3+: η slack, closed-form projection (eq. 12), 3 ADMM rounds + final QP, ρ×3, G λ 0.4 / η 0.2, U λ:η 1000:1, final ×1000 on EE contact | `c3plus.py`: sparse OSQP, assembled once per LCS. |
| Costs `sampling_c3plus_options.yaml` (w_Q 80 / 50 position phase, quaternion Hessian ×1000 after < 5 cm, R 10·[0.01, 0.01, 1]) | `controller.py` `ControllerParams` |
| Sample cost type 5: PD (Kp 100/100/50, Kd 0.5) + ff rollout on a dt/4 LCS, object terms only | `SamplingC3._rollout_cost` (Lemke LCP per fine step) |
| Sampling 7: side-face point + 3.5 cm along the normal at pushing height, rejected < 2.7 cm. C3 mode: current + 4 + best buffer. Repos: current + target + 3. | `_sample_point`, buffer of 200 pruned at 4 mm / 0.05 rad, unsuccessful buffer of 10 |
| Switching: C3→repos if best < 0.4 curr or < 50 % config-cost drop over 16 loops; repos target kept unless new < 0.3×; repos→C3 at target (finished cost 1e9) | `SamplingC3.step` |
| Reposition type 3: PWL lift (7.74 cm) – move – lower at 0.18 m/s | `_repos_path` |
| Lookahead goal 0.15 m / 2 rad, success 2 cm / 0.1 rad | `_goal_state`, `at_goal` |

### Not reproduced, or different
- `scale_lcs` is not reproduced, so the weights carry over approximately (same caveat as the LCS sandbox).
- The C3 core (`DAIRLab/c3`) is not in the dairlib clone. ADMM details are from the paper plus the sandbox reading:
  G·ρ_scale^i per round, scaled dual divided by ρ_scale, λ ≥ 0 and η ≥ 0 kept as QP bounds.
- `use_predicted_x0` is off. The runner is lockstep (zero latency) unless `--latency` is set.
- The sim object, table and pusher contacts are MuJoCo soft contacts (elliptic cones, impratio 10). Joint friction
  is the Menagerie frictionloss (1.14 / 0.76 / 0.44 / 0.25 Nm), uncompensated by default.
- Multi-object, walls, and mesh objects are not implemented yet.

## Results
See `docs/PROGRESS.md` (entries "MuJoCo C3+").
