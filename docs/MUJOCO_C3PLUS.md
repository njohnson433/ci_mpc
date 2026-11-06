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
| LCS: EE point mass 0.057 kg + object, Anitescu, 2 friction directions, 1 EE-object + 3 object-ground pairs (n_x 19, n_λ 16; push_t C3 LCS `[0, 1, 3, 0]`. Their rollout-cost LCS `[0, 2, 3, 0]` has 2 EE-object pairs, n_λ 20) | `lcs.py` (`LCSFactory.build`). Analytic primitive geometry instead of meshes. The 3 ground points are picked to maximize the COM's margin inside the support triangle. |
| C3+: η slack, closed-form projection (eq. 12), 3 ADMM rounds + final QP, ρ×3, G λ 0.4 / η 0.2, U λ:η 1000:1, final ×1000 on EE contact | `c3plus.py`: sparse OSQP, assembled once per LCS. |
| Costs `sampling_c3plus_options.yaml` (w_Q 80 / 50 position phase, quaternion Hessian ×1000 after < 5 cm, R 10·[0.01, 0.01, 1]) | `controller.py` `ControllerParams` |
| Sample cost type 5: PD (Kp 100/100/50, Kd 0.5) + ff rollout on a dt/4 LCS, object terms only | `SamplingC3._rollout_cost` (Lemke LCP per fine step) |
| Sampling 7: side-face point + 3.5 cm along the normal at pushing height, rejected < 2.7 cm. C3 mode: current + 4 + best buffer. Repos: current + target + 3. | `_sample_point`, buffer of 200 pruned at 4 mm / 0.05 rad, unsuccessful buffer of 10 |
| Switching: C3→repos if best < 0.4 curr or < 50 % config-cost drop over 16 loops; repos target kept unless new < 0.3×; repos→C3 at target (finished cost 1e9) | `SamplingC3.step` |
| Reposition type 3: PWL lift (7.74 cm) – move – lower at 0.18 m/s | `_repos_path` |
| Lookahead goal 0.15 m / 2 rad, success 2 cm / 0.1 rad | `_goal_state`, `at_goal` |

### Sources and what is exact (2026-11-03, second pass)
Ported from the code, not only the paper:
- `DAIRLab/dairlib` branch `push_anything_dev`: `examples/sampling_c3/anything/parameters/*.yaml`,
  `systems/controllers/sampling_based_c3_controller.cc`, `generate_samples.cc`, `reposition.cc`, `goal_generator.cc`.
- `DAIRLab/c3` at **5c08cb2**, the commit dairlib pins in `MODULE.bazel`:
  - `core/c3.cc` / `core/c3_plus.cc`: ADMM, projection, final QP;
  - `core/lcs.cc`: scale_lcs, regularized Lemke;
  - `multibody/lcs_factory.cc`: Anitescu LCS;
  - `core/traj_eval.cc`: PD rollout;
  - `systems/common/quaternion_error_hessian.cc`.

The C3 core is not in the dairlib tree; it comes from the separate `DAIRLab/c3` repo. The first version (before
this pass) approximated it, which caused these differences, now fixed:
- **QP bounds:** removed λ ≥ 0 / η ≥ 0 from the QP (C3 has none).
- **scale_lcs:** added, with s = ‖A‖/‖D‖ (D·s, E/s, c/s, H/s, λ·s on output).
- **Final QP:** targets δ, not δ − w. ×1000 goes on λ_j if δλ_j = 0, else on η_j.
- **Projection:** strict tie-break.
- **OSQP:** dairlib settings (ρ 0.1, ε 1e-5, 2000 iterations, no polishing).
- **Quaternion kinematics:** Drake LCS keeps N(q₀) fixed (no ∂N/∂q term).
- **Controller model:** Push Anything models every object as 1 kg with I = diag(0.003, 0.003, 0.006), while their
  sim objects are 0.05 kg. μ is 0.42 (EE-object) and 0.46 (object-ground) from `mu_per_pair_type`.
  **Default here (user decision 2026-11-03, start simple):** the controller knows the object exactly. Mass and
  μ equal the sim truth, and the inertia is computed from the geometry (it matches MuJoCo's). Sim objects are
  0.05 kg as in their sim. `--pa-model` restores their 1 kg model; `--plan-mass` / `--plan-mu-*` inject model
  error.
- **Sample cost:** rollout on the full solution (final-QP x, last-projection u and λ), knots held (ZOH), cost on
  the N+1 coarse knots including x₀.
- **Quaternion cost:** Hessian of (2·atan2(‖vec(q⊗r*)‖, q·r))², with c3's small-angle branch.
- **Goal:** 3D lookahead ≤ 15 cm, axis-angle orientation lookahead ≤ 2 rad with axis hysteresis 0.4.
  EE target = object + 6 cm.
- **Heights:** dairlib's table top is at z = −0.029, so z_height 0.002 is a 31 mm pusher-centre height here.
  PWL height 0.1064 m; workspace limits shifted the same way and applied to EE and object xyz.
- **Output:** N knots x_sol[0..N−1] at t + filtered solve time + i·dt, first-order hold for position and
  force, predicted x₀ clamped as in `ResolvePredictedEEState`. `--async` runs this in real time with the measured
  Python solve time; the default lockstep run has solve time 0.

### Deliberate deviation: ADMM penalty G × 0.1 (`--g-scale`, default 0.1; 1.0 = Push Anything)
With PA's G (λ 0.4, η 0.2, ρ ×3 per round) the T froze 2.5–5 cm from the goal. Near the goal every sample
scored the "stand still" cost, and the plan drove the pusher to contact and stopped there. The isolated
reproduction (T 2.5 cm from its goal, pusher behind) gives pusher +15.2 mm, T −0.0 mm with PA's G; with G × 0.1
the pusher moves +20.7 mm and the T +6.9 mm. 10 ADMM rounds make the QP fail instead (ρ·3¹⁰). This is the same
lock the LCS sandbox found on 2026-11-01 (driver: the starting ρ).

T, 3 seeds × 3 random goals, exact object model, 0.05 kg:

| G scale | goals | mean time |
|---|---|---|
| 1 | 1/9 | |
| 0.3 | 9/9 | 36.1 s |
| 0.1 | 9/9 | 22.9 s |
| 0.03 | 9/9 | 22.6 s |

Plateau 0.03–0.1. At 0.1: rect 3/3, box 3/3, L 2/3, cylinder 2/3; T `--async` 6/9.

### `--preset pusht`: Push Anything's own Push-T configuration
From dairlib `examples/sampling_c3/push_t/parameters` and `urdf/push_t.sdf`. The paper's 26.9 s Push-T number
comes from this set, not from `anything/`. Heights are shifted +0.029 m to our table.
- **T:** 2 × (0.16 × 0.04 × 0.04 m), 1 kg. The controller model is the same object.
- **μ:** 0.42 (pusher–T) and 0.46 (T–table), sim = model.
- **C3+:** N 10. Pose phase w_G 0.18 / w_R 6; position phase w_G 0.2 / w_R 10. G scale 1 (their value).
- **Switching:** progress window 35 loops; samples 5 (C3) / 4 (repos); unsuccessful buffer 20 / 2 cm.
- **Sampling:** strategy 4, "random on perimeter" (grid x [−0.12, 0.08], y [−0.08, 0.08], 2 cm surface
  clearance).
- **Heights:** pusher 25 mm, PWL 0.089 m, no "EE near z" check before C3.
- **Goals:** x U(0.50, 0.51); y ±0.3 first, then 0.2 m from the previous goal; yaw = previous goal yaw +
  U(π/2, 3π/2). Start: T at (0.5, 0), yaw 0. Timeout 120 s.
- **Not reproduced:** 2 pusher–T pairs in the rollout-cost LCS (`num_contacts_index_for_cost` 1).

### Still different
- **Geometry:** analytic primitives instead of convex mesh pieces. The 3 ground-contact points are chosen per
  object (dairlib hand-places 3 r = 1 mm spheres per letter).
- **Simulator:** MuJoCo soft contacts instead of Drake. The arm is the Menagerie FR3 with joint friction, not
  their Panda.
- **OSC (default `--osc dairlib`):** port of dairlib `OperationalSpaceControl` as configured in
  `franka_osc_controller.cc` / `osc_params.yaml`:
  - QP over (dv, u) with M dv + bias = u and effort limits;
  - EE position task (Kp 200, Kd 20, W 1, ÿ clamped ±10 per axis);
  - EE orientation task to a fixed target (Kp 800, Kd 40, W 10);
  - joint 2 held at 1.1 (Kp 200, Kd 10, W 1);
  - acceleration cost 1e-7, input cost 0.
  - **Their force feedforward does nothing:** `SolveQp` passes an empty external-force list to
    `UpdateDynamics`, so λₑ never enters the dynamics and the C3 force knots don't change the torques. The port
    has no force feedforward.
  - The start pose is IK from their `q_init_franka` with joint 2 locked at 1.1. Seeding from the Menagerie home
    pose gives joint 2 ≈ 0.03 (joints 1 and 3 coaxial), and the 7-task OSC then chatters at the torque limits.
  - J̇v comes from a backward difference of J. The QP is solved in closed form when the torque limits are
    inactive, otherwise by OSQP.
  - **Logs:** each run writes `runs/<obj>_s<seed>/summary.json` and `log.jsonl` (one line per replan: mode, pusher
  and object pose, errors, costs, switch reason). `--trace` adds `trace.npz` at 1 kHz (pusher pos / vel, OSC
  target, mode, torques, object pose); `--max-time` stops early.
- **Fix 2026-11-03, "pusher bounces while lowering":** the 1 kHz trace showed the OSC tracking its target within
  ~1 mm while the target itself bounced (73 → 80 → 70 mm). Each reposition path was anchored at the measured
  pusher. Tracking errors (1–2 mm per loop, −x during descent) piled up to 8–10 mm of xy drift, which crossed
  dairlib's 8 mm straight-line / lift-move-lower switch back and forth. dairlib anchors at the previous plan
  (`use_predicted_x0_c3/_repos: true`, clamp ±2·dt²); my lockstep runs had dt = 0, which disabled that. Lockstep
  now uses nominal dt 0.07 s, and the prediction applies in repos mode too. Descent becomes monotonic and a
  reposition takes ~2.1 s instead of 2.5–3.5 s.

- `--osc simple` keeps my earlier task-space inverse dynamics with J^T(u − m g) feedforward.
- **Solve speed:** Python takes about 110 ms per loop for 5–6 samples, sequentially. They run C++ at 14 Hz with
  5 threads.
- **Not implemented:** multi-object, walls.

## Results
See `docs/PROGRESS.md` (entries "MuJoCo C3+").
