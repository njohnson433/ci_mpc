# C3+ with HPIPM (`C3Options.qp_solver = "hpipm"`)

Opt-in QP solver for C3+ (gpu-c3, 2026-12-10). Default stays `"osqp"`: the released baseline, the robot and every existing
config are unchanged unless they set the option. Evidence and numbers: `docs/GPU_C3.md` on branch gpu-c3.

## What it is
Same C3+ (scaling, seed_oo, projection weights, ADMM rounds, G schedule, projection, final-QP weights, GetFullSolution,
x_from_rollout, admm_tol); only each round's QP is solved by HPIPM (Riccati interior point) instead of OSQP:
eta substituted out (exact), x_0 eliminated, u / state boxes as bounds. HPIPM solves to tol 1e-8 (the exact optimum); OSQP
stops at eps 1e-5. Per QP: HPIPM balance -> HPIPM robust -> OSQP (configured settings) -> C3's fallback plan.
Code: `ci_mpc_planner/ci_mpc_planner/c3plus/c3plus_hpipm.py` (solver), `hpipm_lib.py` (ctypes binding + loader of the pinned
binaries), `hpipm_dist/` (binaries + MANIFEST), the 9-line hook in `c3plus.py` (`qp_solver` field + dispatch), `setup.py`
package_data. Build tools: `third_party/hpipm/`.
Not supported (raises NotImplementedError): face_slab / slab, final_eq, ground_dissipative, lam_nonneg, lam_off_gap, scale_vec.

## How to select it
- push_c3plus / c3plus_batch / runners: `--set c3.qp_solver=hpipm`
- s1_planner.C3Planner (cfg dict): `cfg["over"]["c3"]["qp_solver"] = "hpipm"` (goes to `C3Options(**cfg["over"]["c3"])`).
  No change to s1_episode.py or s1_planner.py.
- Process pools: the option travels with C3Options to the eval workers; each process loads the libraries once.

## Binaries (reproducibility)
- One fixed target, never auto-detected: BLASFEO `X64_INTEL_HASWELL` (AVX2 + FMA) and HPIPM `AVX`, -O2, pinned commits
  (BLASFEO 1fe2654, HPIPM 802bbac). Runs on every Euler CPU node (AMD EPYC 7742 / 7H12 / 7763 / 9654), the GPU nodes' hosts
  and the i9-13900K. glibc >= 2.14. libhpipm finds libblasfeo through RUNPATH $ORIGIN (no LD_LIBRARY_PATH needed).
- The tarball in `hpipm_dist/` is what every machine loads: `hpipm_lib` unpacks it once into
  `${XDG_CACHE_HOME:-~/.cache}/ci_mpc_hpipm/<sha12>/` (or the temp dir if that is not writable) and refuses libraries whose
  sha256 differs from `hpipm_dist/MANIFEST`. `CI_MPC_HPIPM_LIBDIR` points at an already unpacked copy (still verified).
- Rebuild only to change versions / flags: `third_party/hpipm/build.sh` (writes the tarball + MANIFEST into hpipm_dist/),
  commit both together, then re-run the bit-identity check:
  `PYTHONPATH=ci_mpc_planner python3 third_party/hpipm/bitcheck.py run <inputs.npz>` here and
  `third_party/hpipm/euler_bitcheck.sh <inputs.npz>` on an Euler node; the hashes must agree.

## Results that justify it (replays of PDGc3pR1844s04 s0 / s1 / s2, corrected tip; gpu-c3)
- Plans: differences to OSQP C3+ = OSQP's own tolerance error: pusher path p99 0.045 mm, max 0.074 mm; projection decisions
  identical in all 16252 solves; best candidate identical in all 3073 multi-candidate replans.
- Closed loop over the replays (the controller driven by each solver's own plans): decisions (mode, switch reason,
  crossing, candidate tags, progress counter, best candidate) identical in every replan; see GPU_C3.md for the counts.
- Speed: C3+ ~6x less time per solve; a full replan (C3+ + ranking rollouts + logic) ~2x faster; the Lemke ranking
  rollouts are then the largest part.
