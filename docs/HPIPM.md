# C3+ with HPIPM (`C3Options.qp_solver = "hpipm"`)

Opt-in QP solver for C3+ (gpu-c3, 2026-12-10). Default stays `"osqp"`: the released baseline, the robot and every existing
config are unchanged unless they set the option. Evidence and numbers: `docs/GPU_C3.md` on branch gpu-c3.

## What it is
Same C3+ (scaling, seed_oo, projection weights, ADMM rounds, G schedule, projection, final-QP weights, GetFullSolution,
x_from_rollout, admm_tol); only each round's QP is solved by HPIPM (Riccati interior point) instead of OSQP:
eta substituted out (exact), x_0 eliminated, u / state boxes as bounds. HPIPM solves to tol 1e-8 (stationarity: relative, see below; the exact optimum); OSQP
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

## Reproducibility across CPUs: set OPENBLAS_CORETYPE=Haswell
Euler check 2026-12-10 (job 24328462, AMD EPYC 9654 / Zen 4 with AVX-512, vs the i9-13900K; `third_party/hpipm/bitcheck.py`,
60 C3+ inputs, hashes of every output):

| environment on the Euler node | QP level (pinned binaries alone) | C3+ with hpipm | C3+ with osqp (today's path) |
|---|---|---|---|
| default | 60 / 60 bit-identical | 0 / 60 | 48 / 60 |
| OPENBLAS_CORETYPE=Haswell | 60 / 60 | **60 / 60** | **60 / 60** |
| + numpy AVX-512 dispatch disabled (NPY_DISABLE_CPU_FEATURES) | 60 / 60 | 60 / 60 | 60 / 60 |

The pinned HPIPM / BLASFEO binaries are bit-identical across CPUs by themselves. numpy's bundled OpenBLAS picks its kernels
at run time (AVX-512 kernels on Zen 4), which changes the numpy part of C3+ (scaling, LCS assembly, stage costs) in the last
bits; this already affects the released OSQP path (12 / 60 solves differ between Euler and the workstation). Setting
**OPENBLAS_CORETYPE=Haswell** in the environment before Python starts (it must be set before numpy is imported, so in the
launch scripts: Euler run_batch / job scripts, the vec C3+ pool, local runners) makes every level bit-identical. It changes
nothing on the workstation (no AVX-512 there; local hashes identical with and without it).

## Results that justify it (replays of PDGc3pR1844s04 s0 / s1 / s2, corrected tip; gpu-c3 docs/GPU_C3.md has the details)
- Same QPs, identical inputs (16252 C3+ solves, s 0.4): HPIPM = the exact QP optimum (tight OSQP: path max 3e-6 mm); OSQP C3+
  differs from it by its eps 1e-5 error (path p99 0.045 mm, max 0.074 mm); projection decisions identical in all solves; best
  candidate identical in all 3073 multi-candidate replans.
- Closed loop (each solver drives the controller with its own plans), s 0.4: decisions (mode, switch reason, crossing,
  candidate tags, progress counter, best candidate) identical in **3226 / 3226** replans; every QP solved by HPIPM (robust mode
  for 3 of ~65k QPs, the OSQP stage never used).
- c3.scale_fixed 0.043 (robot): HPIPM = exact optimum (path max 1.5e-5 mm); **OSQP C3+ is off by up to 2.6 mm** with other
  projection decisions in 6 / 2531 solves (s1).
- Heuristic scale s = ||A|| / ||D|| (scale_fixed 0, 8.7e-4 for the pin): OSQP falsely declares the "curr" candidate's QP
  infeasible in 146 / 474 replans (31 %); HPIPM solves all of them. With curr = inf the controller never switches
  ("curr > best + f curr" is inf > inf = False), so the two solvers' closed loops part at the first replan where HPIPM's curr
  is costlier than the best sample (s1: 363 / 474 replans identical up to then).
- Speed per full replan (serial, C3+ + ranking rollouts + logic): 1.8-2.3x at s 0.4 (e.g. 194 -> 108 ms), 3.3x at the heuristic
  s (332 -> 100 ms). C3+ ~20-25 ms per replan instead of 120-260 ms; the Lemke ranking rollouts (~60-70 ms) are now the largest part.
- Stationarity tolerance: HPIPM's stationarity residual is absolute; the final QP (pusher pair x1000, G x rho^rounds) has
  Hessian diagonals up to ~4e9, where an absolute 1e-8 is below the FP64 floor. Hence tol_stat = max(1e-8, 1e-14 x max|diag H|).

## References
Bibliographic details checked on 2026-12-10 against the arXiv abstract pages (authors, titles, versions, comments) and the
Crossref records of the DOIs (venue, volume, issue, pages, year); publisher pages (Elsevier, ACM, Springer, IEEE) refused
automated access. BibTeX: `docs/gpu_c3_refs.bib` (copy into the paper's refs.bib). "Taken" = what the gpu-c3 workstream used from the work. For the three GPU
papers, the "taken" lines restate the user's literature check (2026-12-10); I verified their bibliographic details, not
their content.

1. **G. Frison, M. Diehl.** HPIPM: a high-performance quadratic programming framework for model predictive control.
   *IFAC-PapersOnLine* 53(2):6563–6569, 2020. doi:10.1016/j.ifacol.2020.12.073. arXiv:2003.02547.
   Taken: the solver we switch to (qp_solver hpipm): the OCP-QP interface (stage-wise dynamics, input / state bounds,
   stage 0 without state), the Riccati-based IPM and its speed / balance / robust modes, its tolerances (stationarity is an
   absolute tolerance; our relative stationarity tolerance for the final QP follows from that).
2. **G. Frison, D. Kouzoupis, T. Sartor, A. Zanelli, M. Diehl.** BLASFEO: basic linear algebra subroutines for embedded
   optimization. *ACM Transactions on Mathematical Software* 44(4):1–30, 2018. doi:10.1145/3210754. arXiv:1704.02457.
   Taken: HPIPM's linear algebra; its kernels are selected by a compile-time target (here X64_INTEL_HASWELL), with no
   runtime CPU dispatch. That is what lets one pinned binary give identical results on every CPU.
3. **B. Stellato, G. Banjac, P. Goulart, A. Bemporad, S. Boyd.** OSQP: an operator splitting solver for quadratic
   programs. *Mathematical Programming Computation* 12(4):637–672, 2020. doi:10.1007/s12532-020-00179-2. arXiv:1711.08013.
   Taken: the current C3+ solver and the reference of every comparison; its ADMM iteration (rho / sigma / alpha,
   adaptive rho, termination checks, warm start, Ruiz scaling) for the batched-replica design and the speed prototype; its
   eps 1e-5 stopping explains why HPIPM / PIQP plans differ from today's by OSQP's tolerance error; its infeasibility
   detection explains the false "primal infeasible" flags under the heuristic LCS scale.
4. **R. Schwan, D. Kuhn, C. N. Jones.** Exploiting multistage optimization structure in proximal solvers.
   arXiv:2503.12664, 2025 (v2, 8 Sep 2025).
   Taken: PIQP's multistage KKT backend (`sparse_multistage`), benchmarked as the alternative structure-exploiting solver
   (2.9x less solver time than OSQP, 0 failures; slower than HPIPM).
5. **A. Du, E. Adabag, G. Bravo-Palacios, B. Plancher.** GATO: GPU-accelerated and batched trajectory optimization for
   scalable edge model predictive control. arXiv:2510.07625, 2025 (arXiv comment: accepted to ICRA 2026).
   Taken (user's summary): batched GPU solvers that beat the CPU keep each problem on chip (one thread block per problem,
   Schur-complement PCG with a block-tridiagonal preconditioner). Our 725-variable, cond ~1e8 FP64 QP does not fit that.
6. **E. Adabag, M. Atal, W. Gerard, B. Plancher.** MPCGPU: real-time nonlinear model predictive control through
   preconditioned conjugate gradient on the GPU. *2024 IEEE International Conference on Robotics and Automation (ICRA)*,
   pp. 9787–9794, 2024. doi:10.1109/ICRA57147.2024.10611212. arXiv:2309.08079.
   Taken (user's summary): the same on-chip, PCG-based GPU design as GATO.
7. **A. L. Bishop, J. Z. Zhang, S. Gurumurthy, K. Tracy, Z. Manchester.** ReLU-QP: a GPU-accelerated quadratic programming
   solver for model-predictive control. *2024 IEEE International Conference on Robotics and Automation (ICRA)*,
   pp. 13285–13292, 2024. doi:10.1109/ICRA57147.2024.10611249. arXiv:2311.18056.
   Taken (user's summary): its speed comes from precomputing the KKT inverse once for a fixed problem. That does not
   carry over to C3+, where every candidate has its own LCS (and G changes in every ADMM round).
