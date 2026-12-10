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
Supported since 4850894 (PDS2 / robot config pinpush_1706, which sets all three): lam_nonneg, lam_off_gap, ground_dissipative
(see "PDS2 options" below). Not supported (raises NotImplementedError): face_slab / slab, final_eq, scale_vec.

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

## PDS2 options (lam_nonneg, lam_off_gap, ground_dissipative), 2026-12-10
What each changes in C3Plus.solve's OSQP QP, and its HPIPM form (`c3plus_hpipm.py`; the OSQP path is unchanged):

| option | OSQP QP (c3plus.py) | HPIPM OCP QP |
|---|---|---|
| lam_nonneg | box rows lam >= 0 at every knot | input lower bounds on the lam entries of v_k = (u_k, lam_k); upper bound masked (HPIPM d_mask) |
| lam_off_gap g | object-object / -obstacle pairs with phi > g: lam = 0 (box rows lo = hi = 0) | those lam columns of D and F zeroed: the entries are decoupled from dynamics and eta (only their own consensus cost is left, +1 on the Hessian diagonal) and set to 0 in the solution. Exactly the OSQP QP with lam_off = 0, without equal bounds (which stall an IPM) |
| ground_dissipative | (1) table-friction edges lam >= 0; (2) per (knot, table pair) row sum_j lam_j (t_j . s_hat) <= 0, inactive (u = +inf) until judged on a round's plan, then kept with that round's coefficients for the later rounds and the final QP | (1) input lower bounds; (2) one HPIPM general constraint per (knot, table pair) on v_k (D row, C = 0), ug = 0 with ug_mask 0 until judged, same judging code / order / thresholds (diss_v_min) |

**Exact zeros at active bounds (SNAP).** C3+ reads exact zeros: the final QP puts final_scaling (x1000) on lam iff the
projected delta_lam == 0 (final_idx = the pusher pair), and the projection keeps max(lam + w, 0). With lam >= 0 the pusher's
lam sits on its bound in many knots; the exact optimum has lam = 0 there, an interior-point method returns ~1e-14, OSQP
(eps 1e-5) returns +-1e-6, tight OSQP +-1e-23. Which side of 0 the noise lands on decides the final weights and moves the
plan by mm (S1 replays with the PDS2 options: today's OSQP vs exact up to 33 mm). HPIPM therefore sets every lam whose lower
bound is active (bound multiplier > slack, HPIPM's own active-set signal) to exactly 0. The exact reference below = tight
OSQP (eps 1e-10, polish) with projection inputs |lam + w| < 1e-12 rounded to 0. This knife edge is in C3+ itself (today's
OSQP path has it too); a tolerance in the delta == 0 test would remove it but changes the OSQP path, so it is not done here.

**Validation on the PDS2 planner calls** (sg_calls3: PDS2pK4Diag = heuristic scale, 1256 cycles / 8 attempts; PDS2s013K4Diag
= s 0.13, 330 cycles / 4 attempts; 2 neighbours in the model, N 7, ADMM 3). Source: the owner session's
`/tmp/claude-1003/-home-njohnson-franka-ros2-ws-src/4881d0c6-cc3a-48d7-9231-dd5862b387a5/scratchpad/calls3/` (temporary), copied
to `~/ci_mpc_runs/pds2_calls/sg_calls3/` (14 files, sha256 identical to the source, `SHA256SUMS` there). Tool:
gpu-c3 `c3plus_gpu/pds2_check.py` + `pds2_analyze.py` on perception-3b 801a682 + this branch: requests replayed in order
through s1_planner.C3Planner (serial), and at every cycle the SAME planner state planned by three branches with the fixed
switch rule (cp.switch_on_infeasible): osqp (today), hpipm, exact (every 5th cycle). Outputs `~/ci_mpc_runs/gpu_c3/pds2/`.

| | PDS2s013 (s 0.13) | PDS2p (heuristic s) |
|---|---|---|
| C3+ solves (osqp / hpipm; exact) | 1759; 360 | 6707; 1350 |
| failed C3+ solves osqp / hpipm / exact | 0 / 0 / 0 | **1292 (19 %, mostly "curr")** / 1 / 1 (a) |
| HPIPM stages used | 7035 balance, 1 robust | 26824 balance, 3 robust, 1 failed (OSQP fallback failed too) |
| hpipm vs exact: pusher path p50 / p99 / max | 1e-6 / 6e-4 / 1.96 mm (b) | 0 / 0.005 / 0.099 mm |
| osqp vs exact: pusher path p50 / p99 / max | 0.004 / 4.9 / 9.9 mm (69 solves > 1 mm) | 0.17 / 1.0 / 1.7 mm |
| hpipm vs exact: U max, final cost rel. p99 | 0.023, 4e-6 | 0.0016, 4e-5 |
| projection decisions same: hpipm / osqp vs exact | 99.7 % / 91.4 % | 99.6 % / 2.7 % |
| controller decision (best candidate, mode, reason, repos target) hpipm = exact | **68 / 68** | **253 / 253** |
| same, osqp = exact | 68 / 68 | 193 / 253 (c) |
| executed plan hpipm vs exact, max | 3e-5 mm | 0.0013 mm |
| per QP p50 / p99, osqp -> hpipm | 13.7 / 62.8 -> 2.6 / 6.8 ms | 59.1 / 129 -> 3.9 / 11.8 ms |
| per C3+ solve p50 / p99 | 90 / 202 -> 14.7 / 35.9 ms | 232 / 522 -> 19.8 / 55.0 ms |
| per replan (serial, all candidates + ranking) p50 / p99 | 519 / 983 -> 105 / 264 ms (4.9x) | 1319 / 2589 -> 129 / 330 ms (10x) |

(a) hpipm: one "curr" QP where balance, robust and the OSQP fallback all failed; today's OSQP failed that candidate too.
exact: tight OSQP hit 200k iterations on one final QP that HPIPM solved. (b) one solve: HPIPM and today's OSQP agree
(1.962 / 1.964 mm from exact); the exact reference took the other final weight (the knife edge above); no decision changed.
(c) today's OSQP falsely fails the curr candidate (curr = inf); with the fixed switch rule that now switches to repos
("cheaper sample") where the exact C3+ keeps pushing: 60 of 253 decisions differ, executed plans up to 36 mm apart.
Timing: serial, one core each, nice 19, workstation load 54 at the start (other sessions) and 11-14 at the end: absolute
times are pessimistic, the ratios hold. Replay fidelity: the replay reproduces the logged plans exactly (0.0 mm) up to a
cycle where the run's planner state is not in the PlanRequest (s013 s0_a2 from cycle 4, s0_a3 from 8; PDS2p similar; the
same with a 4-worker pool, so not serial vs pool; probably runner-side state such as the close_gap hold). All branches
plan from the same state at every cycle, so the comparison holds on all cycles; on the reproduced cycles alone
(s013 67, PDS2p 268) the results are the same (hpipm = exact in 15 / 15 and 56 / 56 decisions).
Bit-identity after this change (third_party/hpipm/bitcheck.py, 60 inputs, OPENBLAS_CORETYPE=Haswell): qp, c3_hpipm and
c3_osqp hashes identical to 191c0a6 (60 / 60 each); the bitcheck inputs do not use the PDS2 options.

## c3.final_zero_tol (our config family; default 0 = released test, bit-identical), 2026-12-10
The final QP puts final_scaling on lam_j (pusher pair) iff the projected delta_lam_j == 0. With final_zero_tol > 0 that
test becomes delta_lam_j <= final_zero_tol x max |delta_lam| (all knots and contact indices of this solve, scaled units):
relative to the plan's own force scale, independent of the solver and of s. `c3plus.final_lam_zero`, used by both QP paths.
**Proposed value 1e-4, enabled in PDS2 (`--set c3.final_zero_tol=0.0001`), off in released configs.** Commit 84ed0d8,
test `ci_mpc_planner/test/test_final_zero_tol.py` (4 real S1 inputs with the PDS2 options in `test/data/`).
OSQP path with the default: bitcheck 60 / 60 identical at all three levels.

Choice of the value (pusher delta_lam / max |delta_lam|, per solver):
- S1 replays (s 0.4, PDS2 options, 4284 entries): rounding residue <= 4.9e-6 (today's OSQP; HPIPM / exact: 0), smallest real
  force 5.6e-3 -> any value in [1e-5, 5e-3] separates them.
- PDS2s013 (s 0.13): today's OSQP residue up to 6.8e-5 (its absolute eps 1e-5 over a smaller force scale), smallest real
  ~1.2e-4 (exact: residue <= 2e-12, real >= 1.9e-4). Mismatches of today's OSQP vs exact final weights (entries whose
  projection decision agrees, of 10073): tol 3e-5: 6, **1e-4: 3**, 1.5e-4: 3, 2e-4: 4, 3e-4: 5, 1e-3: 4. HPIPM: 0 at every value.
- PDS2p (heuristic s): no gap for any solver (pusher delta_lam spans 1e-5 ... 1e-3 of max continuously); HPIPM and exact still
  agree in every entry (same values to ~1e-10). Today's OSQP mismatches 6-9 % of the entries at every value (3e-5: 1477,
  1e-4: 1692, 1e-3: 2169 of 24439): its deltas are not accurate at this scale (projection decisions match exact in 2.7 %).

Results with 1e-4 (exact = tight OSQP WITHOUT any rounding now; before = previous section, exact rounded |lam + w| < 1e-12):

| | before | with final_zero_tol 1e-4 |
|---|---|---|
| S1 (154 solves): HPIPM vs exact path max | 3.8 mm (44 solves > 0.01 mm; vs unrounded tight) | **0.0015 mm**, best candidate 30 / 30 |
| S1: today's OSQP vs exact path p50 / p99 / max | 0.14 / 8.2 / 33.7 mm | 0.003 / 1.4 / 33.7 mm |
| S1 cases rec 58 / 1 / 3: today's OSQP vs exact | 8.2 / 1.0 / 1.8 mm | 0.009 / 0.002 / 0.005 mm |
| S1 rec 25 ("33 mm"): today's OSQP vs exact | 33.7 mm | 33.7 mm (d) |
| PDS2s013: final weights HPIPM = exact | 10079 / 10080 entries | **10080 / 10080** |
| PDS2s013: HPIPM vs exact path max | 1.96 mm (e) | **0.00075 mm** |
| PDS2s013 case s0_a0 c30 cand 1 ("1.96 mm") | HPIPM 1.96, OSQP 1.96 mm from exact | 0.0 / 0.004 mm, same weights |
| PDS2s013: today's OSQP vs exact, solves > 1 mm | 69 (max 9.9 mm) | 2 (2.4, 8.6 mm) (d) |
| PDS2s013: final weights today's OSQP = exact where projection agrees | 10066 / 10073 | 10070 / 10073 |
| PDS2s013 decisions: HPIPM = exact / OSQP = exact / HPIPM = OSQP | 68/68, 68/68, 330/330 | 68/68, 68/68, 330/330; executed plan HPIPM vs OSQP max 3.7 -> 0.19 mm |
| PDS2p: final weights HPIPM = exact | 37438 / 37772 | **37772 / 37772** |
| PDS2p: HPIPM vs exact path max | 0.099 mm | **0.00015 mm** |
| PDS2p decisions: HPIPM = exact / OSQP = exact | 253/253, 193/253 | 253/253, 193/253 (f) |

(d) not the knife edge: today's OSQP's eps error moves a knot's eta / lam ratio across the projection line (rec 25: 29.6 vs
37.4 at the line sqrt(1000) = 31.6; the two s013 cases: 1-2 pusher decisions differ in the last ADMM round). HPIPM = exact
there; no tolerance on the final test can or should change that. (e) the knife edge, now gone. (f) today's OSQP falsely
fails the curr QP (1292 of 6707 solves, unchanged by the tolerance), which drives the 60 differing decisions.
So: with the tolerance the exact C3+ no longer depends on rounding (HPIPM = unrounded tight OSQP in every final weight and
decision checked); today's OSQP agrees with it where its own QP accuracy allows (s 0.4 / 0.13), not at the heuristic s.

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
