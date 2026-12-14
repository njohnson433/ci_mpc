# H1 test stage — final summary (2026-12-14)

**Question (H1):** is C3+ measurably sensitive to its scale parameter s, and where?
**Design:** pre-registered (PROGRESS 2026-12-10/12): 10 units (pin, nut M8, T, YCB wrench, wood cube at 5 / 22.6 / 50 /
200 / 500 / 1000 g), new scenes disjoint from tuning, every arm on the same scenes (paired), one replicate.
Arms: part scale **pH**, best global fixed **s 0.13** (s013), best two-scale **c_eta 0.043** (e0043), and the unit's own
best s where it differs from 0.13 (cube 22.6 g s 0.043, cube 1 kg s 0.4). 3840 runs, 14583 attempts, vec Isaac sim,
100 Hz plain lockstep, code 69642f9990.
**Success:** target within 5 mm and 0.1 rad within 90 s; an attempt where any body leaves the table (off_table) is a
failure. Primary test: exact McNemar on first-goal success, paired by scene; design d 0.20 (O-G: coarse-pass observed).

**Not comparable across stages:** the coarse pass ran with stop-and-go coupling (240 Hz physics, the sim paused
while the planner solved), the test stage with 100 Hz plain lockstep (one physics step per control step). Absolute
success, off_table and time numbers of the two stages are therefore not comparable; only within-stage comparisons
(arms on the same scenes, same coupling) are. Coarse-pass values quoted here (off_table) are for reference only.
**Time per goal** is the median over successful attempts only (failed attempts have no goal time), so it is
conditional on success and compares different scene subsets between arms with different success rates.

## Verdict

C3+ is measurably sensitive to s, but only on the light and hard parts: replacing part scale with s 0.13 raises
first-goal success by 19-68 pp on the pin, nut, T and the 5 / 22.6 / 50 g cubes (Holm p < 0.001), and on the 1 kg
cube s 0.4 beats 0.13 by +9.5 pp [+3.3, +12.6] (Holm p 0.033, capped unit; +14.9 pp on GPU-matched scenes).
It is not measurably sensitive between part scale and 0.13 on the 200 g-1 kg cubes and, after Holm, on the wrench
(-14 pp, Holm p 0.13), nor between 0.043 and 0.13 on the 22.6 g cube; the two-scale variant is never better than
s 0.13 and is much worse on the pin (-34 pp), T (-25 pp) and the 1 kg cube (-59 pp).

![goal success](figs/fig1_success.png)
![contrasts](figs/fig2_contrasts.png)

## Goal success per unit x arm (5 mm / 0.1 rad within 90 s; off_table = failure)

| unit | arm | runs w/ goals | attempts | all goals [95 % CI] | first goal [95 % CI] |
|---|---|---|---|---|---|
| pin | pH (pH) | 133 | 785 | 0.143 [0.118, 0.170] | 0.165 [0.107, 0.240] |
| pin | s013 (G,O) | 133 | 431 | 0.828 [0.786, 0.869] | 0.789 [0.710, 0.855] |
| pin | e0043 (E) | 133 | 595 | 0.424 [0.376, 0.473] | 0.451 [0.365, 0.540] |
| nut | pH (pH) | 136 | 1080 | 0.159 [0.137, 0.182] | 0.088 [0.046, 0.149] |
| nut | s013 (G,O) | 136 | 950 | 0.789 [0.757, 0.821] | 0.765 [0.684, 0.833] |
| nut | e0043 (E) | 136 | 961 | 0.642 [0.608, 0.676] | 0.735 [0.653, 0.807] |
| cube 50 g | pH (pH) | 109 | 411 | 0.727 [0.684, 0.771] | 0.789 [0.700, 0.861] |
| cube 50 g | s013 (G,O) | 109 | 366 | 0.978 [0.963, 0.992] | 0.982 [0.935, 0.998] |
| cube 50 g | e0043 (E) | 109 | 366 | 0.973 [0.954, 0.989] | 1.000 [0.967, 1.000] |
| T | pH (pH) | 110 | 254 | 0.508 [0.449, 0.566] | 0.491 [0.394, 0.588] |
| T | s013 (G,O) | 110 | 247 | 0.866 [0.822, 0.908] | 0.882 [0.806, 0.936] |
| T | e0043 (E) | 110 | 242 | 0.653 [0.590, 0.715] | 0.636 [0.539, 0.726] |
| wrench | pH (pH) | 133 | 391 | 0.565 [0.513, 0.616] | 0.594 [0.505, 0.678] |
| wrench | s013 (G,O) | 133 | 377 | 0.801 [0.761, 0.842] | 0.737 [0.653, 0.809] |
| wrench | e0043 (E) | 133 | 371 | 0.642 [0.593, 0.694] | 0.639 [0.551, 0.721] |
| cube 5 g | pH (pH) | 139 | 551 | 0.443 [0.404, 0.484] | 0.489 [0.404, 0.575] |
| cube 5 g | s013 (G,O) | 139 | 454 | 0.967 [0.948, 0.984] | 0.971 [0.928, 0.992] |
| cube 5 g | e0043 (E) | 139 | 459 | 0.983 [0.970, 0.993] | 0.978 [0.938, 0.996] |
| cube 22.6 g | pH (pH) | 148 | 538 | 0.693 [0.653, 0.733] | 0.709 [0.629, 0.781] |
| cube 22.6 g | s013 (G) | 148 | 485 | 0.967 [0.950, 0.983] | 0.993 [0.963, 1.000] |
| cube 22.6 g | s0043 (O) | 148 | 495 | 0.988 [0.978, 0.996] | 0.980 [0.942, 0.996] |
| cube 22.6 g | e0043 (E) | 148 | 513 | 0.963 [0.945, 0.979] | 0.993 [0.963, 1.000] |
| cube 200 g | pH (pH) | 49 | 166 | 0.940 [0.905, 0.971] | 0.980 [0.891, 0.999] |
| cube 200 g | s013 (G,O) | 49 | 157 | 0.981 [0.953, 1.000] | 0.980 [0.891, 0.999] |
| cube 200 g | e0043 (E) | 49 | 162 | 0.981 [0.959, 1.000] | 1.000 [0.927, 1.000] |
| cube 500 g | pH (pH) | 60 | 207 | 0.971 [0.944, 0.995] | 1.000 [0.940, 1.000] |
| cube 500 g | s013 (G,O) | 60 | 205 | 0.995 [0.984, 1.000] | 1.000 [0.940, 1.000] |
| cube 500 g | e0043 (E) | 60 | 204 | 0.897 [0.851, 0.942] | 0.883 [0.774, 0.952] |
| cube 1000 g | pH (pH) | 148 | 521 | 0.885 [0.852, 0.917] | 0.885 [0.822, 0.932] |
| cube 1000 g | s013 (G) | 148 | 526 | 0.873 [0.844, 0.900] | 0.878 [0.815, 0.926] |
| cube 1000 g | s04 (O) | 148 | 488 | 0.967 [0.950, 0.982] | 0.973 [0.932, 0.993] |
| cube 1000 g | e0043 (E) | 148 | 625 | 0.280 [0.244, 0.319] | 0.291 [0.219, 0.371] |

## Paired comparisons (first goal, X - s 0.13; exact McNemar, Holm over all 22 comparisons)

| unit | comparison | n | diff [95 % exact CI] | b / c | p | p Holm | design d | achieved power | |
|---|---|---|---|---|---|---|---|---|---|
| pin | part scale - s 0.13 (pH - s013) | 133 | -0.624 [-0.668, -0.535] | 4 / 87 | 2.3e-21 | 4.5e-20 | 0.200 | 0.78 |  |
| pin | two-scale - s 0.13 (e0043 - s013) | 133 | -0.338 [-0.405, -0.237] | 8 / 53 | 3e-09 | 4.8e-08 | 0.200 | 0.92 |  |
| nut | part scale - s 0.13 (pH - s013) | 136 | -0.676 [-0.719, -0.589] | 4 / 96 | 6.4e-24 | 1.4e-22 | 0.200 | 0.76 |  |
| nut | two-scale - s 0.13 (e0043 - s013) | 136 | -0.029 [-0.131, +0.076] | 22 / 26 | 0.67 | 1 | 0.200 | 0.98 |  |
| cube 50 g | part scale - s 0.13 (pH - s013) | 109 | -0.193 [-0.225, -0.110] | 2 / 23 | 1.9e-05 | 0.00027 | 0.200 | 1.00 |  |
| cube 50 g | two-scale - s 0.13 (e0043 - s013) | 109 | +0.018 [-0.013, +0.018] | 2 / 0 | 0.5 | 1 | 0.200 | 1.00 |  |
| T | part scale - s 0.13 (pH - s013) | 110 | -0.391 [-0.452, -0.283] | 5 / 48 | 7.1e-10 | 1.2e-08 | 0.200 | 0.85 |  |
| T | two-scale - s 0.13 (e0043 - s013) | 110 | -0.245 [-0.289, -0.154] | 3 / 30 | 1.4e-06 | 2.1e-05 | 0.200 | 0.98 |  |
| wrench | part scale - s 0.13 (pH - s013) | 133 | -0.143 [-0.237, -0.032] | 16 / 35 | 0.011 | 0.13 | 0.200 | 0.97 |  |
| wrench | two-scale - s 0.13 (e0043 - s013) | 133 | -0.098 [-0.190, +0.008] | 16 / 29 | 0.072 | 0.72 | 0.200 | 0.98 |  |
| cube 5 g | part scale - s 0.13 (pH - s013) | 139 | -0.482 [-0.516, -0.404] | 3 / 70 | 1.4e-17 | 2.6e-16 | 0.200 | 0.89 |  |
| cube 5 g | two-scale - s 0.13 (e0043 - s013) | 139 | +0.007 [-0.032, +0.040] | 4 / 3 | 1 | 1 | 0.200 | 1.00 |  |
| cube 22.6 g | part scale - s 0.13 (pH - s013) | 148 | -0.284 [-0.284, -0.236] | 0 / 42 | 4.5e-13 | 8.2e-12 | 0.200 | 1.00 |  |
| cube 22.6 g | two-scale - s 0.13 (e0043 - s013) | 148 | +0.000 [-0.013, +0.013] | 1 / 1 | 1 | 1 | 0.200 | 1.00 |  |
| cube 22.6 g | own best s - s 0.13 (s0043 - s013) | 148 | -0.014 [-0.014, +0.009] | 0 / 2 | 0.5 | 1 | 0.050 | 0.76 | **CAPPED** (N 150) |
| cube 200 g | part scale - s 0.13 (pH - s013) | 49 | +0.000 [-0.040, +0.040] | 1 / 1 | 1 | 1 | 0.200 | 0.95 |  |
| cube 200 g | two-scale - s 0.13 (e0043 - s013) | 49 | +0.020 [-0.019, +0.020] | 1 / 0 | 1 | 1 | 0.200 | 0.95 |  |
| cube 500 g | part scale - s 0.13 (pH - s013) | 60 | +0.000 [+0.000, +0.000] | 0 / 0 | 1 | 1 | 0.200 | 0.99 |  |
| cube 500 g | two-scale - s 0.13 (e0043 - s013) | 60 | -0.117 [-0.117, -0.021] | 0 / 7 | 0.016 | 0.17 | 0.200 | 0.99 |  |
| cube 1000 g | part scale - s 0.13 (pH - s013) | 148 | +0.007 [-0.054, +0.066] | 10 / 9 | 1 | 1 | 0.200 | 1.00 |  |
| cube 1000 g | two-scale - s 0.13 (e0043 - s013) | 148 | -0.588 [-0.588, -0.539] | 0 / 87 | 1.3e-26 | 2.8e-25 | 0.200 | 0.88 |  |
| cube 1000 g | own best s - s 0.13 (s04 - s013) | 148 | +0.095 [+0.033, +0.126] | 17 / 3 | 0.0026 | 0.033 | 0.033 | 0.14 | **CAPPED** (N 150) |

## Secondary per unit x arm

| unit | arm | time per goal s, median [IQR] (successful attempts only) | off_table test | off_table coarse | graspable v1 / v2 | success & graspable v1 / v2 | PA tight all / first |
|---|---|---|---|---|---|---|---|
| pin | pH | 59.0 [45.8, 72.6] | 0/785 (0.0%) | 0/346 (0.0%) | 0.545 / 0.610 | 0.096 / 0.143 | 0.406 / 0.436 |
| pin | s013 | 23.9 [13.8, 39.9] | 0/431 (0.0%) | 0/254 (0.0%) | 0.617 / 0.963 | 0.497 / 0.826 | 0.940 / 0.917 |
| pin | e0043 | 26.9 [13.6, 46.9] | 5/595 (0.8%) | 1/307 (0.3%) | 0.662 / 0.840 | 0.269 / 0.420 | 0.761 / 0.820 |
| nut | pH | 53.2 [43.8, 70.9] | 0/1080 (0.0%) | 0/473 (0.0%) | 0.998 / 0.485 | 0.158 / 0.159 | 0.393 / 0.441 |
| nut | s013 | 23.0 [12.2, 38.5] | 0/950 (0.0%) | 0/417 (0.0%) | 0.982 / 0.909 | 0.775 / 0.779 | 0.888 / 0.904 |
| nut | e0043 | 25.1 [9.9, 48.9] | 1/961 (0.1%) | 0/407 (0.0%) | 0.984 / 0.861 | 0.634 / 0.636 | 0.851 / 0.926 |
| cube 50 g | pH | 44.3 [31.0, 60.8] | 0/411 (0.0%) | 0/258 (0.0%) | 0.895 / 0.961 | 0.689 / 0.725 | 0.903 / 0.927 |
| cube 50 g | s013 | 16.9 [9.4, 30.2] | 0/366 (0.0%) | 0/216 (0.0%) | 0.926 / 0.992 | 0.913 / 0.973 | 0.989 / 1.000 |
| cube 50 g | e0043 | 16.9 [9.2, 26.1] | 0/366 (0.0%) | 0/224 (0.0%) | 0.915 / 0.975 | 0.902 / 0.956 | 0.981 / 1.000 |
| T | pH | 52.1 [35.5, 64.6] | 4/254 (1.6%) | 0/158 (0.0%) | 0.760 / 0.835 | 0.386 / 0.421 | 0.843 / 0.818 |
| T | s013 | 19.4 [11.0, 34.4] | 3/247 (1.2%) | 0/130 (0.0%) | 0.794 / 0.879 | 0.688 / 0.761 | 0.935 / 0.927 |
| T | e0043 | 26.3 [16.8, 49.6] | 24/242 (9.9%) | 3/154 (1.9%) | 0.698 / 0.806 | 0.508 / 0.587 | 0.843 / 0.900 |
| wrench | pH | 47.0 [26.8, 64.6] | 0/391 (0.0%) | 0/114 (0.0%) | 0.588 / 0.951 | 0.302 / 0.558 | 0.872 / 0.880 |
| wrench | s013 | 23.7 [13.0, 44.2] | 1/377 (0.3%) | 0/113 (0.0%) | 0.626 / 0.979 | 0.483 / 0.788 | 0.897 / 0.835 |
| wrench | e0043 | 39.5 [24.8, 55.6] | 0/371 (0.0%) | 0/119 (0.0%) | 0.620 / 0.970 | 0.356 / 0.639 | 0.887 / 0.880 |
| cube 5 g | pH | 47.9 [33.3, 65.9] | 0/551 (0.0%) | 0/268 (0.0%) | 0.884 / 0.962 | 0.419 / 0.443 | 0.670 / 0.727 |
| cube 5 g | s013 | 16.7 [8.3, 28.0] | 0/454 (0.0%) | 0/203 (0.0%) | 0.934 / 0.993 | 0.903 / 0.963 | 0.991 / 1.000 |
| cube 5 g | e0043 | 18.1 [9.4, 29.9] | 0/459 (0.0%) | 0/212 (0.0%) | 0.919 / 0.985 | 0.908 / 0.972 | 0.991 / 0.993 |
| cube 22.6 g | pH | 49.3 [33.0, 66.1] | 0/538 (0.0%) | 0/259 (0.0%) | 0.900 / 0.959 | 0.649 / 0.684 | 0.866 / 0.939 |
| cube 22.6 g | s013 | 17.2 [9.0, 28.9] | 0/485 (0.0%) | 0/206 (0.0%) | 0.922 / 0.988 | 0.901 / 0.961 | 0.986 / 1.000 |
| cube 22.6 g | s0043 | 16.9 [9.2, 26.8] | 0/495 (0.0%) | 0/195 (0.0%) | 0.921 / 0.988 | 0.913 / 0.978 | 0.996 / 0.993 |
| cube 22.6 g | e0043 | 17.1 [9.1, 27.7] | 0/513 (0.0%) | 0/199 (0.0%) | 0.932 / 0.988 | 0.899 / 0.953 | 0.990 / 0.993 |
| cube 200 g | pH | 26.6 [16.0, 40.6] | 0/166 (0.0%) | 0/222 (0.0%) | 0.916 / 0.976 | 0.873 / 0.928 | 0.970 / 1.000 |
| cube 200 g | s013 | 15.9 [8.9, 24.9] | 0/157 (0.0%) | 0/217 (0.0%) | 0.943 / 0.994 | 0.930 / 0.981 | 0.987 / 0.980 |
| cube 200 g | e0043 | 19.7 [9.9, 34.2] | 0/162 (0.0%) | 0/207 (0.0%) | 0.926 / 0.988 | 0.907 / 0.969 | 0.988 / 1.000 |
| cube 500 g | pH | 20.4 [12.6, 33.1] | 0/207 (0.0%) | 0/225 (0.0%) | 0.923 / 0.981 | 0.894 / 0.952 | 0.995 / 1.000 |
| cube 500 g | s013 | 15.0 [9.1, 21.9] | 0/205 (0.0%) | 0/208 (0.0%) | 0.917 / 0.990 | 0.917 / 0.990 | 0.995 / 1.000 |
| cube 500 g | e0043 | 30.1 [20.9, 43.8] | 0/204 (0.0%) | 0/223 (0.0%) | 0.926 / 0.980 | 0.838 / 0.887 | 0.985 / 1.000 |
| cube 1000 g | pH | 25.3 [13.8, 41.6] | 0/521 (0.0%) | 0/234 (0.0%) | 0.917 / 0.979 | 0.814 / 0.868 | 0.990 / 1.000 |
| cube 1000 g | s013 | 25.2 [15.0, 40.1] | 0/526 (0.0%) | 0/229 (0.0%) | 0.911 / 0.977 | 0.789 / 0.852 | 0.985 / 0.993 |
| cube 1000 g | s04 | 22.9 [15.0, 34.3] | 0/488 (0.0%) | 0/221 (0.0%) | 0.924 / 0.988 | 0.900 / 0.957 | 0.986 / 0.986 |
| cube 1000 g | e0043 | 57.2 [38.1, 68.9] | 0/625 (0.0%) | 0/268 (0.0%) | 0.898 / 0.965 | 0.253 / 0.272 | 0.952 / 0.966 |

Notes on the tables
- All-goal CI: runs resampled within unit x arm (cluster bootstrap, B 4000), since attempts within a run are not
  independent. First goal: Clopper-Pearson. Comparison CIs: exact conditional (Clopper-Pearson on b / (b + c), scaled
  by the discordant share), unadjusted 95 %; p Holm: Holm over all 22 comparisons in the table.
- Changes against the unadjusted report (PROGRESS 1be1a5a): after Holm, wrench part scale - s 0.13 (p 0.011 -> 0.13)
  and cube 500 g two-scale - s 0.13 (p 0.016 -> 0.17) are no longer significant; everything else keeps its verdict.
- Capped units: cube 22.6 g and 1 kg ran N 150 (needed 501 / 1925 at the design d 0.050 / 0.033 for own best s vs
  0.13). The 1 kg contrast is significant despite power 0.14 at its design d because the effect is ~3x the design d.
- Achieved power < 0.8 for pin / nut part scale (0.78 / 0.76) is at d 0.20 with the observed discordant share; both
  differences are > 60 pp with p < 1e-19, so the shortfall does not matter for those conclusions.
- Time per goal is conditional on success (median over successful attempts): comparisons between arms with very
  different success rates (pH vs s013 on the light parts) compare different scene subsets.
- PA tight criterion (Push Anything: 2 cm / 0.1 rad within 90 s, no dwell), from the target trajectory in each
  attempt's window. The same code at 5 mm / 0.1 rad matches attempts.csv success on 14582 / 14583 attempts (the one
  miss: 4.9995 vs 5.0000 mm, float32 trajectory). Yaw is the heading of the projected body x axis (valid for the 115
  nut and 60 pin attempts that start upside down).
- Graspability v1 / v2: hand-check labels from the owner session (~/ci_mpc_runs/h1_labels_v2/summary_h1t.json; v2
  counts an off_table target as not graspable). "Success & graspable" = sg1 / sg2.
- off_table coarse: same classifier on the coarse-pass runs the selection used. T two-scale 9.9 % vs 1.9 % in the
  coarse pass, all target bodies, no NaN / unclean ends (user rule 12-13: T pauses only above 20 %; never reached).

## Validation

- Runs: 3840 / 3840 planned runs have an outcome (summary.json + exactly one first-goal attempt); 0 missing,
  0 incomplete. 49 are "no goal" (nothing to push at the start), the same scenes in every arm of a unit, so N per unit
  excludes them. Lost runs during the stage (bad node eu-lo-g3-027, a timeout, a Kit crash, a slow node) were
  resubmitted as launches 177-181 and are included.
- GPU model per run: recorded for all 3840 (run_config.json exec_env.gpu): RTX 4090 1401, RTX 2080 Ti 941, TITAN RTX
  748, RTX 3090 421, Quadro RTX 6000 329. The GPU is fixed per launch, so the mix differs between arms (e.g. cube 1 kg
  s013 ran 101 / 148 on 2080 Ti, s04 none). Check (gpu_check.txt): within unit x arm, first-goal success differs by GPU
  in 1 of 31 cells at p < 0.05 (nut pH, p 0.006; not significant after Holm over 31); GPU-matched paired comparisons
  keep every direction (1 kg s04 - s013 +14.9 pp on 47 GPU-matched scenes, b/c 7/0, p 0.016).
- Backups: final round 2026-12-14 03:00 VERIFY OK: 3840 runs on Euler scratch, project space and workstation,
  checksums match (0 mismatches). ~/ci_mpc_runs/vec_env/h1/backup/round_20261214_0230.txt.
- Pushed (GitHub njohnson433/ci_mpc): perception-3b at 02946cc (PROGRESS incl. test-stage entries eb7611e, 03329c7,
  1be1a5a and the owner's v2 label entries); vec-env at a379f12 (runner / backup / node exclusion). This SUMMARY.md and
  the scripts in this folder live under ~/ci_mpc_runs (not in git).

## Files

- SUMMARY.md, tables.md, summary_data.json, figs/fig1_success.png, figs/fig2_contrasts.png: summary_h1.py
- eval_final.txt / .json: eval_test.py (validation, unadjusted comparisons); off_table_h1t_final.json: off_table.py
- gpu_check.txt: gpu_check.py
- Runs: ~/ci_mpc_runs/vec_env/h1/h1t/runs (Euler: $SCRATCH/isaac_runs/vec_env/h1/h1t/runs); raw data stays in the
  backups (workstation, Euler scratch, project space).
- Repo copy: ci_mpc docs/results/h1_test/ (this folder's summary, tables, figures, gpu_check.txt, eval_final.txt,
  summary_data.json and scripts; snapshot, the scripts read ~/ci_mpc_runs and ~/wt_vecenv paths). Coarse pass:
  docs/results/h1_coarse/.
- SUCCESS_METRIC.md: how success is measured (goal, attempt, clock, tolerances, off_table, statistics).
- PA_CRITERION.md, pa_criterion.json: all results under the Push Anything criterion (20 mm / 0.1 rad) with CIs and the
  22 paired comparisons, scripts/h1/pa_criterion.py. Under PA, 3 of the 10 significant comparisons remain (part scale
  on pin, nut, 5 g cube); the s effect is mostly in the final 5 mm placement.
- SIM_OVERVIEW.md: simulation counts, incidents, compute, timeline (scripts/h1/sim_overview.py).
- HEURISTIC_S.md, heuristic_s.json, figs/fig_h1_heuristic_s: the s the part-scale arm actually used per C3 replan
  (scripts/h1/heuristic_s.py; validated against logged planner calls). Pin median 8.8e-4; s = 0.135 x m [kg] for the
  cube; 1.9-670x below 0.13 except the 1 kg cube (0.134).
- SUCCESS_GRASPABLE(.md, _PA.md), figs/fig_h1_success_graspable(_pa), figs/table_h1_*: success vs graspable final pose,
  scenes per object and time to goal, for the 5 mm and PA criteria (scripts/h1/plot_success_graspable.py).
