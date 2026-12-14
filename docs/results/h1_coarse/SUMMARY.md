# H1 coarse pass (vec): FINAL evaluation (2026-12-12 22:45)

All batches complete: pin h1c1 (868 runs), cube x 6 masses h1c2, wrench h1c2w (780), nut h1c2n (780), T = kept old
layouts 0/8/9/10/16 (h1c2, 195 runs) + replacements 320-334 (h1c2t, 585). 7888 runs used, 585 void (old T layouts).
Working copies (hard links) of the verified final backup (22:42, 0 checksum mismatches); read-only validation: 0
invalid in every batch; labels written for every run with goals; incidents: all crashes / hangs retried, no lost
run (incidents_*.txt). T caveat: the 5 kept layouts started displaced 3-18 mm at spawn (identically across configs);
the 15 replacements start on their layout poses (owner spawn check, < 0.0001 mm).

Files: `tables.md`, `success_by_variant.{csv,json}`, `selection_final.{json,txt}` (select_h1.py), `sizing_final.{json,txt}`
(sizing_h1.py, user rule 12-12), `power_final.*`, `mass_sweep_stats.json`, `fig_success_vs_s.png`,
`fig_mass_sweep.png`, `final_pipeline.sh`. Cross-checked against the owner's independent run: identical selection.

## Selection (pre-registered rule, FINAL)

| unit | best fixed s | success at best [95 % CI] | first goal | tie (2 pp) |
|---|---|---|---|---|
| pin | 0.13 | 0.614 [0.553, 0.672] | 0.710 | 1.49 (0.630) -> centre rule: 0.13 |
| nut | 0.13 | 0.655 [0.608, 0.699] | 0.667 | 0.043 (0.653) -> 0.13 |
| T | 0.13 | 0.746 [0.665, 0.813] | 0.817 | |
| wrench | 0.13 | 0.735 [0.646, 0.807] | 0.685 | |
| cube 5 g | 0.13 | 0.926 [0.882, 0.955] | 0.917 | |
| cube 22.6 g | 0.043 | 0.944 [0.902, 0.968] | 0.883 | |
| cube 50 g | 0.13 | 0.954 [0.917, 0.975] | 0.967 | |
| cube 200 g | 0.13 | 0.954 [0.917, 0.975] | 0.983 | 0.043 (0.948) -> 0.13 |
| cube 500 g | 0.13 | 0.986 [0.958, 0.995] | 1.000 | |
| cube 1000 g | 0.4 | 0.860 [0.808, 0.899] | 0.800 | |
| **global fixed s** | **0.13** (mean over 5 objects 0.732; 0.4: 0.682; 1.49: 0.664) | | | |
| **best two-scale** | **c_eta 0.043** (0.541; 0.13: 0.517) - decided by the nut (e0043 0.592 vs e013 0.368) | | | |

Test-stage sizing (user rule 12-12, sizing_final.txt): 3840 runs; N per unit pin 133, nut 136, T 113, wrench 136,
cube 5 g 141, 22.6 g 150 (cap), 50 g 110, 200 g 50 (floor), 500 g 61, 1 kg 150 (cap); arms pH / s013 / e0043 (+ s0043
at 22.6 g, + s04 at 1 kg). NOT launched: condition 2 failed in the nut / wrench vec 100 Hz smoke (a wrench pushed off
the table, docs/VEC_ENV.md) -> user decision.

## Mass sweep (core H1 result; cube data unchanged since the first evaluation)

The good-s band rises with mass from below, and the optimum shifts up at 1 kg:
- 5-200 g: a flat optimum at s = 0.043-0.13. The difference between the two is inside the layout-bootstrap interval
  at every mass (e.g. 50 g: +0.028 [-0.011, +0.070]). Low s works down to 0.015 (success 0.54-0.77).
- 500 g: 0.13 best (0.986). 0.043 collapses (-0.36 [-0.45, -0.27]), and 0.4 is slightly worse (-0.039 [-0.070, -0.011]).
- 1000 g: 0.4 best (0.860), significantly above 0.13 (+0.117 [+0.065, +0.173]). s <= 0.043 fails (0.10-0.18).
- Mechanism in the data: the LOWER edge of the working band moves up with mass: success at s = 0.015 is 0.77 / 0.73 /
  0.64 / 0.54 / 0.15 / 0.11 from 5 g to 1 kg. Above the optimum success falls for every mass (at s = 4.47: 0.64-0.72 for 5-200 g, 0.57 at
  500 g, 0.39 at 1 kg). So a small s that suits light objects does not give a heavy object enough contact force.
- Part-scale variants (pO / pH) climb with mass, from 0.14 / 0.26 at 5 g to 0.80-0.88 at 500-1000 g. The two-scale
  e04 is the best variant at 1 kg (0.898).

## Other findings

- Pin: the osqp reference at s = 0.13 (s013Q) reaches 0.687 vs hpipm's 0.614 at the same s. The hpipm-vs-osqp
  difference is not negligible for the pin.
- Push Anything criteria (post hoc, first hit within 90 s): tight (20 mm / 0.1 rad) success at the best s is 0.94-1.00
  for cube and T and 0.82 for the pin, with a median time to the first hit of 8-15 s (ours: median 27-42 s to the 5 mm
  final success). **The loose criterion (50 mm / 0.4 rad) is uninformative here:** 59 % (cube), 64 % (T) and 69 % (pin)
  of our declutter goals are already inside the loose box when the attempt starts (time to hit 0 s).
