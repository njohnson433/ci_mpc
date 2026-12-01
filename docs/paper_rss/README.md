# RSS Stage 1 extended abstract: phantom propulsion in contact-implicit MPC

`main.tex` (5 pages of content + 1 page of references max; currently 5 pages in total), `refs.bib`, `figs/`.
Stage 1 deadline: 2026-12-04. `IEEEtran.cls` is vendored from CTAN; swap in the official RSS template before submitting.

    latexmk -pdf main.tex

## Figures (all native TikZ / pgfplots, drawn inside main.tex)
`~/ci_mpc_viz_venv/bin/python figs/make_data.py` writes `figs/data/`:
- `slip_law.dat`, `slip_num.dat` (Fig. 3) from `figs/toy_onestep.json` (one-step solves of `web/pusher_box_qp/core.js`).
- `closedloop.dat` (Fig. 4) from `scripts/derivations/pusher_box_closed_loop.py`.
- `robot_density.png` (Fig. 5 left) from `figs/robot_plans.npz` = (planned, actual, gap) of the 17,778 baseline plans
  (`pinpush_0853 .. 1749`, runs through 2026-11-24 17:49, `scripts/real/plan_vs_actual.py`). The ADMM bars are the medians
  of `scripts/sim/multi_pin/propulsion_proof.py`, typed into main.tex.
- `snap.tex` (Fig. 1b) from `figs/teaser_snap.json` (pinpush_1216 push 5, t = 41.3 s). Fig. 1a = `figs/teaser_photo.png`
  (crop of `docs/thesis_outline/figures/pinpush_1549.png`).
- Fig. 2 shares (25 / 75 %, 162 / -62 %): `figs/toy_shares.json` (relaxed at the whiteboard weights; exact at Q = 2e6).
`figs/fig_*.py` / `fig_*.pdf` are the earlier matplotlib versions (not used any more).
`overleaf/` + `overleaf.zip`: main.tex, refs.bib, IEEEtran.cls, figs/teaser_photo.png, figs/data/*.

## Where each number comes from
| claim in the paper | source |
|---|---|
| closed forms of Sec. IV (Eqs. 5-7), threshold, 27 modes | `scripts/derivations/pusher_box_qp_n1.py` (`solve_reduced`, checked vs KKT), `web/pusher_box_qp/core.js` |
| closed loop: +0.32 N planned friction, 1.8 mN pusher, deadlock, 1.7-4.2x | `scripts/derivations/pusher_box_closed_loop.py` (whiteboard; B; B + QxN) |
| P1-P3, v* = 0.70 m/s, 0.009 muN, ADMM 3/8/16/32 = 23.3/5.5/0.09/0.00 mm | `docs/research/propulsion_artifact_proof.md` §2-5 |
| s ∝ m, 9.7e-4 vs 4.3e-2, x1950 | proof §6 |
| 17,778 plans, 74 %, 11.3 mm at gap >= 15 mm, 35 -> 57 % | proof §8 |
| 213 states: 5.4 vs 28.5 mm, -7.6 vs +44 mm/s, exact 0.00 / 0.02 | PROGRESS 2026-11-26 / 11-30 (propulsion_budget.py, cmp_ours_pa.py) |
| Table I (first knot, ours vs released) | PROGRESS `cmp_ours_pa.py` entry |
| Table II (Isaac, 22 scenes) and the s sweep 39 / 69 / 66 % | PROGRESS 2026-11-26 (s0-21, 88 runs) and 2026-11-27 (scale_fixed sweep) |
| lam >= 0: 24 vs 52 of 66 | PROGRESS 2026-11-30 (FIXNN) |
| released code: 87 %, 32 % of 12,427, 0.80 vs 0.31, 200/200 | PROGRESS 2026-11-26 (DAIRLab docker sim) |
| 33 -> 62 %, +29 [17, 40], time-outs 39 -> 12 % | proof §9 (push_env, 41 starts x 2 seeds) |
| hardware phantom share 1 % (3 runs) | PROGRESS 2026-11-24 (pinpush_1754 / 1757 / 1809) |

## Open before submission
- Official RSS template and anonymisation check.
- Verify every bib entry against the source (venues / years of the arXiv items).
- "fixed scale, 16 rounds: 21.5 mm planned, 2.1 mm exact" is ONE state (scale_multi.py, 1345 push-1 start, single pin;
  PROGRESS 2026-12-01). Replace by a median over the 51 / 213 replayed states before submission.
- Table II rows are one batch (n = 22 scenes); the s sweep is 3 passes. Hardware A/B is n = 1 layout and is not quoted.
