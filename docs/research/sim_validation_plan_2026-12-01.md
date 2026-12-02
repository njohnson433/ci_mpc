# What today's robot runs show, and how simulation must test it (2026-12-01)

Robot evidence: 12 multi-object pin runs on 2026-12-01, `~/ci_mpc_runs/real/mpc_free/pinpush_{1626..1844}`, per-push
`stall_report.py`, entries in `docs/PROGRESS.md`. Paper: `docs/paper_rss/main.tex` (RSS Stage 1 draft, deadline 12-04).

## 1. What the robot showed

**Final setting** ("R1844"): C3+ with Push Anything's weights / ADMM 3 / rho 3, true pin model, **fixed s = 0.043**,
object-pair seeding (`c3.seed_oo`), learned "prefer behind" weight (`policy_s`), clearance / landing from our pose error
(7.5 / 8 mm centre), and three safety guards (reach map on samples and on the start spot, vertical descent).

| Setting | Runs | Pushes ok | Notes |
|---|---|---|---|
| R1844 family (1653 ... 1844) | 8 | **33 / 46 (72 %)** | 3 cm goals **30 / 35 (86 %)**; goals > 3 cm **3 / 11 (27 %)**; scenes ended 8 / 8 graspable in 4 runs |
| same, s = 0.043, PA clearances, before seeding (1604) | 1 | 0 / 3 | forecast pin moved toward the neighbour |
| PA's exact object model, s = 1.49 (1708, 1718) | 2 | 2 / 6 | 2 force aborts, forecast jump 12-20 mm, tip held at the forecast pin |

Failures of the R1844 family, by cause: goal length > 3 cm (8), joint-limit aborts (3, fixed by the reach checks),
force aborts (2: diagonal descent, fixed by vertical descent; a neighbour shoved along by the pushed pin, open), a
neighbour within 6 mm at the start (1), timeout with no valid sample (1, open). **No stall >= 1 s next to the pin in any
R1844 push** (the paper's baseline: 66-83 % of near-part time in stalls).

## 2. Hypotheses this supports, and what is NOT yet shown

| # | Hypothesis | Robot evidence | Status |
|---|---|---|---|
| A | **s has a window, not a direction.** Too small: plans stick (tip does not advance). Too large: the forecast pin glides 10-30 mm in knot 1 and the 1000x tool lock holds the tip at the forecast pin (stall). | s 0.043: jump 1-3 mm, 72 % ok; s 1.49 (PA model): jump 12-20 mm, 2 / 6; s 0.001 (paper, Isaac): 5 % of goals. Replays (`s_sweep_2026-12-01.txt`): jump grows above s ~0.13 for every model Left side also in **PA's own exact Push-T sim**: controller model 22.6 g (per-mass s) -> knot-1 0.2 mm, 0 goals / 900 s; their 1 kg model -> 12.5 mm, 35 goals (mass_matrix, PROGRESS 12-01 ~21:15). Right side not seen for the 40 mm T: s = 1 (51.5 mm, 2.6 w) still 23 goals | left side shown closed-loop in PA's sim; right side robot only |
| B | **Mass sets the window, inertia hardly.** | replays: 1 kg pin-shape vs PA inertia (45x apart) give the same jumps; true 22.6 g never below 1.9 mm | replays only |
| C | ~~Size sets how much glide is tolerable.~~ **Tested in PA's exact sim (S3-S3e): not size, the ground-support model.** Shrunk Push-T works (17-20 goals / 15 min); our pin with the same planner / model / s / tip / mass: 0 goals, 97-100 % phantom plans. Not yaw inertia, not aspect ratio (S3d). Giving the working T the pin's near-collinear 3-point ground tripod (+-4 mm lateral) drops it to 3 / 1 goals (vs 18 / 17), phantom 89-92 %. Our own LCS uses the same 3-point "best triangle" support (pin head footprint: +-5 mm) | PA exact sim, 2 x 2 runs + 10 pin runs | **narrow 3-point ground support in the planner model; LCS mechanism open** |
| D | **The cold start also targets object-object pairs** (delta = 0 = "all closed"): in multi-object the forecast pin moves toward its neighbour. Seeding those pairs at the measured gap fixes the direction. | 1604 knot-1 cos(goal) -0.51 -> 1626 +0.75..+0.94; 0 / 3 -> 5 / 6 (different layouts) | replays + 2 runs |
| E | **PA's clearances (7.5 / 15.5 mm surface gap, for a 19.5 mm sphere) block the push side in clutter.** | samples behind the pin +25-150 %; 1626 5 / 6 -> 1653 8 / 8 (different layouts) | weak (layout confound) |
| G | **Our neighbour state is stale during a push.** Touching objects are not the problem: Push Anything pushes objects in contact with each other and models the object-object contacts in its LCS, with every object's state updated each cycle (in its sim). We track only the pushed pin; the neighbours stay at their scan pose, so once a neighbour is moved the sampler checks a stale pose and the LCS starts the neighbour in the wrong place. Pushes that move a neighbour (most often: pins that start touching) expose it. | 0 / 3 pushes of pins starting in contact (1812 p5 force abort on the shoved neighbour; 1829 p4 no valid sample; 1854 p2 stuck 10 mm short) - 3 pushes, too few to claim a rate | robot only; NOT a paper claim |
| F | **Goals beyond the 5 cm pose/position switch fail** (position phase drives harder; knot-1 jump 6-8 mm). | > 3 cm 3 / 11 vs 3 cm 30 / 35 | robot only; cause not isolated |

## 3. Consequences for the paper's claims (`main.tex`)

1. **H2 must become two-sided.** The draft says closed-loop success "increases with the glide". Today: more glide than
   s ~0.13 gives the forecast stall again (H3's fixed point, from the other side). Claim: *success needs a bounded glide;
   s sets it; the default formula puts our part 45x below the window (true mass) and PA's 1 kg model 35x above it.*
   The paper's own s sweep (39 / 69 / 66 % at 0.02 / 0.043 / 0.09) is the left half of the curve; the right half is
   missing and is experiment S1 below.
2. **"A single mass-dependent scalar decides ..." stays and gets stronger** (abstract, Sec. V), but the scalar does not
   correct for the object: PA's s = ||A|| / ||D|| comes from its fixed 1 kg / I diag(0.003, 0.003, 0.006) *model*,
   while its simulated objects weigh 0.05 kg. Add that fact (`dairlib_anything_params`), it explains why PA never sees
   the problem.
3. **H4 is supported on hardware**, not only in sim: the unmodified algorithm with a fixed s in the window plus sampling /
   reactive layers does 72 % of pushes with zero stalls. The paper should not imply that hardware success *requires*
   M1+M2; M3 (fixed scale) is a working remedy within its window, and the consistent planner's case is generality
   (no window to tune per mass / size, H6), which is what S1-S3 must show.
4. **New, multi-object: cold start on object pairs** (D). Same root as P1 (delta = 0 cold start), a second consequence.
   Short paragraph + one number if S4 confirms it.
5. **Hardware numbers to update**: "on hardware the arm frequently stalls (66 / 83 %)" is the true-mass baseline; add
   the R1844 result (0 stalls >= 1 s, 33 / 46) as the M3 condition.
6. **Keep out of the paper**: clearances, reach / descent guards, goal length - engineering of our setup, not of the
   planner family (mention as "safety layers" only).

## 4. Simulation plan

All Isaac arms robot-matched (22 clutter scenes x 3 passes, robot flags), read out with `pool_ab.py` (goals, scenes)
and `isaac_forecast.py` (knot-1 jump, planned tip -> real vs forecast pin, phantom stalls). Running now: 7-arm batch
(FIX / PASR / PASM1R / PASM1RS / PASM1RSO / PASM1RSOC / PASM1RSOCL) and PA-model s arms (PAMR 1.49 / s4 / s13 / s043).

| Exp | Tests | Arms / runs | Pass criterion | Cost |
|---|---|---|---|---|
| **S1** s window, closed loop | A, paper H2 | R1844 x s in {0.005, 0.015, 0.043, 0.13, 0.4, 1.49} | goals rate peaks inside 0.04-0.13 and falls on BOTH sides; knot-1 jump and forecast-only plans rise with s; phantom stalls high at s >= 0.4 | 6 arms x 66 |
| **S2** mass vs inertia | B | R1844 at s per-mass formula with model mass {0.0226, 0.1, 1} and inertia {geometry, PA} | jump / success follow mass, not inertia | replays first (free), then 2-3 arms |
| **S3** object size | C | Isaac: pin scaled x1 / x2 / x3.5 at s 0.043 and 1.49. PA docker sim: their letters at their s, shrunk to pin size (mesh + mass) | large objects tolerate s 1.49, small do not; PA's own controller degrades when its object is shrunk | needs a scaled-object option (Isaac `make_object` + USD scale; PA SDF mesh scale) |
| **S4** cold start on pairs | D | PASM1RS vs PASM1RSO (running) | RSO higher goal rate; knot-1 cos(goal) > 0 | in batch |
| **S5** clearances | E | PASM1RSO vs RSOC vs RSOCL (running) | more behind-pin pushes, no more landings on neighbours | in batch |
| **S6** goal length | F | per-goal analysis of the batches by goal distance; R1844 with declutter steps capped at 3 cm | > 5 cm goals fail more; capping restores | needs a `DECLUTTER_RADII` env option |
| **S8** stale neighbour state | G | (a) per-push outcome by whether a neighbour moved during the push / start gap, in every batch; (b) R1844T = neighbours' live poses in the planner (no `--multi-static`), i.e. Push Anything's assumption of a full object state | (b) recovers the pushes that move a neighbour -> track the neighbours near the pushed pin on the robot (wrist cameras) instead of avoiding contact | config-only, 1 arm |
| **S7** PA sim, mechanism | how PA handles it | released docker sim, Push-T + letters: knot-1 forecast jump / object size, planned tip -> real vs forecast object, stall share | PA's jumps are as large as ours in mm but small relative to the object | **done** (correction: push-T model is 1 kg, not 22.6 g): 12.5 mm = 0.63 w with the same model / s that gave 2.4-4 w on our pin |

Order: S4 / S5 read-out when the running batches land; S1 (queued) and S8 next (it decides the paper's main claim, config-only);
S7 (existing logs, local, no robot overlap); S2 replays; S3 and S6 need small code options.
Robot: hold the R1844 setting; next robot change only after S1 / S6.
