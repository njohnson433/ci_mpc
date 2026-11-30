# Progress log

Running log of what has been done, what was found, and where to resume. Newest entry on top.
Read this before starting work (and before re-investigating something "new").

## Where to resume

### 2026-11-30 ~20:00 planned pin travel split into pusher / table contributions vs exact physics (src-pa)
- propulsion_budget.py ser cols 21-23: per-knot force on the pin along the GOAL direction (pusher, table, rest of the
  dynamics). Displacement contribution of a velocity change at knot i = dt (N - i) dv_i (states start at v = 0);
  decomposition residual 0.00 mm. Same 213 robot plans (N 12, dt 0.075, ADMM 8); exact = LCP rollout of the plan's inputs.
  | LCS scale | planned travel (med) | pusher / table contribution (med per plan) | summed over plans: pusher / table | exact physics, same inputs |
  | per mass (as run) | 5.4 mm | +1.2 / +3.4 mm (table 77 % per plan) | +1029 / +382 mm (73 / 27 %) | 0.00 mm (0 % of planned) |
  | fixed 0.043 | 28.5 mm | +239 / -214 mm | +13 604 / -6 082 mm | 0.02 mm (1 % of planned) |
- Per mass: in the median plan 3/4 of the planned travel comes from table propulsion; summed, a few plans with large
  pusher force dominate (73 % pusher). Fixed scale: the table brakes the pin (friction in the physical direction) and the
  planned pusher force drives it, but the plan's own inputs move the pin by only 1 % of the planned travel in exact
  physics. So the pusher force in these plans is itself not produced by the inputs (likely tip force without the
  tip closing the gap = tip complementarity violated; not yet checked).

### 2026-11-30 ~19:30 two Isaac A/B arms on top of FIX for the propulsion levers (src-pa; runs: src-f1 on Euler)
- New ControllerParams.sample_push_line (off by default): each sampling round adds the point behind the object on the line
  through its centre along the goal direction (pusher surface buffer_distance from the object, z_push, _acceptable
  check) as one more "new" candidate; C3+ still scores and chooses.
- c3plus_batch.py: PDGc3pN7A16FIXLINE = FIX + cp.sample_push_line=True; PDGc3pN7A16FIXNN = FIX + c3.lam_nonneg=True
  (lam >= 0 in the ADMM QP: no pulling tip edges). Smoke test (3 controller steps each on pinpush_1257 p4 states, no Isaac):
  OSQP status 1 everywhere, 340-480 ms per step; FIXLINE adds the candidate (line point 19-33 mm from the pin centre).
- Plan: s0-21 x 3 passes on Euler (as the scale_fixed sweep), pool_ab.py --base PDGc3pN7A16FIX. Not run on the robot.
- Submitted by src-f1 (code 3be2691): Euler jobs 23094085 / 23094113 / 23094125, 11 seed-shards per pass, out
  ~/ci_mpc_runs/isaac_euler/proplev_p{1,2,3}; QP health = share of inf costs + wall_ms p50/p90 per arm.

### 2026-11-30 ~19:00 why 1 carrying tip edge, and who adds the table force under line contact (src-pa)
- C3Plus.debug stores the pre-projection (w + z) of every ADMM round (dbg_pre); propulsion_budget.py ser cols 13-20 =
  last-round lam / eta of the 4 tip edges (scaled). Same 213 robot plans, scale_fixed 0.043, ADMM 8.
- k = 1 knots (base 2013, line contact 1803): the ADMM QP puts the tip force on ONE edge (lam med +1.06 / +0.82) and gives
  the other three NEGATIVE lam (med -0.04 .. -0.09; < 0 in 94-100 %), eta ~2.1 / 4.4. The QP has no lam >= 0
  (2026-11-19 note), so it shapes the tip force direction with pulling edges; the projection zeroes them (released). So
  k = 1 comes from negative edge forces in the unconstrained QP, not from slip or slack (slide test ~18:00).
- Final-QP lock counterfactual (c3.final_scaling=1.0, everything else equal; projection delta lam identical):
  | | first-knot table share along the goal | pin travel / horizon (med) | final - delta, summed over moving knots (mu m g x knots): pusher / table |
  | base, lock x1000 | 85 % | 48.4 mm | -72.4 / -6.8 |
  | base, no lock | 77 % | 32.0 mm | +12.0 / +5.0 |
  | line contact, lock | -6 % | 53.6 mm | -73.2 / +45.5 |
  | line contact, no lock | 26 % | 32.7 mm | +4.5 / -0.1 |
  On net-forward knots (aggregate): line + lock 25 % (delta) -> 79 % (final); line, no lock 47 -> 49 %. The lock is what
  takes pusher force out of the projection's split (-72 in both) and, with line contact, adds table force (+46).
  Without the lock the final QP keeps the projection's split. Mixed for the first knot (line: -6 -> 26 %).
- Bug fixed: propulsion_budget --set given twice kept only the last list (argparse nargs="*"), so an earlier
  "--set c3.scale_fixed=0.043 --set c3.final_scaling=1.0" run silently had the scale on; now action="extend". Earlier
  results all used a single --set (checked) and stand.

### 2026-11-30 ~18:00 slide test: no orientation cost removes the slide but k stays 1; contact on the push line gets the projection to 24 % table, the final QP brings it back to 79 % (src-pa)
- propulsion_budget.py --line-contact (tip moved onto the line through the pin centre along the goal direction, same
  gap; bisection on the offset), --no-yaw (zero quaternion rows/cols of Q), --keep-spin (keep the angular-velocity
  cost). Same 213 robot plans, scale_fixed 0.043, ADMM 8; 85 % of them have a nonzero orientation cost.
  | variant | moving knots k 0/1/2/3/4 (mean k) | tip v_t / v_n (k >= 1) | table share delta / final (aggregate) | first knot table share along the goal | pusher fwd, horizon mean |
  | base | 244/2013/68/54/3 (0.98) | 6.9 / -0.2 mm/s | 78 / 88 % | 85 % | +0.046 mu m g |
  | line contact | 361/1803/50/33/8 (0.90) | 10.8 / +4.4 | 25 / 79 % | -6 % | +0.217 |
  | no orientation cost (spin cost kept) | 211/2070/63/58/1 (0.99) | 0.8 / -0.1 | 78 / 87 % | 85 % | +0.050 |
  | both | 383/1857/48/32/9 (0.90) | 0.8 / +0.6 | 24 / 79 % | -6 % | +0.210 |
  (zeroing the spin cost as well lets the plan spin the pin: v_t 99 mm/s, table 94 % at the first knot; not a valid test.)
- Prediction "slide gone -> k rises towards 4" REJECTED: without the orientation cost the slide disappears (v_t 6.9 ->
  0.8 mm/s) but k stays at 1 (mean 0.99). So 1 carrying edge is not caused by tangential sliding; the earlier
  explanation (~16:30, "sliding-contact mode") is withdrawn. Candidate (untested): the ADMM QP routes the tip force
  through one edge, the other three keep lam ~ 0 with a small positive eta and the projection releases them.
- Contact on the push line is the strong lever: the projection's table share drops 78 -> 25 % (inside the 24-40 % the
  lever algebra predicts), first-knot table share along the goal 85 -> -6 % (the table resists, as physics does), pusher
  force x4.7. But the final QP brings the horizon aggregate back to 79 % table: with the contact on the line, the
  final QP (not the projection) adds the table force. Open: which final-QP term does that (released edges x1000).

### 2026-11-30 ~17:00 DAIRLab's tip slides too: 1 carrying edge is generic C3+ at pin mass, not ours (src-pa)
- pa_replay.py KN vn / vt (planned tip velocity rel. to the T at the tip, normal from Drake's signed-distance pair at
  x0), 200 logged Push-T solves. Moving knots by k (carrying tip edges 0/1/2/3/4), and at k 1 tip normal / tangential:
  | | k 0/1/2/3/4 | k 1: normal / tangential | k 2: normal / tangential |
  | DAIRLab 1 kg | 566 / 696 / 458 / 125 / 149 | +9.4 / 8.0 mm/s | +4.3 / 28.8 mm/s |
  | DAIRLab pin mass | 27 / 1438 / 97 / 22 / 14 | +0.1 / 5.3 mm/s | +20.8 / 23.8 mm/s |
  | ours FIX (robot plans, mu_ee 0.2) | 244 / 2013 / 68 / 54 / 3 | -0.3 / 6.5 mm/s | +17.6 / 28.2 mm/s |
- At pin mass DAIRLab's plans have the same pattern as ours: ~90 % of moving knots at k 1, tip keeping the gap and
  sliding ~5-7 mm/s along the face. CORRECTION of ~15:30 ("main difference ours vs theirs is the distribution of k"):
  that is a mass effect (1 kg vs 22.6 g), not a difference of our implementation. At 1 kg their tip also slides
  (k 1-2 = 58 % of moving knots, tangential 8-29 mm/s) but the heavier object keeps more knots at k 2-4.

### 2026-11-30 ~16:30 why our tip has 1 carrying edge: the plan slides the tip along the pin face; mu_ee 0.42 does not change k but raises the pusher share (src-pa)
- propulsion_budget.py: --mu-ee override, ser cols 11-12 = planned tip velocity relative to the pin's contact point
  (normal into the pin, |tangential|), contact frame of the first pusher pair at the solve state. Same 213 robot plans,
  c3.scale_fixed=0.043, run ADMM 8.
  | mu_ee | moving knots k 0/1/2/3/4 | k 1: tip normal / tangential rel. velocity | k 1 pusher fwd (mu m g) | k 1 table share delta -> final | first-knot table share |
  | 0.2 (run) | 244 / 2013 / 68 / 54 / 3 | -0.3 / 6.5 mm/s | +0.116 | 83 -> 86 % | 85 % |
  | 0.42 (DAIRLab) | 72 / 2326 / 18 / 57 / 0 | -0.6 / 6.8 mm/s | +0.450 | 70 -> 76 % | 70 % |
- k 1 is the sliding-contact mode of the polyhedral cone: the tip keeps the gap (normal rel. velocity ~0) and slides
  ~6.5 mm/s along the face, so only the edge opposing the slide has eta = 0; the others open and get released. Not a
  friction-coefficient effect: k stays 1 at mu 0.42. A larger mu makes that one edge a better lever (pusher force x3.9,
  table share -15 points), and fewer knots are fully released (72 vs 244).
- Caveat: Isaac and the robot tip friction is 0.2 (PUSH_MU 0.46,0.2), so planning with 0.42 is a model mismatch, not a fix.
  Open: why the plan slides the tip tangentially (sampled contact off the push line? yaw tracking?), and whether
  DAIRLab's 3-4 carrying edges at 1 kg mean their tip does not slide (needs the same slip columns in pa_replay).

### 2026-11-30 ~15:30 final-QP force = projection delta (inherited) + final-QP reallocation: the split is set by the projection, not the final QP (src-pa)
- Per knot, forward force on the object (/ mu m g, along the knot's motion) from delta_lam (projection, physical) vs
  final-QP lam; k = carrying tip edges. pa_replay.py (KN fe_d / fg_d), propulsion_budget.py (ser cols 9-10),
  scripts/sim/dairlib/kd_split.py. Knots with net forward final force > 0.05 mu m g; aggregate shares.
  | | knots by k (0/1/2/3/4) | table share delta -> final (k 1..4) | final table force already in delta (k 1..4) | reallocated table share (k 1..3) vs predicted 56/39/30 % |
  | DAIRLab 1 kg | 139/75/51/60/65 | 100->91, 75->67, 106->96, 58->62 % | 85, 65, 88, 98 % | 62, 56, 56 % |
  | DAIRLab pin mass | 19/30/33/14/0 | 85->83, 57->56, 54->56 % | ~100 % | ~0 force reallocated (+0.004 pusher) |
  | ours FIX (ADMM 8) | 106/179/10/4/3 | 83->86 (k 1), 74->84 (k 2) % | 87 % (k 1) | 116 % (k 1), n.s. k 2-3 |
  | ours scale on | 9/12/3/1/37 | 103->101 (k 1) | 30 % (k 1) | forces ~0.04 mu m g |
- With a carrying tip the final QP mostly keeps the projection's split (65-100 % of the final table force is already
  in delta). Its own reallocation does give the pusher a share at 1 kg, roughly as the lever algebra predicts at k 1
  (62 vs 56 %), more table than predicted at k 2-3 (56 vs 39 / 30 %); at pin mass it reallocates ~nothing.
- Released tip (k 0): ours FIX creates most of the table force in the final QP (+0.70 mu m g added, only 18 % from
  delta) = the lambda_tip x1000 lock mechanism; DAIRLab 1 kg inherits 81 % of it from delta.
- Main difference ours vs theirs is the distribution of k: DAIRLab 1 kg has 125 knots with 3-4 carrying tip edges
  (delta table share 58-106 %), ours FIX has 7; ours sits at k 1 (179) or released (106). Fewer carrying tip edges ->
  less pusher force in delta. Why our tip has 1 carrying edge (tip sliding along the face? mu_ee 0.2 vs their 0.42?)
  is open.

### 2026-11-30 ~14:00 per-knot table share by final-QP tip state: released tip = 100 % table (confirmed), but most motion is planned at PARTLY released knots (src-pa)
- Question (user): the final-QP lock (released tip edge -> lam_tip x1000) predicts P -> 0, i.e. 100 % table at knots with
  a released tip; is that what the plans show, ours and DAIRLab's? Per knot, force on the object along the knot's planned
  motion, split pusher / table from the final-QP lam (D lam / dt), classed by how many of the 4 tip edges have
  delta_lam == 0. DAIRLab: pa_replay.py (KN fe / fg / dx added), their exact solver, 200 logged Push-T solves (1 kg, and
  the same states at PA_MASS 0.0226). Ours: propulsion_budget.py (ser cols 6-8 added), 213 robot C3 plans (pinpush_1216 p5,
  1257 p4, 1549 p1 p3) with the run config (per-mass scale on) and with c3.scale_fixed=0.043 (FIX). Script
  scripts/sim/dairlib/kn_share.py. "Table share" = median fg / (fe + fg) over knots with net forward force > 0.05 mu m g.
  | | released 4/4: knots / of planned motion / table share | partly released: knots / motion / table share | carrying 0/4: knots / motion / table share |
  | DAIRLab 1 kg | 28 % / 42 % / 100 % (n 139) | 64 % / 45 % / 88 % (n 186) | 7 % / 13 % / 55 % (n 65) |
  | DAIRLab, pin mass | 1 % / 12 % / 99.9 % (n 19) | 98 % / 86 % / 74 % (n 77) | 1 % / 3 % / - (n 0) |
  | ours, scale on (robot runs) | 45 % / 51 % / 100 % (n 9) | 20 % / 19 % / 96 % (n 16) | 36 % / 30 % / n.a. (n 37, net force ~0) |
  | ours, FIX 0.043 | 13 % / 34 % / 99.5 % (n 106) | 87 % / 66 % / 93 % (n 193) | 0.1 % / 0.2 % / - (n 3) |
  | ours, FIX 0.043, ADMM 3 rho 3 (their setting) | 3 % / 25 % / 99.5 % (n 73) | 97 % / 74 % / 94 % (n 181) | 0.5 % / 0.4 % / - (n 3) |
- Note: "ours" replays use the runs' ADMM 8 (not the FIX default 16). ADMM 3 / rho 3 changes nothing (94 vs 93 %
  table at partly released knots; first knot 87 vs 85 %), so the number of ADMM rounds (final-QP anchoring) does NOT
  explain the table share (hypothesis rejected). First-knot table share ours FIX 85 % vs DAIRLab 1 kg 87 %: the same.
- Algebra for carrying edges (final QP reallocates extra forward force at minimum weighted norm; share of a contact
  group ~ sum a_j^2 / G_j with lever a = forward component of the edge direction): tip edge ~1 (pushing along n, d
  orthogonal), table tangent edge mu_g = 0.46 (2 of 4 per contact) -> table share 1.27 / (1.27 + k) for k carrying
  tip edges, 3 table contacts: 24 % (k 4) .. 56 % (k 1). This is why the pusher gets any share. Measured shares are higher
  (55 % at k 4 at 1 kg, 74-94 % partly released), i.e. the final QP mostly inherits the projection's split (it tracks
  delta): table lambda (weight-carrying, large) always survives the projection with any forward imbalance it has,
  tip lambda (small) is dropped whenever the tip edge has slack. Not decomposed numerically yet.
- Released knots: confirmed, the table carries ~100 % (pusher force median 0.000 mu m g) in all four.
- But released knots carry only 12-51 % of the planned motion. Most planned motion sits at PARTLY released knots (some tip
  edges released, others locked on eta): DAIRLab 1 kg 45 %, pin 86 %, FIX 66 %; table share there is 74-93 %. Fully
  carrying knots (where the one-force toy predicts ~30 % table) are rare: 7 % of knots at 1 kg, ~0-1 % otherwise.
- Scale on is a different failure: forces are ~0 on all classes (horizon mean pusher +0.000, table -0.000 mu m g); the
  pin coasts on its initial velocity with table friction at 0.5 % of mu m g (physics 1.0). That is no propulsion and no friction,
  not a table push. FIX: friction 0.30 mu m g, table propulsive at 41-43 % of moving knots.

### 2026-11-27 ~15:00 scale_fixed sweep (0.02 / 0.043 / 0.09, Isaac s0-21 x 3 passes, Euler): keep 0.043 (src-pa, runs src-f1)
- Runs ~/ci_mpc_runs/isaac_euler/fixsw_p{1,2,3}, 198/198 summaries (fixsw_p2 batch.log has one FAIL rc=-9 for
  FIX02/s4, the summary exists). Pooled with pool_ab.py --base PDGc3pN7A16FIX, 66 scene pairs per arm:
  | scale_fixed | scenes done | goals reached | reach-rate diff vs 0.043 (se) | done better/worse (sign p) | sim s/scene |
  | 0.02 (FIX02) | 48/66 | 151/389 (39 %) | -0.283 (0.037) | 8/14 (0.29) | ~409 |
  | 0.043 (FIX)  | 54/66 | 253/365 (69 %) | - | - | ~268 |
  | 0.09 (FIX09) | 51/66 | 236/359 (66 %) | -0.040 (0.032) | 8/11 (0.65) | ~223 |
- 0.02 is clearly worse: halving s makes the slip penalty 4.6x stiffer (1/s^2), moving toward the per-mass regime
  that stalled the pusher (s 9.7e-4: 9/166). 0.09 is within noise of 0.043 on goals (n.s.), ~17 % faster per scene.
  Optimum is flat between 0.043 and 0.09, drops below; 0.043 stays the default (no significant gain from 0.09).
- Possible follow-up if scene time matters: 0.06 or a longer FIX09 run; not started.

### 2026-11-27 ~14:30 C3+ projection weights made congruent with DAIRLab: u_lam_oo default 0 -> 0.5 (src-pa)
- Projection rule and weights already matched (c3plus.py project(): eta kept iff eta sqrt(u_eta) > lam sqrt(u_lam);
  u_lam 500 / u_eta 0.5 = DAIRLab w_U 0.5 x u_lambda 1000 / u_eta 1, release threshold sqrt(1000) = 31.6). One
  difference: DAIRLab's u_lambda_list gives object-object and object-wall pairs 1 (only pusher-object + object-ground
  get 1000); ours gave every pair 1000 (u_lam_oo = 0 = "use u_lam").
- Change: C3Options.u_lam_oo default 0.5, applied to "oo" and now also "obs" (object-obstacle = their wall group).
  batched_c3 asserts only if such pairs are present.
- Check (scratch uoo_check.py, N 7, ADMM 16, scale_fixed 0.043): single pin (kinds ee + ground) plan bit-identical to
  before; two pins: the 4 oo edges get 0.5, ee / ground stay 500, plan changes slightly (pin travel 1.09 -> 1.01 mm).
- Inert in the current FIX baseline: Isaac PDGc3pN7A16FIX and the robot command have no --multi / --clutter-aware and
  the robot forces pp.n_obstacle=0, so the LCS has no oo / obs pairs; the 80/114 result stands. Remaining
  multi-object differences (only matter with --multi): their object-object mu 0.3 vs ours 0.46 (pp.mu_oo=0 ->
  mu_ground) and their planar object-object contacts (resolve_as_planar_contacts_list).

### 2026-11-27 ~13:00 why C3+ FIX fails goals in Isaac (scale_c3p_ab, 34 of 114): mostly yaw finishing, not push stalls (src-pa)
- 24 / 34: position reached (pos err 1.4 mm median while there) but yaw > ang_tol 0.2 rad at the 90 s timeout
  (0.21-0.91 rad). Median 67 s spent at position, C3 only 41 % of it, 28 mode switches / min (reasons 'at target'
  356 = repos arrived -> C3, 'cheaper sample' 317 = C3 -> repos, 'progress' 51). C3 plans rotation (0.23 rad per
  horizon) but the sampling layer leaves each contact for a "cheaper" one after ~2 s: actual yaw 0.53 -> 0.41 rad,
  0.61 rad total yaw motion. The LS stack has the same failure (17 of its 19 fails; plans 0.000 rad yaw per horizon).
- 8 / 34: one scene (s8): the pushed pin has 3 neighbours 2-5 cm away, one on the push side; reposition never finds
  a valid contact and the tip wanders 0.45 m away for 5 min. Every arm fails s8 (LS 0/1).
- 2 / 34 (s20 g2, s21 g5): pin moved 19 / 40 mm, then at-target / cheaper-sample thrash (34 / 34 switches).
- No FIX failure is the robot-style "tip parked behind the pin" stall in Isaac. Next: yaw-phase fix in the sampling
  layer (hold the contact while the rotation progresses, or a larger c3_to_repos_frac in the yaw phase), A/B in Isaac.

### 2026-11-27 ~12:00 robot "tip parks a few mm behind the pin" stall read with the follow mechanism (src-pa)
- scripts/real/stall_behind.py on the honest-stack runs 1757 / 1809 / 1840 (C3 mode, tip behind, cos > 0.7):
  tracked gap 1-5 mm: 1604 samples in 12 pushes, 1503 of them 1840 push 2 (~80 s): gap 2.19 mm, set-point 2.29 mm
  AHEAD of the tip (= at the perceived pin face), set-point z 8.0 vs tip 8.4 mm (not on the table), planned force 0,
  feed-forward 0, pin 1.2 mm/s. Tracked gap -1..1 mm: 63 samples, pin 23 mm/s (pushes go when touching).
- Reading: the plan does what DAIRLab's does, the tip closes the gap to the face and follows the planned pin, but the
  honest (LS) plan moves the pin ~0 mm, so the set-point sits ON the face with zero press. The real tip lags the
  set-point by ~2.3 mm (static impedance error: matteo LLC has no friction compensation and the integral is off in
  contact), so it never presses: same state, same plan, fixed point. f_ext cannot confirm contact (-0.79 N along
  push in free space = bias). Later robot fixes hit exactly this: --push-integral (11-25, halves standoff), ADMM 16
  (0921 / 0947: standoff gone). C3+ FIX plans pin motion again (set-point inside the pin): robot test pending.

### 2026-11-27 ~11:30 CORRECTION: the tip DOES close the gap and follow in DAIRLab's plans, also at pin mass (src-pa)
- Per knot / friction edge (pa_replay.py, same 66 gap-open plans, true signed distance > 1 mm, median 14.4 mm): one
  tip edge is marked carrying force (delta lam > 0, delta eta = 0) at nearly every knot, and the QP's tip slack on it
  is ~0. The normal gap rate (mean of the 4 Anitescu edges' eta x dt; the +-d_j friction terms cancel) is below 1 mm
  from knot 1 on in 100 % of the 22.6 g plans (median 0.01-0.12 mm) and at some knot in 88 % at 1 kg. Edges zeroed by
  tangential sliding with the gap open: 3 % (pin) / 13 % (1 kg) of knots.
- So the final-QP lock (final_augmented_cost_contact_scaling 1000 on the tip, delta eta = 0) makes the planned tip
  follow the planned pin, as the code says. The ~10:30 entry's "closes vs stays" split measured tip travel along the
  object's motion direction and mixed "follows" with "advances"; that split and its table-eta reading are void.
  The hypothesis "the pin model's projection releases the tip" is falsified.
- What differs at pin mass is only what is followed: planned T motion 6 mm (vs 34 mm at 1 kg), tip QP force ~0.004
  per knot. The tip follows an almost still planned pin, so it barely advances (slip penalty ~1/s^2 ~ 1/m^2 limits y*).
  Caveat: "closed" is in the plan's LCS (gap linearised at x0, phi0 + J dq); the real geometry can differ.

### 2026-11-27 ~10:30 why the tip does not close the gap in DAIRLab's plans: no travel cost, the table's mode switch (src-pa)
- Their code has travel_cost_per_meter (sampling layer) but every shipped config sets it to 0. Inside C3+ there is no
  travel term. Replay breakdown (pa_replay.py, 200 exact Push-T solves, all reproduce within 1 mm at 1 kg; 66 start
  with the tip 1+ mm from the T, true signed distance) of the final QP's own terms:
  | model | plans | n | tip travel | R xy (tip effort) | Q ee | G tip eta | G table eta |
  | 1 kg | closes gap | 27 | +22 mm | 0.025 | 52 | 10 | 29 |
  | 1 kg | does not | 39 | +3 mm | 0.084 | 86 | 83 | 96 |
  | 22.6 g | closes gap | 13 | +20 mm | 0.001 | 47 | 26 | 5240 |
  | 22.6 g | does not | 53 | -7 mm | 0.002 | 52 | 114 | 529 |
  Object Q terms are 10^2-10^4 in all rows.
- (1) Tip effort R xy is 10^-3..10^-1, 3-6 orders below the other terms: moving the tip is free, there is no travel
  trade-off. (2) The EE target in x_des is the object centre (0 mm in all 200), so Q ee pulls the tip IN. (3) The
  projection keeps the tip contact active at most knots (released median 0-3 of 10) and final_augmented_cost_contact_
  scaling 1000 on the tip indices then pins tip eta to 0, so the tip contact is not what holds it back either.
  (4) At 22.6 g, plans that close the gap pay 10x more table-eta consensus (5240 vs 529): pushing makes the pin slide,
  i.e. switches the table contacts from stick to slip against the projection, and that penalty is G/s^2 (s 0.0064 vs
  0.278 at 1 kg). Correlational (no forced-closing counterfactual yet). Corrects the earlier guess that the tip's own
  mode switch is the entry cost.

### 2026-11-27 DECISION (user): plain C3+ FIX is the planner path from now on (src-pa)
- New baseline = Isaac `PDGc3pN7A16FIX`: plain C3+ (λ as decision variable, no limit-surface / quasi-dynamic /
  x_from_rollout) + ADMM 16 + `c3.scale_fixed=0.043`. Reason: close to the LS stack (80/114 vs 90/109 goals, s0-21) while
  keeping C3+'s λ freedom. New Isaac A/Bs should use it as the base. Robot command: docs/robot_honest_test.md.
- Open: scale_fixed sweep (±1 step around 0.043); the remaining gap to LS (70 vs 83 % goals/push); first robot run.

### 2026-11-27 ~10:30 high-level planner moves to the C3+ FIX baseline: FIX landing residuals, FIXLAND A/B + scale_fixed sweep on Euler (src-f1)
- Baseline switch (user, 2026-11-27): Isaac simulation now uses PDGc3pN7A16FIX (decision entry 4ae4ce8).
- FIX on the training clusters s100-151 x 2 passes (Euler fix_data_p1/p2, 104/104 runs, 0 failed): done 34/52 and
  31/52 (PDGlsRCside on the same scenes: 33/52), goals reached 198/315 and 217/316 (66 %).
- FIX landing residuals (631 pushes): along p50 -3.4 mm, |across| 1.2 mm, |yaw| 10.2 deg; |e| p75 4.9 mm but a heavy
  tail: 16 % of pushes miss by > 10 mm (N7A16: 5 %), stopping ~40 mm short, on long pushes (median length 50 vs 30 mm).
  -> `data/landing_residuals_isaac_fix.json` (all pushes incl. misses).
- plan_push landing fix: an along residual from a longer push could put the pin behind its start on a shorter
  candidate; clipped at -push length (physical limit; landing path only, default unchanged). Config
  PDGc3pN7A16FIXLAND (b762ff1). Offline smoke: same pin/target as plain on a training scene, 1.7 -> 7.4 s.
- Euler, running: fixland_p{1,2,3} = FIX vs FIXLAND, s0-21 (22668216/44/47); fixsw_p{1,2,3} = FIX vs FIX02 vs FIX09
  (scale_fixed 0.02 / 0.09, src-pa's sweep, f2ef10e; 22652845/48/49), dirs handed to src-pa for pool_ab.py.
- **RESULT fixland_p{1,2,3} (FIX vs FIXLAND, s0-21 x 3): FIXLAND LOSES.** 7 runs of p1 killed at the 4 h limit
  (rc -9), so 63 / 62 runs; landing model loaded in all FIXLAND runs.
  | | done | pushes | goals reached | gain / push | gain <= 0 | pins left | ok-push time p50 |
  |---|---|---|---|---|---|---|---|
  | FIX | 51/63 | 331 | 243 (73 %) | 1.09 | 22 % | 0.51 | 23.6 s |
  | FIXLAND | 45/62 | 302 | 157 (52 %) | 1.12 | 21 % | 0.85 | 31.8 s |
  Scenes better 2 / worse 6 (sign p 0.29); dgain/push CI -0.14..+0.20. Reach drops in every push-length bin and
  for along-axis and sideways pushes; failures shift from "position reached, angle not" (70 -> 46 %) to "position not
  reached" (30 -> 54 %).
- Mechanism (offline, 36 decision states): FIXLAND picks 30-deg-rotated targets 61 % of the time in sim (plain 18 %);
  offline 0.67 vs plain 0.14, 0.25 with FIX's > 10 mm misses removed. The landing model put the yaw residual on the
  TARGET yaw, so a missed draw (pin ~where it started) was scored as the pin rotated in place to the target yaw, which
  frees it -> rotated targets look robust. LS LAND had the same bias, weaker (rotated 43 vs 16 %, reach 0.80 -> 0.73).
- Fix (opt-in, 7b8e4b2): `plan_push(landing_yaw="progress")`, yaw = start + travelled fraction x planned change +
  residual; residual file key "yaw_mode": "progress" (`data/landing_residuals_isaac_fix_prog.json`, |dyaw| p50 9.6
  deg). Offline rotated share 0.67 -> 0.31. Config PDGc3pN7A16FIXLANDP. Euler: fixlandp_p{1,2,3} = FIX vs FIXLAND vs
  FIXLANDP, s0-21, 11 shards, 5 h (22724653/68/71).
- **RESULT fixlandp_p{1,2,3} (FIX vs FIXLAND vs FIXLANDP, 66 paired pass/seeds; p1 NODE_FAIL rerun 23086579):
  progress-yaw halves the rotation bias, but reach does not recover, so FIXLANDP also loses.**
  | | done | pushes | reached | rotated targets | gain / push | gain <= 0 | pins left |
  |---|---|---|---|---|---|---|---|
  | FIX | 51/66 | 343 | 0.69 | 0.14 | 1.12 | 24 % | 0.52 |
  | FIXLAND | 48/66 | 298 | 0.60 | 0.62 | 1.26 | 14 % | 0.64 |
  | FIXLANDP | 49/66 | 317 | 0.61 | 0.31 | 1.18 | 17 % | 0.64 |
  Scene sign tests p 1.00 throughout; dreach vs FIX -0.19..+0.02 (both landing arms), dgain/push -0.02..+0.34
  (FIXLAND) / -0.10..+0.26 (FIXLANDP). FIXLAND reproduces fixland's direction (fewer, more productive pushes, lower
  reach, more pins left).
- **Correction:** the rotated-target bias is NOT the cause of the reach loss (rotation 0.62 -> 0.31, reach 0.60 ->
  0.61). Planning time is ruled out too (Isaac is lockstep). Reach loss is unexplained; next diagnostic: clearance of
  the landing-aware targets to neighbours at the target and along the path vs FIX's. Landing-aware planning stays
  opt-in, not adopted on the FIX baseline.

### 2026-11-26 ~14:00 high-level planner from the overnight Isaac pushes: planned targets are graspable "by a hair", pushes land ~4.5 mm off -> landing-aware plan_push (Phase 4 piece; src-f1)
- Data (`scripts/rl/push_outcome_data.py`): one row per declutter push from the Euler runs (pre-push poses, pin,
  target, outcome from the next state). TRAIN = night_data s100-151 (635 pushes, PDGlsRCside). HELD-OUT = the s0-21
  A/B runs (3362 pushes, 7 configs). The planner expects 1.52 pins freed per push, but only 1.04 are.
- Why pushes free fewer pins than planned (37-38 % of pushes, both sets):
  - the PUSHED pin itself is not graspable after the push: 62-69 %. Planned clearance slack (clearance - 12 mm margin)
    p50 4-5 mm vs landing error p50 4.3-4.7 mm; pushes that deliver had ~10 mm slack;
  - a pin the push should free stays blocked: 36-37 %;
  - an already graspable pin got broken (collateral): 29-36 %.
- Landing residuals of the pushed pin vs its target, push frame (training clusters, PDGlsRCside): along p50 -2.7 mm
  (pushes stop short inside pos_tol 5 mm), |across| 2.2 mm, |yaw| 22 deg. Robot default N7A16 (s0-21, check only):
  -1.6 mm, 1.5 mm, 9.7 deg.
- Monte-Carlo P(pushed pin graspable at landing) over those residuals is CALIBRATED on held-out s0-21 (1121 pushes):
  predicted 0-0.25 / 0.25-0.5 / 0.5-0.75 / 0.75-1 -> observed 0.10 / 0.35 / 0.60 / 0.84 (AUC 0.75). Expected pins
  left 2.88 vs real 3.04 (planned 2.50).
- Generic boosted outcome models (`scripts/rl/push_outcome_isaac.py`, 23 geometric features, GroupKFold by scene on
  train, then held-out s0-21): "frees fewer than planned" AUC 0.67, collateral AUC 0.64, fail 0.60, time Spearman 0.26.
  Length + yaw alone gets 0.63 / 0.61. Modest; the mechanistic landing model is the stronger lever.
- Planner change (opt-in): `declutter.plan_push(landing=residuals, n_land=16)` scores the EXPECTED pins left over the
  residuals (same draws for every candidate). Runner flag `--declutter-landing`; residuals in
  `ci_mpc_planner/data/landing_residuals_isaac.json` (training clusters only). Offline on s0-21 (64 decision states):
  P(pushed pin graspable) 0.78 -> 0.91, expected pins left 3.94 -> 3.73, planned slack p50 7.1 -> 11.7 mm, same push
  length (30 mm). Planner time p50 1.0 -> 4.0 s (max 12 s).
- **Isaac A/B (landab_p{1,2,3}, s0-21 x 3 passes, seed-sharded so pairs share a node): LAND WINS on push quality,
  trend on done** (replication below halves the effect). Landing model loaded in 66/66 LAND runs, 0/66 base.
  | | done | pushes total | gain / push | pushes with gain <= 0 | pins left at end |
  |---|---|---|---|---|---|
  | N7A16 (robot default) | 50/66 | 365 | 1.05 | 25 % | 0.53 |
  | N7A16LAND | 54/66 | 308 | 1.27 | 11 % | 0.41 |
  Scene-bootstrap 95 % CI (LAND - base): gain/push +0.11 .. +0.34, wasted-push share -19 .. -8 pts, pushes -92 .. -24
  (all exclude 0). Done: scenes better 6 / worse 2 / tie 14 (sign p 0.29), run pairs 10 / 6: positive, not significant.
  Mechanism as predicted offline: targets with slack for the ~4 mm landing scatter -> the pushed pin is graspable when
  the push ends, fewer re-pushes (pushes -16 %). Planner time +3 s per decision (offline 1 -> 4 s) not yet in sim time.
  Real-robot caveat: DECLUTTER_REALISTIC (robot residual model, line ~10174) found no gain on the robot (residual
  scatter |side| p75 11 mm); this is the Isaac controller's scatter (3.6-4 mm), so robot transfer is untested.
- Robot-stack residuals (n7a16_data_p1 = N7A16 on s100-151, 323 pushes, training clusters): along p50 -2.1 mm,
  |across| 1.4 mm, |yaw| 9.8 deg, |e| 3.9 mm vs the PDGlsRCside residuals used above -2.7 / 2.2 / 22.4 deg / 4.1 mm.
  -> `data/landing_residuals_isaac_n7a16.json`, config PDGlsRCsideN7A16LAND7. Running on Euler: land7_p{1,2,3}
  (22556390 / 22556499 / 22556565) = N7A16 vs LAND vs LAND7, s0-21, 8 shards: one pre-registered comparison (residual
  source matched to the controller, chosen from training data, not tuned on s0-21) + replication of the LAND win.
- **Replication + LAND7 (land7_p{1,2,3}, 66 runs per config): the LAND effect shrinks to +0.06 pins/push (CI includes
  0); LAND7 = LAND. Pooled over both A/Bs (6 passes) the push-quality gain holds but is half the first estimate.**
  | land7 passes | done | pushes | gain / push | gain <= 0 | pins left |
  |---|---|---|---|---|---|
  | N7A16 | 55/66 | 343 | 1.16 | 18 % | 0.30 |
  | N7A16LAND | 56/66 | 320 | 1.22 | 14 % | 0.39 |
  | N7A16LAND7 | 58/66 | 328 | 1.21 | 16 % | 0.30 |
  - Scene-bootstrap dgain/push: LAND - base -0.06..+0.18, LAND7 - base -0.07..+0.18, LAND7 - LAND -0.13..+0.15.
    Done: no comparison near significance (scenes 4/5, 5/4, 3/2). Same picture on the 45 hardware-paired seeds (all 3
    configs in the original job).
  - Pooled base vs LAND, 6 passes (132 runs each): gain/push 1.10 -> 1.24, CI +0.05..+0.23; wasted pushes 22 -> 13 %;
    pushes 708 -> 628; done 105 -> 110 (scenes 6 better / 4 worse, p 0.75). Sim time per scene equal (254 vs 255 s).
  - Why smaller: the base had a better replication (1.05 -> 1.16 gain/push, wasted 25 -> 18 %) with the same code, i.e.
    pass-to-pass Isaac noise of ~0.1 pins/push. The first A/B's effect was partly a weak base draw.
  - LAND7 = LAND: the narrower robot-stack residuals (yaw 10 vs 22 deg) don't change decisions measurably; the
    along/across scatter (~4 mm), which is nearly the same in both, is what moves the targets.
  - Verdict: landing-aware goals = small real push-efficiency gain (~10 % fewer pushes, fewer wasted pushes), no
    measurable effect on scenes finished, +3 s planning per decision. Keep opt-in; not a robot default on this evidence
    (and the robot's scatter is ~3x Isaac's, where DECLUTTER_REALISTIC found nothing).
  - Incidents: LAND7 residual file was a bare list (runner expects {note, residuals}) -> all early LAND7 runs crashed
    and the next runs in the same slots failed too ("controller already loaded"); fixed c716e8c, missing runs re-run
    (skip-finished), so 21 of 66 seeds per config ran on other nodes than their pairs (hardware-paired subset above).
- Fits docs/PLAN_principled Phase 4 (stochastic push outcomes, expected cost). The collateral share (29-36 %) is what
  Track C's real-push neighbour-risk model (`scripts/rl/push_outcome_model.py`) targets: next term for the same score.
- Incident: my first version of the Isaac outcome script overwrote Track C's push_outcome_model.py (8ab603a). Restored
  byte-identical from 803eb95 in f465491; mine is push_outcome_isaac.py.

### 2026-11-26 ~22:45 Isaac A/B: PLAIN C3+ (lambda as decision variable, no limit surface) with LCS scaling fixed / off goes 9/166 -> 80/114 goals (src-pa)
- Out ~/ci_mpc_runs/isaac_c3plus/scale_c3p_ab, 88 runs (4 arms x scenes s0-21, pin declutter, 3 parallel, 510 min,
  0 failed). Plain C3+ = robot default with LS_SETS removed (no quasi_dynamic / limit_surface / x_from_rollout).
  Scene-paired vs plain C3+ (pool_ab.py, exact sign test on "done" = all pins graspable):
  | arm | done | goals reached / pushes | mean sim / scene | better/worse vs C3+ | sign p |
  | C3+ (scale on, s = ||A||/||D||) | 6/22 | 9/166 (5 %) | 11.1 min | - | - |
  | C3+ FIX (c3.scale_fixed=0.043, 1 kg weighting) | 14/22 | 80/114 (70 %) | 4.6 min | 9/1 | 0.021 |
  | C3+ NOSC (c3.scale_lcs=False) | 17/22 | 70/115 (61 %) | 4.7 min | 11/0 | 0.001 |
  | LS stack (PDGlsRCsideN7A16, robot default) | 18/22 | 90/109 (83 %) | 3.6 min | 12/0 | <0.001 |
- Plain C3+'s 6 "done" scenes reached 0-1 goals each: pins became graspable by incidental contact, not by planned
  pushes. With per-pin-mass scaling C3+ cannot push a 22.6 g pin to a goal at all (the slip penalty acts as 1/s^2 ~
  1/m^2, the plan keeps the pusher back; see 13:45 entry). Fixing s to its 1 kg value or switching scaling off
  restores it. FIX reaches more goals per push (70 vs 61 %); NOSC completes more scenes (17 vs 14) and needs more
  repositions per push (17.4 vs 12.9). Both differences between FIX and NOSC are n.s. here.
- Remaining gap to the LS stack: 70 vs 83 % goals/push, 4.6 vs 3.6 min/scene. The "viol" column of
  declutter_report is in scaled units, so it is not comparable across the arms.
- Next: plain C3+ FIX vs NOSC head-to-head on more scenes (Euler) before choosing the C3+ default; then try FIX
  values around 0.043 (non-monotone, ±1 step). Not run on the robot.

### 2026-11-26 ~14:30 LCS scaling off / fixed in OUR planner: offline the pusher drives forward; Isaac A/B running (src-pa)
- New C3Options.scale_fixed (> 0 replaces s = ||A||/||D||; default 0 = unchanged). Offline (propulsion_budget.py,
  213 plans of pinpush_1216 p5 / 1257 p4 / 1549 p1 p3, run configs), first knot:
  | | scale on (current) | scale_fixed 0.043 (1 kg weighting, true pin mass) | scale_lcs off |
  | planned pusher v | -7.6 mm/s | +44 mm/s | +21.5 mm/s |
  | pusher force | +0.000 N | +0.013 N | +0.33 N |
  | table share of forward force | 100 % | 85 % (DAIRLab Push-T ~87 %) | -203 % |
  | table normal / m g | 1.00 | 1.04 | 1.83 (unphysical) |
  | planned pin travel / horizon | 5.4 mm | 28.5 mm | 28.8 mm |
  | exact LCP pin v, same first input | 0 | 0 (p90 +33 mm/s) | +192 (p10 -678, p90 +806) mm/s |
  Fixed scale = their regime (artefact kept, pusher forward); scale off = loose, wild plans.
- Isaac A/B (local, 3 parallel, s0-21): N7A16 (robot default) vs N7A16NOSC (c3.scale_lcs=False) vs N7A16FIX
  (c3.scale_fixed=0.043), out ~/ci_mpc_runs/isaac_c3plus/scale_ab. Not on the robot.

### 2026-11-26 ~13:45 the mass effect is C3+'s LCS scaling (slip penalty ~ 1/m^2); visual derivation published (src-pa)
- Grid on their solver (pa_replay, 7 masses x 6 goal distances x 50 logged solves; pa_grid_summary.py): pusher-forward
  share ~0 for m <= 0.05 kg at any distance, rises with d for m >= 0.1, mass-independent above ~0.25 kg.
- Single lever scale_lcs OFF (PA_SCALE_LCS=0): mass effect gone. 22.6 g: pusher travel -0.9 -> +5.8 mm (k 1),
  -1.2 -> +20.3 mm (k 2.5); planned glide 0.06-0.12 d -> 0.95 d for every mass. 1 kg changes little (9.6 -> 11.4 mm).
- Mechanism (pa_scale.py): LCS::ScaleComplementarityDynamics s = ||A||/||D|| = 0.278 m (object rows dominate ||D|| from
  10 g to 2 kg; EE rows 2.86); the solver works on lam/s, eta/s with fixed G -> physical consensus weight 1/s^2:
  12.5 at 1 kg, 24 500 at 22.6 g (x1900, = the 11-24 slip-stiffness factor). eta (gap / slip) is kinematic -> light
  models plan almost no sliding (glide/d fits 1/(1 + (0.12/m)^1.1), rms 0.09; the quadratic sketch predicts exponent 2:
  directional only), and the pusher advances only when the plan moves the object (6 % of plans < 2 mm planned travel,
  74 % at 80-200 mm). Goal distance is a separate lever (it acts with scaling off too).
- Page: https://claude.ai/artifact/A8nm3EhBf94TzZkiugpQnN (private). Next candidates (Isaac, single levers): scale_lcs
  off / fixed scale; 1 kg model + 15 cm look-ahead; progress window ~1 s.

### 2026-11-26 ~13:15 why THEIR plan drives the pusher forward and ours does not: model mass AND goal distance (their solver, single levers) (src-pa)
- pa_replay.py with PA_MASS / PA_GOAL_K on 100 logged exact Push-T solves (one lever each; their solver otherwise exact):
  | variant | pusher v1 | pusher travel / horizon | plans with pusher > 5 mm forward | table force (mu m g) |
  | theirs: 1 kg, logged sub-goal (median 41 mm) | +12 mm/s | +10 mm | 62 % | +0.285 |
  | model 0.1 kg | +5 | +2 | 45 % | +0.233 |
  | model 22.6 g (pin) | -14 | -1 | 19 % | +0.033 |
  | sub-goal 5x closer (~8 mm) | -47 | -3 | 24 % | +0.105 |
  | pin mass + close goal | -21 | -1 | 18 % | +0.042 |
- => Their solver under OUR conditions backs the pusher off like our robot plans (-8..-22 mm/s, 11-23). The forward
  pusher path appears only when the requested object motion needs a large force (m x dv: heavy nominal model + far
  sub-goal; their lookahead_step_size 0.15 m): then the G/U-penalised phantom table force gets expensive and the pusher
  must advance. Light model or near goal -> the table cheats ~free. Fits the 11-24 negative (1 kg planner alone, short
  goals kept). Progress check: ours is the same dairlib rule (config-cost drop 0.5) but the window is ~3.4 s
  (progress_loops 48 at 70 ms; earlier robot runs 64 / drop 0.1 = 12-15 s) vs theirs ~1 s (35 loops at ~33 Hz).
- Next (Isaac, single levers, not robot first): (1) progress window ~1 s; (2) 1 kg nominal model + 15 cm look-ahead
  sub-goal along the push line (together, mass alone failed 11-24); (3) both.

### 2026-11-26 ~12:30 DAIRLab's EXACT Push Anything sim (their docker image) runs; their plans carry the propulsion artefact too; progress = pusher path + reposition loop (src-pa)
- Setup (scripts/sim/dairlib/, README in run_pa_sim.py docstring): image xuanhien070594/push-anything-env (sha256 2dc5538),
  container `pa-exact`, clean clone ~/ext/dairlib_docker @9d988c8 built inside with their `bazel build ...` (13.8 min),
  launched by THEIR procman script start_experiment_no_logs (procman_headless.py: libbot2's headless sheriff exits /
  demotes before its first 1 Hz order, so it never launched anything; the driver keeps sending orders like the GUI).
  Scoring passive over LCM (their goal test 2 cm / 0.1 rad), --lcmlog records everything (3.3 GB / 15 min).
  Earlier native-build runs (two stacks in parallel, rtf 0.89) are INVALID (Push-T pushed off the workspace).
- Mass: every controller model is 1.0 kg / ixx 0.003 (paper: identical model); sim objects: push_t demo 1.0 kg (=model),
  letters + push_t_white 0.05 kg (20x lighter than the model).
- Push-T exact, alone, 15 min: **23 goals in 898 s sim (~39 s / goal), rtf 0.98.**
- Their published plan forces are NOT the ones that move the planned object: end_on_qp_step false -> lambda/u
  exported = projection delta, x = LCS rollout with the last QP lambda. QP split via offline replay
  (~/ext/c3/compare/pa_replay.py: their LCS / costs incl. quaternion-dependent Q / workspace constraints / OSQP
  settings in pyc3): **200/200 logged plans reproduced within 1 mm** -> exact. First knot, along the planned push:
  pusher **+0.038 mu m g**, table **+0.245 mu m g** (~87 % of the forward force), table friction vs planned slip
  **-0.42** (physics +1.0: the table propels). Phantom plans (plan >= 2 mm, actual < 1 mm) **32 %** of 12 427
  C3-mode plans (our robot sweep 74 %); planned 38 mm vs actual 9.8 mm per 0.75 s horizon.
- Why it still works (pa_mechanism.py, all C3-mode plans): object motion follows the ACTUAL pusher path
  (corr 0.80) not the planned object motion (0.31); 65 % of plans drive the EE > 5 mm forward along the push
  (median +10 mm / horizon, v1 +20 mm/s) and the OSC tracks it (set-point lead 0.13 mm; OSC lambda_e ~0, force
  tracking effectively inert) -> geometric pushing. Stalls are cut by the progress check: C3 only 42 % of the time,
  288 "unproductive in C3" -> reposition switches in 15 min (~every 3 s of pushing); all goal progress in C3
  (3.3 m vs -0.02 m while repositioning).
- 4-object exact (G R A S, 0.05 kg sim / 1 kg model), alone, 30 min: **2 all-4 goals in 1797 s sim** (rtf 1.00), then
  stuck ~26 min on A (yaw error ~pi, 3.3 cm). Paper hardware: 5.3 min / 4-object goal. Untouched objects 160-360 mm
  from the EE are planned to move 10-40 mm / horizon (the phantom-neighbour motion of multi-object C3, cf. 11-19).
- Deciding variable (pa_mechanism.py --max-dist 120, plans with the EE near the object), phantom % vs planned EE
  travel along the push:
  | | plans with planned EE > 5 mm | phantom all | phantom if planned EE <= 0 | phantom if > 5 mm |
  | Push-T | 71 % | 31 % | 9 % | 37 % |
  | 4-obj G / R | 76 / 68 % | 45 / 34 % | 54 / 38 % | 43 / 29 % |
  | 4-obj A / S (stuck ones) | 21 / 14 % | **78 / 82 %** | 87 / 85 % | 43 / 37 % |
  Moving plans: actual object motion follows the actual EE path (corr 0.48-0.87) more than the plan (-0.08..0.52).
  4-obj mode budget: C3 53 %, 402 "unproductive in C3" -> reposition switches in 30 min.
- **Answer (why the artefact hurt us, not them):** they have the same propulsion artefact (table supplies ~87 % of
  the planned forward force, friction sign reversed). Their stack makes progress only when the plan ALSO drives the
  pusher forward (then the OSC-tracked path shoves the object geometrically); when it does not (planned EE <= 0, as
  in our light-pin plans: -8..-22 mm/s), their phantom rate is 78-87 % = our 74 % and they stall too (A: 26 min).
  What hides it: (1) 1 kg nominal model on every object -> forward pusher paths far more often (cf. 11-23 mass test);
  (2) light real objects (0.05 kg) are shoved easily by that path; (3) a progress check that abandons a stalled push
  after ~3 s of C3 and resamples the contact (288 / 15 min Push-T, 402 / 30 min 4-obj). Caveat: 11-24 closed loop
  found the 1 kg planner alone no gain in push_env -> the forward-path + fast-abandon combination is the candidate,
  to be tested as one lever at a time in Isaac. Not done: QP force split for the 4-object case (replay is Push-T only).

### 2026-11-26 ~13:30 batched C3+ P1b: fused Triton kernels ~2x (4090) / ~3.5x (A100) on the QP; Ruiz scaling NEGATIVE; rho carry halves iterations but fails the u0 gate (src-f1)
- Fused kernels (`c3plus/batched_qp_triton.py`, opt-in `backend="triton"` in solve_qp / solve_batch): one program per
  problem runs the ADMM iterations between rho adaptations (folded affine pass: only K, Qvv^-1, P d per knot), and the
  12-knot Riccati factorization (tl.dot FP64, Gauss-Jordan 7x7). Parity with the torch reference: |dX| 1.7e-8 after 150
  iterations, K / Qinv 4e-13. Full C3+ u0 statistics are identical, best sample 535 / 537. Also: solve_batch output
  assembly is batched on the device (identical to 2e-16).
- Speed (`scripts/rl/c3_batched_check.py p2 --backend`, 3000 regression-set solves; local box loaded by another
  user's Drake build / sim, so +-20 %):

  | | torch | triton |
  |---|---|---|
  | 4090 (local), GPU QP time per C3+ solve | ~1.2 ms | ~0.62 ms (end to end 0.8 ms) |
  | A100 80GB (Euler), us / QP, batch 11.5k (`c3_triton_check.py qp`) | 75 | 21 |
  | A100, end to end per C3+ solve, batch 9.4k (before the assembly fix) | 1.06 ms | 0.56 ms |
  | A100 40GB (rerun after the assembly fix; Euler gave the 40GB card for an 80GB request), end to end, batch 9.4k | 1.19 ms | 0.64 ms |
- The assembly fix did not change A100 end to end (0.56 -> 0.64 ms on a different card). There, the remaining ~0.4 ms
  outside the fused QP kernels (~0.21 ms per solve) is the per-QP torch glue (stage_terms, projection, rho adaptation)
  and the input stacking.
- Why not ~10x on the 4090: the factorization is FP64-bound (4090 FP64 1/64 rate) with 19 -> 32 tile padding (~8x
  wasted MACs). The iteration kernel runs at ~20 % of FP64 peak, latency-bound: 168 regs / thread -> ~12 warps / SM,
  each a chain of dependent loads + reductions. Variants (A^T reduction axis, A / B reloaded per knot) gave no gain.
- Ruiz equilibration (`solve_qp(ruiz=k)`, OSQP-style, one diagonal per problem shared over knots, + cost scaling): NEGATIVE.
  Transform verified (mild random scaling converges to the same optimum, 6e-8). Mechanism: with the "hess" penalty
  rho_i = rho_rel * H_ii, box-ADMM is invariant under diagonal variable scaling (D_i^2 scales H_ii and rho_i alike), so
  Ruiz changes nothing: ruiz 3 == ruiz 10 exactly. OSQP's uniform rho on the scaled box rows (rho e^2) does NOT converge
  in 3000 iterations: Ruiz drives Dx to 1e-5 and e to 1e5 on this LCS. The convergence limit is the dynamics coupling,
  which no diagonal fixes.
- Iteration count (opt-in `qp_tol` per-problem early stop; `warm_qp` modes; caps first / warm / final 150 / 150 / 300 unless noted):

  | mode | QP iterations per C3+ solve (mean / p50 / p90) | full-solution u0 p99 | best sample |
  |---|---|---|---|
  | cold, fixed (default) | 1500 | 0.056 mm | 535 / 537 |
  | cold, tol 1e-4 | 1388 / 1425 / 1475 | 0.057 mm | 535 / 537 |
  | cold, tol 1e-5, caps 500 / 500 / 1000 | 1853 / 1875 / 2000 | **0.025 mm** | 535 / 537 |
  | full (z, y, rho) carry, tol 1e-4 | 752 / 600 / 1175 | 2.5 mm | 535 / 537 |
  | (z, lambda) carry, rho reset | 1357 / 1425 / 1475 | 0.049 mm | 535 / 537 |
  | rho carry only, tol 1e-4 | **644 / 425 / 1225** | 2.0 mm | 535 / 537 |
  | rho carry only, tol 1e-5, caps 500 / 500 / 1000 | 1027 / 425 / 2427 | 0.28 mm | 535 / 537 |
- Reading: (1) a cold QP needs ~200 iterations to reach 1e-5, so the fixed 150 slightly under-iterates. (2) The speed-up
  of a warm start comes entirely from the carried ADMM-adapted rho (z / lambda alone save nothing). It cuts the median 4x,
  but leaves a slow tail with stale rho, and C3's non-convex projection amplifies the small QP differences
  (u0 p99 0.28-2 mm vs the gate's 0.1 mm). Not adopted. The default stays cold / fixed. (3) Next real levers: a CUDA
  kernel without padding (thread per problem), or an A100 for FP64. For P3 (push_env batched), the CPU LCP rollouts and
  the LCS factory will dominate before the QP does.

### 2026-11-26 ~12:00 CORRECTION: Euler ignores the requested GPU type for array tasks; the N7 A/B configs ran on different hardware within passes 1-4 (src-f1)
- sacct of the Isaac arrays: tasks requesting `nvidia_geforce_rtx_3090` got 3090, 4090 or Quadro RTX 6000 (Turing). E.g.
  n7ab_p4 = 5 x 4090 + 1 x 3090, n7ab_p5 = 6 x Quadro, night_ab_p1 = 9 Quadro / 4 3090. The "6x3090" in the entries
  below is wrong. The c3gpu benchmark "4090" job also landed on a Quadro (TresPerJob gres/gpu:1, type dropped).
- c3plus_batch `--shard I/N` split (config, seed) runs as runs[I::N] with seed-major order. With 3 configs and 6
  shards, each config was bound to 2 fixed shards: N7 = shards 0/3, A16 = 1/4, TOL1 = 2/5. So within a pass the configs
  ran on different nodes, e.g. p1 N7 on a 3090 + unknown, A16 and TOL1 on Quadros.
- Effect size: median planner wall per config is similar on Quadro and 3090 nodes (N7 96-100, A16 122-131 ms). Only the
  4090 nodes (p4) are faster (N7 83, A16 97 ms). Sim-time latency p90 is 17-33 ms everywhere. The same-hardware passes
  agree with the pool: p5 (all Quadro) N7 16 -> A16 18 (+5 / -3), and src-58's local pass 17 -> 19. Together with the
  robot (approach 19 vs 4.9 mm/s), the ADMM 16 verdict stands, but the pooled p 0.009 is not a clean hardware-controlled
  number.
- Fix: `--shard` now splits by SEED (all configs of a seed in one task, so scene pairs share hardware). run_batch.sh
  already logs nvidia-smi per task. Treat GPU_TYPE as a request, not a guarantee.

### 2026-11-26 ~11:30 push_env: --period 0.08 vs 0.07 on N 7 + admm 16 gains NOTHING (slight minus, n.s.) (src-f1, for src-58)
- Cells `~/ci_mpc_runs/rl/sbi_contact/per_a16_p0{70,80}`: diag_cfg N 7 jobs x 3 seeds = 429 pairs, admm 16. Per-cycle
  latency drawn from the 759 robot admm 16 solves (pinpush 0921 + 0947: median 57, p90 73 ms; 15 % > 70, 3.7 % > 80 ms).
  Euler CPU, 0 errors. Scored with `score_diag_cells.py`.

  | period | succ | nb | repos | episode t | C3 t | approach mm/s |
  |---|---|---|---|---|---|---|
  | 0.07 | 0.55 | 0.28 | 1.61 | 6.1 s | 4.0 s | 14.6 |
  | 0.08 | 0.52 | 0.29 | 1.64 | 6.4 s | 4.3 s | 14.4 |
- Paired success at 0.08: -0.033 +- 0.020. In the sim, 0.08 removes most overruns but replans every cycle 14 % less
  often, and that costs slightly more than the occasional late plan at 0.07. The sim does not model robot-side costs of an
  overrun (e.g. trajectory hand-over glitches), so a robot run at 0.08 is a valid check of those. Without such a robot-side
  problem, keep 0.07.

### 2026-11-26 ~10:00 FINAL pooled N7 ADMM A/B (5 Euler passes + 1 local, 131 scene pairs): ADMM 16 wins, TOL1 neutral (src-f1 + src-58)
- `scripts/isaac/pool_ab.py` (src-58) over `~/ci_mpc_runs/isaac_euler/n7ab_p{1..5}` + `~/ci_mpc_runs/isaac_c3plus/n7_admm_ab`.
  p5 lacks N7/s7: rc -9 = most likely c3plus_batch's own --job-timeout (5400 s per run; no OOM in the job logs), so that pair is dropped.

  | arm vs N7 (admm 8) | done base -> arm | scenes better / worse | sign p | reach-rate diff | passes where arm is better / worse |
  |---|---|---|---|---|---|
  | N7A16 | 96 -> **112** | 25 / 9 | **0.009** | -0.059 +- 0.019 | 5 better, 1 tied (p4 15 / 15) |
  | N7TOL1 | 96 -> 99 | 13 / 10 | 0.68 | -0.045 +- 0.020 | mixed (local 17 -> 13, p5 16 -> 13) |
- A16 is the robot candidate: N 7 honest stack + `--admm 16`. It finishes ~17 % more scenes, with a ~6-point lower per-push
  reach rate and more repos per push. The converged plans need fewer pushes to make the scene graspable, but each push
  converges more often to "stop / reposition". TOL1 (adaptive stop, cap 32) does not reproduce the gain. So the gain needs
  the full 16 rounds, not just a converged last round: TOL1 stops at the tolerance (viol 0.7 vs A16 0.1).
- Robot check to do: wall solve on the workstation is 51 -> 69 ms (local N7 vs N7A16), fine for the 70 ms period with
  plan_lat charged. The replay result (approach plans ~0.6 -> ~50 mm/s once converged) is what to look for on the FR3.

### 2026-11-26 ~09:20 ROBOT pinpush_0921: ADMM 16 confirms the mechanism (approach 2-4x faster, standoff gone)
- Command = 1848 (impedance + --push-integral on, N 7 honest stack, no declutter cost) with --admm 16 only; link fix:
  irqbalance stopped + NIC IRQ 130 back on 14-15 (had drifted to CPU 10). No reflex.
- vs 1842 / 1848 (ADMM 8): pushes 7, graspable 5, neighbour 1 (1848: 7 / 5 / 2); C3 approach set-point median 19.1 mm/s
  (8.6 / 4.9); C3 time 1.9 s / push (1.8 / 3.7); static share 0.07 (0.08 / 0.36); progress repos 0.00 / push (0.00 / 0.29);
  cheaper-sample switches 1.14 (0.75 / 0.57); median push 3.6 s (0.8 / 3.8).
- COST: C3 solve median 61 / p90 74 / max 90 ms (ADMM 8: 45-49 / 55-57 / 70-83); 20 % of solves exceed the 70 ms period.
  No visible harm in this run, no margin left. Options if needed: fewer evaluated candidates per cycle, period 80 ms, or
  ADMM 12 (replay: motion appears at viol < ~1 = ~16 rounds, so 12 needs a check first).
- REPEAT pinpush_0947 (same command, fresh layout): 8 pushes (one 0.1 s contact stop), 6 graspable, 0 neighbour stops,
  static 0.066, repos 1.71 / push; approach 18.7 mm/s, C3 2.0 s / push, progress repos 0.00, cheaper-sample 1.57 / push;
  solve 65 / p90 75 / max 89 ms, 24 % over 70 ms. => ADMM 16 effect REPLICATES (approach ~19 mm/s, static ~7 %, no
  progress-rule repos); more cheaper-sample switches (1.14-1.57 vs 0.57); solve time over the period in ~1 / 4 cycles.
- Run B pinpush_0958 (--admm 8 --declutter-cost = Isaac-validated N 12 config): INVALID, hardware - push 1 fine
  (graspable 1.2 s), then camera_1 stopped answering on USB (113 x "Device response size(0)" in camera_1.log), pin_tracker
  1428 fits / 0 ok, push 2 aborted "no pin track at the look pose after 62 s". Same failure class as camera_2 stalls 11-25;
  both Geminis on USB bus 2 (one controller). Fix: replug; if recurring, move one Gemini to another controller. Rerun B.
- Run B rerun pinpush_1004 (--admm 8 --declutter-cost, after camera_1 replug; cameras OK): 5 pushes, 3 graspable, 1
  neighbour, push 5 ABORTED by the force guard: during the C3 descent the tip landed on a pin top (stopped at z 11.9 mm,
  sp 8.0, f_z -11.5 N, 21 mm from the target centre). Approach set-point 99.4 mm/s (= the 0.1 m/s max_speed), C3 0.7 s /
  push, median push 1.0 s, static 0.06; SOLVE 78 / p90 86 / max 94 ms, 75 % over the 70 ms period (N 12 heavier).
  => B is ~3x faster as Isaac predicted but over the compute budget, and its full-speed approach + descent likely
  contributed to the landing (n = 1). DECISION PROPOSAL: robot default = A (N 7 honest + --admm 16 + push integral):
  0921 + 0947 = 14 pushes, 11 graspable, 1 neighbour, 0 aborts. B only after its solves fit the period (fewer evaluated
  candidates or 80 ms) and a descent clearance check.
- pinpush_1017 (A + --period 0.08): push 1 ok, push 2 force abort f_z -9.1 N: tip stopped at z 11.9 mm (pin top) at
  (467, -44) mm; wrist video: the tip sits on the pin directly beneath it. Tool tip was recalibrated this morning (user).
- LOOK-BEFORE-LANDING replay (scripts/real/check_descent_clearance.py; fresh pin_detect_zed detection from both wrist
  cameras at the hover point, clearance where the tip passes pin-top height 13.5 mm; 0921 / 0947 / 1004 / 1017: 22
  descents, 2 landings): fresh detection flags 1 / 2 landings, 1 / 20 false alarms; the runner's own MAP flags 1 / 2,
  2 / 20. 1004: map clearance -4.8 mm = C3 descended into a pin footprint its own map showed (descent ignores other
  pins' tops). 1017: map +4.5, fresh +7.0 mm = invisible to both: the tool occludes the spot beneath its tip from both
  wrist cameras at hover (likely stale / wrong pin pose; target tracker vs scan yaw differed 31 deg).
  => wrist "look before landing" cannot see the critical spot. Principled fixes (sim first): (1) other pins' tops as
  obstacles in C3's descent / landing-point choice (would have prevented 1004); (2) landing = recoverable contact event:
  resistance above push height during a descent -> stop, lift, mark occupied, replan (force saw both landings).
- Next: repeat ADMM 16 on a second layout before more tuning; the Isaac-validated declutter-cost config (N 12) is the other
  candidate (robot stack ~2x repos / time in Isaac).

### 2026-11-26 ~06:30 Euler Isaac N7 ADMM A/B (robot's stack, s0-21 x 3 passes): ADMM 16 WINS on done, TOL1 in between (src-f1)
- Configs: src-58 f88154f PDGlsRCsideN7 / N7A16 / N7TOL1, i.e. PDGlsRCside minus --declutter-cost (N 7, the pinpush
  1842 / 1848 stack). Runs: `~/ci_mpc_runs/isaac_euler/n7ab_p{1,2,3}`. Euler jobs 22464160/62/63, 6x3090 each, 198 / 198 runs.

  | config | done (3 passes) | per pass | scenes better / worse vs N7 (sign p) | pushes / reached | repos / push | viol | wall ms med | sim lat ms med / p90 |
  |---|---|---|---|---|---|---|---|---|
  | N7 (admm 8) | 48 / 66 | 17 / 15 / 16 | - | 383 / 314 | 7.7-8.6 | 2.2-2.4 | 99 | 0 / 17 |
  | N7A16 | **60 / 66** | 20 / 22 / 18 | 8 / 1 (0.039) | 343 / 280 | 9.9-11.9 | 0.1-0.2 | 128 | 17 / 33 |
  | N7TOL1 | 54 / 66 | 17 / 18 / 19 | 4 / 0 (0.125) | 361 / 286 | 9.2-11.1 | 0.7 | 107 | 0 / 17 |
- On the robot's stack, converged ADMM helps where it hurt on N 12 (Isaac A16 / TOL1, push_env N 12 grid). A16 wins in
  every pass. The reach rate is unchanged (~85 % for N7 and A16), and it needs ~10 % fewer pushes for more done scenes.
  Repos per push rise (8 -> 10-12), so the per-push "approach but don't push" metric moves the wrong way while the task
  metric improves. This matches push_env N 7 (neutral within +-0.04) only loosely: push_env scores single pushes, Isaac
  scores whole declutter scenes.
- Euler numbers compare only with each other (wall ~1.3-2x the workstation's). The direction still has to be checked against
  src-58's local N7 batch (~06:50) before A16 is proposed for the robot.

### 2026-11-26 ~05:00 push_env ADMM x latency grid: latency does NOT explain the converged-ADMM loss; at N 12 converged plans are worse (src-f1 + src-58)
- Question: Isaac A16 and TOL1 (src-58, local, 2 batches) reach ~91 % vs 100 % of push goals, with more repos, and their
  sim-time plan latency doubles. Is the cause the later plans or the converged plans themselves?
- Grid: src-58's diag_cfg push_env jobs (400 pushes, 143 N 7 honest + 257 N 12 default, robot per-push plan_lat), with
  admm {8, 16} x plan_lat {x1, x1.36 (measured wall ratio), x2 (Isaac sim-latency ratio)}. Same seeds / scenes, run on
  Euler CPU: `~/ci_mpc_runs/rl/sbi_contact/diag_lat_a{8,16}_x{1p36,2p0}`. First submission: 400 / 400 errors, because
  rand["perc"] was a workstation path. Inlined the dict and resubmitted (src-58 fixed sbi_calib.FIXED at the source).
- Paired success vs a8 x1 (src-58 score_diag_cells.py):
  - N 7: everything within noise (a16 x1 -0.021 +- 0.038, a16 x1.36 -0.028, a16 x2 +0.049 +- 0.040).
  - N 12: a16 x1 -0.074 +- 0.023, a16 x1.36 -0.117 +- 0.025, a16 x2 -0.121 +- 0.024, a8 x1.36 +0.008, a8 x2 -0.054 +- 0.022.
- So the measured latency increase costs nothing at admm 8. On N 12, converged ADMM gives worse plans at every latency.
- CAVEAT (src-58): Isaac PDGlsRCside carries --declutter-cost, which makes it an N 12 stack, and so does the Euler overnight
  A/B above (summary args N 12, declutter_cost position). The robot's pinpush 1842 / 1848 ran declutter_cost '' (N 7).
  So no Isaac test of A16 / TOL1 on the robot's stack exists yet. src-58 is running PDGlsRCsideN7 / N7A16 / N7TOL1
  (s0-21) locally until ~06:50.

### >>> MORNING SUMMARY 2026-11-26 (overnight, principled-fixes plan; details in the entries below) <<<
| Track | Result | Status |
|---|---|---|
| 0 calibrated sim | 3 posteriors, all at prior edges = sim STRUCTURALLY wrong, not mis-parameterised. Structural bugs found + fixed with the push_env session: off-centre pin footprint (landing 19 -> 10 %), tracker timing 10 -> 18.4 Hz, k_c inert -> qd_k_plant, per-run planner config (24 / 60 runs N 7 no declutter cost), runner set-point shaping, tracked pose in rec (METHOD FLAW: sim stats used the true pin pose), per-cycle solve latency | blocked: closed-loop state distribution still differs (see below) |
| ROOT CAUSE of the robot's slow / dithering approach | c3_replay (robot's exact inputs through push_env's controller): controller identical (100 % mode agreement); at the robot's approach states C3's ADMM 8 is UNCONVERGED (viol ~3.7, spurious contact 0.36, plan 0.6 mm/s); ADMM 16 / admm_tol 1 (~17 rounds) -> fast free approach (~50 mm/s) | understood |
| ROBOT CONFIG MISMATCH (interim) | robot's 11-25 runs used N 7 / no declutter cost; Isaac validated PDGlsRCside WITH --declutter-cost (N 12). Interim Isaac (8 scenes): robot's stack 10.1 repos / push, 242 s sim vs validated 4.2-4.5, 63-64 s | if confirmed (full batch ~09:45): next robot test = add --declutter-cost |
| ADMM 16 on the ROBOT's stack (Isaac, pooled) | 88 scene pairs (4 passes): cleared 65 -> 79, better 17 / worse 3, sign p 0.003; per-push reach -4.4 +- 2.3 pts; TOL1 n.s. (p 0.77) | ROBOT CANDIDATE: --admm 16 on the N 7 honest stack (command: 1848 + --admm 16) |
| ADMM fix A/B (N 12) | push_env: N 7 honest (= robot stack) neutral at any latency; N 12 converged plans worse (-7..-12 pts, not latency). ISAAC batches (A16, TOL1) both worse, BUT Isaac PDGlsRCside = N 12 + declutter cost, not the robot's N 7 stack | Isaac batch on the robot's actual stack (PDGlsRCsideN7 vs +A16 / +TOL1) running, done ~06:50 |
| 2 tracker | physics-consistent filter removes the two-camera flip-flop but is NOT more accurate (46 scan-validated pushes: 1.38 vs 1.39-1.49 mm); end-pose error = per-push offset (sd ~1.6 mm) + 0.9 mm along-axis shift, not noise | redirect: fix the measurement (occlusion in the pose fit) |
| 3a jerk | set-point spikes: within-C3 plan changes 54 %, pin-estimate jumps 25 %, repos 13 %, mode switches 9 % | 3b plan continuity is the lever |
| 4 outcome model | neighbour-hit risk predictable from geometry (run-grouped AUC 0.73-0.77, calibrated to 0.5); flags the 1848 70 mm push (0.61-0.75 vs ~0.1 for 2 short pushes) | ready for an expected-cost planner |
| robot link (11-25) | fixed (456 s jointpos, no reflex); runtime settings reset on reboot - re-apply before the next robot session (entry 11-26 "NEXT ROBOT SESSION") | |
Robot settings unchanged: honest stack, ADMM 8, impedance + --push-integral on.

### 2026-11-26 ~03:00 Euler overnight Isaac A/B (s0-21 x 3 passes) + 52-scene data set: N (clutter-aware) LOSES clearly, MU6 / Z5 not separable from base (src-f1)
- Runs: `$SCRATCH/isaac_runs/night_{ab_p1..3,data_p1..2}` on Euler 3090s, copied to `~/ci_mpc_runs/isaac_euler/` (no
  isaac.log). 368 / 368 runs have summaries; the 40 FAIL lines in batch.log are pre-fix attempts (ROS domains / thread
  limit) that were rerun. Scored with `scripts/isaac/declutter_report.py` + a paired per-scene count (done passes 0-3).

  | config | done (3 passes) | per pass | scenes better / worse vs base (sign p) | repos / push | viol | wall ms med | sim lat ms med / p90 |
  |---|---|---|---|---|---|---|---|
  | PDGlsRCside (base) | **47 / 66** | 17 / 15 / 15 | - | 4.2-4.5 | 4.5-5.2 | 153 | 17 / 33 |
  | MU6 | 53 / 66 | 16 / 17 / 20 | 6 / 2 (0.29) | 3.8-4.4 | 7.4-8.6 | 144 | 17 / 50 |
  | Z5 (z_push 5 mm) | 51 / 66 | 16 / 17 / 18 | 4 / 1 (0.38) | 3.7-4.5 | 5.2-5.8 | 142 | 17 / 50 |
  | N (--clutter-aware --obs-r-min 0.004) | **25 / 66** | 8 / 9 / 8 | 1 / 14 (<0.01) | 16-23 | 29-33 | 377 | 50 / 100 |
- N LOSES. Mechanism (from the logs): putting the neighbours into the LCS adds complementarity rows. The solve becomes 2.5x
  slower in wall time and 3x in sim latency, and ADMM 8 stays unconverged (last-round viol ~30 vs 5). The plans
  "approach but never push": 16-23 repos per push, only 52-67 of 138-155 pushes reach their goal, sim time 430-580 s.
  The clutter-aware model is not usable at admm 8 on this stack. It would need convergence (cf. src-58's ADMM 16 / TOL
  results) AND speed (batched C3+) before a retest.
- MU6 and Z5 are both nominally ahead of base, but the pass-to-pass spread of a single config (base 15-17, MU6 16-20) is
  as large as the differences, and the paired sign tests are not significant. Neither is adopted. The base is 71 % done on
  Euler vs 20 / 22 locally: Euler planner wall time is 153 vs ~80 ms (EPYC cores, 3 Isaac per GPU). So the Euler numbers
  compare only with each other, never with local batches.
- Data set for the high-level planner: PDGlsRCside on the 52 unused scanned clusters (s100-151) x 2 passes: done 33 / 52
  and 35 / 52, 595 pushes (reached 310 / 326 and 285 / 309), per-push summary + log.jsonl in night_data_p{1,2}.

### 2026-11-26 ~01:30 push_env vs robot: approach-speed gap still OPEN; my N7 "match" RETRACTED (src-f1, with src-58)
- src-58 (sbi): the sim's repos deficit (0.8 vs robot 1.65 / push) = C3 TIME (robot 11.5 s vs sim 5.2 s / push; progress
  fires per C3-second similar). Robot C3 APPROACH (tip > 6 mm from the tracked outline) set-point speed 6.9 mm/s, sim
  19.4: the robot's C3 plans slow motion. Ruled out so far (all opt-in in push_env, defaults verified 8/8 each time):
  runner set-point shaping (setpoint={}, f24a0c3: 19.4 -> 19.7 mm/s, landing 0.10 -> 0.04), tracker twist as the object
  velocity (trk_twist_ema, 6fc0b88: 19.9 -> 18.5), time-structured perception (c7fe5c2, src-58 posterior 3).
- REAL config mismatch found (e41411a): the runner uses DECLUTTER_CP + N 12 only with --declutter-cost; 24 of 60 pin
  runs ran without it at N 7. push_env planner keys declutter_cost / N; src-58's jobs now take them per run.
- RETRACTION: my "N 7 config -> 4.1 mm/s, matches robot 4.4" came from bench_push_env.honest_jobs, which start the
  tip at z 40 mm (C3 descends with xy still, counted as approach) and use sample_rand's OLD tool_off 3-7 mm. Ablation
  on src-58's config-matched jobs (robot start tips): start z 40 mm alone drops the metric to 1.5-2.3 mm/s; with robot
  start tips the sim approaches at 25-100 mm/s (job 137 at the 0.1 m/s limit) vs robot 4.4 (N 7) / 7.6 (N 12). Earlier
  honest_jobs-based numbers (bench, setpoint check) are not robot-comparable. Open: C3's planned approach itself
  (candidates: per-cycle solve latency vs knot timing, first-knot planned velocity robot vs sim at matched states).
- Also added for sbi: rec[8] tracked pose / rec[9] config cost (b442b61), qd_k_plant (203550f).

### 2026-11-25 ~22:05 batched C3+ P0-P2 (docs/DESIGN_batched_c3plus.md): accuracy gates MET, GPU speed NOT yet a win (src-f1)
- P0 scripts/rl/c3_dump.py -> ~/ci_mpc_runs/c3gpu/regset (24 honest-stack push_env episodes, ~6k C3Plus.solve calls with
  inputs, relin LCS, outputs, replan grouping + cost_roll). Re-running them on the CPU reproduces every recorded plan
  exactly. Honest stack QP: 379 variables, 295 equality rows, nl 4 (tip-pin only), OSQP eps 1e-5, 100-500 iterations.
- P1 ci_mpc_planner/c3plus/batched_qp.py: eta substituted out -> LQ in (x, v = (u, lam)); boxes by ADMM (over-relaxation
  1.6, OSQP-style adaptive rho per problem), LQ subproblem by Riccati (factored once per adaptation, affine passes per
  iteration). vs a TIGHT OSQP reference (eps 1e-10, polish): objective exact (median rel gap -4e-15, p99 2e-8); default
  OSQP sits 2.6e-4 BELOW the optimum (equality slack at eps 1e-5). FP32: plan errors up to 5-7 mm -> FP64 only.
- P2 ci_mpc_planner/c3plus/batched_c3.py solve_batch = C3Plus.solve batched (scaling, 8 ADMM rounds, projection, final
  QP with final_scaling, GetFullSolution; exact LCP rollouts stay on the CPU). scripts/rl/c3_batched_check.py p1 / p2 /
  p2ref. Vs tight-OSQP C3+ (400 solves): full-solution u0 p99 0.017 mm / max 0.24 mm (default OSQP: 0.027 / 1.1 mm =
  same noise floor), final-QP u0 p99 0.23 / max 0.36 mm. Same best sample per replan as OSQP C3+ in 535/537 (99.6 %;
  gate 98 %; frozen-LCS rollout cost as the ranking proxy, relin needs the factory -> next dump stores it).
- Lessons: (1) carrying the ADMM state (z, y, adapted rho) across C3's 9 QPs left 5 % of solves 14-18 mm off; a COLD
  start per QP (150 iterations, final QP 300) is at the noise floor. (2) "hess" vs box-width rho scaling made no
  difference (adaptive rho washes the start out). (3) The EE-velocity box (u / dt + contact term) and the u box are
  near-duplicates (0.14 m/s x 0.075 s = 0.0105 m = u_xy_max) -> the slow tail of the box ADMM.
- SPEED (RTX 4090, FP64): 3.0 ms per C3+ solve at batch 3000 (OSQP 20 ms on one P-core) = 6.6x one core but ~0.4x the
  32-thread box running OSQP in parallel. Plateaus at batch >= 13k: tiny batched FP64 GEMMs at ~8 % of FP64 peak.
  Next for speed (P1b): fused Riccati sweeps (Triton / CUDA, est. ~10x), Euler A100 (FP64 9.7 vs 1.3 TFLOPS), CUDA graphs,
  OSQP-style Ruiz scaling for fewer iterations. Until then batched C3+ is a correct reference, not a throughput tool.

### 2026-11-25 ~21:45 Euler: CPU push_env verified; Isaac image building; push_env landing geometry bug (src-f1)
- Euler access: account gimenol (ssh alias `euler`, key login; group es_meboldt). Home quota 50 GB (26.5 used) ->
  everything under $SCRATCH (2.5 TB, purged after ~2 weeks).
- CPU: scripts/rl/euler/{setup_env,submit,fetch}.sh WORK: venv numpy 2.2.6 / scipy 1.15.3 / osqp 1.1.3 (module
  stack/2024-06 python/3.11.6, hidden but loadable); test array 2 shards x 4 CPUs: 8/8 episodes identical to local.
- Isaac image: scripts/isaac/euler/{make_payload.sh, isaac_euler.def, build.sh, run_batch.sh}. Built ON Euler with
  `apptainer build --fakeroot` (no docker / sudo here): ros:humble-ros-base-jammy + apt ros2_control / pinocchio 4.0 /
  coal, the workstation's libfranka 0.21.3 files, colcon build of the 11 packages, Isaac Lab 46d6cc3d `uv sync --frozen
  --extra isaacsim` (Isaac Sim 6.2). Run: HOME on scratch with the workstation layout (~/IsaacLab, ~/franka_ros2_ws ->
  /opt), current ci_mpc code bind-mounted, kit cache / data / logs bound writable, uv wrapper (env -i drops UV_NO_SYNC).
  Multi-GPU = Slurm array, one GPU per task (c3plus_batch --shard I/N, 3 instances / GPU, 12 CPUs, 48 GB), default RTX
  4090 (partition gpuhe, ~80 nodes x 8; A100 avoided: no RT cores for camera rendering). Build job 22418747 queued;
  first test pending. NOT yet run.
- BUG (push_env, src-f1's): _rect_sd centred the pin footprint on the pose origin; the parts span -23..+16 mm (runner
  and declutter use -3.5 mm). The rectangle stuck 3.5 mm out past the head face -> phantom landings / contact there.
  Fixed (e8cd9f9): centre -3.5 mm; landing = descending onto the HEAD top (robot def: tip above 9.5 mm; shank top 9 mm).
  sbi batch jobs: landing 19.0 % -> 9.6 % (robot 7 %), remainder flat over the prior (structural). src-58 reran
  perception_model.py with the fixed geometry (<10 mm overlap > 0.5 mm 31 % -> 18 %) and restarted the sbi batch.

### 2026-11-25 ~20:00 push_env: identified-model keys (Phase 0.4 plant side) + throughput / multi-machine runner (src-f1)
- Split with src-58: src-f1 owns push_env.py (plant), src-58 owns sbi / acceptance (0.4 inference, 0.5).
- New opt-in rand keys (absent = unchanged; 8/8 identical episodes vs before): int_gain / int_cap (controller integral,
  robot 350 N/(m s) / 2.5 N, all modes = --push-integral on), tip_dist_sd / tip_dist_tau (OU force disturbance, off),
  perc (perception_model.json: bin by true tip-to-outline distance, camera count per sample by the bin's one-cam share,
  1-cam / 2-cam untouched noise scaled by the bin's disagreement vs the far bin), perc_bias_mu / _sd / _d (contact-normal
  track bias toward the tip within 10 mm; sbi prior). tip_bias = (1.44, -0.35) mm per the 0.2 fit.
- FINDING (sim, free-space rest with that bias, cross-checked against the controller code `I += w e dt`, clip,
  F = -(K e + I)): integral 350 / 2.5 N takes the resting offset x 1.46 -> 0.78 mm; a 7 N cap gives the SAME 0.78. At
  1.44 mm the integral grows 0.5 N/s, ~7 s to cancel K*bias = 3.6 N: within short pushes it is gain-limited, only long
  stalls reach the cap. Raising integrator_limits alone (0.2's candidate) would not help short pushes; gain is the lever.
- Throughput (scripts/rl/bench_push_env.py, honest stack, idle box): C3+ is 88 % of an episode (177 ms / replan =
  5 samples x 9 ADMM QPs; OSQP setup already reused, the plant loop is negligible). 48 eps: 8 workers 2.4 sim-s / wall-s,
  16: 3.4, 24: 4.0, 32: 4.5 (13900K, 8 P-cores). ~40 MB RSS / worker. 10^3 replayed 60 s pushes ≈ 3.7 h locally.
- Scale-out: scripts/rl/push_env_dist.py (save_jobs -> interleaved shards -> merge in job order; skips finished
  shards); a run from a fresh 4 MB code bundle + PUSH_SCENES cache gave results identical (8/8) to run_batch.
  cma_exec.logged_pushes reads PUSH_SCENES=~/ci_mpc_runs/rl/push_scenes.json (244 push starts, identical to the logs)
  -> no 31 GB logs needed. scripts/rl/euler/{setup_env,submit,fetch}.sh: CPU Slurm array, no Docker / GPU (push_env is
  numpy / scipy / osqp only). UNTESTED on Euler: needs an ssh alias `euler` + setup_env.sh once (user).
- k_c acts only in the old qs plant; new rand qd_k_plant = the lcs plant's contact compliance (default 1000), sbi prior.
- Repos gap of the first sbi smoke (env 0.38 vs robot 1.62 / push): robot c3->repos reasons over 250 pushes (log.jsonl)
  65 % progress rule, 20 % cheaper sample, 15 % infeasible side -> driven by stalls (env static share lower) and windows
  that never fill. Job mismatches sent to src-58: per-run cp.progress_loops (48 in 31 pushes, 64 in 176) and tracker
  timing (tracker_model 18.4 Hz / 51 ms vs jobs 10 Hz / 80 ms). Replan timing is right: honest runs cycle at 70 ms with
  40-47 ms latency; 100-336 ms cycles are other planner stacks, covered by per-run plan_lat (cycle = max(period, lat)).

### 2026-11-26 principled-fixes plan written; Phase 0 started
- docs/PLAN_principled_2026-11-26.md (user: solve the 11-25 problems with math / MPC tuning / RL, not heuristics, in sim
  first). Phases: 0 calibrated simulator (gates everything), 1 MHE + chance-constrained C3, 2 probabilistic tracker,
  3 smooth motion, 4 stochastic push-sequence planner, 5 multi-object C3. ROADMAP task 0.
- Phase 0 design change vs the four failed push_env calibrations: identify controller (0.2) and perception (0.3) from the
  data that isolates them, infer only contact / friction jointly (0.4, sbi posterior), acceptance fixed in the plan.
- 0.1 DONE: scripts/rl/real_push_dataset.py -> ~/ci_mpc_runs/rl/real_push_dataset.jsonl, 244 pushes / 89 runs (0 skipped),
  push stats via honest_replay_calib.shape_metrics + stalls, tracking error, lead, perceived gap, cameras, jumps:
  | llc / ffa / int / qd | n | succ | nb | repos | err@stall mm | lead@stall mm | gap med mm | 1-cam near tip | cam disagree mm |
  | imped - - -   | 136 | 0.70 | 0.18 | 2.48 | 1.77 | 0.48 | 2.20 | 0.25 | 1.96 |
  | imped ffa - - |  80 | 0.64 | 0.23 | 1.99 | 1.73 | 0.50 | 2.44 | 0.31 | 1.58 |
  | jointpos      |  11 | 0.91 | 0.09 | 1.27 | 0.67 | 0.55 | 1.72 | 0.25 | 1.01 |
  | imped int     |  11 | 0.73 | 0.27 | 0.82 | 1.42 | 0.88 | 1.78 | 0.04 | 1.85 |
  | imped qd_k_ee |   6 | 0.67 | 0.17 | 3.00 | 1.99 | 1.76 | 1.12 | 0.54 | 2.48 |
  (jointpos / int / qd groups are small: 1-3 runs.) Next: 0.2 controller model, 0.3 perception model, sbi environment.
- 0.2 first fit (free space, tip > 25 mm from the pin, traj.npz ~18 Hz): e = sp - tip = bias + tau * v_sp + resid
  | condition | n | bias x / y mm | tau x / y ms | resid sd mm | |e| at rest med mm |
  | impedance | 6244 (35 runs) | 1.44 / -0.35 | 41 / 50 | 1.45 | 2.27 |
  | imped + ffa | 6011 (17) | 1.22 / -0.35 | 39 / 48 | 1.39 | 1.67 |
  | imped + int | 91 (2) | 1.31 / -0.29 | 42 / 34 | 1.62 | 2.73 |
  | jointpos | 93 (3) | 0.18 / -0.03 | 38 / 40 | 0.68 | 0.24 | (lag = filter 2/omega 33 ms + latency: cross-check)
  FINDING: integrator_limits xy 2.5 N / K 2500 = at most 1 mm correction; the ~2.3 mm offset needs ~5.8 N + stiction ->
  the push integral cannot close the offset (free space: no change; contact: partial = shorter stalls 0.8 vs 1.3 s / push).
  CORRECTION (push_env session check, 2026-11-26): in 1-10 s pushes the integral is GAIN-limited, not cap-limited
  (350 N/(m s) x 1.44 mm = 0.5 N/s, ~7 s to cancel 3.6 N); push_env free-space rest: sp - tip x 1.46 -> 0.78 mm with
  350 / 2.5 N and the SAME 0.78 with a 7 N cap. Raising integrator_limits only matters in long stalls; the lever for
  short pushes is the gain (to be chosen in the calibrated sim, not guessed). (Robot imped+int at-rest 2.73 mm: n 91, 2 runs,
  not comparable.) Next: contact part of 0.2
  (robot_state 200 Hz), 0.3 perception, sbi env (~/venvs/sbi, installing).
- User 2026-11-26: no robot time left -> Phase 0 runs on logs only; fixes validated in the calibrated simulator until the
  next robot session. NEXT ROBOT SESSION: re-apply (or persist) the 11-25 link fixes, they reset on reboot: sudo chrt -f
  -p 90 ksoftirqd/14,15; echo 14-15 > /proc/irq/130/smp_affinity_list; C-states 2/3 off; NIC ASPM off (PROGRESS 11-25).
- sbi env: ~/venvs/sbi (sbi 0.27, torch 2.14 cu130, --system-site-packages).
- 0.3 DONE: scripts/rl/perception_model.py -> ~/ci_mpc_runs/rl/perception_model.json (all 244 pushes):
  untouched pin (tip > 40 mm): 2 cams 0.60 mm / 1.2 deg, 1 cam 1.50 mm / 6.8 deg. By tip distance to the pin outline:
  < 10 mm: one-camera 40 %, two-camera disagreement med / p90 2.4 / 9.5 mm, tracked pin overlapping the measured tip
  > 0.5 mm in 31 % of samples (p90 1.9 mm); 10-25 mm: 28 %, 1.4 / 3.9 mm, 0 %; 25-40: 35 %, 1.7 / 3.8, 0 %.
  Jumps (> 5 mm / 0.1 s, tip far) 4 / min but only 86 s of far-tip data (weak).
  => contact-phase perception is 3-4x worse than free space; push_env's fixed 0.7 mm / 1 deg never had that (one reason
  the four calibrations failed). Next: 0.4 = push_env with the 0.2 tip model + 0.3 perception model, sbi on contact.
- 0.4 (in progress): push_env keys by the push_env session (d38316a / 203550f: tip_bias, int_gain / int_cap,
  tip_dist_sd/tau, perc = perception_model.json, perc_bias_mu/sd, qd_k_plant). scripts/rl/sbi_calib.py:
  * mock planted-parameter check (SNPE, 10 planted, 2 x 600 sims): coverage of the 90 % interval mu_g 0.70, f_s 0.70,
    k 0.90, e 1.00, mu_ee 0.80, mu_b 1.00, sd_b 1.00 -> mu_g and f_s act only jointly (force to move the pin) ->
    f_s FIXED from free space (2.5 N, 0.2 principle), mu_g inferred from contact.
  * k_c is inert in the default lcs plant (push_env session) -> prior on qd_k_plant (log-uniform 300-5000).
  * Design: neural likelihood (NLE) per single-push sim, posterior over all 136 impedance fit pushes (held out 1819 /
    1834_2 / 1842 / 1848), sims and robot stats both over the first 30 s. Prior: mu_g [0.2, 1.2], qd_k_plant, e [0, 1],
    mu_ee [0.05, 0.8], perc_bias_mu [-1, 4] mm, perc_bias_sd [0.2, 3] mm; fixed f_s 2.5 N, tip_bias (1.44, -0.35) mm, perc.
  * 2000 jobs ~/ci_mpc_runs/rl/sbi_contact (push_env_dist, 20 shards x 24 workers, ~1 h). Smoke (16 sims, random
    prior draws) vs robot first 30 s: succ 0.50 / 0.58, nb 0.25 / 0.16, land 0.19 / 0.07, repos 0.38 / 1.62, static
    0.14 / 0.23, behind 0.63 / 0.42 - repos far off before inference (possible structural gap).
  * Batch rerun with tracker timing 18.36 Hz / 51 ms (push_env session: jobs had 10 Hz / 80 ms; progress_loops was
    already per run): 2000 sims, 0 errors, 1847 usable, 4.0 sim-s / wall-s on 24 workers.
  * RESULT: NEGATIVE - structural gap, posterior unusable (medians at prior edges, 90 % intervals ~ the whole prior:
    qd_k_plant -> 5000, e -> 1, mu_ee -> 0.8, perc_bias_mu -> 4 mm). Sim means per parameter quintile over the WHOLE prior
    vs robot (first 30 s, 133 pushes): succ 0.34-0.49 vs 0.57, nb 0.12-0.21 vs 0.17 ok, LAND 0.16-0.24 vs 0.07,
    REPOS 0.66-1.01 vs 1.65, static 0.22-0.37 vs 0.23 ok, behind 0.39-0.44 vs 0.42 ok. Only perc_bias_mu moves the
    statistics much (succ / static / repos) - perception in contact matters more than friction (consistent with 0.3).
    Mechanism hypothesis: sim lands on the pin 3x too often; each landing ends the episode early, which also cuts repos and
    success. Sent to the push_env session (landing stop vs robot definition, descent height / tip-pin vertical geometry).
    Next: fix landing in push_env, rerun the same 2000 jobs. The inference worked as a test: it refused to fit a
    structurally wrong simulator (the four grid calibrations could not tell).
  * POSTERIOR 2 (landing fix e8cd9f9 + perception bins recomputed): still NOT usable (mu_g -> 1.2, qd_k_plant -> 5000,
    e -> 1, perc_bias_sd -> 0.2 mm, i.e. prior edges). Landing fixed: 0.09-0.13 vs robot 0.07. Remaining gap: the sim gets
    repositions only WITH stalls (perc_bias_mu low -> high: repos 0.68 -> 1.12, static 0.23 -> 0.41) while the robot has
    repos 1.65 at static 0.23 (35 % of robot repos are non-stall candidate switches, push_env session's breakdown).
    PPC / gate skipped (pointless on an edge posterior). Mechanism hypothesis: the sim's perception noise is i.i.d. per
    sample; the real error is quasi-constant per push (46 scan pushes: per-push sd ~1.6 mm, along-axis -0.94 mm;
    untouched windows autocorrelation 0.94 @ 50 ms, 0.69 @ 1 s, 0.58 @ 2 s, tau ~3-4 s, only 3 windows) plus two-camera
    flip-flops -> a fluctuating estimate drives C3's candidate switches. Requested from the push_env session: opt-in OU
    pose error (sd ~1.4 mm, tau ~3.5 s), along-axis bias, two-camera flip. Then sbi with OU sd / tau in the prior.
  * POSTERIOR-3 BATCH (push_env c7fe5c2 time-structured perception: OU per push, along-axis bias -0.9 mm, two-camera
    flip; prior 8-D incl. perc_ou_sd [0.3, 3] mm, perc_ou_tau [0.5, 10] s, perc_flip_sd [0, 8] mm; 3000 sims, 2643 usable):
    NEGATIVE for the hypothesis - perc_ou_sd small -> large: repos 0.99 -> 0.79, static 0.34 -> 0.27, nb 0.20 -> 0.29;
    flip 0 -> 8 mm: repos 0.89 -> 0.75, nb 0.19 -> 0.29. Repos ceiling still ~1.0 vs robot 1.65.
  * METHOD FLAW found (pre-existing, honest_replay_calib too): push_env rec stores the TRUE pin pose, robot traj.npz the
    TRACKED pose -> static / behind / pin-motion statistics compare truth (sim) with tracker output (robot). Example: pin
    motion toward target / pin path while pushed: robot 0.08 over 95 mm (track jitter) vs sim 0.68 over 10 mm (truth).
    Fix requested from the push_env session: record the tracked pose in rec; compute all sim statistics on it
    (observation model applied to the simulation). The repos count is unaffected (C3 sees tracked poses in both).
  * POSTERIOR 3 (true-pose statistics, superseded): edges again (perc_ou_sd -> 3 mm max, flip -> 0, mu_ee -> 0.8,
    perc_bias_mu -> 4 mm, tau -> 0.5 s). Not usable. push_env b442b61 now records rec[8] = tracked pin pose, rec[9] = C3
    config cost; sbi_calib.sim_x computes statistics on rec[8].
  * PROGRESS RULE (push_env session): fires when the squared distance to the FINAL goal (honest Q: quat weights 0) drops
    < 10 % over progress_loops cycles (64 x 70 ms = 4.5 s), two single noisy samples; deque cleared at crossing / repos.
    ROBOT (133 fit pushes, first 30 s): c3->repos reasons progress 167, cheaper sample 46. C3 time with the tip > 6 mm
    from the pin outline: 50 %. Progress fires: tip > 6 mm at the fire 54 % (= approach / standoff, invisible to the
    near-pin static metric), tip near + tracked pin static 22 %, tip near + pin moved >= 2 mm 25 %; net progress toward
    the goal in the 4.5 s before a fire median 0.0 mm. => candidate (a) dominates: the robot's C3 spends half its time
    not touching the pin. Sim comparison: 400-job diagnostic batch with rec[8] / rec[9] (diag/).
    SIM (400 prior draws, rec[8] / rec[9]): cheaper-sample switches / push robot 0.35 vs sim 0.34 (match), progress
    switches 1.26 vs 0.43, C3 time / push 11.5 s vs 5.2 s, progress fires per C3-second 0.11 vs 0.08 -> the gap is C3
    TIME. C3 approach (tip > 6 mm from the pin): commanded SET-POINT speed median robot 6.9 vs sim 19.4 mm/s, tip 3.8 vs
    13.4 mm/s. ROOT-CAUSE CANDIDATE: push_c3plus_real.py ~1040-1095 shapes the set-point (--leash 0.006 on the measured
    tip + velocity ff zeroed on leashed axes; z_first: xy waits while the height step > z_first; --plan-blend 0.12 s;
    speed limits) - none of it is in push_env. Requested from the push_env session: port it (opt-in, runner defaults,
    shared code). Also: on the tracked pose sim static is 0.02 vs robot 0.23 at prior draws (now informative).
    A/B with the port (push_env f24a0c3 setpoint={} = pin-run args: leash 0.006, z_first 0 (sp_guards off), blend 0.12,
    max_speed 0.1), same 400 jobs, same metric: approach set-point speed robot 6.9 / former 19.4 / runner shaping
    19.7 mm/s; tip 3.8 / 13.4 / 10.5; C3 time / push 11.2 / 5.5 / 6.3 s; progress / push 1.23 / 0.46 / 0.51; repos
    1.65 / 0.81 / 0.84; landing 0.07 / 0.10 / 0.04. => shaping is NOT the cause (negative; the push_env session's
    quick check predicted it), but keep setpoint={} (landing closer). Approach set-point split: robot still 11 % /
    1-10 mm/s 54 % / >= 10 mm/s 35 %, moving median 7.8 mm/s; sim 3 / 27 / 70 %, 20.5 mm/s -> on the robot C3 PLANS
    ~2.6x slower motion (not waiting). Next: diff runner -> planner vs push_env -> planner (EE start state, knot timing /
    solve latency, speed scaling, x_from_rollout) - asked the push_env session.
    Diff of the state given to C3 (read-only): EE position / velocity match (both measured). OBJECT velocity differs:
    the runner passes pin_tracker's finite-difference twist (EMA 0.6 / 0.4) via PerceptionSource, push_env leaves it 0.
    Robot tracks: finite-difference speed of a STILL pin (net < 1 mm / 1 s, 96k samples) median 7.3, p90 27, p99 108 mm/s
    -> the robot's C3 sees a still pin drifting at mm/s in random directions. Whether qd mode uses the initial object
    velocity is open (lcs.py qd mobility) -> injection test requested from the push_env session.
    PLANNER CONFIG MISMATCH (push_env session, e41411a): the runner applies DECLUTTER_CP + N 12 only with --declutter-cost;
    24 of 60 pin runs ran without it (N 7, default pose cost), push_env always simulated DECLUTTER_CP + N 12. Robot
    split (approach set-point median, C3 s / push): '' / N 7 48 pushes 4.4 mm/s, 9.2 s; 'position' / N 12 88 pushes
    7.6 mm/s, 12.3 s. push_env (session's 32 episodes): N 7 4.1 (MATCH), N 12 19.3 -> N 7 runs explained, ~2.5x gap left
    in the N 12 group. sbi_calib.with_run_config now sets N / declutter_cost per run in all scripts, plus setpoint={}.
    RETRACTION (push_env session): its N 7 4.1 mm/s came from honest_jobs starting the tip at z 40 mm (vertical descent
    counted as approach) and tool_off 3-7 mm (old range); from the robot's start tips the sim approaches at 25-100 mm/s.
    Config-matched diag (my jobs, started after e41411a): approach set-point N 7 robot 4.4 / sim 15.0 mm/s, N 12 7.6 /
    14.9 (60 ms sampling) -> config fix correct but NOT the explanation.
    SETTLED with the runner's rec.npy (t, measured p, shaped sp, plan target, f_ext, mode): robot plan target == shaped
    set-point in C3 (|diff| median 0.0, p90 0.0 mm: leash / blend never bind); plan target speed all-C3 54 ms steps:
    N 7 5.1, N 12 8.0 mm/s (tip 3.3 / 4.5); sim set-point N 7 17.5, N 12 12.4 (tip 9.2 / 7.2). => C3's PLANS are slower
    on the robot (3.4x honest N 7, 1.5x default N 12) with the same code / config. Next (asked the push_env session):
    replay the robot's exact per-cycle C3 inputs (log.jsonl sw.obj / sw.ee, run config) through push_env's controller
    and compare first-knot displacement with rec.npy -> controller internal state / timing vs closed-loop state feed.
    Batches paused until localised (posterior on a simulator whose C3 plans differ would be meaningless).
    LOCALISED (push_env session, scripts/rl/c3_replay.py, push_env.build_controller): robot per-cycle C3 inputs replayed
    through push_env's controller (1757/3, 1546/7; both N 7 honest per summary): mode agreement 100 % (693 cycles), plan
    speed robot 2.6 / 3.4 vs replay 2.5 / 3.1 mm/s -> NO controller / timing difference. Approach slowness = PLAN
    SWITCHING: each plan alone moves 67.3 / 24.9 mm/s, the robot target 24.1 / 7.6; replayed plans through the runner's
    switching (active from t_i + solve_i) + 0.12 s cross-fade -> 15.4 / 7.7 mm/s (1546/7 matches 7.6). Each new plan
    starts from the measured tip and sits behind the previous one at the switch; the cross-fade averages them
    (re-anchoring). Tip lag is NOT why the robot re-anchors more: lag behind the moving set-point along the motion robot
    0.73 / sim 1.08 mm (C3), 0.42 / 0.64 at matched 5-15 mm/s. Next: jump decomposition at each switch (along-direction
    vs plan-direction change vs activation-timing spread), push_env session adding plan history to rec. Principled
    robot-side fix if direction changes dominate: plan continuity (Phase 3b) - also the jerk lever found in 3a (54 %).
    SWITCH STATISTICS (push_env out["acts"], c3_replay.switch_stats; 12 pushes / group from diag_cfg, robot = replayed
    plans at robot states + robot activation times, sim = same jobs closed loop, 3 seeds; switches with both plans C3,
    tip > 6 mm): N 7 honest: |jump| robot 0.03 / sim 0.05 mm, turn median 2 / 14 deg (p75 177 / 111, > 45 deg 36 / 34 %),
    interval 79 / 71 ms, PLAN SPEED 2.0 / 32.8 mm/s. N 12 default: |jump| 0.70 / 1.67, along p10 -2.52 / -3.99, turn 50 /
    58 deg, interval 133 / 166 ms (sim p90 304), plan speed 14.2 / 14.2. => neither re-anchoring nor direction change
    (my bet, NOT supported) explains N 7: C3 plans ~no approach motion FROM THE ROBOT'S STATES (and dithers, turn p75
    177 deg); N 12 gap likely timing (per-cycle latency vs one plan_lat per push). Next: one-input sensitivity at robot
    slow approach states (EE z vs z_push, EE velocity, pin yaw / head flip, tip-pin distance; log viol / planned force:
    cold-ADMM no-contact minimum, 5147405) - push_env session running it.
    SENSITIVITY (c3_replay.sensitivity, 12 N 7 pushes, 285 slow approach cycles: robot C3, tip > 6 mm, replayed plan
    < 3 mm/s; controller deep-copied, ONE input changed): plan speed / share > 10 mm/s / knot contact share: base 0.6 mm/s
    0 % 0.36 | z = z_push 1.3, 14 %, 0.36 | EE v = 0 0.6, 0 %, 0.36 | yaw + 180 13.9, 54 %, 0.14 | yaw + 3 deg 5.5, 41 %,
    0.66 | ADMM 16 52.9, 81 %, 0.18 | ADMM 32 49.5, 81 %, 0.09. => MECHANISM: at these robot states the honest stack's
    ADMM 8 has NOT converged; its plan keeps spurious contact (0.36 with the tip > 6 mm away) and ~does not move; 16 / 32
    iterations give a fast free approach (~50 mm/s). EE z / v don't matter; yaw only shifts the unconverged solution.
    (log.jsonl / info viol is not per variant - don't use it.) Principled robot-side fix: more ADMM iterations or
    convergence-based termination (residual tolerance + cap) / push-seeded warm start (5147405); needs Isaac A/B (rule).
    Calibration consequence: the remaining sim / robot mismatch is the closed-loop STATE distribution, not contact /
    perception parameters - don't let sbi absorb it. Running: closed-loop A/B admm 16 vs 8 on the 400 diag_cfg jobs.
    CLOSED-LOOP A/B admm 16 vs 8 (400 diag_cfg jobs, paired, first 30 s): N 7 honest (143): success 0.52 -> 0.50 (paired
    -0.021 +- 0.038, neutral), repos 1.47 / 1.43, C3 4.5 / 4.2 s, approach 14.1 / 14.4 mm/s, solve 130 -> 163 ms (+25 %,
    loaded box). N 12 default stack (257): success 0.44 -> 0.36 (-0.074 +- 0.023, WORSE), approach 14.3 -> 0.8 mm/s, C3
    7.3 / 8.3 s. => honest stack (current robot stack): admm 16 neutral in closed loop + fixes the robot's unconverged
    approach states in replay -> Isaac then robot candidate (robot solve ~40 -> ~50 ms, inside 70 ms). Default stack: the
    converged solution does not move (its known propulsion / friction-variable issue). Iteration count interacts with
    the model -> convergence-based termination (admm_tol, opt-in, push_env session) is the right form.
    ISAAC A/B started (rule: Isaac before robot): c3plus_batch PDGlsRCside vs PDGlsRCsideA16 (= + --admm 16), seeds 0-21,
    parallel 3, ~/ci_mpc_runs/isaac_c3plus/admm16_ab (44 runs).
    admm_tol (C3Options admm_tol / admm_tol_dual / admm_min_iter, cap = admm_iter, default off; 48ba04e, push_env
    session; 600 / 600 regression solves identical off). Replay of the 285 slow N 7 approach states, last-round primal
    violation / rounds / plan speed / contact share: ADMM 8 viol 3.73 (p90 6.34), 0.6 mm/s, 0.36 | 16: 1.19, 52.9, 0.18 |
    32: 6e-7, 49.5, 0.09 | tol 1 (cap 32): median 17 rounds, 98 % need > 8, viol 0.81, 52.0 mm/s, 0.17 | tol 0.1: 21
    rounds, 49.6 | tol 0.01: 23 rounds, 49.4. => essentially all robot slow states need > 8 rounds; motion appears once
    viol < ~1. Robot candidates: honest stack + admm_tol 1 (cap 32) or admm 16. Isaac batch 2 chained after batch 1:
    PDGlsRCside vs PDGlsRCsideTOL1 (+ c3.admm_tol=1.0, c3.admm_iter=32), seeds 0-21, ~/ci_mpc_runs/isaac_c3plus/admmtol_ab.
    Note: the push_env session's replay (12 workers, ~10 min) overlapped batch 1's first runs (check early planner times).
    ISAAC BATCH 1 RESULT (admm16_ab, 44 runs, 0 fails, 67 min): PDGlsRCside done 20/22, reached 122/122, repos 4.5 / push,
    last-round viol 5.0, sim 64 s | PDGlsRCsideA16 done 16/22, reached 114/125, repos 5.3, viol 0.8, sim 73 s -> NEGATIVE
    in Isaac (converges as intended but closed loop worse). Confound: planner wall 80 -> 109 ms median (p90 105 -> 138),
    plan latency in SIM time 17 -> 33 ms (p90 33 -> 67): Isaac charges the longer solve, push_env replayed robot
    latencies. Isaac run-to-run spread ~ effect size (rc_held2), so 16 vs 20 / 22 is suggestive, not conclusive.
    Batch 2 (tol 1, stops when converged) running.
    Latency x ADMM separation (push_env session, Euler 22452679/81/85/87): diag_cfg jobs with admm 8 / 16 x plan_lat
    x1 (existing diag_cfg / diag_cfg_admm16) / x1.36 (59 ms) / x2.0 (87 ms), nothing else changed; dirs
    ~/ci_mpc_runs/rl/sbi_contact/diag_lat_a{8,16}_x{1p36,2p0}. Read split by stack (N 7 honest vs N 12 default).
    ISAAC BATCH 2 (admmtol_ab, 44 runs, 0 fails, 72 min): PDGlsRCside done 15/22 (!), reached 130/130, repos 4.2, sim 63 s,
    latency 17 / 33 ms | PDGlsRCsideTOL1 done 16/22, reached 121/133, repos 5.6, sim 84 s, latency 33 / 83 ms (wall 100
    ms), last-round viol 0.77 (base 4.67), C3 cycles 4951 vs 2603. => "done" is too noisy (identical baseline 20 vs 15
    / 22 across batches); CONSISTENT across both batches: converged ADMM (16 or tol 1) reaches fewer push goals (~91 vs
    100 %), more repos, longer sim time, and doubles plan latency (tol 1 still averages > 8 rounds in Isaac). Not a robot
    candidate as is; latency confound pending (Euler grid). Honest-stack ADMM 8 stays the robot setting for now.
    LATENCY x ADMM GRID (Euler, push_env session; scored paired with score_diag_cells.py vs a8 x1): N 7 honest: a16 x1
    -0.021 +- 0.038, a8 x1.36 +0.014 +- 0.033, a16 x1.36 -0.028 +- 0.037, a8 x2 -0.007 +- 0.038, a16 x2 +0.049 +- 0.040;
    N 12 default: a16 x1 -0.074 +- 0.023, a8 x1.36 +0.008 +- 0.022, a16 x1.36 -0.117 +- 0.025, a8 x2 -0.054 +- 0.022, a16 x2
    -0.121 +- 0.024. => latency is NOT why converged ADMM loses; at N 12 converged plans are worse; at N 7 nothing moves.
    STACK MISMATCH FOUND: Isaac PDGlsRCside has --declutter-cost (N 12 position cost + honest pp sets); the robot's actual
    pinpush runs (1842 / 1848) ran declutter_cost '' (N 7 default cost + honest pp sets). Both Isaac ADMM batches tested an
    N 12 stack. New configs PDGlsRCsideN7 / N7A16 / N7TOL1 (c3plus_batch) = the robot's stack; Isaac batch n7_admm_ab
    (66 runs, seeds 0-21) running. (Also: Isaac evaluations of "PDGlsRCside" so far were on a different horizon / cost than
    the robot used.)
    INTERIM (06:09, 8 scenes / config, n7_admm_ab): PDGlsRCsideN7 done 8/8, reached 40/47, repos 10.1 / push, sim 242 s |
    N7A16 8/8, 34/41, 11.0, 181 s | N7TOL1 5/7, 33/38, 11.5, 253 s. ADMM question open (needs all 22). BIGGER SIGNAL: the
    robot's ACTUAL stack (N 7, no declutter cost) is far worse in Isaac than the Isaac-validated PDGlsRCside (N 12 +
    declutter cost: repos 4.2-4.5 / push, sim 63-64 s in batches 1-2) -> the 11-25 robot runs did not run the config
    Isaac validated (runbook command lacks --declutter-cost). If it holds on 22 scenes: next robot test = PDGlsRCside AS
    VALIDATED (add --declutter-cost). Pending: full batch (~09:45) + 3 Euler passes.
    INTERIM 07:11 (12-13 scenes): N7 done 12/13, reached 61/69 (88 %), repos 7.6, sim 156 s | N7A16 11/13, 53/73 (73 %),
    10.6, 234 s | N7TOL1 8/12, 51/66 (77 %), 8.6, 223 s -> converged ADMM worse in Isaac on the robot's stack too (push_env
    said neutral: the two simulators disagree here); robot stack still ~2x the repos / time of the validated N 12 config.
    EULER (push_env session, 3 passes x 22 scenes, 36610c9): N7 done 48/66, N7A16 60/66 (8 better / 1 worse, sign p 0.039),
    N7TOL1 54/66 (4 / 0, p 0.125); reach ~85 % in all, ~10 % fewer pushes with A16. Local partial disagrees on reach (73 vs
    88 %); local sim-time latency equal in all arms (17 ms) -> not a timing artefact, likely Isaac spread. Verdict = pooled
    4 passes (paired by scene) when the local batch finishes.
    POOLED so far (scripts/isaac/pool_ab.py; Euler p1-p3 + local 15 scenes = 81 scene pairs): N7A16 vs N7 done 61 -> 73,
    better 15 / worse 3, sign p 0.008, reach-rate diff -0.047 +- 0.024 (A16 better or equal in every pass); N7TOL1 61 -> 64,
    7 / 4, p 0.55, reach -0.025 +- 0.023. => ADMM 16 on the robot's ACTUAL stack clears more scenes (fewer pushes,
    slightly lower per-push reach); TOL1 indistinguishable. ROBOT CANDIDATE: N7 honest stack + --admm 16 (mechanism:
    unconverged approach states). Final pool after Euler p4 / p5 + the rest of the local batch.
    FINAL (local batch complete, 66 / 66 runs, 0 fails; Euler p4 / p5 not landed): 88 scene pairs (Euler p1-p3 + local p1):
    N7A16 done 65 -> 79, better 17 / worse 3, sign p 0.003, reach-rate diff -0.044 +- 0.023, A16 ahead in all 4 passes (local
    +3 / -1); N7TOL1 65 -> 67, 7 / 5, p 0.77. VERDICT: --admm 16 on the robot's N 7 honest stack is the robot candidate.
- Phase 3a first pass (jerk sources, offline): traj.npz set-point acceleration (~18 Hz, so kinks at plan-switch scale),
  1546 / 1834_2 / 1842 / 1848, 4210 samples: median 0.08 m/s^2, p95 1.02, max 3.3. Top-5 % spikes (211) attributed to the
  nearest event within 0.12 s: within C3 plans 54 % (median 1.4 m/s^2), pin-estimate jump > 3 mm 25 % (1.4), within
  repositioning 13 % (1.1), mode switch c3<->repos 9 % (1.6). => biggest lever = plan-to-plan continuity in C3
  (Phase 3b), then the tracker (Phase 2, 25 %). Caveat: 18 Hz sampling; refine with the 200 Hz robot_state once the
  robot-time / wall-clock alignment is solved.
- Landing fixed by the push_env session (e8cd9f9): push_env._rect_sd centred the 39 x 10 mm footprint on the pose origin,
  the pin's parts span -23..+16 mm (runner / declutter use -3.5 mm) -> the rectangle stuck 3.5 mm out past the head and the
  tip "landed" on empty space. Landing 19.0 % -> 9.6 % (robot 7 %); remaining ~10 % flat across the prior (structural).
  CORRECTION 0.3: perception_model.py used the same off-centre _rect_sd for its bins -> rerun: < 10 mm bin tracked pin
  overlapping the tip > 0.5 mm 31 % -> 18 % (p90 1.9 -> 1.4 mm); one-camera 0.40, disagreement 2.3 / 9.3 mm (others
  unchanged). Old file kept: perception_model_offcentre.json. sbi batch rerun with both fixes (out_offcentre_landing = old).
- Phase 4 / Track C: scripts/rl/push_outcome_model.py (244 pushes, 57 runs, GroupKFold by run, sklearn in ~/venvs/sbi).
  Features: push length, pushed pin's gap to the nearest pin at start / min along the straight path / at target, pins
  within 50 mm of the path, controller covariates.
  | label | base | logistic AUC / Brier vs base | boosting AUC / Brier vs base |
  | neighbour stop | 0.19 | 0.73 / +11 % | 0.77 / +14 % |
  | success | 0.69 | 0.62 / +5 % | 0.65 / +7 % |
  | long (> 15 s) | 0.36 | 0.59 / +2 % | 0.46 / -12 % |
  Neighbour-stop risk is predictable from geometry (logistic per sd: length +0.79, min gap along the path -0.70, gap at
  target -0.53): exactly the risk term the sequence planner lacks (1848 at 376.6 s: 70 mm through the cluster). Success
  only weakly predictable, push duration not at all from start geometry (it depends on what happens in contact).
  gap_start has a + sign for neighbour stops: collinear with gap_path (min along the path), don't read it alone.
  Demo on the 1848 376.6 s decision (model fit on all 244 pushes = IN-SAMPLE, the hitting push 1848/8 is in it): chosen
  pin 7, 70 mm, min gap along the path 7.4 mm -> p(neighbour) logistic 0.61 / boosting 0.75; hand-built alternatives
  (not checked by the planner's grasp rules) pin 4 / pin 5 pushed 30 mm away from pin 7: 0.09 / 0.03 and 0.06 / 0.03 ->
  two short pushes ~0.14 combined. An expected-cost planner with this risk term picks the user's option. Real test =
  Phase 4 offline benchmark on held-out layouts.
  Held-out (run-grouped) calibration of p(neighbour): logistic predicted / observed per bin 0.07 / 0.08 (n 97), 0.13 / 0.16
  (90), 0.27 / 0.35 (20), 0.42 / 0.44 (18), 0.73 / 0.53 (19) -> calibrated up to 0.5, ~0.2 overconfident at the top;
  boosting worse (0.04 / 0.08, ..., 0.41 / 0.25). Use logistic + isotonic recalibration of the top end in the planner.
- Phase 2 / Track D prototype: scripts/rl/tracker_replay.py - EKF on the pin pose, quasi-static process (large noise
  only with the tip within 3 mm of the outline), per-camera updates with the 0.3 noise, chi2(3) 99.9 % gate, reset after
  6 all-rejected frames, non-penetration projection out of the measured tip. Replay on all 244 pushes (raw vs filtered):
  jumps (tip > 40 mm away) 6 vs 8 (NOT better; 163 resets probably create them), contact-phase step RMS 0.67 vs 0.62 mm,
  tip-in-pin overlap 20 % vs 0 % (by construction), net displacement ratio 1.00 (real motion kept), 3.5 % of camera
  measurements gated out. 1848 push_1: from 118.1 s camera 2 says (461, -60) mm vs camera 1 / history (466, -54): raw
  flips 2-3 mm per frame, filter rejects camera 2 and stays steady (= the horizon flicker the user saw). The 19.5 mm /
  26 deg motion at 117.2-117.5 is kept (tip within 3.5 mm = contact); real vs single-camera drift not decidable from
  tracks. Limit: with one camera the gate keeps whatever is consistent with the history. NEXT for D: score raw vs
  filtered end-of-push poses against the following scan (true resting poses), tune gate / reset on that.
  GROUND-TRUTH TEST (46 pushes followed directly by a scan, scan pose of the nearest pin = truth): end-of-push position
  error raw median 1.38 / p90 3.64 mm vs filtered 1.49 / 4.79 mm; yaw raw 1.8 / 4.8 deg vs 1.7 / 5.6; filter better in
  48 % -> NEGATIVE: smoother and consistent, not more accurate, worse tail. Likely: (1) hard non-penetration projection
  trusts the measured tip (its own ~1 mm tool / calibration error) and pushes the pin estimate away by 1-2 mm; (2) gating
  against history can keep a stale pose after real motion. Next for Phase 2: soft constraint with the tip as an uncertain
  measurement (jointly estimate pin pose + tip offset), tune gate / reset on the 46 scan-validated pushes, not smoothness.
  Variants on the same 46 (26 runs), end-of-push pos median / p90 [mm]: raw 1.38 / 3.64; hard proj 1.49 / 4.79; no
  constraint 1.39 / 3.96; soft (tip sd 1 mm) 1.44 / 4.55; soft (2 mm) 1.44 / 4.02; no gate + no constraint 1.40 / 3.96
  (yaw 2.2 deg median, worse) -> no temporal filter beats raw. Error structure (raw - scan): base x/y mean -0.43 +- 0.22 /
  +0.12 +- 0.29 mm, sd 1.50 / 1.95; PIN FRAME along-axis mean -0.94 +- 0.22 mm (~4 SE, toward the shank), across +0.26 +-
  0.25, sd 1.52 / 1.73. => end-pose error = slowly varying per push (sd ~1.6 mm >> 0.6 mm frame noise: time averaging
  cannot remove it) + a systematic ~0.9 mm along-axis shift (suspect a pin-centre convention mismatch tracker vs pinsee,
  cf. tonight's 3.5 mm push_env footprint bug). Phase 2 redirected: fix the MEASUREMENT (centre convention, occlusion in
  the pose fit) before filtering; the filter's value = removing the two-camera flip-flop without losing accuracy
  (no-constraint / soft variants 1.39-1.44 mm vs raw 1.38).
  Convention check: live tracker (scripts/real/pin_tracker.py -> pin_detect_zed HEAD centre +6 mm / half 10, SHANK -13.5 /
  9.5 = -23..-4 mm) and the scan (pin_fit: head +6, shank -23..-4) use the SAME pin frame -> not a convention bug. The
  -0.9 mm along-axis shift is fit behaviour (suspect: tool occluding the head at push end pulls the colour fit); needs the
  images, not the tracks. Prior result kept in mind (11-20, track_error_vs_scan.py): touching pins -> both cameras fit the
  same wrong blob and agree; contact is the best available "perception bad" signal.

### 2026-11-25 ~18:45 impedance again; pp.qd_k_ee=2500 not enough; --push-integral option added
- Wrist video at 1819 push-3 stall (3.0 / 5.0 s, both cameras): tip visibly touching the pin head (no gap >~1 mm) ->
  stall = contact without enough press: C3 commands ~0.2 mm into a pin its model thinks slides at ~0.1 N.
- User: no ForceAdapt; back to impedance. pinpush_1832 = communication reflex from the 14,15-only pinning default
  (my leftover) -> session default now ROBOT_CPUS 10-15 / OTHER_CPUS 0-9.
- pinpush_1834_2 (impedance + pp.qd_k_ee=2500, ff-adapt off): push 1 C3 lead toward the pin median 0.56 mm, 0.90 mm
  while the pin is static (1819 jointpos: ~0.2), 32 % static -> still swallowed by the impedance offset (~2.3 mm).
- New runner option --push-integral on: MpcCommand.integral_enabled also in C3 / repos (was hold only). Controller
  integral 350 x error, cap 2.5 N xy (integrator_limits), no windows -> removes the steady offset in ~1-3 s. Untested.
- RESULT pinpush_1834_2 (impedance + pp.qd_k_ee=2500): NEGATIVE. static share 42 % (1546 baseline 38 %), repos 3.0 /
  push, push 1 62.5 s with 32 s static / 11 repos; pushes 2-5 fast. C3 lead toward a static pin median 0.83 mm vs 1.83 mm
  in 1546 (correction: on impedance C3 already commanded ~1.8 mm when stuck - it replans from the lagging tip; the 0.2 mm
  was jointpos 1819). Mechanism unclear; dropped. Next: impedance + --push-integral on alone vs 1546.
- RESULT pinpush_1842 (impedance + --push-integral on, no qd_k_ee): best so far but n = 4 pushes: run ENDED itself 8/8
  graspable; static share 8 % (1546 38 %, 1819 jointpos 19 %, 1834_2 42 %), repos 0.75 / push, median push 0.85 s;
  |sp-tip| in C3 median 1.48 mm (1546 2.48); pin peak speeds 60-202 mm/s = same range as earlier runs (tracker jumps),
  no sign of integral overshoot. Push 1 moved 67 mm in 1.1 s then stopped (check replay: launch vs track swap). Layout may
  be easier (4 pushes vs 8). Next: repeat on a fresh comparable layout before making --push-integral the default.
- 1842 did NOT end cleanly (my earlier "finished on its own" was wrong): the confirmation scan aborted, "plan check failed
  for ['home']" then ['lift','home']: pushing left joint 4 0.21 rad from its limit and plan_ik_check demanded >= 0.25 rad
  along every move incl. the start -> no move allowed, not even home. 8/8 graspable = tracker only, unconfirmed.
  FIX (plan_ik_check.check, user-approved): a joint that STARTS inside the margin may not get closer than its start
  margin; every other joint / clearance unchanged. Tested offline: home from the 1842 end pose OK, folding j4 0.12 rad
  deeper FAIL, home->home OK.
- REPEAT pinpush_1848 (impedance + --push-integral on): 7 pushes, 5 graspable, 2 neighbour; static near pin (4 cm)
  5.4 s, 4.2 s of it in C3 = 0.8 s / push (1546 1.3, 1834_2 3.2, 1842 0.2). While static |sp-tip| 0.45-0.9 mm (was
  ~2.5): the integral works; remaining C3 standoffs short (<= 0.5 s), e.g. push 1 C3 set-point 0.25 mm BEHIND the tip
  with perceived gap -1.2 mm (perception says already inside the pin). Last push (pin #7) ran into a neighbour (61 mm /
  1.8 s) -> 7/8 -> 5/8. Verdict: keep --push-integral on for impedance (halves standoff / push, no overshoot seen).
- User 11-25 next big tasks: (1) smoother moves (jerky set-points: C3 plan switches 55-70 ms, repos start / stop,
  200 Hz set-point resets -> first an offline breakdown on 1842 / 1848), (2) multi-object CI-MPC (0946 --multi 2:
  267 ms / cycle, neighbours free bodies -> speed + neighbour-stay cost, Isaac first).


### 2026-11-25 ~18:30 jointpos LINK FIXED (pinpush_1819: 456 s, no reflex); stalls are planner/perception, not tracking
- Timing log (franka_hardware FRANKA_TIMING_LOG, scripts/real/franka_timing_analyze.py) located the losses: robot packets
  reached the process 1-1.5 ms late in 30 Hz clusters (= the Geminis' frame rate; my leftover camera drivers from the 17:47
  test ran through every "camera-free" speed test - those conclusions were wrong). Mechanism: r8169 RX runs in
  ksoftirqd/N at SCHED_OTHER on PREEMPT_RT (no irq thread) -> any normal task on that CPU delays robot packets.
  Fixes (runtime, persist later): ksoftirqd/14,15 SCHED_FIFO 90 (sudo chrt), NIC IRQ 130 -> 14-15, franka stack
  ROBOT_CPUS=10-15 / OTHER_CPUS=0-9 (14,15 alone starved the core: compute 0.07 -> 0.6-0.9 ms, 1816 reflex),
  CM update_rate 1001, robot_time filter clock. 1819: 50 lost commands in 456 s (49 "slow send" > 0.3 ms, 1 network),
  no reflex. (RT kernel, C-states off, NIC ASPM off also still active.)
- Offset: |set-point - tip| xy in C3 mode 1546 impedance median 2.48 / p90 3.46 mm -> 1819 jointpos 0.68 / 2.80 mm
  (kinematic tip; p90 = filter lag in fast moves; tool / grip compliance under load not measured).
- 1819 pushes: 3 graspable, 1 neighbour, 3 stopped; static share 19 % (1546: 38 %), repos 1.1 / push (2.9).
  Push 3 stall (4.6 s): tip tracks the set-point to 0.1-0.3 mm, perceived ee_gap -0.5..+0.7 mm, C3 set-point only
  ~0.2 mm into the pin for 4 s, pin static, cost stuck ~3000 with a ~2400 candidate untaken until the progress repos.
  => the stall is C3 commanding sub-mm penetration on a perceived contact with 1-3 mm perception error (the impedance
  offset only made it worse). Unverified: real gap vs real contact (check wrist video). (f_plan in log.jsonl is ~0 in
  every push incl. successful ones = the ff wrench with --ff-adapt off, NOT C3's contact force; don't use it.)
- "Runaway" (user): after push 4 (neighbour stop) pin_plan replanned with blocker steps ("pin already graspable: runs
  to its target") -> pushes 5-7 re-pushed graspable pins #0 / #7 to clear room for #2; user stopped at the end stall.

### 2026-11-25 ~16:50 RT kernel booted (5.15.0-1120-realtime PREEMPT_RT): checks pass, position control not yet retried
- Why: pinpush_1611 (llc_mode joint_position, franka_hardware rate limiter ON, built 16:10:41) ran 200 s, then reflex
  joint_motion_generator_velocity + acceleration_discontinuity -> the limiter does not cover late / missed 1 kHz cycles
  on the non-RT kernel. pinpush_1635 was impedance (no reflex).
- RT kernel: /sys/kernel/realtime 1, NVIDIA 595.91.07 works (RTX 4090), ulimit -r 99, franka_hardware will now pick
  RealtimeConfig::kEnforce (hasRealtimeKernel). cyclictest 30 s, 4 threads, FIFO 98, idle desktop: avg 1-3 us, max
  84-384 us (CPU governor still powersave, /dev/cpu_dma_latency not writable). Robot ping 0.2 s interval: 0 % loss,
  0.19 ms avg (a 10 ms flood loses 72 %: the robot rate-limits ICMP, not a link problem).
- Still open (need sudo): governor -> performance; drop `priority 99` from /etc/security/limits.d/99-realtime.conf
  (login session runs at nice 19). Then: libfranka communication_test, then the jointpos pinpush (robot_honest_test.md).
- 16:52 sudo fixes applied (governor performance on 32 threads, `priority 99` removed; nice 19 stays until re-login).
  communication_test (RT kernel, kEnforce, load 5.9 from Chrome 87 %): 9993 / 10000 cycles, 7 lost robot states in 10 s
  (0.07 %), success avg 1.00, min 0.96 in one 100-cycle block (#9700, i.e. 4 of the 7 in one burst). Next: jointpos pinpush.
- 16:54 pinpush_1654 (jointpos, RT kernel, taskset 0-15, Chrome pinned to E-cores 16-31): hold clean, 5 joint moves
  clean, then joint_motion_generator_acceleration_discontinuity 0.67 s into the first Cartesian move (look pose), arm at
  ~0.01 rad/s. robot_state: lost-cycle episodes at t 37.8 s (sr 0.97, survived) and 67.1 s (sr 0.98 = the reflex). The
  libfranka rate limiter (robot.cpp:201) does NOT absorb a lost packet. Causes found: deep C-states enabled (C3_ACPI exit
  latency 1048 us > one cycle; acpi_idle on the i9-13900K) and a Realtek RTL8111 NIC (r8169, Franka advises Intel).
- 17:00 C2/C3 disabled at runtime (sudo, until reboot; persist later via GRUB if it holds). pinpush_1659 was killed by
  my communication_test connecting mid-scan (robot serves one FCI client) -> not a data point.
- 17:03 communication_test x4 after C-states off: min success 0.99 / 0.99 / 1.00 / 1.00 (<= 1 lost per 10 s, last run
  0 lost) vs 7 lost + a 4-cycle burst before. Next: jointpos pinpush again.
- 17:02 pinpush_1702 (C-states off): reflex again (velocity + acceleration discontinuity) 4.8 s into the 2 rad joint-7
  scan move. Lost-cycle episodes: t 58.1 s with |dq| 0.001 (survived), 64.3 s with joint 7 at 0.394 rad/s (reflex).
  MECHANISM (the "works, then craps out"): losses still occur ~1 per 30 s under session load; harmless at rest, fatal
  when one hits a move. Our filter advanced a FIXED 1 ms per update (af32f46), so after a lost packet the command is
  1 ms behind the robot clock -> velocity halves for one cycle. Franka's joint_position_example_controller uses
  robot_time instead. libfranka limitRate (fixed kDeltaT) cannot fix it and would clamp a correct 2 ms advance.
- FIX (cartesian_impedance_control f06caf1, built): claim fr3/robot_time (real robot, jointpos only); integrate the
  filter in 1 ms sub-steps per elapsed robot cycle, joint-move clock likewise; lost cycles logged (throttled WARN
  "robot cycle(s) since the last update"). franka_hardware joint-position rate limiter back OFF (Franka default).
  Isaac path unchanged. Untested on the robot.
- 17:09 pinpush_1709 (with f06caf1): reflex at REST 13 s after homing (velocity + acceleration discontinuity +
  communication_constraints_violation): success rate 0.05 for ~270 ms (t 17.8-18.05 s) = ~95 % of commands not received.
  No "robot cycle(s)" warning -> robot_time advanced 1 ms per update (libfranka drains to the newest state, so a stalled
  CM thread WOULD show a jump): the PC got every state on time and sent every command, the commands arrived late / not at
  all = outgoing / NIC path, not our clock. Nothing in the kernel journal; no swap in use (48 GB free).
  Found: the Realtek NIC has ALL PCIe link power saving on (l1_aspm, l1_1/l1_2 aspm + pcipm, clkpm = 1); r8169 + L1
  substates is a known source of packet stalls. Next: disable them (sudo, runtime), then rerun; if stalls persist ->
  Intel NIC. Also open: memlock limit (CM "Unable to lock the memory").
- 17:23 pinpush_1723 (ASPM off): 162 s, scan + 2 pushes, then velocity/acceleration discontinuity reflex. robot_time fix
  works (4 x 3-cycle gaps survived, logged). But loss episodes: 3 in 0-89 s (scan), 21 in 89-162 s (C3 planning), last at
  |dq| 0.06. ROOT CAUSE of the load dependence: mpc_free_space_session.sh pinned the franka stack to ROBOT_CPUS 28-31 (old
  machine's NIC-IRQ cores) = E-cores here, which I had also given to Chrome (GPU process 80-93 %); the user's taskset 0-15
  prefix was overridden by the script. Fixed defaults: ROBOT_CPUS 14,15 (P-core 7 alone), OTHER_CPUS 0-13. NIC IRQ 130 is
  on CPU 5 -> move to 14-15 (sudo).
- Buzz (user: "bang-bang"): 200 Hz robot_state, tau_J > ~25 Hz std, push phase: jointpos 0.10-0.12 Nm (j1-j4) vs impedance
  1635 0.16-0.40 -> no excess in the < 100 Hz band; peaks 14-17 Hz (j2/j4). Higher-frequency content not visible at 200 Hz;
  next run: 1 kHz robot_state capture during a push. Tip vs set-point 2.1 mm median (filter lag ~2/omega x v at omega 60).
- 17:37 pinpush_1737 (pinning 14,15 + NIC IRQ 14-15): communication_constraints_violation at rest after 19 s (sr 0.78).
- 17:42 CONTROL EXPERIMENT: Franka's stock joint_position_example_controller, no cameras / session (Desk open): 141 s, no
  reflex, 3 small loss episodes (min sr 0.98). Today's sessions: impedance runs had 3-12 loss episodes/min too (torque
  mode tolerates them). => the losses come from the session load, and the 11-16 entry (c3push_1259/1301/1304/1307, below)
  already found the cause: wrist Geminis' colour + SW registration (CAMERA=3, which pinpush uses) degrade the link to
  success 0.19 while the arm moves; GEMINI_DEPTH=only = 1.000. I missed that entry and chased kernel / NIC / pinning
  first. Next: confirm with Franka's example + Geminis in pinpush config, then a fix that keeps pin detection working.
- 17:50 Franka example + both Geminis (pinpush config, slow motion): 0 loss episodes in 42 s off -> 5 in 88 s on (min
  0.93), no collapse. Speed test (joint_position_speed_test_controller, j1 +-0.12 / j7 +-0.2 rad, 0.3 / 0.5 rad/s, no
  cameras, no session): run 1 acceleration-discontinuity reflex after ~13 s of motion, run 2 clean 68 s.
- ROOT CAUSE (user: "hardware works"): libfranka's robot-paced communication_test is clean, every ros2_control run loses
  cycles. ros2_control_node (humble 2.54) paces its loop with rclcpp sleep_until on the SYSTEM clock; timesyncd had a
  -66 ms offset (slewing at up to 500 ppm) + 6.8 ppm drift. At update_rate 1000 the loop falls behind the robot's 1 kHz
  packets by one cycle every ~2 s while slewing (~150 s otherwise) -> commands sent late (loss burst) and a skipped state
  (the "3 robot cycle(s)" warnings). Fits: bursts every 2-5 s in 1723, idle example episodes at 20 / 133 / 136 s, bursts
  at rest, comes and goes, impedance runs 3-12 episodes/min (torque mode tolerates them).
- FIX: franka_bringup controllers.yaml update_rate 1001 -> loop always wakes early, the blocking readOnce paces it with
  the robot clock (controllers time with robot_time: ours f06caf1, Franka's examples). Patch updated. Untested.

### 2026-11-25 ~16:20 robot pinpush_1546 (recalibrated, tool_1531, --table-z 0.0025): tracker fixed; stalls = no push force
- Calibration worked: ZED table fit 3.6-3.8 mm, tilt 0.6-0.7 deg (before 5.8-6.5 / 1.0-1.2); tracker camera disagreement
  median 1.0 mm, p90 3.5 (0908: 3.8 / 10.9), jumps > 5 mm / 20 deg 1.3 per 1000 messages (0908: 6.3), two-camera share
  90 %. Tip at the intended height (7.2-8.4 mm above the table; 0908 ~11.5).
- Stop at 7/8 graspable: the push budget (declutter loop PIN_LOOP 8) was used up with one planned step (#0) left.
- Stalls (static 38 %: pushes 2 / 6 / 7 / 8, 3-11 s each): tip touching the target (gap -1.2..+2.3 mm; one episode 5 mm),
  set-point 2.1-3.4 mm ahead of the tip, NO neighbour within 15 mm, and the bias-corrected wrist force toward the pin
  is -1.7..+0.4 N (raw 1-4 N = sensor bias, free-air bias 1.6-3.5 N). Mechanism: C3 commands a 2-3 mm set-point lead
  (its pusher model expects the light pin to move), the impedance controller's steady offset (~2.3 mm + ~1 mm dead band,
  measured 11-24) eats it -> no contact force, the pin does not move, C3 waits. Position control (removes the offset)
  was rejected by libfranka this morning.
- Near-collision: push 4 (pin #4) started 28 mm from a neighbour and was driven 23 mm in 0.9 s straight to 1.6 mm of it
  (guard stop); push 5 started 3.1 mm away -> contact in 0.4 s (guard stop). Single-object C3 does not see neighbours.

### 2026-11-25 ~15:40 re-calibration: ZED moved, wrist cameras drifted again, table = 2.5 mm in the kinematic frame
- ZED moved ~238 mm / 3.6 deg (almost purely horizontal, so the table-height check still passed). Checker runs
  1443 / 1449 / 1457 and ChArUco 1505 / 1511 / 1516 (rigid board read in every ZED frame); refit on the ChArUco runs:
  wrist cam-vs-cam 3.5-4.2 -> 0.39-0.57 mm (held out), ZED hold-out in-plane 0.12-0.71 mm. Installed (63f6b87).
- The wrist cameras drift ~4 mm (~0.7 deg) between sessions without being touched (11-23 1 mm -> 11-24 4.2 mm -> refit
  0.5 -> 11-25 4.2 mm): mount not rigid enough or knocked. This is a direct cause of the tracker's 3-4 mm camera
  disagreement (the table-height re-fit, 12:30 entry, partly compensated it). Needed: a session-start check.
- Tool re-gripped: tool_1531, ZED side view 269.4 mm, ruler 269.3 mm with the table at 2.5 mm (table at 0 would give
  266.8 mm). User: no sheet under the pins, base on the table -> the arm's kinematic zero is ~2.5 mm below the table
  surface. Runner + tracker: --table-z 0.0025 (docs/robot_honest_test.md).
- camera_2 stalled silently at the tool session start (no driver error); replug fixed it.

### 2026-11-25 ~14:40 Isaac scaling test: 6 instances are NOT faster than 3 (stopped after 10 of 44 runs)
- Same scenes, PDGlsRCside: wall time per run 3 -> 6 instances: s0 94 -> 249 s, s1 249 -> 447, s2 110 -> 512, s3 160 -> 380,
  s4 41 -> 147 (2-4.6x); throughput ~0.9 vs ~0.8 runs/min; planner wall ms per cycle 85 / 110 (median / p90) -> 101 / 131
  (contention changes the behaviour too). GPU 94-98 % busy at only ~129 W, CPU ~50 % (no core saturated), RAM free.
- With 3 instances: GPU 95 % at 128 W, CPU 38 %. The limit is GPU-side (instances queue on the GPU), not CPU / RAM; my
  earlier "invisible viewport rendering" explanation was a guess, not verified. Scaling instances on one GPU does not
  help; options: less GPU work per instance, or more GPUs. Stopped for the robot session (ZED + tool recalibration).

### 2026-11-25 ~early: honest CMA pol4 = NO gain; its one consistent signal ('prefer behind') alone = clear push_env gain -> Isaac configs (src-f1)
- pol4 (~/ci_mpc_runs/rl/pol4_honest_rc, 30 gens, 24 scenes, honest + repos_eval_contact): held-out (1749 / 1754 / 1905,
  14 x 8) vs hand rules 47.2: final mean +7.0 [+0.0, +15.1], best gen 12 -2.3 [-10.4, +4.4], gen 25 +5.7, gen 10 +13.1;
  CMA mean above default most generations. => the 19-weight learned rule does not beat the hand rules even in its own env.
- Both learned selections weight side_cos > 0 (2.62 final mean / 1.26 gen 12) = the robot diagnosis (tip lands in front).
  Ablation (hand rules + ONLY policy_s = (w, 0, 0), $JOB/tmp/side_only.py, same held-out, CRN): hand 40.9 / 66 % / repos 1.5;
  w 1.26: -9.1 [-16.1, -2.0], 81 %, repos 3.9; w 2.62: -8.5 [-16.9, -0.4], 79 %, repos 4.2.
- c3plus_batch PDGlsRCside / PDGlsRCCside (d001f7c) = PDGlsRC / PDGlsRCC (ci-mpc-45) + that preference (w 1.26). Next:
  Isaac s0-21 after ci-mpc-45's RCC pass (outcomes vs existing baselines, then a fresh pass on disagreeing scenes). push_env
  failed calibration, so this is a proposal only.

### 2026-11-25 ~10:00 robot pinpush_0946: PDGlsRCside + --multi 2 (8 mm push height), stopped by the user after 2 pushes
- Planning 267 ms median / 377 p90 per cycle, a new plan every 280 ms (0908 single-object: 35 ms, every 70 ms): each
  cycle scores several candidates, each a multi-body solve -> stale plans, hesitant motion.
- Push 1 (pin 5, run-plan target 99 mm, broadside between neighbours centred 26-29 mm either side of the line): 26 s,
  7 repositionings; the tip spent ~22 s 25-45 mm behind / beside the pin, pin within +-3 mm; then a short push and a
  tracker jump (+16 -> +33 mm along, yaw 43 -> 117 deg in 1 s, tip lifted) -> neighbour guard stop.
- C3 horizons that move the pin > 2 mm: 13 (0908: 439); 62 % end < 2 mm from a neighbour, 92 % close on one (0908: 5 %,
  16 %). Expected without a neighbour stay cost: the neighbours are free bodies in the model, so pushing through them
  is physically predicted and costs nothing (E2 showed the same at 0908 states).
- Push 2 (pin 1): aborted, the wrist tracker found no pin at the listed pose in 62 s (0 of 485 fits accepted) - the pin
  list after push 1 was wrong (push 1 ended on a tracker jump).
- Read: not a test of multi-object C3+ itself (4x slower replanning, a 99 mm target through a gap, perception failures);
  confirms the order in docs/declutter_deep_dive.md: run plan and estimator first, multi-object C3+ needs a stay cost
  and a fast enough solve (Isaac first).

### 2026-11-25 ~12:30 pin tracker deep dive: the ZED table height is ~3.5 mm too high (proven); 0931 dropouts = camera_2 stalled
- Jumps: of 75 track jumps (> 5 mm / 20 deg between messages) in 0908, 47 come from the two wrist cameras disagreeing by
  > 5 mm and 25 from a camera dropping out of the fused mean; camera_1 vs camera_2 disagreement median 3.0-4.0 mm (p90
  5-11) in every run. Not a timing effect (a few ms equivalent), not a constant offset (only ~2 mm of it).
- Mechanism: the tracker intersects each camera's rays with the table plane at the ZED table height; a plane too high
  shifts each camera's estimate toward that camera (opposite sides -> they disagree). Per push, the height-only model
  gives |dz| 3.3-4.9 mm (signs flip with the logged camera order).
- Proof (scripts/real/refit_tracker_table_z.py, 0908 pushes 4-6, recorded wrist frames re-fitted as the tracker does):
  |cam1 - cam2| median 3.43 mm at the ZED table 6.1 mm -> 1.26 mm at 2.5 mm; sweep 0.5 / 1.5 / 2.5 / 3.5 / 4.5 mm:
  1.86 / 1.31 / 1.26 / 1.60 / 2.17 mm -> the cameras agree best with the table at ~2 mm. Three independent estimates
  of the real table: wrist depth at tipcheck 2.5 mm, ZED tool length + ruler ~2.3 mm, camera agreement ~2 mm; the ZED
  plane says 5.8-6.5 mm.
- The same error sets the push height (runner: tip at ZED table + z_push): 0908 pushed ~3.5 mm higher than intended
  (stalls on the head's top edge), 0931 (z_push 5 mm) was actually at about the intended 8 mm.
- 0931 dropouts: camera_2 delivered NO frames from 70 s to 203 s (133 s gap covering all 3 pushes; driver log: device
  lock errors at start); the tracker ran on camera_1 alone (2-camera share 0 %). The earlier reading "the lower tip
  occludes the pin" (~11:30 entry) is WRONG - retracted. Nothing checks camera health during a run.
- Fixes (no heuristics): one measured table height for runner + tracker (wrist depth / a tip touch / ZED re-calibration)
  instead of the ZED plane; camera health check (stalled stream -> stop, not silent single-camera tracking).

### 2026-11-25 ~12:00 C3+ horizons push the pin INTO neighbours (user, pinpush_0908 98.7 s): neighbours are not in the model
- 0908 push_2 (stopped "neighbour"): the C3 horizons' predicted pin footprint closes on neighbours to 1.5-4 mm (pin #4,
  then #6, where the guard stopped the push), while the current gap was 8-9 mm.
- Cause (code): the real runner gives the other pins to C3+ only as a SAMPLER keep-out for touch-downs
  (cp.obstacle_clearance 0.004) and sets pp.n_obstacle = 0 (no neighbour contacts in the LCS); cp.w_neighbour (rollout
  ranking term) is 0. So the MPC's dynamics x+ = LCS(x, u) contain only the pushed pin and the tip: predicted
  trajectories through a neighbour are feasible and cost the same as any other; the cost has no information about
  neighbours. Avoidance lives only outside the optimisation (pin_plan's straight-line corridor, sampler keep-out, the
  hard neighbour guard).
- History: neighbours as fixed walls in the LCS were tried 11-17 on the PRE-honest stack (fake robot / LCS plant) and lost
  (timeouts, 27-34 repos): "the model treats a neighbour as a wall, plans shove into it" - with the phantom-force model
  the plans themselves were wrong. The honest stack removed that artefact, so that verdict needs re-testing.

### 2026-11-25 ~11:30 robot pinpush_0931 (z_push 5 mm): stalls gone in 3 pushes, but the run broke on TRACKER DROPOUTS
- Same as 0908 plus --z-push 0.005 --z-floor 0.004 --table-guard 0.002. Tip at 5-6 mm above the ZED table as commanded.
  3 pushes: 1 graspable, 2 neighbour stops; static near pin 8 % (0908: 37 %), pins moved as soon as touched. Only 3
  pushes, so no claim on stalls beyond "not seen".
- Both stops: the wrist tracker had no accepted fit for 1.0-1.5 s while the tip was at the pin (push 1: "last fit 1.46 s
  ago", 6 relocations), then the estimate jumped 11-17 mm -> neighbour guard "pin within 0.0 mm of another pin (contact
  or track swap)". Near-pin states with track age > 0.25 s: 26 % (0908 1 %, 1809 / 1905 0 %).
- RETRACTED (12:30 entry): the dropouts were camera_2 not streaming (133 s gap), not occlusion by the lower tip.

### 2026-11-25 ~11:00 pins do not follow the planned line: first hypothesis test (user: no heuristics, find the mechanism)
- H1 (stable pushing): a single point push translates the pin only if the force line passes through its centre of
  friction (head: the shank hangs) within the friction cone (+-atan 0.2 = 11 deg) -> only ~4 straight directions (pin
  axis +-, perpendicular +-). Prediction: misalignment of the planned line to those directions predicts drift.
  Robot honest pushes (0908 1905 1809 1757 1754 1840 1852, 31 with pin motion > 5 mm): NOT supported, Spearman rho
  -0.01 (p 0.97); even aligned pushes drift 0.70 mm sideways per mm moved. Isaac PDGlsRCside (side + side2, 245
  pushes): drift exists there too (sideways/moved median 0.27, max sideways median 8.9 mm, p90 14.2, yaw change 22
  deg, still 100 % reached) and misalignment does correlate (rho 0.32, p 3e-7: 0.21 aligned -> 0.31 at 25-45 deg).
- Read: (1) the mechanics effect is real but explains only part, and only in sim; (2) the robot drifts ~2-3x more than
  Isaac with no relation to alignment -> robot-specific factors dominate there (tracker jumps, push height, side-on
  first contact). (3) Structural: pin_plan certifies the STRAIGHT sweep start -> target (path_clear, access strip),
  while C3+ minimises a pose cost (x, y, yaw) with no path term, so the executed path is unconstrained; Isaac pins leave
  the certified line by 9 mm median even when every push "reaches". The two levels do not share a model, so no
  guarantee of the plan holds during execution.

### 2026-11-25 ~10:00 robot pinpush_0908 (PDGlsRCside, impedance, tool_0856): 7/7 graspable, but stalls at the pin; PUSH HEIGHT
- Position control did not start on the robot (session_090708): libfranka "Move command rejected: command not possible in
  the current mode (Idle)" in startJointPositionControl at the switch from move_to_start -> ros2_control_node aborted.
  Not debugged yet; Franka's joint_position_example_controller would separate robot setup from our switch sequence.
- pinpush_0908 on impedance: ends 7/7 graspable, 8 pushes (4 graspable, 2 neighbour, 2 interrupted by the next plan);
  static near pin 37 % (honest 1757/1809/1905: 29-34 %), repos 5.5/push, tip behind 47 % of near-pin states (was 6-17 %).
  Pushes 3 / 6 / 7: 15-17 s static each. User: stalls at the screw, landings on pins, pushes feel 1-2 mm high.
- Height (main suspect): the runner pushes at ZED table + z_push 8 mm; ZED table 5.8-6.5 mm (drifts +0.6 mm over the
  session). The wrist-camera table at tipcheck is 2.5 mm, and the ZED side-view tool length (266.12) agrees with the
  ruler length computed from that table (266.34) to 0.2 mm -> real table ~2.3 mm, i.e. the push height is ~3.5 mm higher
  than intended (11-24: ~1.3 mm). Pusher centre ~12 mm above the table, sphere bottom ~9 mm: the shank (dia 8, 1-9 mm)
  is missed and the 10 mm head is only touched at its top edge. Even the intended 8 mm centre hits the shank 3 mm above
  its axis (contact normal ~49 deg downward: pushes the pin into the table).
- Perception also contributes: 1/3 of near-pin states have the tracked pin footprint overlapping the tip surface
  (median 1.8 mm, p10 4.7 mm), more than the height alone allows (<= ~1 mm at that engagement) -> tracker error >= 1 mm
  (known: 0.9 mm jitter + 14 ms stamp lag).
- Plan force: in static states with the tracker gap 0-1.5 mm, the set-point is only 0.3-1.4 mm ahead of the tip
  (0.3-1.0 mm inside the pin) -> <= ~1-3 N at K 2500 before the ~1 mm dead band: weak pushes.
- Next run: `--z-push 0.005 --z-floor 0.004 --table-guard 0.002` (centre 5 mm above the ZED table: shank axis / head
  middle if the real table is ~3 mm lower; if the ZED were right, the sphere bottom is still 1.9 mm above the table).

### 2026-11-25 ~07:00 PDGlsRCside CONFIRMED on pass 2 (side2): 0 timeouts, ~35 % faster, same graspable -> robot candidate
- ~/ci_mpc_runs/isaac_c3plus/side2: PDGlsRCside vs PDGlsRC fresh, s0-21, unloaded, 44/44 ok.

  | | reached | timeouts | graspable /160 | all graspable /22 | median scene time | median reached-push time |
  |---|---|---|---|---|---|---|
  | PDGlsRC pass 2 | 130/138 (94 %) | 8 | 148 | 15 | 93 s | 12.2 s |
  | PDGlsRCside pass 2 | 125/125 (100 %) | 0 | 149 | 16 | 62 s | 10.0 s |
  | PDGlsRCside pass 1 | 120/120 (100 %) | 0 | 148 | 17 | 68 s | 10.2 s |

  Paired graspable RCside - RC (pass 2): +0.05/scene (3/3/16). Over both passes RCside: 0 timeouts in 245 pushes vs RC
  14 in 274 and PDGls 22 in 134.
- Read: the learned 'prefer behind' ranking does not raise the share of graspable pins (within noise, as expected) but
  removes timeouts and cuts scene time by about a third; consistent over 2 passes and both scene sets. Robot candidate
  for the next session (docs/robot_honest_test.md item 3), together with position control.

### 2026-11-25 ~05:50 PDGlsRCside (src-f1's learned 'prefer behind' candidate ranking on PDGlsRC): best so far, pass 1
- ~/ci_mpc_runs/isaac_c3plus/side, s0-21, unloaded, 44/44 ok (PDGlsRCside + PDGlsRCCside). policy_c / policy_r = the hand
  rules, policy_s = (1.26, 0, 0): candidate cost x 0.28 behind the pin, x 3.5 in front. Baselines: rc1 (hab1), rc_held2.

  | config | hab1 reached / graspable (69) / all / median time | held-out reached / graspable (91) / all / median time | timeouts (all 22) | repos/push |
  |---|---|---|---|---|
  | PDGls | 73 % / 61 / 8 / 312 s | 94 % / 82 / 7 / 233 s | 22 / 134 | 4.0-6.2 |
  | PDGlsRC | 95 % / 64 / 9 / 90 s | 96 % / 80 / 5 / 106 s | 6 / 136 | 4.0-4.3 |
  | **PDGlsRCside** | **100 % / 62 / 9 / 55 s** | **100 % / 86 / 8 / 82 s** | **0 / 120** | 4.5 |
  | PDGlsRCCside | 96 % / 62 / 7 / 67 s | 100 % / 81 / 5 / 91 s | | |

  RCside - RC graspable: hab1 -0.18/scene (1/2/8), held-out +0.55/scene (5/1/5); vs PDGls +0.09 / +0.36. Seeds 19-21
  (overlap src-f1's pool): RCside 21/22 vs PDGls 22/22, RC 19/22. Median time of a reached push 10.2 s (RC 11-13, PDGls 26-33).
- Read: graspable outcome within noise of both baselines; the clear signals are 0 timeouts in 120 pushes and the
  shortest scene times. Not the 2.5x repos increase push_env predicted (4.5 vs 4.0-4.3/push). RCCside adds nothing.
- Running: pass 2 of PDGlsRCside vs PDGlsRC on s0-21 (side2, ~07:00) before calling it.

### 2026-11-25 ~04:50 PDGlsRCC (current tip also scored in contact, e82d23f) NEGATIVE; mechanism guess wrong
- ~/ci_mpc_runs/isaac_c3plus/rcc, s0-21, unloaded, 22/22 ok. Against the unloaded baselines (rc1 hab1, rc_held2):

  | config | hab1 reached / graspable (69) / median time | held-out reached / graspable (91) / median time | cheaper-sample switches/push |
  |---|---|---|---|
  | PDGls | 73 % / 61 / 312 s | 94 % / 82 / 233 s | 0.1 |
  | PDGlsRC | 95 % / 64 / 90 s | 96 % / 80 / 106 s | 2.9 / 3.2 |
  | PDGlsRCC | 86 % / 62 / 78 s | 92 % / 72 / 157 s | 2.5 / 3.1 |

  RCC - PDGls graspable: hab1 +0.09/scene (1/2/8), held-out -0.91/scene (2/5/4; within the ~1 pin/scene pass-to-pass noise).
- Why it lost / did nothing: the cheaper-sample rate barely moved (3.0 -> 2.8), so the in-contact vs out-of-contact
  comparison is NOT what drives RC's switches; the correction only acts when the current tip is 0-30 mm off the face,
  so most of those switches must fire while the tip is already in contact (candidates shifted to 1 mm penetration
  vs the current contact state). Flag stays off (default). Not pursued further tonight.

### 2026-11-25 ~01:30 rc_held2 (same code, unloaded): run-to-run spread is as big as the effect; RC = same outcome, ~2x faster
- 2nd pass of PDGls vs PDGlsRC on s11-21 with the machine otherwise idle (rc_held ran at load 32-34 next to the CMA).
  ~/ci_mpc_runs/isaac_c3plus/rc_held2. Analysis: scratchpad ab2.py (reached, final graspable, all-graspable, sim time,
  repos switches per push by trigger).

  | run | reached | graspable /91 | all graspable | median sim time | repos/push: progress / cheaper sample |
  |---|---|---|---|---|---|
  | PDGls pass 1 (loaded) | 70/83 (84 %) | 70 | 2 | 335 s | 5.5 / 0.1 |
  | PDGls pass 2 | 64/68 (94 %) | 82 | 7 | 233 s | 3.9 / 0.1 |
  | PDGlsRC pass 1 (loaded) | 63/79 (80 %) | 75 | 3 | 243 s | 3.1 / 3.0 |
  | PDGlsRC pass 2 | 76/79 (96 %) | 80 | 5 | 106 s | 1.1 / 3.2 |

  Same config, pass 2 - pass 1: PDGls +1.1 graspable pins/scene (7/2/2), RC +0.45 (6/1/4). Within pass 2: RC - PDGls
  -0.18/scene (2/4/5). Both passes pooled: reached 89 vs 88 %, graspable 152 vs 155 of 182; RC's median scene time is
  roughly half (pass 2: 106 vs 233 s).
- Read: (1) single Isaac passes are noise-dominated here; the pass-to-pass change of ONE config is bigger than the RC
  effect. Compare only within one load condition, ideally 2 passes. (2) Load may contribute: the planner's wall time
  per step was 118-119 ms loaded vs 86-90 ms unloaded (sim latency per solve about one physics step more); not separated
  from plain run-to-run noise. Rule from now on: candidates and baselines run under the same load, no CMA next to Isaac.
  (3) RC: no outcome gain on held-out scenes, but the same outcome in about half the time; the hab1 "95 vs 73 %" was
  partly noise too. Mechanism of RC's switching change in e82d23f (cheaper sample 0.1 -> 3 per push).
- Queued (unloaded): PDGlsRCC s0-21 (rcc), then PDGlsRCside + PDGlsRCCside s0-21 (side). Baselines for them: rc1 (hab1,
  mostly unloaded; pol3 started 20:41) + rc_held2.

### 2026-11-24 ~23:50 held-out check of repos_eval_contact (rc_held): MIXED, the hab1 win does not transfer cleanly
- Scenes 11-21 = the 11 real scan_1 clusters not used anywhere before (mean nearest-pin distance >= 2 cm to every
  earlier layout: 0853 1106 1142 1148 1216 1232 1244 1537 1757 1809 1905; added to c3plus_batch REAL_SCENES).
  PDGls vs PDGlsRC, parallel 3 next to src-f1's CMA (load 32-34: runs 12-18 min instead of 5-6), 22/22 ok.
  ~/ci_mpc_runs/isaac_c3plus/rc_held.

  | config | pushes reached | final graspable | all graspable | median sim time | repos/push | static | behind/beside/front |
  |---|---|---|---|---|---|---|---|
  | PDGls | 70/83 (84 %) | 70/91 | 2/11 | 335 s | 5.6 | 59 % | 12/23/64 % |
  | PDGlsRC | 63/79 (80 %) | 75/91 | 3/11 | 243 s | 6.1 | 52 % | 18/21/61 % |

  Paired per scene: reached share -3 pts (better/worse/equal 4/5/2); final graspable +0.45 pins/scene (5/3/3);
  sim time -94 s median. One scene carries the reached gap: s21 (1905 layout) PDGlsRC 3/8 reached, 4/7 graspable,
  490 s time limit vs PDGls 8/8, 5/7.
- Read: on hab1 the fix was a clear win (95 vs 73-88 % reached); here it is not: about the same task outcome (+5
  graspable pins of 91, small, noisy), faster, still mostly in front (61 %). The "tip lands behind" effect is much
  weaker (12 -> 18 % vs 12 -> 26 % on hab1). So the hab1 gain was partly scene-specific. Keep it as a candidate, NOT
  as the reference: the morning A/B of the learned rules runs against both PDGls and PDGlsRC, hab1 + rc_held scenes.
- TODO: why PDGlsRC stalls on s21 (time limit with 3/8 reached).

### 2026-11-24 ~22:10 learned-rule NaN bug fixed (5721614); honest CMA restarted as pol4 (src-f1)
- ci-mpc-45 found: policy_c's margin (curr - best) / curr = inf / inf = NaN when the current plan cost is inf; even with
  weight 0, 0 * NaN poisons the score -> 'NaN > 0' False -> no switch where the hand rules' progress rule fired. So the CMA
  init was NOT the hand rules there (my 2-push check missed it). pol3 (12 gens) discarded (~/ci_mpc_runs/rl/pol3_honest_rc_NaNbug).
- Fix: _rel_margin (finite unchanged; a inf / b finite -> 1, b inf / a finite -> -1, both inf -> 0) for policy_c and
  policy_r, nan_to_num guard. Equivalence hand rules vs init policy: 16/16 pushes ($JOB/tmp/equiv_test.py).
- pol4 (~/ci_mpc_runs/rl/pol4_honest_rc): as pol3 (honest + repos_eval_contact 0.001 fixed, 19 weights) but 24 scenes per
  generation (pol3: the default's cost moved 22-50 between generations on 16 scenes). Morning: Isaac A/B vs PDGlsRC
  (hab1 0-10, 2 passes; report with / without ci-mpc-45's seeds 19-21, which overlap the training pool).

### 2026-11-24 ~20:50 Franka position-control LLC (llc_mode joint_position): Isaac smoke test passed
- cartesian_impedance_control 4118238 (pushed, branch isaac-sim-pinocchio; patch regenerated, base f8d5fe2: there is no
  local main). Isaac jp_val (PDGlsJP, hab1 s0-s2, emulated Franka joint impedance): 0 crashes, s0 7/7 goals all graspable,
  s1 5/5 all graspable, s2 4/8 not cleared (s2 fails in every config: rc1 6/8, hab1 2/2 both not cleared). Tip vs
  set-point median 0.34-0.40 mm (impedance 1.2-1.4 mm), p90 2.1-2.9 (filter lag in fast moves). A code check only (the
  emulation tracks by construction); sims assume ideal tracking (user).
- Robot config prepared, not run: scripts/real/controller_configs/real_robot_controllers_push_jointpos.yaml (PARAMS=...).
  First robot use = free-space test (docs/robot_honest_test.md), then pushes with --set cp.repos_eval_contact=0.001.


### 2026-11-24 ~20:30 Isaac rc1: repos candidates scored in contact (cp.repos_eval_contact=0.001) WINS on hab1
- ~/ci_mpc_runs/isaac_c3plus/rc1, scenes 0-10, parallel 3, 22/22 runs, 0 fails (analysis: scratchpad isaac_ab.py logic,
  near-pin = tip < 25 mm from the pin, static = pin < 1 mm/s over 1 s).

  | config | cleared | pushes reached | median sim time / scene | repos / push | static near pin | near-pin behind / beside / front |
  |---|---|---|---|---|---|---|
  | PDGls (this repeat) | 8/11 | 48/66 (73 %) | 312 s | 6.2 | 57 % | 12 / 24 / 64 % |
  | PDGls (hab1 repeat) | 8/11 | 60/68 (88 %) | 188 s | - | 40 % | 16 / 29 / 55 % |
  | **PDGlsRC** | **9/11** | **54/57 (95 %)** | **90 s** | **4.0** | **41 %** | **26 / 27 / 47 %** |

  Paired by scene vs this repeat: reached share +14 points, better 7 / worse 1 / equal 3, time -267 s median. Beats both
  PDGls repeats (run-to-run noise between them: 73 vs 88 %, 312 vs 188 s).
- Why: out of contact the honest model has no gradient, so candidates at sample_clearance all planned 0 pin motion
  (flat costs); scored with the tip on the face, "behind" shows its push benefit -> tip behind twice as often.
- src-f1's CMA (pol3_honest_rc) restarted with it fixed on; morning Isaac A/B PDGlsPOLm / PDGlsPOLb vs PDGlsRC.
  push_env calibration pass 3 failed (env pin slides off the tip; static 34-43 % vs robot 16 %) -> CMA = proposals only,
  gated on Isaac.
- Robot candidate: add `--set cp.repos_eval_contact=0.001` to the honest stack (with the position-control LLC test).


### 2026-11-24 ~20:30 honest calibration pass 3 FAILED -> honest CMA started as an exploratory proposal generator (Isaac-gated) (src-f1)
- Pass 3 (~/ci_mpc_runs/rl/honest_replay_calib_pass3.json; plant tip-pin friction mu_ee_plant 0.2 / 0.42 / 0.7 x robot / ideal
  tip, measured timing, e 1): static near pin 0.34-0.43 env vs 0.16 robot in ALL configs; friction raises robot-tip success
  0.42 -> 0.65 and ideal-tip behind 0.26 -> 0.35 (robot 0.39) but not the static share; held-out (4 pushes) fails. Per push the
  env pin pushed at its end slides / turns sideways off the tip and the tip passes, the robot pin translates -> env contact
  dynamics, not friction / tracking. => push_env does NOT reproduce the robot's placement statistics.
- Not adopting anything from push_env without Isaac. CMA as proposal generator: cma_policy --stack honest
  (~/ci_mpc_runs/rl/pol2_honest, 30 gens x 12, 16 scenes, 12 workers, ~10-15 min / gen): 19 weights (policy_c / policy_r
  switching + policy_s candidate selection), ideal tip, robot tracker, plan 0.07 s / latency 0.045 s, plant tip-pin friction
  randomised U(0.2, 0.7) per episode (uncalibrated). Next: Isaac A/B of final mean / best gen vs PDGls (hab1 0-10, 2 passes),
  asked ci-mpc-45 for slots; restart with repos_eval_contact fixed on if rc1 shows a gain.
- Open env question for later: why the env pin turns off the tip in end-on pushes (pin support model: shank support=False
  pivots on the head; tracker yaw noise near the tip; LCS quasi-dynamic plant) - a single-push replay of 1809/4 is the test case.

### 2026-11-24 ~20:10 honest calibration pass 2 (measured timing) still fails; pin TRACK moves before contact (src-f1)
- Pass 2 (each run's measured period 0.07 s + median solve 40-47 ms): repos per push now in band (env 1.7-2.3 vs robot 2.6),
  but static near pin 0.35-0.39 vs 0.16, near-pin behind 0.25 vs 0.39, landings behind 0.6-0.9 vs 0.51 fail; the robot tip
  model drops env success to 0.42-0.46 (robot 0.77; ideal tip 0.85). Per-push (1809/4): pushed at its end, the env pin slides
  sideways off the tip (6 mm along in 0.8 s), the robot pin translates with it (34 mm). Plant tip-pin friction 0.2 -> 0.7 does
  not change that episode much; pass 3 grids mu_ee_plant 0.2 / 0.42 / 0.7 x tip off / on (push_env rand key, default 0.2).
- Robot static share is not a tracker-noise artefact (median-filtered track: 0.16 -> 0.18).
- PERCEPTION (corrected the same evening): the wrist-camera pin track is shifted ALONG the arm motion by v x Delta with
  Delta = +14 ms [95 % +8, +19] (untouched prefixes of all pushes, reference = pin at push start, n 124; per run +16..+30 ms in
  5/7). Small at the median 30 mm/s (0.4 mm), 1.5-3 mm in the 50-100 mm/s push-onset acceleration (1809/4: 2.4 mm at
  ~100 mm/s). A first claim 'the track moves ~20 mm before contact' (onset at +39 mm along the axis) was an artefact of my
  onset detector (4 mm threshold extrapolated back), retracted. While pushing, the perceived pose is right: tip at +20.8 mm
  (p10-p90 17-24) vs the head-end geometry 19.1. Likely cause (ci-mpc-45): Gemini 'system time' stamps (host receive, not
  exposure) with FK at the stamp. Fix: device timestamps or q_at(stamp - Delta); parked-pin sweep in the next robot session.

### 2026-11-24 ~19:35 honest replay calibration pass 1 FAILED (wrong replay timing); CMA honest stack + learned candidate selection prepared (src-f1)
- User direction (via ci-mpc-45): position control is the robot plan -> RL / sims assume the tip tracks its set-point.
  So the impedance tip model is used only to explain robot data inside the calibration; the CMA runs with an ideal tip.
- honest_replay_calib pass 1 (push_env default timing: plan 0.2 s, latency 0.17 s): all 4 configs fail; env/robot repos per
  push 0.6 / 2.6, static 0.38 / 0.16, landings behind 1.00 / 0.51; the tip model barely changes it (static 0.34). Held-out
  (best cfg) fails too. Mechanism: the progress rule waits 64 plans = 12.8 s in the env vs 4.5 s on the robot (runner
  --period 0.07 s; honest solve median 40-47 ms, measured from log.jsonl). Pass 2 replays each run with its measured period
  + latency ($JOB/tmp/hcalib.out; pass 1 kept in hcalib_pass1_defaulttiming.out).
- controller.py: opt-in cp.policy_s (learned candidate SELECTION: cost x exp(-w . [side cos, gap / 10 mm, travel / 10 cm]);
  () = off, zeros = identical). cma_policy.py --stack honest: honest planner + robot hand settings (1757 / 1809 / 1905),
  ffa off, ideal tip (f_s 0.6 N, no offset), robot tracker model, tool spread 0.73 mm, plan 0.07 s / latency 0.045 s,
  19 weights (policy_c 10 + policy_r 6 + policy_s 3), --set for fixed extras (repos_eval_contact once rc1 decides),
  --recal-honest for e; train = all logged push starts + 1757 + 1809, held 1749 + 1754 + 1905. Checked: hand rules vs
  policy at init identical on 2 pushes. CMA starts only after the calibration passes.

### 2026-11-24 ~19:55 robot tip model in push_env; approach fix committed (no regression, but the env does not reproduce the bug) (src-f1)
- Tip fit ($JOB/tmp/tipfit.py, free-space windows, fit 1757 + 1809, held 1754 + 1840 + 1852): the set-point - tip lag is
  mostly a CONSTANT OFFSET: still set-point -> mean (sp - ee) +2.0..+2.7 mm in base x in every run (11-23 too), y -1.3..+2.0
  run-dependent, f_ext x -1.5..-2.1 N meanwhile (no integral outside hold, no friction comp). Bias removed -> Coulomb dead
  zone d = 1.0 mm (2.5 N at K 2500); moving set-point: lag along its velocity (cos 0.80). (The '3 mm dead zone' sent first was
  bias + friction lumped.)
- push_env opt-in rand keys: tip_bias (impedance equilibrium offset, the planner sees the measured tip) + f_s. With
  tip_bias (2.3, -0.5) mm + f_s 2.5 N on 1809 starts (honest stack): still lag 2.39 mm, mean (+2.35, -0.33) = robot; moving
  lag 2.39 vs robot 3.3 (slow-motion stick-slip under-modelled: the robot tip crawled ~1 mm/s at 6.6 mm/s commanded).
- approach_check.py (ROBOT_TIP=1 HONEST=1, 87 runs each): lean start clean 54 / wrong side 13 / no contact 15 / launch 8 /
  landing 10 %, success 68 %, t 1.1 s; designed FIXED 59 / 6 / 23 / 6 / 7 %, 67 %, 2.8 s; designed OLD (predicted-tip contact,
  monkeypatch APPROACH_OLD=1) 59 / 5 / 20 / 9 / 8 %, 66 %, 2.3 s. Fix = no regression, but old ~ fixed: the env still does not
  reproduce pinpush_1840 (needs the slow-motion stick-slip). Committed on that basis; with the planned joint-position LLC
  (ci-mpc-45) predicted ~ measured and the fix matters less.
- New: scripts/rl/honest_replay_calib.py (honest-stack replay: planner from each run's pp./c3. sets, which robot_replay_calib
  dropped; static / side / landing-side metrics by one function on robot and env; acceptance fixed in its docstring;
  grid tip off/on x e 0/1; fit 1757 + 1809 (13 pushes), held 1754 + 1905 (4 pushes only)). CMA held until the LLC choice.

### 2026-11-24 ~19:40 step back on the honest-stack robot pushes (1754 / 1757 / 1809, 13 pushes, 235 s): where the time goes (src-f1)
- Scripts: $JOB/tmp/stepback.py + stepback2.py (state per sample: repos | C3 tip > 6 mm | C3 near + behind (cos >= 0.3) |
  C3 near + front/side | hold; pin progress toward the declutter target per state).
- Pushing works, being behind does not: behind 11 % of the time -> 217 mm (8.5 mm/s; old phantom stack 2.1 mm/s);
  front/side 53 % -> -16 mm; C3 with the tip > 6 mm away 18 % -> 28 mm; repos 18 % -> 2 mm. 58 progress repositions.
- Why the tip is not behind: (1) repos LANDS on the wrong side: 74 % of landings front/side (old stack 24 %: the phantom
  forces happened to rank the back of the pin best; the honest cost is flat out of contact). Landings at median 7.3 mm gap,
  38 % within 6 mm -> C3 must close the gap without a gradient (entries into front/side: 42 from 'C3 far', 8 from repos).
  (2) pushing from behind is short: episodes median 0.7 s, 13/17 end with the tip slipping to the side (point contact on a
  cylinder). In front/side the C3 set-point does lead toward the back (+1.45 mm, 66 %) but too slowly for the 4.4 s progress window.
- Smoothness: set-point step in C3 near the pin median 0.19 mm / 54 ms, 2.9 % > 3 mm; 56 % of those coincide with a pin
  TRACK jump (> 2 mm or > 8 deg; base rate 8 %) -> the jerk comes mostly from tracker jumps fed straight into the plan.
  Set-point - tip lag in C3 median 2.0 mm (p90 3.6). C3's set-point sits at the outline (median gap +0.4 mm, inside 34 %).
- Worst push = high-level: 1809/5 (105 s = 45 % of all time): re-picked a pin touching a neighbour, neighbour stop again.
- Next levers (proposed): designed approach with the measured-tip fix (picks the face geometrically; covers (1) for repos,
  not the C3 drift); evaluate repos candidates FROM CONTACT (contact seed, ci-mpc-45) so the ranking sees across the gap;
  a tracker->planner state filter (gating, yaw symmetry, quasi-static motion model); learned push-value / early-failure
  classifier from the labelled robot + Isaac episodes instead of the fixed 4.4 s progress window.

### 2026-11-24 ~19:10 pinpush_1840 root cause: the designed approach tested 'contact' on the PREDICTED tip (src-f1)
- controller.step() replaces x by predict_x0(x, t) (last command at t + fst, clamped to measured +- 2 dt^2 with
  dt = min(0.1, fst ~40 ms) -> ~3 mm per axis; corrected by ci-mpc-45, not 20 mm) before _approach_step. The approach command is anchored at that predicted tip -> its set-point integrates ahead at
  6.6 mm/s whatever the real tip does; on the robot the tip lagged (push 2, 32.0 s: measured gap 4.68 -> 4.38 mm in 0.35 s,
  ~1 mm/s). The gap test (<= approach_gap 1.46 mm) fired on the prediction: logged ee_gap (measured x, same geometry) at the
  'contact' handover 3.4-4.4 mm in 20/20; travel limit (15.9 mm) impossible in 0.35 s. So the "2 mm short" in the entry
  below is not tracker / tool error, and approach_gap < 0 is not needed.
- approach_taxonomy on pinpush_1840: 31 approaches, clean 55 %, hover 26 % (the stall), wrong side 10 %, launch 6 %, landing 0.
- Fix (controller.py, approach_designed path only): standoff arrival, gap and travel use the MEASURED state (x_meas); the
  command keeps its predicted anchor, so with the lag the set-point is a few mm inside the face at handover (presses).
  Sim / fake never showed it: there the tip tracks its set-point. NOT yet tested: push_env regression queued after the
  robot session, then a fake-robot run (ci-mpc-45) before any robot use.
- Problem 1 side (ci-mpc-45, robot logs 1757 / 1809 / 1840): C3 start tip vs measured median 1.6 / 2.4 / 2.4 mm (= the
  set-point lag); near the pin it points TOWARD the pin (median +1.1 / +1.8 mm) -> C3's contact state optimistic by ~2 mm
  when behind, the mirror of the approach bug. ci-mpc-45 checks a measured-anchored x0 in push_env / Isaac.

### 2026-11-24 ~19:30 tip offset found; LLC switch to Franka position control (user); night plan
- Robot pinpush_1905 (honest, held-out for push_env): 3 pushes logged + 1 skipped, 1 graspable / 2 neighbour; push 5 aborted
  before contact (wrist track 16 mm from the chosen pin: safety check). Static near pin 30 %; tip side mostly beside (81 %).
- Tip model (src-f1, free-space windows of the honest runs): the measured tip sits a CONSTANT ~2.3 mm short of the set-point,
  mostly +x (every run since 11-23, sd 0.25-0.6 mm), + ~1 mm friction dead band (fit RMS 1.02 mm, held 0.98; tip = set-point
  3.2 mm). Real controller: friction_compensation none (since 11-16); runner integral only in 'hold'; the controller integral
  is capped at 2.5 N (= 1 mm at K 2500). Isaac reproduces the side split (PDGls hab1: behind/beside/front 16/29/55 %, static
  40 %) but has fewer flat repos cost sets (16 vs 57 %).
- Code (opt-in, defaults unchanged):
  - cp.repos_eval_contact (controller.py, uncommitted, shared with src-f1's approach fix): repos candidates within 30 mm scored
    with the tip moved onto the face (1 mm in). Isaac A/B rc1 = PDGls vs PDGlsRC, hab1 scenes 0-10.
  - push_c3plus_real --sp-bias-comp (free-space offset estimate added to commands) + fake_push_robot --tip-bias /
    --tip-deadband; fake check stopped (machine load starved the fake robot: 'no /joint_states'). Fallback only.
  - cartesian_impedance_controller llc_mode: joint_position (user: swap the LLC for Franka's position controller):
    set-point -> DLS IK at the target joints (+ posture nullspace) -> jerk-limited joint filter -> real: joint POSITION
    interfaces; Isaac: Franka joint impedance emulated in effort mode (Kj libfranka default, Dj ~critical). Compiled in a
    scratch build; installed after rc1. Isaac config isaac_sim_controllers_spacer3_posture20_jointpos.yaml, batch configs
    PDGlsJP / PDGlsRCJP. Isaac can only show the mode works (emulation tracks by construction), not real precision.
  - scripts/real/honest_run_stats.py (committed): per-push robot metrics = push_env targets.
- Night (user: sims assume the tip tracks its set-point; Isaac impedance already settles to 0.06-0.38 mm and still shows
  40 % static / 84 % front-beside -> placement is a planning problem): rc1 (repos fix) -> jp_queue.sh = install + 3-scene
  PDGlsJP smoke test (code check only; the Isaac LLC A/B is dropped). src-f1: push_env plant calibration, then CMA on the
  honest stack with the ideal tip (switching rule + repos-spot features), not held.
- Next robot session: joint_position free-space test (hold, slow lines, tip error, discontinuity reflexes) before pushes.

### 2026-11-24 ~19:00 robot baseline pinpush_1852 (Push Anything C3+ + ForceAdapt, same settings otherwise; user stopped it)
- 5 pushes: 2 graspable / 2 neighbour / 1 stopped (push 5: 120 s, pin moved 4 mm, 88 s static next to the pin).
- vs honest (1754/1757/1809, 14 pushes; different clutter layouts, small n):
  honest: 11/14 graspable, median 8.0 s/push, static near pin 32 % of push time, 2.5 repos/push, peak |f_xy| median 3.9 N.
  baseline: 2/5 graspable, median 30.3 s/push, static near pin 58 %, 3.8 repos/push, peak |f_xy| 4.4 N.
- phantom_log_sweep 1852 (1746 C3 plans): phantom 83 % (honest runs 1 %), planned pin median 3.6 mm / 0.9 s vs actual 0.02;
  in contact (gap -1..1 mm) 93 % phantom; near + behind 62 % phantom; pin > tip in 97 % of the phantom plans near + behind.
  The propulsion artefact reproduces on the robot with ForceAdapt on: it stalls even behind and in contact.
- Designed-approach failure in 1840 (src-f1): bug, gap/arrival tested on the PREDICTED tip (lead capped ~3 mm) -> handover
  at a measured gap of 3.4-4.4 mm (20/20). Fix on the measured tip pending (push_env + fake run before the robot).
  Counterpart in C3: x0 from predict_x0 is 1.6-2.4 mm (median) closer to the pin than measured (1757/1809).

### 2026-11-24 ~18:50 robot pinpush_1840: honest + designed approach WORSE (user stopped): approach hands over ~2 mm short of contact
- pushes: 6.6 s (clean) / 104 s (20 approach -> contact -> progress cycles) / 79.5 s / 3.7 s / 80 s (stopped, 10-11 cycles).
- push 2, 20 C3 phases after 'contact': tip BEHIND the pin in 19/20 (cos +0.97) but tracked gap +2.2 mm median: 'contact'
  is declared at tracked gap < approach_gap 1.46 mm, the real tip stops ~2 mm short; the honest C3 out of contact plans
  0.0 mm (no gradient across the gap) -> progress repos after 4.4 s -> approach again. The one phase starting in contact (gap
  -3 mm) pushed +27.8 mm. Not the switching heuristics: two blind spots (approach stops on an estimated gap, C3 cannot see
  across a real gap) handing the problem back and forth.
- Fixes: approach endpoint ~2 mm inside the tracked face (approach_gap < 0) or handover on measured contact (sent to src-f1);
  C3 contact seed (lam_ee active in the initial delta when behind and within a few mm) - planner change, push_env / Isaac
  first. Robot back to the honest stack without the approach (1757 / 1809 settings).
- Start-up issues today: stale wrist camera drivers from a force-killed launch held the Geminis ('Color has already been
  started' in ~/.ros/Log/camera_*/OrbbecSDK_*.log) -> USB replug fixed it; one communication_constraints_violation at the
  first controller activation (18:38:16, load ~2.5), not repeated.

### 2026-11-24 ~18:30 FIRST ROBOT RUNS of the honest stack (pinpush_1754 / 1757 / 1809, clutter, ForceAdapt off): propulsion artefact gone; remaining stall = tip on the wrong side
- Settings: docs/robot_honest_test.md (tool_1746, --table-tilt-max 1.5: the ZED table tilt is 1.03 deg vs the 1.0 default).
  1754 stopped after push 1 on that tilt check (push 1: graspable 7.9 s); 1757: 8 pushes, 6 graspable / 2 neighbour stops, no
  aborts; 1809: 6 pushes, 4 graspable / 2 neighbour stops. Solve 38 ms median (robot stack 120-200 ms).
- phantom_log_sweep (3 runs, 2522 C3 plans): phantom 1 % (old 40 runs: 74 %); near + behind: planned 3.3 vs real 3.9 mm per
  0.9 s (old 4.3 vs 0.7); tip >= 15 mm away: planned pin 0.0 (old 11.3). The plan is now honest on the robot.
- Remaining stall: near the pin the tip is IN FRONT 70 % / beside 17 % / behind 7 % of the plans; there the honest plan predicts
  0 mm and the progress rule repositions after 4.4 s. Repos candidates out of contact get ~equal costs (no gradient across the
  gap: 1757 push 1 t 22 s, all 6 candidates 8281; t 4.5 s the only behind candidate was the most expensive), so the sampler
  often picks the wrong side again. 1809 push 5: 105 s, 39 progress repositions, tip in front in 16/17 C3 phases.
  When behind: push 2 of 1757 +59 mm in 1.3 s.
- High-level plan issues (1809): pin 6 got a 7 cm target while touching a neighbour (push 2: neighbour guard at 0.8 s, start
  gap 0.0) and was re-picked (push 5, 105 s, neighbour stop again): no memory (DECLUTTER_AVOID opt-in), no execution-risk model.
- Designed approach (src-f1, robot derivation: standoff 4.39 mm, gap 1.46 mm, 6.6 mm/s) on the honest stack, fake robot
  (honest_fake_check.py --configs honest_app, ~/ci_mpc_runs/honest_app_fake): 6/8 reached, 0 aborts, tip min 7.9 mm, approaches
  end with 'contact'; times 0.9 / 49.8 / 2.6 / 78.5 s (yaw 0) vs 1.1 / 25.5 / 1.5 / 14.1 without; yaw-60 +x / +y time out in both.
  First approach comes from behind and pushes (0 deg +y: +33 mm in 6 s); the later approach -> contact -> progress cycles are
  near-goal fine positioning (5 mm goal). Declutter pushes stop at graspable -> one robot clutter run with it.
- Pin detection miss (1809 scan 1): a 9th pin end-to-end with pin 7 at (0.344, 0.066), visible in the ZED image, outside the ZED
  cluster bbox (x >= 0.370) -> not in the wrist views' fits; the wrist coverage check reported 7/8 views with >= 0.5 pin of
  unexplained pixels (max 1.09) but the scan was accepted. Fix proposals: coverage warning -> rescan with a widened box; widen
  the ZED cluster box by ~1 pin length.

### 2026-11-24 ~17:25 ZED + wrist re-calibration for the robot session: ZED moved 13 cm / 4.4 deg, wrist cameras had shifted ~0.7 deg
- zedcal (checker) zedcal_1647 / 1652: the ZED had turned 4.4 deg / moved (133, 19, -3) mm vs zedcal_1549 (a table point at
  (0.45, 0) ~16 cm off). But wrist camera_1 vs camera_2 disagreed 4.2 / 3.4 mm (11-23: 0.9-1.1) -> ZED hold-out 2.7 / 2.6 mm.
  Not the software (the 11-23 runs re-solved with today's code: 0.9-1.1 mm) and not the board (the cam1-cam2 offset is the
  same vector in the BASE frame, (+4, -1.7) mm, at both board yaws; in the board frame it turns with the board) -> wrist chain.
- Refit (as 11-18): 3 rigid-ChArUco placements zedcal_1706 / 1711 / 1716 (CALIB_BOARD=charuco, last with ZEDCAL_REFIT=1):
  held-out cam-vs-cam 0.50 / 0.64 / 0.44 mm (before 2.2-4.7), scatter 0.6-1.2 mm; saved to wrist_gemini_handeye.yaml (cameras
  moved 1.4 / 1.8 mm, 0.8 / 0.6 deg; joint offsets changed <= 0.7 mrad). Backup wrist_gemini_handeye.pre_refit_20261124.yaml.
- ZED pose re-solved on the checker runs 1647 + 1652 with the refit: cam-vs-cam 0.37 / 0.63 mm, reprojection 0.222 px,
  hold-out in-plane bias 0.54 / 0.42 mm -> installed in push_cams_real.yaml (backup push_cams_real.pre_zedcal_20261124.yaml).
- Bug (harmless): kin_calib.py zed_only crashes in the hold-out (runs[k]["zed"] None) when runs without ZED frames (ChArUco)
  are mixed in; the refit is saved before it.
- Wrist camera stalls: 1-2 per run, all recovered by re-subscribing (4-9 s).

### 2026-11-24 ~16:45 Isaac PAUSED for the robot session (user); honest fake-robot dry run 6/8
- Stopped by exact PID / process group: hab2 (24/55 runs done; c3plus_batch skips finished runs), s8g and pa_ab queues,
  the fake dry run. Resume after the robot session (machine idle, no franka.launch):
  `cd ~/ci_mpc_runs/isaac_c3plus && setsid nohup ./hab_queue.sh > hab_queue2.out 2>&1 &` (hab_go exists, so it starts
  at once; hab1 is complete and skipped), then `setsid nohup ./s8g_queue.sh ...` (edit its `kill -0 2061470` wait to the new
  queue PID) and `./pa_ab_queue.sh`.
- Honest dry run (scripts/real/honest_fake_check.py, real runner vs fake_push_robot --pin, kinematic pin, 3 cm goals): 6/8
  reached, no aborts, tip min height 7.9 mm (floor 6), solve 170-230 ms with Isaac still loaded. The 2 timeouts are both pin
  yaw 60 deg: the tip ends at the pin's goal-side end, 11-12 progress repositions, pin rotated 33-46 deg, position error stuck
  at 15-23 mm. The baseline set did not run (stopped), so it is open whether this is worse than the current stack.
- Robot test commands / protocol: docs/robot_honest_test.md.

### 2026-11-24 ~15:40 Isaac hab1 (repeat 1 of 2): honest C3+ without ForceAdapt >= PDGffa, faster, fewer repositionings; s8 = Isaac runner bug
- ~/ci_mpc_runs/isaac_c3plus/hab1, scenes 0-10, parallel 3, 44/44 runs:
  | config | scenes cleared | pushes reached | median sim time / scene | repos / push |
  | PDGffa (baseline) | 6/11 | 56/64 (88 %) | 307 s | 5.2 |
  | PDGls (honest, no ForceAdapt) | 8/11 | 60/68 (88 %) | 188 s | 3.5 |
  | PDGlsffa | 8/11 | 51/65 (78 %) | 243 s | 4.7 |
  | PDGc8L (line executor) | 10/11 | 47/52 (90 %) | 49 s | 2.0 |
  Without s8: PDGls 59/60 pushes (98 %) vs PDGffa 55/63 (87 %). Solve 93 vs 217 ms wall.
- s8 (honest configs only) = ISAAC RUNNER BUG, not the planner: joint 7 sits at its limit (-3.05) in s8 for every config; the
  honest stack repositions to another pin face, push_c3plus re-yaws the hand to that face (face_yaw picks between the two
  equivalent yaws by closeness to the START yaw, ignoring q7); the needed wrist turn would put q7 at -3.44 / -4.25, so the
  impedance controller swings the whole arm (q1 1.3 -> 2.90 limit, or -> 0.0 with the tip at x 0.81) and it stays parked:
  589 / 654 s of repositioning > 60 mm from the pin, 7 pushes time out. The other face yaw needed q7 -0.30 / -1.11. In 155
  earlier Isaac runs (hab1, night1/2, qd2, exec1, app1) q1 hit its limit only in these two. The robot runner does not have
  it (tool tip: hand yaw chosen once by hand_yaw.py cost with a joint-limit barrier; no face re-yaw on repos).
- Fix (opt-in, default off so hab2 stays consistent): push_c3plus --yaw-q7-guard 0.15: keep only face yaws whose predicted
  q7 (= q7 - wrap(yaw change), sign from the s8 log) stays 0.15 rad inside +-3.05, else keep the current yaw. Offline on the
  two s8 switches: picks the reachable yaw (q7 -0.30 / -1.11). c3plus_batch "G" configs (PDGffaG, PDGlsG, PDGlsffaG,
  PDGc8LG, PDGapplsG). Queued: ~/ci_mpc_runs/isaac_c3plus/s8g_queue.sh reruns s8 with PDGffaG / PDGlsG / PDGlsffaG /
  PDGapplsG after hab2. If it holds: make the guard default for pin configs in the next batches.

### 2026-11-24 ~11:00 problem 1: propulsion artefact PROVEN from the C3+ ADMM; honest C3+ wins closed loop in push_env without ForceAdapt
- Proof + checks: docs/research/propulsion_artifact_proof.md (scripts/sim/multi_pin/propulsion_proof.py on 51 replayed
  robot states; figure docs/figures/propulsion_influence.png).
  - Mechanism: the QP has no lam >= 0, the projection keeps eta only if eta > sqrt(U_lam/U_eta) lam = 31.6 lam, and the
    QP enforces eta = 0 only through G.
  - Both table-friction edges of a support point stay in the lam branch (100 % of sliding knots). The edge that must
    release needs a slip > 0.7 m/s (release ratio 0.004), so friction acts as a soft penalty: 0.009 mu N against the
    slip. The plan's inputs move the pin 0.000 mm in exact physics.
  - ADMM 3 / 8 / 16 / 32: planned pin 23 / 5.5 / 0.09 / 0.00 mm. More rounds converge to "stick", never to a push.
  - LCS scale s = ||A|| / ||D|| is set by the pin's rotational inertia (s ∝ m: 9.7e-4 vs 0.043 at 1 kg), so the slip
    penalty is ~1950x stiffer for the pin; a 1 kg model glides the object further offline.
  - RETRACTED (user, 11-24): "Push Anything works by accident of scale (long pusher path)". Closed loop contradicts it:
    planner 1 kg in push_env 45 vs 43 % success (timeouts 35 -> 50 %), Isaac PDGM1 0/8. Why PA works: open.
  - Executor: set-point = plan X (controller.py `_command`), so the plan's force never becomes press depth. The stall is
    a closed-loop fixed point.
- Log sweep (scripts/real/phantom_log_sweep.py, 17 778 C3 plans, 152 pushes, 40 runs):
  - 74 % phantom (plan > 2 mm, pin < 1 mm); median planned 4.9 vs actual 0.11 mm.
  - Plans with the tip >= 15 mm from the pin predict 11 mm.
  - Near + behind the pin: 35 % in the first 5 s of a push -> 57 % after 30 s.
  - 93 % of near + behind phantom plans: planned pin > planned pusher travel.
  - Time near the pin in phantom stalls: 66 % (successful pushes) / 83 % (failed).
- Closed loop, push_env (scripts/rl/honest_check.py): 41 logged robot push starts (7 runs) x 2 seeds, robot settings;
  S = robot stack, SL = pp.quasi_dynamic + ground_model limit_surface + ls_v_nom 0.1 + c3.x_from_rollout, ADMM 8:
  | variant | success | t succ med | stall near pin | timeouts | neighbour | landing |
  | S, ffa off | 33 % | 4.1 s | 53 % | 39 % | 17 % | 11 % |
  | S, ffa on | 46 % | 7.2 s | 35 % | 24 % | 21 % | 9 % |
  | SL, ffa off | 62 % | 2.7 s | 44 % | 12 % | 18 % | 7 % |
  | SL, ffa on | 65 % | 2.9 s | 42 % | 13 % | 18 % | 4 % |
  Paired differences (bootstrap 95 %):
  - SL off - S off: +29 points [+17, +40]
  - SL off - S on: +16 [+5, +27]
  - S on - S off: +13 [+6, +21]
  - SL on - SL off: +2 [-1, +7]
  - => Prediction P1 met: the robot stack needs the force integrator; the honest stack does not, and beats robot +
    ForceAdapt. CAVEAT: push_env is pessimistic vs the robot for C3+ (calibration FAIL); variant vs variant only.
- Next: Isaac A/B (handoff step 3) with c3plus_batch PDGls / PDGlsffa (added) vs PDGffa vs PDGc8L, 2 seeds, machine
  alone. No robot command before the user has seen it.
- 11:35 QUEUED (user: no robot today): ~/ci_mpc_runs/isaac_c3plus/hab_queue.sh (setsid, log hab_queue.out) waits for the
  other session's app1 batch (PDGffa vs PDGapp, c3plus_batch pid 2040133, ETA ~14:00), then runs hab1 and hab2 =
  PDGffa PDGls PDGlsffa PDGc8L x scenes 0-10, parallel 3, ~5.3 h each (ETA ~01:00). Resumable (finished runs skipped).
  Analyse with c3plus_analyze.py per repeat; report scenes cleared, pushes reached, repos / push, sim time.

### 2026-11-23 ~18:35 robot pinpush_1826 stopped by the user: repos_target_check thrashes on pin-track jitter (src-40132)
- Push 1 (pin 1, 5 cm): 56 s, 433 solves (397 repos), reasons 23x 'target invalid', 3x 'infeasible side', 3x 'at
  target'; pin 1.1 mm toward the goal. Tracked pin std 1.8 mm (tip low, near) / 2.8 mm (tip within 3 cm and above 2 cm,
  repos hover), 40 steps > 3 mm while the pin's net motion was 1.2 mm. cp.repos_target_check (45e262a, default on)
  re-validates the repos target against that jittering pose every cycle -> drops it, picks another sample, never lands.
  Sent to src-f1 (debounce: N consecutive failures or > track noise; meanwhile --set cp.repos_target_check=False).

### 2026-11-23 ~20:10 push order outside-in (DECLUTTER_SELECT) + Push Anything recipe in push_env (src-40132)
- pin_plan.py DECLUTTER_SELECT=centroid|hybrid (default score; overrides DECLUTTER_LOOKAHEAD, keeps the greedy plan in
  the best planner). User (via src-f1, pinpush_1749): pushes went inside -> out, wants outside -> in. Planner-only
  comparison on 5 real scans (pushes / blocked at the end):
  | scan | score | lookahead | centroid (outside-in) | hybrid |
  | 1749 s1 | 5 / 5 | 5 / 5 | 2 / 7 | 2 / 7 |
  | 1742 s2 | 6 / 0 | 5 / 0 | 9 / 0 | 5 / 0 |
  | 1658 s1 | 6 / 0 | 6 / 0 | 7 / 0 | 6 / 0 |
  | 1630 s1 | 7 / 0 | 7 / 0 | 8 / 0 | 7 / 0 |
  | 1612 s1 | 8 / 0 | 8 / 0 | 6 / 4 | 8 / 0 |
  Strict outside-in needs 1-3 more pushes or dead-ends (1612: 4 blocked, 1749: 7) by the planner's own model; hybrid
  ~ score. The model has no execution difficulty (inner pins fail more on the robot: 1749 push 4, 1630, 1742 push 1),
  so this does not settle what is better on the robot -> push-risk fit from the robot logs proposed.
- push_env MASS_AB_SET=ffplan (240 episodes, 4029 s, frozen during robot runs): current + ff-adapt 45 % success, nb
  stops 20 %, timeouts 35 % | 22.6 g + planned-force ff 5 N 43 / 20 / 37 % | 1 kg + planned-force ff 3 N and 5 N
  47 / 3 / 50 % (identical: the 1 kg plan's force is tiny). Push Anything's recipe = 1 kg without ff in this env (no
  success gain, more timeouts, near-pin static 0 %).

### 2026-11-23 ~18:35 criterion 4 push_env A/B started and STOPPED by the user before any result (ci-mpc-e2)
- push_env.py episode(): opt-in planner keys ground_model / ls_v_nom / x_rollout / multi K (agreed with src-40132,
  src-f1 informed; absent keys = unchanged). scripts/rl/exec_env_multi.py: pinpush_1658 starts x 4 seeds, executor
  stack, planner S (robot) vs SL (limit surface + rollout) vs ML (+ multi 1); guard ~/ci_mpc_runs/rl/exec_multi_guarded.sh.
  Smoke (1 episode each, 1658 push 1): all graspable in 2.2-2.8 s, solve 307 / 112 / 273 ms. Batch stopped by the
  user at 18:33 (~7 min in, no results). Rerun: ~/ci_mpc_runs/rl/exec_multi_guarded.sh (not during Isaac night1).
- src-f1 wired c3.x_from_rollout / relin into controller.py (71d8c12); runner config: --set pp.quasi_dynamic=True
  --set pp.ground_model=limit_surface --set pp.ls_v_nom=0.1 --set c3.x_from_rollout=True --admm 8 (+ --multi 1).

### 2026-11-23 ~21:00 limit-surface C3+ with rollout states: criteria 2-3 met except the ADMM-violation item; criterion 4 needs src-f1 / src-40132 (ci-mpc-e2)
- Stack (all opt-in): pp.quasi_dynamic + pp.ground_model="limit_surface" (+ ls_v_nom 0.1) and C3Options.x_from_rollout
  with C3Plus.relin = LCSFactory.build (plan X = exact re-linearized LCP rollout of C3+'s U). 20 logged pinpush_1724
  states: true pin progress median 3.8-4.8 mm (Coulomb 6.2-6.8) vs 0.0 mm in ALL 20 for the robot stack; untouched
  neighbour planned 0.00 mm; plan vs Coulomb within 3 mm in 16/20 (misses: plans that shove the 11 mm neighbour at
  ~10 cm/s, 12-31 mm); 0 QP failures; solve 60 ms median (robot stack 120 ms here). ADMM violation still 9-48.
- Next = criterion 4 (closed loop): controller integration of the flags (src-f1 agreed to an opt-in x_from_rollout;
  _pin_motion_path reads X, _rollout_cost X_full / U_full), push_env multi path (src-40132), Isaac A/B, robot. User decides.

### 2026-11-23 ~17:50 two planner-side fixes (src-40132; split agreed with src-f1): look-ahead push order, contact verify
- DECLUTTER_LOOKAHEAD=1 (pin_plan.py plan_lookahead, default off): each pin's best single push is a candidate first step,
  the rest is completed greedily, the lowest declutter.sequence_cost wins (DECLUTTER_LOOKAHEAD_K candidates, default 5).
  1658 after push 7 (user: why #9 before the cheap #1?): greedy picked #9 (7 cm, frees 2 pins now: score 423 vs 537);
  look-ahead picks #1 (sequence 413 vs 427, both 4 pushes, all free). Planning 26 s vs 6 s (6 candidates). e2e A/B
  pending (needs an idle machine).
- PIN_VERIFY=1 (declutter_loop.sh, default off): pin_update.py exits 3 instead of 1 when the rescan is only due to a
  contact (with the touching pins at the clean-track sigma the risk would be <= --max-risk), with verify = {pins, xy}.
  tool_session_real.py pinverify: one look pose over xy (tip --look-h 6 cm), 3 colour frames per wrist camera,
  pin_detect_zed.refine warm-started at each pin's track (others masked), median per camera; verified when both cameras
  fit and agree <= 4 mm and the fit is <= 8 mm / 15 deg from the track -> the 2-camera mean pose (sigma 2.2 mm), no
  scan; else the full scan. 1658 push 6 offline: decision -> VERIFY pins [1, 4] (risk 0.27 -> 0.09 if verified); fits
  on the real frames at a raised pose (tip 38 mm): pin 1 2-cam mean 1.1 mm from the scan (track was 3.9 mm off),
  pin 4 0.8 mm; cameras 3.2 / 1.9 mm apart. At push height (tip 10 mm) the tool hides the pins (fits 2-17 mm off).
  Not fake-robot tested (the fake has no wrist cameras); the motion is the same go() as look / pinsee.

### 2026-11-23 ~17:00 Isaac nm1 (nominal 1 kg planner mass) stopped for good by the user; partial result (src-40132)
- 7 finished runs (scenes 0-2): PDGc8d1p64 2/3 scenes done, 4/15 reached | PDGffa 1/2, 9/12 | PDGM1 (1 kg, no ff)
  s0 0/1, 0/8 reached, 11.2 repos/push, pin moved 3.4 | PDGffaM1 s0 0/1, 0/8, 10.8 repos/push. Consistent with the
  push_env check (no gain, more timeouts) -> 1 kg alone dropped. Open (src-f1): 1 kg + planned-force feed-forward (the
  Push Anything recipe), push_env MASS_AB_SET=ffplan running, frozen while the robot runs.

### 2026-11-23 ~16:35 robot pinpush_1630 stopped by the user: one jammed pin pushed 3x in a 10-pin dense pack (src-40132)
- Scan: 10 pins, 0/10 graspable, all clearances 0.0 (much denser than 1612). Plan step 1: pin 6, 7.0 cm.
  | push | pin 6 to goal | toward goal | ff | stop |
  | 1 | 71 mm | +6.2 mm in 33.6 s | 3.0 N (cap) | neighbour < 1 mm |
  | 2 | 50 mm (start gap 1.2 mm) | +2.0 mm in 11.3 s | 3.0 N | neighbour 0.0 mm |
  | 3 | 32 mm (start gap 0.0) | -8.9 mm, 36 mm sideways, yaw +294 deg (track swap?) | 3.0 N | Ctrl-C |
  Tip at push height (7.5 mm), so not the new tool / ZED calibration. pin_update skipped rescans (max sigma 6.9 mm).
- Failure modes (known open items, now on the robot together): the planner re-picks the pin that just failed (no
  memory; DECLUTTER_AVOID=1 exists, opt-in, sim-neutral); a push held at the ff cap with no progress runs ~30 s to the
  timeout; pushes start with the pin already touching a neighbour (guard trips at once, 1549: 5 of 14).

### 2026-11-23 ~16:30 robot pinpush_1612 (fresh ZED + tool_1555, ff-adapt 3 N): 3 pushes ok, then two tooling stops (src-40132)
- 1612: pins #7 / #4 / #5 graspable after 16.1 / 7.4 / 30.4 s (0 -> 3 of 10 graspable), no neighbour stop, no rescan.
  Push 4 REFUSED by the ZED table check: tilt 1.0003 deg > --table-tilt-max 1.0 (z 3.9 mm, rms 1.1 mm fine). The ZED
  table tilt is 0.84-1.0 today and was 0.89-1.23 deg on 11-20 (1549 ran at 1.04): normal, not a stale pose (that is
  6.6 deg). Rerun with --table-tilt-max 1.5 (proposed as default, not changed yet).
- pinpush_1627 scan aborted ("no scan pose sees the whole cluster"): the run dir name (HHMM only) collided with the
  11-17 pinpush_1627; its 69 old zed_*.png stayed, pinsee took the highest-numbered one (an 11-17 frame, ZED elsewhere).
  Today's frame 0 finds the pins at (0.441, -0.004) as 1612 did. Fix: mpc_free_space_session.sh never reuses an
  existing run dir (suffix _2, _3, ...). The 11-17 pinpush_1627 dir now also holds today's partial files.

### 2026-11-23 ~21:00 honest states (x_from_rollout) + criterion 3 on robot states (ci-mpc-e2)
- c3plus.py (opt-in, agreed with src-f1): C3Options.x_from_rollout: X / Lam = exact LCP rollout of the final-QP U,
  X_full / Lam_full = rollout of U_full (keys and shapes kept; ADMM states kept as X_admm / X_full_admm / Lam_admm);
  C3Plus.relin (x -> LCS, e.g. LCSFactory.build) re-linearizes every rollout step (default None = frozen LCS).
- 1345 two-pin case (fl_plan.py ls+ro, frozen rollout, ~1 ms extra): plan vs re-linearized rollout 0.1-2.5 mm, neighbour
  planned / true 0 / 0 at every ADMM count, 0 QP failures, 30 / 46 / 88 / 415 ms at ADMM 3 / 8 / 16 / 32; Coulomb pin
  +25.0 / +22.8 / +15.5 / +10.8 of 30 mm. Criterion 2 met except "viol <= ~2" (9.6 / 3.9 at ADMM 3 / 8: the ADMM's own
  consistency, bypassed by the rollout).
- Criterion 3 (fl_robot.py, 20 C3-mode states of pinpush_1724 = 5 per push, runner settings N 12 / rho 1.73 / declutter
  cost / q_extra default (no neighbour stay cost) / multi 1, one C3+ solve each; TRUE = own model re-linearized,
  COULOMB = fixed_load):
  | config | viol | QP fail | true pin (median) | COULOMB | plan vs COULOMB within 3 mm | untouched nb planned | solve |
  | robot stack (dynamic, cones, ADMM 8) | 17.9 | 0 | 0.0 (0.0 in all 20; plan claims +7.8) | - | - | 7.9 max (phantom) | 120-200 ms |
  | ls + rollout frozen, ADMM 8 | 7.7 | 0 | 4.4 | 6.8 | (frozen vs re-lin up to 33 mm) | - | 44 ms |
  | ls + rollout re-lin, ADMM 3 / 8 | 45 / 7.7 | 0 | 4.4 / 4.4 | 6.3 / 6.8 | 14 / 14 of 20 (median 1.9 / 2.5) | 0.24 / 0.33 mm | 38 / 52 ms |
  | + ls_v_nom 0.1, ADMM 3 / 8 | 48 / 8.9 | 0 | 4.8 / 3.8 | 6.7 / 6.2 | 14 / 16 of 20 (median 1.5 / 1.9) | 0.00 / 0.00 mm | 40 / 60 ms |
  (untouched = true neighbour motion < 0.5 mm: 8 of 20 states.) The frozen rollout is wrong for long motions (push 3:
  +76 planned vs +47 re-linearized) -> relin needed. Remaining misses vs Coulomb (12-31 mm) = states where the plan
  shoves the 11 mm neighbour at ~10 cm/s: the linear LS model is rate dependent (pin "heavier" vs the tip friction at
  speed >> ls_v_nom) and two-body pushes amplify it; v_nom 0.1 fixes the fast single-body pushes of push 3 (+97 vs +98),
  not the shoves. Push 4 states (neighbour 11 mm): plans DO push the neighbour 9-31 mm (real contact in every rollout)
  because the runner gives neighbours no stay cost (q_extra default) - a cost choice, not a phantom.
- Result: the honest-state multi-pin C3+ meets criteria 2-3 except the ADMM-violation item: progress where the robot
  stack has none, no phantom neighbour, 2-3x faster solve. Criterion 4 needs controller.py (src-f1), push_env multi
  (src-40132), Isaac + robot time: not started. ls_v_nom default left 0.03 (0.1 only measured on this dev set).

### 2026-11-24 ~14:40 problem 2 on the honest stack: designed approach helps there -> PDGappls in hab2 (src-f1)
- ci-mpc-45 (problem 1): C3+ plans move the pin by phantom table friction (ADMM keeps both friction edges loaded);
  the sampler then ranks push spots by phantom progress (pinpush_1216 p5: +2 mm planned whether the tip is behind,
  26 mm beside or 39 mm above) -> much of the robot's wrong side / no contact / hover is problem 1, not the approach.
- push_env with Isaac settings (8 pushes, 2 workers): honest stack PDGls 100 % reached, 22 s, repos 2.8 | + designed
  approach (PDGappls, same derived parameters, no ForceAdapt) 100 %, 12 s, repos 2.2. On the phantom stack the
  same module lost (75 vs 100 %): it hands over to a C3+ that does not push -> approach and plan honesty are coupled.
- c3plus_batch PDGappls = PDGls + designed approach; appended to hab_configs.txt for hab2 (~15:30+). Next: rerun the
  approach taxonomy on hab1/hab2 honest-stack logs; robot only after the user has seen hab1/hab2.

### 2026-11-24 ~12:50 problem 2: designed approach NOT in the hab batch - loses in Isaac's settings (src-f1)
- app1 (Isaac PDGffa vs PDGapp) stopped 11:55: PDGapp hovered 90 s per push. Two bugs: (1) standoff validity used
  C3+'s sampler clearance (Isaac sample_clearance 12 mm rejects every derived 3 mm standoff) -> own check
  (_standoff_valid: workspace / reach, outside the pushed pin, standoff_clear to others); (2) with no standoff the
  C3 -> repos rule was blocked forever -> C3+'s own rule applies when the module has no standoff.
- push_env with Isaac's exact settings (8 Isaac ffa pushes, 90 s, plan 0.1 s): PDGffa 100 % reached, 46 s, repos 4.1 |
  PDGapp after fixes 1+2: 62 %, repos 15.1 (366 'cheaper sample' switches -> ~75 approach/contact cycles per push) |
  + 'cheaper sample' exit disabled with the module (C3+'s samples are not where the module goes): 75 %, 48 s, repos 5.0.
- Verdict so far: the module is safe on robot-like plants (landings 5 -> 1 %) but in Isaac's conditions it still
  loses 25 % of pushes vs the baseline; not added to hab1/hab2 (ci-mpc-45's batch: PDGffa PDGls PDGlsffa PDGc8L).
  Open: where the 2 / 8 lost pushes fail (approach <-> C3 handover cycling: 200 approach / 200 contact switches).
  Note: the line executor (designed approach + set-point press) has the same geometry and wins (env 80 % on robot
  starts) -> the loss is in the handover to C3+, not in the standoff geometry.

### 2026-11-24 ~11:15 problem 2: corrected derivation - designed approach is safe in the env, benefit needs Isaac / robot (src-f1)
- approach.py: approach_speed = min(sigma / (plan period + tracker latency), impact bound) -> robot 6.6 mm/s, env 5.8,
  Isaac 6.6 mm/s. approach_check.py launch metric = the pin runs ahead of the tip (> 8 mm in 0.6 s), not fast pushing.
- push_env (87 episodes / variant, measured tool offset 0.73 mm): baseline clean 74 %, wrong side 8 %, no contact 14 %,
  launch 0 %, landing 5 %, success 67 %, 4.8 s | designed: 71 %, 9 %, 18 %, 0 %, landing 1 %, success 67 %, 6.8 s.
  -> safe (landings 5 -> 1 %, no launches, success equal), slower; the env cannot show the main target (its wrong-side
  rate is 8 % vs the robot's 28 %).
- c3plus_batch PDGapp = PDGffa + start_repos + approach_designed + repos_vertical_descent + parameters derived for Isaac
  (obs 0.7 mm, no tool error, t_detect 0.15 s: clearance / standoff 3.0 mm, gap 1.0 mm, 6.6 mm/s). Isaac PDGffa has
  wrong side 16 % (47 % from its start) -> measurable there. Pending: Isaac A/B PDGffa vs PDGapp when the robot is idle
  (share the baseline with the problem-1 batch if it runs then); robot only after that.

### 2026-11-24 ~11:10 problem 2: designed approach module (opt-in), parameters derived from measurements (src-f1)
- User: no new heuristics; parameters must come from measured quantities. controller.py cp.approach_designed (default
  off): geometric standoff behind the push face (outward normal opposing the push; clearance to other pins) -> repos
  there (lift, over, vertical descent) -> approach into the face until the gap <= approach_gap -> C3. New module
  ci_mpc_planner/c3plus/approach.py derives ALL its parameters: sigma = sqrt(2 tracker_near^2 + tool_spread^2)
  (0.9 mm/axis, 0.73 mm -> 1.46 mm); standoff_clear = standoff_dist = 3 sigma (4.4 mm); approach_gap = sigma;
  approach_speed = min(sigma / (plan period + tracker latency), impact-launch bound) = 6.6 mm/s on the robot; push
  cone = any face opposing the push. (First hand-picked 5 mm / 15 mm / 10 mm/s / 60 deg dropped.)
- Geometry on 27 logged robot states: standoff found 23 / 27, behind the pin (side cos median 0.96, min 0.69).
- push_env checks (approach_check.py, 4 lean runs, 87 episodes / variant): (1) with the env's old 3-7 mm tool offset
  both variants looked bad; with the MEASURED 0.73 mm the baseline rises to 67 % success (robot 61 %) -> the old tool
  offset range was a main source of the env's pessimism. (2) derived speed from the launch bound only (57 mm/s): launch
  60 % - the derivation missed the detection latency (contact noticed only at the next plan) -> corrected bound.
- Isaac night2 taxonomy (same classifier): PDGffa wrong side 16 % (from its fixed start 47 %, after repos 11 %), no
  contact 0 %, launch 1 %; robot: wrong side 28 % (after repos 34 %), no contact 17 %, launch 8 %. Isaac reproduces the
  start-side and executor no-contact failures, not the robot's post-repos wrong side / launches; env shows wrong side 8 %
  only -> final validation of the module needs the robot (after an Isaac A/B).

### 2026-11-24 ~10:30 problem 2 (approach near contact): failure taxonomy of 189 robot approaches (src-f1)
- User: stop patching; this session takes problem 2 (approach / geometry near contact), another session problem 1
  (handoff docs/research/problem1_honest_c3plus_handoff.md, 7d95d8a).
- scripts/real/approach_taxonomy.py (runs 1549 .. 0937, 11 runs, 189 approaches = runner start or repos descent until
  first contact; launch = > 8 mm net pin motion in 0.6 s, frame-to-frame speeds are tracker noise):
  clean 31 % | WRONG SIDE (first contact beside / in front, cos < 0.3) 28 % | NO CONTACT 17 % | hover 11 % | launch 8 % |
  landing 5 %. After repositions: wrong side 34 %, landing 8 %; from the runner start: no contact 34 %, wrong side 16 %.
  Same pattern for the executor, ffa and multi stacks. Time to first contact median 0.7 s.
- => The dominant approach failure is WHERE the tip goes (wrong side + no contact = 45 %), not the descent (5 %): C3+'s
  sampler picks repos spots by its phantom-force cost (rates beside / in front as good), and from a distant start its
  plans barely move the tip toward the pin. The 10 descent guards addressed the smallest symptom.
- Design (opt-in, next): geometric approach module: standoff behind the push face (outward normal opposing the planned
  push), clearance-checked against all pins with tracker margin -> transit at safe height -> vertical descent -> slow
  approach along the push (<= 10 mm/s) until contact -> hand over to C3+ (+ ForceAdapt). Repos requests go back through
  the module. Acceptance (env on logged starts, then Isaac vs PDGffa): wrong side < 5 %, landing 0, no contact < 5 %,
  launch < 3 %, no loss of pushes reached.

### 2026-11-24 ~09:35 planned-line tracking in C3+ (cp.line_track): no real effect -> stays off (src-f1)
- User: pins do not follow the planned path (pinpush_0853: pushes reach a median ~50 % of the planned distance, up to
  19 mm sideways). controller.py cp.line_track (default 0): goal projected onto the line pin start -> target, cross-track
  pin error weighted line_track x the pin position weight.
- scripts/rl/line_track_check.py (logged lean pushes 0853 + 1549, 18 pushes x 3 seeds, robot-recalibrated plant):
  w 0: sideways end median 5.2 mm (p90 17.6), success 48 %, nb stops 26 %, t 9.2 s | w 1: 4.9 (20.9), 41 %, 17 %, 15.1 s
  | w 3: 5.3 (18.4), 44 %, 30 %, 12.0 s | w 10: 4.2 (12.7), 39 %, 28 %, 14.7 s. Drift barely changes (only the p90 at
  w 10), success -9 points, slower. (First attempt invalid: start 30 mm above the logged push-height start -> 59 %
  false 'landings'.)
- Mechanism: C3+'s cost reshapes its PLAN, but the plans move the pin by phantom forces and the executed tip path is
  what the plan says, not a pin-steering push -> the cost has little lever on where the pin goes. Steering the pin along
  a line needs a designed push through the contact (the line executor PDGc8L does this; Isaac 50 / 52 reached).
  Not for the robot.

### 2026-11-24 ~08:45 night chain results: replay calibration fails (env pessimistic); RL decision rule +15 points on held-out in the env (src-f1)
- Isaac night2 (src-40132, 33/33): PDGffa 8/11 scenes, 56/67 pushes reached (= qd2); PDGexec (3 guards) 6/11, 13/68;
  PDGffaMulti 5/11, 8/69 -> chain chose the LEAN stack.
- robot_replay_calib (31 fit pushes, each with its run's settings): best e 1.0 + robot tracker model: env/robot success
  0.39 / 0.61, neighbour stops 0.24 / 0.29, landings 0.08 / 0.13, repositions 1.15 / 1.55 -> FAIL (success 22 points low);
  held-out (1749 / 1826): success 0.40 / 0.80, repositions 2.3 / 4.9. Tracker model and impact barely move the metrics:
  the env remains pessimistic on success and under-counts repositions; the gap is not perception / impact.
- cma_policy (lean stack, recalibrated plant, 30 gens, 12 x 16 logged robot push starts): training success 12-25 %
  (hard starts). Held-out 1749 (10 pushes x 8 seeds): hand rules (default) success 14 %, cost 65.7, repos 0.3 / push;
  final mean 29 %, -12.3 [-22.9, -2.5], repos 3.1; best gens 22-32 %, -9.8..-11.5 (all CIs exclude 0).
- Learned rule (final mean): C3 -> repos: bias +3.6, push-cone cos -3.7, pin speed -4.0, progress ratio -3.7, gap +1.6
  = "reposition unless the pin is moving or the push direction fits"; repos -> C3: bias +3.8, gap -3.3, rule -1.2 =
  "start pushing when close". Ten times more repositions (0.3 -> 3.1 per push) in a plant that stalls more than the
  robot -> may exploit the env's pessimism; robot complaint was too MANY repositions. Isaac check before any robot use.

### 2026-11-23 ~22:40 night1 invalid; guards made opt-in; c3_z_measured breaks pushing -> dropped (src-f1)
- night1 (PDGffa / PDGffaMulti / PDGexec) stopped at 15/33 by src-40132: s0-s4 PDGffa 18/29 graspable, 0-1 of 8 pushes
  reached per scene (qd2 PDGffa 26/29, 3-6 reached). Two causes: my descent guards were DEFAULT ON for every config, and
  the Isaac runners' eval-pool workers ran multi-threaded BLAS (330-460 % CPU each, load ~40; fixed by src-40132 in
  df377ee: thread caps in the batch ENV).
- e36e7b8: c3_z_measured, c3_vertical_first, repos_target_check, repos_vertical_descent default OFF (PDGffa = qd2 again);
  PDGexec / cma_exec enable them explicitly. Robot command needs the flags (sent to src-40132 for the user).
- scripts/rl/guard_diag.py (push_env, Isaac settings, 16 Isaac ff-on pushes, no load): all ON 50 % reached (median 90 s),
  all OFF 94 % (47 s); one at a time: c3_z_measured 56 % (84 s), c3_vertical_first 100 %, repos_target_check 94 %,
  repos_vertical_descent 94 %. Mechanism (likely): long repos moves hover at repos_zmin 19 mm; the measured-height rule
  allows C3 only below z_push + c3_min_clearance (18 mm in the Isaac config) -> the switch to C3 often never comes.
  Its purpose (no diagonal descent when C3 starts high) is covered by c3_vertical_first -> c3_z_measured dropped from
  PDGexec, cma_exec and the robot command. Lesson: these guards were each validated on one logged failure, never
  together in closed loop (src-40132's step-back review 4db7061 describes this stacking pattern).

### 2026-11-23 ~19:30 option (a): table friction OUT of the complementarity (limit-surface mobility) (ci-mpc-e2)
- User chose (a) after the fixed_load result. Built lcs.py PlannerParams.ground_model="limit_surface" (needs
  quasi_dynamic; opt-in, defaults bit-identical): no table pairs in the LCS; each body planar with the linear mobility of
  the ellipsoidal limit surface (Goyal 1991 / Lynch 1992; Hogan & Rodriguez 2016): V = ls_v_nom f_max A F,
  A = diag(1/f_max^2, 1/f_max^2, 1/m_max^2), f_max = mu m g, m_max = sum mu N_i |r_i| (statics loads; pin: 0.102 N,
  7.4e-4 Nm). V's direction = the quasi-static LS sliding direction (rate independent); ls_v_nom (3 cm/s) only sets the
  force scale (no stiction threshold). Complementarity is left only for tip-pin / pin-pin.
- Physics (fl_physics.py limit_surface): all 5 checks pass (tip 0.96 mu m g at v_nom, chain 1.83, neighbour 0).
  vs the Coulomb fixed_load physics on the same pusher paths (ls_vs_fl.py, 18 pushes: 1/3/6 cm/s x offset 0/6/12 mm x
  0/30 deg, 0.9 s): pin pose diff median 1.6 mm / 3.7 deg, max 4.3 mm / 14 deg (1 cm/s 30 deg); chain 0.6 mm; oblique
  2-pin contact 2.8-3.9 mm / 6 deg; untouched neighbour 0 in both. Forces differ off-normal (rate dependence), as expected.
- C3+ (fl_plan.py, 1345 two-pin case, cold, rho 1.73, N 12; TRUE = own-model rollout, COULOMB = fixed_load rollout):
  | variant | ADMM 3 / 8 / 16 / 32: plan nb [mm] | QP bad | COULOMB pin [mm] (goal 30) | viol 3 / 32 |
  | ls | 26.2 / 26.6 / 18.0 / 6.2 | 0 | +25.0 / +22.8 / +15.5 / +10.8 | 9.6 / 0.15 |
  | ls + line contact | 29.6 / 27.6 / 14.7 / 9.8 | 0 | +24.4 / +22.7 / +12.4 / +4.1 | 20.7 / 0.63 |
  | ls + lam >= 0 | 5.3 / 5.8 / 7.9 / 0 | 0/0/0/12 | +19.5 / +15.0 / +6.5 / 0 | 18.5 / 0 |
  | ls + final-QP pinning on all pairs | 28.1 / 23.4 / 0.2 / 0.5 | 0 | +24.7 / +9.8 / +10.4 / +8.8 | 9.6 / 0.15 |
  | ls + F-scaled projection, kappa 100 | 17.7 / 11.3 / 3.1 / 0.13 | 0 | +13.6 / +15.6 / +18.4 / +17.1 | 10.1 / 0.45 |
  | ls, neighbour stay weight x100 | 8.2 / 11.4 / 17.7 / - | 0 | +18.0 / +16.8 / +17.0 | 10.3 / - |
  True neighbour motion is 0.00 mm in EVERY variant and rollout (except F kappa 1 at ADMM 16 / 32: 3-8 mm, real contact).
  Single pin (ls): plan +29.3 / +28.3 / +28.5 / +24.0, COULOMB +10.5 / +23.8 / +24.5 / +21.4: converged C3+ now pushes
  (qd and fixed_load converged to "no push"); |plan - true| 1.7-4.2 mm from ADMM 8 on, 17.8 at ADMM 3.
- Result: (a) fixes the single-pin root (phantom propulsion / converged "no push") and the QP failures, and the
  INPUTS C3+ plans for two pins are physically good (Coulomb pin +22-25 mm of 30 at ADMM 3 / 8, neighbour untouched).
  Criterion 2 still FAILS: C3+'s own predicted states move the untouched neighbour 10-30 mm at ADMM 3 / 8. Mechanism
  (fl_diag.py ls): no table variables left; the neighbour is moved by the pusher-neighbour and pin-pin pair forces of
  the QP, negative (pulling, down to -0.19 N) or projected ACTIVE across a 16 mm gap (0.22 N); the limit-surface mobility
  (0.3 m/s/N) makes those small unconverged forces cm of motion. Four levers on that (lam >= 0, final-QP pinning on all
  pairs, LCS-scaled projection weights, stay weight) each reduce it at some ADMM count but none at 3 / 8; the only
  honest point (kappa 100, ADMM 32) costs 0.55 s (target <= 0.35 s).
- Kept opt-in: lcs ground_model "limit_surface" / ls_v_nom; c3plus C3Options.u_lam_mode "F" / u_lam_kappa.
- Options: (1) honest states by construction: C3+ supplies U, the plan's X = an exact LCP rollout of U (n_lam 12 for 2
  pins: cheap); then judge on true progress (criterion 2's |plan - true| becomes 0 by construction, so it would need
  restating: true pin progress + untouched neighbour). Executor / costs would read the re-simulated X (src-f1's code).
  (2) kappa 100 + ADMM 32, speed it up (OSQP warm start between rounds, smaller N). (3) stop multi-object and keep the
  limit-surface model for SINGLE-object C3+ (it fixes the single-pin "no push" root): criterion 3 / 4 on single pins.

### 2026-11-23 ~18:05 planar fixed-load multi-pin C3+ (spec planar_multi_pin_c3plus.md): physics PASS, C3+ criterion 2 FAILS (ci-mpc-e2)
- Built (lcs.py, opt-in, defaults bit-identical to HEAD): PlannerParams.ground_model="fixed_load" (needs quasi_dynamic):
  objects planar (mobility only w_z, v_x, v_y; gravity on the table), per support point Stewart-Trinkle friction with a
  KNOWN normal load (lam_ij _|_ gamma_i + d_j.v_i, gamma_i _|_ mu N_i - sum lam_ij; "gf" / "gs" blocks of 4). N_i from
  statics (sum m g, centre of pressure at the COM): the equal split put the COP at the support centroid (pin supports
  are all on the head) and a push through the COM spun the pin -71 deg. PlannerParams.oo_points=2: pin-pin LINE contact
  (Box2D-style manifold, 2 points, separated or overlapping): one corner witness point spun flush pins (+-8..45 deg,
  7 mm penetration), tip force 0.4 instead of 2 mu m g.
- Criterion 1 PASS (scripts/sim/multi_pin/fl_physics.py, re-linearized exact LCP): no motion before contact; tip force
  1.08 mu m g (K 300-3000, eps 0.1-1: 0.98-1.09; eps 10: 1.7-1.9); off-centre push +72 deg in 0.9 s; chain A -> B (gap
  10 mm): B starts only when A closes the gap, tip 1.08 -> 2.16 mu m g, B = A - 10 mm, no yaw; untouched neighbour 0.
- Criterion 2 FAIL (fl_plan.py, 1345 push-1 two-pin case, cold, rho 1.73, N 12):
  | model | ADMM | viol | QP bad | plan pin / TRUE pin [mm] | plan nb [mm] | ms |
  | qd (11-21 baseline) | 3 / 8 / 16 / 32 | 52 / 37 / 0 / 0 | 0 / 0 / 7 / 23 | +8.5/+2.5, -5.4/0, 0/0, 0/0 | 20.9, 8.4, 0, 0 | 54-299 |
  | fl | 3 / 8 / 16 / 32 | 37 / 4.1 / 1.4 / 1.1 | 0 / 0 / 0 / 0 | +26.1/+14.5, +5.3/+1.0, -3.1/0, -2.4/0 | 34.9, 11.5, 3.4, 2.5 | 27-1669 |
  | fl + line | 3 / 8 / 16 / 32 | 37 / 19 / 0 / 0 | 0 / 0 / 3 / 19 | +23.7/+18.8, +2.4/+1.0, 0/0, 0/0 | 34.3, 11.6, 0, 0 | 37-936 |
  Single pin fl: ADMM 3 plan +29.0 / true +21.1 (qd +20.2 / +16.1), ADMM 8 +15.5 / +11.0, >= 16 no push (as qd).
  Gains: point-contact fl has no QP failures and viol 1.1-1.4 at 16 / 32 (qd: 7/17, 23/33 QP failures). Not met: plan
  vs true pin 4-12 mm at ADMM 3 / 8, phantom neighbour 11-35 mm (ADMM 3 / 8) and 2.5-3.4 mm (16 / 32), converged
  plans still "no push" (pin planned backwards 2-3 mm).
- Mechanism (fl_diag.py, neighbour displacement split by D columns): the phantom neighbour motion comes from the
  NEIGHBOUR'S OWN table-friction variables (gf:nb, 11-26 mm, all lam >= 0, the largest violation 19-37); the pin's own
  gf also propels it (16 of 26 mm at ADMM 3, only 9 from the tip). Friction lam_ij > 0 is only physical with the slip
  opposite d_j; in the QP (no complementarity, cold delta = 0) a friction variable is a free propulsive force, and the
  projection does not remove it in 3-8 rounds. So fixing the normal load removed the normal-force variables (QP
  conditioning better) but NOT the source: the phantom force lives in the FRICTION complementarity (non-monotone F
  block: +1 gamma / -1 sum lam), the same artefact src-40132 measured as "plan friction 0.005 mu m g" on single pins.
- Stopped per spec (criteria 3-4 not run, no runner / controller / Isaac change). Options for the user: (a) friction
  out of the complementarity: quasi-static planar friction is a convex problem (body velocity = argmin of damping +
  dissipation, a limit surface), e.g. a smoothed / ellipsoidal limit-surface mobility linear in the pusher force inside
  the contact-free regime, complementarity only for tip-pin / pin-pin normals; (b) lam >= 0 plus a dissipation
  inequality in the QP (f . v <= 0 per body is bilinear; linearize at the previous plan); (c) keep single-object C3+
  for pins (current stack) and handle neighbours in the high-level plan.

### 2026-11-23 ~19:30 night pipeline running: Isaac night1 -> robot replay calibration -> stack choice -> RL level 2 (src-f1)
- User: learn what attacks today's issues (hard-coded heuristics), go through the steps one after another.
- Step 4 prepared: learned decision rule in C3+ (controller cp.policy_c / policy_r, default off): linear scores over
  observed features replace the fixed switching rules (C3 -> repos: 10 features incl. the three rule outputs, cost margin,
  progress ratio, push-cone cos, gap, time in mode, pin speed; repos -> C3: 6, height check stays hard). Init = the hand
  rules (policy_equivalence.py: 4/4 episodes identical). scripts/rl/cma_policy.py (16 weights in [-4, 4], logged robot
  push starts, 16 per candidate, held-out pinpush_1749).
- Step 3 prepared: scripts/rl/robot_replay_calib.py (each logged push replayed with ITS run's settings; 31 fit / 10
  held-out pushes; grid restitution 0 / 0.5 / 1 x tracker model on / off; thresholds success +-15, neighbour stop +-10,
  repositions x0.6-1.6, landing +-10 points).
- Chain ~/ci_mpc_runs/rl/night_chain.sh (log night_chain.log), all heavy steps under the franka.launch guard: waits for
  night1 'ALL DONE' (started 19:07, ~5 h), replay calibration, stack = exec if PDGexec >= PDGffa graspable else lean,
  cma_policy 30 gens with the recalibrated plant. Push-difficulty model for the planner proposed to src-40132.

### 2026-11-23 ~19:45 RL env recalibration on robot logs, part 1: tracker model, impact launch, landing (src-f1)
- scripts/rl/tracker_fit.py on 8 robot runs (1549-1826; residual to a +-0.5 s median track): tip < 30 mm from the pin:
  xy jitter 0.90 mm / axis (p95 2.4), yaw 2.8 deg, jumps > 3 mm 0.25 /s; tip >= 50 mm: 0.29 mm, 1.1 deg, no jumps;
  track age 51 ms, update 18.4 Hz (env so far: 0.7 mm / 1 deg everywhere, no jumps, 80 ms, 10 Hz).
  -> ~/ci_mpc_runs/rl/tracker_model.json.
- push_env (opt-in): rand trk_near / trk_near_yaw / trk_jump_rate (near-pin tracker regime + jumps); rand
  restitution e (a still pin struck by the tip takes (1+e) x the tip's normal speed, slides on with mu g deceleration);
  episode(landing=True) (tip descending onto the pin top -> stop 'landing', failure).
- Check (1658 pushes 3 / 6 / 7, e = 1, fitted tracker): without the approach limit peak pin speed 70-87 mm/s (robot
  54-133), push 6 neighbour stop as on the robot; with 8 mm/s approach 24-41 mm/s. e to be fitted in the replay.

### 2026-11-23 ~19:20 robot pinpush_1837: nothing pushed = MY bug in 52301d5 (repos_zmin clamp); fixed + closed-loop checked (src-f1)
- Both pushes 120 s, 100 % REPOS, tip never below 18.7 mm. repos_vertical_descent made short repos moves 3 waypoints;
  _repos_path clamps z >= repos_zmin (19 mm) for len(wps) > 2 -> the final descent could never reach push height ->
  C3+ never switched to C3. Fix: clamp only the 4-waypoint lift-over-lower path. Env check on the 1749 starts (2 seeds):
  pushes run again, success 38 %, repos/push 2.4 (cf. 34-41 % for the earlier variants).
- Process failure: 45e262a (target check flapping, 1826) and 52301d5 (this) went to the robot without a closed-loop
  env check on logged starts; from now on every controller change gets that check before a robot command.

### 2026-11-23 ~19:00 robot pinpush_1826 'very bad': repos_target_check flapped on tracker jitter -> debounced (src-f1)
- src-40132 / user: push 1 56 s, 433 solves, 397 REPOS: 23 'target invalid', 3 'infeasible side', pin moved 1.1 mm.
  Tracked pin std 2.2 mm, 48 jumps > 3 mm (net motion 1.2 mm): _acceptable(target) against the jittering pose flipped
  every few cycles -> target dropped, the tip never landed. My error: validated the check on logged landings only.
- Fix: invalid only if the object is repos_check_margin (3 mm) inside the sampler clearance for repos_check_n (3)
  consecutive cycles. Replay on 1826 push 1: old rule 23 invalid cycles -> debounced 0 drops (targets 9-11 mm, min 4.9).
- 1749 push 4 landing re-checked: target-to-pin 6-9 mm there, so neither rule addresses it; the cause was
  _repos_path's straight line for targets < repos_straight_xy (8 mm) from ~25 mm height -> diagonal descent beside
  the pin. Fix: cp.repos_vertical_descent (short repos moves go over at the current height, then straight down).

### 2026-11-23 ~20:30 infeasible-side repositioning loop: mechanism + fix (push cone, pushable switch) (src-f1)
- 1749 (infeasible_side_1749.py, 40 solves): plans DO move the pin (3-17 mm toward the goal); the tip sits BESIDE the pin
  (side cos ~0), contact normal perpendicular to the goal direction -> rejected correctly. repos_switch_1749.py: 25 of
  37 repos -> C3 switches started at unpushable positions, the tip usually at its target (2-5 mm) -> the TARGETS were
  bad; the candidate test ran 8-10 mm off the pin (corner -> diagonal normal) with an absolute 0.5 mm threshold.
- Fix (controller.py): cp.exec_push_cone_deg 40 (planned pin motion within 40 deg of the contact normal, candidates
  and execution) and cp.exec_switch_pushable (repos -> C3 only at a pushable position).
- Env on the 1749 starts (exec_env_pushcone.py, 8 pushes x 4 seeds): old test success 41 %, repos/push 6.1, stall 50 %,
  nb stops 19 % | fix 34 %, 2.0, 17 %, 16 %. The loop is gone (3x fewer repositions, stall 50 -> 17 %), success
  -7 points (noise +-9; pushes 5 / 6 lost: fewer pushable samples -> timeouts). Robot decides.
- Controller also wired for ci-mpc-e2's honest plans (opt-in): with c3.x_from_rollout, c3.relin = fac.build in the main
  process and in every pool worker (_worker_init, the worker's own factory). Untested in closed loop.

### 2026-11-23 ~19:45 robot pinpush_1749 (executor stack + DECLUTTER_LOOKAHEAD, no PIN_VERIFY): lessons (src-f1)
- 12 pushes, 4 scans (3 rescans with a home move), final scan 7/10 graspable; push 12 aborted before contact (wrist track
  24 mm from the chosen pin). Push outcomes: graspable 1 (31 s), 2 (2 s), 4 (90 s), 5 (30 s), 8 (39 s); neighbour
  stops 3, 6, 7; 9 / 10 / 11 no stop reason (short).
- Repositioning: 'infeasible side' switches 9 / 7 / 14 / 3 / 11 in pushes 1 / 4 / 5 / 6 / 8 (44 in total) + matching
  'at target' -> the executor's pushability test fires after landing although the candidate scored pushable; the long
  pushes (30-90 s) are these cycles. Open: why a candidate that scored pushable is unpushable after landing.
- Landings on the pin (f_z < -4 N above 9.5 mm), both below the 8 N abort: push 4 (t 86.8, -7.8 N) during a REPOS
  descent at a target the moving pin had come within 2-3 mm of, with 2-4 mm sideways set-point steps during the descent;
  push 10 (t 20.0, -7.2 N): runner hold (mode -1) lifted the tip, C3 resumed at 17 mm (no repos -> C3 height check on
  that path), the executor went down + sideways onto the pin.
  Fixes (controller.py, default on): cp.repos_target_check (re-validate the repos target with _acceptable against the
  current object pose every cycle, retarget to the best valid sample) and cp.c3_vertical_first (C3 with the measured
  tip > z_push + 2 mm: set-point xy held at the tip -> vertical descent first).
- Rescans: pin_update RESCAN after pushes 4 / 8 / 11 (decision change 0.34-0.42, touch sigma 3.6-7.5 mm); PIN_VERIFY was
  not set -> full scans + home moves. src-40132's quick verify exists (PIN_VERIFY=1).
- Push order (user: inside -> out instead of outside -> in): pin_plan lookahead / search order; pushed pins at 23-61 mm
  from the cluster centroid, push 4 (pin 6) was the innermost (8 of 9 others further out), 90 s, 15 switches, a
  landing. The runner has --declutter-select centroid (furthest-first) but the session plan comes from pin_plan.py
  (src-40132's area: outside-in ordering option to add there).

### 2026-11-23 ~18:00 robot pinpush_1724: multi-object C3+ (--multi 1, baseline stack otherwise): 1/4, tip wanders (src-f1)
- Command: 1549-like stack + --ff-adapt on --ff-max 3 --table-tilt-max 1.5 --multi 1 (no executor, runner start, ffa
  defaults; 'IN_LOOP=16' typo -> default push count).
- push 1 graspable after 84.9 s (3 progress repos; tip path 469 mm near the table for 14 mm of pin motion);
  push 2 timeout 120 s (tip path 757 mm, pin 3 mm); push 3 neighbour stop after 0.7 s; push 4 timeout 120 s (tip path
  1131 mm, pin 1 mm, tip in FRONT of the pin 89 % of C3 time). C3+'s own gap 0.5-2.3 mm (believes contact), ff at the
  3 N ceiling, solve 316-346 ms wall (single-object ~170 ms per cycle on the robot).
- vs single-object runs (1549: 7/12 graspable / at goal; 1658 executor: 5/9 with 2-3 s pushes): clearly worse. Fits
  11-19 (multi-object ADMM unconverged, phantom neighbour motion; DAIRLab pyc3 identical) and the phantom-force root:
  with a second light body in the LCS the plans are even further from physical. Isaac night1 (PDGffa / PDGffaMulti /
  PDGexec) gives the controlled comparison.

### 2026-11-23 ~20:00 robot pinpush_1658 (executor): 5/9 graspable; two C3+ decisions fixed; PDGexec queued for Isaac (src-f1)
- Run: --first-contact c3plus, exec_pin_motion, ffa gap 1.5 mm + normal. Pushes 1 / 3 / 5 / 6: 1.8-3.2 s, tip behind the
  pin 52-100 %, no hover (3 and 6 ended by neighbour stops after a fast breakaway; src-40132 analyses push 6).
  Push 2: 51 s, 44 'infeasible side' + 32 progress switches, tip in FRONT 93 %: C3+'s sampler kept choosing front
  positions (phantom-force plans rate them good), the executor rejected them -> loop. Push 9: ABORT 9.5 N: C3+ switched
  repos -> C3 with the measured tip at 18.4 mm (the check used the PREDICTED state, ~0.17 s ahead), the executor's
  path then went down and sideways and landed on the pin top (10.5 mm, f_ext z -9.6 N); 1607 push 3 the same.
- Fixes (controller.py, switchable): cp.c3_z_measured (descent check on the measured tip height) and
  cp.exec_filter_candidates (candidates whose planned pin motion needs pulling scored + finished_repos_cost).
- Env on the 1658 starts (exec_env_1658.py, 9 pushes x 4 seeds): off 44 % / on 42 % success, nb stops 19 / 22 % ->
  no measurable effect in the env (it models neither the landing on a pin nor the front loop); kept on as fixes of
  logged robot failures. (An earlier 'before' run via a package copy was invalid: push_env workers import the repo copy.)
- Isaac: c3plus_batch PDGexec (= PDGffa + this robot stack; progress_loops 80 ~ 8 s at Isaac's ~0.1 s replanning),
  push_c3plus.py --ffa. Joins src-40132's night1 batch (PDGffa / PDGffaMulti / PDGexec, scenes 0-10).

### 2026-11-23 ~19:00 planned-pin-motion executor built (cp.exec_pin_motion); PA's execution = 1 kg + planned-force feed-forward (src-f1)
- controller.py: cp.exec_pin_motion (default off): C3-mode tip set-points = contact anchor (nearest pin surface point,
  tip exec_press 1 mm inside) carried by the planned pin pose per knot; planned pin motion with < 0.5 mm along the contact
  normal (needs pulling) for 3 solves -> reposition ("infeasible side").
- Offline on 20 logged robot states (exec_check_robot.py): tip behind the pin (7/7, cos >= +0.85) -> new tip +3..+12 mm
  toward the goal (old plan tip often backed off -0.8..-1.7 mm); beside / in front (11/12, cos < 0) -> reposition.
- Env on the 1619 starts (exec_env_1619.py, 32 episodes each): D (last robot) success 56 %, nb stops 19 %, repos 2.1
  | E executor, ffa off 56 %, 9 %, repos 6.5 | F executor + ffa (gap 1.5 mm, normal) 66 %, 6 %, repos 5.9, t succ 6.5 s.
  +10 points is at the noise level (+-9); repositions roughly triple (infeasible-side switches).
- Push Anything check (user: does the fix coincide with PA?): NO. PA (§IV, 'assuming the same mass and inertia' for
  every object = 1 kg in DAIRLab's params) computes EE trajectories tracked by an OSC; the dairlib C3 output carries the
  planned EE force as OSC feed-forward (our controller docstring: f incl. m_ee g, OSC J^T (f - m_ee g)). Our 1 kg tests
  (robot pinpush_1647: --mass 1.0 --ff-force off --ff-adapt on; push_env mass_ab) did NOT apply the planned force, and
  the earlier --ff-force test used 22.6 g plans (~0.02 N). PA's actual recipe (1 kg + planned force feed-forward) is
  untested here.

### 2026-11-23 ~18:30 robot 1640_2 + root of the hover/jitter: C3+ plans move the pin by PHANTOM forces (src-f1)
- pinpush_1640_2 (--first-contact c3plus, ffa gap 1.5 mm + normal): push 1 graspable after 53 s (3 progress repos, tip
  path 359 mm in 43 s near the table, pin 19 mm); push 2 graspable 4.6 s; push 3 ABORT 9.1 N (tip mostly in front of
  the pin, C3+ gap 4.5 mm, viol 3.8). User: still lots of jitter without contact.
- Isaac shows the same: qd2 PDGffa tip 9.9 mm/s, tip path 6.1x the pin path, tip in front of the pin 22 % of C3 time
  (robot 1549 22 %, 1619 62 %, 1640 45 %) -> planner behaviour, not robot noise.
- Sensitivity ruled out (scripts/sim/multi_pin/plan_honesty_robot.py, 20 logged robot states, 12 perturbations of
  0.5 mm / 1 deg each): planned tip direction consistency median 0.97.
- Found instead: every plan predicts the PIN moving +2.5..+17.7 mm toward the goal over the horizon while its own tip
  moves -2.2..+8 mm (often backing off, or in front of the pin, gap up to 7.7 mm); ADMM violation 0.4-7.4. Phantom
  contact forces move the pin in the plan; the executed tip path does not push. C3+ believes its plan works -> cost
  switching never fires, only the measured progress rule (8 s).
- Why Push Anything works: the residual (unconverged) force is ~fixed; the pin motion it buys scales with 1/m -> at
  22.6 g ~44x more 'free' motion than at 1 kg (src-40132, DAIRLab Push-T planner: 3.6 vs 52 mm pusher travel per
  horizon). Converging further gives 'no push' (11-21). Their objects are 0.1-1 kg.
- Proposed: execute the PLANNED PIN MOTION kinematically (quasi-static: the contact point travels with the pin; tip
  set-point = contact point + planned pin displacement, ~1 mm press) instead of the plan's tip trajectory; offline check
  on logged states, then Isaac A/B vs PDGffa, then robot.

### 2026-11-23 ~17:45 fixes built: C3+ picks the first contact (cp.start_repos / --first-contact c3plus); ForceAdapt gate + normal (src-f1)
- controller.py: cp.start_repos (default False) -> each goal starts in repos mode, the first decision scores the tip +
  cp.n_samples_first (12) samples and repositions to the best (or pushes from where it is by the repos_to_c3 rule).
  push_c3plus_real.py --first-contact c3plus: sets it, hovers at repos height above the runner's start (no descent).
- ForceAdapt normal_dir (push_c3plus.py; --ffa normal_dir=1): push along C3+'s contact normal; with --ffa gap=0.0015
  it ramps only on believed contact (1619: 6 mm gate ramped to 5 N across 4-6 mm gaps along flipping phantom forces).
- Env ablation on the 1619 push starts (scripts/rl/fix_check_1619.py, 4 pushes x 8 seeds, calibrated plant):
  A as run: success 53 %, t succ median 13.2 s, neighbour stops 34 %, repos 0.8 | B C3+ start: 56 %, 3.9 s, 22 %, 2.1
  | C ffa fix: 56 %, 13.2 s, 31 % | D both: 56 %, 3.9 s, 19 %, 2.1, peak contact 0.24 N. Start fix removes the hover
  (3.4x faster successful pushes); success unchanged within noise; ffa fix neutral in the env (does not model the
  phantom-force drag) -> robot test.

### 2026-11-23 ~17:15 1619 phase 1: mostly NOT in contact per C3+ itself; ForceAdapt ramped across a gap (src-f1)
- User: did we think we were in contact? C3+'s own contact gap (log ee_gap) in phase 1: push 1 median 4.0 mm (< 1 mm in
  6 % of solves), push 3 5.6 mm (4 %), push 2 -0.1 mm (85 %, but on the wrong side, cos -0.88), push 4 (good) 2.8 mm.
  The plans still carried phantom contact forces (median 0.014-0.040 N, > 0.01 N in 89-100 % of solves).
- ForceAdapt's gate (gap < 6 mm, loose for perception error) counted it as contact in 66-94 % -> ramped to 5 N
  (2.5 N/s: in 2 s) along the plan's flipping force direction -> drove the tip through free space around the pin.
- Second flaw next to the start: ForceAdapt should ramp only on believed contact (gap ~<= 1 mm) and push along the
  contact normal, not the unconverged plan's force direction. Proposed together with C3+ choosing the first contact.

### 2026-11-23 ~17:00 the hover-then-reposition pattern = the runner's fallback start beside the pin (src-f1)
- User: tip often hovered / jittered beside the pin, then relocated and pushed from another side. 1619 pushes 1-3:
  phase 1 (7.1-10.3 s, tip within 0-6 mm of the pin, tip path 86-120 mm for 28-51 mm net, pin moved 1-2 mm, ff at 5 N)
  -> progress-rule reposition (1.2 s) -> phase 2 pushes the pin 7-19 mm in 0.4-1.5 s -> graspable.
- Side (cos of tip->pin vs pin->target): phase 1 starts at +0.32 / +0.35 / +0.01 (beside the pin) and C3+ walks the tip
  to the FRONT (-0.45 / -0.95 / -0.94); ff direction flips > 60 deg 59-76 times, median cos vs the target -0.96 / +0.01 /
  -0.75. Phase 2: +0.99 / +0.99 / +1.00 (C3+'s own sample, directly behind). Push 4: +0.98 from the start, no repos.
- Cause: the RUNNER picks the first contact point. Pushes 1-3 logged "no clear start behind a head face -> start behind
  the pin" (fallback: >= 15 mm from every other pin, else turned up to 90 deg from the push direction) -> beside the pin;
  push 4 "start behind the head face (push alignment 0.99)". C3+ starts in C3 mode there without a sampling decision.
  Cost switching never fires: best/curr median 0.79-0.97 (never < 0.4) in 1619 AND in 1549 (default fractions), C3+'s
  model predicts the current plan works -> only the progress rule (8 s) ends it. Not caused by the cma1 values.
- Proposed: start each push in repos mode so C3+'s sampler / cost picks the first contact (Push Anything mechanism);
  runner keeps only safety checks. Offline replay of the 1619 starts, Isaac A/B, then robot.

### 2026-11-23 ~16:40 robot pinpush_1619 with the corrected cma1 candidate + descent fix: 4/4 graspable, no aborts in contact (src-f1)
- Args confirmed: cp.c3_to_repos_frac=0.9, repos_to_repos_frac_pos=0.9, progress_loops=48, c3_min_clearance=0.003,
  --ff-adapt on --ffa up=2.5 v_hi=0.025, ff_max 5, tool_1555.
- Pushes 1-4: all STOP graspable after 12.5 / 9.2 / 10.7 / 6.8 s, 1 / 1 / 1 / 0 repositions, no neighbour stop, no
  force abort; |f_ext| max 4.6-4.8 N (abort 8 N). Push 5: ABORT before contact, "wrist track 17 mm from the chosen pin"
  (perception lock-on safety check), ended the session at 4/10 graspable.
- vs 1549 (same stack without the learned values, 3 N ceiling): graspable/at-goal 4/4 vs 7/12, neighbour stops 0 vs 5;
  pooled stall 60 % (30 s near) vs 49 % (72 s near). Force adaptation at the 5 N ceiling 7.5 / 4.0 / 2.0 / 0 s per push
  (pins moved only 8 / 8 / 19 / 58 mm, still graspable).
- Reading: encouraging (no failures, no neighbour stops, faster stops), but 4 pushes; higher stall share + long time at
  the 5 N ceiling say the pin often does not yield even at 5 N (jam / wedge), the success came from small motions that
  were enough for graspable. Needs a longer run before claiming a gain.

### 2026-11-23 ~16:10 tool_1555: tip calibration, ZED vs ruler 0.2 mm; tipcheck save crash fixed (src-40132)
- `tool grip tipcal zedtip tipcheck` (after today's ZED recalibration). tipcheck crashed while saving: yaml.safe_dump
  on an np.float64 AFTER open(TOOL, "w") had emptied tool_tip.yaml -> zedsolve then crashed on the empty file.
  Fix: tool_session_real.dump_yaml (numpy -> python, dump to a string first, write tmp + os.replace) for all 3 writes.
- Rebuilt offline from tipcal/tool_frames.npz (tool_tip_calib.py --npz, tool_tip_sam.py: identical to the live
  output), gates re-applied (passed), tipcheck re-entered from the terminal output, zedsolve re-run offline (needs
  /opt/ros/humble + the numpy-1 shim for pinocchio):
  | estimate | tool length (flange z of the tip) | vs ruler |
  | ruler (tipcheck, gap 27.0 mm; typed 28 live, corrected by the user) | 275.58 mm | - |
  | ZED axial (6 pairs, spread 1.37 mm) -> tip_flange | 275.41 | -0.2 |
  | SAM two-ray (ray gap 0.98 mm) | 275.88 | +0.3 |
  | wrist depth end | 279.97 | +4.4 |
  Lateral tip (-0.35, +2.82) mm, axis 0.71 deg from flange z, radius 2.98 mm. tool_1543 (11-20, used by 1549) was
  273.25 mm: the new grip holds the tool ~2.2 mm lower. Use --tool ~/ci_mpc_runs/real/mpc_free/tool_1555/tipcal/tool_tip.yaml.

### 2026-11-23 ~15:55 ZED had turned 6.6 deg since 11-19 -> recalibrated (zedcal_1540 / 1544 / 1549), installed (src-40132)
- User: recalibrate the ZED. Isaac nm1 paused for it (driver stopped; 2 in-flight runs killed by process group, 6 runs
  kept; resume: c3plus_batch.py --out ~/ci_mpc_runs/isaac_c3plus/nm1 ... skips finished runs).
- 3 x `mpc_free_space_session.sh zedcal` (checker 9 x 12 / 30 mm, ZEDCAL_WITH chaining), no faults:
  | run | board (x, y, yaw) | wrist images cam1 / cam2 | cam1 vs cam2 | hold-out in-plane bias (3-placement fit) |
  | zedcal_1540 | 0.40, +0.10, 84 deg | 5 / 5 (aimed with the stale pose) | 1.07 mm | 0.57 mm |
  | zedcal_1544 | 0.43, -0.15, 128 deg | 8 / 8 | 0.99 mm | 1.10 mm |
  | zedcal_1549 | 0.42, +0.10, 45 deg | 8 / 10 | 0.90 mm | 2.11 mm |
  Combined pose reprojection 0.330 px; vs the installed zedcal_1121 pose: 6.6 deg, (3, -14, 0) mm -> a table point at
  (0.45, 0) projected ~10 cm off. Installed in ci_mpc_perception/config/push_cams_real.yaml (backup
  push_cams_real.pre_zedcal1549.yaml). 1549's 2.1 mm hold-out exceeds the ~0.5-1 mm target: a 4th placement would
  show whether it is an outlier placement or a position-dependent ZED-vs-wrist bias. Wrist Gemini stalls (pose 12 /
  15 / 17) recovered by re-subscribing.

### 2026-11-23 nominal planner mass, quick closed-loop check (push_env, 30 logged robot pushes x 2 seeds): no success gain (src-40132)
- scripts/rl/mass_ab.py (copy of qd_ab.py; push_env planner option mass, plant pin unchanged 22.6 g), 6 workers next to
  the Isaac nm1 batch (2799 s):
  | setting | success | graspable | neighbour stop | timeout | t succ | near-pin static | peak N |
  | current 22.6 g | 43 % | 38 % | 22 % | 35 % | 3.1 s | 63 % | 0.28 |
  | + ff-adapt | 45 % | 40 % | 20 % | 35 % | 3.3 | 60 % | 0.27 |
  | planner 1 kg | 45 % | 42 % | 5 % | 50 % | 1.9 | 7 % | 0.29 |
  | planner 1 kg + ff-adapt | 47 % | 43 % | 5 % | 48 % | 2.1 | 10 % | 0.29 |
  n = 60 per setting (success +-6 points): no success difference. 1 kg changes the behaviour as predicted (tip no longer
  parks static next to the pin: 63 -> 7 %; fewer neighbour stops 22 -> 5 %) but more pushes time out (35 -> 50 %): the
  tip keeps moving without landing the pin. Isaac nm1 scene 0 agrees in direction (PDGM1 0/8 reached, 90 progress
  switches vs 39). The env shows no ff-adapt gain (known: its stall share is biased vs Isaac). Not a robot candidate;
  wait for the full Isaac nm1 result.

### 2026-11-23 LLC tracking in the robot frame (closes the 11-23 "sub-mm LLC error unresolved" item): LLC is NOT too soft
- scripts/real/llc_track_err.py: rec.npy (200 Hz) sp - p, where p = FK(q + q_off) + R OFF and the command is
  sp - R_des OFF + dp (dp = FK_nom - FK_true) -> sp - p is exactly the controller's own tip error, no perception /
  tool-offset confound. 27 pin runs (0933-1549), C3 mode, fresh track; K 2500 (push_gains_Dhalf.yaml), integral off in C3.
  | C3, tip <= 6 mm from pin | e along pin->goal med (p10/p90) | sideways med | z med | K e along push |
  | ff off, pin static (880 s) | -0.09 mm (-1.64 / +1.41) | 1.22 mm | +0.32 | -0.22 N (p90 +3.5) |
  | ff off, pin moving (548 s) | -0.08 (-1.69 / +1.70) | 1.02 | +0.39 | -0.20 N |
  | ff-adapt, pin static (48 s) | -0.72 (-2.93 / +1.16) | 1.78 | +0.22 | -1.80 N (ff pushes the tip ahead) |
  Integral-on holds (moves): 0.37-0.77 mm 3D.
- => Along the push direction the tip reaches its set-point (median within 0.1 mm, slightly AHEAD, not lagging); a
  stiffness-limited LLC against a resisting pin would show e > 0 (tip held back behind a set-point inside the pin). It
  does not -> the stall is the plan (set-point parked at the outline, phantom table friction), not the LLC. The
  earlier 1.7-2.2 mm "free-space static offset" (llc_chain, perceived frame) was the frame / tool correction, not LLC.
- Real LLC imperfection that remains: ~1.0-1.8 mm SIDEWAYS (perpendicular to the push) and ±1.5 mm jitter (p10/p90)
  from the replan-rate set-point. Matters for contact location on a 10 mm wide pin, not for push force.

### 2026-11-23 DAIRLab's own Push-T (their plant, LCSFactory, C3Plus, push_t params): artefact present; MASS drives the pusher path (src-40132)
- scripts/sim/multi_pin/pa_pusht.py (copy of ~/ext/c3/compare/pa_pusht.py; `bazel run --define=WITH_GUROBI=OFF
  //compare:pa_pusht`, PA_MASS env): dairlib push_anything_dev 9d988c8 end_effector_simple_model (sphere r 19.5 mm,
  57 g) + ground + push_t_control.sdf, contacts [EE-nearest link, 3 sphere-ground], anitescu, 2 dirs, mu 0.42 / 0.46,
  N 10, dt 0.075, ADMM 3, rho 3, their position cost / G / U, final x1000 on lam 0-3, |u| and |v_ee| 0.14 limits.
  9 cold single solves (T yaw 0 / 0.6 / -0.9 x pusher on stem tip / bar back / stem side, goal 15 cm along the push).
- Their controller models: every "anything" object is 1.0 kg (book, eraser, tape, letters ...), push_t 1.0 kg
  (2 x 0.5), jack 52 g. Medians:
  | T mass | planned T v1 | pusher v1 | pusher travel / 0.75 s | pusher F / mu m g | table friction vs sliding | exact T |
  | 1.0 kg (theirs) | 211 mm/s | 195 mm/s (at the 0.14 per-axis limit) | 52 mm | 0.45 | 0.096 | 0.0 |
  | 0.1 kg | 121 | 128 | 43 | 0.27 | 0.057 | 0.0 |
  | 0.0226 kg (pin) | 7.9 | 14.5 | 3.6 | 0.05 | 0.044 | 0.0 |
- => Push Anything's plans have the propulsion artefact too (table friction 4-10 % of physical; exact LCP with the
  plan's inputs: object 0 mm). They push on hardware because at their model mass the plan drives the pusher forward
  ~50 mm per horizon (velocity limit) and the OSC tracks it. At the pin's mass the SAME planner plans 3.6 mm of pusher
  travel - like ours. Mass does not make the plan physical (earlier retraction stands), but it IS what makes the
  pusher path aggressive. Mechanism (hypothesis, consistent with pusher F 0.05 -> 0.27 -> 0.45 mu m g): phantom table
  force needed for a given object motion scales with m and is penalised by G, so for a light object the table
  "cheats" for ~free and the pusher is not needed; for a heavy one the pusher (x1000-pinned final contact) must carry it.
- Lever this suggests: a nominal planner mass (DAIRLab uses 1 kg for all anything objects); our pin replay at 1 kg
  gave pusher +105 mm/s. To be judged in Isaac (one lever), not on the robot first.

### 2026-11-23 mass test: a 1 kg "pin" does NOT get honest pushes either; mass changes the pusher PATH, not the physics (src-40132)
- propulsion_budget.py --mass / --set on the same 60 logged states (1216 p5, 1257 p4, 1549 p1 / p3), first knot, medians:
  | variant | planned pin v | planned pusher v | pusher force / mu m g | table friction vs motion / mu m g |
  | pin 22.6 g, run cost (w_Q 8000) | +11 mm/s | -8 | 0.000 | 0.005 |
  | 0.1 kg | +77 | +49 | 0.000 | 0.024 |
  | 0.3 kg | +185 | +84 | 0.001 | 0.019 |
  | 1 kg | +229 | +105 | 0.001 | 0.013 |
  | pin, w_Q 80 / w_Q_pos 50 (unscaled) | +0.3 | -18 | 0.000 | 0.001 |
  | pin, + Push Anything ADMM 3 / rho 3 / N 7 | +0.5 | -22 | 0.000 | 0.003 |
  | 1 kg, w_Q 80 | +72 | +34 | 0.000 | 0.020 |
  | 1 kg, + Push Anything ADMM 3 / rho 3 / N 7 | +71 | +46 | 0.000 | 0.020 |
  Exact LCP with the plan's first input: pin 0.0 mm/s in every variant. Table supplies 98-108 % of the forward force.
- => In no variant does the plan push with the pusher (force ~0 x mu m g); it either glides the object on missing
  friction (scaled cost, or any heavy object) or plans no pin motion (unscaled cost, light pin). Mass is not the
  root cause. What mass changes: heavy objects get a plan whose pusher moves FORWARD 34-105 mm/s (light pin: -8..-22,
  backing off); on hardware the impedance controller tracks that path, so the tip drives into the object and pushes
  it geometrically. Hypothesis (not tested on their system): that is how Push Anything "presses" - through the pusher
  path, not planned contact force. Caveats: pin geometry / 3 cm goals / our cost kept; not a reproduction of their
  objects or tasks.
- RETRACTED (user review): the earlier "mass magnifies the phantom forces / Push Anything works because its objects
  are 10-100x heavier / multi-object failure = light-pin dead zone" story (11-19 .. 11-23 answers) - not supported:
  a 1 kg object gets the same ~1-2 % table friction. Mass only changes the planned pusher PATH (and that turns
  out to be what matters: see the DAIRLab Push-T entry above).
- Figure docs/figures/propulsion_artefact.png (scripts/real/propulsion_plot.py on a --dump of 60 plans): one plan's
  pin velocity (plan 11 -> 1 mm/s vs exact physics 0), its forces (pusher ~2 mN, table ~2-3 mN vs -102 mN of
  required sliding friction), and the friction ratio over all plans (median 0.005).

### 2026-11-23 propulsion artefact quantified: the plan's pin slides with 0.5 % of the table friction (src-40132)
- scripts/real/propulsion_budget.py: logged robot states replayed through the run's planner config (reproduces the
  logged plans: pin travel over the horizon 5.5 vs 5.4 mm), final-QP lam split by contact type with the frozen LCS:
  dv_pin = [(A - I) x + B u + d]_v + D_v,pusher lam_pusher + D_v,table lam_table (residual 4e-8 m/s, exact); F = m dv / dt.
- 120 plans (1216 p5, 1257 p4, 1335 p7, 1549 p1 / p3), along the goal direction, medians:
  | | pusher force | table force | pin velocity after knot 1 |
  | plan, first knot | +0.000 N | +0.003 N (p90 +0.027; toward the goal in 83 % of plans) | +11.6 mm/s |
  | exact LCP, same input | +0.000 | -0.000 | 0.0 |
  On knots where the planned pin slides (> 1 mm/s): table friction against the motion = 0.005 x mu m g (p90 0.04;
  physics 1.0), table normal = 1.000 m g (correct).
- => The artefact is a missing kinetic friction: the table carries the pin's weight but its friction edges are
  balanced (zero net tangential force), which violates lam_j eta_j = 0 on the edges facing the motion. Plan vs physics
  difference = +0.995 mu m g = ~0.10 N along the pin's motion, i.e. ~5x the plan's typical pusher force (0.02 N). A
  ~0.003 N nudge at knot 0 then gives 11.6 mm/s because nothing brakes it (static friction would hold to 0.10 N).

### 2026-11-23 planned horizons vs actual (robot logs): plans predict ~5 mm pin travel per 0.9 s, the pin does ~0.1 mm (src-40132)
- scripts/real/plan_vs_actual.py: every C3 plan's logged horizon (dash.jsonl "plan": pin pose + pusher xy per knot,
  13 knots x 0.075 s) vs the tracked pin / measured tip at the same times; C3 plans with the tip <= 6 mm from the pin.
  Figures: docs/figures/plan_vs_actual_1216_p5.png (40-50 s), plan_vs_actual_1549_p3.png (16-32 s).
  | runs | plans | planned pin / 0.9 s | actual pin | planned tip | actual tip | plans > 2 mm pin, actual < 1 mm |
  | 1216 / 1257 / 1335 (ff off) | 2171 | 5.35 mm | 0.08 | 2.64 | 0.15 | 97 % -> 83 % |
  | 1549 (ff-adapt) | 457 | 4.80 | 0.19 | 3.48 | 0.28 | 96 % -> 74 % |
  (medians along pin -> goal). Direction agreement planned vs actual pin (both > 1 mm): median cos 0.25 / 0.45.
- Mechanism: (1) planned pin travel > planned pusher travel (5.4 vs 2.6 mm): the pin outruns the pusher = phantom table
  forces (as finalqp_consist.py). Bias is systematic (same direction, every plan), MPC re-anchors to the measured pin each
  solve, so the error never accumulates but the plan's progress is never realised ("waterfall" in the figures).
  (2) Only the first ~170 ms of each plan runs; consecutive plans disagree, so near the pin the set-point travels
  forward / back 454 / 331 mm (1216), 110 / 119 (1335), 201 / 181 (1549): 10-30 % net. Checked a stale-start artefact
  (new plan from the tip 170 ms ago): not systematic (set-point change in the 120 ms after arrival median -0.01 mm,
  pull-back > 0.3 mm in 26-32 % of cycles, similar share forward).
- Open: plan start vs measured tip differs by median 1.8-2.1 mm (frame / tool correction, cf. the 1.7-2.2 mm
  free-space offset in llc_chain) -> contact geometry in the planner may be off by the size of the hover question;
  1549 push 3: pin track y jumps ~2 mm in step with the tip motion (occlusion artefact?).
- Zoomed snapshots (plan_vs_actual.py --snapshots 8; docs/figures/plan_snap_1216_p5.png, plan_snap_1549_p3.png): pin
  outline now / planned after 0.9 s / actual after 0.9 s, tip circle, planned and actual pusher path. Every plan shifts
  the whole pin ~4-5 mm toward the goal while its pusher moves only 1-3 mm, often ALONG the pin edge or away from the
  goal direction (1549: pusher down, pin planned up-left) -> no pushing contact can produce that motion. The measured
  tip circle overlaps the tracked pin outline by ~2-4 mm in most snapshots (impossible at push height if both
  estimates were right) = the plan-vs-tip offset / hover question, visible.
- First executed step only (each plan from knot 0 until the next plan arrives, ~165 ms), velocity toward the goal,
  median: pusher planned 0.5 / tip actual 0.4 mm/s (1549: 1.5 / 0.9) = execution follows; pin planned 10.3 / actual
  0.0 mm/s (1549: 9.2 / 0.6). Not a "horizon not reached" effect: the plan's first step already predicts the pin moving
  ~10 mm/s with a pusher that is nearly still.


### 2026-11-23 final-QP x1000 (final_augmented_cost) does not reach the table contacts, in DAIRLab or our port (src-40132)
- Q: does Push Anything's final QP (final_augmented_cost_contact_scaling 1000, indices [0, 1, 2, 3]) suppress the phantom
  table forces that our runs showed? Code check: our port (c3plus.py final QP, C3Options.final_scaling 1000 /
  final_idx (0..3), default since the 11-09 port) = DAIRLab c3_plus.cc AddAugmentedCost; no robot run overrode it
  (1549 args; 1214 used defaults). lam 0-3 = the FIRST contact pair x 4 cone edges = pusher-object in both (ours:
  lcs.py ee pair first; DAIRLab: resolve_contacts_to_lists [0, 1, 12, ...], type 1 = EE-object mu 0.42 -> 1 contact,
  num_friction_directions 2). Object-ground contacts get only the ordinary G (x27 after 3 rounds at rho 3) in both.
- Executed path: runner Command uses plan["X"] = final-QP states (controller.py 683); DAIRLab's half step rebuilds x
  from the final QP's own x, u, lam = the same states. => no hidden difference here; matches the 11-19 pyc3 test.
- Unchecked side difference: DAIRLab's type-2 group lists 12 contacts (object-ground?) vs our 3 support points per pin.
- Measured (scripts/sim/multi_pin/finalqp_consist.py, 1345 push-1 start, single pin, pusher at contact, N 12): the
  final QP's max lam*eta: pusher pair 9e-4 -> 5e-6 (ADMM 3) and 2e-4 -> 5e-7 (ADMM 8) with x1000; ground pairs 0.42
  (ADMM 3) / 0.16 (ADMM 8) with or without it, eta < 0 there (violated). Plan pin travel +12.3 mm (ADMM 3) / +5.3 mm
  (ADMM 8) vs 0.00 mm when the plan's own inputs are rolled out through the same frozen LCS with the exact LCP; the
  x1000 changes neither. Pusher force sum 0.006-0.016 N (< mu m g 0.10 N). (Runner executes X positions, not U:
  11-21 15:00 caveat.)

### 2026-11-23 is the pin stall an LLC problem? Plan -> set-point -> tip chain on robot logs: no, the plan stands still (src-40132)
- Interface: C3+ -> runner sends pose + twist set-points (+ optional ff wrench) to the impedance LLC; no accelerations
  (F = K (x_d - x) + D (v_d - v) + ff, K 2500). scripts/real/llc_chain.py, C3 mode, tip <= 6 mm from the tracked pin,
  pin static = < 3 mm in 3 s; runs 1216/1257/1335 (ff off) + 1549 (ff-adapt), 0.05 s samples, along pin -> goal:
  | | plan v | tip v | plan gap to outline | tip gap |
  | ff off, pin static (3886) | 0.31 mm/s | 0.22 | -0.63 mm | -1.00 |
  | ff off, pin moving (1978) | 0.64 | 0.34 | -0.09 | +0.23 |
  | ff on, pin static (850) | 1.23 | 0.43 | -0.07 | +1.28 |
  | ff on, pin moving (328) | 2.57 | 2.22 | +0.31 | +0.52 |
  set-point == plan in all samples (no guard edits). The tip follows the plan's velocity; in stalls the PLAN barely
  advances (p10 / p90 +-5 mm/s jitter around ~0) and parks the tip at the believed outline (-0.6 mm). The force that
  would move the pin (pin mu m g 0.1 N + arm residual ~0.8 N) = 0.04-0.4 mm of spring at K 2500, below perception
  accuracy (tracker 0.7 mm, tool 3-7 mm) -> a position plan cannot specify it; that is why it shows up as "force".
- NOT checked: LLC torque / commanded wrench (not logged in pin runs); sp vs measured tip has a 1.7-2.2 mm free-space
  static offset (frame correction dp / tool offset confound) -> sub-mm LLC tracking error unresolved. Clean check =
  FK(q) vs commanded TCP in the robot frame, or log the controller's error / wrench on the next run.
- Accelerations / LLC bandwidth (200 Hz rec.npy, set-point vs measured tip; derivatives cancel the frame offset):
  1216 push 5, 34-56 s: tip within ~1 mm of the plan, acceleration RMS planned 0.20 / executed 0.12 m/s^2 (m_pin x a
  = 4.5 mN, irrelevant vs the 0.1 N pin friction). Planned -> executed velocity gain over all C3 segments >= 10 s
  (1216 / 1257 / 1335): 1.02 at 0.2 Hz, 0.92 at 1 Hz, 0.60 at 3 Hz, 0.25 at 6 Hz. 69 % of the plan's velocity power is
  above 1 Hz, peak at ~5.8 Hz = the replan rate (zero-mean jitter); the net push is low-frequency, where the LLC tracks.

### 2026-11-23 ~16:10 robot pinpush_1607 with the cma1 robot-safe candidate: too short to judge; abort = descent onto the pin top (src-f1)
- Command (as RUN, from the logged args): 1549 + --ffa up=2.5 --ffa v_hi=0.025, cp.c3_to_repos_frac_POS=0.9 (NOT the
  learned pose-phase cp.c3_to_repos_frac=0.9; cma1 moved the _pos one DOWN, 0.7 -> 0.56), cp.repos_to_repos_frac_pos=0.9,
  cp.progress_loops=48 (8.2 s at 0.17 s replanning), --ff-max 5 (default), tool_1555. So not exactly the candidate.
- 3 pushes: (1) graspable 12.4 s; (2) neighbour stop 12.8 s after ff sat at the 5 N ceiling with the pin static (jam,
  f_ext ~2 N); (3) ABORT external force 8.2 N > 8 N. Pooled stall 46 % (23 s near; 1549: 49 %, 72 s) -> no conclusion.
- Abort mechanism (push_3 traj): repos -> C3 switch while the tip was still ~22 mm high (ee_z_close allows C3 below
  z_push + 10 mm = 18 mm, plus latency); the C3 plan then moved the tip down AND sideways (~2 mm per 50 ms) and it
  landed on the pushed pin's end (tip 16 mm from the tracked pin centre along a 39 mm pin; tip z 10.2 mm = pin top) ->
  f_ext z -10.2 N. Force adaptation was 0 N at that moment: NOT the learned faster ramp. Contributing: the pin track
  flickered between two poses ~7 mm apart (x 404 <-> 410 mm) right before.
- Later folders pinpush_1620-1652 are not from this session.

### 2026-11-23 ~14:40 CMA-ES cma1 + held-out eval: modest REAL gain in the env, partly from tight clearances (src-f1)
- 30 gens (lam 16, 8 scenes): per-gen 'candidate mean - default' noisy (+-20), sigma never shrank (0.15 -> 0.26).
- eval_theta.py (paired, same scenes / plant draws; held-out 2 scans x 32 seeds, train 27 scans x 4), cost diff vs
  default [95 % bootstrap CI], success:
  | theta | held-out | succ | train | succ |
  | default | - | 69 % | - | 64 % |
  | final mean | -7.3 [-14.6, +0.7] | 77 % | -11.4 [-17.9, -5.1] | 76 % |
  | final mean, clearances 10 / 8 mm | -5.5 [-12.4, +2.5] | 73 % | -6.1 [-12.4, 0.0] | 69 % |
  | best gen 11 | -10.6 [-18.0, -2.8] | 81 % | -6.1 [-11.2, -0.6] | 69 % |
  | best gen 6 | -9.4 [-17.7, -1.0] | 78 % | -7.2 [-13.8, -0.6] | 70 % |
  | best gen 7 | -9.0 [-17.6, +0.1] | 77 % | -6.3 [-12.4, 0.0] | 69 % |
- Consistent in all winners: ForceAdapt up 1.9-3.0 N/s (default 0.5), v_hi 23-30 mm/s (10); c3_to_repos_frac 0.85-0.95
  (0.6); repos_to_repos_frac(_pos) 0.9-0.95 (0.7); progress window 6-9 s (12.8); sample_clearance 3 mm (= lower bound)
  and small buffer -> about half the gain; with robot-safe 10 / 8 mm clearances not significant.
- Caveats: held-out = 2 scans; 'best of gen' picked on training scenes (best of 3 reported); env stalls ~14 points more
  than Isaac without adaptation. My mid-run prediction 'no significant gain' was too pessimistic.
- Next: robot-safe candidate (clearances 10 / 8 mm + the consistent ForceAdapt / commitment / progress-window values),
  env check, then Isaac A/B vs PDGffa. Waiting: src-40132's nm1 Isaac batch (3 instances, ~5 h from 14:33) occupies the
  machine; no heavy runs alongside it.

### 2026-11-23 CMA-ES run cma1 started on the Isaac-calibrated env (user: option A) (src-f1)
- User accepted the calibration with the bias labelled: env stall share without adaptation ~14 points above Isaac (85 vs
  71 %); all other metrics within thresholds on fit and held-out. Plant f_s 1.4 N, m_ee 1.5 kg (randomized f_s 1.0-1.8).
- cma_theta.py --out ~/ci_mpc_runs/rl/cma1 --gens 30 --lam 16 --scenes 8 --calib isaac_calib.json (robot stack: ff-adapt
  on, robot stop rules, clutter-aware, 0.2 s replanning, tool offset / perception randomized). Log ~/ci_mpc_runs/rl/cma1.out.
- Before any use: held-out evaluation (scans 1549 / 1335) of best / mean theta vs default, then Isaac confirmation.

### 2026-11-23 ~00:00 calibration refinement: stall-off bias is structural (82-89 % vs 71 %); CMA not started (src-f1)
- f_s 1.2: stall off 82/71, reached off 86/55, gain +10/+27; f_s 1.6: 89/71, 49/55, gain +45/+27; f_s 1.4 m_ee 3.0:
  85/71, 65/55, gain +31/+27 (all other metrics within thresholds). Best stays f_s 1.4 m_ee 1.5 (loss 0.63).
- No f_s / m_ee brings stall-off within 10 points without breaking reached-off or the ff gain (f_s 0.8: 75 % but
  reached 90 %, gain +8): the env holds the tip still next to an unmoving pin ~11-18 points more often than Isaac
  without adaptation. Everything else (reached, progress, ff-on stall / reached, ff gain) matches on fit and held-out.
- Waiting for the user's decision (accept with the bias labelled, or search for the missing mechanism first).

### 2026-11-22 ~22:00 Isaac calibration round 1: near pass, stall-off 14 points high; refinement running (src-f1)
- isaac_calib --fs-only (m_ee 1.5), env/Isaac on fit scenes 0-7 (98 pushes):
  f_s 0.8: stall off 75/71, reached off 90/55, stall on 43/50, reached on 98/82, ff gain +8/+27 (fail)
  f_s 1.4: stall off 85/71, reached off 69/55, progress 24/25, stall on 50/50, reached on 94/82, gain +24/+27 -> fails
           ONLY stall-off (14 > 10 points); held-out (scenes 8-10): stall off 82/57 (Isaac 8 pushes), reached off
           50/62, stall on 48/46, reached on 93/93, gain +43/+31
  f_s 2.0: stall off 92/71, reached off 10/55 (fail)
- f_s trades stall-off against reached-off; Isaac's own fit vs held-out stall-off differ by 14 points (71 vs 57 %),
  the held-out ff-off check rests on 8 pushes. CMA not started (pre-set rule).
- Refinement chain running (chain_calib_cma_r2.sh): f_s 1.2 / 1.6 at m_ee 1.5, f_s 1.4 at m_ee 3.0; CMA-ES starts only
  on a strict pass. Log ~/ci_mpc_runs/rl/chain_r2.out.

### 2026-11-22 ~20:30 RL env plant fixed (LCS pin contact + tracked tip height); calibration -> CMA-ES chain running (src-f1)
- User chose: fix the env plant before RL. Two changes in scripts/rl/push_env.py:
  1. plant="lcs" (default): pin-tip-table contact by the validated quasi-dynamic LCS (exact LCP, rebuilt every 10 ms;
     arm tip motion = commanded pusher displacement, contact force = arm reaction; neighbours add mu m g each).
  2. Tip height is a state (set-point z at 0.05 m/s, contact only below 12 mm). ROOT CAUSE of the 0 % reached: the env
     reset z to z_push at every replan, so each repositioning plan restarted its lift and the tip never moved sideways
     (C3+ parked in repos mode; debug PDGc8d1p64/s4 push 0).
- 4 Isaac pushes that reached in 18-34 s: ff off progress 18-24 of 25 mm (1/4 reached in 60 s), ff on 4/4 reached
  (21-51 s); old QSPin plant with the z fix: pins shoved 59-72 mm, progress -12..-18 mm -> LCS plant kept.
- Running: ~/ci_mpc_runs/rl/chain_calib_cma.sh -> isaac_calib --fs-only (f_s 0.8 / 1.4 / 2.0 N, all 121 pushes, fit
  scenes 0-7, held-out 8-10, pre-set thresholds) and ONLY IF fit AND held-out pass: cma_theta (30 gens, lam 16,
  8 scenes, plant centred on the fit). Log ~/ci_mpc_runs/rl/chain.out. Note: the robot-scan training scenes look easy
  (graspable in 3-7 s in a smoke) -> check that generations separate candidates.

### 2026-11-22 ~19:20 RL env vs Isaac (121 qd2 pushes): calibration FAILS structurally; RL not started (src-f1)
- scripts/rl/isaac_calib.py: replay every Isaac push (PDGc8d1p64 ff off, PDGffa ff on) in push_env from the same pin
  poses / pushed pin / target / tip start, Isaac settings (target or 90 s, no graspable / neighbour stop, not
  clutter-aware, buffer 15 / clearance 12 mm, all faces, perception 0.7 mm / 1 deg / 50 ms / 9 Hz, replan 0.1 s +
  0.08 s solve, no tool offset). Isaac targets: stall 69 % / 49 % (ff off / on; robot 60-71 / 49-54 %), reached 56 % /
  84 %, progress median 25 mm.
- Smoke (f_s 1.4 N, m_ee 1.5 kg), fit scenes 0-7: env reached 0 % / 6 %, progress 2 mm, stall 41 % / 21 % -> fail;
  held-out the same. 37 min per setting (90 s episodes at 0.1 s replanning).
- Debug, 4 Isaac pushes that reached in 18-34 s: Isaac settings: env contact only 0-5 s in 40 s, pin 0-20 mm, never at
  target. Robot-replay settings / 0.2 s replanning: pins shoved 69-140 mm, often AWAY from the target (progress -9 to
  -92 mm); best case +21 of 26 mm. The env's pin (kinematic QSPin + penalty contact) slides / rotates off far too freely
  compared with Isaac's rigid-body pin: a model-structure gap, not a friction / mass parameter -> a 2-D grid cannot pass.
- Not trained on it. Options: (b) replace the env pin plant by the validated quasi-dynamic LCS physics (exact LCP,
  re-linearized each step: tip force = mu m g, table normal = m g, off-centre pushes rotate) + the impedance / stiction
  pusher, re-run isaac_calib; (a) policy search directly in Isaac on a reduced parameter set (4 instances, ~20 min per
  scene run -> hours per generation).

### 2026-11-21 ~16:40 Isaac A/B qd2: quasi-dynamic C3+ LOSES; force adaptation (5 N) wins again; baseline reproduces (src-f1)
- ~/ci_mpc_runs/isaac_c3plus/qd2, PDG pin declutter scenes 0-10, 33/33 runs ok (first attempt qd1 discarded: candidate
  pool fell back to serial in every config, fixed in ebd2f0c):
  | config | graspable | scenes all graspable | pushes (reached) | sim s median / total |
  | PDGc8d1p64 (base) | 61/69 | 7/11 | 57 (32, 56 %) | 388 / 3995 |
  | **PDGffa** (5 N ceiling) | **64/69** | **9/11** | 64 (54, **84 %**) | **325 / 3452** |
  | PDGqd (quasi_dynamic, ADMM 8) | 59/69 | 6/11 | 72 (33, 46 %) | 561 / 5221 |
- Base identical to ffa1 (61/69, 7/11) -> scene results reproducible. ffa at 5 N vs 3 N (ffa1, other run): 64 vs 62/69,
  9/11 both, reached 84 vs 80 %, but 64 vs 49 pushes and 3452 vs 2727 s total -> no clear gain from the higher ceiling.
- qd loses scenes 3, 5, 7 vs base and is the slowest (more pushes, fewer reached): consistent with the push_env A/B
  (qd8 tie, qd3 worse). The quasi-dynamic planner model is NOT the root fix in closed loop; offline single-solve gains
  came from a force-rollout metric the runner does not execute (15:00 entry). Kept opt-in, default off.
- Status: force adaptation stays the best Isaac config (2 A/Bs). Principled follow-ups: offset-free MPC (feed the
  observed-resistance estimate into C3+'s model) or LLC friction compensation; the 16:00 log check shows ff-off stalls
  are a command that does not press, not tracking error.

### 2026-11-21 ~16:00 would Franka's position controller as LLC fix the stall? No: the command does not press (src-f1)
- Robot logs, stalled near-pin samples (C3 mode, tip <= 6 mm from the tracked pin, pin < 3 mm in 3 s), perceived frame:
  ff off (1216/1257/1335, 205 s): set-point minus measured tip ALONG the tip -> pin direction median -0.07 mm (p10 -1.44,
  p90 +1.92) = spring force -0.17 N at K 2500 (push_gains_Dhalf.yaml); sideways 0.93 mm, vertical +0.44 mm. Commanded
  tip inside the pin outline 59 % of stalled time, >= 1 mm outside 27 %; commanded / measured gap both -0.3 mm median.
  ff-adapt on (1549, 35 s): set-point 1.04 mm ahead toward the pin (2.6 N spring) + ff, still static (real resistance).
  |f_ext| 1.9 / 2.3 N = at the estimator noise floor, uninformative.
- => With ff off the tip TRACKS its set-point along the push direction; the planner commands the tip to REST at the
  (believed) pin outline, not to press into it. A stiffer / position LLC removes tracking error that is not there and
  would hold the tip at the same spot. Corrects the earlier "arm friction holds the tip back" story for ff-off stalls:
  not supported along the push direction. The tip sits ~0.3 mm into the believed outline while the pin does not move
  -> real contact is below the perception accuracy (tracker 0.7 mm, tool offset): what moves pins is commanding a press
  (ff-adapt does that with force, independent of mm errors). Position control (stiff, no compliance) would make that
  press depend on the same mm errors and turn a jam or a z error into a force spike.

### 2026-11-21 ~15:30 replay calibration metric fixed: pooled time-weighted stall share, run-stratified split (src-f1)
- scripts/rl/replay_calib.py: static share = sum(static time) / sum(near-pin time) per ff setting (the per-push median
  swung 0 % vs 64 % on the robot side alone because short pushes count as 0 %); fit / held-out = every 3rd push within
  each run. Robot side: all 60 % ff-off (18 pushes, 341 s near) / 49 % ff-on (12 pushes, 72 s); fit 57 / 23 %,
  held-out 70 / 65 %. ff-on has too little near-pin time: fit vs held-out differ by 42 points (> the 10-point
  threshold) -> ff-on judged against the pooled 49 % with a bootstrap CI, not held-out pass / fail; a tight ff-on check
  needs more robot runs. Env grid NOT run yet (32 cores; waits for the Isaac qd1 A/B).

### 2026-11-21 ~15:00 closed-loop A/B on all 30 logged push starts: quasi-dynamic does NOT beat the current stack (src-f1)
- scripts/rl/qd_ab.py: every logged robot push (1216/1257/1335/1549) as a full C3+ episode in push_env (impedance +
  1.4 N arm stiction + pin sliding + neighbour resistance + tracker noise / latency + 0.2 s solve latency + random 5 mm
  tool offset), 2 seeds, common random numbers; controller._rollout_cost tracks the planned pusher path when
  quasi_dynamic (u = target - position); robot stack = ADMM 8 (1549 args), not 3 as I had said.
- 10 / 60 episodes trivial (every setting graspable < 1.5 s). On the 50 that need pushing:
    dyn8 (current) 56 % success, progress median 5.2 mm, neighbour stop 22 %
    dyn8 + force adapt 54 %, 4.8 mm, 22 %       dyn3 46 %, 0.9 mm, 32 %
    qd3 36 %, 0.4 mm (mean -4.3), 42 %           qd8 58 %, 5.0 mm, 20 %   (qd8 vs dyn8 paired: 5 wins / 4 losses = tie)
- Correction of the offline story: the 'true rollout' (13:30 / 14:30 entries) fed the plan's FORCES through the model,
  but the runner executes the plan's PUSHER POSITIONS with impedance; a dynamic plan with fake pin motion still moves
  its tip forward, and tracking that path pushes the pin. So "dynamic plans move the pin 0 mm" does not hold for
  execution, and qd3 (best offline) is the worst closed loop (more neighbour stops, pushes off-direction).
- The env also shows no force-adaptation gain (Isaac: ffa clearly better; robot 1549: static 54 % vs 64-71 %): the
  plant does not reproduce the robot's stall (dyn8 static 32 % vs robot 64-71 %), so it cannot judge force-scale
  fixes. Arbiter for both = Isaac (real controller + identified joint friction, reproduced the stall).
- Kept opt-in (default off): PlannerParams.quasi_dynamic, the matching rollout branch, push_env planner=.

### 2026-11-21 ~14:30 warm start locks the contact mode (user's math, confirmed); cold ADMM 3 on the quasi-dynamic model pushes (src-f1)
- Why (user): per contact the complementarity set is {lam=0, eta>=0} U {eta=0, lam>=0}; the branches meet only at (0,0).
  Cold start delta = w = 0 sits on that intersection -> the first QP is a mode-free relaxation and the projection picks
  the mode from the cost. A warm start puts delta on one branch (w carrying its dual) and G grows x rho_scale per round,
  so z + w never crosses the switching line eta sqrt(u_eta) = lam sqrt(u_lam): the mode is kept.
- Measured (scripts/sim/multi_pin/qd_sticky.py, quasi-dynamic, single pin): push-seeded contact share = 1.0 in EVERY
  round for goal ahead, behind AND sideways; cold leaves contact when the goal is behind (0.83 -> 0.33 -> 0).
  => no seeding, not even as a candidate. Cold start stays (= DAIRLab).
- Cold start on the quasi-dynamic model with Push Anything's early termination: ADMM 3, rho 1.73: plan +20.2 / TRUE
  +16.1 mm, true cost 5775 (best of all runs, better than the 3 cm/s seed push 6995). More rounds drift to no contact
  (ADMM 8: true +1.5 mm, 10912; ADMM 32: 0 mm) -> early termination is load-bearing. Dynamic model, cold, ADMM 3 / 8,
  rho 3 / 1.73: TRUE pin 0.0 mm in all (plans +5..+24.5 mm are fake) -> the model change is needed.
- Not fixed: pin + neighbour in ONE LCS (Push Anything multi-object), quasi-dynamic, cold ADMM 3: plan neighbour 11-21 mm
  phantom, true pin +0..+2.5 mm. The pin stack keeps single-object C3+ (neighbours via the high-level plan).
- Next: quasi-dynamic + cold ADMM 3 single-object on many push starts (logged robot pushes) vs the dynamic model,
  true-rollout progress; then SamplingC3 integration behind an option; e2e / Isaac.

### 2026-11-21 ~14:00 literature + code check: cold-start ADMM in C3 / C3+ (user: don't hallucinate) (src-f1)
- DAIRLab C3::Solve (~/ext/c3 core/c3.cc 312-317) starts delta = 0, w = 0 on EVERY solve (our port too: controller.py
  never passes warm). Their warm_start flag (c3_options.h, default true; Push Anything yaml: false) only seeds the OSQP
  initial guess of each QP from the time-shifted previous solve (c3.cc 396-411) -> speed only, convex QP, same answer.
- Papers: C3 (arXiv 2304.11259 §VI): "one might easily warm-start C3 ... to demonstrate that the algorithm can reliably
  discover trajectories in real-time from scratch, we explicitly do not provide such a warm-start" (+ time-based EE
  bias heuristic). Venkatesh/Bianchini 2025 (2505.13350): C3 is local, "may fundamentally struggle to escape local
  minima"; their answer = EE-position sampling as global seeds + hysteresis + progress rule against 'inefficiency'
  (leaving contact when poised) and 'ineffectiveness' (staying in contact without progress). Push Anything
  (2510.19974): no statement on warm/cold start; ADMM 3 with early termination, final QP after the projection.
- No paper states cold start is used to avoid locking into push / no-push; that rationale is not in these sources.
  But the risk is real: a seed carried from the previous plan would lock in a mode, the 'ineffectiveness' failure.
- => Revised plan: keep the cold-start ADMM (as DAIRLab). Do NOT carry the previous plan. Add the push primitive only as
  one extra CANDIDATE, rebuilt from the current state each solve and scored with the same cost against the cold
  candidates (existing hysteresis / progress rules unchanged). Related work: sampling contact modes, cited by Venkatesh.

### 2026-11-21 ~13:30 quasi-dynamic C3+ model: physics right, plans honest, neighbour phantom gone; needs a mode seed (src-f1)
- lcs.py PlannerParams.quasi_dynamic (default off; Pang et al. T-RO 2023 eq. 2): pusher impedance K (dt v - u) = J^T lam,
  u = commanded displacement per step; objects (eps/dt) M v = f_g + J^T lam, no velocity carried. Offline only.
- Physics (qd_physics.py, re-linearized exact LCP): no motion before contact, pin follows the pusher (3 cm/s: pin 17.9 mm
  over 0.9 s, off-centre push -> sideways + 54 deg rotation), tip force 0.08 N ~ mu m g, table normal 0.222 N = m g,
  no penetration / runaway; insensitive to K 300-3000, eps 0.1-10.
- C3+ cold start on it (qd_plan.py): converged (viol 3.6e-6, ADMM 32) plan still commands ~0.5 mm, pin 0; R x1e2..1e6
  no effect. True cost (qd_warm.py): constant 3 cm/s push 6995 vs C3+ plan 11705 -> ADMM is in a LOCAL minimum
  (no-contact mode), the cost wants the push.
- Push-seeded warm start (delta from the exact rollout of the 3 cm/s push): single pin plan +16.5 / true +14.8 mm (ADMM 8),
  +10.8 / +10.6 (ADMM 32), true cost 7650 / 9264; pin + neighbour +19.6 / +15.6 and +18.2 / +15.7 mm, neighbour 0.0 mm
  in plan AND rollout, QP ok at 32 rounds (cold: QP fails). Dynamic model with the same seed: the best constant force
  already costs 118960 (runaway), plans dishonest (93.7 planned vs 7.5 true), QP fails at 32.
- => Root = TWO things: (1) dynamic model has no good push for a 22 g pin -> quasi-dynamic fixes it (honest plans, no
  phantom neighbour); (2) C3+'s ADMM is local and cold-starts in no-contact -> needs a contact-mode seed (MPC warm start
  from the previous plan + a push primitive toward the goal for the first solve). ADMM still drifts from the seed
  (seed 6995 better than every result) -> also score the seed itself among the candidates.
- Next: SamplingC3 integration behind options (model + seed + displacement-scaled bounds), runner sends planned pusher
  positions, then e2e / Isaac A/B vs the current stack.

### 2026-11-21 ~12:30 per-contact LCS scaling does NOT fix C3+ on light pins; root = dynamic model of a 22 g body (src-f1)
- Hypothesis (user: tackle the root, not patches): C3+'s light-pin failure (single pin: ~0.02 N plans; + neighbour:
  unconverged, phantom motion; identical in DAIRLab pyc3, 11-19) is conditioning from ONE scalar LCS scale
  s = ||A||/||D||. Test (scripts/sim/multi_pin/scale_pair_test.py, 1345 push-1 start, N 12): C3Options.scale_vec
  (per-pair: norm rule, E-row balance, x0.1 / x10 on ground or pusher pairs), ADMM 8 and 16.
- Result, refuted. Single pin, ADMM 8: every scaling plans +4.7..+5.4 mm with |u_xy| 0.013-0.015 N (x10 on ground:
  +29.5 mm planned). ADMM 16 (more converged): ALL scalings plan ~0 mm, |u_xy| 0.005 N. Pin + neighbour, ADMM 8: pin
  -2.7..-4.4 mm (backwards), neighbour 7.7-10.3 mm phantom for all scalings; ADMM 16: QP fails for 6/7 scalings.
- Mechanism (exact-LCP rollout of the same frozen LCS, pusher hold force u_z 0.559 N from the plan): the pin breaks
  away at 0.08-0.10 N (= mu m g 0.102 N); above it the dynamic model runs away (0.12 N -> 179 mm, 0.20 N -> 531 mm in
  0.9 s, no damping on a 22 g body). The plan's 0.016 N (one knot, then ~0) is 6x below its OWN model's breakaway: the
  planned +5 mm is pure ADMM relaxation; true rollout of the plan's inputs = 0.0 mm. Converged, C3+ answers "don't
  push": force -> motion is a step (stuck below mu m g, runaway above), the linearization at rest has zero gradient,
  no force in the QP's local model moves the pin a few mm. Scaling cannot change that; it is the model, not numerics.
  (Side note: in the frozen LCS the pusher passes the pin 6-15 mm at 0.02-0.05 N without moving it: frozen pusher
  pair geometry, not investigated.)
- => Root fix = quasi-static planar pushing model for C3+ (pin velocity follows pusher motion via a limit surface,
  no inertia / free-fall / runaway), not scaling. Same mechanism plausibly explains the multi-object divergence
  (two step-like bodies). scale_vec kept opt-in (default None = C3's scalar rule) only to rerun this test.

### 2026-11-20 ~20:30 Isaac A/B: force adaptation WINS (-44 % sim time, 80 vs 49 % pushes reached); safety checks lose (src-f1)
- ~/ci_mpc_runs/isaac_c3plus/ffa1, PDG pin declutter scenes 0-10 (PDGsafe 10/11 at the time of writing):
  | config | graspable | scenes all graspable | pushes (reached) | repos / push | sim s median / total |
  | PDGc8d1p64 (base) | 61/69 | 7/11 | 65 (32, 49 %) | 7.0 | 414 / 4858 |
  | **PDGffa** (--ff-adapt on) | **62/69** | **9/11** | **49 (39, 80 %)** | **5.5** | **262 / 2727** |
  | PDGsafe (--conv-gate on --away-stop 0.02) | 52/61 | 6/10 | 59 (18, 31 %) | 6.6 | 392 / 4400 |
  ff reached the 3 N clip in every scene. Scene 2 ffa ended 3/7 = planner dead end ("no valid push": overlap /
  tool access / path), all 3 pushes reached. Robot pinpush_1549 agreed (safe, fewer stalls).
- Verdict: --ff-adapt is the keeper (default candidate after one more robot run). --conv-gate / --away-stop: holding on
  unconverged plans costs progress (away stop fired only 3x) -> stay off; revisit only if rogue pushes recur.
- RL prep (this evening): scripts/rl/push_env.py (force-level pusher: impedance + arm stiction + ff, pin moves only
  above its table friction -- the e2e sim's QSPin is kinematic and can never stall), scripts/rl/cma_theta.py (level-1
  CMA-ES over 15 decision parameters), docs/research/rl_switching_env.md (design from prior work),
  docs/research/batched_c3plus_gpu.md (GPU C3+: ~4-7 d). Smoke (1549 scene): near-pin static 37 % ffa off vs 3.5 % on;
  ~0.9 s per C3+ decision per core -> ~600 episodes/h on 32 cores, a 30-generation CMA run ~6-7 h. Next: calibrate the
  env against robot statistics, then the CMA run (with --ff-adapt in the loop).

### 2026-11-20 ~16:30 robot pinpush_1549 with --ff-adapt on: 8/8 graspable (final scan), safe; stalls only modestly lower (src-f1)
- Isaac A/B ffa1 was stopped for this run after scene 0 only: baseline 6 pushes (2 reached) 504 s sim, ff-adapt 4 pushes
  (4 reached) 244 s, safety checks 4 pushes (2 reached) 309 s; all 5/5 graspable. One scene = no verdict.
- Fake-robot plumbing check (src-e1, 0ede59e): pass (ff only in C3 contact, |ff| <= 3.00 N, 0 in repos / holds).
- pinpush_1549 (session_20261120_154923): 14 pushes, 8/8 graspable confirmed by the final scan; no force abort, no
  rogue push. Near-pin static share 54 % (1257 71 %, 1335 64 %, 1359 integral 44 %), pin speed when moving 2.8 mm/s
  (similar), peak |F| median 3.0 / max 4.2 N (1359: 5.2), applied ff in contact median 0.27 N, > 2.5 N only 10 % ->
  the adaptation mostly stayed low (unlike the fake, where it saturated).
- Push 3 (47.5 s): ff ramped to the 3 N clip three times with C3+'s contact gap ~0.7 mm, yet the pin stayed within
  ~3 mm. Tip offset past the set-point along ff under > 2 N: median 0.14 mm vs 1.11 mm for a free tip (ratio 0.13, but
  p25-p75 -1.4..+1.6 mm with the moving set-point) -> something resisted >= 3 N (pin jammed / contact geometry);
  inconclusive. Pushes 1, 3, 4 were the same pin (repeat after neighbour stops, open item).
- 8 of 14 pushes ended on the neighbour guard, 5 within 0.2-0.9 s: those pins STARTED 1.7-1.9 mm from a neighbour (guard
  limit min(1.5, gap - 1 mm)) -> the planner's pushes for pins < ~5 mm from a neighbour are the biggest waste here.
- Verdict: ff-adapt is safe (no stick-slip jumps, lower peak force than the integral) with a modest stall reduction;
  not the whole story. Next: planner skips pushes the guard will stop at once (pins starting < ~5 mm unless moved away),
  neighbour-stop avoid list, tool-tip ruler check, then the Isaac A/B (resume ffa1).

### 2026-11-20 ~16:30 cost-based push stop + plan repair: both NOT landed (branch cost-stop) (src-40132)
- Cost stop (J = sum of grasp-clearance deficits, live; replaces graspable / freed / blocker / loosen stops) and plan
  repair (keep legal remaining steps, re-solve illegal ones, finish greedily; 1359's 32 s replan -> 1.1 s offline).
- e2e (line executor, 16 scenes): live 119/125 (14/16), 573 s planning | repair 116/125 (13/16), 430 s | repair + cost
  v1 96/125 (8/16): "worse than at the start" cut preparatory (loosen / blocker) steps after ~1.7 s, 21x, and the loop
  gave up after 2 "missed" | v2 (rise vs max(J0, J_plan), gain stops only for J-reducing steps) 112/125 (10/16), 47
  "worse" stops, runs hit the push cap. Repeat on new seeds (3-4 / rand 5-8): live 121/125, repair 120/125 (12/16),
  planning 769 vs 505 s (worse). Combined live 240/250 vs repair 236/250 -> repair fails the land criterion.
- Mechanism (fits src-f1's audit): stop rules can't fix pushes that barely deliver force (C3+ plans ~0.02 N vs ~0.8 N
  arm breakaway); the cost is noisier than the rule stops. Both stay on branch cost-stop; live code unchanged.
- Also: --c3-integral was a loss on the robot (1359: same first pin motion 0.4 s, force 3.2 vs 2.3 N, neighbour stops
  3/6 vs 1/7) -> removed by src-f1 (db498d3). pin_tracker relocation fix (06451f6) not involved in 1359's instant
  stops (relocate 0 in all four).

### 2026-11-20 ~15:30 PATCH AUDIT against the root causes -> ablation plan (src-f1, user-approved)
Two real problems: (1) FORCE SCALE: C3+ plans |f_xy| ~0.02 N (ideal pusher, real 22.6 g pin), the FR3 needs ~0.8 N to
move, and position-only commands make the delivered force depend on mm perception errors -> the pin stalls next to the
tip (57-76 % of contact time). (2) PERCEPTION / TRACKING error (swaps, approach drift, tool tip +-3-7 mm).
| group | patches | symptom | cause | after the force fix |
| progress / switch | progress_drop 0.1, loops 64/48/32, distance/task/seconds variants, learn-the-switch | stalls, repos dominating | 1 (the rule timed pushes that could not push) | revert toward dairlib defaults, re-check |
| reposition tuning | repos_height 0.04, buffer / sample clearance, CMA "switch earlier, lower, faster" | pushes stall | 1 (a reposition = another attempt / kick) | re-tune or revert |
| stop variants | graspable + stop_buffer + freed_by, blocker run-to-target +-8 mm / freed, plan-aware (removed), cost stop (failed) | pins land off target, blockers drift | mostly 1, partly 2 | simplify to one rule |
| C3+ costs | w_Q 8000 / w_Q_pos 5000, declutter cost, N 12, admm 8 | tuned while pins did not move | 1 | re-tune afterwards |
| timeouts / caps | 120 s, push caps, blocker timeout | runs stuck in stalls | 1 | shorten |
| execution fixes | flat push, sp-guards off, head-face start, fallback-start fix | bobbing, guard fights, wrong-side starts | real | KEEP |
| safety | neighbour guard 1.5 mm, 8 N abort, joint watchdog, track-distance abort | swaps, jams, limits | 2 / safety | KEEP |
| perception | uncertainty rescans, known-pin views, scan box merge, relocation fix | missed / mis-tracked pins | 2 | KEEP; fix approach drift |
| planner | W_LEFT, inner cost, reach map, robust final check | sequences, end-game | task | mostly KEEP (reach margin re-check) |
Why missed: the e2e sim (perfect execution, no swaps) and the fake robot (exact tracking, no arm friction) cannot show
(1); Isaac did all along (18 repos / push vs line 2.2) and we tuned its switching instead of asking why the pin did
not move. Plan: (a) fix (1) with force adaptation on observed pin motion (offline replay: k passes 0.8 N 2.3-6.3 s
into every long stall, stays ~0 on pushes that work) -> Isaac A/B -> robot; (b) then ablate the compensating groups in
Isaac one at a time back to plain defaults, keep only what still wins; (c) keep execution / safety / perception /
planner fixes; (d) push-physics changes are validated only in Isaac or on the robot, never e2e / fake alone.

### 2026-11-20 ~15:00 "tip at the pin, pin not moving": C3+ plans ~0.02 N; ff path is useless alone; C3 integral LOSES (src-f1)
- Measured on 1142/1216/1244/1257/1335 traj (C3 at push height, fresh track): tip <= 6 mm from the pin outline and pin
  static (< 3 mm net in 3 s) 57 % of the time. The Franka force estimate cannot see these forces: |F_xy| median 1.93 N
  with the tip in the air vs 2.0 N in contact -> judge contact by motion only.
- Commanded spring force toward the pin K x (set-point - tip) median ~1 N (< 1 N half the time) vs the FR3's identified
  residual breakaway 0.74-0.9 N at the tip (push_ci_mpc F_s). Position-only commands make the force depend on
  perception / tool-calibration error (2.5 N per mm at K 2500; tool length varies 3-7 mm) -> stiffer gains don't help.
- The runner never filled MpcCommand.wrench (controller F_ff_, cartesian_impedance_controller.cpp:742) -> Command.f was
  dropped. acfbbd1: log f_plan (log.jsonl / traj) + opt-in --ff-force (C3 at push height, --ff-max 3 N clip), real +
  Isaac. BUT offline on 24 logged contact states C3+ plans |f_xy| median 0.02 N, max 0.07 N (ideal frictionless pusher
  on a 22.6 g pin) -> sending it changes nothing. Kept as transport for (b) below.
- --c3-integral (controller Cartesian integral in C3 at push height; peg history 7/11 vs 0/13 deep), robot pinpush_1359
  (0/9 graspable start, harder scene): pin-static share 44 % (other runs 46-71 %), pin speed when moving 2.6 mm/s
  (unchanged), first motion unchanged at 0.4 s (src-e1), contact force median 3.2 vs 2.3 N, peak 6.2 N, and stick-slip
  breakaways: pins shot 10-18 mm in ~1-1.6 s into neighbours (4 of 7 pushes neighbour-stopped within 0.1-1.6 s; tracker
  relocation never ran -> not 06451f6). Push 7 went rogue: target +y, pin driven 9 cm in -x toward the base with C3+
  unconverged (ADMM viol median 15.2, max 177; the only unconverged pushes today, 2/7 here vs 0/34 elsewhere).
  -> LOSS, flag removed.
- Next options (no tuned offsets): (1) don't execute unconverged C3+ plans (hold / reposition when the ADMM violation is
  high; its warning already flags it), (2) stop a push whose pin moves away from its target, (3) (b) model the arm's
  residual friction in C3+'s pusher so it plans forces above breakaway, then --ff-force sends them.

### 2026-11-20 ~14:30 pinpush_1335 push 7 "box track lost" = relocation yaw gate rejected a real 80 deg spin (src-40132)
- Offline replay (scripts/real/pin_tracker_replay.py: recorded wrist videos + frame stamps, q from traj/dash, the
  tracker's refine / relocation detect / flip / yaw step): after the track jump (estimate (0.4097, -0.0764), yaw 0) the
  relocation detect found the pin 7-8 mm away in every frame, but at ~278 deg: the blocker push had spun it ~80 deg.
  The tracker's post-relocation gate (|yaw - estimate| <= 60 deg) rejected 37/38 -> 10 s without a track -> abort.
- Fix (pin_tracker.py): no yaw gate after the head-flip choice (the flip keeps the head on the estimate's side, <= 90
  deg; the 1241 180-deg flip case stays fixed). Replay: 35/38 relocations accepted (was 1/38).

### 2026-11-20 ~14:30 step back (user): the stack was diverging -> rule freeze, prune, bug fixes (src-f1 + src-e1)
- Review: 164 commits since 11-17; push_c3plus_real.py 1609 lines (+747), 103 flags; 62 ControllerParams; declutter
  +520 lines, 7 env knobs, 4 planners + 4 select modes. Real results did NOT improve with it: today 1016 7/7, 1106 9/9
  first, then 1142 8/8 (1 of 9 lost from the scan), 1216 7/8, 1244 4/9, 1257 6/9. Most patches wrap two root causes:
  C3+'s pin-scale contact execution (shank / wrong-side starts, no commitment, sliding, steering into neighbours,
  unconverged ADMM) and tracking (swaps, drift, single-view drops). Validation in a sim whose pushes land and whose
  tracker never swaps does not transfer (neighbour guard off won the e2e A/B, then 1244 push 6 ploughed the pile).
- Agreed rules: no new rules until the steps below are done; an option that loses its A/B is deleted, not kept;
  one change per robot run; a new rule needs a robot-level win.
- Pruned (a181bda, -234 lines, behaviour-neutral: greedy plans identical on 6 real scenes): planner NO_VACATED,
  TOOL_CLEAR, DECLUTTER_W_SEP, W_INWARD, select outin / outin_blocked_only, --planner outin; runner + e2e
  --plan-aware-stop; controller progress_metric distance/task + progress_window_s (dairlib cost rule only). Kept:
  centroid / hybrid (PD32c + declutter_bench), sw switch-decision logging (shortfall now worker-side).
- Bug fixed (src-e1, eabad2f): the pin FALLBACK start was --start-side base (4 cm toward the robot base, then the first
  clear 15-deg rotation): 8 of today's 12 fallbacks started on the WRONG side of the pin (cos(start->pin, push) -0.19
  .. -1.00; 1257 push 6 pushed the pin 9 mm the wrong way into pin 7). Now behind the pin w.r.t. the push (fake 1257
  push 6: -0.94 -> +1.00). src-e1 next (after the robot run): remove the pin-only set-point paths, drop --retarget.
- Open: tracker drift during the approach (1257 push 8: locked 1 mm from the scan, drifted +20 mm before contact);
  C3+ tip overlapping neighbours 3-7 mm; a real-robot line-executor reference run (needs a runner port) to tell
  task / perception failures from C3+ ones; tip-pin friction mu_ee 0.2 never measured.

### 2026-11-20 ~15:00 new pusher tool: droppable round rod Ø10 + stand (hardware/push_tool, src-b73e)
- User: the pusher must be put down so the gripper can grasp afterwards, and it must push anything, not only pins.
  Decided on a **round rod Ø10 with a hemispherical tip**. Rejected: a 2-prong fork (pin-specific; narrow objects slip
  between the prongs) and a flat paddle (C3+ plans only position, so the face yaw would have to be chosen outside the
  planner; joint-7 risk). Literature: Push Anything sphere, MIT push dataset circular, Hogan point, GCS cylinder; flat
  faces only for open-loop stable pushing / fences. Ball radius ≤ ~5 mm for 10 mm pins (dairlib 19.5 would hit the top edge).
- v5 = user's v2 edits (adopted): key slot open at the bottom (the key landed 0.3 mm before the cone seated), grub
  screws moved from the seating cone to the neck, 0.5 mm collar chamfer (elephant's foot), key fused over the full
  collar height, pocket 0.1 mm/side across (rotation play ~0.6 deg = ~0.8 mm at the tip vs 2.4 mm at 0.3), PAD_H 18.5
  (franka_description rubber-tip box 17.5 x 18.5), close in low-stiffness impedance at 50-70 N. Verified: rebuilds
  identically; current xacro diagonal finger >= 7.0 mm behind the pad face (rim needs 2.5).
- v4 (user: the robot cannot swap prongs itself): DOUBLE STAND, two seats 64 mm apart = point tool + two-prong tool
  (same print, other dowels); robot switches by drop + pick (~10-15 s). Retractable prongs / end-on use rejected.
- v3 (user: "why not two prongs?"): THREE-BORE hub, one print = point (centre dowel) or two-prong (side dowels at
  ±10 mm) by which dowels are glued in; collar r 16-20, stand ring R 29. I had wrongly said C3+ cannot model a second
  prong: lcs.py has pusher_half_width (two spheres vs the nearest object); unmodelled are the pad yaw as a decision and
  prong 2 touching another object. Decide by Isaac A/B (ee_radius 0.003 vs + pusher_half_width 0.010), then robot.
- v2 (same day, user: repeatable grip + tight spaces): steel d6 dowel rod (planner r 3), chamfered fingertip POCKETS (±2.5 mm
  capture, form fit, hold width 17.0 mm as the grasp check); twin pushers rejected (unmodelled second contact). v1:
- `hardware/push_tool/push_tool.py` (parametric, manifold3d) -> tool + stand STL + render. Tip 73 mm below the pad
  centre (wrist-camera crossing), 18.4 mm finger channels with a bottom ledge (takes the push reaction), cone collar +
  yaw key into the stand. Defaults from the collision finger mesh: **measure the fingertip with calipers before printing**.
- Not yet: print, stand pose teaching, pickup / drop routine, tool-tip calibration with `--shaft-d 10`, mu_ee measure.
  Optional Isaac check (when the robot is idle): CAMERA_SNAPSHOT with the 73 mm tool for the wrist views.

### 2026-11-20 ~13:15 pinpush_1244 (--neighbour-guard 0): track swap swept a pin through the pile -> guard back ON (src-40132)
- Push 6 (pin #2 -> (0.474, -0.111)): the wrist track jumped 12.7 mm at 3.4 s (onto a neighbour), C3+ chased it +y
  across the pile for 20 s (track -0.075 -> +0.080, end error 199 mm), the tip went 6.5-7.1 mm INTO pins 0, 2, 5.
  With the neighbour guard the push would have stopped at the first contact of the tracked "pin" with another pin.
  This is the pinpush_1152 track-swap case the e2e sim cannot show (its tracker never swaps) -> my "switch it off"
  recommendation was wrong; keep --neighbour-guard at its default 1.5 mm.
- Push 5 (pin #3 64 -> 24 mm from the centroid) = the planner's inward push (fixed 8e66716 after that push).
- Pushes 1 / 3 / 5: the tip overlapped neighbours by 3-4.6 mm during C3 (C3+ steering into neighbours, open).

### 2026-11-20 ~13:00 runs 1142 / 1216 / 1232 -> scan coverage fixes, neighbour stop neutral, kinematic reach map (src-40132)
- 1142: pin 8 pushed > 5 cm away became a 2nd ZED cluster, pinsee scanned clusters[0] only -> scans 2-4 found 8/9 and
  fell back to SAM (leftover blobs up to 13 pins = beyond the table edge). Fixes (c2feab8): nearby ZED clusters get 2
  extra views each; classical: per-blob perspective pin area, leftover check ignores > 4-pin blobs. Offline 1142 scans
  1-3: classical, 9 pins, no SAM, 0.3-1.7 mm from the tracked list.
- 1216: rescan after a neighbour stop (pin 5 into pin 2, sigma 6) was right, but scan 2 lost pin 8 near the base (outside
  the ZED box, seen in 1 view, dropped); push 6 pushed the touching pair -> 11.4 N abort. Fix (a52fed3): pinsee
  --known-pins (the loop's last list): known pins outside every ZED cluster get extra views (dry run: 6 views, OK).
- Neighbour stop A/B (16 scenes, line): on 125/125, 63 scans, 20 stops | off 125/125, 63 scans, 0 stops -> neutral in
  the sim (rescans come from touching pins, not the stop). User run with --neighbour-guard 0 next.
- src-f1: plan-aware stop LOST (on 119/125 vs off 125/125) -> default off (37dce81); fixed x_min 0.33 cost pins
  (134/143 vs 143/143) -> dropped. Open: identical push replanned after a neighbour stop (avoid list); blocker steps
  that drift and time out (120 s).
- 1232: push 1 (pin 2 x 0.365 -> 0.336, towards the robot) folded the elbow to 0.12 rad from joint 4's limit ->
  watchdog abort. Reach map (scripts/real/reach_map.py -> ci_mpc_planner/config/reach_map_pin.npz, 16 s): best joint
  margin over hand yaws, pusher at push height, 1 cm grid. Matches the robot: 1232 target 0.14 (watchdog at 0.12),
  1216 pins near the base 0.09-0.13, cluster centre 0.50; margin >= 0.25 at y 0 needs x >= 0.38. Planner (greedy +
  search): target margin >= 0.20 or not worse than the pin's spot. 1232 scan replanned: #3, #8, #4, #0, all >= 0.30
  (was #2 -> 0.14). Not A/B'd yet (the sim has no arm: it can only show the pin cost).

### 2026-11-20 ~13:00 fixed push-target x_min: LOSES (partial sweep) -> dropped; kinematic reach check instead (src-f1)
- pinpush_1216 (session_20261120_121623): pushes 1-3 clean (plan kept, no rescans, head-face start 2/3). Then all
  trouble at the robot-side edge (x 0.30-0.34): pin #5 (0.337, 0.010) tracked stale 53 % / 39 % of push 4 / 6 -> pushed
  into #2 (neighbour stop at 0.0 mm), then pushing the touching pair hit 11.8 N (force abort); push 4's target was
  (0.302, -0.026), toward the robot. Pin #8 (0.315, 0.045) seen in one view only -> dropped -> 8/9 (src-e1: fixed in
  a52fed3, known pins get >= 2 views). Push 5 (blocker) drifted (11 mm at 1.9 s -> 41 mm, 120 s timeout); blockers are
  already position_only (declutter cost) -> position drift, not yaw (my yaw guess was wrong).
- e2e sweep of a planner target reach x_min (temporary scripts/real_xmin copy via E2E_REAL; 18 runs per value incl.
  1216): 0.30 **143/143 (18/18)** | 0.33 134/143 (15/18) | 0.36 stopped after 1 run. Fixed x_min costs pins in the sim
  (which cannot show its benefit) -> dropped, no knob ported. On 1216's pre-push-4 list, x_min 0.35 leaves #5 (x 0.337)
  with no legal target.
- pinpush_1232: joint watchdog abort at push 1 (q4 0.12 rad from its lower limit, pushing pin 2 from x 0.365 toward
  (0.336, -0.005)) -> the robot-side problem is kinematic. src-e1 builds a reach filter in declutter (push poses at z_push
  reachable with joint margins >= 0.25 rad, hand_yaw IK ~2 ms per pose).
- Process: the sweep overlapped the 12:32 robot run (load ~9.5; killed by PID at 12:36). Ask before heavy runs.

### 2026-11-20 ~12:45 plan-aware graspable stop (89f13ba) A/B: LOSES -> default OFF (src-f1)
- Question (user, pinpush_1142): why does the plan change after almost every push? 4 of 9 post-push checks replanned,
  each "the rest now ends with 1-2 blocked pins": the pushed pin ended 33-39 mm (push 9: 5 mm) from its target, by the
  early graspable stop (push 2: #7 13 of 50 mm, push 4: #0 18 of 50) and by C3+ pushing off-direction (push 1: 44 of
  50 mm moved, 39 mm off). With the pin AT its target, the old rest would have stayed valid in all 4. 5 of 9 kept.
- src-e1's 89f13ba already made the runner's graspable stop wait until pin_plan.rest_valid holds (default on). Added
  `--plan-aware-stop on|off` to push_c3plus_real.py and ported the same check to scripts/sim/declutter_e2e.py.
- e2e A/B (line executor, 16 runs each: 1310/1321/1345/1016/1106/1142 x 2 seeds + 4 random, `scratchpad/stop_ab.sh`
  -> ~/ci_mpc_runs/declutter_e2e/stop_ab):
  | plan-aware stop | pins graspable | runs all | pushes | replans | neighbour stops | repeat after a neighbour stop |
  | on | 119/125 | 12/16 | 174 | 77 | 29 | 7 |
  | **off** | **125/125** | **16/16** | 178 | 92 | 20 | 1 |
  Mechanism: it does cut replans (-16 %), and the continued pushes reach their targets (1-7 mm), but pushing on past
  "graspable" drives pins into neighbours (29 vs 20 neighbour stops) and 3 of the 4 failed runs then burnt the 12-push
  cap repeating the SAME neighbour-stopped push (e.g. 1310 s2: #6 -> (0.393, 0.087) stopped at 0.0 mm 4 times).
  Default now OFF in runner + e2e. Replans are cheap insurance here; the plan churn is a symptom of landing off target.
- Pre-existing weakness worth fixing on its own: a push that ended on the neighbour guard is replanned identically
  (the `avoid` list only covers failed / timed-out pushes) -> repeats until the push cap.

### 2026-11-20 ~13:30 pinpush_1106 (9/9 graspable, 4 pushes, 3 scans) -> head-face start, yaw streaming, robust final check (src-40132)
- 1106: 1 mid-run rescan (pusher -3.2 mm into pin 1), start + end scans. Final list: centres 48-77 mm apart, clearances
  #3 12.0 / #4 12.9 / #1 13.0 mm (borderline). Grasp overlay on the ZED still: scratchpad grasp_overlay_1106_zoom.png.
- Push 2: tip 13 s at pin frame (-28, +6) mm = 5 mm past the shank end, flat 8.4 mm, no contact (guards off -> not the
  guard): start on the shank side while C3+ touches the head only. Fix: --start-head 0.025 (start behind the head face
  opposing the push; start_clear + approach line clear of other pins by r + 2 mm). Fake (1106 push 2): old start timed
  out, pin unmoved; head start reached 5 mm in 44.6 s (first pin motion after 26 s: C3+ still slow to commit).
- Push 1: tip overlapped pin 1 for 0.5 s in C3 mode (C3+ drove it to the shank side; src-f1: planned path cleared by
  > 15 mm) -> neighbours inside C3+ still open.
- 12 x controller "no MPC command > 50 ms": the hand-yaw choice (~60 ms) blocked the stream -> hold set-point streamed
  during the choice (7e62f25).
- src-f1 planner A/B (14 runs): base 106/107; w_sep 0.3 / no-vacated / tool-path options all lower -> stay off. Its
  one miss: 1106 seed 1 confirming scan said all graspable, truth one blocked (scan noise at the 12 mm limit).
- Robust final check (pin_update.py --check-robust, declutter_loop.sh): P(graspable) per pin under its sigma (MC 200);
  any pin < 0.9 -> once, plan on with grasp margin 13.3 mm (12 + 1.3 sigma_scan). e2e 14 runs: **107/107, 14/14**,
  149 pushes, 54 scans, strict mode used in 4 runs (1106 s1: pins at 12.1-13.1 mm, p 0.56-0.68 -> pushed).

### 2026-11-20 ~12:30 planner robustness options A/B: all three lose or tie -> stay OFF (src-f1)
- Trigger (user): pinpush_1106 scan_1 greedy plan #0 -> #8 -> #7 -> #4 -> #5, #0 and #5 paths cross. Mechanism: #5's
  7 cm push into the hole #0 vacates wins on the separation reward (w_sep 1.0: -108 vs +47 for a valid 5 cm push; at
  w_sep 0.3 the 5 cm push wins); greedy assumes every earlier push lands. The plan broke after push 1 ("path blocked
  -> replanned"). #0's 7 cm sideways push itself is forced (no valid 3 / 5 cm push: overlap / no tool access).
- The one mid-run rescan in 1106 (pusher -3.2 mm from pin 1) is NOT planner geometry: the planned tip path behind
  #0's head clears every pin by > 15 mm; the real tip sat (-24, -12) mm from the pin centre (shank side) in C3 mode
  -> src-e1's head-face start (--start-head) is the lever. Rescans: 1016 4 mid-run (old rule), 1106 1 (uncertainty
  rule); a scan takes 65-90 s, about one push.
- Options (declutter.py / pin_plan.py, env, default off): DECLUTTER_NO_VACATED=1 (greedy step must clear the original
  poses of pins moved earlier in the plan; plan_push ghosts=), DECLUTTER_TOOL_CLEAR=<m> (tool_path_clear: tip swept
  behind the head along the push), DECLUTTER_W_SEP (pin_plan --w-sep default).
- e2e A/B (plan_ab4 harness + the 1106 scene, line executor, 14 runs per variant, `scratchpad/plan_rob_ab.sh` ->
  ~/ci_mpc_runs/declutter_e2e/plan_rob_ab):
  | variant | pins graspable | runs all | pushes | scans | collisions |
  | base (best, W_IN 120) | **106/107** | **13/14** | 138 | 50 | 0 |
  | w_sep 0.3 | 101/107 | 10/14 | 135 | 50 | 0 |
  | no vacated | 105/107 | 12/14 | 141 | 49 | 0 |
  | tool path 4 mm | 102/107 | 10/14 | 137 | 46 | 0 |
  Mechanism: the sim never reproduced the targeted failure (its scan of the 1106 scene gives a 4-push plan without
  #5), so the options only cost: less spread (w_sep 0.3) or fewer legal pushes (tool path) leave pins blocked. The
  shared 1106 s1 miss (8/9 in all four) is perception: the final scan said all graspable, truth had one blocked.
  On the robot the fragile plan cost only a replan (step check after every push), not a failure. Keep defaults.

### 2026-11-20 ~11:30 switch-decision logging (data for a learned stay / switch rule) (src-f1)
- Status of "learn the switch": PARKED until a flat-push robot run (81f82f5) shows switching still costs a real share of
  push time (>~25 %: C3 in contact without the shortfall dropping, tip sliding along the pin as 0950 push 3, or
  needless repositions). 1016's opening stall was the descend-first guard, not the switch rule; and neither sim
  reproduces real switching (Isaac 18 repos/push, cheap sim 2.5, real 1-2) -> no branched-rollout labels yet. If it
  goes ahead: learn time-to-graspable (hindsight label = the shortfall reaching 0) and switch when a candidate's
  predicted time beats staying; validate the cheap sim's repos/push and push time against the robot first.
- Logging now (every solve, real + Isaac log.jsonl `sw`): object pose + EE at the solve, every candidate's cost / tag /
  EE position, cfg cost, prog_err, progress-buffer length, crossed, mode_prev, and the graspable shortfall.
  The runners now ALWAYS send the shortfall spec on graspable-stop pushes; the controller uses it only with
  cp.progress_metric=task (unchanged decisions). Checked in-process on 1016 push 1 (w_init -> w_set_progress ->
  5 x w_cycle): modes / plans / reasons identical with and without the spec, shortfall 8.0 -> 7.3 mm, ~0.5 kB per line.

### 2026-11-20 ~12:30 pinpush_1016 analysis -> uncertainty rescans, inner-pin cost + W_LEFT fix, set-point guards off (src-40132)
- pinpush_1016 (7/7 graspable, 8 pushes, 7 scans): 4 mid-run rescans, only 2 found a real change (pin moved 6.5 mm after
  a -3.1 mm pusher contact; pushed pin's track 9 mm / 39 deg off after ending against a neighbour); 2 found every pin
  within 1-1.3 mm. Tracked end pose vs rescan: 3.5 / 1.0 / 0.2 / 1.7 / 4.0 / 2.1 mm (RMS 2.2), 9.1 when touching.
- Push 1: tip 3-9 mm past the shank end for 15 s, no contact; the descend-first guard held C3+ back 546 times
  (98-679 per push in the run). Push 3/4: the planner pushed the CENTRE pin 10 cm through the pile, failed twice.
  Cameras: both stream fine, agree 1.3 mm median when both see the pin; 4 of 8 pushes tracked by one camera only.
- Rescans (pin_update.py): per-pin sigma (scan max(1, spread/2); tracked 2.2; touching / neighbour stop 6; stale 6;
  contact within 2 mm: sqrt(s^2 + (1 + penetration)^2)); Monte Carlo: rescan if a scan would change one pin's graspable
  flag or the next step's validity with p > 0.25 more than with fresh-scan sigmas. Ending decisions (done / stuck)
  always on a scan (trusting the tracked list for "done" ended 2 of 12 e2e runs with a pin blocked).
  e2e (line executor, 12 scenes): old rules 85/89, 95 scans; new 83/89, 47 scans (-51 %).
- Planner (declutter.py): W_LEFT 1000 (bug: at 100 per pin "do nothing" 400 beat a 4-push plan freeing all 4 pins,
  635, planner stopped with pins blocked) + inner-pin cost W_IN 120 * (1 - r_i / r_max) on every push (user: high
  cost on pushing inner pins first, soft). e2e: best 83/89 | outin hard order 85/89 (v1 with own checks 60/89) |
  best + inner cost (W_LEFT 100) 78/89 | best + W_LEFT 85/89 (11/12) | **best + W_LEFT + inner 89/89 (12/12)**.
  1016 scan_2: centre pin first 10 cm -> #4, #5, then the centre pin last 3 cm. Default planner = best.
- Runner: --sp-guards auto = off for pins (no "never descend onto the box", descend-first, pin keep-out, height-first
  set-point edits; safety aborts unchanged); --flat-push auto = on for pins (tip held at z_push in C3+ contact mode,
  planned vertical descent at the start pose); the other pins' outlines stay in the C3+ sampler + start check.
  Fake robot (1016 push 1): guard holds 119 -> 0, pin moved 18 vs 17 mm, both timed out (no regression). Not on the robot.
- src-f1 (other session) replay: the pin's graspable shortfall stays flat in the opening C3 phase and drops to 0 within
  1-4 s after the first reposition (4/4) -> test the guard removal before any progress-rule change.

### 2026-11-20 ~11:15 C3+ progress on the graspable shortfall (cp.progress_metric "task"); replay: opening C3 phase does nothing
- `cp.progress_metric = "task"`: the progress rule runs on `SamplingC3.progress_fn(x)` (metres, cleared by reset_goal;
  none -> goal distance). `push_c3plus.grasp_shortfall_fn` / worker `w_set_progress(spec)`: shortfall = max(margin +
  stop_buffer - clearance(pushed pin), margin - clearance(each freed pin), 0), cap 5 cm, the same rule as
  declutter.push_status's graspable stop (others = poses at the push start). Real runner sends it only on pushes with the
  graspable stop (not loosen / blocker / --no-stop-graspable); Isaac runner after every w_reset_goal (--declutter +
  stop_graspable). ~1 ms per call (0.8-1.4 ms in the replay).
- Replay on pinpush_1016 traj.npz (pin poses), task rule with progress_window_s 6:
  | push | shortfall over the push [mm] | rule fires / logged progress switch |
  | 1 | 6 -> 13 during C3 (worse), repos 15.4 s, 9 -> 0 by 18 s | - / 15.4 s |
  | 2 | 12-14 flat, repos 9.9 s, 8-12, 0 at 21 s | 6.2 / 9.9 s |
  | 5 | 14 flat, repos 10.3 s, 11 -> 5 -> 0 by 14 s | 6.2 / 10.3 s |
  | 6 | 6-8 flat, repos 11.8 s, 9 -> 0 by 14 s | 6.3 / 11.8 s |
  | 3, 4 | 10-12 flat, neighbour stop | 6.3 / 9.4, 10.6 s |
  | 7, 8 | ~0-2 from the start (pin already graspable, no graspable stop, ran to target ~ blocker steps) | n/a |
  The signal ends at 0 exactly where the logged graspable stop fired, and ignores the goal distance that grew in 1 / 5.
  But it is a CLIFF: flat for the whole opening C3 phase, then 0 within 1-4 s after the first reposition in 4 / 4
  successful pushes. So on these pushes any progress rule just times the opening phase; the task metric fixes WHAT is
  measured, the window length decides WHEN it switches. Evidence (n = 4, correlational) that the reposition is what
  makes the push work -> an earlier switch (~6 s instead of 10-16 s) should save ~5-10 s per push.
- Robot test: `--set cp.progress_metric=task --set cp.progress_window_s=6 --set cp.progress_drop=0.1` vs pinpush_1016
  (6/8 ok, median ~16 s on graspable-stop pushes). Replay says the metric fires at the same times as the distance rule,
  so this mostly tests the timing; metric differences only show where distance and graspability disagree (push 1 / 5).
- Concurrent session's declutter.py was mid-edit (NameError W_IN) during the replay: used the HEAD copy.

### 2026-11-20 ~10:30 C3+ progress rule measured as distance (opt-in cp.progress_metric), step 1 of "learn the switch"
- Plan (user agreed): 1) fix the progress rule by hand (this), 2) log switch features per solve, 3) learned stay/switch
  classifier on branched-rollout labels in the cheap sim, 4) Isaac A/B learned vs this rule. A learned rule must beat
  THIS rule, not the broken cost rule; it is capped by C3 plans that do not push (0950 push 3: tip slid along the pin).
- `ControllerParams.progress_metric = "distance"`: the object's error d = |xy - goal| (+ progress_yaw_m 0.02 m/rad x yaw
  error once crossed, not with position_only) must drop by min(progress_min_m 3 mm, progress_drop x d_old) over
  progress_loops; else "progress" -> repos. Default stays "cost" (dairlib, unchanged behaviour). cmd.info["prog_err"].
- Checked: the rule in isolation only (1 mm/window -> switch, 4 mm/window -> stay, 8 mm from the goal 1 mm/window ->
  stay, stall -> switch). Not yet run in a sim (robot day, no heavy local tests).
- ~~Robot try: progress_loops=32 "~2.3 s at ~14 Hz"~~ WRONG: the real planner runs at ~4-6 Hz (~200 ms/solve,
  pinpush_1016 push 8: 266 solves in 42.7 s), so 64 loops = 12-15 s and 32 loops = 5-7 s.
- pinpush_1016 (old cost rule, drop 0.1 / loops 64): 6/8 pushes ok, 1-2 progress switches per push, repos 5-14 % of push
  time -> on the robot switching is NOT where pushes are lost. Failures 3/4 = neighbour guard (same pin / target twice);
  slow 7/8 = C3 in contact for most of the push (push 8: 95 % C3). "Learn the switch" downgraded / parked.
- `ControllerParams.progress_window_s` (> 0 replaces progress_loops; window in seconds of the step() clock, compares
  against the newest entry >= the window old, no verdict before the window has filled). Progress check moved into
  `_progress_fail(t, val)`. Checked: loops + cost identical to the old rule on 200 random sequences; uneven dt ok.
- Replay of the distance rule on 1016's logs (valid up to the first switch only): it fires at the FIRST possible moment
  in all 8 pushes (window 5 s -> 5.0-5.8 s, 8 s -> 8.0-8.1 s; old rule 9.2-16.2 s). Mechanism: the pin's distance to its
  goal does not move for the first ~9-12 s of C3 (push 1: 28 -> 31 mm over 15 s; push 7: 29-30 mm until 12 s), and the
  pin only moves AFTER the progress switch + reposition (push 7: 30 -> 22 mm at 15 s, repos at 12.2-13.8 s; push 2
  similar). So both rules act as a timer on a C3 opening phase that does not push; the distance rule only shortens it.
  Open question: is the reposition what makes the push work (then an earlier switch would save ~5-10 s/push), or would
  C3 have engaged anyway? Single-lever robot test: `--set cp.progress_window_s=6` (cost metric unchanged) vs 1016.
  Pushes 1/5 ended "graspable" while the logged pos_err grew: distance-to-goal is not the declutter objective.

### 2026-11-20 ~11:00 hand yaw by cost (hand_yaw.py) + joint-limit guard; push 4's 290 deg turn (src-40132)
- pinpush_0950 push 4: TCP yaw went -42 -> +12 -> +97 -> +162 -> -165 deg (about +290 deg, j7 +1.33 -> -3.03) for a
  commanded -42 -> -115 (-73 deg) -> j7 past its limit, reflex. The runner's limiter and the controller both rotate the
  short way (limiter simulated); the commanded orientation is not logged -> cause not proven. Most likely: face_yaw
  picks ang or ang + pi "closest to psi0" from the pin-yaw estimate, alternating 180 deg targets let the limiter turn
  either way. face_yaw is no longer used with a tool.
- User: choose the hand yaw by a cost on joint motion instead of hard coding (rotation may help perception).
  scripts/real/hand_yaw.py: candidates every 10 deg, IK per candidate (DLS from the current q, small steps = same branch),
  cost = joint travel + joint-limit barrier (soft 0.30, infeasible < 0.08 rad) + wrist-camera view of the pin (outline
  points in the image and outside the tracker's own tool mask) + turn. Runner --hand-yaw auto = cost with --tool: chosen
  at the look pose and the start pose, held during the push (repos no longer turns the hand).
  Watchdog --joint-margin 0.12: abort when a joint is that close to a limit AND moving towards it.
- Offline (0950 logs): ~60 ms per choice; at push 4's start -115 deg costs 2.3-3.9 (margin 0.20-0.23), best -40/-70.
  Fake robot, push 4 scenario (q from push 3's end, j7 +1.61): yaw -50 deg, margin 0.52, j7 1.56-1.66 during the push.
  Near the limit (j7 -2.95): yaw -170 deg turns j7 away (margin 0.43), push reached 4.7 mm. Guard first version aborted
  that case (close but moving away) -> now direction-aware.

### 2026-11-20 ~10:15 robot pinpush_0944 / 0950: three runner bugs fixed, C3+ slides along the pin (src-40132)
- Tool: tool_0924 (269.6 mm) let the tip touch the table; recalibrated tool_0937 (272.5 mm; tool_1305 was 276.4):
  run-to-run 3-7 mm incl. re-grips, never ruler-checked today (user chose tool_0937). Clearance during pushes 4 mm.
- 0944 push 2: look pose straight over the pin -> the shaft covered the pin in BOTH wrist views, tool mask hid it, no
  track in 30 s. Fix: --look-back 0.03 (behind the pin, then beside it).
- 0950 push 1: the descend-first guard ran at ANY height; the hover pose sat 3 mm from pin 4's end -> every xy step was
  "over the pin, never further in", look + start moves never left the hover pose, C3 took over from 12 cm (swept,
  dropped straight down). Fix: guard only with the tip bottom < pin top + 15 mm.
- 0950 push 4: joint_velocity_violation reflex: face_yaw turned the hand to -115 deg, joint 7 0.01 rad past its limit
  (-3.026 vs -3.016). The round tool tip does not need a hand yaw: --hand-yaw auto = fixed with --tool.
- 0950 push 3 (68 s): C3+ slid the tip along the pin (pin frame x -7 -> -27 mm at y ~4-5 mm, i.e. along the shank's
  flank / end; later parked 22 mm out at the head end, 3 mm short of contact) while the pin moved 7 mm -> plans that do
  not push. Relaxed progress rule (drop 0.1, 64) let this run ~60 s (5 progress switches). Open.
- Pushes 1-3 otherwise fine: 4.4 / 14.4 s graspable, 1 rescan (pusher 2.8 mm from a neighbour).

### 2026-11-20 ~03:30 overnight results: planner fine, C3+ execution is the gap; progress rule fix halves repositions (src-40132)
- Cheap sim exec1 (18 scenes: 3 real x 3 seeds + 9 random, blocker fix in), pins graspable at the end / runs all graspable:
  | executor | cap 8 | cap 16 |
  | ideal | 122/132 (92 %), 14/18 | 125/132 (95 %), 15/18 |
  | line  | 108/132 (82 %), 9/18 | 129/132 (98 %), 15/18 |
  | C3+   | 90/132 (68 %), 5/18 | 123/132 (93 %), 13/18 |
  Audit cap 8: C3+ 2.5 repos/push, progress 0.32, end err 26 mm, pred gain 189 -> 76; line 1.0 repos, progress 0.58,
  16 mm, 189 -> 94. Cap matters for real executors (C3+ 68 -> 93 %), barely for ideal (92 -> 95 %).
- Isaac exec1 (scenes 0-10, cap 8): PDGc8 (C3+) 6/11 scenes all graspable, 14/68 pushes reached, 19 repos/push,
  590 s sim; PDGc8L (line) 9/11, 50/52 reached, 2.2 repos/push, 45 s sim. NOTE PDGc8 got 9/11 on 11-19 with the same
  config: the scene-level count is noisy by +-3 at n = 11 -> judge on the push-level numbers.
- Isaac prog1 (progress rule): | PDGc8d1p64 (drop 0.1, loops 64) | 8/11 | 38/65 reached | 8.5 repos | end err 5 mm |
  | PDGc8d2 (drop 0.2) | 9/11 | 25/76 | 16.6 | 11 mm | | PDGc8p64 (loops 64) | 5/11 | 29/81 | 9.5 | 10 mm |.
  d1p64 = best C3+: 2.7x pushes reached, repos halved, repos time 34 % -> 14 %. Still progress-rule dominated (493 of
  517 switches) and pushes still ~80 s; pusher path at push height 9x the pin's (line 4.5x) -> C3+ plans pusher motion
  that does not move the pin. Next: progress measured as distance (not quadratic cost) / off while the pin moves,
  and why C3+'s pusher slides around the head (contact plans that do not commit).
- Robot next: blocker fix + `--set cp.progress_drop=0.1 --set cp.progress_loops=64`, PIN_LOOP=16.

### 2026-11-20 ~00:00 step back: the planner is fine, the pushes don't land; blocker-step bug; overnight executor ablation (src-40132)
- Evidence (rt1 C3+ batch): the first plan of 1310 s1 was "5 pushes, 0 blocked" and the run ended 2/8 graspable.
  Perfect executor (pin placed on its target, `declutter_e2e push --executor ideal`) on the same scene: 8/8 in 5 pushes.
  -> the gap between plan and outcome is the push execution; every rule added today (stop buffers, guard, freed_by,
  rescans, neighbour term, re-target) patched that gap without closing it.
- Bug, robot runner too: BLOCKER steps (the pushed pin is already graspable, it moves out of the way for a later step)
  ended "graspable" at once (freed_by empty in a multi-move plan, or a freed pin at the threshold tipped by noise),
  pushed nothing, and the next plan picked them again: 12 of 82 C3+ pushes in rt1 (27/85 with re-target).
  Fix (push_c3plus_real + e2e): a blocker step runs to its target (+-loosen_tol 8 mm), like a loosen step.
- User 2026-11-19: C3+ stays (contact-implicit MPC, contact forces in the plan). The line pusher is a REFERENCE only:
  does a simple executor miss as much (task / physics) or less (C3+'s use to fix)?
- New: `declutter_e2e push --executor c3|line|ideal` (line = push through the centre along pin -> target, steer back
  onto the line, lift / come down 3 cm behind when beside or past the pin, give up after 6); Isaac
  `push_c3plus.py --executor line`, batch config PDGc8L (= PDGc8 + line).
- Push audit (scripts/sim/push_audit.py, scripts/isaac/push_audit_isaac.py), per push:
  | where | pushes | landed/reached | repos/push | progress | end err | pin/pusher path | t |
  | e2e C3+ (rt1 rt0) | 82 | 41 (27 exec_miss, 2 plan_miss, 12 no effect) | 2.2 | 0.14 | 28 mm | 0.18 | 5.0 s |
  | e2e ideal (exec1) | 92 | 92 | 0 | 1.00 | 0 | - | - |
  | Isaac C3+ PDGc8 (pin_learn) | 70 | 18 | 18.0 | 0.71 | 12 mm | 0.09 | 90 s (timeout) |
  | Isaac line (smoke, scene 7) | 7 | 7 | 1.7 | 0.85 | 5 mm | 0.27 | 7.7 s |
  e2e: plans predicted +110 graspable, C3+ delivered +50; ideal delivered 115/115 -> planner consistent, the miss is
  execution (plan_miss 2/82). Isaac C3+: 18 repositions per push, the pusher travels ~11 mm at push height per mm
  of pin travel and pushes run to the 90 s timeout -> C3+ keeps switching contact / re-sampling instead of committing
  to a push. Tuning target = C3+'s switching / repositioning (keep the contact-implicit MPC), not the planner.
- Why C3+ repositions so often (Isaac PDGc8 log.jsonl): 1248 of 1262 switches = the progress rule (no 50 % config-cost
  drop within progress_loops 32 solves ~2.2 s; with a quadratic position cost = ~29 % less distance per 2.2 s, too fast
  for a pin pushed in Isaac, worst in the last mm), 14 = cheaper sample; 26 % of push time in repos. Queued after
  exec1: Isaac PDGc8d2 (progress_drop 0.2), PDGc8p64 (progress_loops 64), PDGc8d1p64 -> ~/ci_mpc_runs/isaac_c3plus/prog1.
- Overnight: `scripts/sim/exec_batch.sh ~/ci_mpc_runs/declutter_e2e/exec1 4` (ideal / line / c3 x cap 8 / 16, 3 real
  scans x 3 seeds + 9 random = 18 scenes each); Isaac PDGc8 vs PDGc8L on scenes 0-10 -> ~/ci_mpc_runs/isaac_c3plus/exec1.

### 2026-11-19 ~23:00 option 2 (re-target during the push) e2e: tie, 47/91 vs 47/91 (src-40132)
- declutter_e2e --retarget: plan_push for the pushed pin from its tracked pose when it drifts >= 8 mm off its line or
  closes on a neighbour (< 12 mm, -2 mm), applied only if the direction turns > 20 deg (4 mm / any 5 mm move chased
  normal pin rotation: 5 re-targets, push 9.3 -> 24.4 s).
- ~/ci_mpc_runs/declutter_e2e/rt1, 4 clusters x 3 noise seeds, paired: graspable 47/91 both; neighbour stops 25 -> 20,
  scans 51 -> 49, pushes 84 -> 87; pairs better 4 / worse 3 / equal 5 (per pair +-2-3 pins both ways).
- Both neighbour-avoidance levers (ranking term, re-target) cut neighbour stops a little and change nothing in the
  end state. The end state is limited elsewhere: 8-push cap (most runs hit it), the plan's choices in dense cores,
  C3 push accuracy. Not ported to the robot.

### 2026-11-19 ~22:30 neighbour term e2e batch (nbr1): no measurable benefit yet (src-40132)
- ~/ci_mpc_runs/declutter_e2e/nbr1, 4 clusters x w_neighbour 0 / 30k / 100k, 1 run each, <= 8 pushes:
  w 0: 1310 4/8, 1321 7/8, 1345 5/8, rand3 4/7 = 20/31, neighbour stops 8/27 pushes
  w 30k: 7/8, 3/8, 4/8, 7/7 = 21/31, 14/32 | w 100k: 6/8, 4/8, 3/8, 2/7 = 15/31, 9/28
- 30k ties (+-3 pins per cluster both ways), does not cut neighbour stops; 100k clearly worse (avoids needed
  pushes). One run per cluster is inside the sim's run-to-run spread -> repeats needed before any robot use.
  Mechanism suspicion: the 0.9 s rollout predicts only ~1 mm of approach per solve, so the term mostly reshuffles
  candidate ranking rather than steering away early; a neighbour-aware re-target (option 2) may be the better lever.

### 2026-11-19 ~22:00 back to option 1: neighbour term in C3's contact-spot ranking (src-40132)
- Push Anything modes on the 1345 push (e2e, single push): baseline graspable 9.3 s; 2 neighbours "stay" / "step"
  (plan goals; identical here: no later step for those pins): neighbour stop 23.1 s, pin 39 mm from goal, solve 2.4 s;
  "end" (3 pins, sampler any) stopped by the user after 24 min for the robot session. Multi-object stays parked.
- ControllerParams.w_neighbour / neighbour_band 25 mm / neighbour_scale 5 mm: in every candidate's rollout, each
  coarse knot where the predicted object footprint closes on a neighbour disc (self.obstacles) below min(band, start
  gap) adds w x (closing / 5 mm)^2. Workers now get self.obstacles (the term would have been silently off with
  eval_workers). Unit check at the 1345 push start: pushing toward the nearest neighbour +320 at w 10000 (5 mm planned
  motion, ~1 mm of it toward the neighbour), pushing away +0 -> right direction, weight to be tuned (likely 30k-100k)
  in the e2e 4-cluster batch. Default 0 (robot unchanged); e2e --w-neighbour, robot / Isaac --set cp.w_neighbour=.

### 2026-11-19 ~21:30 DAIRLab's own C3+ (pyc3) on our problem: SAME plans as our port -> not a port bug (src-40132)
- Built DAIRLab/c3 (main = 5c08cb2, the commit our port is from) with pyc3 in ~/ext/c3 (Bazel 8.4 via bazelisk in
  ~/bin, Drake v1.51.1 from source; needed: apt prereqs (user ran them), --define=WITH_GUROBI=OFF (their .bazelrc
  forces ON), a local fix in core/c3_miqp_no_gurobi.cc (optional<double> -> int), the final_augmented_cost_* options
  exposed in bindings/pyc3/c3_py.cc). Run: cd ~/ext/c3 && bazel run --define=WITH_GUROBI=OFF //compare:compare
  (copy: scripts/sim/multi_pin/dair_compare.py; problems from export_case.py).
- Same LCS / costs / weights / bounds / ADMM schedule: single pin +5.3 mm both; + neighbour ADMM 8: DAIR pin -4.2 mm,
  neighbour 9.5 mm vs ours -4.1 / 9.5; ADMM 16: -6.9 / 7.0 vs -6.7 / 6.9; their setting (ADMM 3, rho 3): +0.4 / 13.8
  vs +1.3 / 14.5. Only difference: our OSQP setup fails at 16 rounds where Drake's OSQP wrapper solves (numerical).
=> The phantom neighbour motion / backwards plan is inherent to C3+ on this two-pin problem (light pins, resting
   ground contacts), not a porting error. Push Anything at ADMM 3 is equally unconverged here; it presumably works on
   their hardware with heavier objects + 10 Hz feedback. Using it for pins needs an ALGORITHMIC change, not a fix.

### 2026-11-19 ~20:40 DAIRLab's multi-object settings in our port: still unconverged (src-40132)
- Fetched DAIRLab/dairlib push_anything_dev examples/sampling_c3/anything/parameters (docs/research/
  dairlib_anything_params/): multi-object = ADMM 3, rho_scale 3, N 7, u_lambda 1000 on pusher-object + object-ground
  but 1 on object-object pairs (and walls), object-object contacts planar (2 friction directions), mu per pair type
  (ee-object 0.42, object-ground 0.46, object-object 0.3), every object with a goal (same q).
- Added: C3Options.u_lam_oo (per-type projection weight), PlannerParams.mu_oo, LCS.kinds. Result at the 1345 push
  start (heavier mass also tested: worse): their object-object weight / friction / ADMM 16 / their full ADMM 3 rho 3
  setting -> violation 17-37, pin -7..+1 mm, untouched neighbour 7-15 mm phantom motion (single object: viol 1.2,
  +5.4 mm). Their own setting is unconverged in our port.
- Open question: is THEIR solver also unconverged here (works on hardware with heavier objects + 10 Hz feedback), or
  does our port have a multi-body bug? Decisive test: DAIRLab/c3 has Python bindings (bindings/pyc3, Bazel + Drake,
  Ubuntu 22.04): feed their solver our exact LCS matrices for this case and compare.

### 2026-11-19 ~20:00 multi-object C3 (user: pursue Push Anything, more general): ADMM does not converge with a 2nd body (src-40132)
Diagnostics (scripts/sim/multi_pin/, one C3 solve at the 1345 push-1 start, 8 ADMM rounds unless noted):
- Single pin: violation 57 -> 1.2 at round 8 -> 0 by round 11, every QP status 1, plan +5.3 mm toward the goal.
- + neighbour (16 mm): violation stalls 24-27; from round 12 OSQP "primal infeasible" (status 3). Violation sits on
  the GROUND contacts (pin 27, neighbour 19) and pusher-neighbour (18); the pin-pin pair converges (0.8).
- Not the LCS scale (fixed s = single value / x2 / x0.5: still 10-46). Not far contacts: a neighbour 17 cm away
  makes it WORSE (264-388); switching off pairs > 2 cm changes nothing (the relevant pairs are closer).
- lam >= 0 in the QP (new C3Options.lam_nonneg / lam_off_gap): single still fine (0.6), with a 2nd body OSQP reports
  infeasible - but the frozen LCS has an exact physical solution (everything at rest, complementarity 1e-11) that
  satisfies all QP rows: numerical. OSQP scaling 10 / eps_inf 1e-9 / 10k iter: QP solves (status 1) but ADMM still
  diverges (27-137), pin planned backwards 4 mm, untouched neighbour "moves" 9-11 mm.
=> Two problems: OSQP conditioning (fixable by settings) and ADMM convergence with a second free body (open). The
   paper runs multi-object at ADMM 3 (Table I) = unconverged by our measure; their objects are 10-100x heavier.
Next candidates: per-contact-type ADMM weights (G / U for object-ground vs pusher pairs), contact-force scaling per
body, a debug of the projection on resting ground contacts (lam must equal the weight, eta = 0), and dairlib's
multi-object settings for comparison.

### 2026-11-19 ~19:00 Push Anything multi-object C3 for pins: model OK, solve does NOT converge (src-40132)
- User: try Push Anything's neighbour handling (all objects in one LCS, object-object contacts, 'stay' goals) inside
  our high-level plan; neighbour tracking needed for it. Offline steps (scripts/sim/multi_pin/):
- Step 1, model (pair_test4.py: fine LCS as in C3's rollouts, pusher tracks a 5 cm/s set-point, gravity comp.): no
  pin-pin force before contact (gaps 30 / 16 / 5 mm: 0 N), contact carries B by A's travel minus the gap (30 -> 19 mm,
  16 -> 33, 0 -> 48-51), in line and across. The pin-pair LCS is right. (3 broken test set-ups on the way: constant
  2 N force, velocity override, missing pusher gravity compensation - not model errors.)
- Step 2a, e2e single push (1345 push 1; single-object baseline: graspable after 9.3 s): --multi 1 with stay weight
  0 / 20 / 200 x N 7 / 12: all worse (timeouts, neighbour stops, pin ends 40-45 mm from goal vs 30 at start), the
  weight had NO effect. Found: the pusher contact is with the NEAREST object only (paper rule) -> lcs ee_contacts="all"
  option (pusher pair per object, primary first) - still worse.
- Root cause (plan_compare.py / admm_sweep.py, one C3 solve at the push start): ADMM violation single 1.2 vs multi
  22-27 at 8 rounds; the multi plan has the pin moving BACKWARDS 4 mm and the untouched neighbour (16 mm away) moving
  9 mm = phantom forces again. 16 / 32 / 64 rounds: the QP fails (cost inf); rho 1.2 at 16: viol 11, neighbour 14 mm.
  Solve 83 ms single vs 180-1350 ms multi.
- Not taken to Isaac (would only measure a broken solve). Next if pursued: why the multi-object QP goes infeasible
  with more ADMM rounds (LCS scaling with the extra body, its ground contacts, rho schedule) - numerical work in
  c3plus before any physics comparison. Meanwhile the robot keeps the single-object C3 + high-level plan.

### 2026-11-19 ~18:10 pinpush_1425: re-approach after the rescan broken by my 1241 guard (src-40132)
- Scans 1 + 2 classical, hover end pose + background solve / plan worked (hover 4.5-6.9 s). Push 1 graspable 9.7 s;
  push 2 neighbour stop 16.1 s -> rescan -> replanned (whole-rest check: "rest now ends with 2 blocked, planned 0").
- Push 3: "at start" 15.9 cm instead of 3.3 cm: the 1241 guard branch "over the target pin, step deeper -> rise 0.5 mm"
  fired 3304 times on the move from the look pose (tracking noise made steps look deeper) and ratcheted the arm up.
  Then a repositioning descent landed 2.6 mm from the estimated outline (inside the 1-3 mm tracking / scan error)
  and pressed on a pin: 11.7 N vertical -> abort.
- Fixes: the guard rises only while the tool's lower edge is below the pin top (else it only blocks xy); descent
  clearance next to the target r + 2 -> r + 3.5 mm.

### 2026-11-19 ~17:40 offline end-to-end loop test; loop fixes; scan ends hovering, solve + plan during the move (src-40132)
- pinpush_1345 push 2 drove a pin ~100 mm: the freed pin sat at 13.7 mm (graspable) but the stop wanted margin + 2 mm
  for freed pins too -> freed pins use the plain margin (replay: stop at 7.7 s).
- declutter_loop.sh: the loop moved out of the session (scan / push hooks). scripts/sim/declutter_e2e.sh runs the SAME
  loop + pin_plan + pin_update offline; scan / push stand-ins: true poses + noise, SamplingC3 (real runner settings) +
  QSPin for every pin, pin-pin contact as minimum-translation push-out.
- Batch 1 (real scans 1345 / 1321 / 1310 + random seed 3): true graspable 2/8, 4/8, 4/8, 5/7. Found: neighbour stops
  counted as misses (2 in a row ended 2 runs), kept greedy plans ending with 2-4 pins blocked, sim without pin-pin
  contact. Fixed: neighbour stop -> rescan, whole-rest check for every plan, sim push-out.
  Batch 2: 5/8, 7/8, 4/8, 4/7 (20/31 vs 15/31 pins; 3 of 4 runs now end at the 8-push cap, no false "done").
- Scan: solve + the loop's plan run in the background right after the last image (PINSEE_THEN); the scan ends at an
  IK-checked hover pose over the cluster (home height + orientation) instead of lift + home (PIN_SCAN_END=home = old):
  ~8-9 s per scan saved (lift 3.6 + home 5.2 + home->look ~5.5 vs hover ~3 + ~2). Chain test on the 1345 scan: solve +
  plan 8.3 s. The hover path is NOT yet run on the robot.

### 2026-11-19 ~17:10 pinpush_1345 push 1 "stuck": plan / C3 mismatch on tool access -> head-only access check (src-40132)
- Not a hang: push 1 (#2, 3 cm in -y) cycled push / reposition every 6 s for 48 s (pin moved ~4 mm), then the sampler
  found no pusher spot at all (best = inf every solve) and the tool waited on the goal side of the pin until the 120 s
  timeout. Cause: declutter.access_ok checked a free strip behind the WHOLE pin outline, but C3 may only touch the
  HEAD (sample_parts=(0,)); behind the head the strip touched a neighbour (gap 0).
- Fix: access_ok head_only (default): strip behind the head, own shank also an obstacle, half width tool_r + 2 mm.
  With 4 mm (the sampler's clearance) 3 of 4 real scans planned only 1 push with 4-5 pins blocked although the robot
  did such pushes -> 2 mm. Replans: 1345 6 pushes / 0 blocked (the stuck push rejected), 1321 4 / 0 (greedy now
  solves it), 1310 5 / 0, 1241 5 / 0, 3.6-5.8 s each.
- NOTE: changed while the 1345 run was going (pin_plan starts per plan, so its later plans use it).

### 2026-11-19 ~16:50 multi-push planning: search over push sequences, 'best' planner default (src-40132)
- User: "why make it graspable in one move? the most optimal solution by our cost - perhaps 2 moves are better".
- declutter: vectorised poly distances (poly_dist_matrix): identical results on 2100 pin checks, grasp_clearance
  16 -> 0.44 ms, path_clear 11 -> 0.75 ms, plan_push 15.8 -> 3.0 s (same plan).
- declutter.plan_search: beam search (6 wide, <= 8 deep) over push SEQUENCES; intermediate pushes only need to be
  legal (target >= 2 mm from pins or no closer than before, tool access, path clear). Cost = per push (40 + 1000 x
  length [m] + 10 x |rotation| - w_sep x separation [mm]) + 100 per pin blocked at the end; beam ranked by cost +
  2 x clearance deficit [mm]. w_sep must stay < the push cost: at 1.0 every push "earned" up to -200 and the search
  pushed for its own sake; 0.1 works. declutter.sequence_cost scores any plan on that scale.
- Benchmark (~/ci_mpc_runs/plan_search, 20 random held-out clusters + 14 real scans, exact landing):
  greedy 32/34 sorted, 8 pins left, 111 pushes, 5 s | search alone 29-33/34 (worse with more candidates: 24 dirs /
  10 cm), 119-124 pushes, 9-12 s | best (greedy, + search only if greedy leaves pins blocked, cheaper cost wins)
  33/34, 4 pins left, 112 pushes. Search was cheaper only where greedy got stuck (pinpush_1321: greedy 2 pushes / 4
  left, search 4-7 pushes / 0 left); rand513 neither (search found no legal first move with 16 dirs / 7 cm).
- pin_plan --planner best (default): kept-plan check for search plans simulates the rest on the tracked list (legal +
  ends no worse than planned); 'loosen' steps (no pin freed by the step) run to their target (--loosen-tol 8 mm, no
  graspable stop). Session retries a push once when /joint_states is missing at start (1321 push 3, 1313).
- pinpush_1321 (live): wrist Gemini videos recorded (~4900 frames each) and in the replay.

### 2026-11-19 ~16:30 pinpush_1321: why only 2 pushes were planned (src-40132)
- Scan 1: 8 pins, 2/8 graspable; pin_plan planned only #7, #4. With both pushes landing as planned, 4 pins stay blocked
  (#1 / #3 / #6 touching: clearance 0; #5 7.9 mm) and plan_push finds NO valid single push: every candidate (24 dirs
  x 3-10 cm x 3 yaws per pin) fails - target overlaps a pin 713, no tool access 304, not graspable at target 86, path
  blocked 49. plan_push only accepts pushes that make the pushed pin graspable (or free another) in one go, with a free
  25 mm strip behind the pin: a dense core has none. The run would replan on the real state after #4.
- The rescan after push 2 was the neighbour guard (pin #4 within 0.6 mm of another pin: contact or track swap), not
  the plan length.
- Fix: the loop reported "DECLUTTER DONE: every pin graspable" whenever the planner returned nothing, also with pins
  still blocked. Now: summary n_graspable / n_pins; "stuck" -> confirm scan -> "DECLUTTER STOPPED: no valid push
  left, k/n graspable".
- Open: "loosening" pushes for dense cores (a push that only increases the gaps, pushed pin not yet graspable),
  to be tested planner-only on the held-out clusters before the robot.

### 2026-11-19 ~16:10 replay: video playback fixed, wrist Gemini videos added (src-40132)
- User: "the ZED video is not playing". Cause: while playing, every frame re-seeked the video when it was > 0.3 s off
  the page clock; a seek takes longer, so the video kept seeking and never played. Now the playing video IS the clock
  (frame wall times), the others follow (re-seek only > 0.6 s off and not mid-seek); play loop on a 40 ms timer
  (rAF did not run in headless Chrome, which hid this in my tests). Headless check: t 150 -> 155 s in ~5 s at 1x with
  3 videos.
- ros_video_recorder.py: wrist Gemini colour topics -> cam_<name>.avi (+ frames.csv), 15 fps, RELIABLE depth 1 like
  pin_tracker (best effort: 1 of ~120 1.3 MB frames arrived in the fake-topic test; reliable: 46 in ~3 s). Session
  pinpush starts it (CAM_VIDEO=0 = off), cleanup converts every avi to mp4 (-g 15, faststart). replay.html shows all
  videos in a grid + the ZED zoom.

### 2026-11-19 ~15:50 pinpush_1310: classical scan live, video + replay live; loop bug (mine) stopped it after 1 push (src-40132)
- tool_1305 (re-grip): ZED tip 276.4 mm, wrist SAM +3.0 (same +3.0 as tool_1142: steady wrist bias), depth +7.6.
- Scan: classical, coverage 1/8 views, 8 pins, trusted. Plan 4 pushes (33 s). Push 1 (#7) stopped graspable after
  15.0 s; pusher came 1.4 mm from pin #0 -> pin_update RESCAN.
- BUG (b104328, mine): the LAST_AFTER assignment sat between the pin_update pipeline and `${PIPESTATUS[0]}`, so the
  loop read the assignment's status (0) and planned / pushed on the untrusted tracked list; push 2 correctly REFUSED
  it and the loop stopped. Fixed: PU_RC=${PIPESTATUS[0]} right after the pipeline.
- Video: 2579 frames 1280x720 @ 15 fps, colour, synced (0-171.9 s). Seeking needed keyframes: libx264 default GOP 250
  left the page black after a seek in Chrome -> conversion now -g 15 + faststart (1310's file re-encoded).
  Tracker: relocate 1, no flips in this push.

### 2026-11-19 ~15:30 pinpush_1241 (first run with the run plan): 5 pushes OK, push 6 force abort from a tracker head flip (src-40132)
- Plan: scan 1 -> 5 pushes planned (#4 #5 #1 #3 #6, 31 s); kept 4x (0.1-0.2 s), replanned once after push 3 ("target
  overlaps", 26.6 s). Pushes 1-5 all stopped "graspable" after 17.4 / 16.4 / 14.9 / 1.3 / 10.5 s; 5/7 graspable before
  push 6. Push 1: pusher came -1.3 mm into pin 6's outline -> rescan (scan 2, as designed). Both scans still used SAM
  (old 3-pin-blob rule; fixed in 0d6f560 after the run started).
- Push 6 ABORT, external force 8.4 N (vertical): the wrist pin tracker's relocation (track lost > 1 s, tool occluding)
  accepted a detection with head and shank swapped twice (yaw -30 -> -200 deg at 5.9 s and 16.9 s); the estimate
  jumped ~7 mm, C3 saw the tip 3 mm inside the pin and, after a stale-track lift to 11 mm (tip bottom below the 10 mm
  top), moved further in over the head -> pressed on it.
- Fixes: pin_tracker relocation keeps the head direction (seed the hypothesis nearest the estimate's yaw, refine,
  drop if > 60 deg off); push_c3plus_real guard: over the target pin above push height, xy moves deeper in are blocked
  and the tip rises; pin_plan --ref-pins (tracked list numbers a rescan: pin #4 had come back as #7) and --done on
  a post-push rescan (the executed step is dropped; in 1241 that only happened by the renumbering accident); plan
  step logs show "#id (list index i)".

### 2026-11-19 ~15:00 run replay: ZED colour video + replay.html per pinpush run (src-40132)
- User: save a ZED RGB video to replay; a viewer with the plan, the trajectory to follow and the tracking.
- zed_publisher.py --video X.avi (+ X.avi.frames.csv wall times): LEFT colour, MJPG 15 fps during the run (cheap);
  session cleanup (robot stopped) converts it to H.264 zed_video.mp4 (nice 19, libx264 veryfast) and deletes the avi.
  pinpush preset on by default (ZED_VIDEO=0 = off).
- run_replay.py <run> -> <run>/replay.html (self-contained, file://): one timeline over the run (play / speed / scrub,
  space / arrows, #t=SECONDS deep link), top-down: current pin_plan plan (numbered pins, graspable, clearances,
  planned pushes), per push the goal, tracked pin + trail, pusher + trail, set-point, latest C3+ plan (object knots,
  pusher knots, sent path; candidates optional); ZED video + a zoom on the pins (crop from the calibrated ZED pose)
  synced by frame wall times; HUD + clickable event list (scans, plans, push start / stop / result).
  Tested on pinpush_1241 with a stand-in video from its 1 Hz ZED stills (headless Chrome screenshots). The live
  recording path is NOT yet run with the camera. The per-push dashboard replay (dashboard.py) is unchanged.

### 2026-11-19 ~14:10 classical splits: SAM fallback only when a pin is actually missing (src-40132)
- Live fallbacks to SAM (pinpush_1217 scan 2: 45.9 s, 1241 scans 1-2) all came from the rule "any view has a blob of
  >= 3 pins". Forced classical on those scans = SAM within 1.6 mm / 1.9 deg, same 7 pins.
- pin_classic.fit_multi: k-means splits with 3 seeds and n / n + 1 pins, joint XOR refinement, best by XOR + 0.5 pin
  area per pin; a split is kept only if the pins explain the blob (union IoU >= 0.70) and no pin hides > 20 % under
  the others; otherwise that blob is dropped in that view (other views cover it). 50 multi-pin blobs on 17 saved
  scans: 49 kept (IoU 0.82-0.96, incl. 3- and 4-pin blobs), 1 rejected (overlap 0.53).
- New fallback rule (tool_session_real auto): pin_classic.uncovered = largest pin-pixel blob not explained by the fused
  pins, per view. Normal scans: <= 2 / 8 views >= 0.5 pin; one fused pin removed: 7-8 / 8 views -> SAM when >= 4 views.
- All 17 saved scans classical, trusted, same pins as SAM (13 with a SAM reference: max 1.7 mm, 0 missing), 0.7-5.3 s.
  1217 scan 2 / 1241 scan 1 in auto mode now: classical, 2.6 / 4.3 s (SAM was 45.9 s).

### 2026-11-19 ~13:40 run plan with numbered pins + "what the planner believes" images (src-40132)
- User: number the pins, plan the push sequence, go pin to pin, take the handled pins' motion into account, show what
  is graspable at the end. `scripts/real/pin_plan.py` (session loop, PIN_PLAN=0 = off): the full sequence (the
  runner's own rule: near misses last + plan_push w_sep) is planned on every trusted scan; after a push the next step is
  re-checked on the tracked list (pin still needs it or frees a pin, target free / graspable, tool access, path clear)
  and only re-planned when invalid. Pin numbers stay over tracked lists (same order) and rescans (nearest <= 15 mm).
  push_c3plus_real --push-plan executes step 1 (no 11 s plan_push per push). Images: <scan|push>/plan.png after each
  plan, <run>/final_graspable.png at the end (top-down pins, finger pads + 12 mm margin, clearances, planned pushes in
  order, newest ZED still beside it).
- Replay on pinpush_1217's lists: full plan 41.6 s once; kept steps 0.1-0.2 s; replans 2.5-19 s with the reason
  ("pin already graspable and frees nothing", "not graspable at target"). Not yet run live.

### 2026-11-19 ~13:00 pinpush_1217: 8 pushes, stop rules work; blocker pushes stopped too early -> fixed (src-40132)
- 8 pushes (PIN_LOOP cap), 2 scans (scan 1 classical 3.5 s; confirm scan 2 fell back to SAM, 45.9 s: one view had a
  4-pin blob), no neighbour stop, no rescans needed by pin_update. Real pushes 1 / 2 / 4 / 5 stopped "graspable" after
  8.9 / 9.8 / 4.7 / 59.0 s. After push 5 the tracked list said 7/7 -> confirm scan found pins short again.
- Bug: pushes 3 / 6 / 8 (and probably 7) were BLOCKER pushes (pushed pin already graspable; the push frees a
  neighbour) and stopped after 0.4-1.3 s because push_status only checked the pushed pin. Fix: declutter.freed_by
  (pins ungraspable now, graspable with the pin at the target) -> push_status(need=...) waits for them too. Replay:
  the old rule stopped pushes 3 / 6 / 8 at once, the new one does not.
- End state: the final tracked list is 7/7 graspable but borderline (grasp clearance 13.0-16.2 mm vs 12 mm), NOT
  confirmed by a scan (cap reached).

### 2026-11-19 ~12:30 pinpush_1152 analysis -> declutter stop rules + separation goal (src-40132)
- pinpush_1152 (first run with --declutter-cost --admm 8, tool_1142, classical scan 7 pins in 3.2 s): push 1 TIMEOUT
  120 s, err 52 mm / 167 deg. Mechanisms: (1) the goal needs the pin centre within 5 mm (pos_tol); the pin was free at
  35.5 s but C3 kept correcting, overshot and SPUN it 60 -> 276 deg (declutter cost: yaw nearly free); tool came within
  1.8 mm of pin 6; (2) t ~106 s the wrist tracker slid from pin 3 onto pin 6 (four ~7 mm steps), C3 then steered pin 6;
  (3) nothing kept the PUSHED pin away from the others (keep-out covers the tool only: held up 1926 times).
  Scan_2 then aborted at see_2: move_monitor exit 4 (controller switch not confirmed), no reflex; retreated home.
- User design: the HIGH-LEVEL planner owns the distance to the other pins (goal pose); C3 has no neighbour term.
  Implemented (real defaults, Isaac flags):
  * goal: plan_push w_sep 1.0 / r_cap 3 cm (the 11-17 separation term; it lost then because C3 could not finish the
    longer pushes - now the push stops once graspable). Saved scans: same pin + 3 cm length, gap at the goal 1200
    14 -> 34 mm, others unchanged.
  * declutter.push_status: stop when the tracked pin is graspable (margin + 2 mm) -> success; stop + rescan when its
    footprint is < 1.5 mm from another pin (below path_clear's 2 mm, so only deviations trip it; catches contact and
    track swaps). Replay of 1152: graspable at 35.5 s (instead of 120 s wandering), neighbour at 91.2 s.
  * real: --w-sep --sep-cap --no-stop-graspable --stop-buffer --neighbour-guard; Isaac: --w-sep --stop-graspable
    --stop-buffer --neighbour-guard (off by default). NOT yet run in Isaac (robot session) -> next batch: PDGc8 vs
    PDGc8 + stop + guard + w_sep.

### 2026-11-19 ~11:30 ZED had moved 2.5 deg overnight -> zedcal_1121 installed; tool_1112 tip from the ZED (src-40132)
- tool_1112 (`tool grip tipcal zedtip`): zedsolve failed on all 6 pairs ("no tool/background contrast along the axis").
  Cause: not contrast, the ZED pose. The predicted shaft was 35-40 px beside the real one; static scene vs 11-18
  shifted 35-38 px (phase correlation on robot base / table edge). zedcal_1121 (1 placement, 0.256 px): 2.48 deg,
  (-15, -10, -2) mm vs the 11-18 10:35 pose -> push_cams_real.yaml. The ZED did not move between tool_1112 and
  zedcal_1121 (0.1 / 0.5 px), so zedsolve was re-run OFFLINE on the tool_1112 images: 6/6 pairs, spread 0.65 mm.
- Tip (flange z): ZED 276.1 mm, wrist SAM two-ray 277.7 (+1.5), wrist depth end 287.8 (+11.7, wrong today); 11-18
  tool_1037 was 269.5 -> the new grip holds the screwdriver ~6.6 mm lower. tool_tip.yaml = ZED axial (backup
  tool_tip.pre_zedsolve.yaml). Lesson: a zedtip FAIL "no contrast" = check the ZED pose first (project the axis).

### 2026-11-19 ~11:15 pin_tune decl retune restarted: first run never touched the pin (src-e2)
- Bug: `--space decl` dropped `cp.z_push` from the search, so ControllerParams fell back to its default 0.031 m (box
  height) and the pusher swept 18 mm above the 10 mm pin. Gen 0 (11 configs x 16 episodes, 64 min): 0 mm moved in all
  176 episodes, every score = 60 s + 2 * start error. Archived as `~/ci_mpc_runs/pin_tune_decl_BROKEN_zpush`.
- Fix: decl FIXED now also pins `cp.z_push 0.008`, `cp.w_Q 8000`, `run.max_speed 0.10` (V6 / ladder-PDGc8 values);
  a guard raises if no pin moves in a whole generation. Sanity episode (seed 1, PDGc8): reached in 7.2 s, moved 27 mm.
- Relaunched 11:10, then **killed 11:20 (user decision)**: tuning was worth ~+4/48 goals vs ~+14 from the declutter
  cost, and the cheap sim cannot rank PDGc8 vs PDG, so its pick would need Isaac anyway.
- **Next (after the user's robot runs; they say when):** Isaac one-lever A/Bs on the declutter batch, 11 scenes x 2 runs
  each: PDGc8 vs PDGc8 + `progress_loops` 12 (vs 32); PDGc8 vs PDGc8 + `buffer_distance` 0.035 (vs 0.015). Both
  directions agreed across the admm-3 and admm-8 cheap-sim tunes. Count only differences >= 3 scenes (6/11 flip noise).

### 2026-11-19 ~09:30 classical pin detector (flat-field + threshold + CAD fit) matches SAM on all 11 real scans, ~25x faster (src-40132)
- User idea: divide out the table, threshold, overlay the CAD pin. `scripts/real/pin_classic.py`: V = max colour
  channel (blue marker ink stays bright), table background = normalised convolution over table-only pixels
  (sigma 1.5 pin lengths, 2 passes), pin = V/bg < 0.75, close + contour hole fill; blob -> n = round(area / rendered
  pin area); n = 1 -> pin_fit.fit_mask, n = 2-4 -> k-means split + joint XOR refinement; same fusion / gate as pinsee.
- Offline on the 11 saved pinsee scans (8 wrist views each), reference = the SAM result (pins.json):
  **11/11 same pin set (68/68 pins matched, 0 extra), median offset 0.7-1.1 mm, max 2.2 mm, axis max 7.2 deg, 0 head
  flips, all trusted.** 2 single-view detections in each 8-pin scan come from the touching pair (2-pin blob split).
  Time per scan: classical 0.8-1.4 s CPU vs SAM ~30 s GPU + 2-3 s fit.
- Bug found on the way: a hole fill by flood fill from the crop corner filled the whole image when the corner was dark
  (tool edge) -> contour fill.
- Caveats: reference is SAM, not ground truth (both agree to ~1 mm, spread 1.3-2.4 mm); these scenes have at most
  touching PAIRS; 3+ pins in one blob or crossing pins untested (SAM's real advantage). Proposal: classical by default,
  SAM only for blobs with n >= 3, a low blob fit IoU, or a failed trust gate.
- Orientation: the 7.2 deg max came from ONE view (1200 see_3_camera_2) where a pin was cut by the image edge -> fit
  10 mm / 55 deg off, pulled the 8-view mean. Fixes: pin_classic skips fits whose silhouette leaves the image;
  pin_fit.fuse (shared with the SAM path, live pipeline) drops members > 5 mm / > 12 deg (axis) from the cluster
  median when >= 3 views. Rerun vs SAM re-fused the same way: **axis max 2.9 deg (was 7.2), pos max 1.7 mm**, still
  11/11. The SAM side had the same kind of outlier (1200 pin 2: one view at 116 vs ~102 deg). Remaining 1-3 deg is
  per-view noise: a pin is ~45 px long at 848x530, 1 px at the end ~1.3 deg.
- **Wired into the robot scan (tool_session_real.py `--pin-detector auto|classic|sam`, default auto):** classical
  first (raw wrist image undistorted like the SAM job); SAM only if the classical gate fails or a blob holds >= 3
  pins. Writes cfit_/cmask_ overlays, pins.json gets `detector`. Offline pinsee_solve on copies of 3 scans:
  classical 1.0-1.4 s total, same pins as the saved SAM result (pos max 1.6 mm, yaw max 2.0 deg), all OK;
  `--pin-detector sam` path still works (39 s, 8/8 OK). Not yet run live.

### 2026-11-19 ~09:30 pin_tune: admm-8 retune held-out, cheap-sim vs Isaac rank check, retune around PDGc8 started (src-e2)
- admm-8 retune (old cost, 15 x 8 x 12), 48 held-out: V6 CVaR 237.1 / 11 reached | cma_mean 171.0 / 15 | cma_best
  201.1 / 16. Small gain, old cost = Isaac's losing PDG8 setup -> direction only. Consistent directions over both runs:
  progress_loops ~1/3 of V6 (9-18), c3_to_repos_frac_pos down (0.30-0.41, bound), buffer_distance 35 mm (bound);
  z_push no effect, max_speed time-only, w_Q flips with admm. Details: docs/c3plus_hyperparameters.html#tuning.
- Rank check, cheap sim on the Isaac rungs (48 held-out, same seeds): PDGc8 CVaR 172.7 / 26 reached / distance covered
  median 75 % (worst 25 %: 27 %) | PDG 112.9 / 22 / 77 % (66 %) | PDG8 227.3 / 12 / 27 % (-25 %).
  Isaac: PDGc8 17/22 > PDG 11/22 > PDG8 2/5. PARTIAL agreement: PDG8 worst in both and the declutter cost rescues admm 8
  (12 -> 26/48, vs +4 from tuning: the cost change is worth ~3x the parameter tuning), but the cheap sim cannot separate
  PDGc8 from PDG (more goals, worse tail). -> use it as a filter, Isaac as the judge.
- Running: `pin_tune.py --space decl --gens 15 --lam 10 --eps 16 --heldout 48 --workers 24` (around PDGc8: admm 8 +
  declutter cost + N 12, 6 settings, position-only score) -> ~/ci_mpc_runs/pin_tune_decl, ~8 h, nice 19.
  (retune later killed, see the 11:15 entry)

### 2026-11-19 ~01:55 Isaac declutter batch: declutter cost + converged ADMM (PDGc8) wins, 9/11 vs 5/11 (src-40132)
- `~/ci_mpc_runs/isaac_c3plus/pin_learn`, 11 scenes (0-6 synthetic, 7-10 = the real 1134/1200/1214/1254 clusters
  from pinsee), 1 run each, cap 8 pushes, grasp rule head-only + 12 mm margin. `declutter_report.py`:
  | config | what | all graspable | real 7-10 | reached pushes | viol |
  | PDG    | old cost, admm 3 (baseline) | 5/11 | 3/4 | 33/78 | 25.0 |
  | PDG8   | old cost, admm 8 (5 scenes, dropped) | 2/5 | 2/4 | 2/33 | 1.4 |
  | PDGs   | old cost + switch_frac 0.2, admm 3 | 5/11 | 3/4 | 27/69 | 17.3 |
  | PDGc   | declutter cost, admm 3 | 1/11 | 0/4 | 7/86 | 31.7 |
  | PDGcp  | phased declutter cost, admm 3 | 0/11 | 0/4 | 1/88 | 35.7 |
  | **PDGc8** | **declutter cost, admm 8** | **9/11** | **4/4** | 18/70 | 1.4 |
  | PDGcp8 | phased declutter cost, admm 8 | 8/11 | 4/4 | 9/64 | 1.5 |
- Mechanism: the cost and the ADMM convergence only work together. With converged ADMM (no phantom propulsion) the old
  cost made C3 passive (pushing loses to the spin/quat terms, offline +109 %); the declutter cost makes real pushes
  win, so converged C3 now commits (PDG8 2/5 -> PDGc8 9/11). At admm 3 the new cost is WORSE (1/11, 0/11): the plans
  are driven by phantom ground forces (viol ~30) and the old cost's successes there were accidental; with less
  pose pull the phantom plans drift less into the pins (collateral moved 8-15 mm) but also push less.
- Caveat: "reached" (a push reaching its own goal) stays low for PDGc8 (18/70) but it still declutters: pushes stop
  short but move pins far enough to free them. Repositions per push did not drop (~18). Phased (switch_frac 0.2)
  is no better than plain position cost on this task. n = 1 per scene, Isaac is non-deterministic ->
  repeat PDGc8 vs PDG running (`pin_learn_rep2`, ~3 h, ends ~05:00).
- **Repeat (`pin_learn_rep2`, 04:50): holds, smaller margin.** PDGc8 8/11 (real 3/4), PDG 6/11 (real 2/4). Both runs
  pooled: **PDGc8 17/22 vs PDG 11/22; real clusters 7/8 vs 5/8.** Per scene (successes of 2): PDGc8 better on 5 scenes
  (0,1,4,6,7), worse on 1 (scene 2: PDGc8 0/2, PDG 1/2), equal on 5. PDG flips on 6/11 scenes between identical
  runs, so single-run deltas of 1-2 scenes are noise. PDGc8 is consistently weak on push accuracy (reached 12/70)
  and repositions (19/push); sim time slightly longer (630 vs 513 s median).
- **Next:** real robot with `--declutter-cost --admm 8` (+ eval_workers 2) if rep2 holds; then the push accuracy /
  repositions (two-stage solve for the friction dead zone) and the heuristic ablations against PDGc8.

### 2026-11-18 ~16:40 pin_tune at admm 8: the admm-3 tuning does NOT carry over; retune started (src-e2)
- Same 96 held-out seeds, planner admm 8 (code at ~13:45):
  | config      | CVaR25 | mean  | reached (admm 3 -> 8) |
  | V6          | 244.5  | 137.7 | 39 -> 22/96 |
  | cma_mean    | 162.1  | 110.3 | 54 -> 16/96 |
  | cma_best    | 171.2  | 118.1 | 49 -> 12/96 |
  | V6 + real 1254 (buffer 10 / clearance 8 / loops 32) | 239.9 | 137.6 | 23/96 |
  cma_mean keeps the best CVaR but reaches the goal least often: the 13:45 tuning fitted admm-3 behaviour. Median final
  error V6 8.6 -> 34.1 mm, cma_mean 4.6 -> 20.7 mm.
- Paired check on the current code (b8af04c, V6, 8 held-out seeds, scratch diag): admm 8 is in contact with the pin
  1.5-18x longer than admm 3 (e.g. 1054 vs 58 plant steps) but ends further off on 5/8 seeds; reached 1/8 vs 2/8. Same
  symptom as real pinpush_1254 (pin now moves, drifts sideways, many repositions): the cheap sim reproduces the real
  admm-8 behaviour, so push ACCURACY, not phantom propulsion, is now the bottleneck in sim too.
- Retune: `pin_tune.py --admm 8 --gens 15 --lam 8 --eps 12 --heldout 48 --workers 6` (nice 19, beside the Isaac
  ladder; the first 20 x 10 x 16 launch ran ~2 h per generation at admm 8 = ~40 h, restarted smaller) ->
  ~/ci_mpc_runs/pin_tune_a8. Caveat: the planner is still changing (switch_frac / warm start commits 14:38-14:57); the
  run uses the code as imported at start (b8af04c).

### 2026-11-18 ~13:45 pin_tune CMA-ES done: tuned C3+ beats V6 on 96 held-out episodes, but tuned at admm 3 (src-e2)
- 30 generations x 12 configs x 24 domain-randomised QSPin episodes (plant c_scale 0.5-3, mu_push, tracker rate /
  latency 30-150 ms / noise, tool offset +-2 mm), score CVaR25 + 0.2 mean. sigma 0.19 -> 0.08.
- HELD-OUT (seeds 1e6.., never tuned on), 96 episodes each:
  | config   | CVaR25 | mean | reached | t_med [s] |
  | V6       | 115.7  | 70.7 | 39/96   | 25.4 |
  | cma_mean | 89.5   | 47.6 | 54/96   | 12.2 |
  | cma_best | 93.4   | 54.3 | 49/96   | 19.0 |
  cma_mean: w_Q 40000 (AT the upper bound), w_Q_pos 15100, progress_loops 18, buffer 13.7 mm, clearance 11.8 mm,
  repos_height 21 mm, c3_to_repos_frac_pos 0.37, z_push 7.8 mm, max_speed 0.194 (bound 0.20). Mechanism (reading the
  values): heavier goal weight + earlier switch to repositioning + lower, faster repositioning = fewer slow C3 phases.
- CAVEAT: the planner ran admm_iter 3, which src-40132 found leaves ground complementarity unconverged (phantom pin
  propulsion, 15:40 entry); real runs now use admm 8. The tuned values may partly fit admm-3 behaviour -> re-scoring
  V6 / cma_mean / cma_best / V6 + the real 1254 settings (buffer 10, clearance 8, loops 32) at admm 8 on the same 96
  held-out seeds: `pin_tune.py --admm 8 --eval-cfgs ~/ci_mpc_runs/pin_tune_admm/cfgs.json` (niced, 10 workers, next to
  the Isaac ladder). max_speed 0.19 is near the bound and 2x V6: check against the real robot's push accuracy first.

### 2026-11-18 ~17:00 Robot day over; overnight Isaac ladder with today's learnings (src-40132)
- **Real state:** wrist-scan perception works (6-8 pins, 8/8 views, 1.5-2.5 mm); first complete declutter pinpush_1150
  (6 pins, 2 pushes). Grasp rule now 12 mm, head only. ROOT CAUSE of hover / reposition loops = unconverged C3
  complementarity (admm 3: phantom ground "propulsion" in 98 % of plans); admm 8 removes it (viol ~2) and the pin moves
  (pinpush_1254) but drifts / repositions a lot. Last real run pinpush_1313: runner saw no /joint_states in 5 s after the
  scan (DDS discovery; robot state was continuous) -> wait 20 s.
- **Real command (last used):** `pinpush --tool .../tool_1037/tipcal/tool_tip.yaml --pin-hint auto --set
  cp.progress_loops=32 --admm 8 --set cp.buffer_distance=0.010 --set cp.sample_clearance=0.008 --set cp.eval_workers=4`.
- **Running overnight:** `~/ci_mpc_runs/isaac_c3plus/pin_learn_queue.sh` (waits for the other session's pin_tune PID
  997002, resumed 13:16), smoke PDGhk8b s7, then batch 1 PDG / PDG8 / PDGhk8b and batch 2 PDGh / PDGhk / PDGhk8 on
  scenes 0-10 (7-10 = today's real clusters 1134 / 1200 / 1214 / 1254) -> `~/ci_mpc_runs/isaac_c3plus/pin_learn`.
  Read with `scripts/isaac/declutter_report.py ~/ci_mpc_runs/isaac_c3plus/pin_learn` (done, pushes, reached,
  repos/push, viol, sim time, off-table, collateral). Earlier Isaac PD runs: grasp margin 4 mm + shank grasps + admm 3
  (report: viol 22-25, 14-18 repos/push) -> not comparable to PDG*.
- Questions for the morning: does admm 8 alone (PDG8) fix the repositioning in sim? Which rung helps / hurts? Then:
  replace heuristics by planner changes where the ladder says so (user: "a lot of heuristics").

### 2026-11-18 ~18:30 Fixed-mode test: exact-LCP rollouts scored with C3's own cost -> two causes
- Method: input sequences rolled out through the planner's own LCS with the EXACT LCP (Lemke, rebuilt every step), scored
  with C3's stage cost (same Q, R, goal); pin at rest, tip on the head side, goal 3 cm sideways.
- (1) COST: a real push LOSES in C3's own cost. Tip-speed-controlled push 40 / 60 mm/s vs no push: +9738 / +35149.
  Terms (no push / 40 / 60): obj position 8640 / 8009 / 6377 (gain), obj ANGULAR VELOCITY 0 / 9037 / 27266 (w 400),
  QUATERNION 0 / 1024 / 6710 (w 8000: a 3 cm declutter goal is inside switch_dist 5 cm -> 'crossed' pose cost from
  the start), tip velocity 0 / 308 / 3433. In the model a push rotates the pin 34-75 deg (realistic: it rests on the
  head, real pins turned 20-60 deg). Position-only: +5314 / +17301; position-only + no spin penalty: -334 / +260.
- (2) SOLVER: with position-only + no spin penalty the push is cheaper, yet converged C3 (admm 8 / 20) still plans
  2.0 / 0 mm -> the static-friction dead zone (below mu m g = 0.10 N nothing moves, no slope) is real; admm 3 crosses it
  only with phantom ground forces.
- Even favourable, the gain is small (-334 of ~8700): 0.5 s horizon, tip velocity weight 75000 per (m/s)^2.
- Next: declutter cost (position-only, no spin penalty, lower tip-velocity weight, longer horizon) + a two-stage solve
  (loose rounds find the mode, then fixed-mode exact solve) -> judge in Isaac vs the pin_learn ladder.

### 2026-11-18 ~18:00 Why converged C3 does not commit to contact (offline probes, pin from contact / gap, 3 cm sideways goal)
- Ruled out: (a) no gradient from a gap: converged C3 (admm 20) still moves the tip 13 mm in from a 15 mm gap;
  (b) rotation from pushing ahead of the COM: contact x -3..+12 mm along the pin gives the same 2.3 mm (admm 8) / 0 mm
  (admm 20), yaw ~1 deg; (c) the support model (pin parts: only the HEAD has support=True; best / corners / all);
  (d) ADMM cold start: warm start (new optional C3Plus.solve(warm=...)) and seeding an explicit pusher force up to 0.1 N
  -> still 0 mm, the solve lowers the seeded force to ~0.05 N; (e) projection weights u_lam 500 -> 0.5: admm 20 still 0.
- Established: the exact LCS CAN push the pin (constant 0.08 N push: 8.5 mm in 0.5 s, i.e. the model is not the blocker);
  converged C3 keeps the pusher force below mu m g = 0.10 N (pin static); admm 3 "moves" the pin with phantom ground
  forces (pusher force only 0.002-0.004 N).
- Hypothesis consistent with all of it: the static-friction DEAD ZONE. Below 0.10 N nothing moves (zero benefit, only
  cost), so a local solve never climbs over the threshold; the loose ADMM smooths the dead zone (relaxed ground friction)
  = the slope that finds contact AND the phantom motion. Direct test next: the QP with the mode fixed (pusher in contact,
  pin sliding) vs "no push" cost. Candidate fix: two-stage solve (loose rounds to discover the mode, then fix the mode
  and solve exactly).

### 2026-11-18 ~16:30 pinpush_1304: abort on the pin's top edge (guard ended too early); runner hang fixed properly
- Push 1 (pin 6, 3 cm, admm 8 / buffer 10 / clearance 8): repositioning parked the tip ~5 mm from the pin at 19 mm; the C3
  phase descended AND closed in; at tip bottom 8.6 mm (< 10 mm top) the descend-first guard switched off (it was "tip
  above the pin top - 1 mm"), the last 3 mm sideways landed on the head edge, -8.7 N -> abort. Tracking was stable (pin
  379 +- 0.5 mm, age < 0.07 s): guard logic, not perception; the closer touch-downs (buffer 10) left only ~5 mm.
  -> guard now active until the tip is within 1.5 mm of push height.
- Hang: killing only the solver process left its eval workers (grandchildren) alive -> kill the whole /proc tree below
  each solver process. Fake: both runs exited by themselves, no processes left.
- Fake, pin 6 scenario, admm 8 + buffer 10 / clr 8 + workers 4 + new guard: reached 117.9 s (4.7 mm) / TIMEOUT 14.9 mm,
  30 repositions each, guard holds 3067 / 3445 (~15 s of each run). Slow: next lever = why so many repositions.

### 2026-11-18 ~16:05 First real run with converged C3 (pinpush_1254: --admm 8, buffer 10 / clearance 8, eval_workers 4)
- ADMM violation median 2.1 (p90 3.5; admm 3 runs ~50), cycle 83 ms. The pin now MOVES (6.6 cm total, was ~2 cm in
  1214) but drifted sideways: x toward the goal (380 -> 356 mm, goal 352), y 6 cm off (-67 -> -128, goal -74), yaw
  102-151 vs 113, 29 repositions, TIMEOUT 54 mm. Next problem = push accuracy, not phantom propulsion.
- User: (1) a pin with "lots of margin" got pushed: pin 3 had 11.8 mm clearance vs the new 12 mm margin (0.2 mm short),
  only 2/8 graspable at 12 mm -> `--near-miss 0.0015`: pins short by < 1.5 mm move only after every clearly blocked pin.
  (2) home between pins: the --clear-pose was for the ZED-only loop -> dropped when pins come from the wrist scan; the
  next push starts from the lifted end pose (a scan still goes home itself). (3) "stuck": the push finished, then
  finish() hung in pool.shutdown (eval_workers' nested pool in the solver process never exits) -> no-wait shutdown +
  terminate the workers.

### 2026-11-18 ~15:40 ROOT CAUSE of "approaches but never pushes" (pinpush_1214): unconverged C3 complementarity
- pinpush_1214 (8 pins, 1 push, timeout 120 s): C3 phases kept the tip ~12 mm from the pin, the pin did not move.
  Logged plans: in 180 / 1040 the tip never touches the pin in the horizon yet the pin moves 7.6 mm in step 1.
- Replay (scripts/real/replay_c3_plans.py, logged states through the planner): with admm_iter 3 the GROUND rows violate
  complementarity (lam*eta up to 3, ADMM violation 121 -> 81 -> 52); the ground forces give the resting pin -0.13 m/s
  toward the goal with zero pusher force; the exact LCP with the same input gives 0. 98 % of plans predict > 2 mm pin
  travel without real contact. Not perception (track 1.4 mm, scans 0.1-0.4 mm, phantom track velocity irrelevant), not
  the Anitescu mu v dt term (~1.5-2 mm), not face extent (C3Options.face_slab: 98 -> 96 %).
- admm 6 / 8 / 10 / 20: phantom plans 17 / 4 / 0 / 0 %, real-contact travel 8.4 / 5.1 / 3.7 / 0 mm, 31-69 ms per candidate.
- Closed loop, fake robot, one seed each (1214 pin 5 = 5 cm; 1200 pin 2 = 3 cm):
  admm 3 / buf 15: timeout 22.7 mm | reached 16.8 s.  admm 8 / buf 15: timeout 24.4 | timeout 28.8 (cycle 240-255 ms).
  admm 8 + buffer 10 / clearance 8 + eval_workers 4: timeout 8.9 mm (best so far) | reached 90.9 s (21 repos), cycle
  86-98 ms, ADMM violation median 1.3-1.8 (admm 3: 14-33).  admm 3 + buf 10 / clr 8 + workers 4: timeout 26.3 | reached 9.7 s.
  (buffer 6 < clearance 12 rejected every sample: invalid config.)
- Runner logs the last-round ADMM violation per solve (log.jsonl `viol`) and warns above --viol-warn 10 (median of 30).

### 2026-11-18 ~14:40 pinpush_1200 aborted: tip landed on the TARGET head; descend-first guard; heuristics vs planner
- Push 1 (pin 2, sideways 3 cm, scan pose spread 7 mm "uncertain"): a C3 phase began at 20 mm 5 mm beside the pin and
  drove down + in; the old box guard judged height from the set-point (fell 20 -> 8 mm in 0.2 s), switched off, the tip
  landed on the head at 10.7 mm, 10.6 N -> abort. New descend-first guard (real tip height, whole outline; bb88e8e).
- Fake robot on that scenario (2 seeds each): guard on 0/2, off 1/2 (both failures: low contact, no progress, yaw err
  39-45 deg: head-only sideways pushes rotate the pin), guard on + cp.ang_tol 0.5: 2/2 (9.9 / 20.0 s, yaw err 16 deg).
  ang_tol not changed (fake-only evidence).
- User: "a lot of heuristics - should the CI-MPC take over?" Split: safety layers stay (force, table, neighbour keep-out,
  descend-first); behaviour workarounds (sample_parts, start pose, ang_tol) should move into the planner: multi-object
  LCS for the neighbours (Push Anything --multi K), head-only contact in the model, declutter goal as a region, approach
  as part of repositioning. To be judged in the Isaac declutter scene (all pins physical), not the fake robot.

### 2026-11-18 ~14:05 Grasp margin 8 -> 12 mm (user: "too slim")
- declutter.Gripper.margin and push_c3plus_real --grasp-margin default 0.012. pinpush_1150 final scan: 6/6 at 8 mm ->
  4/6 at 10 / 12 mm, 3/6 at 15 mm; plan_sequence at 12 mm: 1 more push (pin 1 -> (0.400, -0.106)) -> 6/6.
- Scans in pinpush_1150 were only the initial one + the done-confirmation (no rescan between pushes). Scan-to-scan
  repeatability of untouched pins 0.1-0.4 mm (no drift); tracked pushed pins 1.1-3.9 mm / 2.8-3.7 deg off the scan.

### 2026-11-18 ~13:55 **FIRST COMPLETE REAL DECLUTTER (pinpush_1150): 6 pins, 2 pushes, 2 scans -> all graspable (head only)**
- scan 1 (6/6, 8/8 views) -> push 1: pin 3 3 cm, reached 13.2 s (4.9 mm), 3 repos, 0 keep-out holds -> pin_update: closest
  approach 17.8 mm, NO rescan -> push 2 (on the tracked list): pin 1 3 cm, reached 8.0 s (5.0 mm), 1 repos -> planner
  "nothing to push" on the tracked list -> confirmation scan 2 -> 6/6 graspable, head-grasp clearance 9.3-20.2 mm
  (margin 8) -> DONE. Total push time 21 s.
- Tracked list vs the confirmation scan: pushed pins 3.9 mm / 3.7 deg and 1.1 mm / 2.8 deg, untouched 0.1-0.4 mm.
- Smoothness (user's "bumpy" before): j2/j4/j6 hf tau_d rms 0.17 / 0.19 / 0.08 Nm, j4 p99 0.53 Nm (pinpush_1114: 0.33 /
  0.50 / 0.28, p99 3.0; box-push reference 0.19-0.21); f_ext max 4.2 N; success_rate >= 0.98 while moving.
- Overlay: `pinpush_1150/scan_2/pinsee/final_grasp_see_1.png`.

### 2026-11-18 ~13:20 pinpush_1134: 2/2 pushes reached, no abort; head-only contacts, close high start, rescan only when needed
- Real: scan 1 (6/6, 8/8 views) -> push 1 pin 2 3 cm reached 10.3 s (0.7 mm) -> scan 2 -> push 2 pin 5 3 cm reached 49.6 s
  (5.0 mm) -> scan 3 stopped by the user. Keep-out holds 56 / 61. Scan 2 vs scan 1: the 5 untouched pins within ~1 mm.
- User: "moved to the side of it": push 2 had 11 C3 phases (~3.5 s = progress_loops); the ones on the HEAD moved the pin
  (end face 22.5 / 6.8 mm, head side 9.4 / 4.9 mm), 5 on the shank / past its end / along its side moved it < 2 mm ->
  `cp.sample_parts=(0,)` (new, default () = all): touch-down samples on the head's end face + two long sides only.
- Found: push 2's first C3 phase swept from the 12 cm / 18 mm start straight across the table and passed OVER pin 1 at
  pusher centre 6.8 mm (tip below the 10 mm pin top; the set-point guard lifted the set-point but the arm lagged ~4 mm).
  -> pins start 4 cm from the target, 30 mm up, never within 15 mm of another pin.
- Rescan only when needed (user): `pin_update.py` after each push: pushed pin = last tracked pose; others unchanged if
  neither the swept pin footprint nor the low pusher (< 16 mm) came within 3 mm of them; else / miss / abort / stale track
  -> scan. Done on a tracked list -> confirmation scan. Check on 1134: tracked pin 4.6 mm / 4 deg from scan 2, others
  0.6-1.3 mm (both real pushes would have rescanned: the low passes over pins 0 / 1).
- Fake robot on both 1134 scenarios with all changes: reached 44.9 s (10 repos) / 37.4 s (8 repos), 0 keep-out holds,
  no rescan needed.

### 2026-11-18 ~12:40 First real declutter on the scan loop (pinpush_1114): scan perfect, push aborted on a neighbour pin
- scan_1: 6/6 pins in 8/8 wrist views, 1.7-2.4 mm, solve 40 s. Planner: pin 1 -> 5 cm (head-only grasps). Wrist tracker
  locked 1.4 mm from the scan pin.
- Push 1 ABORTED after 25 s: a repositioning touch-down landed ON pin 3 (11 N down). The pin had drifted +x towards pin 3
  (C3+ knew only the target). The steady 2-3 N f_ext z is an offset (also in the air: the tool is not in the EE load),
  not table drag. User: "bumpy ride" = push phase j4 hf tau_d rms 0.4-0.6 Nm, p99 3 Nm (scan moves 0.06-0.09; 11-17 pin
  pushes 0.36 / p99 1.7): 4 lift-and-drop repositions in 25 s.
- Fix: neighbours (scan pins) as planner obstacle discs at their TRUE size (obs_r_min 0.004, cp.obstacle_clearance
  0.004) for the SAMPLER only (pp.n_obstacle 0) + a set-point guard (tip below table+14 mm within ee_r+3 mm of a
  neighbour -> held at table+16 mm, counted). Fake robot, pinpush_1114 scan, pin 1, one seed each unless noted:
  LCS walls with inflated discs: TIMEOUT 51 mm, 34 repos; true-size discs + LCS walls: TIMEOUT 32 mm, 27 repos;
  **sampler-only: reached 3/3 seeds (23 / 20 / 115 s, 4-29 repos)**; sampler-only + max-speed 0.06: reached 117 s,
  28 repos (slower speed did not help -> kept 0.10). Shared defaults unchanged (obstacle_clearance -1 = sample_clearance,
  Isaac obs_r_min 0.012).

### 2026-11-18 ~12:00 Real declutter run stopped at 0 pushes: the ZED missed 2 of 6 touching pins -> new wrist pin perception
- pinpush_1042 (tool_1037 recalibrated tool, 6 touching pins): `DECLUTTER DONE: every pin graspable after 0 pushes`. The
  ZED (now ~1.3 m away, 0.7 px/mm) found 4 of 6 (pin vs dark IoU 0.47 vs 0.84 on zed_snap_1055), so the finger
  footprints were checked against free space with pins in it (`pinpush_1042/grasp_overlay_run.png`).
- New pipeline (user): ZED -> coarse region only (`pin_scan.coarse_region`: not-table blobs, no per-pin fit) -> wrist
  scan poses with the tool BESIDE the cluster (`pin_scan.scan_views`: grid over hand yaw +-120 deg / tip height /
  flange offset; a camera aimed straight at the cluster has the tool in the way) -> SAM 2 automatic masks per view
  (`pin_sam_segment.py`, SAM venv) -> CAD silhouette fit per mask and per touching mask pair, greedy selection
  (`pin_fit.py`) -> fusion, a pin needs >= 2 wrist views (ZED only confirms). Session step `tool pinsee`
  (offline re-solve: `tool_session_real.py pinsee_solve --out <run>`).
- Offline on tool_1423 (old images, tool over the cluster, colour K scaled): 8 pins in 4/4 wrist views, spread 2.3-3.4 mm
  (two 5.9 / 7.8 mm), vs the old blob splitting 11-16 mm. Dry run on the pinpush_1042 ZED frame: 4 views, tip >= 9.3 cm
  above the table, joint margin 0.28 rad, retreat OK.
- **LIVE tool_1101 (6 pins, spread out, not touching): 6/6 pins, every pin in 8/8 wrist views, view spread 1.8-2.4 mm,
  all 6 confirmed by the ZED (SAM on the ZED still: explained 0.97, IoU 0.92 - the SAM path fixes the ZED too).** Moves:
  4 scan poses, 3.5-7 s each. Solve inline with the arm holding at home: 61 s (9 SAM calls, model reloaded each time);
  robot success_rate over that window min 0.98 / mean 1.00, no reflex. The live gate said NOT TRUSTED only because of two
  single-view detections 5-10 cm outside the ZED cluster box (things at the image edge) -> detections outside the box
  (+2 cm) are now ignored; re-solve: OK.
- **Grasp rule change (user): pins can only be gripped at the square HEAD.** declutter.py `Gripper.shank_grasp=False`
  (default; True = the old shank fallback). tool_1101 pins: graspable 5/6 -> 2/6 (pins 0, 1, 4 passed only via the
  shank); plan_sequence: 2 pushes (pin 2 ~4 cm, then pin 0) -> 6/6. Earlier sim / LCS / Isaac declutter results all
  used the shank fallback (optimistic; not re-run yet).
- **Declutter loop now runs on the scan (6272428):** pinpush --pin-hint auto: scan_i (pinsee; from the push's clear pose
  it goes home first) -> push_c3plus_real --pins-json (refuses an untrusted scan) -> again; stops on all graspable
  (head only), an untrusted scan, an abort, 2 misses or PIN_LOOP. SAM once per scan (`--jobs`): 61 -> 33 s. Fake robot
  with the tool_1101 scan: pin 2 pushed 5 cm, reached in 46 s (1.4 mm). PIN_SCAN=0 = old ZED-only path.
- Next: first real declutter run on the scan loop, persistent SAM process (~4 s per view), touching-pin
  stress test.

### 2026-11-18 ~10:05 Full wrist + ZED re-calibration with the rigid ChArUco board; ZED was moved overnight (src-59)
- **Result:** hand-eye + joint offsets refit on 3 ChArUco placements (zedcal_0934 / 0948 / 0953, both Geminis):
  held-out camera_1 vs camera_2 **0.45 / 0.37 / 0.53 mm** (gate 1.5; with the old hand-eye 2.2-3.8 mm), held-out
  scatter 0.6-0.8 mm (camera_2 1.6 mm on 0953). Saved to `wrist_gemini_handeye.yaml` (cameras moved 1.2 / 1.4 mm,
  0.6 deg; joint offsets changed <= 2.8 mrad). ZED pose on 0934 + 0953 with it: hold-out in-plane bias **0.54 / 0.33 mm**
  (yesterday 1.5-2.9), reprojection 0.67 px -> `push_cams_real.yaml`. Yesterday's ZED pose was 24 cm off over the push
  area (zedcal_0908 at 09:08 had already seen the board 17 cm above the table with it): **the ZED was moved overnight**.
- **Board:** rigid 11 x 8 ChArUco, 30 mm squares, 22 mm markers (21.8 measured), DICT_4X4_50, legacy pattern
  (`CALIB_BOARD=charuco`, board_calib.py presets; 75e902b / 6fdb04c / adb173b). Wrist images with the board 11-16 / 18
  per camera (checker: 6-10 / 10); per-image PnP 0.17-0.34 px, partial views count. The paper 9x13 20 mm board
  (`charuco_a4`) is not flat (1.1 px, 3.7 px at one end) -> not used.
- **ZED + ChArUco at HD720 is marginal:** 22-52 of 70 corners, and 0 in one placement (yaw -44 deg, zedcal_0939 /
  0948: markers ~1.5 px per cell). The ZED pose above uses the 2 placements it could read. For more ZED placements use
  the checker (default board) with the new hand-eye.
- **OpenCV 4.12 CharucoDetector corners are offset ~+0.5 px in x and y** (synthetic: 0.47-0.50 px bias; real ZED frames:
  refinement moves every corner ~0.7 px); board_calib re-refines with cornerSubPix (window = marker-to-corner gap).
- **Frame drops were DDS socket buffers:** the Orbbec SDK streamed 15 fps throughout every "no frame" stall (SDK log),
  no USB errors. `net.core.rmem_max/rmem_default` were 1 MB vs 3 MB colour frames x 2 synced cameras. Raised to 64 MB
  (`sudo sysctl -w net.core.rmem_max=67108864 net.core.rmem_default=67108864`, **not persistent: redo after a
  reboot** or add to /etc/sysctl.d). After: 0 and 2 re-subscribes per run (before: run aborted at pose 9).
  **CORRECTION ~10:30: not the cause.** With 64 MB buffers zedcal_1012 still had 5 stalls (recovered in 4-11 s) and
  zedcal_1027 aborted at 12 s; the SDK streamed 15 fps throughout. Cause still open (driver publisher side?
  needs a cameras-only test). Workaround: up to 3 re-subscribes / 30 s (6a1db9a). The planner now widens its search
  when a camera has < 8 views (board off to +y: camera_1 had 6 / 0 views) instead of giving up.

### 2026-11-18 ~03:15 Isaac declutter, 3 runs per scene: progress_loops 32 better (the 48 "win" was noise)
| config (3 runs x 7 scenes) | all graspable | pushes med | pushes reaching own goal | sim s med | graspable at end |
|---|---|---|---|---|---|
| **PD32** | **17/21** | **4** | **34/100** | **356** | 114/123 |
| PD (48) | 15/21 | 5 | 24/105 | 447 | 113/123 |
- Per scene PD32 / PD: s0 3/3 vs 1/3, s1 3/3 both, s2 2/3 vs 1/3, s3 3/3 both, s4 3/3 both, s5 **0/3** vs 2/3, s6 3/3 vs 2/3.
  Scene 5 (7 pins, 0 graspable at start): PD32 hit the 8-push limit at 5-6/7 each time (not stuck); PD's 2 finishes
  partly came from collateral shoves.
- Both: only ~1 in 3 pushes reaches its own goal; the rest of the progress is collateral contact. 0 pins off the table.
- Conclusion: cp.progress_loops=32 for the real declutter (single pin 28/40 vs 19/40, fake held-out 21/24 vs 17/24,
  declutter 17/21 vs 15/21). Next levers: push precision in clutter (contact on neighbours), more pushes for 7-pin scenes.

### 2026-11-18 ~00:10 Isaac single-pin final + first Isaac DECLUTTER scoreboard (progress_loops reverses)
Single pin (pin_levers, 5 seeds x 8 goals): prog32 28/40 (6 8 8 3 3), clr06 25/40 (4 7 6 1 7), clr06+prog32 23/40,
base (48) 19/40 (5 3 3 3 5); seeds 0-1 only: Q20 6/16, prog96 5/16, samp8 5/16, buf05 1/16. Fake held-out: prog32 21/24
vs V6 17/24, prog24 19/24 (optimum 32 there).
Declutter (pin_declutter, 1 run per scene, 7 scenes = 6 src-eb held-out + zed_snap_1055, 5-7 pins, true poses):
| config | all graspable | pushes med | pushes reaching own goal | sim s med | graspable at end | off table |
|---|---|---|---|---|---|---|
| PD (48 loops) | **6/7** | 3 | 5/28 | 270 | 40/41 | 0 |
| PD32 | 5/7 | 5 | 10/35 | 397 | 35/41 | 0 |
| PD32c (centroid) | 5/7 | 6 | 16/43 | 452 | 34/41 | 0 |
- Declutter success comes mostly from COLLATERAL contact, not planned pushes (PD: 5 of 28 pushes reached their goal):
  push precision and declutter success are nearly unrelated; longer contact (48) plausibly shoves clusters apart more.
- One run per scene; Isaac run-to-run spread is large (single pin, same config 2-5/8) and per scene the configs swap.
  Running: 2 repeats of PD / PD32 on the 7 scenes (pin_declutter_r2 / r3).
- Bug fixed during the run (12b11ef): per-push "clutter moved" in declutter mode compared re-ordered lists (smoke runs
  PD32 s0 / s6 affected; summary moved_mm is correct). max_parallel file from the smoke run kept the batch at 2 (-> 3).

### 2026-11-17 ~21:30 declutter selection rules, LCS closed loop at 8 mm: hybrid + separation best (src-e2)
6 clusters (`~/ci_mpc_runs/pin_lcs/heldout`, now USED for choosing), blind + keepout, <= 12 pushes, margin 8 mm:

| rule | clusters sorted | pins | pushes | sim time | max other-pin shove per cluster [mm] |
|---|---|---|---|---|---|
| greedy (score) | 6/6 | 36/36 | 41 | 705 s | 21 / 64 / 50 / 39 / 45 / 52 |
| centroid-first | 3/6 | 33/36 | 48 | 1151 s | 41 / 25 / 65 / 58 / 17 / 60 |
| centroid + separation (user) | 5/6 | 34/36 | 41 | 924 s | 43 / 25 / 62 / 0.9 / 7.9 / 46 |
| **hybrid + separation** | **6/6** | **36/36** | **30** | **664 s** | 43 / 21 / 46 / 12 / 12 / 30 |

Planner-only (60 clusters, exact pushes, 4 mm - started before the default change): greedy+sep 58/60, 2.84 pushes;
hybrid+sep 58/60, 2.86; centroid+sep 55/60, 3.56. Mechanisms: the capped separation reward (user) is the big win (fewer
pushes, less shoving: targets move away from all neighbours instead of the shortest valid push); fixing the outermost
pin first (centroid) gets stuck in dense 7-pin clusters. Validation on NEW clusters (seeds 500-505,
`~/ci_mpc_runs/pin_lcs/heldout2`) - **hybrid+sep does NOT hold up, default stays greedy**:

| rule (new clusters) | sorted | pins | pushes | sim time | max shove per cluster [mm] |
|---|---|---|---|---|---|
| greedy | **6/6** | **38/38** | 37 | **811 s** | 68 / 10 / 0 / 84 / 102 / 53 |
| hybrid + separation | 5/6 | 36/38 | 42 | 1125 s | 68 / 7 / 68 / 3 / 57 / 14 |

Mechanism (scene 4 failure): the separation reward picks LONGER pushes (to 7-10 cm targets) that C3+ does not finish:
5 of the last 7 pushes timed out 36-59 mm short, pins stalled. Less shoving in 4 of 6 clusters, but coverage + time
lost. Both 12 clusters together: greedy 12/12, hybrid+sep 11/12. Next idea: separation reward with a push-length cap
(or smaller w_sep / r_cap) - only after the C3+ tuning, since the failure is C3+ execution of long pushes.
C3+ robust tuning launched 21:58 (`~/ci_mpc_runs/pin_tune`, 16 workers, lam 10 x 16 episodes, 30 gens, 96 held-out).

### 2026-11-17 ~21:00 declutter: 8 mm grasp margin DEFAULT, selection rules, sim fit, robust tuning harness (src-e2)
- **Grasp margin 4 -> 8 mm default** (user): free space required around the finger footprints (per side of the head:
  gap 6 + finger 15.2 + margin). LCS closed loop, 6 held-out clusters (`~/ci_mpc_runs/pin_lcs/sel_margin/`): 8 mm
  **6/6 clusters, 36/36 pins** (4-10 pushes, max other-pin shove 21-64 mm) vs 4 mm 5/6, 34/36. Planner-only, 20 sparse
  piles: 19/20 sorted at every margin 4-12 mm; pushes 0.8 -> 1.4 (8 mm).
- declutter.plan_push options (d774421 + this): tool_r (from tool_tip.yaml via the runner), select score | centroid
  (user: ungraspable pin furthest from the cluster centroid) | hybrid (greedy + small outside/outward terms), w_sep
  (user's capped separation reward sum_j min(gap, r_cap 30 mm)), keep_free. Runner: --grasp-margin, --declutter-select,
  --keep-free. Defaults: select score, w_sep 0.
- Centroid-first (no separation term) on LCS: worse, scene 1 5/6, scene 3 4/5, shoves 36-63 mm: fixing the pin first
  gives up the push that frees most pins. Planner-only benchmark of all rules: `scripts/sim/declutter_bench.py`.
- **Sim fit to real pin pushes NOT identifiable** (`scripts/real/pin_qs_plant.py`, 1620/1643/1646): best quasi-static
  fit 2.92 mm per 1 s window vs pin-does-not-move 3.21 mm; even in windows where the pin moved > 4 mm the model is
  barely better than no-move. While the pin moves, the logged pusher is a median 1.5-3 mm OUTSIDE the logged pin
  footprint (p20 1.4 mm inside): pusher-vs-pin geometry error ~ +-3 mm (tool calib + tracker offset + latency) swamps
  the contact parameters. Fitting needs a dedicated slow calibration push with a faster pin track.
- `scripts/sim/pin_tune.py`: CMA-ES over 9 C3+/runner settings on a randomised quasi-static single-pin sim (plant
  friction / rotation wide, tracker noise / rate / latency 30-150 ms, hidden tool offset +-3 mm, arm stiffness),
  score = CVaR 20 % (worst episodes), common random numbers, held-out seeds at the end. Smoke: V6 2/4. ~2 min wall per
  timed-out episode on the loaded box (~400 episodes/h at 12 workers).

### 2026-11-17 ~20:30 OVERNIGHT (user: report in the morning): Isaac single-pin seeds 2-4, then Isaac pin DECLUTTER
- Isaac single pin (pin_levers, 8 goals per run): prog32 22/24 (seeds 0-2: 6, 8, 8), clr06 17/24, base 11/24 (2/8 smoke
  not counted), clr06+prog32 8/16, Q20 6/16, prog96 5/16, samp8 5/16, buf05 1/16. Running: seeds 2-4 of base / clr06 /
  prog32 / clr06+prog32 (pid 957409).
- NEW (677d073): Isaac declutter scene = push_c3plus --declutter: 5 free pins (seed 0-5 = src-eb held-out scenes, 6 =
  zed_snap_1055), declutter.plan_push from TRUE poses picks pin + target, C3+ pushes it (screwdriver rod), re-plan, no
  resets, until all graspable / 8 pushes / 900 s sim. No cameras (wrong-pin locks cannot happen here).
  Queue `~/ci_mpc_runs/isaac_c3plus/pin_declutter_queue.sh`: smoke PD32 s0 + s6, then PD32 / PD / PD32c x seeds 0-6 ->
  `~/ci_mpc_runs/isaac_c3plus/pin_declutter`. Morning: scoreboards + the real declutter run with cp.progress_loops=32.

### 2026-11-17 ~19:00 overnight results so far: fake sweep done (prog32 wins held-out), Isaac shows the repositioning weakness
Fake (pin_sweep.py; mu_push 0.2, track 0.7 mm / 1 deg / 9 Hz / 50 ms; one lever each vs V6):
| config | tune reached | t med | held-out reached | 2 cm | 5 cm | t med |
|---|---|---|---|---|---|---|
| V6 | 21/24 | 54.7 s | 17/24 | 12/12 | 5/12 | 45.9 s |
| prog32 (progress_loops 48->32) | 22/24 | 48.1 s | **21/24** | 12/12 | **9/12** | 46.9 s |
| speed06 (max speed 6 cm/s) | 22/24 | 47.1 s | 19/24 | 12/12 | 7/12 | 32.2 s |
| speed15 / Q60 / buf25 / Q150 / prog64 | 21 / 17 / 17 / 13 / 9 of 24 (tune only) | | | | | |
- Misses are 5 cm pushes (re-approaches); switching to repositioning sooner helps, staying longer hurts (prog64 9/24).
  Pusher centre never below 7.9 mm. Running: prog24 (one step further).
Isaac (P+pin with planner mass 0.0226 / mu_ee 0.2 - the first smoke run without them had C3 hover 2-16 mm off the pin):
smoke 2/8 (only straight +x and one diagonal); lever batch seed 0: base 5/8, clr06 4/8, Q20 3/8, prog96 2/8, buf05 0/8
(Isaac run-to-run spread: same config 2/8 vs 5/8). The fake's ellipsoidal limit surface is too forgiving on re-approach;
real pinpush_1646 re-approached for 80 s. Queued: Isaac P+pin_prog32 seeds 0 1.

### 2026-11-17 ~17:00 real pin declutter: wrong-pin bug fixed + loop; overnight sims resumed
- pinpush_1646 (5-pin cluster, auto): declutter chose pin 3, the wrist tracker never fitted it at the look pose, after 5 s
  relocation (+-5 cm) locked a NEIGHBOUR 42 mm away and C3+ pushed that one to pin 3's goal (80 s, many re-approaches).
- 6a13f08: tracker first lock <= 12 mm of the hint, other ZED pins masked (dilated, minus the target) until lock / when
  relocating, relocation <= 3 cm and closer to the estimate than to any other pin; runner aborts BEFORE contact if the
  track is > 15 mm from the chosen pin (fake: 30 mm off -> abort); clear pose (home) after each push, fresh ZED still,
  ZED ROI around the pins; pinpush loop (auto, no goal) until "every pin graspable" / abort / 2 misses / PIN_LOOP 8.
  NOT tested on real cluster wrist images (none recorded): if locking fails in a cluster expect a clean abort.
- Robot done for today (user). Resumed: fake sweep (pin_sweep.py, --look-z 0 for comparability) and Isaac pin smoke ->
  pin_night_queue.sh. Morning: scoreboards + declutter-loop first real test.

### 2026-11-17 16:45 FIRST REAL C3+ PIN PUSH: reached (pinpush_1643, --pin-hint auto --goal-rel 0.03,0,0)
- New (0568d68): `--pin-hint auto` (ZED stills -> pin_detect_zed -> declutter.plan_push picks pin + goal; with a goal given
  the most isolated pin), rough hints snapped to the ZED pin (<= 4 cm), look move (pusher 6 cm over the pin) before the
  wrist tracker. Fake end-to-end on zed_snap_1055: reached 19.5 s, true err 2.3 mm.
- Real: 1 pin in the region (pinpush_1640/1642: auto = "nothing to push", 1/1 graspable: correct). pinpush_1643: look pose,
  wrist track at once, C3+ reached 3 cm +x in 53.8 s, err 3.8 mm / 11.4 deg (camera). ZED before/after (independent):
  (0.4243, 0.0409, 10 deg) -> (0.4537, 0.0407, -5 deg) = 29.4 mm moved, ~4.6 mm from the goal. f_ext max 10.4 N (p99 6.4),
  pusher centre >= 6.1 mm above the table, track age median 40 ms (max 0.18 s), xy speed p95 7.4 / max 11.3 cm/s.
- ZED pin detection over the whole region takes ~75 s (region + 6 cm > 2 min: --zed-margin default 0). Fake sweep / Isaac
  pin batch stopped for the robot window (resumable: pin_sweep.py tune phase, V6 21/24 so far; pin_night_queue.sh).

### 2026-11-17 ~16:30 OVERNIGHT (user: sim overnight, report in the morning): fake sweep + Isaac pin batch
- Fake baseline batch (V6, 5 directions, seed 0): +y 95.5 s, -y 38.9 s, +x 2.9 s, -x 18.7 s reached; diagonal (2.1, 2.1 cm)
  TIMEOUT 10.7 mm / 27.8 deg (seed 1 pending at the time of writing).
- Running: `~/ci_mpc_runs/pin_sweep/` (pin_sweep.py: 8 configs x 24 tuning scenes, then V6 + top-2 on 24 held-out scenes;
  realism: pusher-pin mu 0.2, track 0.7 mm / 1 deg, 9 Hz, 50 ms; report: `pin_sweep.py --report`).
- Isaac: `pin_smoke` (P+pin s0) then `pin_night_queue.sh` -> `~/ci_mpc_runs/isaac_c3plus/pin_night` (P+pin s0-4,
  P+pinHO s0-2, parallel 3). Isaac has NO xy set-point speed cap (the real runner: 10 cm/s).
- No robot runs tonight (user). Morning: scoreboards (fake tuning / held-out, Isaac tuning / held-out), then the best
  held-out setting as the first real pinpush.

### 2026-11-17 ~17:00 C3+ pin push works in the fake robot; real tool_1528 scripted push; overnight sim planned
- Real scripted push (tool_1528, user --push-dist 0.1): tip 6.7-8.1 mm above the table, tracking <= 2.8 mm, |F| <= 2 N:
  execution fine, but the open-loop line lost the pin (contact 6 mm off the COM -> it turned away).
- `pin_tracker.py` (71a7867): live wrist-colour single-pin tracker, refine ~6 ms, replay 9 Hz, jitter 0.67 / 0.45 mm.
- Runner pin mode (push_c3plus_real.py): --object pin (planner parts; footprint box for box-only code), --tracker
  pin | external, --pin-hint, ruler tool length in --tool, yaml import bug fixed (my 5af150a). fake_push_robot.py:
  --pin (footprint 39x10x10, COM offset 3.5 mm), --tool (pusher from the calibration), --track (/perception/tracks).
- Fake closed loop (goal +3 cm): defaults 0/1 (pusher never touched the pin). Causes, found one at a time:
  (1) the runner's "never descend onto the box" guard fired on every sub-mm z wobble at push height and kept the
  pusher ~4 mm short -> pin only: guard only while the pusher is ABOVE the pin; (2) **--max-speed 0.03 (my choice) was
  the blocker**: C3+ needs short contact moves up to ~10 cm/s (contact speed p50 0.3, p90 1.8, p99 10 cm/s) -> V5 (20 cm/s)
  pushed the pin 30 mm (1.0 mm, failed on yaw 0.05 rad), **V6 (10 cm/s, ang_tol 0.2, progress_loops 48, buffer 1.5 cm,
  clearance 1.2 cm): goal reached in 71.8 s, 4.4 mm / 11 deg.** Planner-only LCS check with the runner's settings:
  pushes (with and without the feed-forward force) -> the stall was runner-side.
- New preset `pinpush` (gripper untouched, colour Geminis + ZED, V6 defaults, --max-force 8).
- User: sim overnight instead of a robot run tonight. Plan: fake made more realistic (pusher-pin friction, measured
  track noise / rate / latency), sweep around V6 one lever at a time on tuning scenes + held-out scenes; Isaac pin scene
  if ready tonight.

### 2026-11-17 ~15:40 depth A/B, camera robustness, ZED in the viewer, scripted push step (stage A) - push NOT run yet
- Depth A/B at the tool_1451 look pose (`gemini_depth_ab.py`, cameras only): Default noise 9.7 / 5.5 mm, pin invisible;
  presets High Accuracy / Close Range cut it 2-3x (best 1.9 mm: close range + temporal/spatial filters, camera_2) and the
  pin starts to show, but keep only 15-25 % of the pixels; horizontal stripes remain in every setting (white glossy
  table: surface suspected). Opt-in GEMINI_PRESET / GEMINI_FILTERS in the session + gemini_live.
- My A/B / test shell left camera drivers running (setsid group kill missed the container) -> the next session's drivers
  hung (0 frames, viewer empty, look hovered blind). Fixed: A/B stops every descendant; the session requires frames from
  both wrist cameras before any robot step; look aborts on 0 frames. Ctrl-C at prompts = lift + home (was ignored).
- Viewer: ZED column (colour + depth); the tool session runs zed_publisher.py --rgb --save-dir (same stills as
  zed_capture); RELIABLE subscription needed (best effort: 1 colour frame in 8 s).
- `tool push` (scripted, stage A baseline before C3+): wrist-colour pin pose at the look pose (both cameras must agree on
  the head direction within 30 deg), contact ONLY on the square head (user: never the threaded shank): lateral = head
  side face at x +6 mm (head centre), axial = head end face; tip 5 mm above the measured table with the BEST tool length
  (ruler / ZED, not the conservative one), 8 mm run-up, 2 cm at 1 cm/s, Kz 1200 (push_gains_Dhalf otherwise); streaming
  MpcCommand at ~200 Hz with the nominal-vs-calibrated correction; guards: robot mode, |F_ext| > 8 N for 0.1 s, tracking
  > 12 mm, tip < 1 mm above the table -> lift; then re-measure (displacement along / across, rotation). Dry run: contact
  on the head for 3 pin yaws x 3 directions, joint moves OK.

### 2026-11-17 ~14:50 tool_1423: tipcheck ruler ground truth -> ZED is right; placement was in the NOMINAL frame (fixed)
- Session `grip tipcal zedtip zedsolve tipcheck pinscan zedcheck` ran through; slip +0.01 mm; gates passed (SAM 285.5,
  depth end 285.8); ZED 279.0 mm (6 pairs, spread 0.52 mm, mid-session zedsolve worked).
- tipcheck: user measured a **17 mm gap** (input "17mm" was rejected by my parser -> fixed: accepts mm / comma). Naive
  L = L_min + 20 - 17 = 282 mm is WRONG: the hover was placed with the NOMINAL FK (flange 309.0 mm) while the calibrated
  FK (measured q + joint offsets, the frame of every tool estimate) gives 298.8 mm, and --table-z 10 mm is ~7 mm too
  high (wrist depth 2.0 / ZED check 3.8 mm). Consistent frame: **tool length 279.9 / 278.1 mm (table 2.0 / 3.8) ->
  ZED 279.0 within +-1 mm; SAM +5.6..+7.4, wrist depth +5.9..+7.7 mm too long.** Stored as tipcheck_tip_z
  **0.2799** (table from this session's wrist depth; first stored 0.279 = the mean of both tables, which the viewer showed
  as "ruler" and which looked like the ZED number: corrected, user caught it). The morning ZED table (3.8) is stale.
- **Safety-relevant: every pose of the tool session was placed with the nominal model: ~10 mm lower than planned at low
  poses**, masked by the too-high --table-z (+7 mm). Fixed: planning in the calibrated frame (model joints = measured +
  joint offsets, command = model - offsets; clearance / retreat in the calibrated frame); tipcheck measures the table
  with the wrist depth at its 'above' pose and the length from the measured q. Dry run OK (all moves + tipcheck).
- pinscan with 8 touching pins and the tool hovering over the cluster centre: wrist colour detection FAILS (camera_1 vs
  camera_2 11-16 mm, yaw 0 vs 90 up to 15 mm): instances merge, fits shift by half a pin, head/shank swapped; heads look
  mid-grey with highlights in this light (weak head/shank contrast); the tool occludes the cluster centre. Works for
  sparse pins (tool_1412 replay 1.2-2.3 mm). Next for perception: SAM instance masks per pin (CAD fit per mask, no
  dark-blob splitting) + scan poses with the tool beside the cluster.

### 2026-11-17 ~14:40 tipcheck step (ruler ground truth for the tool length) + mid-session zedsolve
- `tool ... tipcheck` (user-approved): needs >= 2 gated length estimates (SAM, depth end, ZED, ruler); refuses if they
  span > 12 mm or the worst case would leave < 8 mm. Placed with the SHORTEST estimate at --check-h 20 mm above the
  table at --check-xy (0.50, 0.0), approach from 8 cm straight above; clearance assumes the LONGEST (tip >= 8 mm on the
  whole move). The user types the measured gap -> L_true = L_min + check_h - gap, stored as tipcheck_tip_z (also an
  estimate in safe_tip), error of every method printed. Then lift + home.
- zedsolve runs MID-SESSION (frames.json is only written when the ZED capture stops: frames timed by their PNG file
  times): tool_1412 copy without frames.json -> identical (6 pairs -5.92 mm, spread 0.83; slip -0.32 mm).
- Dry run with tool_1412's calibration: estimates 288.2 / 288.2 / 282.3 mm, worst-case gap 14.1 mm, tip >= 1.4 cm on
  the approach -> OK. Next run: `tool grip tipcal zedtip zedsolve tipcheck pinscan zedcheck`.

### 2026-11-17 ~14:25 tool_1412: FIRST COMPLETE session-1 run (grip tipcal zedtip pinscan zedcheck)
- Grip 70 N (21.4 mm), hands-off Enter used. tipcal gates PASSED: SAM two-ray tip 288.2 mm (ray gap 0.10 mm, radius
  3.13 mm, axis 1.7 deg), wrist depth end 288.2 mm. All moves placed with 298 mm; tip >= 4.8 cm above the table on
  every move; retreats (lift + home) worked.
- **Slip check: -0.32 mm** between zedtip and zedcheck (~6 min, 70 N) -> the tool does not creep.
- **Tool length disagreement: ZED 282.3 mm (6 pairs, spread 0.83 mm) vs SAM / depth 288.2 mm.** Earlier grasps: ZED
  286-287 (1336 / 1357). Placement uses the max (safe); pushing at 5 mm needs the truth -> next: a ruler check of the
  tip-table gap at a hover pose (6 mm is visible).
- pinscan: ZED (HD720) still poor (head IoU 0.09, ~1 cm off: only good for aiming). Wrist colour: camera_1 fits
  excellent (overlay), camera_2 found 1 of 4 because its heads read 84-121 vs table ~200 under side light (threshold
  0.5 x table = 100). Offline re-detection on the saved images (`scratchpad redetect.py`): Otsu table-vs-dark -> 4/4
  images all pins but a phantom pin + 3.4-9.3 mm disagreement and it flipped 2 ZED pins' shank side; **2-means
  head-vs-shank threshold + phantom drop (projected head >= 50 % dark) -> 13/16 pin views, every pin in >= 3 of 4
  images, views agree within 1.2-2.3 mm; ZED regression back to exactly 5/5 (IoU 0.71).**
- robot_ignore_mask moved into pin_detect_zed (ROS-free) for offline replays.

### 2026-11-17 ~14:15 tool_1408: gates REJECTED tipcal (no moves) - two SAM post-processing bugs, fixed offline
- Run (hands-off Enter used, no hand in the images): SAM masks good (cover 1.00, centre lines 0.64 px), but rejected on
  ray gap 33 mm + radius 15.6 mm. Causes: (1) camera_2's mask held a separate blob = a PIN on the table next to the tip;
  its lowest pixel became the "tip" -> keep only the connected parts that contain a positive prompt; (2) this
  screwdriver's long handle fills the middle of the mask -> "radius" = handle -> width from the narrow rows below the
  handle (< 0.6 x the top-30 % median).
- Re-solved offline on the saved frames: **ray gap 1.22 mm, radius 3.06 mm, axis 0.55 deg, tip 280.6 mm; depth end
  283.5 mm -> gates pass**; safe length 293.5 mm (ZED earlier grasps 286-287: SAM ~6 mm short = blunt tip partly hidden,
  or a different grasp; zedtip will tell).
- Bug: abort -> tip_height -> safe_tip -> abort ... looped 22x with an ungated yaml (no motion). Fixed: the retreat
  flag is set first and a retreat is only considered with a gated calibration.

### 2026-11-17 ~14:05 NEAR TABLE CONTACT in tool_1357 (my fault) -> safety length + calibration gates + hands-off Enter
- User: "the tool tip almost touched the table at the end". Cause: tipcal ran right after the grasp with the USER'S HAND
  still on the tool (in both wrist images); SAM segmented hand + red handle, the lowest mask point was the hand ->
  tip z 230 mm vs the real ~287 mm. Every pose is placed by "tip h above the table", so the real tip was ~57 mm lower:
  zedtip (6 cm) ~3 mm above the table, pinscan (5 cm) INTO it. The yaml carried the warning signs (camera_1 prompt
  cover 0.33, ray gap 8.1 mm, radius 17.8 mm) and the script used it anyway.
- Fixes (tool_session_real.py):
  1. **safe_tip()**: placement AND clearance use max(calibrated, --tip-len 0.29) + --len-margin 0.01 -> a short
     estimate can only lift the tool. Dry-run with the bad 230 mm yaml: 300 mm used, real tip 13 mm ABOVE plan.
  2. **Second Enter** after the grasp (user request): "take your hand away, then Enter"; nothing measured / moved
     before it.
  3. **gate_tipcal**: SAM prompt cover >= 0.6 per camera, ray gap <= 3 mm, mask radius <= 8 mm, tip within 15 mm of
     the depth points' dense end, tip not > 30 mm shorter than --tip-len; else ABORT (later steps never run).
     `tool gatecheck` (offline) on tool_1357: rejected on all 5.
  4. tool_tip_zed: window centred on max(calibrated, --ref-len = --tip-len). Tried a +-6 cm window first: WORSE
     (tool_1336 re-solve: yaw-60 pairs +28..+35 mm, the handle / other edges inside the window) -> kept -2.5 / +2 cm.
- Re-solve of the real ZED pairs: tool_1336 0.286955 m (identical, spread 1.5 mm); tool_1357 (bad 6 deg axis) yaw-0
  pairs 0.2860 m, yaw-60 fail (strip off the shaft) -> **the tool measured 286-287 mm in two separate grasps.**
- The tool: red handle ~22 mm, extends well below the fingertips; shaft below it (tool_1357 overlays).
- **No hard-coded tool length** (user: "why max of 290? it could be a longer or shorter tool"): 290 protected only this
  screwdriver (a longer tool under-estimated by SAM would still go low; a shorter one would fail every gate / ZED
  window). Now: safe length = max of the INDEPENDENT estimates that passed the gates (SAM two-ray tip, wrist depth
  points' end, optional ruler --tip-len) + 10 mm; gates = SAM vs depth end within 15 mm (+ ruler within 30 mm if
  given); no gated tool_tip.yaml -> nothing that places the tool moves (dry run plans with --plan-len 0.35). ZED window
  centred on the safe length. tool_1357 copy: rejected on 4 counts without any tool length (5 with --tip-len 0.287).
  Residual risk: SAM and depth fooled the SAME way (both short); the hands-off Enter + an optional ruler length for a
  new tool cover it.
- Also found: zedcheck never ran: pinscan ABORTED at the end ("plan check failed for ['home']": the absolute 15 cm
  hand rule fails for ANY move that starts below it) and the abort left the arm parked at the low scan pose = the
  near-contact the user saw "at the end". Fix: every return home = retreat_home() (lift 8 cm straight up, then home)
  with relaxed checks (hand >= 5 cm, tip never below min(4 cm, where it is now - 3 mm)); abort() lifts first if the tip
  is < 10 cm above the table. Dry-run: retreat OK from all scan poses, also from the pose 6 cm lower (tool_1357 case:
  the tip only rises from its start).

### 2026-11-17 ~15:30 colour tool + pin perception (offline), SAM 2 installed; next robot run ready
- User plan: SAM on the tool once its rough place is known (axis through the TCP), lowest tip per image, cross-check with
  the two cameras' rays. Implemented `scripts/real/tool_tip_sam.py` (venv ~/venvs/sam: torch 2.14 cu130, SAM 2.1
  hiera_small in ~/ci_mpc_assets/sam2): prompts from the flange z axis (positives at z 0.14/0.17/0.20, negatives +-60 px,
  box to z 0.36), mask -> centre line on the middle 20-80 % of the mask (handle / taper excluded), lowest mask pixel per
  camera -> two rays -> closest point = TIP, ray gap = quality.
- Selftest (synthetic wrist colour, 4 tools incl. shiny and 20-grey-level contrast): **two-ray tip lateral 0.41-0.82 mm**,
  axial -0.1..+2.1 mm (mask blur, safe side); ray gap 0.4-2.9 mm. Radius from the mask is biased (+2..6 mm) -> `--shaft-d`
  (calipers). **The two silhouette planes are DEGENERATE for the axis**: both cameras sit on the flange y axis, ~opposite
  the tool, so both planes ~contain the y-z plane (plane intersection 87 deg off). Axis = grip point (gripper centres the
  handle along its closing direction + the planes' perpendicular constraint) -> two-ray tip. Pushing needs the tip.
- Colour edge fallback `tool_tip_color.py` (no SAM): 2/4 selftest cases (grey / shiny 0.07-0.24 mm; dark shaft and low
  contrast fail on handle / texture edges). Not tuned further.
- Wrist-colour pins (pin_detect_zed generalised: `Cam.from_KT`, dark threshold 0.5 x table median, `ignore` mask; ZED
  zed_snap_1055 unchanged 5/5): synthetic wrist colour of the 5 pins at the scan pose, both cams, yaw 0/90: **20/20
  found, median 0.50 mm, p90 1.14 mm, yaw 1.5 deg** (no tool in the image; real shading / tool occlusion not modelled).
- Session driver: tipcal = depth + COLOUR capture (10 frames/cam) -> SAM (fallback: colour edges); pinscan = wrist colour
  detection (tool + finger pixels masked by projection; table z from 20 averaged depth frames; depth fit kept for
  comparison); new `zedcheck` (first zedtip site again at the end; zedsolve reports the tip change, > 2 mm = the tool
  moved); grip 70 N; planning tool length 0.29 m.
- Next robot run: `mpc_free_space_session.sh tool grip tipcal zedtip pinscan zedcheck` (+ the shaft diameter if known).

### 2026-11-17 ~13:40 FIRST REAL tool session (tool_1336, run by the user): ZED length OK, wrist DEPTH too noisy
- Grip: 50 N, finger opening 21.6 mm (handle dia). User: close harder so the tool cannot move -> default --grip-force 70
  (Franka Hand continuous rating; > 70 warns, > 100 refused).
- tipcal (wrist depth, 30 frames at home): **FAILED quality gates**: camera_1 vs camera_2 tip 46 mm apart, radius
  11.75 mm (camera_1 15.4, camera_2 26.2), per-frame std up to 48 mm. Raw clouds: tool points run continuously from the
  fingers to flange z ~0.28-0.29 m in both cameras (the tool is ~29 cm long, not the planned 23), but the shaft is smeared
  SIDEWAYS: across-shaft std 6-11 mm even near the tip (a 6 mm shaft would give ~2 mm) = stereo foreground fattening on a
  thin object; camera_2 also ~8 mm off camera_1 in x (camera_2 was already suspect in the box work).
- zedtip (6 pairs, HD720 ~0.9-1.0 px/mm): **tip 0.287 m below the flange, pairs -8.35/-7.13/-7.06/-6.86/-7.07/-7.03 mm vs
  the wrist end (0.294, a sparse noise run)**: flat after the first pair in capture order -> no tool creep during the
  6 min of zedtip moves; consistent with the dense end of the wrist points (0.28-0.29). Slip between grasp and tipcal
  cannot be checked (wrist value unreliable). NOTE the stored tip_flange = wrist LATERAL (unreliable) + ZED axial.
- pinscan: ZED HD720 detection weak (head IoU 0.09; pin heads ~10 x 20 px at ~1 m; a touching pair fused, one pin
  missed: 4 of ~5); wrist fit inconsistent (yaw 0 vs 90 view 1.9-10 mm; ZED vs wrist 2.6-12.7 mm). Wrist height map
  (`tool_1336/pinscan/wrist_heightmap.png`): the bare table reads -2..+8 mm (cameras ~0.3 m away), so the 2.5-13 mm band
  holds ~22k points mostly table noise; 10 mm pins barely separate. The synthetic selftest (0.08 mm) assumed far cleaner
  depth than the Gemini delivers here.
- Conclusion: wrist DEPTH cannot do either job at this range. Next: wrist COLOUR (dark heads / dark shaft on a white
  table = strong contrast; 0.5-0.7 mm/px): tool axis from the two shaft silhouettes (plane per camera -> intersect),
  pins by the CAD silhouette fit (pin_detect_zed machinery with a wrist camera) on the table plane (plane from many
  averaged depth frames). Captures need the colour stream saved (not done in tool_1336).

### 2026-11-17 ~16:30 pin sorting session-1 scripts ready (robot not run): `mpc_free_space_session.sh tool ...`
- New preset `tool` (additive: 1 case line + 1 block; CAMERA=3 = both Geminis with depth registered, GRIPPER=1, ZED
  capture HD720 every 0.5 s into <run>/zed + a copy of push_cams_real.yaml at capture time). Driver
  `scripts/real/tool_session_real.py`, steps in order: `tool grip tipcal zedtip pinscan`
  - grip: open, you insert the screwdriver (shaft straight down), Enter, grasp 50 N, width check;
  - tipcal: tool_tip_calib.py --live at home (tip ~0.37 m above the table);
  - zedtip: 3 sites x 2 hand yaws, tip 6 cm above the table, then raised 8 cm (pose + wall time logged); after the
    session (robot off) `zedsolve` pairs ZED frames by wall time -> tool_tip_zed.py -> tool_tip.yaml updated;
  - pinscan: pin_detect_zed on the newest ZED frame (ROI from --pin-region via new `roi_from_region`; dark blobs > 8
    heads skipped = tool / arm) -> hand over the cluster, tip 5 cm up, yaw 0 and 90, wrist depth -> mask_tool ->
    table z from the wrist cloud -> pin_fit -> ZED vs wrist per pin (+ wrist yaw-0 vs yaw-90 consistency).
  Joint-space moves only (joint_calib_real.py's move_to_start + move_monitor machinery, copied), every chain checked
  before moving: pik.check (joint margin >= 0.25 rad, TCP / fingertips / cameras >= 15 cm) + tool tip >= 4 cm along
  the joint-linear moves.
- Checked offline: `--dry-run` OK for all zedtip poses (margin 0.44 rad, hand 16 cm, tip 6.0 cm; tips at ZED pixel
  (714-865, 477-522), 0.87-0.97 m, ~1.0 px/mm at HD720) and pinscan over 5 cluster spots (hand exactly 15 cm = at the
  limit: a shorter real tool makes the check abort before moving). zedsolve end-to-end on a fake run (synthetic HD720
  frames at the real ZED pose): +3.21 mm vs true +4.0 mm beyond the wrist end (2 pairs, no calibration error).
- **ZED moved + recalibrated again by another session (d8b2f2a)**: zed_snap_1055 must use the pose at capture time
  (saved as `push_cams_real_at_capture.yaml` next to it; `pin_detect_zed.py --cams`); with today's pose the same image
  gave 7 pins 6 cm off. With its own pose: unchanged 5/5.
- Robot NOT run (ZED / robot in use by another session). Before the session: robot free, no heavy local jobs.

### 2026-11-17 ~15:00 closed-loop declutter on the LCS plant: 5/5 with neighbours as sampler keep-out
- `mujoco_push/diag/declutter_lcs_test.py`: all zed_snap_1055 pins are free 22.6 g bodies; loop = declutter.plan_push
  on the current poses -> C3+ (Q x100, z_push 5 mm, r 3 mm, mu_ee 0.2) pushes the chosen pin -> replan.

  | variant | result | pushes | max disturbance of other pins |
  |---|---|---|---|
  | blind | 3/5 stuck (dead end: touching pins) | 2 | 51 mm |
  | blind + path fix | 3/5, then the same push repeated | 6 | 51 mm |
  | multi, extras free (11-09 clutter settings) | push 0 timeout 13.7 mm | - | 33 mm |
  | multi, extras held (w 5000 / 500 / 50) | stall: nothing moves | - | 0 |
  | blind + neighbours as LCS obstacles | push 0 14.9 mm left, push 1 failed | - | 26 mm |
  | **blind + neighbours as sampler keep-out only** | **5/5 (s0 and s1)** | **3** | **2.6 / 12.6 mm** |

  Mechanisms: (1) the C3+ sampler picks pusher positions on ANY face, incl. the faces between pins, so pushes plough
  into neighbours (the declutter planner's tool-access check is ignored by it); keep-out discs (obstacle_discs,
  r_min 5 mm) on the other pins fix that. (2) sample_clearance 27 mm vs 10-15 mm pin gaps: with neighbours in the
  sampler's object list no sample survived -> pusher never moved (all "hold" stalls); 8 mm (tool r 3 + 5) used.
  (3) Rigid obstacle discs in the LCS: the model treats a neighbour as a wall, plans shove into it, the real pin
  slides. (4) Path check needed min(2 mm, start gap): touching pins were unseparable. (5) Failed pushes (< 20 %
  progress) are now skipped on replanning (blind loop repeated one push 3x).
- **Held-out** (6 random clusters, 5-7 pins in ~9 cm, 0-2 graspable at start; `~/ci_mpc_runs/pin_lcs/heldout/`,
  blind + keepout, seed 0, <= 12 pushes): **5/6 scenes fully graspable, 34/36 pins.**

  | scene | pins (graspable at start) | result | pushes | sim time | max disturbance |
  |---|---|---|---|---|---|
  | 0 | 5 (1) | 5/5 | 2 | 48 s | 3.0 mm |
  | 1 | 6 (1) | 6/6 | 3 | 54 s | 4.3 mm |
  | 2 | 7 (0) | **5/7** (push limit) | 12 | 365 s | 60.4 mm |
  | 3 | 5 (2) | 5/5 | 5 | 134 s | 15.2 mm |
  | 4 | 6 (1) | 6/6 | 5 | 102 s | 20.5 mm |
  | 5 | 7 (0) | 7/7 | 10 | 270 s | 44.7 mm |

  Failure modes (scene 2, NOT tuned on): (a) the pushed pin shoves neighbours (51 / 60 mm in one push): keep-out only
  protects the pusher's start; blind C3+ does not know pin-pin contact and the actual path leaves the planner's
  straight line; (b) a "timeout" at 1.1 mm (yaw > 0.2 rad) counted as a failure; (c) pin 1 near x 0.61 failed 3x,
  moving away from its targets (cause open). 40 s timeouts dominate the time (7 of 12 pushes in scene 2).
- Next (on NEW tuning scenes, then re-run these 6): multi with the k nearest pins as FREE extras (model knows pin-pin
  contact) + primary sampling + keep-out; done = position within tol (yaw only for graspability, re-checked by the
  planner); shorter timeout on no progress.

### 2026-11-17 ~13:40 real A+Q (admm 1, g_ratio 20) with cube_tracker + push-side start: worse, stopped (src-eb)
- c3push_1333 (user stopped at ~103 s, not reached): first push 99 -> 48 mm in 1.3 s as before, then 80 s stuck at 34-40 mm:
  17 short pushes, 6 from the +y (goal) side, 3 landings on the useful -y face abandoned within 0.1 s ('cheaper sample').
  No perception retreats (track age <= 0.21 s); the "retreats" are planner repositionings. Loop 87 ms (vs ~110 ms).
  MuJoCo combo winner A+Q (0.94 at 5 mm) does not carry over here; the abandon-the-good-face problem is unchanged.
- Offline (plan_vs_rollout, c3push_1325 states): one C3 solve N7/admm3 10 ms, N14 22 ms, A+Q 6 ms, N14+A+Q 13 ms.
- Offline (horizon_check, 10 'cheaper sample' moments of 1314/1322/1325): the abandoned -y push is predicted to move the
  cube 9-29 mm toward the goal, but its rollout cost is 90-97 % ROTATION (1500-7850 vs position 42-167) -> rated 3-25x worse
  than doing nothing elsewhere; N 14 makes the ratio worse (0.04-0.16 vs 0.14-0.72). Next: rotation weight in the
  position phase / model spin (sphere contact lets the 50 g cube spin), then the switch rule.

### 2026-11-17 ~13:30 offline: wrist pin fit, runner --tool, C3+ on a steel pin (LCS plant) -> object cost must scale up
- Offline only (ZED / robot used by another session; tests 1 BLAS thread, niced, <= 4 processes).
- `ci_mpc_perception/pin_fit.py` (4643184, 8fcfc11): fine pin poses from wrist depth: points 2.5-13 mm above the
  table, EM assignment to the nearest pin surface, per pin (x, y, yaw) robust fit to the CAD SDF (head box U shank
  cylinder); `mask_tool` drops the held tool (calibrated axis + radius). `scripts/real/pin_fit_selftest.py` (ray-cast
  both wrist cams, 5 zed_snap_1055 pins, tip 4 cm above the table, priors +-2 mm / 5 deg): **0.08 mm / 0.15 deg
  median (p95 0.26 mm / 0.42 deg), 25/25 refined, ~550 pts/pin**. IDEAL depth: real Gemini noise on black oxide /
  shiny shanks and the hand-eye (0.5-1 mm) are not in it.
- Real runner (5af150a): `--tool tool_tip.yaml` = calibrated 3D pusher centre (flange -> TCP frame via the URDF;
  checked against FK at a random pose) + radius; `--z-push`; exits if z_push <= --z-floor. Defaults unchanged. NOT run.
- C3+ closed loop on the LCS plant (`mujoco_push/diag/multi_lcs_test.py`, new `--obj/--ee-radius/--z-push/--set`):
  the 3 planned 30 mm pushes of zed_snap_1055, steel pin 22.6 g, mu_ee 0.2, pusher r 3 mm, 40 s:

  | config | pin0 (axial) | pin1 (lateral) | pin3 (diag) |
  |---|---|---|---|
  | defaults (z_push 31 mm) | no contact | no contact | - |
  | z_push 5 mm | 29.0 mm left | 20.5 | 26.7 |
  | + sampler lengths x0.3 | 28.8 | 28.5 | 29.7 |
  | + Q x10 | 9.9 | **REACHED 38.2 s** | |
  | + Q x10, progress_loops 48 | 7.6 | **REACHED 28.8 s** | |
  | **+ Q x30** | 4.4 mm (yaw 0.30 > 0.2 tol) | **REACHED 15.6 s** | |

  Mechanisms: (1) z_push 31 mm is the box value: the pusher passed over the 10 mm pin (the real runner's rule gives
  9 mm = the head's top edge -> use --z-push ~5 mm). (2) Cost scale: C3 costs are quadratic in the error; a 30 mm goal
  error costs ~45x less than the ~0.2 m box errors the weights were tuned for, so R dominated: timid plans (pusher
  creeps ~4 mm/s in c3), the 16-loop progress check fires, repos thrash. Scaling Q (not the sampler lengths) fixes it.
- Q sweep (w_Q / w_Q_pos x k, z_push 5 mm, repos_height 0.04, pos_tol 5 mm, ang_tol 0.2 rad; seeds 0/1), reached /
  final err / time:

  | k | pin0 axial | pin1 lateral | pin3 diag | total |
  |---|---|---|---|---|
  | 30 | s0 no (4.4 mm, yaw 0.30); s1 27.9 s | 15.6 s; s1 16.5 s | 12.0 s | 4/5 |
  | **100** | **21.5 s 3.3 mm; s1 22.0 s 3.8 mm** | **28.4 s 1.3 mm; s1 16.2 s 5.0 mm** | **14.8 s 2.6 mm; s1 13.4 s 2.2 mm** | **6/6** |
  | 300 | 15.8 s 4.6 mm | no: 0.3 mm but yaw 0.56 rad | no: 1.0 mm, yaw 0.97 rad | 1/3 |
  | 30 position_only | 12.8 s, yaw 1.57 rad (!) | 13.2 s, yaw 0.13 | 14.8 s, yaw 0.61 | 3/3 pos |

  **Adopt for pins: Q x100 (w_Q 8000, w_Q_pos 5000)** (non-monotone: at x300 position swamps the yaw term and the pin
  turns 30-55 deg). position_only reaches fast but turns pins up to 90 deg (would block neighbours / their fingers):
  not used. LCS plant = the planner's own model, so this only shows the controller's tuning is sane, not real-world
  pushing; Isaac / real decide. Logs ~/ci_mpc_runs/pin_lcs/.

### 2026-11-17 ~12:45 declutter criterion + greedy push planner (ci_mpc_planner/declutter.py)
- Gripper = standard Franka hand (user). Graspable = top-down grasp across the head (closing perpendicular to the pin
  axis) at a PRE-GRASP opening of head width + 2 x 6 mm = 22 mm (not fully open; user asked), finger footprints 17.6 mm
  (pad, along the axis) x 15.2 mm (thickness) keep >= 4 mm from every other pin; grasp centre may slide +-4 mm along the
  head; grasp across the shank as fallback.
- Planner: greedy one push at a time; candidates = ungraspable pins + blockers; targets on rings 3/5/7/10 cm x 24
  directions x yaw 0/+-30 deg inside the reach box; valid when the moved pin is graspable there, >= 4 mm from others,
  the screwdriver has a free 25 mm strip behind it, and the SWEPT path stays 2 mm clear (added after the first plan
  pushed pin 3 70 mm straight through pin 4). Score = 100 x pins left + push mm + yaw.
- zed_snap_1055 (5 detected pins): now 1/5 graspable (clearances 0/0/0/0/20.7 mm) -> **3 pushes of 30 mm (pins 0, 1, 3)
  -> 5/5**; 20 s plan (early-exit boolean checks: 110 -> 11 s before the path check). View:
  `scripts/real/declutter_view.py pins.json` -> `~/ci_mpc_runs/real/pins/zed_snap_1055/declutter_plan.png`.
- Not modelled yet: pins shoved by the pushed pin / the tool (C3+ multi-object LCS decides contact), push feasibility
  of pure axial pushes vs C3+, reach of the screwdriver tip near the table edge.
- ZED is in use by another session (user, 12:40): this session touches no camera / robot until told.

### 2026-11-17 ~12:15 ZED coarse pin detector (pin_detect_zed.py), first real frame
- Camera plan (user): **ZED = coarse global pin poses, wrist Geminis = fine pose when the tool is close** (they aim at
  the tool tip, ~0.2 m below the flange, so nearby pins are in their image centre at 0.5-0.7 mm/px).
- `scripts/real/pin_detect_zed.py`: masks dark (V < 75: heads) + not-table (V < table median - 28: heads + shanks) ->
  heads per dark component from its area vs a rendered head there -> k-means seeds -> (x, y, yaw) per pin fitted
  (Nelder-Mead, all pins jointly, overlap penalty) so the projected 3D CAD outline (head box + shank box) matches.
- zed_snap_1055 (5 pins, 2 touching): **5/5 found, shank side right for all, touching pair split**; head IoU 0.71,
  pin-vs-non-table IoU 0.84; overlay `~/ci_mpc_runs/real/pins/zed_snap_1055/pins_overlay.png` aligns to ~2-3 px
  (~1 mm). 1.8 s wall incl. Python start. No ground truth yet (accuracy = visual only). Correction: 5 pins, not 6.
- Next: declutter goal criterion (finger clearance per head), wrist-Gemini fine pose (depth: 10 mm heads at 0.2-0.3 m).

### 2026-11-17 ~11:55 ZED axial tip (tool_tip_zed.py) + first look at the real pins
- `scripts/real/tool_tip_zed.py` (f586a32): per site image A (tool down, tip ~6 cm above the table) and B (raised 8 cm)
  -> |A-B| sampled along the projected tool axis (strip MAX over the shaft width; threshold = background noise level,
  not 50 %: a duller cone was cut off at 50 %, -4..-6 mm) -> end along axis_flange. Selftest with ONE fixed ZED bias
  (1 mm / 0.1 deg) + FK 0.5 mm, scored as **tip height above the ZED-measured table at the push spot (what the runner
  uses): 0.70-0.95 mm rms for pointed tips (23-37 deg), 2.2 mm for a flat end** (its rim projects below the axis end;
  correctable later). Absolute flange-frame error alone is +-4-7 mm per site with per-site extrinsic draws: the ZED
  bias cancels only against the ZED's own table. Robot capture (poses + A/B pairs) not written yet.
- User (2026-11-17): the pins **lie flat**; "decluttered" = **separated enough to grasp with the gripper** (free finger
  space on both sides of each head).
- ZED HD2K snapshot with 6 pins on the table: `~/ci_mpc_runs/real/pins/zed_snap_1055/` (zed_left.png, calib, blobs.png).
  Heads are **dark** (black oxide), shanks **bright machined** -> strong contrast on the white table. Pins at base
  ~(0.49-0.53, 0.25-0.31) m, near the image's bottom-right edge, 0.4 mm/px. Plain dark-threshold + table ray cast:
  extents ~50 mm (10 mm height smears the projection) and touching pins merge (blob 2 = 2 pins) -> needs a CAD
  silhouette fit per instance (seg2d_proto style: projected 3D pin outline vs mask, dark head + bright shank).

### 2026-11-17 ~11:20 pin geometry from the user's CAD (docs/assembly_8fd9acc_bolts.step) -> planner object `pin`
- STEP (mm, one solid, 12 faces) read from its surfaces: **square head 10 x 10 x 20 mm** (4 planes 5.0 mm from the axis),
  **shank dia 8 x 19 mm** (1 x 45 deg end chamfer, 30 deg taper to a dia 6.1 neck, R0.6 fillet into the head); length 39 mm,
  volume ~2.88 cm^3, COM 4 mm into the head. **Steel (user): 22.6 g** -> `--object pin --mass 0.0226`; pusher-pin is now
  steel on steel (dry mu ~0.15-0.25, textbook) -> start the planner at `--mu-ee 0.2` (0.42 was the rubber pads), measure later.
- Consequences: lying on a head face it is **stable and does not roll** (COM over the head; the coaxial shank hangs 1 mm
  above the table) -> a sliding planar object, not the rolling screw I feared. 10 mm tall: push at ~4-6 mm, so the tip
  needs 2-4 mm table clearance (axial tip error must stay < ~2 mm). Can also stand on its head end (39 mm tall).
- `objects.make_object("pin")`: head box + shank box (8 x 8, `support=False`); new `Part.support` flag (default True) ->
  ObjectGeometry ground support points only from supporting parts. Pin ground pts all on the head; box / T / tool
  ground points unchanged.

### 2026-11-17 ~11:00 NEW TASK: pin sorting with a screwdriver pusher; tool-tip calibration from the wrist cameras
- User task: declutter / sort small **pins** on the table with C3+ Push Anything so they can be grasped later. Pusher = a
  **screwdriver held in the closed gripper** (replaces the fingertip sphere). User decisions: **sorting only** (grasping
  out of scope: the tool occupies the gripper), pin **CAD provided by the user**, tip calibration **camera-based, automatic**.
- Plan (one stage at a time): (1) tool tip -> runner pusher = 3D tip vector + shaft radius (today: `--pusher-offset`
  along the TCP z only, `push_c3plus_real.py:324,619`); (2) one pin, known pose, measure the rolling-vs-sliding model
  error; (3) RGB pin detection (table-plane ray cast, tool masked from FK + tip); (4) multi-object LCS (`lcs.extras`,
  parked 11-09) + declutter goal selection (free space for the fingers around each pin).
- Geometry: both wrist Geminis' optical axes point ~5 deg off a spot ~0.2 m down the flange z axis -> an axially held
  tool sits near the image centre of BOTH cameras, ~0.2 m away, from opposite diagonals. Tip fixed in the flange frame
  -> no arm motion / joint states needed, only the hand-eye (`wrist_gemini_handeye.yaml`, T_ee_cam).
- New `scripts/real/tool_tip_calib.py` (`--selftest` | `--live` | `--npz`): depth -> flange frame -> crop around the
  flange z axis below the fingertips, cut at the first z gap > 2 cm (drops the table; the handle shadows ~8 mm of shaft
  below it, so an 8 mm gap rule cut the shaft off) -> robust cylinder fit on the lower 60 % (the handle is thicker) ->
  tip = end of the contiguous run of points inside the shaft radius (a 99.5 % percentile cut off the cone: < 1 % of the
  points). Output tool_tip.yaml (tip, axis, radius, pusher centre, per-camera tips, frame scatter).
- **Selftest (synthetic ray-cast depth through the real camera poses, stereo noise, mm quantisation): lateral tip
  offset 0.01-0.03 mm, axis 0.00-0.11 deg, radius within 0.04 mm. Axial end: -0.55 / -1.36 mm for sharp tips (14 / 23 deg
  cone half-angle), -4.9 mm for a PH2-like 27 deg tip, -3.3 mm for a blunt 37 deg tip.** Mechanism: the cameras see the
  tool at ~26 deg from its axis; a tip blunter than that hides its apex behind the shaft end from every flange camera
  (r / cone_len > tan(view)), and the last ~1 mm is thinner than a pixel. Not fixable by processing: the view angle is
  fixed by the mount. So the wrist value is a LOWER BOUND on the tip length (flagged in the yaml).
- Next: axial tip length from the static ZED (sees the tool ~70 deg from its axis, apex visible; tip-to-table measured in
  the same image, so the extrinsic error largely cancels) or an automatic low-stiffness table touch-off. Then a live
  `--live` capture with the real screwdriver (shiny shaft: real stereo depth unknown).

### 2026-11-17 ~13:30 real push-side start; planner leaves a working push; pad planner with fixed hand yaw (src-eb)
- Real, cube_tracker: c3push_1314 (base start: cube at y -0.255 -> fallback) 62.6 s; `--start-side push`: c3push_1322 78.5 s,
  c3push_1325 43.2 s. All OK, 0 retreats (cube_tracker 6/6). The push-side first push moves the cube 54 / 53 mm in 2.2 s
  (err 99 -> 45 mm). After it the planner leaves the useful face: 'cheaper sample' switches 0.0-0.5 s after landing on the
  -y face (3x in 1325, 2x in 1314 / 1322), side-face pushes move the cube 1-3 mm; candidate rollout costs mostly identical
  (165.23 x4, 84.33 x5): the 0.525 s horizon ends before the pusher crosses the 3.5 cm standoff. 1322: 50 s for 8 -> 4 mm.
- Runner: --start-side push steps closer (12 -> 5 cm) / turns (<= 90 deg) into the workspace; --ws-margin 0.08 (default; far-face
  samples of a box near the region edge were rejected with 5 cm). Placement still limited by --region (goal must be inside).
- Pad planner with the plant's fixed hand yaw (LCSFactory.pad_axis_at): 0/3 in 90 s, all within 1.9-5.4 mm but 7 / 11 / 15 deg
  yaw left (face-aligned pad: 1/3, 53 / 59 deg). Better but still worse than the ball planner on the pad plant (6.8 s x3).
  The model can rotate the cube (off-centre pad position, angled push direction, friction); why the planner does not pick
  those pushes is open (likely the same short-horizon scoring).
- Next: opt-in minimum push time before 'cheaper sample' (cp.c3_min_time), longer candidate-scoring horizon; Isaac when free.

### 2026-11-17 ~13:20 Franka fingertip pad in the planner model: worse on the LCS plant (src-eb)
- Real pusher from the CAD (franka_description collision boxes): closed fingertips = one flat block 17.5 x 30.4 x 18.5 mm;
  the runner turns the hand so the 30.4 mm face pushes. Planner model was a sphere (r 8.8 mm, point contact).
- `PlannerParams.pusher_half_width` (opt-in, default 0 = sphere): two contact spheres at +-15.2 mm along the face = pad;
  C3 final_idx covers both pusher pairs. `lcs_plant_gap.py --plant-pad / --plan-pad` (plant pad axis fixed per push).
- LCS plant, today's real push (5 cm cube, +10 cm y), 3 seeds: ball plant + ball planner 32 / 41 / 30 s; **pad plant + ball
  planner 6.8 / 6.8 / 6.8 s**; pad plant + pad planner **1/3** (11.2 s; two stuck 90 s at 5 / 12.5 mm but 53 / 59 deg yaw
  error), solve 125 vs 103 ms. The ball planner copes well with the real pad; the pad model makes the planner unable to
  correct yaw (flat-on-flat contact resists rotation in the model). Not for the robot. Mechanism to check: yaw correction
  needs an off-centre push the two-point model scores as no rotation.
- Earlier gap study (first run) used the default 10 cm box: invalid. Corrected 5 cm partial: base 32 / 41 s, delay 0.15 s
  43 / 44 s, delay 0.3 s 45 s. Rest (noise, frozen, friction, mass, lag) to finish when the machine is free.
- Real, cube_tracker test 1 done: c3push_1252 13.3 s, 1256 28.8 s, 1301 74.7 s: 3/3, 0 retreats (old tracker 4/4, ~3 retreats/run).

### 2026-11-17 ~12:00 real push: perception rebuilt around colour (cube_tracker); planner relaxation finding; --start-side (src-eb)
- **Why the cube estimate failed in contact** (c3push_0942-1106): the ZED depth top-face fit turns into slivers next to the hand
  (robot mask / depth blur) -> size-gate rejects -> estimate frozen 1-4 s; camera_1 views dropped as "partial" (140-171/run) or
  gated against the frozen track; camera_2 scatter 23-32 mm. The ZED colour image shows the cube in every frame.
- **cube_tracker** (`ci_mpc_perception/cube_tracker.py`, runner `--tracker cube`, needs session `ZED_RGB=1 GEMINI_DEPTH=1`):
  colour fit in every camera (color_fit.py: red mask -> projected-outline fit; same-frame depth marks the hand in front;
  fits of a mostly hidden cube rejected), one CV Kalman filter, pusher constraints (no overlap; held at rest when untouched).
  object_tracker unchanged (Isaac / other sessions). Bag replays (ZED + camera_1), estimate > 0.5 s old while pushing / max age:
  c3push_1013 30 % / 2.2 s (object_tracker) -> 0 % / 0.11 s; c3push_1045 0 % / 0.36 s; c3push_1106 0 % / 0.15 s (no false jump).
  Cube at rest: ZED and camera_1 colour fits agree ~1 mm; the old ZED depth fit sat ~7 mm towards the ZED.
- Colour fit on the old tracker (`--color-fit always`, c3push_1045 OK 77.9 s / 5.0 mm, 4 retreats; c3push_1106 ABORT: cube placed
  at the region edge y -0.30 + a hidden-cube fit 3 cm off) -> superseded by cube_tracker.
- Default repos height today 4/4 (0953 37 s, 0955 49 s, 0956 23 s, 1013 35 s) vs repos_height 0.075 0/1: keep the default.
- **Planner finding** (`scripts/real/plan_vs_rollout.py`, 20 logged c3 states of c3push_1013, re-planned offline): over 0.225 s the
  relaxed C3 plan (executed) moves the cube 9.2 mm for 7.9 mm of pusher motion; the SAME plan rolled out with exact contact (the
  planner's own fine-LCS scoring) moves it 2.5 mm. ADMM 6 / 10 / rho_scale 3 make plans agree better but plan almost no cube
  motion (exact 0.6 / 0.3 / 0.6 mm): not a fix. Next: Isaac push suite (tuning / held-out), e.g. execute exact-consistent plans.
- `--start-side push` (opt-in): start --start-back behind the box relative to the first goal (radial start put the pusher behind a
  box that had to move sideways, c3push_1106); falls back to the base side if outside the workspace.

### 2026-11-17 ~10:05 real push error sources: default height 3/3, perception in contact + planner model (src-eb)
- Runs (new ZED pose bc992af, goal_rel (0, +10 cm, 0), Dhalf): default height, both Geminis (`--wrist-cams camera_1,camera_2`): c3push_0953 OK 37.4 s / 3.9 mm, 0955 OK 48.8 s / 4.1 mm, 0956 OK 23.0 s / 4.6 mm. **3/3** vs 0942 (repos_height 0.075, camera_1) 0/1. **Don't adopt repos_height 0.075 on the real robot**: repos 2.1 s, but the gain per push dropped to 0.2 mm (default runs: 1.5-4.8 mm). No camera_2 stall in 3 runs (only a 0.5 s device-lock wait at start-up, harmless).
- New `scripts/real/analyze_c3push.py RUN...` (offline; needs `PYTHONPATH=~/.local/ros_numpy1` for matplotlib): per run analysis/{timeline,topview,perception,model,contact}.png + metrics.json; older runs without dash.jsonl are aligned by matching ZED fits to the track.
- **Solver: not the cause.** 0 QP failures in 6 runs; solve median 103-113 ms in the failed run as well.
- **Perception in contact: main error source.** ZED alone is good (static spread <= 1.3 mm, box 44-54 mm). While pushing, only 12-35 % of ZED fits near the pusher pass the gates (pusher/arm points merge in: long side 60-140 mm -> `size` / `top+size` rejects). The estimate changes in only 33-46 % of samples while pushing (0942: frozen 27 of 35 s), track age 1-4 s, then jumps. Pusher-box gap in contact swings +30 mm .. -15 mm.
- **Planner model: the cube outruns the pusher.** Median over 0.225 s (3 knots) in c3 plans: planned cube 13 / 16 / 31 mm vs planned pusher 6.6 / 7.4 / 11.4 mm (0942 / 0953 / 0956); the real pusher moved 4.9-5.9 mm. Observed cube motion along the plan (accepted ZED fits) = 1-22 % of the planned motion. Quasi-static pushing cannot move the cube farther than the pusher -> check the LCS friction / complementarity in the plan rollouts. Systematic, also in the successful runs.
- **Wrist cameras**: cube at rest, camera_1 is +5..6 mm (x) off the ZED in every run (old and new ZED pose) -> wrist hand-eye offset; the fused track sat 4.7 mm off the raw ZED fit before the first push (0942). camera_2: scatter 23-32 mm, 11 mm off.
- **Force**: |f_xy| 1.6-2.4 N median in free air vs 2.2-3.4 N while pushing; a 50 g cube needs ~0.25 N -> the force estimate cannot detect contact. The script's force-based contact metrics are low-trust.
- Next: (1) remove pusher/arm points before the box fit (pusher pose known) so contact fits are not size-rejected; (2) find why the plan's cube outruns the pusher; (3) wrist hand-eye vs the new ZED pose, camera_2 out of fusion until its scatter is explained.

### 2026-11-17 ~12:40 ZED re-calibrated again (moved ~4 deg) + Gemini check; "silent stalls" were frame delivery (src-59)
- **ZED:** zedcal_1225 / 1232 / 1238 (camera_1 only), reprojection 0.49 px, hold-out in-plane bias 2.9 / 1.7 / 1.5 mm.
  ZED rotated ~4.1 deg, translated < 5 mm vs the 09:30 pose: with the old pose, table points were 4-6 cm off.
  Installed in push_cams_real.yaml (d8b2f2a). Not yet checked live (next: c3push --mode perceive, board removed).
- **Stalls fixed at the script (3da4c98):** camera_2 (zedcal_1220, view 2) and then camera_1 (zedcal_1222 view 6,
  zedcal_1230 view 5) "stalled" silently. The Orbbec SDK log shows camera_1 streaming at 15 fps up to the shutdown, and no
  kernel USB error: frames were lost between driver and the joint_calib subscriber (1280x800 rgb ~3 MB/frame,
  best-effort DDS), not a camera / cable fault. joint_calib_real.py now re-creates a stale camera's subscriptions and
  waits 8 s more before aborting; verified live (zedcal_1236 look_7: frames back after 5.1 s). The runner's own camera
  subscribers (push_c3plus_real.py) may see the same dropouts (cam_stale / track-age retreats): not yet checked.
- **Gemini check (camera_1):** board-in-base scatter 1.53 / 1.56 / 1.10 mm vs 0.38-0.53 mm this morning. A hand-eye +
  joint-offset refit (offline, 3 placements, NOT saved) lowers held-out scatter on 2/3 placements (0.75 / 2.25 / 0.58 mm)
  but makes the ZED hold-out worse (3.0 / 2.3 / 2.2 vs 2.9 / 1.7 / 1.5 mm): no clean evidence that camera_1 moved on
  its mount; saved hand-eye kept. camera_2 not checked (1 usable image before its dropout, before the fix).
- Placement tip: the board must be fully in the ZED view; at x ~0.8 (near the ZED) it is cut by the image edge and out
  of wrist reach (zedcal_1236 aborted "no wrist camera sees the whole board").

### 2026-11-17 ~09:45 first real run with repos_height 0.075 (src-eb, offline analysis of c3push_0942)
- Run: c3push_0942 (session_20261117_094215), goal_rel (0, +10 cm, 0), `--set cp.repos_height=0.075`, Dhalf gains, camera_1 only, new ZED pose (bc992af). **0/1: TIMEOUT 90 s, final err 8.5 mm / 8.5 deg** (min 8.3 mm at the end, still converging).
- Same goal yesterday at the default height 0.1064: c3push_1319/1408/1410/1411 **4/4** in 60/44/10/75 s.
- The lever did what it should mechanically: per-repos peak z 0.075 (setpoint 0.075; the few 0.10-0.11 peaks are camera-view retreats); repos 2.1 s vs 3.9-4.1 s yesterday; 20 repos in 90 s vs 7-11. Repos did not disturb the cube (median err change per repos -0.8 mm).
- What failed: pushes made less progress. Median err change per c3 push -0.3 mm vs -5.1 (1408) / -1.2 (1411); err sat at 25-45 mm from 35 to 95 s. Contact was not missing (|f_xy|>2 N in 68% of c3 samples vs 59-62%).
- Confounds: n=1, and the ZED pose changed this morning (+8.8 cm x, ~3 deg). Table check OK (z 3.8 mm, tilt 0.56 deg, rms 0.8 mm); tracker size [47, 54] mm. Three 1 s track-age retreats.
- Next: 1-2 runs at the default height under the new calibration to separate calibration from height, then alternate default / 0.075 on the same goal. Do not adopt 0.075 on the real robot yet.

### 2026-11-17 ~09:30 ZED re-calibrated after it was moved (src-59, zedcal x3)
- Result: ZED pose from zedcal_0918 / 0923 / 0927 (HD720, 3 board placements), reprojection 0.39 px, hold-out in-plane
  bias 0.8 / 0.8 / 3.2 mm. The 3.2 mm is the placement at y +0.21, at the edge of the planned views (only 6 candidate
  views there; AUTO_PER_CAM=6). The ZED had moved +8.8 cm in x and ~3 deg in tilt vs zedcal_1032. Installed in
  push_cams_real.yaml (bc992af). Not yet checked live (table z / box track: next c3push --mode perceive, board removed).
- camera_2 stalled a 4th time (zedcal_0918, pose 11, silent). Fix 79a3493: GEMINI_CAMS=camera_1 also for zedcal / boardcal
  (driver, cam topics, planned views; the clearance check keeps both mounted cameras). 0923 / 0927 ran camera_1 only:
  8/10 and 6/8 board views, no stall.
- Next time: `GEMINI_CAMS=camera_1 mpc_free_space_session.sh zedcal`, board |y| <= 0.15 m, ZEDCAL_WITH for runs 2-3.

### 2026-11-17 ~08:00 overnight Isaac result (src-eb) -> robot session
- Scoreboard (5 cm cube, ZED-fed, 10 goals per seed, 90 s; within-batch comparisons only, BLAS 1 thread):

  | config | tuning goals (s0 s1 [s2]) | held-out goals (s0 s1 s2) |
  |---|---|---|
  | ON / OH baseline tracker | 0/20 | 0/19 |
  | +T (today's real tracker) | 9/30 (b2), 5/20 on s0 s1 | 10/30 |
  | +T+S known-size anchoring | 20/30, 12/20 on s0 s1 | 13/30 |
  | +T+E3 repos_height 0.075 | 15/20 | **21/30** (9, 5, 7) |
  | **+T+S+E3** | **17/20** | **20/30** (6, 7, 7) |
  | +T+E2 progress_drop 0.25 | 12/20 | - |
  | +T+S+E2 | 9/20 (does not stack) | - |

- Adopt: (1) `cp.repos_height=0.075` (default 0.1064): repos 6.1 -> 3.9 s, the single largest lever, holds on held-out.
  Real runner: `--set cp.repos_height=0.075` (same z frame; pusher clears the 5 cm cube by 2.5 cm - check on the robot
  at low speed first). (2) Known-size anchoring (+S) helps alone (13 vs 10 held-out, 12 vs 5 tuning); on top of E3 it
  is within noise (+2 tuning, -1 held-out). On the real ZED faces read LONG (54-57 mm), so `--size-anchor` is mostly
  inactive there: measure the real ZED bias first (pusher-touch ground truth), then decide.
- Also new, not yet closed loop: `--cam-stale 4` (retreat when the hand hides the box; 5 deadlocks in 23 Isaac runs);
  arrow confidence rules (wrong 180 flips 5-12.5 % -> 0-0.8 % in Isaac) for `--arrow`.
- Drop: contact coast 3 s (14 vs 20/30), progress_loops 32 (7/20), S+E2.
- Isaac is stopped; machine free for the robot.


### 2026-11-16 ~19:00 dashboard replay (step 2)
- New real runs log the dashboard stream into the run folder:
  - `dash.jsonl` (runner: state 20 Hz, plan per solve, events);
  - `perception_dash.jsonl` (tracker param `viz_log`: <= 10 Hz per camera + every point frame);
  - ~1.3 MB per minute (demo measurement), flushed every 1 s.
- Replay tab (`scripts/real/dash_runs.py`):
  - lists the run folders under `--runs-root` (default ~/ci_mpc_runs/real);
  - plays one back in the browser: play / 0.25-4x, step per solve (arrow keys), +-5 s, slider, click an event or a
    chart to seek, "whole run" chart window with a playhead, a log that follows the playhead;
  - links: `?run=<rel>&t=<s>`, `&nolive=1` for review only; `dashboard.py --replay <dir>`.
  - Recorded runs go through the live server's event derivation, so replay shows the same mode / hold / track /
    rejected-fit events.
- Older runs (the 18 real c3push folders so far) replay from traj.npz + log.jsonl + perception_meas.jsonl +
  summary.json. They have no plan geometry, candidates or tracks. Perception is put on the traj clock with
  mtime - t_last - 1 s, so it is aligned to ~1 s.
- Checked:
  - c3push_1410 (legacy) loads in 0.33 s / 386 KB; events match the run (goal reached +9.7 s vs 9.8 s logged);
  - a 45 s demo run with `dashboard_demo.py --out` replays in full (plan ghosts, candidates, tracks, the hold).
- Fixed on the way: NaN in JSON (C3+ curr / best can be nan; browsers reject NaN, so the message was dropped
  silently) -> null in C3Viz, TrackerViz and the server.
- Correction to the 18:45 entry: its SIGTERM check had killed the wrapper shell. Re-checked on the Python process:
  SIGTERM stops it.
- Not checked yet: a real run writing dash.jsonl (no robot / fake run while the Isaac batch was running), and playback
  in a real browser (headless Chrome can only capture still frames, so seek / layout are checked, not play).

### 2026-11-16 ~18:45 localhost dashboard for the C3+ push runners
- `python3 scripts/real/dashboard.py` serves http://127.0.0.1:8770 (`--host 0.0.0.0` for a laptop on the lab
  network; no auth). Standard library only: http.server + server-sent events. The page is plain canvas and works offline.
- Page:
  - top-down table (follow / region view): goal, camera box (red when stale), C3+ object plan, lookahead, sent path,
    candidates with costs, pusher / set-point / lag, force, fits / rejected fits / tracks, ZED object points, 15 s trails;
  - synced time series with c3 / repos / held bands: position and yaw error, track age vs perc_hold, plan ms vs the
    70 ms period, lag, |F|, rollout cost current / best (log);
  - event log: goal results, holds, aborts from the runner (`/c3plus/events`), plus server-side events: mode changes
    with the reason, QP not ok, |F| > 12 N, track appeared / lost / frozen, rejected fits per 5 s, runner silent;
  - perception table: per camera and per track.
- Feeds: JSON topics next to the markers (`/c3plus/dash/{state,plan}`, `/perception/dash`). The dashboard keeps
  5 min of history and the events across page reloads.
- `scripts/real/dashboard_demo.py`: demo feed without robot or Isaac. The real C3+ planner with "perfect execution"
  plus a fake ZED, through the real C3Viz / TrackerViz code.
- Checked with the demo + headless Chrome screenshots. Bugs fixed on the way:
  - "idle" badge while live: liveness now comes from the server timestamp;
  - one 5.6e7 cost spike flattened the cost chart: log scale;
  - the region view made the box tiny: follow view is the default;
  - rclpy swallowed SIGTERM: own handler, `kill <pid>` stops it.
- Not checked yet: a real or fake-robot run (the Isaac batch was running).

### 2026-11-16 ~16:30 why today's real C3+ pushes differed (src-59, offline log analysis, no runs)
- Runs: contact-push c3push_1311/1315/1319/1352/1408/1410/1411, goal +10 cm in y. Tolerances 5 mm / 0.05 rad (90 deg
  symmetry). Planner friction model all day: mu_ee 0.42 (pusher-cube), mu_ground 0.46 (cube-table), m_obj 0.05 kg
  (runner defaults = dairlib mu_per_pair_type). The real PLA-on-table mu was never measured. LLC joint friction comp:
  off.
- Time split (s): 1410 = 6.0 start + 2.5 main push + 1.2 end; 1319 = 6.0 + 5.9 + 48; 1408 = 5.4 + ~10 + 28;
  1411 = 5.8 + ~9 + 60. Repositioning took 61-69 % of the solves in the long runs (1319 311/512, 1411 410/592).
- What works: in every run, after one repos, a single C3 episode pushes 75-100 mm in 2.5-6 s (46-69 % contact,
  ~4 N). The planned pusher path goes 14-24 mm into the box.
- Lost 1, start: the first c3 episode starts 12 cm back (start_back), never reaches the cube (closest 44-66 mm from
  its centre), and the 16-loop progress check (~1.7 s at ~105 ms per solve) sends it to repos (3.6-4 s). That is ~6 s
  in every run.
- Lost 2, end game: from 5-25 mm every c3 episode ends on "progress" after 1.6-2.5 s and repos (3-4 s, up to
  10.6 cm at 0.1 m/s), so each try costs ~5.5 s. The end-game plans barely enter the face (planned min 30-35 mm from
  centre vs 33.8 mm touching): 25-40 % of these episodes never touch, and many others touch at a corner (offset along
  the face 18-35 mm), so the cube turns instead of moving.
- Lost 3, estimate noise of the same size as the tolerance: with the arm up and the cube untouched, the estimate
  wanders 1.7-3.6 mm rms (max deviation per window 4-8 mm median, up to 15-19 mm). Estimate at release vs ZED
  0.8-1.6 s after lift: 7.7 / 10.9 / 15.9 mm (p50/75/90, n=38), but ~5-8 mm of that is already present before any
  contact (fused estimate vs raw ZED fit bias). 3 of 4 successes were declared during a repos, as the estimate
  settled under 5 mm.
- Lost 4, perception glitches: phantom jumps of +100 mm (1319 27.7 s), 104 mm (1352 45.6 s), 62 mm (1315); an 11 s
  stale-track retreat (1411 42.6 s). 1315/1352 were fixed by src-eb (freeze / phantom guard).
- Main push landing: <=11 mm (1410, 1319, 1408) or 23-29 mm with ~35 deg turn (1411, 1352). This does not set the
  total time on its own (1319 landed at 7 mm and still took 48 s more).
- Friction from the logs: not identifiable. Cube-table friction is ~0.23 N (0.05 kg x g x 0.46). The O_F_ext observer
  reads 1.2-2.9 N horizontally in free air (offset varies with pose) and 3.6-4.5 N in moving contact, so the
  friction is ~10x below the observer's noise floor. The slide after release is ~0.2 mm. mu_ee (stick/slip of the
  finger on the face) is only weakly observable, because the tracker places the box using the finger contact.
  If measured later: tilt test (mu = tan angle, table surface and finger pad), then Isaac configs where the sim
  friction differs from the planner model (all Isaac runs so far use PUSH_MU = model). Parked by the user 2026-11-16.
- Levers to test (Isaac suite first, one at a time): start in repos / smaller start_back; progress window in seconds
  and/or a softer progress_drop when within ~2 cm; a lower repos height for small corrections; a face_margin to
  keep end-game samples off the corners; estimate smoothing while static.

### 2026-11-16 ~15:45 live viewer for the C3+ push runners (RViz2 / Foxglove)
- What it shows: what C3+ plans, what the vision pipeline sees, and what is commanded. Topics (all frame `base`):
  - `/c3plus/viz/plan`, one per solve: lookahead goal, predicted object poses over the N knots, pusher knots, the
    commanded path, candidate pusher spots labelled with their rollout cost.
  - `/c3plus/viz/state`, 20 Hz: goal, camera box estimate (red when stale), measured pusher vs set-point, lag line,
    O_F_ext arrow, workspace region, a HUD (mode / reason / errors / plan ms / track age).
  - `/c3plus/status`: the HUD as JSON.
  - Perception: `/perception/viz` (gate-passed fits green, rejected fits red with the reason, tracks
    blue / yellow when frozen / grey when coasting, camera poses) and `/perception/viz/points_<cam>` (object points
    after table / hand removal).
- Code: `scripts/real/c3_viz.py`, `ci_mpc_perception/viz.py` (tracker param `viz`, default off), and
  `scripts/real/viewer.launch.py` + `viewer.rviz`. The robot model comes from its own robot_state_publisher with the
  `viz/` prefix. `foxglove:=true` adds foxglove_bridge on :8765.
- Runner hooks: `push_c3plus_real.py` publishes by default (`--no-viz` turns it off). `w_cycle` returns a
  `viz` dict, which Isaac ignores.
- Cost: planner markers 1.8 ms per solve + tick; tracker 5 ms per frame with a cloud (cloud every 3rd frame).
- Checked offline: one real C3+ solve -> 22 plan + 10 state markers; tracker markers delete stale ids; the launch
  publishes `/viz/robot_description`. Not checked yet: RViz on screen and a closed-loop fake run (an Isaac batch
  was running at load 70).
- Usage: `ros2 launch scripts/real/viewer.launch.py` on the runner's ROS_DOMAIN_ID. Record for replay with
  `ros2 bag record /c3plus/viz/plan /c3plus/viz/state /c3plus/status /perception/viz /perception/viz/points_zed
  /joint_states`. On real-robot runs prefer a second PC (RViz is ~1 core + GPU).

### 2026-11-16 ~14:30 pool parked (4/4 fake closed-loop failures); corner-contact stale case (src-59)
- Fake runs, blind-side 0.05 + `--mu-push 0.4`, `--contact-push`, tracker fa1cd69 + 8eee5e4:

  | Run | Result | Retreats | Notes |
  |---|---|---|---|
  | eval_workers 4 + predict_clamp_dt 0.1 + progress_loops 45 | TIMEOUT, 46.4 mm | 0 | solve 38 ms |
  | serial + predict_clamp_dt 0.1 | 1/1, 12.3 s | 0 | |
  | serial (regression) | 1/1, 70.3 s | 2 | |

  12.3 vs 70.3 s is run-to-run variation (the clamp is a no-op at ~95 ms solves).
- Pool: with the clamp the plan runs ahead (plan-point penetration p90 2.5 mm), but the set-point lags it by up to
  20 mm (runner rate limits / leash / cross-fade), so the box barely moves. The pool is parked (eval_workers default 0)
  until it can be judged on the Isaac rearrangement suite with all the timing parameters scaled together. The CSC
  matrix-build speedup (bit-identical) stays on.
- Remaining stale case (sent to src-eb): pusher at a box corner on the ZED side. Contact is rejected as 'span', the
  pusher is not "away", so there is no hold: stale, then retreat. Proposed: corner contact as a one-sided measurement,
  or count span-rejected, non-penetrating as away.

### 2026-11-16 ~14:10 fake set on tracker 1f4ee2a (freeze at separation) + fake friction + pool retest (src-59)
- Fake runs (robot off, `--contact-push`, n=1 each):

  | Run | Result | Retreats | Notes |
  |---|---|---|---|
  | blind 4 s | 1/1, 16.5 s | 1 | est p95 5.0 mm; the r2 phantom (52 mm) is gone |
  | blind-side 0.05, mu 0 | 1/1, 86.6 s | 2 | fine correction 15.3 s |
  | blind-side 0.05, `--mu-push 0.4` | 1/1, 55.1 s | 0 | fine correction 6.2 s |
  | same + eval_workers 4 + progress_loops 45 | TIMEOUT, 35.9 mm | 11 | |

- Regression in 1f4ee2a: a hold needs a freeze, and a freeze only happens at an away transition. So a hand
  approaching the box's ZED side without touching (the c3push_1315 case) goes stale again: a 3.3 s retreat loop,
  10x, with the estimate within 1 mm. Proposed (src-eb): also freeze at the moment the camera loses the box while
  the pusher is away.
- Pool closed loop: 3/3 runs failed. Suspected cause: the predict_x0 clamp scales with the solve time (+-20 mm at
  100 ms, +-2.6 mm at 36 ms), so each plan restarts from the lagging measured EE. Plan penetration -1.6 mm (others
  ~0). Opt-in `cp.predict_clamp_dt` (686a2bb) for the next test.
- Late-phase analysis (all runs): runner limits do not clip in c3 mode (plan point = set-point). The plan slides along
  side faces, and the fake's contact was frictionless, unlike the planner's LCS (mu_ee 0.42). Fix: `--mu-push`
  (8b31faf).

### 2026-11-16 ~13:40 C3+ 3x faster on the CPU (opt-in pool); fake checks: static_hold bug, pool not yet a win (src-59)
- Planner (20d343d): constraint matrix built densely -> CSC (bit-identical to the lil build; 122-128 -> 105-110 ms
  per step), plus an opt-in candidate process pool `ControllerParams.eval_workers` (runner: `--set
  cp.eval_workers=4`).
  - Speed: 37-43 ms per step (p90 44-51, max 62-77) against the 70 ms replan period.
  - Plans: bit-identical to serial over 250 replayed fake states.
  - CPU: 2.3 cores at a 70 ms period.
  - Bug fixed on the way: `_costs` sets the C3 options' g_lam / g_eta each step, so the options go with each task.
  - Check: `scripts/real/c3_pool_check.py <run>/traj.npz`.
  - GPU not used: the QPs are tiny (a few hundred variables), and the old `scripts/gpu_mpc_server.py` is the peg
    sampler, not C3+.
- Fake checks with tracker 4ac8830, `--contact-push` (13:23-13:36, robot off):

  | Run | Result | Retreats |
  |---|---|---|
  | blind 2 s | 1/1, 66.6 s | 0 |
  | blind 4 s | TIMEOUT, 42.8 mm | 0 |
  | `--occlude-hand` | TIMEOUT, 12.4 mm | 0 |
  | `--blind-side 0.05` | 1/1, 77.1 s | 1 |
  | `--blind-side 0.05` + eval_workers 4 | TIMEOUT, 27.3 mm | 2 |

  All runs: tracker 13.5 ms per frame, ZED 11.9 Hz, no gaps.
  - Blind 4 s failure, tracker, safety-relevant: after the pusher lifted, the KF coasted on the push velocity
    (26 mm in 0.8 s). static_hold then froze that wrong pose as FRESH (age 0.1-0.2 s). The planner pushed a
    phantom box, error up to 52 mm. Proposed fix (sent to src-eb): zero velocity at separation, freeze the pose from
    the last contact or camera time.
  - `--occlude-hand` and eval_workers timeouts: estimates were good (p95 2.5 / 3.9 mm), so the cause is planner side.
    The eval_workers run stalled at 27 mm with 82 % of the time in repositioning. Suspected cause: cycle-counted
    `progress_loops` 16 is a 0.6 s window at 36 ms per cycle (1.6 s before). Next test: `cp.progress_loops=45`.
    Only one run per setting so far, and fake times are noisy (33-77 s for the same setup).
- fake_push_robot (d4e44ec): `--occlude-hand` (hand cylinders ray-cast into the ZED depth) and `--blind-side D`.

### 2026-11-16 ~12:58 tracker contact fixes on the fake: 4d09402 regressed (2 threads), d1f9947 1/1 x2 (src-59)
- 4d09402 (joint states on a second executor thread): proc 13 -> 60-80 ms/frame, ZED 11.9 -> 7.7 Hz with up to
  2.0 s gaps. Both fake runs failed: 0/1, ~30 retreats each, the track going stale while the box was visible.
- d1f9947 (single-threaded executor again, gap check before span): proc 13-19 ms, ZED 11.9 Hz, no gaps.
  Blind 2 s: 1/1 in 45.8 s. Blind 4 s: 1/1 in 33.0 s. 2 retreats each.
  Estimate vs truth: mean 1.7 / 1.6 mm, p95 8.6 / 3.8 mm. No drag when the pusher leaves.
- Still open (sent to src-eb):
  - A stationary press (fingertip slower than 5 mm/s) is rejected as 'touch_leaving' (239 rejects), so the track goes
    stale while pressing.
  - The contact-only yaw-rate hold freezes yaw while the box actually rotates (14-28 deg error, 4-9 mm), until the
    ZED re-locks.

### 2026-11-16 ~12:45 fake check of tracker fusion 2832236 (--contact-push): pushes work, 2 tracker bugs (src-59)
- Fake robot, robot off, `fake_push_robot.py --blind-contact` (box hidden from the ZED after 1 s of contact). 5 cm cube at
  (0.475, -0.104, -7 deg), goal +10 cm y. Blind 2 s: 1/1 in 45.5 s, no retreats (78.4 s with 2 retreats without contact).
  Blind 4 s: 1/1 in 51.6 s; the track goes stale after the 2 s coast, then back-off 8 mm + lift (fbe5ce2) as designed.
- Good: while contact was applied, estimate vs truth stayed <= 1.7 mm / 2.9 deg (2 s windows).
- Bug 1, drag: contact's touch band pulls the face up to 1.5 mm per update, and at 50 Hz the pulls add up. A pusher
  moving away slowly dragged the estimate 14.7 mm off a still box while the ZED fits were within 1.2 mm.
- Bug 2, contact-only drift: a single face measurement pins neither yaw nor the tangential direction. Over 1.9 s blind
  the yaw estimate drifted from 6 to -22 deg (truth 5-8) and xy went 12 mm off.
- Also: in one window (box turned 31 deg) contact was not applied at all (age grew while pressing), and only 18
  contacts in 1.4 s of pressing (50 Hz gives ~70). Cause not found.
- Handed to src-eb (owns tracking.py), with fix ideas: touch band only when the fingertip moves into the face; a
  tangential/yaw hold while contact-only. Not for the real robot until fixed.

### 2026-11-16 12:12 fake check on the current stack: 2/2
- Runner 689b7f2 (src-eb: plan cross-fade 0.12 s, track age by measurement stamp, retreat, leash, 0.6 rad/s) + tracker
  406733a; 5 cm cube at (0.47, -0.10): +10 cm y 36.7 s (truth 3.7 mm / 2.8 deg), then (0.06, 0, +30) 52.1 s (truth 1.9 mm /
  2.6 deg). Lag med 0.3 / max 8 mm (21 before leash + blend), pusher min z 24.9 mm, track age max 0.18 s, no safety trips.
  Not exercised: occlusion / retreat, merged contact fits (the fake renders no arm).

### 2026-11-16 ~12:15 c3push_1207: fingers landed on the cube (16 N force abort) - corrupted track kept as "fresh"
- Force abort worked (16.2 N > 15 N for 0.05 s, before Franka's ~20 N reflex), during a repositioning descent at
  (0.464, -0.139), z 0.062: fingertips came down on the cube's edge (fz -15.8 N).
- Cause: the planner's cube estimate froze at (0.485, -0.097) with yaw -57 deg from ~21 s while the ZED kept reporting the
  real cube at (0.474, -0.104), yaw ~-3 (51 x 51 mm, 'ok'). (1) Merged cube + finger fits in contact (53 x 128, 66 x 147 mm
  at yaw 30) failed the size gate, but d8f1eb1 let gate-failing fits UPDATE tracks: one corrupted the cube track's yaw;
  the clean fits went to a second track. (2) Freshness bug: the tracker republishes every track each frame with the stamp
  of its last measurement, and both runners judged freshness by ARRIVAL time, so a track unmeasured for up to
  lost_after = 3 s looked fresh; the planner stayed on the frozen one.
- Fixes: gate-failing fits dropped again (still logged with the reason; fit_top 6d3f7f1 removed d8f1eb1's reason);
  PerceptionSource freshness / age() by measurement stamp (system clock real, sim clock Isaac). Real runner track_age()
  must switch to obs.age() (src-eb's file).
- User question: no complete object mesh exists before pushing: the planner uses the given box:LxWxH primitive, the
  tracker fits the visible top-face rectangle; the all-camera scan step (2026-11-15 plan) is not built yet.

### 2026-11-16 12:02 c3push_1202: FIRST REAL CAMERA-FED C3+ PUSH moved the cube 10.8 cm (goal 10 cm +y); aborted on occlusion
- All safeguards (src-eb d39a6a8 / fd3c7f9 / 89a9156) + tracker fixes (d8f1eb1 spawn-only gate, 6d3f7f1 fit_top). Cube
  (0.467, -0.098) -> (0.468, +0.010) in ~12 s of pushing; goal (0.467, 0.002): 8 mm off at the end (tol 5 mm). No reflex,
  no buzz; cube fits 'ok' throughout contact, robot parts only spawn-gated.
- ABORT "box track lost 6 s": the pusher ended at (0.51, 0.03), on the ZED side of the cube; from ~35 s the ZED returned no
  fits at all, and the runner's hold-on-stale keeps the hand in the line of sight (deadlock). Also 22-25 s: hand 10 cm
  above the cube, age 2.8 s. Isaac's runner keeps planning on the last estimate (repos lifts the hand), so it never showed.
  Proposed to src-eb (owns the runner): retreat on stale (lift to table + 0.13, move to the robot side), resume when fresh.

### 2026-11-16 ~12:05 cube lost near the hand: fit_top bug (one-sided top band), fixed
- c3push_1154 (src-eb, robot): "box track lost for 6 s" after my first gate (ed3d925) dropped the cube's fits once the
  hand was at the start pose 12 cm away. Gate changed to spawn-only (d8f1eb1): gate-failing fits update existing tracks,
  cannot start one. Offline Tracker test: still not enough when the cube fits are distorted (old oversize rule).
- c3push_1158 (user, --mode hold, PERC_DUMP_DIR clouds): cube fits 47-51 x 51 mm from home; from 16 s (arm down) 52 x 92 mm,
  centre +23 mm in x (toward the ZED), 10 % pass the gate. Clouds: the cube cluster gains ~9 stray points at 70-100 mm
  above it (edge artifacts with the arm in the background). **fit_top took the face as z > p98 - 6 mm with no upper bound**:
  the strays (1.7 % < 2 %) did not move p98 but all joined the face; minAreaRect stretched to 92 mm. Fix: |z - p98| < 6 mm.
  Same clouds: near-hand fits 43.8 x 52.5 mm, centre (0.4692, -0.0978) = as from home, 100 % pass; far fits unchanged.
- Also seen: hand / arm parts at (0.45, 0.15) top 0.15 and fingertip blobs (0.32-0.34, -0.09) top 0.06-0.07, now only
  spawn-gated (no tracks).

### 2026-11-16 ~11:50 c3push_1146: the planner chased the robot's own hand (tracker gate added)
- Run (user, db98003 start-at-push-height): start OK (pusher 39.9 mm vs 37.8 target), cube pushed +3.5 cm in x, then
  ABORT "box left the region" at (0.264, -0.238). The ZED saw the real cube fine to the end ((0.497, -0.072), ~390 points).
- **Mechanism:** 411 of 792 ZED fits were robot parts leaking through the tracker's hand mask: fingertips at push height
  (~24 points, top 25 mm, next to the hand) and the hand housing (top 0.15 m). The tracker FK lacks the joint offsets
  (~7 mm at the hand) and the finger mask box has no margin; Isaac's exact kinematics hid this. When the cube track went
  stale in contact, PerceptionSource re-selected the nearest fresh track (< 15 cm) = the fingers; the "box" walked
  (0.55, 0.08) -> (0.33, -0.16) -> (0.31, -0.23).
- **Fix (object_tracker params, default off):** object_top [lo, hi], object_ext [min side, max side], joint_offsets (mask).
  On the recorded fits, top = table + H +- 15 mm and sides 30-75 mm keep 276 / 792, all on the cube path (sides 50-57 mm),
  0 robot parts. Runner lines sent to src-eb (owns push_c3plus_real.py). Not yet tested live / on the fake.
- User goal for the next push: +10 cm in y (--goal-rel 0.0,0.10,0).

### 2026-11-16 ~11:35 Isaac 5 cm cube batch PAUSED for a first real push (user); fake check with the cube-height fix
- Batch `~/ci_mpc_runs/isaac_c3plus/cube5` (R+boxS / R+cube5S / R+cube5camS / R+cube5camSN, seeds 0-2, parallel 3) +
  video (`cube5_video`, R+cube5camSNv) launched 11:34, killed by PID at 11:37 before any run finished (user: contact
  stability with the half-damped arm can only be tested on the robot; do one real push first). Restart with the same
  commands (domain bases 80 / 95); runs without summary.json rerun. Isaac start-up of 4 instances drove load avg to 55.
- Isaac mirrors the real push baseline (b7a2cdd): PUSH_FIXED_GAINS = push_gains_Dhalf.yaml sent per command, real integral
  settings, damping scales 0.5 / 0.325 / 0.25; joint friction compensation stays velocity (cancels the sim's friction).
- **Real-runner bug fixed before any push (39882a8):** the planner got the box TOP (table + H) as the object z instead of
  the centre (table + H / 2, as Isaac): 25 mm off for the cube.
- Fake push, 5 cm cube, with the fix + fixed gains: **2/2**, 23.3 / 63.0 s; truth 3.3 mm / 2.2 deg and 4.6 mm / 3.1 deg (the
  second 0.2 deg outside 0.05 rad in truth; the camera said 2.8 deg); lag max 21 mm; pusher at 25 mm.

### 2026-11-16 real FR3 low-level controller BASELINE (no oscillation holding or moving)
- **Controller** (cartesian_impedance_control fa0f8ed, `config/real_robot_controllers.yaml`, copy in
  `scripts/real/ring_variants/v10_best.yaml`): matteo f8d5fe2 torque law (J^T F + coriolis; no friction comp, no nullspace
  damping, no joint torque offset; integral 350/350/0/50/50/50) + **half damping**: translational_damping_scale 0.5,
  rotational_damping_scale 0.325, rz_damping_floor 0.25. Built-in K = 2500/2500/1000/130/130/45 (hard-coded).
- **Commanded gains** (sent in every command, override the controller's D): `mpc_real.yaml` damping and
  `controller_configs/push_gains_Dhalf.yaml` (push runner default) = [168.5, 107, 115.5, 3.2, 5.6, 3.4], K 2500/2500/2500/130/130/45.
- **Why:** our extras made holds ring at 5.9 mrad (now 0.03-0.10); critical D was 2-4x Franka's joint damping on j4/j6 and
  the elastic drives rang at 37 Hz while moving (now 0.19 vs 3.6 Nm hf tau_d at 0.06 m/s). Log entries below (2026-11-16).
- **Known:** ~5.3 N static z force error (the j2 gravity-model error the dropped joint_torque_offset cancelled): z hold
  error 5.5 mm at the controller's K_z 1000, 2.1 mm at the commanded 2500. Candidates: v8_m_offset or a z integral (v6).
  Not yet run with half D: free-space MPC (mpc_free_space_session.sh default mode) and an actual push (`--mode push`).

### 2026-11-16 ZED re-calibrated at HD720 (zedcal x3, masked plan); wrist cameras found swapped on the mount
- **UPDATE (same day): wrist hand-eye + joint offsets re-fitted offline** (kin_calib.py full mode on zedcal_1016/1026/1032,
  49 wrist images; no robot run). Held-out cam-vs-cam 0.3-1.1 mm (was 3.1-3.5 with the Nov-13 hand-eye), ZED-vs-wrist in-plane
  0.3-1.3 mm. Joint offsets j2-j6 now [14.8, 9.2, -1.9, 19.0, 1.9] mrad (Nov 13: [14.1, 9.1, 3.4, 17.4, -3.9]). Saved to
  wrist_gemini_handeye.yaml. ZED pose recomputed with it: zedcal_1032/zed_static_camera.yaml = t (1.1026, 0.4505, 0.4816) m,
  0.31 px, hold-out in-plane 0.32 / 1.39 / 0.76 mm (old one kept as zed_static_camera.pre_refit.yaml). All 3 cameras
  now at ~1 mm. ZED NEURAL depth reads 2.1 % short (src-3f); zed_publisher scales it (7581835). The fits here use image corners only.
- Pre-refit ZED pose (superseded): `~/ci_mpc_runs/real/mpc_free/zedcal_1032/zed_static_camera.pre_refit.yaml` (placements zedcal_1016 /
  1026 / 1032, HD720): t (1.1092, 0.4433, 0.4900) m, reprojection 0.51 px, hold-out in-plane bias 1.05 / 2.02 / 3.25 mm.
  Every solve today (P1-P3, P2-P3, P2-P4) puts the ZED within ~2 mm of this. The ZED had moved ~7 deg in pitch since
  boardcal_1721 (src-3f: live image 123 px / 36 px off), so the 1721 pose is stale.
- **Wrist Geminis were physically swapped** (serial ...0003Y now on the -y face, ...00M6 on +y; or the bracket rotated
  180 deg on the flange, indistinguishable here). zedcal_1000 as saved: 170-376 mm board scatter, ZED 1.7 m off; with
  the T_ee_cam exchanged: 0.8-1.7 mm. Fixed in wrist_gemini_handeye.yaml (c49e085). Cam-vs-cam now 4.3-4.9 mm (Nov 13:
  0.7-1.1), so the hand-eye itself is a few mm off (cameras likely re-mounted): this, not the placement count, limits
  the ZED hold-out to 1-3 mm. A boardcal would restore <= 1 mm (needed for reconstruction, not for pushing).
- What failed on the way: (1) USB: after the 09:29 reboot both Geminis came up on USB2-only ports 1-6/1-7 behind
  USB2-only hub halves; re-plugging at 09:40 brought them back on 2-3/2-4 (USB3). camera_2's camera-end plug drops on
  wrist moves: strain-relieve it. (2) Reflex communication_constraints_violation: another session's fake-robot test at
  ~2700 % CPU (load 20); robot runs need an idle machine. (3) FCI off after the power cycle. (4) Auto board search
  from home failed (the swap). (5) Finger tips over the board corner: 3/36 detections at yaw 128 deg ->
  `ci_mpc_perception/config/wrist_finger_masks.npz` (= the Nov-13 camera_2 mask for both cameras;
  fits today's fingers) -> 8/8 per camera. (6) Board 22 cm off-centre (y 0.218): only 2 masked candidates for camera_1;
  keep |y| <= ~0.15 m.
- **Now built in (next time just `mpc_free_space_session.sh zedcal`, board moved between runs, ZEDCAL_WITH for the
  earlier dirs):** the zedcal preset locates the board with the ZED (newest zedcal pose) and uses the finger masks
  (`ci_mpc_perception/config/wrist_finger_masks.npz`) by default; `ZEDCAL_REFIT=1` also re-fits the wrist hand-eye + joint
  offsets (`kin_calib.py --init-handeye --save-calib`, gated at held-out cam-vs-cam <= 1.5 mm). Tested offline: the refit
  reproduces the committed calibration exactly; ZED locate on placement 4 frames -> xy:0.426,0.008,90.1.
- Cleanup (same day): deleted the superseded calibration run data (boardcal_* / boardguide_* of 11-13 and the failed
  zedcal_0945-1021 runs, 6.2 GB). Kept: zedcal_1000 (swap evidence), 1016 / 1026 / 1032 (current calibration),
  handeye_1737 (default --handeye of arm_id_real.py push mode).
- Manual recipe (what was run today): locate the board with the ZED (`board_calib.py --board-from-zed <4 HD720 frames> --zed-pose <pose>`),
  then `PLAN_MASKS=... ZEDCAL_WITH="<earlier dirs>" mpc_free_space_session.sh zedcal --plan xy:x,y,yaw,8`.
- Side note: /etc/security/limits.d/99-realtime.conf has `priority 99` = nice 19 for the whole login session
  (since Sep 9); probably meant rtprio only. Not the cause of today's reflex.

### 2026-11-16 real-robot runner for camera-fed C3+ box pushing (push_c3plus_real.py), not yet on the robot
- **New:** `scripts/real/push_c3plus_real.py` (planner / PerceptionSource / interp / face_yaw imported unchanged from the
  Isaac runner; wall clock; box pose from the ZED tracker only, also for at-goal), `scripts/real/fake_push_robot.py` (fake
  FR3 with the true joint offsets + quasi-static box + ZED depth ray-cast), `mpc_free_space_session.sh c3push` (home,
  gripper closed, zed_publisher, runner; modes perceive / hold / push), `scripts/real/controller_configs/
  real_robot_controllers_push.yaml` (real config + posture spring 20, critical nullspace damping as Isaac P20, UNTESTED on
  the arm), `ci_mpc_perception/config/push_cams_real.yaml` (ZED at its real base pose), `objects.make_object("box:LxWxH")`.
- **ZED publisher QoS bug:** zed_publisher.py published depth best-effort; object_tracker subscribes RELIABLE, an
  incompatible pair (the tracker would have received nothing). Now RELIABLE depth 2: 13.4 Hz delivered at 1280x720 (age
  138 ms med), 11.8 Hz at `--decimate 2` 640x360 (age 50 ms, default; tracker stride 1 = 640x360 points vs the sim's 480x270).
- **The ZED has moved since its 11-13 calibration.** Live image vs boardcal_1721/1738 HD720 frames: 123 px vertical / 36 px
  horizontal shift (~7 deg pitch, 2 deg yaw); with the 1721 pose the table comes out tilted ~7 deg, 9-16 cm high. The
  runner now refuses to start unless the ZED sees a flat table (tilt < 1 deg) at z 0.01 +- 0.02 in the push region.
  src-9b is running zedcal x3-4 (HD720, all placements) on 2026-11-16; the result replaces the pose in push_cams_real.yaml.
- **Joint offsets matter for pushing:** nominal vs corrected (src-5d offsets) pusher position differ by ~7 mm at home
  ([-1.7, -6.7, 3.1] mm). The planner uses FK(q + offsets) (the ZED calibration frame); commands are mapped back to the
  controller's nominal model. Fake test: the true pusher reached the commanded start within 0.1 mm.
- Safety: set-points clipped (region +- 10 cm, reach 0.25-0.80 m, pusher centre >= table + 12 mm) and rate-limited to 0.2 m/s;
  abort (lift 5 cm, hold) on robot mode != Move / state frozen 0.3 s, pusher > 40 mm behind the set-point for 0.25 s
  (instant trips would false-alarm: Isaac cam3mm had > 40 mm in 0.9 % of samples, replan jumps), |O_F_ext_hat_K| > 25 N for
  0.1 s, box track > 6 s old (hold after 1 s) or out of the region, Ctrl-C. repos_speed 0.10 (sim 0.18); z_push = box H/2
  clipped to [14.8, 31] mm.
- Fake tests (domain 78): perceive OK (table 10.3 vs 10.0 mm, box 0.8 mm / 0.0 deg off, size 101x100 for 100x100); hold
  OK; push NOT yet passed: 1st run aborted at once (new PerceptionSource had no messages yet -> track age inf; fixed by
  reusing the probe), 2nd / 3rd aborted on the lag check during the first C3 approach (the fake's IK lagged 30-40 mm; it was
  running at ~2700 % CPU from threaded BLAS). That load caused **communication_constraints_violation reflexes on src-9b's
  real zedcal run (09:46)**; tests stopped. Fix: OMP/OPENBLAS/MKL = 1 set at the top of both scripts (inherited by the solver
  process), and the lag abort now needs 0.25 s persistence. Rerun the fake push test only when no robot session runs.
- **10:40, after src-9b's zedcal (zedcal_1032, HD720, 3 placements, hold-out 1.05 / 2.02 / 3.25 mm):** pose in
  push_cams_real.yaml. Live table check with it: flat to ~1 deg but at +20..26 mm instead of +10. **Cause: ZED NEURAL depth
  reads 2.1 % short.** Checkerboard still on the table: PnP on the left image (88 corners, 0.80-1.09 m) vs NEURAL depth on
  the same pixels: ratio 0.9789 (near 0.980, far 0.978 = a scale, not an offset), -20 mm median. Board surface from image
  geometry + zedcal pose: z +16.5 mm, 2.4 mm slope (pose consistent; table ~+11 under a ~5 mm board). Uncorrected, the
  box would be ~18 mm too close to the ZED horizontally (5 mm goal tolerance). zed_publisher.py --depth-scale 1.0215
  (default): table then +9.6..11.8 mm across the region, +16 mm on the board. One measurement (one temperature, one day);
  re-check with a box at a known pose.
- **Fake push test with capped threads (taskset: fake 2 cores, runner + tracker + solver 4): 2/2 goals.** Goal 0 32.1 s,
  goal 1 26.5 s; truth (time-aligned) 2.7 mm / 0.5 deg and 4.6 mm / 2.4 deg; camera vs truth 0.9 mm median, max 9.5 mm.
  Set-point lag med 0.5 / p99 16 / max 23 mm (no abort); track never lost. CPU ~2.7 cores total (was ~27), solver 95 %,
  fake 89 %, runner 57 %, tracker 31 %. The fake has no arm occlusion and quasi-static physics: this validates plumbing,
  frames, offset mapping and safety logic, not pushing performance.
- **10:55 src-9b re-fit** wrist hand-eye + joint offsets on today's 3 placements (83e5449) and recomputed the ZED pose (t
  1.1026, 0.4505, 0.4816; 0.31 px; hold-out 0.3 / 1.4 / 0.8 mm) -> push_cams_real.yaml. Re-check: depth ratio 0.9783
  (was 0.9789: pose-independent, scale kept 1.0215); board surface (image geometry) +9.7 mm; table (scaled depth)
  +2.6..5.9 mm off the board, ~0.4 deg tilt -> runner --table-z-expect 0.004 (+-0.02). The runner reads the new joint
  offsets from wrist_gemini_handeye.yaml at start.
- Runner checks the robot's ACTIVE Desk EE profile (FrankaRobotState f_t_ee + inertia_ee mass vs --ee-profile; 564960e).
  User: v2 (fr3_hand_2x_gemini_bracket_v2) is active. **Real object: 5 x 5 x 5 cm printed PLA cube** (half the sim box;
  mass not weighed yet, planner default 0.05 kg); z_push = H/2 = 25 mm, yaw symmetry pi/2.
- **Fake push with the 5 cm cube: 1/3** (10 cm box: 2/2 on the same fake). Goal 0 reached 36.7 s (4.8 mm); goals 1 / 2
  TIMEOUT at 17 / 8 mm after 90 s: the cube got within 10-25 mm in ~25 s, then ~70 % of cycles were repositioning with
  mm-scale gains (near-goal convergence). Tracking fine (size 51 x 50 mm, camera vs truth 0.97 mm med). The fake's
  physics (frictionless pusher, quasi-static limit surface) cannot judge convergence: needs an Isaac 5 cm cube run (GT +
  camera-fed) before tuning anything; all planner tuning so far was on the 10 cm box. argparse: a negative first
  --goal-rel value needs --goal-rel=-0.06,...
- First c3push robot runs (user, 10:51 perceive / 10:52 hold) stopped before any push motion: zed_publisher.py failed with
  `ImportError: librcl_action.so`. Cause: `sg zed` is setgid, so the loader drops LD_LIBRARY_PATH; ROS must be sourced
  inside the sg shell (PYTHONPATH unset first, the numpy-1 shim breaks the ZED SDK). Fixed in the session script; the exact
  launch block re-tested in the session environment without the robot: 11.9 Hz, 51 ms, clean pidfile stop.
- **Where to resume:** (1) robot: c3push --object box:0.05x0.05x0.05 --mode perceive (table should read ~+0.004 flat; box size vs --object), --mode hold (first run of the posture-spring
  config on the arm), then single short --goal-rel pushes; (3) box-at-known-pose check of the ZED depth scale.

### 2026-11-14 real ZED 2i depth noise (HD720, static scene: table + robot, 60 frames; scripts/zed_depth_noise.py)
| depth mode | range m | temporal std Z mm | sigma_d temporal px | spatial plane residual (single frame) |
|---|---|---|---|---|
| NEURAL | 0.8-1.0 / 1.0-1.3 / 1.3-1.8 | 0.43 / 0.86 / 3.9 | 0.064 / 0.076 / 0.18 | 0.45 mm at 1.13 m = 0.040 px |
| ULTRA | 0.8-1.0 / 1.0-1.3 / 1.3-1.8 | 3.4 / 4.8 / 7.5 | 0.48 / 0.40 / 0.45 | 1.28 mm at 1.21 m = 0.103 px |
- fx 959.8 px, baseline 120.1 mm, valid pixels 0.72 (NEURAL) / 0.67 (ULTRA).
- The sim assumes 0.15 px at 1280 px width, i.e. sigma_z = 1.3 mm at 1 m. NEURAL measures ~0.07 px at the box range
  (0.88 m from the real pose), i.e. ~0.6 mm at 1 m, so the sim's white noise is ~2x pessimistic for NEURAL (ULTRA is ~3x
  worse than the sim). Kept the assumed value as a margin.
- What the sim does NOT model: NEURAL depth is spatially smoothed (spatial residual 0.04 px < temporal 0.07), and real
  errors at box edges (flying pixels, edge fattening) and on the box material are likely the larger term. Next: a box on
  the real table, measure the top-face fit error directly against a known pose.

### 2026-11-13 late: geometry switched to the 3 mm bracket plate + calibrated wrist cameras; re-baseline
- Sim now: hand_spacer 0.003 (fr3_spacer3.urdf, isaac_sim_controllers_spacer3{,_posture20}.yaml as the D+ default P20 / ENV),
  wrist colour cameras at src-5d's calibrated hand-frame poses (image x-axis = the CAD guess made perpendicular to the
  calibrated view), ZED at the real pose (preliminary HD2K fit). Commit 99ffd40. Results before this use spacer8.
- Re-baseline (combo_box goals, seeds 0-2, symmetric goal), batch `cam3mm`:
  | config | goals | time med / mean s | track pos med / p90 mm | frames > 30 mm | failures |
  |---|---|---|---|---|---|
  | D+boxS (GT) | 30/30 | 20.4 / 20.9 | - | - | - |
  | D+camZrSH (ZED only + hand-over) | 29/30 | 31.8 / 30.9 | 5.5 / 28 | 9.3 % | s0 g2 27 mm |
  On spacer8: GT 29/30, camera 27/30. Camera-fed is within one goal of GT but ~10 s slower per goal (track noise in
  contact; cf. 3a: 2 mm noise +5 s).
- Yaw-rate limit (D+camZrSHY, PERC_YAW_RATE 1.5 rad/s, on top of D+camZrSH): 28/30, time med 34.6 s (vs 29/30,
  31.8 s); yaw err (mod 90) p90 16.3 -> 14.6 deg; the limit was active 513 times. No gain: neutral to slightly worse, so
  it is not adopted. The lag it adds while the box really rotates costs about what it removes from transients.
- Smoother tracker (D+camZrSHQ, q_acc 0.1 m/s^2 / 1 rad/s^2 instead of 0.3 / 3): 28/30, time med 27.0 s (vs 29/30,
  31.8 s); track p90 26 mm, yaw p90 18.4 deg; both misses were near-misses (15-16 mm). Faster but one goal fewer. At 3
  seeds x 10 goals, one goal and ~4 s are within the run-to-run spread (GT s0 went 9/10 -> 10/10 between geometries), so
  neither the yaw limit nor q_acc is resolved. Kept defaults. Resolving a 1-goal difference needs >= 10 seeds.
- **Where to resume:** (1) ZED HD720 calibration from src-5d (the tracker must use a pose at its own resolution), real
  ZED depth noise (replaces the assumed 0.15 px disparity std); (2) the 10 s slowdown: track smoothing in contact
  (yaw-rate limit tried: no gain; next KF q_acc / measurement R, or planner robustness to 2-5 mm noise); (3) wrist cameras: fused they hurt (18-30 mm in contact); use
  them only when the ZED is occluded, or drop; (4) real-FR3 transfer of the ZED-only pipeline.

### 2026-11-13 3a obs batch final (combo_box goals, seeds 0-4, absolute goal yaw, noise on the TRUE continuous yaw)
| config | goals | per seed | mean time s |
|---|---|---|---|
| D+box (GT) | 50/50 | 10 10 10 10 10 | 27.5 |
| D+obsL (100 ms, 15 Hz) | 50/50 | 10 10 10 10 10 | 28.3 |
| D+obsV (fd velocity) | 49/50 | 10 9 10 10 10 | 29.5 |
| D+obsN2 (2 mm / 2 deg) | 50/50 | 10 10 10 10 10 | 32.9 |
| D+obsCAM (N2 + L) | 50/50 | 10 10 10 10 10 | 32.8 |
| D+obsN5 (5 mm / 5 deg) | 42/50 | 10 7 9 7 9 (s0 s1 s3 s4 s2) | 38.3 |
- Latency, rate, fd velocity and 2 mm / 2 deg noise cost no goals (+5 s at 2 mm). At 5 mm / 5 deg the planner loses
  ~17 % of goals and needs +11 s, so the earlier "tolerates even 5 mm / 5 deg" (one seed) is withdrawn. The tolerance
  edge lies between 2 and 5 mm of white noise. The camera pipeline is at 5-8 mm median in contact, with occlusion outliers.
- These rows never test the square box's 90 deg ambiguity (see D+camZr: 1/10 with the absolute goal yaw).

### 2026-11-13 evening: smoke 4 (all cameras) 1/2 -> ZED-only tracker 2/2
- Robot session over (src-5d, ~17:50); 3a obs batch restarted (parallel 2; D+obsV s1 9/10, the first < 10/10).
- smoke4 (all 3 cameras, 8 mm spacer, assumed ZED pose): 1/2. Goal 0 15.5 s, 5.0 mm; goal 1 TIMEOUT 15 mm. Live pos
  med/p90 12.4/161 mm. Mechanism: in goal 1 (t 30-63 s) the ZED had a fit within 3 cm of the true box in most frames.
  The wrist pair, in contact, returned box-sized "full" fits 5-10 cm off. Those dragged the track and spawned 4-8 extra
  tracks, and the planner's selection hopped between them.
- Offline (perception_replay --track, now emulating the planner's sticky selection and arrival order): ZED veto/reseat
  of wrist fits p90 37.6 -> 34.1 mm; spawn from the ZED only p90 ~30 mm (new tracks 51 -> 19). Late ZED measurements
  (ZED arrives ~370 ms late) are NOT the cause (4 dropped). The replay can't reproduce the live 161 mm (every-3rd-frame
  dumps, open loop), so these are not validated live.
- **smoke5, tracker on the ZED only (PERC_CAMERAS=zed): 2/2.** Goal 0 14.4 s, 4.2 mm; goal 1 42.4 s, 4.2 mm (GT control 18.3 /
  29.4 s). Live pos med/p90 5.4/46 mm, yaw p90 8.9 deg (smoke4: 12.4/161, 39 deg). The wrist cameras currently hurt.
- Real ZED pose (push_cams_sim_zedreal.yaml: src-5d boardcal_1721 pose, z + 0.19 to the sim table; 17 deg below horizontal):
  - all cameras 0/2 (track pos med/p90 60/212 mm). Per-camera nearest-fit error: ZED 5.5/36 mm, wrist 18-30/64 mm.
  - ZED only 1/2 (goal 0 21.7 s, 4.5 mm). Track pos 5.0/38.5 mm, yaw p90 15.5 deg. Goal 1 lost to yaw: a 33 deg transient
    (t 48 s, arm occluding) moved the planner's mod-90 unwrap one quadrant, and from then on it saw the box 90 deg off
    (true -1.40 vs +0.17 rad). The goal yaw is absolute, so the planner chased a wrong rotation and stalled.
    Candidate fix (not yet tried): a yaw-rate limit in the unwrap, so a transient can't change the quadrant.
- **D+camZr s0 (ZED only, real pose, combo_box goals, absolute goal yaw): 1/10** (GT D+box 10/10 on s0-s2). Position
  med 5-9 mm per goal, but in 8/10 goals the planner's yaw slipped a quadrant (|err| > 45 deg, 4-15 s into the goal).
  combo goals rotate up to ~145 deg. Rescored mod 90 only 2/10: the slip makes the planner chase an extra 90 deg rotation
  until the timeout. The 3a obs rows (noise on the true, continuous yaw) never had this failure mode.
  The quadrant of a square box is not observable from images, so the goal is now defined up to its 90 deg symmetry
  (cp.yaw_symmetry = pi/2: planner goal + success; the planner already supported it). New batch `cam`: D+camZrS vs
  D+boxS (GT, same symmetric goal), seeds 0-2, parallel 1, --domain-base 70. D+camZr s1 was killed (abs goal: known).
- **Result (combo_box goals, seeds 0-2, symmetric goal): ZED-only camera-fed planner 27/30 vs GT 29/30.** Time med 30.6 vs
  21.3 s. GT D+box with the absolute goal: 50/50 (s0-s4), 29.4 s mean on s0. Camera failures: s0 g0 40 mm / 0.63 rad,
  s2 g5 22 mm / 0.05 rad, s2 g7 67 mm / 0.49 rad. Perception in these goals: pos med 5-8 mm, but 9-11 % of frames > 30 mm
  (max 63-135 mm) from ~4 s in, i.e. once contact starts and the arm occludes the box from the ZED. Yaw mod 90 med < 1 deg.
  Next lever: occlusion in contact (the yaw-rate limit PERC_YAW_RATE; holding the estimate while occluded instead of
  following partial fits).
- **Track hand-over (D+camZrSH) vs none (D+camZrS), seeds 0-2, symmetric goal:**
  | config | goals | time med / mean s | track pos med / p90 mm | frames > 30 mm | failures (seed, goal, mm) |
  |---|---|---|---|---|---|
  | D+boxS (GT) | 29/30 | 21.3 / 21.7 | - | - | (0,2,8) |
  | D+camZrS | 27/30 | 30.6 / 31.8 | 5.5 / 33 | 11.0 % | (0,0,40) (2,5,22) (2,7,67) |
  | D+camZrSH | 27/30 | 31.0 / 31.9 | 5.6 / 26 | 8.5 % | (0,0,91) (1,0,53) (2,9,54) |
  - The hand-over fixes part of the tracking (outlier frames 11 -> 8.5 %, p90 33 -> 26 mm; 21 hand-overs in s0) but not
    the goals: same 27/30 and the same ~10 s slower than GT. In s0 goal 0 with the hand-over, tracking was good (p90 6 mm)
    and the goal still failed, so part of the remaining gap is the planner under small tracking errors (cf. 3a: 2 mm noise
    +5 s, 5 mm 42/50). The ZED re-seat alone (D+camZrSA) never fired (archived). Hand-over kept (opt-in via PERC_ANCHOR).
- Infra: 4 runs failed "Error loading controller" on the first joint_state_broadcaster load, each on a ROS domain with
  a stale ros2 CLI daemon from an earlier run (about 20 such daemons were alive). Fix: push_c3plus stops this domain's
  daemon before bring-up and retries the load 3x (e0deee2, ef9ca77); after it the next 6 runs started fine.

### 2026-11-13 hand spacer 3 mm, not 8 mm (pending switch)
- User via src-5d: the bracket plate between flange and hand is 3 mm. The 8 mm came from misreading the STEP, where the
  ±8 mm is a sleeve around the flange. The sim (hand_spacer 0.008, fr3_spacer8.urdf) puts the hand/TCP 5 mm too far out.
- Ready, not yet the default: ~/ci_mpc_assets/fr3_spacer3.urdf, controller_configs/isaac_sim_controllers_spacer3{,_posture20}.yaml
  (make_spacer_urdf.py now names its outputs by spacer mm).
- Plan: finish the 3a obs batch on 8 mm (one geometry per ablation), then change wrist_mount_2x_gemini_sim.yaml +
  push_cams_sim.yaml hand_spacer 0.003, the batch CONFIG_ENV / ENV configs, and the URDF defaults in object_tracker.py,
  push_c3plus.py and perception_replay.py together. Then rerun GT D+box on 3 mm as the baseline for D+cam. Open question
  to src-5d: do the camera positions in the hand frame change? Answer: no. Mount frame origin = the plate's hand-side face,
  so only the flange->hand distance changes, which the spacer3 URDF covers. Preliminary calibrated colour optical centres
  (src-5d): cam1 [-85.9, 66.9, 20.1] mm, cam2 [82.0, -69.5, 19.4] mm. That is 8-13 mm from CAD (the colour sensor is off the
  body centre); view dirs within 1.5 deg of CAD. Final values come at the end of the robot session; merge then.

- **2026-11-13 ~17:50 (src-5d): robot session ENDED (src-f0 told).** Wrist Geminis calibrated and SAVED:
  `ci_mpc_perception/config/wrist_gemini_handeye.yaml` = hand-eye (flange frame) + FR3 joint offsets (REQUIRED in FK);
  held-out 0.4-1.5 mm, camera_1 vs camera_2 0.7-1.1 mm. ZED was bumped: best pose after it =
  `~/ci_mpc_runs/real/mpc_free/boardcal_1721/zed_static_camera_kin.yaml` (HD2K, ~2 mm hold-out). Next: `zedcal` x3-4
  at HD720 (ZED untouched, ZEDCAL_WITH), then refit offsets + hand-eye on all placements; user to activate Desk profile
  v2 (3 mm plate). Hold ringing 3.3-4 Hz parked (1/3 of views skipped). Log entry "2026-11-13 afternoon (src-5d)".
- **2026-11-13 afternoon: camera-fed C3+ (3b-1) smoke tests: 0/2, 0/2, 1/2; GT control on the same 2 goals 2/2
  (18.3 / 29.4 s). The planner is not the problem; the tracker's systematic errors in contact are.** PAUSED 14:25 for
  the src-5d boardcal robot session (obs batch + smoke 4 killed by PID, `obs/max_parallel` 0; resume: set it to 2 and
  restart `c3plus_batch.py --out ~/ci_mpc_runs/isaac_c3plus/obs --configs D+box D+obsL D+obsV D+obsN2 D+obsCAM
  D+obsN5 --parallel 2`, skips done runs; then rerun `~/ci_mpc_runs/isaac_c3plus/cam_smoke4/run.sh`).
  - **3a so far (seed 0 all configs + D+box s1, D+obsL s1 killed): every run 10/10**, incl. N5 (5 mm / 5 deg noise) and
    CAM (2 mm, 100 ms, 15 Hz, fd velocity): the planner tolerates random error well; what breaks it is systematic.
  - Smoke 1 (0/2): wrist cameras -40 mm biased (fingers hide the FAR side; old anchoring kept the wrong edge), planner
    saw a stale pose 40 s (5 cm reselect). Smoke 2 (0/2): box never moved; yaw 90 deg off 49 % (a cut top face gives a
    rotated min-area rect; the square box's quadrant is unobservable) -> pusher stuck on top of the box. Smoke 3 (1/2,
    goal 1 2.8 mm): goal 0 lost to a yaw-gate lock-out (457 gated, 54 deg off) and the box track latching onto the
    forearm 30 cm away. Fixes, each committed: edge-support anchoring, footprint association, oversize / sliver
    rejection, yaw gate + reseat, 3 s track survival with a box-sized widened gate, duplicate merge, arm-link capsule
    mask, yaw unwrap mod object symmetry in `PerceptionSource` (from the known reset yaw), wrist full-view-only option,
    one BLAS thread per perception node (tracker ran at 1133 % CPU, load 99: earlier smokes ran on an overloaded box).
  - Offline replay (`scripts/perception_replay.py RUN --track`, needs ROS python for pinocchio): smoke 2 1.1 / 6.5 mm,
    yaw (mod 90) p90 0.9 deg; smoke 3 (box actually pushed) 4.2 / 22.5 mm, yaw > 10 deg 17 % - but the dumps are ~2 Hz per
    camera, too coarse for a moving box; smoke 4 dumps at 10 Hz (`PERC_DUMP_EVERY=3`).
  - ZED 2i S/N 36829049 has the 4 mm lens (fx 959.8 @ HD720, baseline 120.1 mm); sim updated, mount pose assumed. The
    board calibration of the ZED pose in base (+ both wrist Gemini hand-eye) is src-5d's (handed over); it will hand back
    a `T_base_optical` for `static_cameras: zed`, which sim + tracker already read.
  - GPU rule: 2 batch runs + 1 camera smoke (3 cameras rendering) is the max next to the foreign 12.6 GB job; a 4th
    instance OOMed (smoke 4 first try).

- **2026-11-13: scope = box pushing on the table only (user); camera-fed planner = perception stage 3b-1 (code done,
  Isaac smoke test pending).** Clutter / router / multi-object / T-L shape work parked (queued Tc/Lc/boxc + clutterRxy
  dropped; the 11-09 queue had died at 21:15 mid-clutter batch, cause not checked).
  - **Cameras:** wrist pair (2× Gemini 305) + a **static ZED** seeing table + robot (user, 2026-11-13; model / mount
    open, assumed ZED 2i 2.1 mm at eye (1.2, 0.45, 0.9) → (0.55, 0, 0.2): whole table in view, but a 10 cm box is only
    ~34 px wide at 1.1 m and depth std ~2.8 mm/px; a 4 mm lens would double the pixels). Config
    `ci_mpc_perception/config/push_cams_sim.yaml` (wrist mount + `static_cameras`); Isaac renders static cameras
    (`wrist_camera.add_static_cameras`), topics `zed/color/*`, `sim/zed/depth`.
  - **Pipeline:** `depth_noise` per camera (param `camera`; static cameras use their own noise block) →
    `object_tracker` (new; core `tracking.py`): back-project (wrist cameras via FK at the image stamp, joint_stamp
    arrival), table window + hand/finger/bracket mask, xy-grid clusters, top-face minAreaRect, size-prior anchoring for a
    partly occluded top face (side away from the fingertips), CV Kalman filter (x, y, yaw, v) per track with a 0.25 s
    replay window for late / out-of-order cameras → `/perception/tracks` (Odometry). `push_c3plus.py --obs-source
    perception` (PerceptionSource: track nearest the known reset pose, then by id; height from the planner model; GT
    only for scoring; traj.npz `obs_obj/obs_yaw/obs_v` = what the planner saw, also for 3a). Batch config `D+cam`.
  - Offline unit test (`ci_mpc_perception/test/test_tracking.py`, synthetic clouds) ALL OK: full view 0.4 mm; 3 cm of
    the top hidden: naive 15.4 mm → anchored 0.7 mm; 2 cameras at 60 / 90 ms latency out of order: 0.8 mm, vx 5 mm/s.
  - **Running:** 3a obs batch (`~/ci_mpc_runs/isaac_c3plus/obs`, D+box vs D+obs{L,V,N2,CAM,N5}, 5 seeds), max_parallel
    lowered 3 → 2 to free a GPU slot (foreign 12.6 GB job) for the 3b smoke test.
  - Next: smoke (1 seed, few goals) → per-camera error vs GT from `perception_meas.jsonl` → set meas_std → D+cam batch
    vs D+box (GT 0.94–0.97) and the 3a rows.

- **2026-11-09 evening: T/L stall = 3-point ground support model; router too slow in Isaac.**
  - **Shapes batch complete (`~/ci_mpc_runs/isaac_c3plus/shapes`, defaults, combo goals, 5 seeds × 10):** box 0.94,
    rect 0.92, **T 0.22, L 0.56**. T/L failures are stalls (T 37/39, L 19/22): yaw done, position 7–17 mm short
    (median 12 mm), object moving < 2 mm in the last 15 s while C3 mode still runs ~45 % of the time (same share as
    successes).
  - **Mechanism (LCS plant, `mujoco_push/diag/obstacle_lcs_test.py --object T`, two combo goals that failed in
    Isaac):** 3-point plant = planner model → reached (1.7 / 4.8 mm, 15–22 s). Plant with distributed support
    (`--plant-ground all`: corners + edge midpoints + centres, ~ Isaac's patch), planner still on the best 3-point
    triangle → **stalls at 10.2 / 14.1 mm, as in Isaac**. Planner on the 8 part corners (`pp.ground_support=corners`)
    → reached (4.8 / 5.0 mm, 15–21 s). The triangle puts all ground friction at the extremities, so the model's
    turn/slide split per push is wrong for a T/L near the goal. Cost: step time T 408 → 748 ms wall (loaded machine).
    Isaac check queued: D+Tc / D+Lc / D+boxc (commit 01fa88f).
  - **Clutter seed 0 (partial):** D+far 6/8, D+clutter (blind) 5/8, **D+clutterR 1/8**. Blind shoves items
    (mug 92 cm once, 5 other goals moved an item 14–32 cm); R keeps them still (7/8 goals < 1.5 cm) but routes are ~2×
    the straight length (0.5 vs 0.27 m) with 7–11 waypoints, each a full pose goal at a 45° grid yaw → stop-and-turn,
    60 s timeout. Fix: `--route-mode xy` (waypoints steer position only, final yaw throughout, advance within 4 cm);
    LCS plant, 3 seed-0 goals: xy 2/3 vs pose 1/3 (commit 13b496a). Isaac D+clutterRxy queued after the clutter batch
    (`scripts/queue_push_rxy.sh`: Rxy → shapes Tc/Lc/boxc → obs).
- **2026-11-09 afternoon: CI-MPC benchmark = contact-rich rearrangement, not assembly (user decision; CLAUDE.md
  "What CI-MPC is benchmarked on", commit 06f5ee4).** Assembly tasks avoid contact and go to other methods; CI-MPC
  should *use* contact (tool clutter on a table, push-to-grasp), target "rearrange anything" on the real FR3. H1–H4 now
  gate only the assembly stack and shared controller defaults.
  - **Posture spring cross-task result (informational, `~/ci_mpc_runs/cross_posture`):** H1 plain 8/8 vs posture 7/7
    (median contact 12.6 vs 9.1 s); H2 1/2 vs 2/4; H3 6/11 vs 5/12, paired on 11 parts 6 vs 5 with 3 flips (00016,
    00028 lost: xy error 7.0 / 5.4 mm after 133–152 s contact and half the engaged wrist force, 12–13 N vs 17–26 N;
    00700 gained) — within H3's noise (7/36 flips with identical code). Not significant either way; the many
    OOM-crashed H1/H2 runs were not re-run (assembly no longer the CI-MPC benchmark). The spring stays opt-in
    (push configs only); the assembly config keeps it off. Open hypothesis for the two H3 losses: the spring absorbs
    part of the search force — check commanded vs measured force if the spring is ever wanted in the assembly stack.
  - **Clutter scenes (code, Isaac smoke running):** `PUSH_CLUTTER='kind:x,y,yaw_deg[:mass];...'` (push_scene
    `add_objects(clutter=)`, `--push-clutter`): free rigid bodies from `objects.make_object` (new kinds `mug`
    cylinder 3.5 x 9 cm, `tool` handle + shaft), 100 g, table material, reported in object.json `clutter`, put back on
    every reset. The planner still models only the pushed box. `scripts/isaac/clutter_tasks.py`: per seed 8 box goals
    25–32 cm away (combo goals 18–27 cm leave no room for an item between start and goal) + 3 items (mug, tool, rect)
    on straight start→goal paths, clear of the start pose, every goal footprint (exact oriented-rect / disc
    footprints; circumscribed circles never fit rect / tool), each other, the table edge; seeds 0–4: 8/8 goals have an
    item on the straight path. `push_c3plus.py` logs per-goal clutter displacement (summary results[].clutter, traj
    `clutter`); `c3plus_analyze.py` adds a disturbance table. Batch configs `D+far` (same goals, no clutter) vs
    `D+clutter`: the difference is the cost of unmodeled clutter. Queue `scripts/queue_push_after_cross.sh`
    (log `~/ci_mpc_runs/push_queue.log`): clutter smoke (seed 0) → shapes → far + clutter (5 seeds each) → obs 3a.
  - **Clutter smoke (seed 0, `~/ci_mpc_runs/isaac_c3plus/clutter_smoke_mug9`): 2/8 goals; scene, logging and
    reset work** (items back at the layout within 0.1 mm before each goal; one 4.5 mm). The 9 cm mug started moving
    0.5–0.9 s into 6 of 8 goals with the box 72–80 mm and the fingertip pusher 86–93 mm away (fingertips at z 27–34
    mm): the hand / camera bracket (~7 cm above the table) hit it, not the fingers. Arm-object collisions are outside
    the push planner's model, so the first clutter version uses low items: mug now 6 cm tall (layouts unchanged).
    Goal 6: the box itself shoved the rect 353 mm and still reached the goal. Goal 5 failed (110 mm) with no clutter
    motion: part of the failures are the farther goals themselves, so D+far is the baseline to compare against.
    Tall clutter vs the hand is a separate item (arm collision checking).
  - **Clutter-aware LCS (code, opt-in, offline only):** `lcs.obstacle_discs` covers an item with discs (cylinder = 1;
    box part = a row along its long side, radius = short half extent >= 12 mm, spacing <= radius: mug 1, rect 3, tool
    15); `LCSFactory.obstacles` adds the `PlannerParams.n_obstacle` (2) nearest as static object-obstacle pairs (normal
    horizontal, mu 0.46); `SamplingC3.set_obstacles` (every replan) also rejects pusher samples inside an item. Empty
    list = old model (test_lcs_c3 ALL OK). Closed-loop check on the LCS as plant
    (`mujoco_push/diag/obstacle_lcs_test.py`, box 0.5 → 0.75, rect across the path at 0.63): **neither variant gets
    around.** Unaware shoves the box into the rect, then the box rotates off; aware pushes it flat against the rect
    and parks (yaw right, 21 cm short). Mechanism: the 0.5 s horizon (7 × 75 ms) can't see that a sideways push,
    which first raises the goal cost, leads around a 16 cm item. Local CI-MPC needs a global route (object-level
    waypoints around clutter) or a decision to shove the item. The LCS plant is not a reliable test here: once the
    pusher penetrates the box (repositioning lands inside after a rotation) nothing pushes it out. Isaac is the test.
  - **Object-level router (user: "go ahead with clutter-aware planner")**: `ci_mpc_planner/c3plus/router.py`: A* over
    the object's SE(2) pose (2 cm, 8 yaw bins), free = object footprint >= 2.5 cm from every item footprint (pusher
    room) inside the workspace / reach (r <= 0.76); first move, final segment and the direct check only need 5 mm (else
    goals 3 cm from an item have no free cell nearby: that bug made 22/40 clutter goals unroutable); line-of-sight
    shortcut, segments <= 10 cm. Clutter tasks: 40/40 goals routed (none has a free straight path), median 0.85 s,
    max 2.7 s. `push_c3plus.py --route` (worker: router waypoints as C3+ goals, advance within 3 cm / 0.35 rad,
    replan when an item moves > 2 cm / 0.2 rad or the object leaves the route; success always on the FINAL goal, same
    rule as `at_goal`) and `--clutter-aware` (obstacle contacts); clutter poses from object.json (ground truth).
    LCS closed loop through the worker (the Isaac code path), rect across the path: **route only: the box goes
    around without touching the rect (min gap 11 mm), then overshoots the goal at the end (x 0.81, 66 mm off);
    route + obstacle contacts: the box ends up pressed against the rect and stays at the first waypoint.** The LCS plant
    is unreliable here (see above), so Isaac decides: configs `D+clutterR` (route) and `D+clutterRA` (route +
    contacts) run with D+far / D+clutter in `~/ci_mpc_runs/isaac_c3plus/clutter` (5 seeds each, after the shapes
    batch; queue restarted as `push_queue2.log`).
  - **Push Anything multi-object LCS (user: use 2505.13350's sampling CI-MPC "with the added decisions" of
    2510.19974; both PDFs in docs/research).** 2505.13350 = the sampling + local C3 framework (EE samples scored by
    C3 cost + travel cost, contact-free / contact-rich switching with hysteresis, progress timeout, buffer, 15 cm /
    2 rad lookahead) that our port already follows; 2510.19974 adds C3+ (have) and the multi-object part (new here):
    every object in one LCS (nx 6 + 13 n), contacts pusher-NEAREST object + 3 ground per object + one per object pair
    (+ walls), and the sampler decides which object to touch (object uniform, face by area, reject samples near any
    object). Neither paper has an object-level router: clutter = more pushable objects. Implemented:
    `lcs.LCSFactory.extras` (13 per extra object appended after the 19-dim state; generic `build` bit-identical to the
    old one for 1 object: 4 shapes x 2 inertia settings, max diff 0; `object_pair` = planar footprint witness points
    with SAT penetration), `SamplingC3.set_extras` (extras' cost towards their current pose, `w_extra` x `q_extra`
    = velocity only by default, i.e. free to shove; `sample_objects` "uniform"), `c3plus` nx from the LCS. Two-object
    push transfers correctly (box carries the rect, contact opens when A stops). LCS closed loop
    (`mujoco_push/diag/multi_lcs_test.py`, box 0.45 → 0.65, rect free 100 g in between, 3 seeds): blind 1/3
    (52 / 23 / 4 mm), multi 0/3 (9.1 / 6.9 / 186 mm; one pushed out of reach), both shove the rect 19–33 cm; solve
    ~520 vs ~280 ms. Not separable on this plant; Isaac decides. `push_c3plus.py --multi K` (K nearest items each
    replan, true kind / mass; object.json clutter now carries origin velocities); worker solve ~1.2 s wall at K 2
    (load 37) → config `D+clutterM1` (K 1) added to the clutter batch (D+far / D+clutter / R / RA / M1, 5 seeds).
  - Next: if blind pushing shoves clutter a lot, put clutter in the LCS (static obstacles first, then free bodies);
    push-to-grasp scene (plate too wide for the 80 mm gripper → slide to overhang the y = ±0.4 table edge → grasp).

- **2026-11-09 Next steps after the posture spring (user: "lets start with the suggested next steps"; controller
  branch pushed by the user, `bd47fa4` on origin).**
  1. **Cross-task check of the posture spring (running):** `scripts/queue_cross_task_posture.sh
     ~/ci_mpc_runs/cross_posture` (log `~/ci_mpc_runs/cross_posture.log`): H1 (5 peg conditions × 3 offsets), H2
     (gear, 5), H3 (12 AutoMate) × arms plain (`isaac_pick_place.yaml`) / posture
     (`ci_mpc_sim_gripper/config/isaac_pick_place_posture20.yaml`, + `nullspace_posture_stiffness 20`); identical
     planner flags (= cross_c3 "plain"), wrist F/T logged. H4 is offline (no impedance controller). Not tuned on H.
  2. **Shape benchmark (running):** Isaac push now builds composite objects from the planner's `ObjectSpec`
     (`PUSH_OBJECT` / `--push-object`, `push_c3plus.py --object`; parts as colliders under one rigid body, uniform
     density; PhysX COM velocity converted to the origin velocity the planner state uses; `face_yaw` from the nearest
     part face). Box path unchanged. Smoke (T, 2 goals): runs; both goals stalled at 14–15 mm with yaw done.
     Batch `~/ci_mpc_runs/isaac_c3plus/shapes`: D+box (reference) / D+rect / D+T / D+L, defaults (rho 1.73,
     radius 0.78, posture K 20), combo goals, 5 seeds, 2 parallel on CPUs 0–15 (next to the cross-task queue).
  3. **Perception stage 3a (code done, batch queued after shapes):** `push_c3plus.py` `ObsModel` (`--obs-pos-std`,
     `--obs-yaw-std`, `--obs-latency`, `--obs-rate`, `--obs-vel gt|fd`, `--obs-tau`): the planner sees a delayed /
     noisy / rate-limited object state, success and goal errors stay on ground truth (`w_cycle x_gt`). Offline
     check: 100 ms / 15 Hz → 6 mm lag at 5 cm/s; 2 mm noise + fd velocity → velocity std 16 mm/s. Batch configs
     `D+obs{L,V,N2,CAM,N5}`. 3b (the 2-Gemini pipeline from `box_detector.py`) after 3a says what accuracy it needs.
  - **10:20 GPU OOM (my mistake):** the shape batch (2 instances) next to the cross-task queue (3) and a foreign
    IsaacLab job (12.6 GB) over-filled the 24 GB GPU at Isaac start-up peaks (kernel `NVRM ... Out of memory`; the
    "Remapped Rows Uncorrectable 4" in the crash dumps is old history, not the cause). Lost: 12 shape runs and
    H1 7 plain / 3 posture + H2 plain runs (no res.json). Shape batch stopped; `scripts/queue_posture_resume.sh`
    waits for the cross-task queue, re-runs the missing runs (same offsets / arms, SKIP_DONE), then runs the shape
    and obs batches one at a time (log `~/ci_mpc_runs/cross_posture_resume.log`). Rule: one Isaac job family at a
    time on this GPU while a foreign job holds 12.6 GB (steady 2.8 GB per instance is not the start-up peak).
  4. **C3+ core moved to `ci_mpc_planner.c3plus`** (objects, lcs, c3plus, controller); `mujoco_push/*.py` are
     `sys.modules` aliases (run.py / sweep / diag / Isaac node unchanged). test_lcs_c3.py ALL OK (venv
     `~/venvs/mjc3`), node worker solves box and T.

- **2026-11-06 Isaac validation of the MuJoCo combo winner: A+Q 0.56 (28/50) vs baseline 0.34 (17/50) at 5 mm /
  0.05 rad. A+Q still wins (≈2.3 SE) but far below MuJoCo's 0.94; the baseline is about the same (MuJoCo 0.28).**
  `~/ci_mpc_runs/isaac_c3plus/val_aq` (combo_box goals, reset per goal, 5 seeds, 4 Isaac instances, RTF 0.27, 115 min,
  0 fails); `scripts/isaac/c3plus_batch.py` + `c3plus_analyze.py` (→ `analysis.md`).
  - Mean time 42.4 vs 50.8 s; failures stall (yaw done, > 5 mm) / other: A+Q 14 / 8, baseline 18 / 15; failure
    final error median 13.7 vs 24.2 mm. Per goal (of 5): A+Q [4,2,4,3,4,3,2,1,2,3], baseline [2,2,3,1,3,2,1,0,3,0].
  - Plan latency (sim) median 50 ms (A+Q, faster solve) vs 67 ms (baseline): a confound between the two.
  - **ADMM decision per round (new logging, baseline 3 rounds, 8080 C3 replans):** knot-0 projected to pusher contact
    0.70 → 0.44 → 0.47 over rounds 1–3; 25 % of replans flip contact → no-contact between round 1 and 3 (≈2 % the
    other way); near the goal (< 3 cm) round 2 drops to 0.22. A+Q (1 round) keeps the round-1 decision: knot-0
    contact 0.76 overall, 0.92 near the goal. Supports: the extra rounds talk the executed knot out of contact.
  - Why A+Q loses ~0.4 from MuJoCo to Isaac is open. Candidates, untested: plan latency (0 in MuJoCo lockstep vs
    50 ms), pusher geometry (19.5 mm sphere vs the 17.6 × 30.4 mm closed-finger block modelled as an 8.8 mm sphere),
    the real C++ impedance controller vs the Python port, PhysX vs MuJoCo contact.
  - **ADMM test done (`admm_decision`, 15 runs, 0 fails, 201 min): R144 (3 rounds, rho_scale 3^(1/3), final G 3×)
    0.78 (39/50), A (1 round, final G 3×) 0.46, baseline (3 rounds, final G 27×) 0.30.** R144: 0 stalls; all 11
    misses within 4.2 mm (median) and only miss the 0.05 rad yaw tolerance. Mean time 44.1 / 45.4 / 53.8 s.
    - **The stall comes from the escalating ADMM penalty (rho ×3 per round → final QP at 27× G₀, pinned ×1000), not
      from the number of rounds:** at equal final G, 3 rounds beat 1 (0.78 vs 0.46). Matches MuJoCo combo R (rho 1)
      0.84 > A 0.66.
    - **Refutes my "rounds flip the executed knot out of contact" reading:** R144 flips knot-0 contact → no-contact
      more often (37 %) than the baseline (25 %) and does best. Knot-0 contact after the last round is similar
      (0.50 vs 0.47).
    - Batch effect: this batch ran at lower sim latency (medians 33–50 ms vs 50–67 ms in val_aq); A here 0.46 vs A+Q
      0.56 there, baseline 0.30 vs 0.34. Compare only within a batch.
  - **rho sweep done (`rho_sweep`, 2026-11-07, 29/30 runs, 410 min, 3 parallel from run 12: a foreign 12.6 GB GPU job
    (`pixel_spot/e2e_spot.py`) OOM-killed R100/s2 at boot, so R100 has 4 seeds). Success at 5 mm / 0.05 rad, rho_scale at
    3 rounds (final G = rho³):**

    | config | final G | success | per seed | stall / other | mean time s |
    |---|---|---|---|---|---|
    | R100 | 1× | 0.25 (10/40) | 4,1,5,0 | 11 / 19 | 57.3 |
    | R120 | 1.7× | 0.70 (35/50) | 8,6,7,7,7 | 7 / 8 | 48.6 |
    | R144 | 3× | 0.76 (38/50) | 7,9,9,5,8 | 2 / 10 | 42.9 |
    | R173 | 5.2× | **0.82** (41/50) | 7,9,9,8,8 | 1 / 8 | 40.3 |
    | (baseline, admm_decision) | 27× | 0.30 | | | |
    | R144+Q | 3× | 0.24 (12/50) | 1,5,2,1,3 | 24 / 14 | 55.2 |
    | I5R125 (5 rounds) | 3× | 0.58 (29/50) | 6,6,6,4,7 | 15 / 6 | 45.2 |

    - **Some escalation is needed, but not 27×.** Without growth (R100) the final QP is weakly pinned and the push
      stalls / wanders (0.25). From 3× to 5× it saturates (R144 and R173 differ by 3 goals, within seed noise ±1–2),
      and at 27× (baseline) the stall comes back. Optimum between ~3× and <27×: R200 / R250 running (`rho_up`).
    - **Q (g_ratio 20) is harmful once the rounds work:** R144+Q 0.24 vs R144 0.76, 24 stalls. Logging shows the
      mechanism: Q makes round 1 almost always contact (knot-0 0.90) and then 75 % of endgame replans flip contact →
      no-contact by round 3 (R144: 37 %); knot-0 contact after the last round falls to 0.18 near the goal. So in
      MuJoCo Q only compensated for the 1-round case (A+Q); drop Q from the default.
    - **5 rounds at the same final G lose to 3** (0.58 vs 0.76, 15 stalls): the extra rounds push knot-0 back into
      contact near the goal (0.27 → 0.91 over rounds 2–5) — over-committed contact in the endgame stalls just like
      too little. Number of rounds is not a free knob; 3 kept.
    - **Remaining failures at R144/R173 are concentrated on goals 5 and 7** (7 fails on goal 7 across both, errors
      50–260 mm and 0.3–1.4 rad: no progress, not stalls); goals 0–4 never fail. Goals 5/7 are the far +x / −y corner
      (≈(0.61, −0.23), 25–26 cm, yaw −0.9 / −1.3).
    - **Cause (R173/s1 goal 7, traced):** the box overshoots to (0.70, −0.21), r 0.73 from the base, and must come back
      9 cm in −x. The two faces that can push it that way have sample points at r 0.81 and 0.77; the sampler's
      `radius_lim (0.28, 0.75)` (dairlib default, `mujoco_push/controller.py:96`) rejects both, so only far-side faces
      remain: 40 s of c3 ↔ repos at 96 mm / 0.61 rad with the hand tracking every target to 1–3 mm but never
      touching the box. Not a tracking or reach failure of the arm.
    - **FR3 reach at table height (spacer URDF, hand down, TCP z 0.230, damped-LS IK, 8 yaws):** r 0.78 all yaws,
      r 0.80 none. So 0.75 leaves 3 cm unused; the r 0.81 face is out of reach for the real robot too.
    - Queued after `rho_up`: `reach78` = R173 vs R173+RL78 (`cp.radius_lim=(0.28,0.78)`), 5 seeds.
  - **`rho_up` done (2026-11-07, 15 runs, 0 fails, 212 min, 3 parallel): R173 0.78 (39/50; seeds 8,9,9,8,5; 0 stalls),
    R200 (final G 8×) 0.84 (42/50; 8,8,8,10,8; 0 stalls), R250 (15.6×) 0.34 (17/50; 22 stalls).** R173 reproduces
    (0.82 in rho_sweep → 0.78 here). Plateau rho 1.44–2.0 (final G 3–8×, 0.76–0.84, differences within seed noise),
    then a cliff between 8× and 15.6× back to the baseline's stall regime (27× → 0.30). **Default: rho_scale 1.73**
    (middle of the plateau, ×1.15 margin to its ends in rho, no stalls in 100 runs); R200 is not better beyond noise and
    sits closer to the cliff. Goal 7 still the most frequent miss at all plateau values (reach78 running).
  - **`reach78` done (10 runs, 133 min): R173 0.76 (38/50), R173+RL78 0.72 (36/50) raw — but exposed a harness bug.**
    - **Reset-stuck bug:** in 8 runs over all batches the pusher ended a goal in repos at r ≈ 0.75–0.76 (not tracking
      pd, or bouncing in z), and the next reset's `move_to(start)` slid tangentially along r ≈ 0.75 to (0.75, 0, 0.11)
      instead of coming back to (0.38, 0, 0.10); the stuck state then persisted, losing every remaining goal of the run
      (box never touched: errors = the goal offsets, e.g. 204 mm / 3.06 rad). Hit: RL78 3/5 runs (7 goals), baseline
      2/5 (admm_decision), R144 1/5, R173 1/5 (rho_up), R200 1/5 (1 goal); 0 in the others.
    - Not kinematic reach: IK at r 0.75–0.76 has q4 ≈ −1.0 to −1.2 (limit −0.12), well away from singularity, at
      both z 0.23 and 0.31. So the arm must be in another joint configuration (joint limit / branch), unknown because
      traj.npz had no joints.
    - **Success without stuck goals:** R173+RL78 0.84 (36/43) vs R173 0.76; R173 rho_up 0.85 (39/46), R200 0.84,
      R144 rho_sweep 0.81 (38/47), baseline admm_decision 0.33. Plateau conclusion unchanged.
    - **Fix (harness):** `push_c3plus.py` logs joints (`traj.npz` `q`); if the pusher is > `--reset-tol` (2 cm) from
      the start after the reset move, it logs `RESET STUCK` + q into `summary.json` `reset_events`, writes
      `<sync>/home_robot`, and `headless_impedance_sim.py` calls `set_home_pose` (joint teleport, like the box reset),
      then the start move repeats. Tested (forced, `--reset-tol 0.0001`): ack, start reached to 0.5 mm.
    - Running: `reach78b` (R173 vs R173+RL78, seeds 5–9, with re-home + joint logs) → RL78 decision on 10 seeds and
      the stuck configuration from `reset_events`.
  - **`reach78b` done (seeds 5–9, re-home on, 127 min): R173 0.82 (41/50; 8,8,8,9,8), R173+RL78 0.88 (44/50;
    9,9,8,9,9).** Over 10 seeds without stuck goals: RL78 0.86 (80/93) vs R173 0.79 (79/100), ≈1.2 SE — favourable,
    not decisive. 6 re-homes (RL78 5, R173 1), all recovered (≤ 1 mm after).
    - **Root cause of the stuck resets: free null-space drift.** q at the stuck events, e.g. [−0.02, 1.35, 2.89,
      −0.12, −2.87, 1.16, 0.80] (q3 / q5 at ±2.9, q4 at its −0.12 limit = arm fully stretched, cannot pull back)
      or q1 ±1.2 with q3 / q5 ±1. Over every reach78b run max |q − home| reaches 2.9 rad on q1 and q3 (the FR3
      self-motion), also for R173. The C++ controller has no posture term (commented out; only optional
      `nullspace_damping`, 0 in sim). Real-robot relevant: same controller.
    - **Controller change (opt-in, default off = unchanged):** `nullspace_posture_stiffness` (Nm/rad) +
      `nullspace_q_d` (7 values; default the joint pose at activation): τ_ns = N (k (q_d − q) − d q̇), d =
      `nullspace_damping` or 2√k. Sim configs `isaac_sim_controllers_spacer8_posture{5,20}.yaml`; batch configs
      `R173+RL78+P5/P20` (per-config `CONFIG_ENV`).
    - **First K 20 test failed (0/10): the projector leaked.** Hand 17–20 mm off pd (static, joints frozen), 24 mm
      too high in C3, task force at its 18 N clamp. Cause: `pseudoInverse` damps with λ 0.2, comparable to J's
      singular values (~0.3–1) → N ≠ exact projector, ~30 % of the posture torque reaches the task. Fix: λ 0.01 when
      the posture spring is on (damping-only path keeps 0.2). Controller commit `bd47fa4` (local; **push to
      `isaac-sim-pinocchio` blocked by the auto-mode classifier, needs the user**), `patches/` regenerated.
    - **Fixed build, 1 seed, 30 s timeout, RL78:** K 0 1/10 (q1/q3 drift 2.9, 1 re-home), K 5 5/10 (drift 0.58/0.41,
      tracking median 2.2 mm), K 20 3/10 (0.60/0.46, 2.2 mm); 0 re-homes with the spring. q2/q4 still move 1.6–1.8
      (needed by the task).
  - **`posture` done (2026-11-07, 15 runs, 178 min, seeds 5–9, RL78 + rho 1.73): K 0 0.84 (42/50; 5 re-homes),
    K 5 0.94 (47/50; 0 re-homes), K 20 0.98 (49/50; 10,9,10,10,10; 0 re-homes, 1 miss = 1 stall on goal 5).**
    Mean time 40.1 / 35.0 / 36.5 s; tracking median 2.9 / 2.1 / 2.1 mm; max q1/q3 drift 2.9 → 0.6–0.7 rad.
    - **The far-corner failures (goals 5/7) were mostly the drifting arm, not the planner:** goal 7 fails 3/5 at K 0,
      1/5 at K 5, 0/5 at K 20. A drifted arm is near a joint limit / stretched and cannot produce the push forces at
      the reach edge; the posture spring keeps it in the home branch.
    - Best Isaac result so far (baseline C3+ defaults 0.30, rho 1.73 alone 0.79–0.82).
  - Running: `posture2` (seeds 0–4): K 20 (reference), K 50 (one step up), K 20 with the dairlib radius_lim 0.75
    (is RL78 still needed once the arm does not drift?).
  - **`posture2` done (seeds 0–4, 15 runs, 165 min): K 20 0.96 (48/50), K 50 0.98 (49/50), K 20 with radius_lim
    0.75 0.92 (46/50; goal 7 2 misses).** 0 re-homes in all. K 20 over 10 seeds: 97/100.
    - K 20–50 is a plateau (1 goal apart); RL78 still helps a little once the arm holds its posture (0.96 vs 0.92,
      ≈1 SE; the misses are the far corner).
    - **Push defaults now: rho_scale 1.73, radius_lim (0.28, 0.78), posture spring K 20** (lower end of the plateau:
      less joint-space stiffness against the task, safer for the real robot). Batch name `R173+RL78+P20`.
    - The combo_box benchmark is saturated (0.97); further levers need a harder benchmark (farther goals / bigger
      rotations, other objects, perception noise). H1–H4 cross-task check of the posture spring before it goes near the
    real robot (controller change); if the corner still fails,
    keep the box away from the reach edge (object-radius cost / goal sanity check); the yaw misses; the MuJoCo→Isaac
    gap one lever at a time (latency first).

- **2026-11-06 Direction change (user): after `combo_box` everything moves to Isaac Sim (one sim env).** Camera
  hardware from now on: a wrist bracket with **two Orbbec Gemini 305** (`docs/Franka D405 Wrist Mount.step`; designed
  for a D405, same 42×42×23 mm body). Replaces the external-ZED plan of 2026-10-30.
  - **In Isaac now:** `CAMERA_CONFIG=ci_mpc_perception/config/wrist_mount_2x_gemini_sim.yaml` (run_impedance_test.sh /
    `--camera-config`): bracket mesh (visual) + 2 cameras + box colliders on the cradles (camera + ½ bracket mass);
    topics `camera_{1,2}/color/{image_raw,camera_info}`, `sim/camera_{1,2}/depth`. `CAMERA_SNAPSHOT=dir` saves one
    RGB/depth per camera + a hand overview. Mesh and poses from `scripts/cad/wrist_mount_from_step.py` (gmsh; mount
    frame = ring centre on the hand-side face, z = tool axis).
  - **Geometry:** cradles point-symmetric at 112 mm radius, optical axes 35° inward, crossing the tool axis 176 mm
    from the hand face (~73 mm past the TCP), M3 pair 20 mm along the tangential baseline.
  - **Check (PUSH=1, home pose):** hold/reach PASS with the bracket (0.11 mm); both cameras see the pusher rod tip and
    the slider box; ~14 % of each image (top right, < 8 cm) is the hand housing. So a wrist camera *can* watch the
    push here (the 2026-10-30 "wrist camera cannot see the box" was for the old single Gemini mount).
  - **Confirmed by the user:** cameras on the hand diagonals (`clock_deg` 0); the 8 mm ring sits between flange and
    hand; the real robot pushes the box with the **closed gripper**. Open: image orientation sign.
  - **Spacer in sim:** `mount.hand_spacer: 0.008` moves `/fr3/Physics/fr3_hand_joint` +8 mm; controller and ROS side
    use `~/ci_mpc_assets/fr3_spacer8.urdf` + `scripts/isaac/controller_configs/isaac_sim_controllers_spacer8.yaml`
    (both from `scripts/isaac/make_spacer_urdf.py`; `fr3.urdf` untouched, 33 users). Check (reach (0.4, 0.1, 0.4),
    Isaac TCP converged): matched URDF z 0.3999 (≤ 0.3 mm), default URDF z 0.3918 (−8.1 mm, the negative control).
    The real robot's Desk end-effector profile must include the 8 mm.
  - **Closed-gripper pusher in sim:** `PUSH_PUSHER=fingers` (stiff finger drives at 0, k 2000 N/m, max 70 N; pusher
    material on the fingers), box of the MuJoCo preset via `PUSH_SIZE=0.10,0.10,0.06 PUSH_MASS=0.05 PUSH_MU=0.46,0.42`.
    Closed fingertip block (hand frame): x ±8.8 mm, y ±15.2 mm, tip z 0.1129 (9.5 mm past the TCP). For C3+ (sphere
    pusher in the LCS): plan = sphere r 8.8 mm + hand yaw turned (in the air only) so the narrow face meets the pushed
    face; the 30 mm wide face contact (rotational stiffness) is unmodelled.
  - **C3+ box pushing runs in Isaac** (`scripts/isaac/push_c3plus.py`, a CHECKER for run_impedance_test.sh; command
    in its docstring; runs in `~/ci_mpc_runs/isaac_c3plus/`). The MuJoCo C3+ planner unchanged (box preset, G×0.1),
    in a spawned solver process; the main process streams the interpolated plan as `MpcCommand` at 200 Hz sim to
    the real C++ impedance controller (spacer URDF). State: pusher centre from /joint_states + Pinocchio, box pose /
    velocities / sim time from `object.json` (ground truth, 30 Hz). Pusher = closed fingertips as a sphere r 8.8 mm
    (centre 0.7 mm past the TCP); hand yaw turned in the air so the pads face the pushed face. Needed
    `mujoco_push/objects.py` (ObjectSpec / make_object out of scene.py, so the planner imports without mujoco;
    `test_lcs_c3.py` ALL OK after the move).
  - **First results** (sweep_box_far goals, chained, seed 0): default 2 cm tolerance 3/3, 26.8 s sim mean (v3);
    **1 cm / 0.1 rad 2/3, 27.6 s** (v4; goal 1 TIMEOUT 23.5 mm with yaw done = the MuJoCo near-goal stall).
    MuJoCo far-goal baseline at 1 cm: 6/9, 32.8 s. Solve 407 ms wall median → **100 ms sim latency** (p90 133;
    RTF ~0.25 with cameras on a CPU loaded by the sweep); MuJoCo was lockstep (0 latency). C3 share 52–67 %, 2–10
    repositions per goal.
  - Next: combo winners in Isaac with several seeds in parallel (separate ROS_DOMAIN_IDs); rate-limit the in-air yaw
    change (now a step); move the C3+ core out of mujoco_push into ci_mpc_planner once MuJoCo is retired.

- **2026-11-06 MuJoCo C3+ combination sweep DONE (last MuJoCo experiment): A+Q = admm_iter 1 + g_ratio 20 wins,
  0.94 of 50 goals at 5 mm in 20.0 s (baseline 0.28, 51.5 s); at 1 cm 0.98 / 15.6 s (baseline 0.82 / 31.5 s).**
  90 runs, 0 fails, 98 min. Table: `runs/combo_box/analysis/effects.md`.
  - Ranking at 5 mm: N14 0.96 (579 ms/loop, not real time), A+Q 0.94, R 0.84, A+R 0.82, R+Q 0.70, A 0.66, A+W 0.50,
    Q 0.48, R+W 0.44, A+S / Q+S 0.40, Q+W 0.34, S 0.32, R+S 0.30, ARQS 0.30, baseline 0.28, ARQW 0.24, W 0.22.
    A+Q succeeds on every goal in 4–5 / 5 seeds (baseline 0–5, mostly 1).
  - **Hypothesis "one mechanism, pairs won't add up": rejected.** A+Q synergize (0.94 vs 0.66 / 0.48 alone); A and R
    are redundant (A+R 0.82 ≈ R 0.84); Q interferes with R (R+Q 0.70 < R); the 4-way stacks fall back to baseline.
  - **Mechanism (plan_cos = cosine between planned and real object step in contact):** A, R, W, S alone and A+R /
    A+W have plan_cos < 0 (−0.17 … −0.62: the box moves against the planned direction): weaker ADMM pull to λ = 0
    pushes through the stall with physically wrong plans. Q (λ:η weight 20:1) keeps plans consistent (+0.55). Only
    A+Q has both: plan_cos +0.47, real/plan 0.48, contact share 0.51 (baseline 0.35), 6.2 repositions (baseline 19.5).
    N14 the same picture (+0.49, 0.54). **Corrects 2026-11-04 "plan realism is not what limits success":** at 5 mm
    the two best configs have the most realistic plans.
  - W and S (weaker pose-phase G) only helped at 1 cm; at 5 mm ≈ baseline and harmful in stacks: drop them.
  - Not done (MuJoCo retired by decision): ±1 step around A+Q, Push-T check. Those go to Isaac.
- **2026-11-06 MuJoCo C3+: combination sweep of the box winners** (`runs/combo_box`, 18 configs × 5 seeds,
  `SWEEP_CONFIGS=configs_combo` for launch/analyze). Stricter benchmark because 1 cm / 9 goals is saturated:
  5 mm / 0.05 rad, 10 random far goals (18–27 cm, fixed rng 2026), reset per goal. Configs: baseline, A (admm_iter 1),
  R (rho_scale 1), Q (g_ratio 20), W (w_G ×0.1 pose), S (g_scale 0.01), all pairs except W+S, ARQW, ARQS, N14.
  Hypothesis: A/R/Q/W/S all weaken the ADMM pull toward λ = 0, i.e. one mechanism, so pairs won't add up.
  `analyze.py` now also reports the old metric (`succ_1cm`, `t_1cm`, from log.jsonl at control rate; checked equal
  to success/time on all 49 configs of `sweep_box_far`) and the median final error.

- **2026-11-04 MuJoCo C3+: one-at-a-time hyperparameter sweep on the box (`mujoco_push/sweep/`, `runs/sweep_box`,
  138 runs, 0 crashes, 64 min at 20–26 parallel). Baseline 7/9 goals, 29.3 s. Biggest single wins: N 14 (9/9,
  18.7 s, but 518 ms/loop), rho_scale 1 (9/9, 21.6 s, final error 6.1 mm), admm_iter 1, g_ratio 20, w_G (pose
  phase) ×0.1, w_R (pose phase) ×10 (all 9/9, 21.7–22.9 s).**
  - **Setup:** box preset, G×0.1, impedance OSC, lockstep; fixed goals (0.62, 0.12, 45°) → (0.45, −0.12, 180°) →
    (0.55, 0.05, −90°); success **1 cm** / 0.1 rad, 60 s per goal; 45 variants (×0.1 / ×10, or extremes for
    integers and fractions) + baseline, seeds 0–2. Full table: `runs/sweep_box/analysis/effects.md`; overlays per
    parameter: `analysis/<param>.png`.
  - **Runs are deterministic** (lockstep): `c3_to_repos_frac` 0.9, `repos_to_c3_frac` 0.99, `repos_to_repos_frac`
    0.97 are bit-identical to the baseline, i.e. inert in the sticky direction; switching is driven by the
    progress window. The seed (sampling) is the only noise and it is large: 9 goals cannot resolve < ~2 goals.
  - **Baseline failures = the near-goal stall at the 1 cm tolerance:** both are G3, ending 11.6 / 13.0 mm off
    with yaw done. Most "9/9" variants fix exactly this, so treat their ranking with care.
  - **Mechanisms seen in the overlays / stats:**
    - Their G (w_G or w_G_pos ×10): slow creep toward the goal (error decays over 40 s), 2–3/9.
    - w_G_pos ×0.1 is *worse* (4/9, stalls at 11–14 mm) while w_G ×0.1 is better (9/9): asymmetric by phase.
    - w_Q is the position-vs-yaw trade: ×10 → position within 5–12 mm but yaw stuck at 0.12–0.28 rad (0/9);
      ×0.1 → yaw perfect, position stuck 20–77 mm (4/9).
    - Horizon: N 4 2/9, N 14 9/9; dt 0.0375 1/9, dt 0.15 5/9 (same 1.05 s horizon as N 14 but coarser, worse).
    - Solver breakdowns: admm_iter 10 → 43 % QP failures, rho_scale 30 → 9 %, both 0/9.
    - Pinning all contacts in the final QP (`final_idx` 0–15): the box barely moves (17 → 14 cm in 60 s), 0/9.
      Confirms PA's "too restrictive".
    - Switching extremes: progress_loops 2 → 48 repositions per goal, contact 1 %, 0/9; repos_to_repos 0.0 →
      endless target chasing, never back to C3, 0/9; progress_loops 160 → few repositions, pushes from useless
      contacts (real/plan 0.08), 5/9.
    - lookahead_step 0.015 → 2/9 (weak push incentive, supports the stall-radius picture); 1.5 → no change.
    - final_scaling ×10: one 50 cm runaway.
  - **Plan realism is not what limits success:** rho_scale 1 has the least realistic plans (real/plan 0.17) and
    the best final accuracy.
  - **g_ratio:** 20 → 9/9, 21.7 s; 0.2 → 8/9, 29.7 s. Against my expectation that a higher λ weight biases toward
    zero force; not explained yet.
  - **Code:** `ControllerParams.g_ratio`; `run.py --goal-seq`, `--set grp.key=val`, `--traj-dt` (`traj.npz`),
    per-replan solver stats in `log.jsonl`; `sweep/configs.py`, `launch.py` (parallelism re-read from
    `<out>/max_parallel`), `analyze.py`.
  - **Next:** combine the winners (one at a time on top of each other), ±1 step around each, more seeds; the
    combinations must be checked on the T as well (no box overfitting).
  - **Re-run with every goal starting from the same initial state** (`run.py --reset-per-goal`, now in the sweep
    baseline; `runs/sweep_box_reset`, 45 min at 28 parallel). G1 runs are bit-identical to the chained sweep (same
    start), a determinism check. Baseline again 7/9 (30.9 s), again two stalls 10.9 / 14.5 mm with yaw done, now
    on s2 G2 and s1 G3: the stall is not an artifact of chaining.
    - **Robust in both sweeps (9/9 in both):** N 14 (14.9 s), admm_iter 1 (**13.2 s**, fastest), rho_scale 1
      (5.5 mm, most precise), g_ratio 20, w_G ×0.1, u_lam ×10, w_R ×0.1 and ×10.
    - **Robustly bad in both:** w_Q ×10, rho_scale 30, admm_iter 10, final_idx all, repos_to_repos 0,
      progress_loops 2, dt 0.0375, lookahead 0.015, w_G ×10, progress_drop 0.05.
    - **Flipped between the sweeps (not robust, start-state sensitive):** n_samples_c3 16, final_scaling ×10 and
      ×0.1, w_R_pos ×0.1 (5–7/9 chained → 9/9 reset).
  - **Third sweep, far goals** (user: G2 / G3 were too close; `runs/sweep_box_far`, 144 runs incl. g_scale, 0
    crashes): goals 23–24 cm from the start, same rotations: (0.62, 0.20, 45°), (0.45, −0.23, 180°),
    (0.40, 0.21, −90°). Each sweep now stores its goals in `<out>/goals.json`.
    - Baseline 6/9, 32.8 s; all three failures are the stall (12–14 mm, yaw done).
    - **9/9 in all three sweeps:** N 14 (18.7 s), rho_scale 1 (19.5 s, 6.3 mm), admm_iter 1, w_G ×0.1,
      g_ratio 20. Also 9/9 far and near: final_scaling ×10, u_lam ×10, n_samples_c3 16.
    - **g_scale** (both phases): 0.01 → 9/9, 22.5 s; 1.0 (PA's G) → 0/9, 1.7–12 cm off.
    - New losses on far goals: quat_weight ×10 (3/9, position stall), switch_dist both ways (yaw never optimized
      at 5 mm; position stall when in pose phase from the start).
    - Report (per-goal explorer, robustness vs the near-goal sweep): artifact CE4n9g81ucohWkU8fKsYzX, built by
      `sweep/make_report.py` from `report_template.html` + `<out>/analysis/findings.json`.

- **2026-11-04 MuJoCo C3+, their G at 1 kg on Push-T: the three remaining comparisons (LCS, rollout cost, simulator)
  are done. None of them explains the stall. With port fixes and their ground spheres it is still 2–4/14 goals.**
  - **Benchmark** (`runs/pusht2`, preset pusht, `--osc dairlib`, their G, seeds 0–4, 3 goals each; seed 4 goal 0
    excluded because it succeeds at t = 0; 2 cm / 0.1 rad, 120 s timeout):

    | variant | goals | mean time of successes |
    |---|---|---|
    | A: baseline (before fixes) | 4/14 | 92 s |
    | P: A + `--pa-ground` (their T ground spheres) | 2/14 | 94 s |
    | F: port fixes (below) | 2/14 | 66 s |
    | FP: fixes + `--pa-ground` | 2/14 | 71 s |

    Within noise of each other. Every timeout ends 2–6 cm off with the rotation essentially done (median about
    5°), the same "touch and stop" stall as before. G×0.1 (old runs) gives 10/15.
  - **1. LCS** (`diag/lcsref.py` + `diag/c3ref_cpp/c3lcs.cc`, which calls c3 `LCSFactory::LinearizePlantToLCS` on
    dairlib's push_t plant):
    - The pusher contact matches (D·Dᵀ rel diff 1e-4, gap η ≤ 0.012).
    - The only real difference is the ground support points: ours are at (−0.10, ±0.08); theirs are spheres at
      (−0.12, ±0.08) with r 1 mm. That gives an 8–18 % ground D·Dᵀ difference and trace(F) 12.97 vs 13.39.
      With `--pa-ground` everything is ≤ 1.6e-4.
    - The A diff (max 0.33) is Drake linearizing the gyroscopic, M(q) and N(q) terms. It only matters at
      |ω| > 0.5 rad/s; the free-step diff is ≤ 0.009.
    - Closed loop: no effect (P, FP rows).
  - **2. Rollout cost** (`diag/rollout_cmp.py` + `diag/c3ref_cpp/lcpref.cc`, Drake `SolveLcpLemkeRegularized`):
    - Same formula as `traj_eval.cc` (kSimImpedanceObjectCostOnly, knots held for 4 fine steps, PD
      [100, 100, 50] / 0.5, EE blocks of Q zeroed).
    - **Bug fixed:** our Lemke returned non-solutions on singular F (residual up to 4.6e3), so costs reached
      about 1e8 and caused spurious repositioning. Now Lemke is tried with reg 1e-9 … 10, each result is checked,
      and PGS is the fallback; it matches Drake to 7.9e-8.
    - **Key finding (same in their code):** the realistic rollout moves the T a median 0.27 mm, while the plan
      claims about 70 mm. 42 % of rollouts equal the static cost. In stalls all samples tie (e.g. 1438 for
      about 20 s), so the cost-based C3/repos switch cannot fire and only the progress check moves the loop on.
  - **3. Simulator** (`diag/simcmp.py`, `diag/run_nofric.py`; dairlib `franka_sim.cc` uses Drake SAP, dt 1e-4,
    point contact by fallback, μ combined to 0.4615):
    - Scripted pushes match within 10–15 %. Δxy through the COM 88.0 / 87.6 mm. Offset at the tip: yaw
      27.5 / 29.8°, contact force 4.96 / 4.57 N. Quasi-static tip push: 18.9 / 18.2 mm, 15.8 / 16.1°.
    - Breakaway at 4.73 / 4.80 N. Below μmg MuJoCo sticks harder (0.05 vs 0.58 mm creep at 0.88 μmg).
    - Removing the arm's joint frictionloss (their Drake arm has none): 5/14 → 5/14.
    - Untested loop differences, neither of them a plant difference: their C3 sees the object at 10 Hz
      (stale), and they run async over LCM.
  - **Port fixes in F** (vs dairlib push_t configs):
    - hysteresis per phase (position: c3→repos 0.7, repos→c3 0.5, repos→repos 0.7);
    - progress metrics reset at the crossing;
    - progress/config cost measured against the final goal;
    - position-phase w_G 0.18 / w_R 6;
    - the LCP fix.
    - Not ported (low impact): buffer duplicates and re-solve, pruning unsuccessful spots by object motion, the 2
      pusher contacts in the cost LCS (≤ 0.25 %).
  - **Paper's metric** (push_anything_ci_mpc.pdf §V, Fig. 8):
    - Success is the tight tolerance 2 cm / 0.1 rad (= `goal_params.yaml`, = ours).
    - There is **no timeout**: a failure is only the object leaving reach, and each object ran until 28 successes.
    - Push-T: mean 26.9 s, median about 23 s, max about 62 s.
    - All results are hardware runs (FoundationPose, real T of unknown mass; the paper says all objects are modelled
      with identical mass and inertia). There are no sim numbers and no logs, so there is nothing to replay exactly.
  - **Same metric in our sim** (`runs/pusht3`, fixes on, 400 s timeout, 14 goals):

    | run | reached | median / mean time | reached ≤ 62 s |
    |---|---|---|---|
    | L: 1 kg T | 10/14 | 139 / 152 s | 2 |
    | M: 0.25 kg sim T, plan 1 kg | 10/14 | 107 / 119 s | 3 |

    - Stalls do eventually resolve, but we are 5–6× slower than their hardware.
    - A lighter real T (model heavier than the object) helps only about 25 %, so it is not the explanation.
    - The remaining failures end 2–7 cm off with the rotation done, the same stall.
  - **Async / their timing** (`runs/pusht4`, same 14 goals, 400 s; new `--obj-rate 10` = the controller sees
    object state sampled at 10 Hz like dairlib's object publisher; the goal check uses the true state):

    | run | reached | median time |
    |---|---|---|
    | L: lockstep (above) | 10/14 | 139 s |
    | AS: `--async --obj-rate 10` (real Python solve time 280–580 ms, so the plan is stale) | 2/14 | 163 s |
    | TL: `--latency 0.07 --obj-rate 10` (their about 70 ms loop emulated) | 6/14 | 215 s |

    - Timing does not explain the gap; staleness only makes it worse.
    - AS is not their setup: our loop is 3–6× slower than theirs (serial samples in Python vs parallel C++).
      Parallelizing was deprioritized by the user.
  - **Conclusion:** the solver (2026-11-03), the LCS, the rollout cost and the simulator all match. Their G at 1 kg
    stalls 2–6 cm out in our closed loop. The remaining lead is in the method itself: the plans are physically
    inconsistent (relaxed table contacts propel the T; rollout ≈ 0.27 mm vs about 70 mm planned), and the cost
    landscape near the goal is flat. Next candidates: the async loop with 10 Hz object state as theirs (it could
    change stall dynamics), or check against their paper/videos whether the hardware also needs many repos cycles
    near the goal.
- **2026-11-03 (late night) MuJoCo C3+: the C3+ port is verified against DAIRLab's own C++ (c3 @5c08cb2,
  compiled against the Drake v1.51.1 binary release). Same plans to OSQP tolerance: 60 real Push-T problems
  (preset pusht, their G, 1 kg), EE plan max 0.022 mm / median 0.001 mm, object plan max 0.027 mm.**
  - **One port bug found and fixed:** C3 applies STATE constraints (workspace, EE velocity) to knots 1..N−1 only;
    the port also constrained x_N. Max diff before the fix: 0.57 mm EE / 0.31 mm object; after: 0.02 / 0.03 mm.
  - **Their C++ plans the same table propulsion:** 10–13 cm of object travel in 0.75 s (median 7.2 cm, both
    solvers). So the artifact and the stall are C3+ with these inputs, not the port.
  - **Not yet compared:**
    - the LCS itself: `lcs.py` vs c3 `multibody/lcs_factory.cc` on dairlib's plant (push_t.sdf + EE model);
    - the sample cost / PD rollout (`traj_eval.cc`);
    - the simulator (MuJoCo vs Drake).
  - **Harness:**
    - `diag/c3ref.py record|compare`;
    - driver + CMake recipe in `diag/c3ref_cpp/`;
    - dairlib's QP settings need time_limit > 0 for this OSQP; with 0 every QP silently falls back to "stand
      still".
- **2026-11-03 (late night) MuJoCo C3+: our real-robot Cartesian impedance controller is now the low-level controller
  (`--osc impedance`, default; `osc.py ImpedanceController`). Box (arrow, 360°), G×0.1: 15/15, 18.3 s — same as their
  OSC (15/15, 19.9 s) — but only with a nullspace posture spring (`--imp-null-k`, default 10 Nm/rad).**
  - **Port:** `CartesianImpedanceController::update` (branch `isaac-sim-pinocchio`) with the real-FR3 config:
    - K 2500/2500/2500/130/130/45 (`mpc_real.yaml`); D = 2√(KΛ) with rot ×0.65 and rz floor 0.5;
    - clamps 18 N / 9 Nm / 2 Nm;
    - windowed leaky integral; hybrid friction compensation (identified values); nullspace damping 2;
    - torque-rate limit 1 Nm/ms;
    - gravity added as the FR3 does internally;
    - twist_d = C3 knot velocity; F_ff = 0 (`--imp-ff` feeds the C3 force).
  - **Without the posture spring (as on the robot): 12/15, 23.6 s.**
    - Mechanism: no posture task, so joint 2 drifts from 1.1 to 0.14 rad (joints 1/3 near coaxial, σ_min(J) 0.025).
      The −18 N descent force maps to ~0.9 Nm on joints 2/3, below MuJoCo's 1.14 Nm frictionloss.
    - The pusher hangs 9.8 mm above the reposition target for the rest of the goal (3 timeouts).
    - The robot code's posture term (`nullspace_stiffness`) is commented out, so **the real FR3 has the same gap**
      (not changed there).
  - **Posture stiffness sweep (G×0.1):** 3 → 15/15 (19.4 s), 10 → 15/15 (18.3 s), 30 → 15/15 (19.6 s). Flat.
  - **Their G with impedance + posture 10:** 0/15, ending 3.3–11.6 cm off plus one 85 cm runaway. Their OSC at their G:
    9/15.
  - **Tracking (pushing, median / p95):** impedance 1.7 / 8.0 mm vs their OSC 3.7 / 9.3 mm.
  - **Next (user):** their exact hyperparameters should work. Planned check: compile DAIRLab/c3 @5c08cb2 core against
    the Drake v1.51.1 jammy binary release and run it on the same LCS/costs as `c3plus.py`, to clear or convict the
    port. The build/run of external code needs user permission.
  - **Option check, done:** dairlib push_t `sampling_c3plus_options.yaml` has g_x = g_u = 0,
    penalize_input_change false, warm_start false, gamma 1, end_on_qp_step false, workspace margins 0.03 on EE and
    object. All match the port.
- **2026-11-03 (late night) MuJoCo C3+: box with a heading arrow, full 360° goal orientation (box preset default
  now; `--yaw-symmetry 90` restores the square-box goal). G×0.1 15/15 goals, mean 20.0 s; their G 9/15, mean 54.5 s.**
  - **Setup:** 5 seeds × 3 random goals 15–30 cm away. The initial heading error ranges 0.40–2.89 rad.
  - **Time vs heading error (G×0.1):** correlation 0.69. Error < 1.2 rad: 16.5 s; ≥ 1.8 rad: 25.3 s.
  - **Their G:** 6 timeouts, 3.1–14.0 cm off.
  - **vs mod-90° goals (14/15, 14.9 s):** full orientation costs ~5 s per goal at G×0.1 and loses nothing.
  - **Arrows:** `ObjectSpec.arrow` / `--arrow` add visual-only geoms (no contact, no mass). The yellow lookahead
    ghost carries an arrow too.
- **2026-11-03 (late night) MuJoCo C3+: box pose task (`run.py --preset box`) + plan visualization (`viz.py`).
  Box: G×0.1 14/15 goals (mean 14.9 s), their G 7/15 (mean 41.9 s).**
  - **Task:** 10×10×6 cm box, 0.05 kg, known model. Random goal (x, y, yaw) 15–30 cm away. Yaw error is taken
    modulo 90° (`ControllerParams.yaw_symmetry`), and the planner aims at the nearest equivalent yaw. Success:
    2 cm / 0.1 rad, checked every loop with no dwell. Timeout 60 s, seeds 0–4.
  - **Failures:** all 8 timeouts at their G end 2.1–6.3 cm off, the same near-goal stall as the T. The one G×0.1
    timeout ends at 2.1 cm.
  - **Visualization (viewer + `--video`, off with `--no-plan-viz`):**
    - yellow ghost: the lookahead target;
    - violet ghosts: the C3-predicted object poses;
    - spheres: the samples, labelled with rollout cost;
    - viewer text panel: mode / errors / costs / switch reason.
  - `ControllerParams.position_only` (yaw-free goal) also exists, but is unused by the preset (user: the box turns,
    so yaw must stay in the task).
- **2026-11-03 (late night) MuJoCo C3+: Push-T preset (`--preset pusht`, dairlib push_t parameters, 1 kg, N 10,
  120 s/goal).** Seed 4's first goal coincided with the start pose (a 0.0 s "success"); it is excluded below.
  - **Their exact G:** 5/20 goals. Timeouts end 1.2–5.0 cm off with the rotation done.
  - **G×0.1:** 9/14 goals.
  - **Propulsion artifact, stronger at their settings:** the planned table force along the T's motion is +2.2–2.3 N,
    forward in 91–96 % of contact plans, against a real kinetic friction of −4.5 N; the planned pusher force is
    0.06–0.22 N. (`diag/slip_an3.py` still prints −0.226 N, hard-coded for 0.05 kg.)
  - **Stall mechanism:** the quadratic goal cost's gain from pushing shrinks with the error, while the price of
    breaking static friction / turning the pusher contact on in C3+ is fixed. Below some radius (2–5 cm here)
    "touch and stop" is optimal. G sets that price: lower G pushes more, but enforces complementarity less.
- **2026-11-03 (night) MuJoCo C3+: why the pusher slides along the T face. Root cause: the C3+ plan moves the T
  with table friction that pushes it forward (a relaxation artifact), not with the pusher.** Scripts:
  `mujoco_push/diag/`. T seeds 0 and 1, every C3 replan in contact (712 loops):
  - **Real contact:** |f_t|/f_n = μ (0.42) in 99 % of loops, so the real pusher always slides.
  - **Plan vs reality:** planned and real slip are unrelated (plan stick / real slip 30 %, plan slip / real
    stick 30 %, same direction 37 %).
  - **Planned force:** pusher→T normal force median 0.009 N, zero in 52 % of plans (real 0.17 N).
  - **Planned motion:** the T moves 7.3 mm per 0.075 s in the plan vs 2.65 mm real. In zero-force plans the
    pusher separates (+1.66 mm gap).
  - **Table force (seed 1, 323 loops):** the planned table force on the T points *along* its planned motion,
    median +0.050 N, forward in 82 % of plans (real kinetic friction: −0.226 N). The planned pusher force is
    +0.005 N.
  - **Chain:** C3+ pins only the pusher–T contact in the final QP (`final_augmented_cost_contact_indices`
    0–3, as PA's code). The 3 table contacts stay relaxed and act as propulsion. The plan predicts the T running
    away and moves the pusher along behind it. The OSC tracks those knots (commanded 3.2 mm/step along, 4.0 into
    the face; actual 3.4 / 3.9). The real T moves 2.7× slower, so the pusher presses into the face, saturates
    friction and slides off along it.
  - Earlier ablations fit this: longer pushes (progress window 32) doubled corner losses; the face margin
    barely helped.
  - **Next (one lever each):** (a) pin the table contacts in the final QP too (PA: "too restrictive, QP
    failures" — test); (b) converge ADMM further without the ρ blow-up (e.g. ρ×1.5, 10 rounds); (c) λ ≥ 0 bounds.
- **2026-11-03 (night) MuJoCo C3+: the T now reaches the goal. Fix = ADMM penalty G × 0.1 (`--g-scale`, now the
  default). T 1/9 → 9/9, mean 22.9 s (paper hardware Push-T 26.9 s).** Settings: exact object model, 0.05 kg,
  their OSC, anchoring fix.
  - **Mechanism:** with PA's G the plan drove the pusher to contact and stopped. Every sample scored the
    stand-still cost, so the T froze 2.5–5 cm out. Isolated repro: PA G gives pusher +15.2 mm / T 0.0 mm; G × 0.1
    gives +20.7 / +6.9 mm. Same lock as the LCS sandbox's rho0 finding (2026-11-01).
  - **Sweep (T, 9 goals):**

    | G scale | 1 | 0.3 | 0.1 | 0.03 |
    |---|---|---|---|---|
    | goals | 1/9 | 9/9 | 9/9 | 9/9 |
    | mean time | | 36.1 s | 22.9 s | 22.6 s |

    Plateau 0.03–0.1; the default is 0.1.
  - **Other shapes at 0.1:** rect 3/3, box 3/3, L 2/3, cylinder 2/3. `--async` T 6/9; seed 2 ends ≤ 3.4 cm but
    1.2–2.8 rad off.
  - **Also today:**
    - Lowering-bounce fix: anchor each new plan at the previous one (`use_predicted_x0`) in lockstep / repos.
    - `--trace` 1 kHz log; the goal pose is now in `log.jsonl`.
    - The 1 kg PA model with the fix: 1/9.
  - **Next:** 10 seeds; async seed 2; the user's question "is the plan optimal": measure the solver gap (3 rounds
    vs converged / exact MIQP) and the model gap (plan vs MuJoCo) offline.
- **2026-11-03 (evening) MuJoCo C3+: dairlib OSC ported (default `--osc dairlib`) + sim objects 0.05 kg as in
  their sim SDFs.** Findings from the code:
  - (1) Their OSC's force feedforward is inert: `SolveQp` calls `UpdateDynamics(x, contacts, {})`, so λₑ never
    enters the dynamics. The port has pos / rot / elbow tasks only.
  - (2) Joint 2 is held at 1.1. The start pose must be IK from their q_init with joint 2 locked; from the
    Menagerie home pose joint 2 ≈ 0.03, joints 1 and 3 are coaxial, and the OSC chatters at ±87 Nm.
  - (3) Their sim objects are 0.05 kg (`urdf/*/<obj>.sdf`), the controller models 1.0 kg (35 / 35 files).
  - T, 3 seeds × 3 random goals, 2 cm / 0.1 rad, 60 s:

    | setup | goals |
    |---|---|
    | dairlib OSC, 0.4 kg truth = model | **8/9** (simple OSC 5/9) |
    | dairlib OSC, 1 kg truth = model | 0/9 |
    | **dairlib OSC, 0.05 kg truth, 1 kg model (their setup)** | **3/9** (6.9–29.8 s); 4 more end ≤ 6.6 cm / 0.16 rad |
    | same, async | 1/9 |
    | rect / box / L / cylinder (0.05 kg) | 0/3 / 1/3 / 0/3 / 0/3, mostly ≤ 4 cm / 0.3 rad at timeout |

  - Reading: the OSC port is the largest single gain (5 → 8 / 9 at model = truth). The 20× mass mismatch of
    their setup costs most of it here, in MuJoCo soft contact; whether it costs as much in Drake is untested.
    n = 9 per cell.
  - **Next:** longer timeout (the paper's per-goal times reach 100+ s); 10 seeds; parallel sample solves for
    `--async`.
- **2026-11-03 (later) MuJoCo C3+ ported exactly from the code (DAIRLab/c3 @5c08cb2 + dairlib push_anything_dev,
  docs/MUJOCO_C3PLUS.md "Sources and what is exact"): no gain over the approximate first
  version in this sim.** T, 3 seeds x 3 random goals, 2 cm / 0.1 rad, 60 s: A exact controller, sim object 1 kg /
  mu 0.46 / 0.42 (= controller model) **0/9** (ends 2-6 cm off); B same controller, old sim object 0.4 kg / mu
  0.35 / 0.5 **2/9**; C B with controller model = that truth **5/9** (6.8-31 s); first version (approximate core,
  model = truth 0.4 kg) 5/9; `--async` real time **0/9**. Reading: the 1 kg task is harder (friction 4.5 N, the
  plan's pusher force +-10 N) and the model mismatch costs 3/9; n = 9 is small (C seed 1 0/3, seed 2 3/3).
  Failure mechanism (C s1): position reached early (2.3 cm at 11.5 s), yaw error ~pi; turning the T by 180 deg
  walks it toward the workspace edge (x 0.70 / 0.80) with a 2-3 s reposition after every 0.3-0.5 rad.
  Async: Python loops are 65-145 ms (their C++ ~70 ms at 14 Hz, 5 threads). Bug found (mine): with --async /
  --latency >= period the pending plan was overwritten by the next solve before it was applied (fixed before
  these async numbers). **Next:** parallel sample solves (5 processes) to reach their 14 Hz for --async;
  bigger n (10 seeds); the paper's goal distribution instead of uniform yaw +-pi.
- **2026-11-03 MuJoCo FR3 + Push Anything sampling C3+ (`mujoco_push/`, docs/MUJOCO_C3PLUS.md): runs end to end;
  first benchmark below the paper.** Python port of the dairlib `push_anything_dev` controller: Anitescu LCS
  (n_x 19, n_lam 16 [corrected 2026-11-04, was "20"]), C3+ (3 ADMM + final QP), PD-rollout sample cost, C3/repos hysteresis, PWL repositioning,
  OSC on the torque-controlled Menagerie FR3. Checks `test_lcs_c3.py` 4/4 (LCS = nonlinear step 6e-17; resting box
  0 drift; push below mu m g sticks, above slides). Tight tolerance (2 cm / 0.1 rad), 60 s timeout, lockstep:
  T 5/9 (successes 16-46 s, paper Push-T mean 26.9 s), rect 2/3, cylinder 0/3 (yaw goal on a symmetric object, a
  bad test: needs position-only goals). Timeouts mostly end within 2.6 cm but 0.2-2.2 rad off. Mechanism (from the
  logs): 59-71 % of loops are in reposition mode. A C3 burst turns the object by 0.3-0.4 rad, then the 16-loop
  50 % progress rule or a cheaper sample triggers a 2-3 s lift-move-lower. Loop 91-105 ms wall (5-6 C3+ solves at
  ~13 ms + rollouts), i.e. ~0.7x real time at the 0.07 s period. **Next:** position-only goals for symmetric objects;
  ablate the progress rule (16 loops / 50 %) and repos speed one at a time on T seeds 0-2; latency (`--latency
  0.07`); model mismatch (`--plan-mu-ground`); scale_lcs.
- **2026-11-02 NEXT ROBOT SESSION checklist (PC shut down; user runs every robot command):** (1) `touch --reps 3`
  (book / box 3-5 cm under the fingertips). (2) `armid --chirp-axes z --frozen` (z chirps 2-6 Hz; the arm model
  failed z at 3-5 Hz). (3) j1 nullspace drift (0 -> 0.25 rad over the hand-eye run; damping only): watch it, small
  nullspace stiffness toward the start posture needs a sim check first. (4) Camera step 4b (hole vs board) + closer
  hand-eye views. (5) `scripts/real/mpc_free_space_session.sh push --push-ctrl ci --ci-cores 3 --push-iters 1
  --push-height 0.025`: **fake-robot tested only**, a function test (expected gain ~0.4 mm < camera 1.36 mm rms);
  watch "solve ms" (> 300 ms = past the tested latency). ZED external tracking: **pending the user's decision (park
  it vs set it up)**; if set up: model (2 / 2i / X / Mini) for the SDK (libs missing here), side mount, calibrate
  against the wrist camera's own cube look before each push (needs bias <= ~0.5 mm, entry 2026-10-30 22:00).
- **Stage A reference for stage B (paused at shutdown 2026-11-02, nothing running): official baseline = held-out
  72/126 = 57.1 %, 3 repeats pooled** (entry "2026-10-30 01:33, OFFICIAL STAGE A BASELINE": per-set table and per-seed
  tiers, 21 always OK / 14 never / 7 mixed). Compare stage B per seed over >= 3 repeats, not against the single 24/42.
  Runs: `~/ci_mpc_runs/stageA/{clean2,clean2_r2,clean2_r3}`. No stage A work pending.
- **2026-10-30 LCS / C3 sandbox (learning tool, docs/lcs_sandbox_plan.md): 1D step done, checks 4/4 (+2 pending 2D).**
  Browser lessons: https://claude.ai/artifact/9RYrwH9cQ7WVimGTgGzz2W (`web/lcs_sandbox/`); Python GUI
  `~/ci_mpc_viz_venv/bin/python scripts/lcs_sandbox.py`. **State 2026-11-02 (paused for shutdown):** 7 lessons published (artifact v5: push, LCS, C3, projection with 6 solver setups, pin insertion + r_comp, wrong model, all knobs); C3+ ours vs Push Anything settings compared (log 2026-11-01 19:20, driver = rho0). **Next:** (1) add that table to the projection lesson; (2) peg: hole-position estimate updated from contact, then rebuild the LCS (r_comp can't fix geometry); (3) 2D tipping step of the plan (user's go needed).
- **2026-10-30 23:05 push CI-MPC delay compensation (--delay-comp 1, 0.1 s latency, full grid): LOSES everywhere,
  stays off.** |lat| med / p90 / fails, off -> on: ci_true 0.95 / 3.03 / 1 -> 1.51 / 4.62 / 16; ci_cam bias 0 0.82 /
  2.89 / 0 -> 1.32 / 4.22 / 6; ci_obs 1.35 / 3.14 / 0 -> 1.69 / 3.73 / 0. Mechanism (likely, not isolated): the
  prediction is one quasi-static planner-model step under the running plan's set-point, so the planner's own model
  error (c, mu, smoothing vs the truth) enters the start state, and the plan starts from the predicted pusher
  position rather than the measured one (offset at k = 0). Latency is better left uncompensated at 0.1 s.
- **2026-10-30 22:00 push CI-MPC at the robot's ~0.1 s solve latency (full grid, 405, after the robustness fixes
  c767db1): ZED tracking needs a calibration bias <= ~0.5 mm vs the wrist camera to beat looking once.** |lat| med /
  p90 / fails: ci_cam bias 0 0.82 / 2.89 / 0; bias 0.5 mm 1.02 / 2.68 / 0; bias 1 mm 1.38 / 3.12 / 0 (= ci_obs 1.35 /
  3.14); ci_true 0.95 / 3.03 / 1 (0.45 at latency 0: latency hurts tracked control most; the camera's smoothed,
  model-consistent estimate beats the raw true state here); line 1.81 / 3.70. Before the fixes ci_cam had 4-7 / 405
  divergences: the observer's Newton (track) ran off to 1e12 m after a 10 mm / 0.2 s catch-up move and the plan
  followed it (truth blew up once). Fixes: track falls back to sticking (box += pusher displacement) when it moves the
  box more than the pusher + 1 mm or turns > 0.1 rad or goes non-finite (the robot's solver process gets it too); ci_cam
  frame gate 5 mm / 10 deg and no correction into the pusher; yaw mod 90 in the cost and the estimate (a square box;
  correct but not the cause: I misread the trace's mrad as deg). Delay compensation: tried, loses (entry 23:05).
- **2026-10-30 19:30 push CI-MPC solve 2x faster (9ccd010: 180 -> 91 ms at H 10, no np.r_ in the plant inner loop
  + batched finite-difference Jacobians, residual_b = residual to 6e-15); full grid identical to the old solver
  (ci_obs lat 0: 1.88 / 1.49 / 3.33 both). Latency / rate-limit ablation, one lever at a time (ci_obs, 405, |lat| med /
  p90): latency 0 1.49 / 3.33; 0.1 s 1.35 / 3.14 (vs line better 83 % / worse 5 %, -0.37 mm); 0.2 s 1.66 / 3.38; 0.3 s
  1.51 / 4.12; --v-max 0.05 changes nothing at 0 / 0.1 / 0.2 s (never binds in the offline plant).** Latency is not
  monotone in the median (0.1 s best, a point, not a trend; same pattern as the horizon sweep); the tail only
  degrades at 0.3 s. Robot: the faster solver should land near 0.1 s (fake-robot solves were 194 ms with the old one);
  keep --ci-v-max as a safety limit only. Earlier "0.2 s halves the gain" stands for 0.2 s, not as a trend.
- **2026-10-30 17:25 push CI-MPC on the robot: `arm_id_real.py push --push-ctrl ci` ready (2350d79, fake-robot
  smoke test only); with the robot's solve latency the camera-once version is ~ the line offline (score 2.03-2.11 vs
  2.09).** Robot side: push_ci_server.py (CI-MPC + plant observer in a serial solver process, length-prefixed
  pickles on stdin/stdout; the sender has no `__main__` guard, so no multiprocessing), 50 Hz TCP samples in, a plan
  out every 0.2 s; creep until model gap < 1 mm; set-point rate limit --ci-v-max 0.05 m/s; aborts: set-point > 15 mm
  off the push line, plan > 1 s old, no plan 1 s after contact, solver died. Smoke-test bugs (fake robot + fake
  camera, cores 12-15): (1) the solver's multi-threaded BLAS on shared cores cut the sender to 170 Hz (gaps 80-100 ms)
  -> BLAS 1 thread + `--ci-cores` pinning (sender on 12, solver on 13: 500 Hz, max gap 3.1 ms; stage2 under the
  same load 9.97 ms); (2) set-point held while waiting for the late first plan, then a 12 mm time-indexed jump ->
  creep until the first plan + the rate limit. Solves on the box: median 194 ms, max 380. Offline twin got
  `--solve-latency` / `--v-max` (a295a01; two of my harness bugs on the way: pending plan overwritten by the next
  solve when latency >= period, fixed by a serial solver). Full grid (405), ci_obs |lat| med / p90, per-case vs line
  better / worse: latency 0 1.49 / 3.33, 63 % / 7 %; **0.2 s + 0.05 m/s 1.66 / 3.38, 58 % / 17 %**; 0.3 s 1.51 / 4.12
  (along 0.61, tail worse than the line); line 1.81 / 3.70. Reading: the camera-once CI-MPC gain (0.3 mm at best)
  halves at the robot's latency and its tail degrades past 0.2 s; a real-cube run of it is a function test, not a
  precision test (camera chain 1.36 mm rms). The gain needs in-push tracking (ci_true 0.45 mm; ZED ci_cam ≤ 0.7 mm
  with a calibrated bias). Robot command (user runs it): `scripts/real/mpc_free_space_session.sh push --push-ctrl ci
  --ci-cores 3 --push-iters 1 --push-height 0.025`; watch the "solve ms" line (> 300 ms = past the tested latency).
- **2026-10-30 14:35 push CI-MPC ci_cam full grid (405): an external camera (ZED) recovers the in-push-tracking
  gain only if its calibration bias vs the wrist camera is well under 1 mm; the bias is the floor, not noise / rate.**
  |lat| med / p90 / fails: true 0.45 / 2.81 / 1; **cam bias 0, noise 0.5 mm 0.58 / 2.97 / 0; cam bias 0 (1 mm noise)
  0.70 / 2.71 / 1**; cam base (1 mm bias std) 1.19 / 2.82 / 1; gain 0.1 1.19 / 3.17; noise 0.5 mm (1 mm bias) 1.36 /
  3.17 / 3; bias 2 mm 1.29 / 3.26 / **87**; delay 0.2 s 1.81 / 4.48 / 2 (= line); ci_obs 1.49 / 3.48; line 1.81 / 3.70.
  Mechanism: the bias is drawn per look seed (3 draws, x/y per 1 mm std: s0 0.1/-0.5, s1 -1.3/0.9, s2 -2.4/1.8);
  the final lateral error tracks the x bias (cam base |lat| per seed 0.72 / 1.35 / 1.41; gain 0.1 0.47 / 1.23 /
  1.84; with bias 0 flat 0.75 / 0.56 / 0.77): a tracked box offset by the bias is steered to a target offset by it.
  Large bias breaks the loop: all 87 bias-2 failures are seed 2 (bias -4.9 / +3.6 mm), +11 mm along overshoot,
  estimate 7.5 mm off (observer contact model vs camera fight). Delay 0.2 s loses everything at every seed: keep
  the ZED pipeline <= 0.1 s (SDK direct, not via ROS). Robot implications: calibrate the ZED against the wrist
  camera's own cube look right before each push (removes the relative bias directly), not only through the
  checkerboard + hand-eye chain (1.36 mm rms); add a camera-vs-observer gate so a biased camera cannot drag the
  estimate into the box. Note: the `obs_base ci_true` row in full_cam's summary is the stale pre-fix ci_true data.
- **2026-10-30 11:15 push CI-MPC ci_cam (external camera) on mid (16): too noisy to rank; gain 1 fails 16/16.**
  score / |lat| med / p90 (base = 30 Hz, 0.1 s delay, 1 mm / 1 deg noise, 1 mm bias, gain 0.3): base 2.16 / 1.21 /
  4.13; gain 0.1 0.82 / 0.38 / 2.67; noise 0.5 mm 0.92 / 0.14 / 1.76 (1 fail); delay 0.05 s 1.22 / 0.37; bias 0 1.22 /
  0.39; bias 2 mm 1.36 / 0.43; 10 Hz 1.36 / 0.88; delay 0.2 s 1.81 / 0.99; noise 2 mm 1.93 / 1.12; skin 1.25 1.35 /
  0.85; gain 1 (full innovation each frame) fails all 16. vs ci_obs 1.37 / 1.04, ci_true 1.02 / 0.41, line 1.81 /
  1.53. Non-monotone in bias (0 / 1 / 2 mm: 0.39 / 1.21 / 0.43) = per-config random draws dominate at n 16, so
  running the full grid (`~/ci_mpc_runs/push_ci/full_cam`, cam_full.log): base, gain 0.1, noise 0.5, delay 0.2, bias 2.
- **2026-10-30 10:45 push CI-MPC ci_true full grid (405): |lat| median 0.45 mm vs line 1.81 (4x), but the tail
  barely moves (p90 2.81 vs 3.70 mm; the yawed starts).** score / fails / |along| / |lat| med / p90: base (skin 0.75)
  1.29 / 1 / 0.84 / 0.45 / 2.81; skin 1.25 1.39 / 0 / 0.48 / 0.91 / 3.35; skin 1.75 0.81 / 0 / 0.26 / 0.55 / 3.75; line
  2.09 / 0 / 0.28 / 1.81 / 3.70. The mid grid's 10x (0.16 mm) did not hold. Skin is non-monotone in |lat| (0.45 /
  0.91 / 0.55) and the force-matched 1.75 mm loses at mu 0.5 (|lat| 1.17 vs 0.34 base): keep skin 0.75 mm. By yaw0
  (-10 / -5 / 0 / 5 / 10 deg) base |lat| med 0.38 / 0.51 / 0.16 / 1.19 / 0.64 vs line 3.29 / 1.97 / 0.20 / 1.52 / 2.85.
  Next running (cores 12-15): `ci_cam` (new, 1f1bab8: external camera e.g. ZED during the push; rate / delay / noise /
  calibration bias / gain) one lever at a time on mid (`~/ci_mpc_runs/push_ci/mid_cam`, log cam.log). Robot plan
  (user, 2026-10-30): wrist Gemini (look + final measurement + calibrate the ZED from the shared checkerboard) +
  fixed external ZED tracking the cube in the push. ZED SDK libs are missing on this PC (pyzed present, no
  libsl_zed.so); model / mount pending from the user.
- **2026-10-30 ~09:25 push CI-MPC: "ci_true fails" was a harness bug (mine), retracted. With it fixed, CI-MPC on
  the true box state is far better laterally than the line (mid grid; full grid above: 4x in the median).** `push_ci_offline.py` handed `ci_true` the box's
  *initial* pose (`s_true`, never updated) every solve, so it planned against a frozen box at the start; the
  "inconsistent soft-contact model" explanation of 22:44 was wrong. Now `z[2:]` (truth state). Mid grid (16
  scenarios), ci_true: base (eps 0.5 / skin 0.75 mm) 1.02 score, |lat| med 0.41 mm, p90 2.80; H15 0.94 / 0.22 / 0.67;
  skin 1.25 mm 0.45 / 0.17 / 0.80; skin 1.75 mm 0.39 / 0.16 / 3.40; line 1.81 / 1.53 / 2.98; 0 failures each.
  Side finding, the contact skin: at a steady truth push (f_max 0.5 N) the planner model with skin 0.75 mm reads
  3.5 N of contact force (7x) and predicts the box 1 mm ahead per 0.1 s; skin 1.75 mm matches the truth force
  (bisection; 1.73-1.79 mm for f_max 0.3-1.0; eps 1 mm needs 4.4 mm) and the open-loop prediction is then exact
  (2.00 / 4.00 mm vs truth 2.01 / 4.02). The skin helps ci_true but **hurts ci_obs** (mid: 1.75 mm 2.39, 1.25 mm 2.69
  vs base 1.37): the observer keeps the planner self-consistent whatever the skin; then the skin only changes the
  stand-off the plan keeps. So the robot's camera-once ci_obs keeps skin 0.75 mm; skin 1.25-1.75 mm goes with in-push
  tracking. **Meaning for the robot:** the big gain needs the box tracked during the push (an external camera; the
  wrist camera cannot see it), ~0.2 vs ~1.5 mm lateral; camera-once ci_obs gives only ~0.2 mm over the line. Running:
  ci_true base / skin 1.75 / skin 1.25 on the full grid (`~/ci_mpc_runs/push_ci/full_true`, log true_full.log).
- **2026-10-30 push CI-MPC full-grid horizon check (405 scenarios, ci_obs): every horizon beats the line; H15's
  extra gain is an isolated point.** Score / median abs lat / per-case abs lat vs line (better / worse, median diff):
  H10 1.87 / 1.49 mm / 61 % / 8 %, -0.18 mm; H12 1.92 / 1.54 / 74 % / 7 %, -0.22; H15 1.45 / 1.21 / 67 % / 18 %, -0.37;
  H18 2.01 / 1.57 / 61 % / 17 %, -0.18; line 2.09 / 1.81. Reading: the CI-MPC gain over the straight push is robust
  across H 10-18 (0.18-0.22 mm median, rarely worse at H10 / H12); H15's 0.37 mm is not supported by its neighbours.
  Default for the robot: H10 (~150 ms solves, the only horizon near the 0.2 s period). ci_true still fails.
- **2026-10-29 ~23:15 push CI-MPC horizon sweep (16 scenarios, ci_obs score): H 6 1.34, 10 1.37, 12 1.65, 15 0.87,
  18 1.50, 20 2.01, 25 1.96 (line 1.81). Not smooth: H15 is an isolated dip, its neighbours are worse than H10** ->
  the outcome is sensitive to optimizer details; the H15 full-grid win (1.45 vs 1.87) is not yet a robust optimum.
  Running (cores 12-15): H12 / H18 on the full grid (`~/ci_mpc_runs/push_ci/hfull.sh`, log hfull.log, summary
  full_summary_H.txt). Solve ms median: H12 599, H15 641, H18 399, H20 453, H25 549 (all > the 0.2 s period).
- **2026-10-29 22:44 push CI-MPC overnight queue DONE: ci_obs beats the straight line offline; ci_true fails.**
  Full grid (405 scenarios: c 0.02/0.028/0.035, mu 0.2/0.3/0.5, f_max 0.3/0.5/1.0, yaw0 -10..10 deg, 3 look seeds),
  0 failures for line / ci_obs:

  | controller | score | median abs along | median abs lat | p90 abs lat | median abs yaw |
  |---|---|---|---|---|---|
  | line (robot) | 2.09 | 0.28 mm | 1.81 mm | 3.70 mm | 0.13 deg |
  | ci_obs base (H 10) | 1.87 | 0.38 | 1.49 | 3.48 | 0.11 |
  | **ci_obs H 15** | **1.45** | 0.24 | **1.21** | **3.14** | 0.26 |
  | ci_obs eps 1 mm | 2.59 | 0.82 | 1.77 | 4.27 | 0.31 |

  H15 vs line per scenario: |lat| better in 67 %, worse in 18 %, median -0.37 mm. **The gain is all in the yawed
  starts** (|lat| med at yaw0 -10 / -5 / 0 / 5 / 10 deg: 2.52 / 1.18 / 0.25 / 0.72 / 2.18 vs line 3.29 / 1.97 / 0.20 /
  1.52 / 2.85): the plan uses the contact model to steer out the lateral drift that the flush-turning box causes;
  at 0 deg the two are equal. Phase 1 (16 scenarios, one lever at a time, ci_obs score): H15 0.87 < eps1 1.34 = H6
  1.34 < base 1.37 < nom0 1.42 < lm6 1.52 < sp01 1.60 < rate01 1.74 < th1 1.77 < speed1 1.90 < gap3 2.03 < nom1 = gap0
  2.08 < eps2 3.14 (1 failure); line 1.81. Horizon is the lever (6 -> 10 -> 15 monotone so far: sweep 20 / 25 next,
  non-monotone rule). **ci_true fails in 403-405 / 405** in every config (true state handed to a soft-contact
  planner: inconsistent with its own model each solve; the observer keeps the planner self-consistent).
  Unresolved; also the truth plant's box jumps under lateral sliding. Caveats: H15 solves take 630 ms median
  (base ~150 ms), too slow for a 0.2 s replanning period on the robot without a separate process / fewer iterations;
  observer error at the end 2.5 mm median (3.8 p90); truth = the same model family (sharp contact), not Isaac.
  Next: H 20 / 25 + solve-time cut (warm-start / fewer LM iterations) offline; then an Isaac push check (ask src-5a
  for a slot) before the real cube.
- **2026-10-29 evening: pushing CI-MPC (stage-B style) offline, overnight ablation queue running (9278029).**
  `ci_mpc_planner/push_ci_mpc.py`: planar plant (box = rounded-square SDF, pusher = closed-finger outline points;
  softplus normal force + regularized friction, ellipsoidal limit surface ground friction, arm stiction band),
  quasi-static step by damped Newton, step gradients by the implicit function theorem (Jacobian = brute force to
  2e-4), LM over 10 absolute set-points (dt 0.1 s), observer = the box equation driven by the measured pusher.
  `scripts/push_ci_offline.py`: truth = the same plant with sharp contact (eps 0.05 mm, substeps <= 0.5 mm) and other
  c / mu / f_max / initial yaw; first look noise 1 mm / 1 deg; controllers `line` (what ran on the robot),
  `ci_obs` (robot-feasible), `ci_true` (true box state, upper bound). Bugs found on the way (each with mechanism):
  1. rate relative to the reference step stalled the catch-up once the reference was held (box 95 of 100 mm) ->
     plain damping + speed hinge (3 cm/s); 2. without a contact prior the cost is flat once the box is on the
     reference: LM wandered off the face (retreat, sideways jumps, contact lost, no gradient) -> w_nom (pusher to the
     face-centre contact point) + gap hinge + face hinge; 3. planning smoothing pushes from 1-2 mm before touch ->
     `skin` offset calibrated so the force at zero gap = f_max (eps 0.5 / 1 / 2 mm -> skin 0.75 / 2.25 / 5.9 mm);
     4. the sharp truth plant diverged on 10 mm set-point jumps -> substeps; 5. sim-script gating (observer ran before
     contact, the MPC never started). **State at launch, 5 deg case:** ci_obs along -0.1..-0.3 mm, lateral -1.4..-2.5,
     yaw <= 0.9 deg (= line: 0.2 / -1.9); **ci_true still stalls 18-22 mm short** (lateral wandering, contact lost
     with a 7.5 mm gap; the truth plant may also jump the box under lateral sliding: unresolved). Small grid: ci_obs
     score 1.32 vs line 1.18 (median |along| + |lat|): **no advantage over the straight line yet.**
  Queue (cores 12-15, nice 10, src-5a slot): `setsid nohup scripts/queue_push_ci.sh ~/ci_mpc_runs/push_ci >
  ~/ci_mpc_runs/push_ci.log 2>&1 < /dev/null &` (resumable). Phase 1: 14 configs one lever at a time (smoothing,
  w_nom, w_gap, w_rate, w_speed, lm_iters, H, w_th, solve period) x 16 scenarios x ci_obs / ci_true + line; phase 2:
  405-scenario grid for line, base, 2 best. Read: `python3 scripts/push_ci_summary.py ~/ci_mpc_runs/push_ci/{mid,full}`.
- **Next robot session TODO (2026-10-29, robot + src-5a):** (1) `touch --reps 3` (not run; book / box 3-5 cm under
  the fingertips). (2) src-d9: `armid` rerun with z chirps 2-6 Hz (the arm model failed z at 3-5 Hz). (3) Nullspace
  drift: j1 0.00 -> 0.25 rad, j7 +0.15 over the hand-eye run (damping only); consider a small nullspace stiffness
  toward the start posture (controller change: sim check first). (4) Camera step 4b (hole vs board) + closer
  hand-eye viewpoints. (5) CI-MPC push on the real cube once the offline eval supports it. Coordinate with src-5a.
  Tonight's slots (src-5a): robot / push CI-MPC offline = cores 12-15 CPU only; stage A (src-29) 16-31, 2 Isaac,
  domains 66/76; stage B (src-d9) 0-11, 1 Isaac, 160/180; machine cap 3 Isaac.
- **2026-10-29 18:15 real FR3: SECOND CUBE PUSH with the fixes (55471aa; push_1815, `push --push-iters 1
  --push-height 0.025`, user ran it): moved 100.2 mm along +y (target 100), lateral 2.5 mm, yaw 1.7 deg.** TCP stayed on
  the line (x 0.4271 -> 0.4270, min 0.4264; was 7.3 mm drift), TCP 25 mm above the table (user: no need to go lower;
  contact on the upper half of the face, tipping needs mu h > a/2 = 83 mm). Push force F_ext y 1.8-1.9 N. Max cmd
  gap 23.6 ms. The 2.5 mm lateral is at the camera chain's error (1.36 mm rms, 2.1 mm between the two home views).
  Machine load 5.0 at the start (other sessions busy during the robot session). **Robot session 2026-10-29 ended**
  (touch --reps 3 not run). Next (user): CI-MPC for this push (`ci_mpc_planner/push_ci_mpc.py`, offline first).
- **2026-10-29 18:05 real FR3: FIRST CUBE PUSH (push_1805, `push --push-iters 1`, user ran it): cube moved 101.2 mm
  along +y (target 100), lateral -4.8 mm, yaw -0.2 deg** (corrected; printed 96.9 / 4.8 mm: after the push a side
  face is visible -> outline 57.7 x 52 mm, centre biased toward the camera; far-edge centre = edge away from the
  camera - a/2 fixes it, look 0 unchanged 0.9 mm). Gripper closed fine (first GRIPPER=1 use). Push force F_ext y
  1.8-2.0 N, z 26 mm +-0.3, no abort / reflex, max cmd gap 29 ms. **Lateral mechanism:** the TCP drifted 7.3 mm in -x
  during the push (0.4213 -> 0.4140) and dragged the cube: every solve restarts the plan from the measured (kinematic)
  state incl. its lateral lag, so the command follows the arm's own tangential lag (positive feedback, nothing
  anchors the line). Fix: lateral from the reference, only progress measured. Not CI-MPC: stage-2 LTV MPC (fixed
  sticking mode, OSQP) reduced to a speed profile on a kinematic state. User: next = real CI-MPC for this push.
- **2026-10-29 ~18:10 real FR3: first cube push prepared (user: red 5 cm cube under home, push 10 cm +y with the closed
  gripper), not run yet; `touch --reps 3` skipped for now (user switched to the cube).** Code a2fbee5:
  `mpc_free_space_session.sh push` (camera + GRIPPER=1, gripper closed via /franka_gripper/move) -> `arm_id_real.py
  push`. Look from home: red mask (compact blob; the red ring at the table edge is rejected), contour rays cut with
  the plane table + 5 cm (depth on the red top is too noisy: 0.44-0.53 m on a flat face, height read 6.7-10 cm).
  First look 2026-10-29: cube (0.421-0.425, 0.044-0.045), yaw ~0.4 deg, top 52 x 50 mm; static looks repeat to
  0.2-0.7 mm. Push: TCP (fingertip end) 13 mm above the table, outer finger face (--pusher-half 10 mm, estimated)
  on the -y face, 2 cm pre-contact, stage-2 PushingMpc (line contact: v_t pinned, horizon 30) on a kinematic slider
  state (the wrist camera cannot see the cube at push height); look again, correction push if > 3 mm short.
  Smoke tests (IK fake robot + real camera): first version drifted 14.5 mm laterally (point-contact rotation
  fed back through the fixed-yaw kinematic state) -> fixed (< 1 mm); 110 ms import gap -> fixed; max gap 34 ms.
  Camera on a USB 2 cable: 1280x800 colour only at 10 fps (CAM_FPS=10); back on USB 3 now.
- **2026-10-29 17:38 real FR3: wrist-camera hand-eye calibration (stage A step 4a) done; step 4b (hole) open.**
  Camera = Orbbec Gemini 305 (USB 3, fw 1.0.70). apt `ros-humble-orbbec-camera` 2.9.3 is broken on the ROS mirror
  (index lists a .deb that 404s), so OrbbecSDK_ROS2 v2-main (2.10.6) is built from source in `~/orbbec_ws`
  (`gemini_301_series.launch.py`; udev rules installed). Code c31b37b: `mpc_free_space_session.sh handeye` (driver
  1280x800 colour, no depth; 22 static poses around home: +-5 cm, tilts 0.2-0.25 rad, rz +-0.4 rad, combos; 1 s
  settle, image + q) and `handeye_calib.py` (8x11 inner corners / 30 mm, PnP, calibrateHandEye x5, board-in-base
  spread; `--selftest` synthetic 0.6 mm). Run ~/ci_mpc_runs/real/mpc_free/handeye_1737/handeye (handeye.json).
  - 22/22 boards detected; PnP reprojection 0.10 px median with the factory intrinsics (own calibrateCamera 0.076 px,
    fx 616.7 vs factory 613.4 = 0.5 %); factory intrinsics kept (spread 1.36 vs 1.41 mm with own).
  - **EE-T-cam** (EE = Desk profile frame; Horaud, all 5 methods within 1 mm): t = (55.8, -9.9, -81.6) mm, camera x/y
    rotated 90 deg about EE z.
  - **Geometric error of the chain** (board pose in base from every image, camera ~0.59 m above the board): corner
    rms **1.36 mm**, max 3.05 mm; board centre std x/y/z 0.84 / 0.94 / 0.45 mm (range 3.1 / 4.4 / 2.0 mm); rotation max
    6.3 mrad. Per image 0.25-2.74 mm, largest at the 0.25 rad tilts (img 19/20). Within stage A's assumed 2 mm hole
    error as 1 sigma, but max-case ~3-4 mm at 0.6 m. Next: closer viewpoints (error scales with distance), 4b hole.
  - **Nullspace drift seen:** start vs end at home (same set-point): j1 0.001 -> 0.247 rad, j7 0.786 -> 0.931 (the
    elbow jumped at the first combined pose and stayed: nullspace damping only, no stiffness), EE orientation 11 mrad
    off the set-point (rot. K 130 / 45). FK accounts for it, but the two home images disagree by 2.1 mm in the base
    frame = configuration-dependent kinematic / camera-mount error; it is in the spread above.
  Next: `touch --reps 3` (book / box 3-5 cm under the fingertips), then the robot session ends.
- **2026-10-29 17:18 real FR3, resumed robot session: stage A in-motion tare closed-loop check PASSED (src-35).**
  `mpc_free_space_session.sh approach --tare-after 0.01 --threshold 1.5`; logs ~/ci_mpc_runs/real/mpc_free/approach_1718,
  session_20261029_171838 (robot_state.npz). 15 free-air descents (4 cm, smooth approach, caps 20 / 10 / 5 mm/s x 5),
  live detector on: **0/15 stops, 0/15 offline triggers on O_F_ext_hat_K, 0/13 on the observer** (vs 15/15 with the top
  tare, approach_1649). Live tare (Fz50 at 10 mm descended) 0.48-0.72 N, first descent 1.27 N. Peak 50 ms -Fz over the
  tare: median 0.71 / 0.59 / 0.54 N at 20 / 10 / 5 mm/s, **worst 0.78 N (20 mm/s) = 1.9x margin to 1.5 N** (src-35
  predicted worst 0.59 N / 2.5x; the 20 mm/s cap is the tight one). Observer: 2 descents (20 mm/s rep 1, 5 mm/s rep 4)
  have no observer samples in the window (topic gaps; 86k observer vs 195k robot states), not a detector issue. No
  reflex, no aborts, 1 'no MPC command' (end). Next: user chose the camera calibration (step 4a, Gemini 305, 9x12
  checkerboard 30 mm under home) before `touch --reps 3`.
- **2026-10-29 16:30-17:00 real FR3 session (src-54), PC shut down mid-session.** Logs: ~/ci_mpc_runs/real/mpc_free/
  {test_1630,test_1633,armid_1639,approach_1646,approach_1649}, session_20261029_* (robot_state.npz each),
  ~/ci_mpc_runs/real/breakaway/probe_1655, ~/ci_mpc_runs/real/session_20261029_163507 (hold + nudges).
  1. Hybrid default, first run: hand held (0.24 mm) but the elbow swung at 1.7 Hz, j1/j3 12 mrad p2p (yesterday's
     10 holds with none / velocity 0.75: 0.0). Mechanism: no nullspace stiffness/damping on the robot, joint friction
     had held the nullspace; hybrid cancels it moving and at rest. **Fix: nullspace_damping 2.0** (controller 0bdcaf1,
     real_robot_controllers.yaml): j1/j3 0.02 mrad, hold drift 0.01 mm / 0.03 mrad.
  2. Hold + nudges (pushes 1-8 cm, force clamp 18 N/axis): returns to 0.1-0.6 mm, no ringing (0.004 rad/s 1 s after
     release), no reflex; elbow stays where pushed (damping only). Controller observer reads -2.2 N x at rest (side
     model, first robot run): compare with O_F_ext_hat_K offline.
  3. B2 arm data (src-f1 fits it): armid_1639, 6 axes steps + sines 0.3-5 Hz. Translation: steps 0.2-0.5 mm short
     (no integral), t_1mm 0.20-0.33 s; sine gain 1.00 at 0.3 Hz, 0.69/0.77/0.91 (x/y/z) at 5 Hz. Sender GC stalls
     23-151 ms (mask; fixed 591eacd: gc off).
  4. Stage A detector false-trigger test (approach_1649; approach_1646 aborted on a script bug, fixed): **15/15 false
     triggers** in free air, both O_F_ext_hat_K and the observer. -Fz over a top tare: +3.0-3.75 N while descending at
     5/10/20 mm/s, stays at rest after the stop, flips back going up = held/kinetic joint friction (~+-1.7 N) flipping
     with the motion direction. src-35: plateau reached after 5-9 mm; tare after >= 10 mm + 1.5 N threshold has ~2.5x
     margin (worst 0.59 N); later probe presses need a lift-and-descend or a sign(dq) friction correction.
  5. Breakaway at the probe pose with hybrid (probe_1655): median x 0.90, y 0.74, z 0.64 N, rx 0.63, ry 0.35 Nm
     (= yesterday's coulomb 0.5: 0.84/0.66/0.61/0.67/0.39; none: 1.37/0.86/1.15/1.24/0.68).
  **Left (scripts ready, not run):** `mpc_free_space_session.sh approach --tare-after 0.01 --threshold 1.5` (src-35's
  closed-loop check, live detector stops the descent; 5cc9e9f) and `mpc_free_space_session.sh touch --reps 3` (book /
  box 3-5 cm under the fingertips: live detection, presses 0/1/2/3/0 N, first-touch peak; 902eaa8). Both smoke-tested
  on a fake robot only. Then the camera (step 4 below) and grasp items, which need hardware.
- **2026-11-01 15:00, stage B: B2a CLOSED (stop rule; entry "B2a CLOSED").** Nothing running, slot free. Next for
  stage B: the arm model. (1) Next robot session: `mpc_free_space_session.sh armid --chirp-axes z`, then
  `scripts/real/arm_model_fit.py <run> --frozen ~/ci_mpc_runs/real/mpc_free/armid_1639/arm_model/arm_model_fit2_arm.json`.
  (2) If z still fails at 3–5 Hz: the 7-DOF joint-space replica. B2a resumes only on a new user decision.
  Open for the user (2026-11-02 shutdown): stage B's next step while B2a waits: (a) wait for the robot session,
  (b) 7-DOF replica arm model for the Isaac arm + re-score b2a3-5 as a diagnostic (src-5a recommends), (c) B2 closed
  loop vs the stage A 72/126 baseline.
- **2026-10-29 18:22, stage B running (user approved; slot cores 0-11, 1 Isaac):** item 1 dev check PID 40209
  (core 11, log `~/ci_mpc_runs/b2a3v3dev/dev_check.log`), item 2 `b2a3_log.sh` PID 40208 (CORES=0-10, domain 160,
  log `~/ci_mpc_runs/b2a3_log.log`; the shutdown's partial factory_4 moved to `~/ci_mpc_runs/b2a3_factory_4_partial_shutdown`).
  **Items 1 and 3 done: dev check PASS; fresh scoring FAILS as registered (entry 18:45). Item 4 done 21:27:
  push-stop 0.5 mm has no effect, keep 1.0 mm (entry 21:27).** Nothing of stage B running.
  Item 3 after both; item 4 with CORES=0-11 only after item 2 exits (3 Isaac machine cap). If dead: rerun the
  commands below (b2a3_log.sh skips finished episodes; a half-written episode dir must be moved aside first).
  **18:30: item 2 done** (factory_4, dev_5, dev_6 all inserted, trace + peg_truth ok; b2a3 = 6 episodes).
  **Item 4 running:** queue PID 48159 (CORES=0-11, DOM0=180), resumed at velnom H3 00301. Item 1 still running.
- **2026-10-29 16:40, machine shut down after the robot session; CI-MPC stage B (src-f1). Exact restart, from
  `~/franka_ros2_ws/src/ci_mpc`, only when no robot session is running:**
  1. *B2a v3 development check (implicit contact step; pre-registered, PROGRESS "B2a v3"):*
     `~/IsaacLab/.venv/bin/python scripts/b2a2_predict.py --implicit 1 --fit ~/ci_mpc_runs/b1v2/factory_7001 ~/ci_mpc_runs/b1v2/factory_7002 --score ~/ci_mpc_runs/b2a/*`
     (old B2a episodes = development data; CPU only, ~1 h). Gate: the flat-face SDF error ≤ the no-contact error.
     If it fails, fix the step before step 3.
  2. *B2a v3 fresh logging (3 of 6 done: factory_1–3; it skips finished ones):* `scripts/b2a3_log.sh` (1 Isaac,
     ROS domain 160, cores 0–15, ~15 min). It runs `scripts/b2_trace.py` per episode (needs the ROS env, which the
     script sources).
  3. *B2a v3 scoring, once, after 1 and 2:*
     `~/IsaacLab/.venv/bin/python scripts/b2a2_predict.py --implicit 1 --fit ~/ci_mpc_runs/b1v2/factory_7001 ~/ci_mpc_runs/b1v2/factory_7002 --score ~/ci_mpc_runs/b2a3/*`
     Apply metric 1, DM1 / DM2 and the proceed rule as pre-registered. Report to src-5e.
  4. *H1–H3 push-stop (velocity default, 1.0 vs 0.5 mm; frozen 0.5; resumable, partway into the 0.5 mm arm):*
     `ARMS="velnom velnom_ps05" PAR=1 DOM0=180 setsid nohup scripts/queue_heldout_realarm.sh ~/ci_mpc_runs/heldout_pushstop > ~/ci_mpc_runs/heldout_pushstop.log 2>&1 < /dev/null &`
     Then `python3 scripts/heldout_summary.py ~/ci_mpc_runs/heldout_pushstop`, H2 reported separately (src-5e).
  5. *Real-FR3 arm model: DONE 2026-10-29 18:15, fails as registered (entry "real-FR3 arm model").*
     `scripts/real/arm_model_fit.py ~/ci_mpc_runs/real/mpc_free/armid_1639` (one thread, ~5 min; default = fit 2,
     7 armatures). x / y pass gain / phase; sines one-step 0.107 / 0.115 / 0.150 mm vs < 0.1; z under-predicts the
     3–5 Hz resonance. **User decision (2026-10-29 evening, via src-5a): option (b), not accepted, no waiver of the
     < 0.1 mm target.** The next robot session records `mpc_free_space_session.sh armid --chirp-axes z` (armid_1639's
     protocol + a 2–6 Hz z chirp, 2.1 mm at 0.08 m/s, 10 s; smoke-tested on a fake robot). Then re-validate the
     **frozen** fit-2 model, no refit:
     `python3 scripts/real/arm_model_fit.py <new run> --frozen ~/ci_mpc_runs/real/mpc_free/armid_1639/arm_model/arm_model_fit2_arm.json`
     (same targets on the sines; the chirp is reported as its own set). Pass → accept for B2; z still off at 3–5 Hz
     → (c) the 7-DOF replica.

- **Next real FR3 session, add (stage B, 2026-10-29 evening):** `mpc_free_space_session.sh armid --chirp-axes z`
  (~5 min): fresh validation data for the frozen arm model (armid_1639's fit missed the z 3–5 Hz resonance; user
  decision (b), resume item 5 has the scoring command).
- **Next real FR3 session, re-planned around stages A / B (2026-10-29, src-5e for the user).** Announce it to
  src-f1 / src-35 / src-5e first; all sim jobs stop, check the PC is quiet. Every session records robot_state.npz
  (200 Hz). Order:
  1. Safety, hybrid default for the first time: `mpc_free_space_session.sh test`, then `c3_breakaway_session.sh hold`
     + nudge (2-5 mm pushes; a 1 cm push at K 2500 trips cartesian_reflex).
  2. Arm model data for B2 (src-f1): `mpc_free_space_session.sh armid` (~5 min; `scripts/real/arm_id_real.py arm`:
     set-points straight to the controller, no MPC; per axis x y z rx ry rz steps +-1 cm / +-0.05 rad and sines
     0.3-5 Hz capped at 0.08 m/s / 0.4 rad/s; K / D of mpc_real.yaml, integral off; raw.npz has every command +
     robot_state at full rate + the controller observer).
  3. False-trigger test of stage A's contact detection (src-35): `mpc_free_space_session.sh approach` (~3 min;
     descents of 4 cm in free air with the --smooth-approach law at caps 20 / 10 / 5 mm/s, 5 each; the sim detector
     (0.25 s tare, 50 ms mean Fz > 1 N) counted for O_F_ext_hat_K and the controller observer). Smoke-tested offline
     against a fake robot only.
  4. Camera hole accuracy (stage A top priority), user: with a calibration board. 4a hand-eye + intrinsics, then the
     board pose from several arm poses / distances (spread in the base frame = geometric error); 4b the hole part at a
     known offset on the board, detector vs board truth over the same viewpoints; report xy mean / std per distance,
     4a and 4b separately. **Blocked (checked 2026-10-29): no camera on USB, no camera driver for the assumed Gemini
     305 (no OrbbecSDK_ROS2; realsense2_camera installed, ZED SDK broken: libsl_zed.so missing), no hand-eye
     calibration or board files anywhere, no real hole detector (ci_mpc_perception has only the sim box detector).
     OpenCV 4.12 has aruco + calibrateHandEye.** Needs from the user: which camera is on the mount, a board, then the
     software (driver, capture + hand-eye script, hole detector).
  5. Grasp check: in-hand pose repeatable (V-block / fixture or one measurement after the grasp; sim 0.2-0.4 mm off
     centre) + slip under ~3 N presses. Needs the gripper (`GRIPPER=1` loads it in mpc_free_space_session.sh;
     untested), a peg and a flat surface.
  6. Only with a peg-hole fixture (none exists; the NIST board is sim-only): stage A contact runs, v5-clamp likelihood
     (not v3), first-touch + seating peaks logged. Needs the stage A pipeline ported to the robot (not done).
  Dropped: phase-dependent compensation tuning, the real C3 values, search tuning on the robot.
- **2026-10-29: real-robot default = hybrid friction compensation** (user decision; controller 6bcebfa,
  `real_robot_controllers.yaml`: hybrid, 0.75 / rest 0.5, identified Coulomb / viscous, joint torque offsets; Isaac
  default unchanged). Never run on the robot yet: next session starts with `mpc_free_space_session.sh test` + a
  hold nudge test (the default now applies to every real session), then the first contact runs check the 4 N gate
  and in-hand slip (sim: +2 N pre-seat, ~3x slip); over the gate -> friction_scale_rest 0 and report.
  Open caveat: nominal Isaac H2 gear hybrid 5/15 vs velocity 7/15 (+1/-3), so the Isaac default stays velocity; the
  real default stands on realfric (3 reps): H2 10/15 vs no-comp 6/15, H1 -4.9 s, H3 23/36 vs 15/36. The two scenes
  disagree on the gear, so watch the gear task on the robot.
  First touch (top-face grasp-height calibration) with hybrid (src-5e from src-f1's sim logs): nominal scene, the wrist
  has 5.5 N before the observer reads 3.0 N (velocity: 0.06 N wrist / 1.4 N observer), and the height reference ends
  ~0.65 mm higher; on realfric small (+0.66-0.70 vs +0.61-0.97 mm). On the robot: log the first-touch force in the
  first contact runs (robot_state.npz has O_F_ext_hat_K) against the 4 N gate; fallback a slower approach for it.
  Seating force with hybrid (realfric): pre-seat unchanged, 50 ms peak +1-4 N, single-sample seating impact ~16 vs
  9 N. User (2026-10-29, via src-5e): "the 15N should be acceptable and we can add the safety after we have done some
  tests on the real robot." -> keep hybrid; log seating + first-touch peaks in the first contact runs, add extra
  safety (e.g. slower final approach) only after those tests.
  For src-35 (force-estimate fidelity), all sessions now record robot_state.npz (27700c9): (a)
  `c3_breakaway_session.sh probe` (per-axis ramps, static held friction), (b) one press against a scale / a known load
  at a held pose (held vs contact per joint). src-35 from the move logs: tau_J - tau_J_d along sign(dq) while moving
  = -0.73 / -0.77 / -0.75 Nm on j1 / j3 / j4 (Coulomb 0.82 / 0.77 / 0.88), wrist j5-j7 only -0.20..-0.30: the link
  torque sensors sit after the friction, so O_F_ext_hat_K reads the kinetic friction (+1.7 N along v in mpc_free).

- **2026-10-28 evening (real FR3 session done, entry "2026-10-28 (afternoon)"):** free-space MPC works on the robot
  (mpc_real.yaml: K 2500 x3 / 130/130/45, half rotational damping, integral on; steps <= 0.4 mm, circle 1.9 mm;
  with velocity 0.75 friction compensation circle 0.52-0.62 mm). Joint friction identified at 3 poses
  (`ci_mpc_sysid/results/real_fr3_20261028.yaml`); controller takes per-joint friction / offsets / rotational damping
  as parameters (d09356a, pushed). Next: (1) send src-35 the breakaway raw.npz paths (observer vs O_F_ext_hat_K;
  the observer topic published nothing on the robot: check why); (2) phase-dependent compensation (velocity for
  motion, coulomb 0.5 halves the breakaway at rest but wobbles in motion) and the C3 values with it, both through the
  held-out sim set before any default. **Held-out result (src-f1, "2026-10-29 (03:00)", realfric scene, 160 runs):
  hybrid 0.75 / rest 0.5 vs none: H1 15/15 both, 4.9 s faster (p 0.015, same pre-seat force); H2 3/5 vs 1/5; H3 9/12
  vs 6/12 (within H3 noise; 24 more reps pending); cost ~3x in-hand slip (0.32 vs 0.10 mm), higher seating spike.
  Velocity-only (rest 0) in contact: H1 as fast, H3 +0/-2, so the rest part helps in sim. Real C3 values: no gain,
  keep C3 out.** H3 reps 2-3: pooled none 15/36 vs hybrid 23/36 (12 gains / 4 losses,
  sign p 0.077), contact time 40 -> 16 s where both insert, pre-seat force +2.2 N (n.s., trend up); positive on every
  held-out task; D1 no-regression running; default decision with the user. Robot plan: velocity-only in contact until
  the user decides; candidate for the next contact session = hybrid 0.75 / rest 0.5 with a contact-force check
  (seating spike, the 4 N gate); (2b) next robot session, needs a peg + a flat reference: grasp slip under
  ~3 N probe presses (src-35: Isaac slips 2.1 mm up / 3.4 mm along the pads in 40 probes, res.json peg_slip_hand_mm,
  66aa91b): re-touch the reference every N probes, log z (and xy at an edge) drift; no slip on the real hand = sim
  artefact; (3) Isaac scene: real joint friction / armature j7 0.046; (4) J^T check of the
  Cartesian breakaway from the joint values; (5) contact fixture (NIST board) for real contact runs.

- **2026-10-30 01:33, OFFICIAL STAGE A BASELINE (3 repeats pooled; replaces the single 24/42): held-out 72/126 = 57.1 %**
  (per repeat 24 / 25 / 23 of 42; clean2 + `clean2_r2` + `clean2_r3`, same seeds and flags; D1 19/20 single repeat).

  | set | pooled | per condition / assembly (3 repeats each seed) |
  |---|---|---|
  | H1 peg (15 seeds) | **41/45 = 91 %** | friction 0.5 9/9, **friction 1.0 5/9** (s1104 0/3 push timeouts, s1105 2/3), tilt 9/9, grasp offset 9/9, hole elsewhere 9/9 |
  | H2 gear (5) | **3/15 = 20 %** | s1202 3/3, s1201 / 1203 / 1204 / 1205 0/3 |
  | H3 AutoMate (12) | **15/36 = 42 %** | 3/3: 00016 00021 00499 00700; 1/3: 00301 00638 01041; 0/3: 00028 00211 00319 00388 00652 |
  | H5 NIST (10) | **13/30 = 43 %** | rect 8 mm 5/6, round 12 mm 4/6, rect 12 mm 3/6 (s1509 3/3, s1510 0/3), round 4 mm 1/6, **round 8 mm 0/6** |

  - Per-seed tiers for stage B (42 seeds): **21 always OK** (stage B must not lose these), **14 never** (where stage B
    can gain: gear 4, H3 5, NIST 4, H1 s1104), **7 mixed** (00301, 00638, 01041, s1105, s1505, s1502, s1507: a
    one-repeat flip there is noise). Compare stage B per seed over >= 3 repeats: repeat-to-repeat spread is +-1 / 42.
  - Approach ramp contact in 9 / 126 (gear only, real touches); all res.json valid.
- **2026-10-29 22:24-01:33, clean stage A repeats (done)** (coordinator src-5a; sim is not deterministic, so same seeds
  still sample the contact chaos): r2 = `~/ci_mpc_runs/stageA/clean2_r2` (queue PID 274539, CORES 16-23, domains 76), r3 =
  `clean2_r3` (274542, CORES 24-31, domains 66); SETS "H1 H2 H3 H5", TARE_FIX=1, NOISE_NAMES=hole, v3 likelihood, no D1.
  When done: the baseline = 3-repeat pooled per-seed table (clean2 + r2 + r3), not the single 24/42.
- **2026-10-29 22:23, CLEAN STAGE A DONE = the official baseline stage B must beat** (`~/ci_mpc_runs/stageA/clean2`,
  TARE_FIX=1 = 10 mm / 1.5 N, NOISE_NAMES=hole, v3 likelihood, 1 repeat per seed):

  | set | clean2 (official) | stage D ref (old 0 mm / 1 N, noise on all objects) | flips (D -> clean2) |
  |---|---|---|---|
  | D1 peg (20) | **19/20** | (old D1 v3: 19/20) | none (s3 fails in both) |
  | H1 peg conditions (15) | **13/15** | 14/15 | friction 1.0 s1104 1->0 (push timeout 1.7 mm short) |
  | H2 gear (5) | **1/5** | 1/5 | s1202 0->1, s1205 1->0 |
  | H3 AutoMate (12) | **6/12** | 6/12 | none (same 6 assemblies) |
  | H5 NIST (10) | **4/10** | 5/10 | s1502 1->0, s1503 1->0, s1507 0->1 |
  | held-out H1-H5 | **24/42** | 26/42 | 3 up / 4 down |

  - **Mechanism:** the tare fix does not act in sim (segment B descends ~52 mm before the ramp, so the at-rest tare is
    kept); only the 1.5 N ramp threshold differs, and the ramp met contact only in gear s1203-1205 (tip +4.4-5.4 mm,
    a real touch, also in the stage D ref). Every flip is a probe-search timeout or push timeout after the ramp, with
    identical hole estimates per seed: one-repeat chaos (plus the different noise model), not the fix.
  - Contact time on runs OK in both: H1 median -0.2 s, H3 -3.4 s (n 6), H5 -61 s (n 3, noise).
  - **Caveat for comparing stage B:** n = 1 per seed; H5 swings +-1-2 / 10 between identical-detector arms. Compare
    stage B per seed (paired) and on several repeats, not on the headline 24/42 alone.
  - Weak spots: H5 small parts (nist_round_4mm 0/2: probes land within 0.1-0.9 mm but the 4 mm plug never drops in,
    belief std does not shrink), gear (3/5 probe timeouts in both arms), H3 6 assemblies fail in both arms.
- **2026-10-29 18:18-22:23, stage A runs (both finished) (launched after the coordinator's "robot session ended"; relaunched 18:20 after a bug, queue PIDs 36384 clean2 / 39924 heldout):**
  clean2 = `~/ci_mpc_runs/stageA/clean2` (TARE_FIX=1, NOISE_NAMES=hole, SETS "D1 H1 H2 H3 H5", CORES 16-23, domains 76);
  stage D resume = `~/ci_mpc_runs/stageA/heldout` (old values, SKIP_DONE=1, SETS "H1 H2 H3 H5", CORES 24-31, domains
  66, log queue2.out). Slots: stage B cores 0-11 + domains 160/180, src-0b cores 12-15; max 3 Isaac on the machine.
  - **Relaunch:** 0b31bd5's `ramp_tared` was a numpy bool_ -> json.dump crashed at the end of every run (both queues,
    the defaults too; res.json truncated). Fixed (Python bool), queues stopped by PID, the 3 affected runs moved to
    `~/ci_mpc_runs/stageA/_broken_boolbug_20261029/` (clean2 s1, s2; heldout H1 hole_elsewhere s1113), both queues
    restarted with SKIP_DONE=1.
    Second heldout restart (18:21:56, PID 39924): killing the first queues' Isaac/ROS processes left the domain-66
    ros2 CLI daemon broken (`ros2 control load_controller` -> `Fault: !rclpy.ok()`), so the restarted heldout queue
    (36385) failed H1 hole_elsewhere s1113-1115 + H2 s1201 within seconds each. Stopped 36385 + children and the daemon
    (exact PIDs), moved those 4 dirs to `_broken_boolbug_20261029/heldout_daemon/`, restarted. Lesson: after killing a
    run, `ROS_DOMAIN_ID=<d> ros2 daemon stop` (or kill that domain's daemon) before relaunching on the same domain.
  - **clean2 D1 done (19:26): 19/20**, = old D1 v3 (0 mm / 1 N, same likelihood, identical hole estimates per seed):
    same failure (s3: probes exhausted, 7.2 mm xy, 159 s), contact median 15.4 vs 16.1 s (paired, 19 both-ok: median
    +1.8 s, mean +0.3 s), wrist peak median 9.7 vs 9.0 N, 0 ramp contacts in both. As expected from the sim no-op
    (only the 1.5 N threshold differs): the tare fix costs nothing in sim.
  - **Stage D reference DONE (21:36), old values (0 mm / 1 N): H1 14/15, H2 1/5, H3 6/12, H5 5/10 = 26/42.**
    - H1: friction 0.5 3/3, friction 1.0 2/3, tilt 2 deg 3/3, grasp offset 3/3, hole elsewhere 3/3.
    - H2 gear 1/5: 3 probe timeouts (4-8.5 mm xy), 1 found the hole but seated 8.9 mm short.
    - H3 6/12: OK 00016 00021 00301 00499 00700 01041; FAIL 00028 00211 00319 00388 00638 00652. 00301 / 00700 /
      01041 had failed in both arms of the earlier comparisons (one repeat each: flips are within noise).
    - H5 NIST 5/10, every task 1/2: 3 probe timeouts at 25 probes + 1 at 20 (3.4-5.1 mm xy, all 9 mm short), and
      nist_round_4mm s1501 **dropped the plug** in probe 0 (peg_slip_hand 53 mm, scored as xy 177 mm): a grasp loss of
      the 4 mm plug, not a search failure.
  - **Tare fix validated on hardware** (src-0b, approach_1718): in-motion tare after 10 mm + 1.5 N live detector,
    false triggers 0/15 O_F_ext_hat_K, 0/13 observer (was 15/15); worst 0.78 N at 20 mm/s = 1.9x margin (offline
    prediction 0.59 N / 2.5x: the margin is thinner than predicted but holds).
  - Noted, not acted on: measured hand-eye chain error 1.36 mm rms / 3.05 mm max at 0.59 m (stage A's 2 mm camera hole
    sigma is ~1 sigma of reality); the real camera has no 15 deg tilt (gemini305_sim.yaml differs). Sim unchanged.
- **2026-10-29 evening, src-35: STOPPED (computer shut down). Stage A baselines + the approach tare fix.** Nothing
  running. Agreed plan (src-5e / user), in order:
  1. **DONE 2026-10-29 (after the reboot; queue + parser dry run, ramp logic emulated, no Isaac).** Descent counted from
     Z_SAFE (segment B's straight-down leg + the ramp); reached before the ramp -> the old at-rest tare at its start,
     else a 50 ms tare in motion with no detection before it. **In sim the flag is a no-op:** segment B already descends
     ~52 mm (Z_SAFE 0.33, hole top 0.228, tip 40 mm, +10 mm), so clean2 differs from the old runs only by the 1.5 N
     threshold. Caveat (real port): contact inside the untared window is folded into the tare. Original plan:
     **Tare fix as explicit flags** in `scripts/peg_insert_demo.py`: `--tare-after-mm` (the smooth
     approach tares only after this much descent; real arm needs >= 10 mm, entry "real-arm approach false trigger")
     and `--contact-thresh` (observer contact threshold, now 1.0 N hard-coded). Defaults = today's behaviour; stage A
     values 10 mm / 1.5 N. Add them to `STAGEA=(...)` in `scripts/queue_stage_a.sh` only for the clean run (e.g. an
     env `TARE_FIX=1`), so the stage D queue keeps the old values.
  2. **Clean stage A (official baseline B must beat), from scratch** (discard `~/ci_mpc_runs/stageA/clean`, partial D1):
     `cd ~/franka_ros2_ws/src/ci_mpc; OUT=~/ci_mpc_runs/stageA/clean2; mkdir -p $OUT;
     LIK=$PWD/ci_mpc_planner/models/probe_likelihood_v3_both.npz SETS="D1 H1 H2 H3 H5" NOISE_NAMES=hole TARE_FIX=1
     DOMAIN_BASE=76 CORES=16-31 setsid nohup scripts/queue_stage_a.sh $OUT > $OUT/queue.out 2>&1 < /dev/null &`
  3. **Stage D reference, resume with the OLD values pinned** (no TARE_FIX; keeps finished runs):
     `cd ~/franka_ros2_ws/src/ci_mpc; OUT=~/ci_mpc_runs/stageA/heldout;
     LIK=$PWD/ci_mpc_planner/models/probe_likelihood_v3_both.npz SETS="H1 H2 H3 H5" SKIP_DONE=1
     setsid nohup scripts/queue_stage_a.sh $OUT > $OUT/queue2.out 2>&1 < /dev/null &`
     (done: H1 friction 0.5 3/3, friction 1.0 2/3, tilt 2 deg 3/3, grasp offset 3/3; D1 = `~/ci_mpc_runs/stageA/d1`).
  4. Real-robot port item (not sim, not stage C): probe presses after a 1 mm hover false-trigger on the real arm ->
     lift-and-descend >= 10 mm before each tare, or a sign(last dq) x friction correction of the estimate.
  - Check `nvidia-smi` / free RAM first (two instances fit: ~6 GB GPU, 38 GB RAM free at the time); no runs during a
    robot session (src-54 announces start / end).
  - Earlier state (likelihood work, paused): v5-clamp = v3 on D1 / R; real-arm O_F_ext_hat_K model
    (`CI_TAU_SOURCE=franka`); NIST assets unchanged; video via `VIDEO=path.mp4`
    (`~/ci_mpc_runs/video/peg_probe_2_0/peg_probe_2_0.mp4`).
- **2026-10-27 evening (real FR3, continue tomorrow):** robot 192.168.1.200 connected, read-only checks pass, hold +
  Cartesian breakaway measured at the probe pose (cold): **C3 arm_friction 1.43, 0.80, 1.25 N, 1.56, 0.61 Nm**; offline
  check recommends `--c3-arm-friction 1.43,0.80,1.25,1.56,0.61 --c3-stiction-ff 1.4,1.25` (entries below). Open, in order:
  1. **communication_constraints_violation reflexes** stopped both warm probe runs (also with SCHED_FIFO 98, while the
     other sessions ran Isaac + MPC nodes: load 15, GPU 97 %). Before the next robot run: no sim jobs on the machine
     (coordinate with the other sessions), user terminal `ulimit -r` = 99 (realtime group: log out/in once); if it
     still happens: RT kernel (REAL_ROBOT.md 2).
  2. Warm repeat: `scripts/real/c3_breakaway_session.sh probe`.
  3. Joint identification: `scripts/real/joint_id_session.sh test`, then `home`, `probe`, `side` (validated in Isaac,
     never run on the robot); then predict the Cartesian breakaway from the joint values (J^T) and compare with the
     breakaway runs.
  4. The frozen-state abort (measured torques bit-identical / no /joint_states for 0.3 s after a reflex) is untested on
     the robot: check it does not fire falsely in the first run.
  5. Free-space MPC (new, entry "2026-10-28"): `scripts/real/mpc_free_space_session.sh test`, then `all`. Breakaway
     moves faster: `c3_breakaway_session.sh probe --goto-speed 0.04` (default 0.015 m/s).
  6. Later (needs a surface / fixture): press ~3 N for >= 0.3 s static, log observer vs O_F_ext_hat_K vs K(x_d - x) +
     F_ff. In Isaac the observer does NOT over-read (the earlier +1.4-2.5 N in contact was a 0.23 s wrist-log offset, retracted), nor in the free-space stiction-held ramp
     (0.01-0.13 N, src-35); tomorrow's free-space breakaway logs answer only the free-space half. Send src-35 the
     breakaway raw.npz paths after the session.
  Controller commits e56a1c5, d09356a pushed 2026-10-28 (by the user, over SSH: the clone's origin is HTTPS without
  stored credentials; push with git@github.com:LucasG2001/cartesian_impedance_control.git).
- **2026-10-27 (workstation move done):** new machine (omar-OMEN: RTX 4090 24 GB, 62 GB RAM, 32 threads) passes
  all `MIGRATION.md` B.3 checks; resume with the two lists below unchanged. Isaac capacity (old limit: 4 instances)
  not yet re-measured here.
- **2026-10-28 (vectorized step 4c, peg only):** the press-force gap is in the **pipeline's observer**, not the
  batched arm (entry "vectorized step 4c"). Same command in the probe holds (spring + 3 N ff ≈ 3.5–3.8 N) on both sides;
  true force through the hand (wrist F/T): pipeline 2.51 N, batched 2.1 N; the pipeline observer reads 5.35 N
  (+2.5 ± 1.7 N). The pipeline is also not repeatable: same seed, 47–50 % class agreement with itself (batched vs
  pipeline 45–51 %), so the ≥ 80 % class target is unreachable; flat Fz repeats (5.28 / 5.23 N). Decision pending (user /
  src-5e): validate the batched sim against the pipeline's *wrist F/T* (true force) and retrain the likelihood on
  true / batched forces, or emulate the pipeline observer's over-read (`CI_TAU_SOURCE=projected` does not: +0.13 N).
  NIST task board #1 = H5 (entry "NIST task board"): assets built; pipeline smoke test round 8 mm: 0 mm offset
  inserted, 2 mm failed (chamferless 0.07 mm hole: probes read flat everywhere, no information); batched NIST / AutoMate only
  after peg fidelity passes. Label batched results "batched, not validated for <task>".
- **2026-10-27 evening (vectorized step 4b, fidelity levers):** step 4 still fails; the cause is narrowed to the
  arm, not the gripper (entry "vectorized step 4b"). Joint friction off (with its compensation) reproduces the
  pipeline's tip drift over k (−0.03 → −0.22 vs −0.03 → −0.20 mm) and closes a third of the press gap (Fz 3.57 vs
  2.80, pipeline 4.93 N); pipeline grip drive and solver iterations 32 do ~nothing. But the batched static breakaway
  at scale 1 **matches** the pipeline's (x 2.51 / y 1.85 / z 2.30 vs 2.33 / 1.85 / 2.2 N), so scaling friction down
  is not the fix. Difference found: the pipeline arm reaches its set-point (start error 0.004–0.17 mm; the MPC
  approach runs the integrator, `mpc_sim.yaml` integral_enabled true) while the batched arm stalls in the stiction
  band (4.5 mm short, spring = stiction). Next, in order:
  1. Log the pipeline's commanded vs measured TCP z through the probe phases of one sweep episode (an external
     recorder on joint states + the MpcCommand topic; `peg_insert_demo.py` logs nothing in probe mode) and the same
     from `fidelity_probe_replay.py --max-episodes 1`: where does the pipeline arm get past stiction that the batched
     one does not (integrator state carried over from the approach, the press loop, the 1 kHz vs 240 Hz command)?
  2. Put that mechanism into the batched probe / replay, rerun the full replay (~40 min at N 120 on the shared GPU):
     target ≥ 80 % class agreement, flat Fz within 0.5 N, the tip drift over k.
  3. Then step 5: batched random-probe collection (as `peg_insert_demo.py --collect`: r U(0, 9) or U(2, 6) mm,
     hold U(0.5, 2) mm, settle U(0.2, 0.6) s; reuse the `Replay` class with sampled targets) → `probe_dataset.py`
     format → `train_probe_likelihood.py`, validated on held-out *pipeline* sweeps2.
- **2026-10-27 (C3 in Isaac, after the move):** steps 1–2 below done. Translational stiction ~2 N (model z 3.5 too
  high); near-full feedforward (MF2, 2.2 / 2.0 N) is best so far: 8 / 20 C3 phases finish (MF 1.5 / 1.3: 5 / 26);
  rotational friction in the model: negative (entry "C3 in Isaac"). Overnight result (entry "C3 overnight result"):
  MF3 (ff 2.9 / 2.7) best, 60 % of C3 phases deep, the 0,0 stall gone. The limit is now the estimate at handover
  (< 1 mm: 86 % deep, ≥ 2 mm: 0 %). MF4 = MF3, so keep MF3. **MF3 + std gate 3 mm: 40/40, 20/20 phases deep, time = plain (25.1 vs 25.0 s), engaged
  observer peak 7.5 vs 10.2 N.** Gate 3 mm beats 2.5 / 3.5. **But the force gain is an observer artifact (2026-10-28):
  on the true force (wrist F/T, 20 runs per arm) the engaged peak is equal, 9.3 vs 9.0 N (p = 0.64); see
  entry "true contact force".** So gated C3 = plain on D1 (success, time, true
  force). Real-arm match: gated C3 30/30 but 9 s slower than plain, true peak equal (7.6 vs 7.4 N), so no gain.
  Integrator in the C3 phase (`--c3-integral`): replaces part of the feedforward (no ff: 0/13 → 7/11 deep) but adds
  nothing on top of MF3, so off. Running 2026-10-28: D1 wrist F/T recheck (`night/run_ft.sh`), held-out
  `queue_cross_task_c3.sh` (H1–H3, `~/ci_mpc_runs/cross_c3`), then H3-100 (`queue_h3_100.sh`, all AutoMate
  assemblies, `~/ci_mpc_runs/h3_100`, resumable, stops starting jobs at 05:45). Both log the wrist F/T (`WRIST_FT=1`).
- **2026-10-27 (C3, before the workstation move):** goal = contact-implicit MPC, so C3 gets fixed, not dropped.
  The 3D C3 handover fails in Isaac because C3's model **underestimates the arm's stiction**: in Isaac nothing moves
  while the model predicts motion, C3 limit-cycles (violation ~1). Offline on a stickier plant (3 / 5 N vs the
  model's 2 / 3.5 N) C3 inserts 0/16; **with the true stiction in the model + friction-compensation feedforward
  (2 N lateral along the commanded motion, 3 N down): 16/16, 58 steps, peak 2.18 / 3.46 N** (entry 2026-10-27
  "C3 friction"). Next, in order:
  1. Measure Isaac's effective Cartesian breakaway (force ramp ±x, ±y, −z in free space above the block, at the
     probe pose) → C3 model `arm_friction`.
  2. Port `--stiction-ff` (and the contact re-estimate, optional) from `scripts/c3_stall_diag.py` into
     `peg_insert_demo.py --entry c3` (+ `--c3-arm-friction`), rerun `scripts/queue_c3_isaac.sh` (ARMS=c3) on D1 vs the
     plain arm in `~/ci_mpc_runs/c3_isaac/d1/plain`.
  3. Belief-std gate is useless (std at the sink 2.5–5.7 mm in 12/14 handovers; 0.5 mm gate never opened).
  Replay tool: `scripts/c3_isaac_replay.py RUN_DIR [--grasp-offset]` on `c3_trace.json` (written by `--entry c3`).
- **2026-10-26 evening:** C3 ADMM dual-rescale bug fixed (found by comparing with dairlib); the fast C3 now
  enters 16/16 offline (was 5/16). Next: rerun refine-MPC / sampled teacher / Isaac C3 with the fix; find why
  insertion stalls at 18–21 mm.
- **2026-10-26 morning:** learned probe likelihood works in closed loop (with the distance-prior correction): D1 30/30
  for A7 / B13 / B14 at ~half the contact time. Running: held-out random-offset test (`queue_heldout_r.sh`) and 40 more
  sweep episodes. To do: centering-bound default on; belief collapse fix (stuck dither) evaluated in the held-out run;
  rebuild the stale `ci_mpc_planner` colcon install and recheck D1; real-robot sweep on a fixture.
- **2026-10-25:** calibration touch: plain probe 29/30 (was 24/30); GPU entry 22/30, refine 16/30 (false engagements).
  H3 rerun: spiral 7, probe 4, GPU 4 of 12 (noisy). B6/B7 (sink only): 26/29, 26/30, fail only at ±5 mm. B8/B9 (push → centering): 28/30, 27/30. A3/B10 (height tracking): 29/30 each. A4/B11 (learned v1): 27/30, B11 below B10: negative (off-policy distance prior). A5/B12 (learned + correction): 29/30 each at ~27 / 33 s contact vs ~58 s. Running: A6/B13 (`queue_combined.sh`), then A7/B14 (`queue_v2_belief.sh`, v2 model
  with probe sweeps).
  Watch: `scripts/watch_runs.sh`. When done: compare B4/B5 with A2 (same code), H3 rerun with run 1.
  Then `queue_engage_sink.sh` runs B6/B7 (tip-sink-only engagement); compare with B4/B5.
- **Peg-in-hole (2026-10-23 night):** Factory 8 mm peg in sim (`scripts/demo_peg.sh --offset dx,dy`): succeeds
  at 0–1 mm hole error, fails at ≥ 2 mm (jamming, in-hand slip). Proposed next: contact force estimate → CI-MPC
  (planar peg-hole with a compliant grasp) → Isaac.
- **Perception (2026-10-23 night):** simulated Gemini 305 wrist camera + box detector; stacking from camera
  detections works (`scripts/demo_stack.sh --camera`). Next: plug in the real pipeline (YOLO) on the same topics,
  measure the real mount (hand-eye calibration).
- **Stage 2 (2026-10-23 evening):** planar pushing with a sticking contact works in sim
  (`scripts/demo_push.sh [line|arc|yaw10]`):
  - straight 20 cm: 2.2–2.3 mm final
  - 90° arc: 0.9–1.0 mm final, 8 mm RMS
  - box rotated 10° at the start: 4–4.8 mm, yaw corrected to < 1°
  - contact sliding on arcs (9 mm along the face) is the open point and motivates stage 3. Also still open:
    external wrench estimate (roadmap 4b).
- **Earlier:** stage 1 is finished in sim (everything that can be done without the robot): 6-DOF MPC with
  force-aware limits, 9/9 tests at nominal friction, stable at friction ×0.7 / ×1.3. Next: real robot (task 6:
  bring-up, identification, the same tests with `config:=real`, friction_scale 0.5), or stage 2 (contact) in sim.
  Pick-and-place demo works in sim (`PICK_PLACE=1 ... pick_place_demo.py`, placed 0.6 mm from the target). Identification setup (`ci_mpc_sysid`, `docs/SYSID.md`)
  is validated in sim and ready for the real FR3 once task 6 bring-up is done. Task 4 (controller in Isaac)
  **passes**: `scripts/isaac/run_impedance_test.sh` → hold 0.1 mm / 0.0003 rad, reach 0.47 mm / 0.0000 rad,
  <1 cm in 1.47 s (2 of 2 runs). Tasks 1–2 done.
  With identified joint friction (now the default scene): hold 0.00 mm, reach **2.2 mm** / 0.0035 rad,
  <1 cm in 1.58 s (2 of 2 runs, deterministic).
- **Open follow-ups for task 4:** physics/control at 1 kHz (now 240 Hz); RTF is ~0.35 with the GPU shared;
  the ~2 mm friction offset does not converge out (integrator too weak?); friction compensation still off.
- **Code that is not in this repo:**
  - `~/franka_ros2_ws/src/cartesian_impedance_control` (`LucasG2001/cartesian_impedance_control`). Our work is
    on branch `isaac-sim-pinocchio` (7 commits on top of `main` f8d5fe2), **pushed to origin** since 2026-10-27
    (we do have push access; only the branch, never merge into `main`). Push after each controller commit.
    Get it: `git clone -b isaac-sim-pinocchio git@github.com:LucasG2001/cartesian_impedance_control.git`.
    Fallback backup: `patches/cartesian_impedance_control_isaac-sim-pinocchio.patch`
    (`git checkout -b isaac-sim-pinocchio f8d5fe2 && git am < .../ci_mpc/patches/cartesian_impedance_control_isaac-sim-pinocchio.patch`).
  - `~/franka_ros2_ws/src` (franka_ros2 `humble`): `franka_bringup/config/controllers.yaml` registers
    `cartesian_impedance_controller`. Backup: `patches/franka_ros2_humble_controllers_yaml.patch` (`git apply`).
  - Assets outside git: `/home/njohnson/ci_mpc_assets/fr3_scene.usd`, `fr3.urdf`. The scene needs
    `scripts/isaac/prepare_scene.py` (physx variant + joint armature); old copy `fr3_scene.usd.bak-20261022`.
- **Regenerate the controller patch after changes:**
  `cd ~/franka_ros2_ws/src/cartesian_impedance_control && git format-patch f8d5fe2..isaac-sim-pinocchio --stdout > ../ci_mpc/patches/cartesian_impedance_control_isaac-sim-pinocchio.patch`

## Log

### 2026-11-16 hold controller: the matteo branch-point behaviour (v4_matteo) stops the ringing; extras under ablation
- **Result (ring test, 8 move_to_start moves + 3 s hold, `ringtest_1006`):** `ring_variants/v4_matteo.yaml` = real
  config with every extra off (tau = J^T F + coriolis, no friction comp, nullspace damping 0, no joint offset, integral
  350/350/0/50/50/50 limits 2.5/1.5/0.5 no windows/leak/freeze, rot damping 1.3 / rz floor 1.0, as cartesian_impedance_control
  f8d5fe2): **0/8 never still, all still at 0.5 s, first-1 s p2p max 0.032 mrad, after-1 s max 0.108 mrad.**
  Current real config (`ringtest_1619`): 2/8 never still, 5.9 / 6.6 mrad, up to 2.8 s; v1_rotdamp1.0 / v3_fricrest0 no
  better (3.9-14 mrad, 2-6/8 never still). ~200x less ringing: one or more of our additions destabilise the hold.
- Not yet measured for v4: hold offset from the set-point (j2 gravity error -0.66 Nm was why joint_torque_offset was added)
  and MPC tracking accuracy (why friction comp was added).
- **DECISION (user, 2026-11-16): v4_matteo is the real LLC from now on.** cartesian_impedance_control
  `config/real_robot_controllers.yaml` = v4 (commit 67fe94c, branch isaac-sim-pinocchio); `controller_configs/
  real_robot_controllers_push.yaml` re-based on it (+ posture spring 20, untested). Not changed: mpc_real.yaml commanded
  damping (rotation half of 1.3 x critical, set while the MPC runs) and the Isaac controller configs.
- **First zedcal runs on v4 (zedcal_1010/1016/1026, 54 holds):** the slow 5-7 mrad ringing is gone (still at capture median
  0.02 mrad vs 0.08; 0 vs 4/18 skipped as moving) EXCEPT zedcal_1026 pose_04 (q [-0.117,-0.141,-0.175,-2.307,0.035,1.838,
  0.485]): a **37 Hz buzz, j6 2.4-3.6 mrad p2p, tau_d 10-14 Nm p2p on j2/j4/j6**. It started 1.4 s into the 2.6 s
  move_to_start move (Franka joint PD, before the switch) and the v4 hold (rot damping 1.3 x critical) sustained it for 7+ s
  without decay. Same band as the 2026-10-28 wrist buzz that motivated rotational_damping_scale 0.65 -> v9_m_rotdamp is the
  first add-back to test, replayed on the zedcal poses: `--ring-targets zedcal_1026/joint_calib.json`.
- **c3push_1056 (`--mode hold`, push config = v4 + posture 20):** home hold clean (0.01 mrad, 6-22 s); going down to the
  start pose (z 0.10) the same **37 Hz buzz** started at ~27 s (j2/j4/j6 tau_d 14-18 Nm p2p) and never decayed (still 1-4
  mrad at rest, 38-43 s). The runner sends damping 0 -> controller D (1.3 x critical rotation). Second occurrence ->
  **real default + push config now rotational_damping_scale 0.65 / rz_damping_floor 0.5 (= v9_m_rotdamp)**, cartesian_impedance_control
  commit after 67fe94c. Validate: c3push --mode hold again + ringtest --ring-targets zedcal_1026/joint_calib.json.
- **c3push_1059 (rot damping 0.65):** buzz now dies at rest (hf tau_d rms j2/j4/j6 0.08/0.13/0.06 Nm at 37-41 s vs
  3.6/3.6/3.4 with 1.3) but is still excited on the way down (2.1/3.0/2.4 vs 4.0/4.3/4.3 Nm, ~40 Hz). Home hold clean in
  both (0.03-0.05). Hold error 5.4 mm, z 6.4 mm high: v4 integral has z weight 0 (old 3000 + window fixed z stiction).
  Next lever: posture spring off (`PARAMS=<real default> c3push --mode hold`): it is the only push-only extra, untested,
  and adds 8.9 Nms/rad joint damping through a 0.01-damped pinv.
- **c3push_1102 (real default, no posture spring):** descent buzz unchanged (hf tau_d rms 1.80/2.65/2.07 vs 1.84/2.69/2.13
  with the spring) -> posture spring ruled out. Set-point stream clean (200 Hz, 0.22 mm steps). The buzz grows with joint
  speed (0.05 Nm at |dq| 0.05 rad/s -> 3.6 Nm at 0.4 rad/s, gone within 0.5 s of stopping) and the pusher lags 9-15 mm
  the whole descent: move_to sends twist 0, so D drags against the move (lag ~ D v / K). New flag `--move-ff` (min-jerk
  velocity as twist feed-forward). Discriminating runs: (1) old default `ring_variants/v0_baseline.yaml` on the same
  descent (does the LLC change matter at all? the push runner is new today), (2) real default + `--move-ff`.
- **Descent buzz is NOT the controller config and NOT the planner** (`--mode hold`: no C3+ commands, only move_to):
  c3push_1102 (v4) / 1105 (OLD v0_baseline) / 1107 (v4 + --move-ff) all 1.3-1.4 / 1.9-2.0 / 1.5 Nm hf tau_d rms j2/j4/j6 on
  the fast part (|dq| 0.38-0.40 rad/s); ff cut the lag 15 -> 5 mm but not the buzz. The 2026-10-29 push (push_1815, fixed
  commanded D) shows the same thing scaled by joint speed: 0.1-0.9 Nm at <= 0.21 rad/s, 2.0/2.5/1.6 at 0.33 rad/s
  (return move). The new runner's single 37 cm descent at 0.06 m/s to a folded start (x 0.33, q4 -2.93) is just faster.
  -> `--move-speed` default 0.03 m/s (joint speed ~0.2 rad/s). Mechanism of the 37-40 Hz mode itself still open.
- **c3push_1111 (--move-speed 0.03 + ff):** max |dq| 0.23 (was 0.40), peak hf tau_d j2/j4/j6 0.65/1.41/0.86 Nm (was
  2.9/3.6/3.1); still 2-3x push_1815 at the same joint speed (~0.17 rad/s: 0.4-0.55 Nm). Remaining runner differences
  vs 10-29: pose-dependent controller D (runner sends zeros) vs fixed commanded D 337/214/231/6.4/11.2/6.7, integral on vs
  off, folded start pose. New flag `--fixed-gains ci_mpc_planner/config/mpc_real.yaml` tests the D difference alone.
- **Mechanism of the moving buzz (c3push_1113, --fixed-gains mpc_real: no better, 3.2 Nm at 0.26 rad/s):** NOT comms
  (success_rate 0.99-1.0), NOT the 18 N clamp (buzz at K|e| < 8 N), NOT lag. Franka move_to_start moves cleanly (hf tau_d j4
  0.10 Nm median at 0.4-0.6 rad/s, 91 windows) -> it is our Cartesian law. In the 25-55 Hz band our tau_d DAMPS the link
  (<tau_d dq> < 0, corr -0.64..-0.89) but measured j4 torque is 7.4 Nm rms vs 2.8 commanded and motor-link deflection
  0.57 mrad (0.001 at rest): the joint drive resonates. J^T D J (fixed mpc_real D) = j4 68 (home) -> 133 Nms/rad (start
  pose), j6 27, vs move_to_start 30 / 10: 2-4x too much link-side damping on elastic joints. Tests:
  `--fixed-gains scripts/real/controller_configs/push_gains_Dhalf.yaml` / `push_gains_Dquarter.yaml` at --move-speed 0.06.
- **FIXED (c3push_1118 / 1119, user: "finally this worked"):** at --move-speed 0.06 + ff, half D (push_gains_Dhalf):
  peak hf tau_d j2/j4/j6 0.10/0.19/0.11 Nm (was 2.6-2.9/3.2-3.6/2.5-3.1), stop clean (err p2p 0.01 mm), lag 3.4 mm, hold
  2.2 mm; quarter D: 0.16/0.18/0.07 but settles with 0.18 mm p2p -> **half D is the push runner default** (--fixed-gains),
  move speed back to 0.06. --move-ff stays opt-in (not needed for stability; only cuts lag ~ D v / K; move_to_start has no
  velocity ff either). Open: the controller's own critical D (hold, calibration) is still the full value -> add a
  translational damping scale to the controller and ring-test it before changing the real default.
- **Controller-side half damping (cartesian_impedance_control fa0f8ed, built; pushed to origin isaac-sim-pinocchio bd47fa4..fa0f8ed by the user):**
  new param `translational_damping_scale` (default 1.0); real default + push config: translational 0.5, rotational 0.325,
  rz floor 0.25 (= push_gains_Dhalf on the controller's pose-dependent critical D). Final test: ringtest over the
  zedcal_1026 poses + c3push hold with `--fixed-gains ''` (controller D) at 0.06 m/s without ff.
- **FINAL TEST PASSED (half damping in the controller, fa0f8ed):** ringtest_1124 (first 8 zedcal_1026 poses incl. pose_04):
  0/8 never still, all still at 0.5 s, first-1 s max 0.10 mrad, after-1 s max 0.18 mrad. c3push_1126 (controller D, no
  gains, no ff, 0.06 m/s): peak hf tau_d 0.16/0.19/0.07 Nm, stop p2p 0.01 mm, lag 12.1 mm, hold error 5.5 mm (z +5.4).
  c3push_1127 (runner default half-D gains, no ff): 0.19/0.21/0.09 Nm, lag 5.8 mm, hold error 2.1 mm. Open: z hold
  error with the controller's own gains (z integral weight 0); ringtest only covered 8 of the 18 poses (--ring 8).
- **c3push_1140, first real C3+ push attempt (half-D gains, goal-rel 0.06,0.04,30): cartesian_reflex, 0 goals.** Not a
  controller fault: the runner parks the pusher at start z = table + 0.10, the planner (z_push 0.025) then dropped the
  set-point 7.5 cm in ~0.45 s (~0.18 m/s, under the 0.20 limit). Lag grew to 44 mm (K e = 110 N >> 18 N clamp: the clamp
  also swallows the damping term, the arm free-falls at the clamp force), arrived at ~0.25 m/s, overshot 15 mm below the
  set-point (pusher centre 13 mm above the table), F_ext z -19.7 N -> reflex. The 10-29 pushes descended separately at
  0.03 m/s and the MPC only moved horizontally. Fix (runner): start at z_push + 0.01 via move_to (default --start-z -1),
  vertical set-point limit --max-speed-z 0.05. IK: 7 cm lower at the start xy is fine (q4 -2.886, 0.15 rad margin).
- **Runner safeguards (agreed with src-3f/af, who owns the Isaac side and mirrors db98003 there):** --leash 0.006 (per
  axis set-point within 6 mm of the measured pusher = 15 N < 18 N clamp, ff zeroed on a leashed axis), --table-guard 0.012
  (abort + lift if the pusher centre or its 3 m/s^2 predicted stop is below table + 12 mm), --max-force 15 N / 0.05 s (was
  25 / 0.1, slower than Franka's ~20 N reflex), gripper start check (/franka_gripper/joint_states width <= 2 mm, else
  refuse). Compiles; fake-robot check pending.
- **c3push_1146 (first push after db98003, before d39a6a8):** start at z_push + 1 cm worked (descent hf tau_d <= 0.24 Nm,
  pusher >= 19.8 mm above the table, max f_ext 8.2 N, lag median 2.7 / max 12.8 mm); aborted "box left the region" because
  the tracker fed the robot's own fingertips as the box (src-3f/af: object_tracker ed3d925 object_top / object_ext gates +
  joint offsets; runner passes them, 89a9156). Second finding: the planner's hand-yaw changes arrive as 25-70 deg steps
  and were sent unlimited -> joint 7 at up to 3.9 rad/s (limit 2.6), 37 Hz buzz back at 3.4 Nm hf tau_d j4 (38-56 s).
  Fix: --max-rot-speed 0.6 rad/s orientation rate limit in publish() (shortest-path axis-angle steps; unit-tested).
- **c3push_1202 (goal-rel 0,0.10,0; all safeguards + tracker fixes d8f1eb1 / 6d3f7f1): first real C3+ push that moved
  the cube as planned**: y -0.098 -> +0.010 (goal +0.002, 8 mm off at the end, tol 5 mm), no reflex, max lag 9.0 mm (median
  2.4), max f_ext 6.5 N, pusher >= 22.6 mm above the table. Abort "box track lost 6 s" = hand occluding the ZED (pusher
  ended on the ZED side of the cube) + freeze-on-stale. Fix: --retreat-z 0.13 (stale track: lift to table + 13 cm at
  0.8 x the z limit, move to the start side of the last box estimate at 0.08 m/s, resume when fresh; perc_abort counts
  after the retreat). Open: hf tau_d still 1.0-1.9 Nm (j4) at 0.2-0.5 rad/s in the planner phase (38-54 s) vs <= 0.24 on
  the descent -> look at what the planner commands there (contact? repos with z / yaw?).
- **Gemini fallback (user decision 2026-11-16, after the Isaac evidence that always-on wrist fusion cost 18-30 mm in contact):**
  wrist Geminis only while the ZED has not seen the box for 0.5 s, never spawning tracks, + pusher-contact propagation.
  Split: src-3f/af = tracker (handeye / wrist_fallback / contact_push params, Isaac test); src-eb = drivers + runner.
  Done here: GEMINI_DEPTH=1 c3push starts both Geminis with depth registered to colour (848x530 @ 30 = smallest colour
  profile of the Gemini 305; 640x400 colour does not exist), names by serial from wrist_gemini_handeye.yaml; runner
  --wrist-fallback / --contact-push (727b827, default off). Bench: depth 16UC1 848x530 in camera_N_color_optical_frame;
  rate only ~10 Hz with 1 s gaps in a 6 s window (re-measure with CPU over 30 s).
- **Smoothness (user: "pushing was not very smooth", c3push_1202):** solves ~121 ms p50 / 142 p90 vs --period 0.07 (Isaac
  counts latency in sim time, so the real loop has relatively more), plan target jumps up to 13.8 mm per 5 ms at plan
  switches (30 > 5 mm in 15 s), set-point clipped by speed / leash in 47 % of samples, c3 pusher speed 0.046 +- 0.038 m/s,
  3 c3 <-> repos cycles. Fix: --plan-blend 0.12 s smoothstep cross-fade (689b7f2). Also track_age by measurement stamp.
- **c3push_1207:** 16.2 N force abort (new 15 N / 50 ms guard fired before Franka's reflex): fingers landed on the cube in a
  repos descent because the tracker froze the cube at yaw -57 deg (src-3f/af 406733a fixed gate + freshness).
- **Gemini depth bench (robot off, 2 drivers, registered depth 848x530 @ 30 requested), `ros2 topic hz` over ~25 s:** SW align
  18.4 / 15.5 Hz (gaps <= 0.7 s, load avg 7.5) in one run, 7.5 / 5.3 Hz (gaps <= 3.7 s) in another; HW align 11.2 / 10.2 Hz
  (gaps <= 3.2 s), containers ~45-50 % CPU total. USB 3.2 on both. Not good enough for a fallback yet; caveat: `ros2 topic
  hz` (Python, ~1 MB images, two at once) may itself under-report - measure inside the tracker (frames per camera in its
  5 s log line) before tuning. **Process slip (src-eb):** the first bench run's drivers were still up for ~30 s after
  c3push_1214 started (12:14:18; I killed them ~12:14:50, load avg 7.5). No reflex in 1214 (it aborted on the tracker crash
  fixed by src-59 24a27e6), but bench tests must check for a robot session right before AND stay short / supervised.
- **c3push_1221 (src-59 reached the same diagnosis independently):** push along +x reached the cube, track stale in contact
  (cube + finger fits rejected by the gate since 406733a) -> retreat; resumed, repos to the -y side (correct), stale again
  at contact height -> retreat; resumed from z 0.11 with a c3 plan to (y -0.106, z 0.025): the 0.05 m/s z limit + free xy
  made a diagonal path, fingertips landed on the cube's top edge (pusher centre z 0.059 vs top 0.058, f_z -16 N) -> 15 N
  abort. Fix (runner): --z-first 0.01 (height change > 1 cm: xy waits, down-then-over / up-then-over) + no descent below
  box top + r + 1 cm while the pusher is over the box footprint (dilated by r + 5 mm). Perception (src-3f): contact now
  always looks stale -> every touch triggers a retreat; needs contact_push / wrist fallback (or accept merged fits).
- **Tracker fusion (src-eb, user decision "do it yourself, coordinate with src-3f"; src-3f unreachable, src-59 informed):**
  (1) `Track.contact`: pusher fingertip (FK at the joint-state stamp, 50 Hz) as a ONE-SIDED 1-D KF measurement of the touched
  face (overlap or gap < 1.5 mm -> face at the fingertip along its normal, std 1 mm; can push the estimate, pull <= 1.5 mm;
  only within 2 s of the last camera fit). Offline: steady 3 cm/s push tracked to <= 0.4 mm, standing contact 0.0 mm,
  3 mm gap -> no update, coast limit honoured. Contact updates keep the track fresh (no retreat while pushing).
  (2) wrist prediction gate (`wrist_gate`, 15 mm + 2 sigma, yaw gate; never spawn, ZED veto kept). (3) wrist poses from
  wrist_gemini_handeye.yaml (`handeye`): **the push_cams_real.yaml mount entries have camera_1 / camera_2 SWAPPED (21.6 cm,
  180 deg)**; hand-eye vs the swapped config entries agree to 2.9-5.3 mm / 0.5-0.6 deg. (4) Geminis depth-only
  (`depth_only`, T_color_depth captured from the driver's depth_to_color: zero translation, < 0.25 deg rotation) at
  848x530 @ 30. **Bench: a RELIABLE subscriber gets 30.0 Hz, gaps <= 0.04 s, ~39 ms latency, ~38 % CPU for both; the 5-18 Hz
  / 3.7 s gaps measured earlier were best-effort subscribers (ros2 topic hz) dropping fragmented ~0.9 MB frames.**
  Runner: `--wrist-fusion` (alias --wrist-fallback) + `--wrist-gate`, `--contact-push`; session GEMINI_DEPTH=1 depth-only.
  Node smoke-tested (all params load). Next: fake --blind-contact with --contact-push (src-59), then a real hold run with
  GEMINI_DEPTH=1 --wrist-fusion (no contact) to compare wrist vs ZED fits, then a push.
- **c3push_1241 (real hold, GEMINI_DEPTH=1 depth-only, --wrist-fusion --contact-push):** ZED cube fits 131, 0.4 mm med off,
  51 x 55 mm (excellent). Geminis: ~19 Hz into the tracker but 60 % of frames dropped "no joint state at stamp" (driver
  time_domain global vs robot clock), and near-cube wrist fits were slivers (6 x 10, 13 x 67 mm) 27-34 mm off the cube
  + ~1700 small 9 x 31 mm fits per camera elsewhere. Likely the depth-only shortcut: the driver's depth_to_color reported
  ZERO translation, but the IR stereo origin is ~18 mm from the colour camera -> every wrist point shifted ~2 cm, fingers
  outside their mask. Fix: back to driver registration (depth in the colour frame, factory calibration) + time_domain
  system; depth_only false. Next: hold run with PERC_DUMP_DIR to check the wrist clouds against the ZED cube.
- **Fake check of the contact measurement (src-59, cp1 / cp2):** cp1 (2 s blind) 1/1 in 45.5 s, 0 retreats (vs 78.4 s, 2
  retreats without), blind-push error <= 1.7 mm, yaw <= 2.9 deg; coast limit + back-off retreat work. Bugs: (A) most contacts
  rejected in some phases (18 vs ~70 expected; cause unknown -> contact() now returns a reason, counted in the tracker log
  line "rej {...}"), (B) contact-only drift of yaw / tangential (cp2: yaw 12 -> -22 deg vs 5-8 true, 12 mm) -> while
  contact-only (> 0.2 s without a camera fit), pseudo-measurements yaw rate ~ 0 (0.05 rad/s) and tangential velocity ~ 0
  (5 mm/s), (C) touch band pulled the estimate 14.7 mm after a slowly departing pusher -> the touch band (gap < 1.5 mm)
  only counts while the fingertip moves INTO the face (> 5 mm/s, FK finite difference). Offline: blind 3 cm/s push 0.4 mm
  along / 0.0 tangential / 0.00 deg; departing pusher 0.0 mm drag.
- **c3push_1244 (real hold with dumps, registered depth + system time):** from home both Geminis see the cube top (crude
  centroid 2-9 mm off, ZED 11 mm by the same crude metric). At the START pose (12 cm behind) the cube is at the edge of
  their views (camera_1: 3/5 top corners in the image, 40 deg off axis; camera_2: 32 deg off axis) -> partial / sliver fits;
  projected to the contact pose it is central (9 / 15 deg off axis, 14 / 18 cm): the Geminis should help IN contact (user's
  point). Still ~50 % of wrist frames "no joint state at stamp": the single tracker thread (2 Geminis @ 30 Hz + ZED, ~18 ms
  each) starved the joint-state callback -> MultiThreadedExecutor (joint states + contact on their own thread, lock around
  the tracker) + stride_wrist 4 (runner).
- **4d09402 regressed (src-59 fake cp3 / cp4):** a 2-thread executor took the tracker from 13 to 60-80 ms/frame (GIL +
  rclpy executor overhead at 200-500 Hz joint states), ZED starved (gaps to 2 s), 0/1 with ~30 retreats -> reverted in
  d1f9947 (single thread; Gemini load cut by wrist_every 3 + stride 4 + queue 2; contact gap check before span).
  **d1f9947 fake (cp5 / cp6): 1/1 in 45.8 / 33.0 s**, proc 13-19 ms, ZED 11.9 Hz (max gap 86 ms), error mean 1.7 / 1.6 mm,
  no drag. Remaining: stationary presses rejected as touch_leaving (239 in cp5) and the zero yaw-rate hold froze yaw while
  the box rotated 20-40 deg/s (14-28 deg error until the ZED returned) -> touch band now rejected only while the fingertip
  clearly LEAVES (outward > 5 mm/s), and the contact-only hold keeps yaw rate / tangential velocity at their values at the
  last camera fit (std 0.1 rad/s, 1 cm/s). Offline: press 50/50 applied, departing drag 0.0 mm, rotating box keeps
  turning (62.7 vs 58.7 deg after 1.5 s), blind push 0.4 mm.
- **c3push_1259 (push, GEMINI_DEPTH=1 --wrist-fusion --contact-push): communication_constraints_violation reflex** while
  moving to the start (runner abort "robot state frozen"). Tracker fine (3-5 ms/frame, Geminis 10 Hz each, no "no joint
  state" drops). Robot link success_rate: every run without Geminis 1.000 (114640 / 120229 / 122152), with Geminis 0.990
  (hold runs 124130 / 124449, 20 samples) and 0.280 here (382 samples) -> the Gemini drivers disturb the 1 kHz link at load
  ~2 (NIC IRQ CPU 30, USB IRQ CPU 27, nothing pinned). Fix 1 (one lever): session pins the franka stack to ROBOT_CPUS 28-31,
  everything else to OTHER_CPUS 0-23 (PIN=0 off). If it persists: Geminis depth-only (no colour stream, ~27 MB/s less USB
  per camera, no SW alignment). Correction: the 27-34 mm wrist offset in c3push_1241 also appears in the REGISTERED run 1244
  at the same start pose -> it was the grazing view, not depth-only; depth-only alignment still unverified from home.
- **Robot-link degradation with the Geminis:** c3push_1301 (pinned franka 28-31 / rest 0-23) still reflexed (success 0.19)
  -> pinning is not it. c3push_1304 (GEMINI_DEPTH=only, hold): link min 0.98, 40 bad samples in 42 s. The link only degrades
  while the arm MOVES (> ~0.15 rad/s). On the identical descent to the start: registered colour+depth 284-472 bad samples
  (min 0.19-0.28, reflex) vs depth-only 0-20 (min 0.98-0.99); every Gemini run also loses ~20 samples on the 0.5 rad/s home
  move; runs without Geminis 0. No USB resets in the kernel log. Open: why motion matters (cables flexing along the arm?).
  Depth-only alignment from home (camera ~0.55 m): xy as registered (camera_1 (+0.2, -2.5) mm vs (-0.2, -2.3); camera_2
  (-3.2, -7.9) vs (-5.1, -8.9)), but top heights ~5 mm low (48 / 50 vs 54 / 52 mm; true ~53) -> the driver's zero
  depth->colour translation is slightly wrong; within the object gate (+-15 mm). **camera_2 is 8-9 mm off in y in both
  modes** (camera_1 2-3 mm): a calibration offset (hand-eye / joint offsets) for src-9b's calibration session. Next: push with
  GEMINI_DEPTH=only --wrist-depth-only.
- **c3push_1307 (push, GEMINI_DEPTH=only --wrist-fusion --wrist-depth-only --contact-push): robot link PERFECT (success 1.000,
  0 of 7331 samples bad, 37 s)** -> the reflexes were the Geminis' colour streams / SW registration. Aborted on perception:
  at the start pose (hand 12 cm behind the cube) the ZED's cube cluster merged with robot / flying edge pixels (38 x 203 mm,
  top 72) and the object gate dropped it from ~16 s; also seen in 1244 (0 fits at the end) and partly in 1202. Wrist fits
  at that pose are grazing slivers. Contact never applied (coast: no camera fit for > 2 s). Fix: `roi_fit` (tracker) - for
  every sized track, fit the top face from the points inside its PREDICTED footprint + 8 mm (below the gate's top bound)
  before clustering the rest. Offline on 1244's ZED dumps with the hand at the start pose (cluster fits: none in 5 of 8
  frames): 8/8 recovered, centre 2.7 mm med / 4.0 max off, no oversize (15 mm margin: 6.2 / 8.2 mm, 2 oversize).
- **c3push_1311 (push, depth-only Geminis + wrist fusion + contact + roi_fit): the cube was pushed the full +10 cm**
  (y -0.101 -> +0.010 in ~12 s, track age <= 0.5 s through contact, 169 contact updates), then ~50 s of fine correction within
  ~1 cm of the goal (tol 5 mm) with 5 stale-track retreats, then a communication reflex at +87 s. Link: perfect most of the
  run; bad stretches at +51 s (39 samples, min 0.74) and +87-90 s (1046 samples, min 0.25), both during fast JOINT 7
  rotations (0.6-0.85 rad/s); no USB errors in the kernel log (the UVC re-enumeration at 13:13:18 is the driver release at
  session end). Summary of the day: no Geminis -> link 1.000 in every run; Geminis colour + SW registration -> severe drops
  while moving; depth-only -> mostly 1.000 but drops with fast j7 rotation. Hypothesis (unconfirmed): the Gemini USB cables
  flexing / twisting across j7 (or picking up drive noise) -> hardware check (routing, strain relief, shielding, active
  cables). Until then: push WITHOUT the Geminis (contact_push + roi_fit cover the ZED gaps). Near-goal dithering: separate
  issue (5 mm tolerance vs ~5-10 mm estimate noise in contact, solve time 162 ms vs 70 ms period; src-59 on the solver).
- **c3push_1315 (push, no Geminis, contact + roi_fit; user: "it jitters up and down once we block the ZED"):** the box
  ended slightly past the goal in x, the planner repositioned to the +x side (the ZED's side), the descending hand
  occluded the ZED, track stale after 1 s -> retreat -> box visible -> back to +x -> 8 cycles until Ctrl-C. Fix (tracker):
  a box only moves when pushed -> `Track.static_hold`: pusher away from the box > 0.5 s (or above its top) and no camera
  fit > 0.3 s -> zero-velocity pseudo-measurement at 10 Hz, track stays fresh, contact coast counts from the last
  known-static moment (static_ref), contact-only velocity reference reset to rest. Offline: 4 s occluded + away -> estimate
  unchanged and fresh; then a 3 cm push from the ZED side without any camera -> tracked by contact exactly (150/150).
- **c3push_1319: FIRST REAL CAMERA-FED C3+ GOAL REACHED** (no Geminis; contact_push + roi_fit + static_hold; 5 cm cube,
  goal-rel 0, +0.10, 0): 1/1 in 60.1 s, 2.8 mm / 1.2 deg (camera). The push itself took ~10 s (y -0.136 -> -0.035 by ~27 s),
  then ~33 s of fine correction within ~1 cm with 4 retreats (contact > 2 s without a camera fit: coast rejects 110),
  static holds 145, contact updates 513. One estimate glitch at ~45 s (box read at (0.357, 0.036) for a moment: handover /
  anchor reseat) without consequence. Link min 0.990 (60 bad samples, no Geminis - first non-zero without them; no reflex).
  Next levers: src-59's C3+ speed-up (cp.eval_workers=4: 37-43 ms vs 122-128 ms, bit-identical plans; fake run first) for
  the fine-correction phase; the 2 s contact coast vs retreats.
- **Fake check of 4ac8830 (src-59; machine free 13:35): 2/5 goals.** r1 blind 2 s 1/1 66.6 s; r2 blind 4 s TIMEOUT 42.8 mm
  (d1f9947: 1/1 33 s); r3 --occlude-hand TIMEOUT 12.4 mm; r4 --blind-side 0.05 1/1 77.1 s (the retreat-loop case, fixed); r5
  r4 + cp.eval_workers=4 TIMEOUT 27.3 mm (planner 34 ms vs 92-100). proc 13.4-13.7 ms, ZED 11.9 Hz, no gaps.
  **r2 = static_hold bug (safety-relevant):** after a blind push the pusher lifted off, the KF coasted on the push velocity
  (~25 mm/s) for the 0.5 s before the hold started, then the hold froze that pose 26 mm off as FRESH; the planner came back
  for a phantom box (on the robot: box guard / descent use the estimate). From 45 s the estimate was 1-3 mm but the run
  still didn't converge. Fix (`Track.freeze`): at separation, reset to the pose at the last contact / camera time with
  zero velocity, hold immediately; refuse (track goes stale -> retreat) if that reference is > 0.3 s old. Offline: 0.0 mm
  after 3 s away (old: 6.2 mm in that scenario). r3 / r5 had good estimates (p95 2.5 / 3.9 mm) -> planner side; src-59's
  hypothesis for r5: cycle-counted planner params (progress_loops 16 = 1.6 s at 100 ms/cycle but 0.6 s at 36 ms) abandon
  pushes 3x sooner in wall time -> test eval_workers=4 + cp.progress_loops=45. All fake runs spend 66-70 % in repos.
- **Fake set on 1f4ee2a (src-59):** s1 blind 4 s 1/1 16.5 s (freeze fix works: blind-push window est mean 3.7 / max 5.4 mm,
  was 52 mm fresh-but-wrong); s2 blind-side mu 0 1/1 86.6 s (fine correction 15.3 s); s3 blind-side mu 0.4 (fake friction)
  1/1 55.1 s, fine correction 6.2 s, 0 retreats; s4 mu 0.4 + eval_workers 4 + progress_loops 45 TIMEOUT 35.9 mm (third
  pool failure in 3; also plan stays off the face, penetration median -1.6 mm -> planner timing at 36 ms/cycle, src-59).
  **Regression in 1f4ee2a (s4, s2):** hold needed a freeze, freeze only at a contact->away transition -> untouched box
  occluded by the approaching hand went stale (10x 3.3 s retreat loop); also contact() returned "coast" before "gap", so a
  far pusher wasn't "away". Fix: freeze when a hold is first needed (camera lost while away; ref = last camera / contact,
  max 0.6 s old), re-armed by each camera fit / contact; gap tested before coast. Offline (node logic): untouched +
  occluded 5 s fresh & exact; blind push + lift-off exact (-0.0750); 1 s unanchored -> no hold (stale -> retreat).
- **c3push_1352 (real, tracker 8eee5e4, no Geminis; cube started at (0.393, -0.240)):** within 12 mm of the goal at 57-60 s,
  then at ~64.9 s the selected box jumped to (0.311, -0.108), 8 cm off, next to the hand (pusher (0.372, -0.137)); the
  planner pushed the phantom and moved the real cube ~5 cm the wrong way; Ctrl-C. Not the hold logic: with the cube track
  unmeasured ~0.7 s (hand over the ZED's view) a box-sized fit next to the hand (robot part / edge pixels passing the box
  gate) took the cube track via the widened occlusion gate (-6 cm) / anchor re-seat (and spawned tracks, handover). Same
  kind of glitch in c3push_1319 at 45 s. Fix: a fit within 7 cm of the LOW pusher (z < box top + 5 cm) may only update a
  track whose predicted footprint contains it: no widened gate, no re-seat, no spawn. Offline: phantom 8 cm off rejected,
  real cube moves of 0.8 / 2.3 cm under the hand still tracked.
- **zedcal_1358 (ZEDCAL_REFIT for camera_2):** aborted at pose 8 "no fresh frame from camera_2" (driver stalled, no USB error
  in the kernel log; only a colour-queue overflow warning early). Offline refit with zedcal_1016 / 1026 / 1032 + the 8 camera_2
  poses of 1358 (hand-eye + joint offsets, each placement held out): camera_1 vs camera_2 rms 0.32-0.81 mm, ZED vs wrist
  0.46-1.61 mm (1358 held out: 0.78 mm). The refit differs from the saved calibration by 0.2 / 0.5 mm, 0.06 deg, joint
  offsets ~1 mrad -> NOT installed (equivalent). So camera_2's 8-9 mm cube offset (both depth modes) is not its hand-eye:
  camera_2 depth bias or a viewpoint effect of the check. camera_2 is also the camera that stalls -> prime suspect for the
  Gemini link drops. New: GEMINI_CAMS=camera_1 (session) + --wrist-cams camera_1 (runner) to test the link with camera_1 alone.
- **zedcal_1402:** camera_2 stalled again (pose 7, silent: no driver / kernel error; camera_1 fine) - third camera_2 stall.
  Both Geminis hang off two cascaded 1-port 5 Gbit hubs each (active extenders?): camera_2 2-3.1.1, camera_1 2-4.1.1 ->
  hardware swap test needed (swap cables / ports: does the stall follow the cable or the camera). No recalibration needed
  (refit above). c3push_1405: no box track - the ZED saw nothing (board still on the table / cube outside the region).
- **c3push_1408: SECOND REAL GOAL, 1/1 in 43.8 s, 4.6 mm / 2.5 deg** (cube from (0.405, -0.202); tracker fa1cd69 phantom
  guard; GEMINI_DEPTH=only GEMINI_CAMS=camera_1 --wrist-fusion --wrist-cams camera_1 --contact-push). 1 retreat, contact 264,
  static 72 / freeze 23, spawn_near_pusher 1, no phantom jump. **Link 0.990 (only the usual ~20 samples on the home move)
  with 4.0 s of j7 > 0.5 rad/s (max 0.64)** vs c3push_1311 (both cameras depth-only) collapse at j7 0.6-0.85 -> camera_2 /
  its USB chain is the prime suspect for the link drops (n=1). camera_1 fits mostly dropped / gated (partial 57, wrist_gated 26).
- **c3push_1410: THIRD REAL GOAL, 1/1 in 9.8 s, 4.7 mm / 1.0 deg, 0 retreats** (cube from (0.403, -0.244), same setup as 1408:
  camera_1 only depth-only + wrist fusion + contact). Link **1.000, 0 bad samples** (j7 up to 0.72 rad/s, 1.0 s > 0.5) ->
  second clean run with camera_1 alone; camera_2 / its USB chain remains the prime link suspect. Real record today:
  1319 (60.1 s), 1408 (43.8 s), 1410 (9.8 s); failures since the tracker fixes: 1352 (phantom, fixed in fa1cd69).
- **Fake set 14:15-14:23 (src-59), blind-side 0.05, mu 0.4, current tracker:** (a) pool 4 + predict_clamp_dt 0.1 +
  progress_loops 45: TIMEOUT 46.4 mm (4/4 pool closed-loop failures; the plan now runs ahead but the runner's rate limits /
  leash / cross-fade clip it -> parked until judged on the Isaac rearrangement suite with all timing params scaled
  together); (b) serial + clamp 1/1 12.3 s; (c) serial regression 1/1 70.3 s, 2 retreats (b vs c = run-to-run noise).
  Remaining stale window in (c) = CORNER press: fingertip past the face end -> 'span' reject, not 'away' -> neither
  contact nor hold. Fix: contact() measures to the box OUTLINE (nearest point incl. corners; one-sided along the corner
  normal: n.c = n.p - n_loc.q - r). Offline: face push 0.3 mm, gap -> none, static corner press 50/50 applied (box held),
  diagonal corner push tracked exactly (-14.1, -14.1 mm).
- **Overnight Isaac (7c0fd99):** P / Pc dropped (pool parked), W2 dropped (camera_2 unreliable on the robot); smoke ON+T s0
  started 14:25. Arrow on the cube (black marker on the red top face): real ZED colour+depth captured (scratchpad
  arrow/cap, cube at (0.464, -0.203), top face ~68 x 41 px at ~1 m, arrow clearly visible) for the 360 deg yaw detector.
- **Arrow -> 360 deg yaw (bb800ff):** real ZED: the depth puts the black marker 7-11 mm above the face, so arrow pixels =
  dark pixels inside the face's image hull, positions by ray / face-plane intersection, axis = PCA, sign = wider end (head).
  Real frames (cube at (0.447, -0.217), face yaw ~0): arrow 174.9-176.2 deg, 159-165 px, elong 1.7-1.8 -> the 180 deg branch.
  Track.arrow rotates the track by k x 90 deg after 3 consistent readings (never moves the position). Isaac: PUSH_ARROW=1
  (compound cube, red, black arrow mesh along local +x = ground-truth yaw), PERC_ARROW=1; configs ON/OH+T+A (yaw symmetry
  2 pi). Real: --arrow + ZED_RGB=1. Not yet run anywhere end to end.
- **Overnight batch 1 (started ~14:55, ovn_b1):** ON, ON+T, ON+T+C3, ON+T+A x seeds 0-2, parallel 4. Smoke ON+T s0 (old
  tracker, stopped after 3 goals): 3/3, 4.4 / 3.4 / 3.9 mm, ~7 min wall per goal alone (estimates revised: ~70-90 min per
  10-goal run). Next: batch 2 (C4, W1, + best), then held-out OH for the winners.
- **Arrow in Isaac, three fixes before it worked:** (1) colour frames buffered and matched to the depth stamp (Isaac depth
  arrives ~60 ms after its colour image: 381/384 unmatched); (2) run_impedance_test starts Isaac with `env -i` -> PUSH_ARROW
  never arrived (blue cube, no arrow; ON+T+A/s0 stopped, rerun later); (3) arrow_yaw works in the face's bounding box
  (0.45 ms/call instead of ~28; tracker had gone 15 -> 43 ms/frame). ON+T+A/s1: arrow read in 426/426 ZED frames, branch
  confirmed 415x, no wrong flips. Real frames at the tracker's 640x360: 41-43 px, 178-179 deg.
- **Runner hang (Isaac + real):** ovn_b1 ON/s0 (old tracker) went stale at the start (track lost / switched although the
  ZED kept measuring) and HUNG: the goal timeout is only evaluated on a solve result, and a held run starts no solves -> no
  timeout until the batch job limit (90 min wall). Fix: while held, one solve is started once the goal time is over, so the
  normal TIMEOUT branch records it and moves on. Runs already started keep the old code; ON/s0 is redone in 1b.
- **Load:** 4 instances + 3 planner workers at ~440 % CPU each (unbounded BLAS threads in the spawned pool) -> load ~55 on
  32 cores, RTF 0.18. Equal across this batch's configs, so left as is tonight; cap OMP/OPENBLAS threads for future batches.
- **Batch 1 status 15:35:** C3 s0 4/7, T s0 2/7, A s1 2/6, ON s1 0/2 (misses = 90 s timeouts at 4-12 mm: fine correction).
  The near goals include ANY target yaw (real tests: ~0), and A plans over 360 deg (up to 180 deg turns vs <= 45 deg with
  the 90 deg symmetry) -> A's goal rate is not comparable; A is judged on 360 deg yaw tracking accuracy. Load ~70, RTF
  0.17. Chain v2: 1b unchanged; batch 2 (C4, W1, + T as in-batch reference) and held-out (OH, OH+T, OH+T+C3) with BLAS /
  OpenMP threads capped at 1.
- **ON+T/s0 done: 4/10.** Misses do NOT track the needed rotation (goal 3: 0.9 deg -> miss 8.5 mm; goal 2: 41 deg -> OK):
  misses are position errors 6.7-15.8 mm at the 90 s timeout = slow fine correction (as on the robot); successes came
  fast (29-36 s) except goal 2 (79 s). Correction to the 15:35 note: the yaw targets are not the main reason.
- **KEY FINDING (ovn_b1 ON+T s0 / ON+T+C3 s0, 4/10 and 5/10): the fine-correction misses are a PERCEPTION BIAS.** In the
  misses the TRUE cube came within 0.3-2.9 mm of the goal, but the estimate said 5-10 mm (estimate error near the goal med
  3.3-5.5, p90 4-17 mm) -> the planner kept "correcting" a cube already at the goal (~80 % repos in the last 30 s). The
  error is a consistent bias: +5.4 / +5.6 mm TOWARDS the ZED (sd 6.5-7.0), ~0 across. Mechanism: the far edge of the top
  face is seen at a grazing angle and comes out short (faces 44-48 mm for 50), the tracker takes the middle of the short
  face; its cut-face anchoring compares with the MEASURED (also short) size, so it never fires. Fix (ca2569a): tracker
  `object_size` = known footprint: a static-camera face shorter than it is anchored at the camera-side edge. Offline on
  ~14k ZED fits per run: error med 4.2 -> 1.2 mm, p90 7.2 -> 2.5 mm. Isaac PERC_SIZE / configs +T+S; real --size-anchor
  (real ZED faces read 54-57 mm, so mostly inactive there; the real bias needs its own check). Chain v3: batch 2 = ON+T+S,
  ON+T, ON+T+C4, ON+T+W1; held-out = OH, OH+T, OH+T+S.
- **Arrow in closed loop (ovn_b1 ON+T+A s1, 3/10 goals - not comparable, 360 deg targets):** yaw over 360 deg vs truth: med
  0.7 deg, p95 138 deg, 8.2 % > 45 deg - WORSE than ON+T without arrow (0.0 % > 45 deg: in Isaac the yaw starts known at
  every reset, so the plain tracker rarely loses the branch). Errors = wrong 180 deg flips with the position fine (head /
  tail misread on partial arrows near the hand; 76 flips, 3 readings sufficed) + ~70 mm / 3 s glitches at goal changes
  (reset teleport). Fix: arrow_yaw returns the head/tail spread ratio; a reading rotates the track only if confident
  (ratio >= 1.3) and not partial (>= 60 % of the usual pixel count, partials kept out of that history); 180 deg needs 6
  consistent readings (90 deg: 3). Unit tests: 180 x5 -> no flip, x6 -> flip, weak / partial x20 -> no flip, 90 x3 -> flip.
  Real frames: head ratio 1.70 / 1.26 / 1.69. A s1 ran the old code; later A runs use this.
- **BATCH 1 RESULT (ovn_b1, 5 cm cube ZED-fed, near goals any yaw, 90 s, unbounded BLAS, RTF ~0.17):**

  | config | goals 90 s | within 60 s | t med | final pos med | estimate p50 / p95 | yaw360 > 45 deg |
  |---|---|---|---|---|---|---|
  | ON (baseline tracker) | **0/20** | 0/20 | - | 45 mm | 4.7 / 11.3 mm | 0.1 % |
  | **ON+T** (today's real tracker) | **20/30** (4, 10, 6) | 12/30 | 54.6 s | 4.8 mm | 4.6 / 15.5 mm | 7.7 % |
  | ON+T+C3 (contact coast 3 s) | 14/30 (5, 4, 5) | 8/30 | 56.4 s | 4.5 mm | 4.6 / 16.1 mm | 5.6 % |
  | ON+T+A (arrow, 360 deg goals: not comparable) | 7/20 (3, 4) | 3/20 | 71.8 s | 5.6 mm | 4.8 / 44.0 mm | 12.1 % |

  (1) Today's tracker changes are decisive in sim too (0/20 -> 20/30; baseline: stale in contact, holds, never finishes,
  errors 10-88 mm; its runs hit the 90 min wall limit). (2) Contact coast 3 s is worse than 2 s (14 vs 20/30): trusting
  contact longer without a camera costs more than it saves -> keep 2 s, C4 dropped. (3) Arrow (old logic, s1/s2): 180 deg
  flips 12 % of the time -> confidence rules (d1c318b) tested in 1b. ON/s0 hung (runner bug, fixed), ON/s1 hit the wall
  limit. Chain v4: 1b = ON+T+A s0/s3/s4 + ON+T s3/s4; batch 2 = ON+T+S / ON+T / ON+T+W1; held-out = OH / OH+T / OH+T+S.
- **Arrow confidence rules (d1c318b) in closed loop, 1b vs batch 1, yaw over 360 deg vs Isaac truth:**

  | run | logic | goals | yaw med | p95 | > 45 deg | > 135 deg (wrong 180 flip) |
  |---|---|---|---|---|---|---|
  | ON+T+A s1 | old | 3/10 | 0.7 | 138 | 8.2 % | 5.0 % |
  | ON+T+A s2 | old | 4/10 | 0.9 | 179 | 16.2 % | 12.5 % |
  | ON+T+A s3 | new | 4/10 | 0.6 | 22 | 1.6 % | 0.0 % |
  | ON+T+A s4 | new | 5/10 | 0.8 | 27 | 2.7 % | 0.8 % |

  Wrong 180 deg flips 5-12.5 % -> 0-0.8 % of the time (3-4 rotations applied per run instead of 76): the rejected weak /
  partial readings were the flip source. Arrow 360 now usable; its goal rate stays limited by the larger turns.
  ON+T s3: 3/10 (ON+T 23/40 over 4 seeds: 4, 10, 6, 3 - large seed spread).
- **BATCH 2 (ovn_b2, BLAS 1 thread, same goals/seeds as batch 1): KNOWN-SIZE ANCHORING WINS.**

  | config | s0 | s1 | s2 | goals | estimate err med |
  |---|---|---|---|---|---|
  | **ON+T+S** (object_size 5 cm) | 6 | 6 | 8 | **20/30** | **1.3 mm** |
  | ON+T (reference, same batch) | 2 | 3 | 4 | 9/30 | 4.5-4.6 mm |
  | ON+T+W1 (wrist camera_1) | 4 | 6 | (running) | 10/20 | - |

  2.2x the reference's goals under identical conditions; mechanism = the 5.5 mm ZED bias removed (est. error 4.6 ->
  1.3 mm), so the planner stops "correcting" a cube that is already at the goal. Remaining S misses are mostly yaw
  (0.09-0.22 rad vs 0.05 tol). The reference fell from 20/30 (batch 1) to 9/30: NOT a slower planner - the BLAS cap made
  solves FASTER (wall 260-275 -> 150-168 ms, sim latency 33 -> 17 ms; batch 1 had oversubscribed threads at load 65);
  perception unchanged (4.5-4.6 mm, ~20 meas/sim-s). So seed spread (batch 1 per-seed 3-10/10) or a faster planner chasing
  the biased estimate harder - not separable from these runs. Cross-batch numbers are not comparable; within-batch are.
  Queued after held-out + src-59's E1..E5 (b3): b4 = top-2 E levers + S (ON+T+S+Ex, s0 s1), hard stop 08:40.
- **Hand-hides-box deadlock (ovn_ho OH+T+S s0 goal 3):** robot AND estimate frozen for 68 s, estimate 15 mm off. The
  pusher hovered 9 mm above the cube's edge; the ZED saw only a 12x28 mm sliver (correctly gated 'size'), so no camera
  fits - but contact / static-hold updates kept moving the track stamp, so the runner's stale-track retreat never fired
  and the planner stayed in repos without moving. Same pattern as c3push_1202 on the robot. Frequency: 5 episodes in 23
  runs (~230 goals; ON+T+A s0/s4, ON+T+W1 s0, OH+T+S s0) - rare, not why held-out is harder. Fix (opt-in, off by
  default): tracker publishes the CAMERA age in twist.covariance[0]; PerceptionSource.cam_age()/stale(); runners
  `--cam-stale s` also retreat after s without a camera fit (> contact coast 2 s; e.g. 4). Isaac config +T+S+K. Unit
  tested (camera fresh / contact-only 5 s / no measurement); not yet run closed loop (machine busy all night).
- **HELD-OUT (ovn_ho, configs_near_cube_ho, BLAS 1):**

  | config | s0 | s1 | s2 | goals | misses pos > 5 mm / yaw-only | estimate err med |
  |---|---|---|---|---|---|---|
  | OH (baseline tracker) | 0 | 0/9 (wall limit) | (crashed, not rerun) | 0/19 | - | - |
  | OH+T | 2 | 5 | 3 | 10/30 | 13 / 4 (s0, s1) | 4.8-5.0 mm |
  | **OH+T+S** | 3 | 4 (rerun) | 6 | **13/30** | 16 / 1 | 1.4-1.5 mm |

  S holds on held-out (+3 goals, estimate 4.9 -> 1.4 mm) but by far less than on the tuning goals (20 vs 9/30): with S
  the misses are the planner not getting the cube there (cube > 5 mm off), not perception -> the end-game levers (b3/b4)
  are the next lever. Two held-out runs (OH+T+S s1, OH s2) crashed at start: my 346668d added a 7th field to the track
  record while the chain was running (be6c6e7 fixed the unpack 20 s later); OH+T+S s1 rerun in ovn_ho_r. Lesson: no
  edits to code a running chain imports.
- **END-GAME LEVERS (ovn_b3, src-59's 24a1332, BLAS 1, seeds 0 1; one lever on top of ON+T, no S):**

  | config | lever | s0 | s1 | goals | within 60 s |
  |---|---|---|---|---|---|
  | **ON+T+E3** | cp.repos_height 0.075 | 7 | 8 | **15/20** | 9 |
  | ON+T+E2 | cp.progress_drop 0.25 | 5 | 7 | 12/20 | 8 |
  | ON+T+E4 | cp.face_margin 0.01 | 6 | 4 | 10/20 | 7 |
  | ON+T+E5 | --start 6 cm back | 4 | 5 | 9/20 | 8 |
  | ON+T+E1 | cp.progress_loops 32 | 5 | 2 | 7/20 | 3 |
  | ON+T (ovn_b2 reference) | - | 2 | 3 | 5/20 | 2 |
  | ON+T+S (ovn_b2, for scale) | known size | 6 | 6 | 12/20 | - |

  All levers >= the reference on seed sums; E3 (LOWER repos: 0.075 vs default 0.1064) is the largest single gain of the
  night (3x), E2 matches S. Mechanism E3: repos episodes 6.1 -> 3.9 s median (less lift + descent), 237 vs 201 tries in
  the same time, repos share of solves 83 -> 73 %; E2 leaves repos length unchanged (6.1 s) but triggers fewer (157).
  Single seeds swing +-3, so E4/E5/E1 are not separable from each other. b4 (04:53): ON+T+S+E3 and ON+T+S+E2, s0 s1.
- **COMBINED (ovn_b4, seeds 0 1, BLAS 1):** ON+T+S+E3 = 7 + 10 = **17/20** (s1: median 33 s, 8 of 10 under 40 s);
  ON+T+S+E2 = 3 + 6 = 9/20. Same seeds: E3 alone 15, S alone 12, E2 alone 12, reference 5. S and E3 stack (different
  mechanisms: perception bias vs repos length); S and E2 do NOT (9 < 12 each; E2 = fewer repos triggers, which with the
  precise S estimate presumably keeps fewer useful corrections - not checked). -> candidate default: S + repos_height
  0.075. Held-out check queued (ovn_b5: OH+T+S+E3 s0-2, OH+T+E3 s0; hard stop 08:40).
- **HELD-OUT CHECK OF THE WINNERS (ovn_b5 / ovn_b5e, configs_near_cube_ho):** OH+T+E3 = 9 + 5 + 7 = **21/30**;
  OH+T+S+E3 = 6 + 7 + 7 = 20/30; (earlier) OH+T+S 13/30, OH+T 10/30. E3 (repos_height 0.075) generalises; S adds
  nothing measurable on top of it on held-out (and +2 on tuning) - within the +-3 per-seed noise. Practical default:
  E3; S optional (cheap, helps when E3 is off; real-ZED applicability unverified). ovn_b5 first ran S+E3 one at a time:
  the two batches shared ovn_b5/max_parallel (the 1-job batch wrote 1); raised to 3 at 06:06.
- **Next:** add back one group at a time onto v4: v5_m_fric (hybrid friction), v6_m_integ (3000 integral set),
  v7_m_nsdamp (2.0), v8_m_offset (joint offset), v9_m_rotdamp (0.65 / 0.5).

### 2026-11-13 afternoon (src-5d): wrist Gemini + ZED board calibration on the real FR3; hold-controller ringing
Tooling (scripts/real, all new unless noted): `board_calib.py` (plan / solve / selftest: joint hand-eye of both
Geminis + base-T-board + ZED pose; corner order made unique by cell colour; hold-out ZED-vs-wrist bias with >= 2
placements; `--same-board` merges runs; `--fixed-handeye` / `--save-handeye` with a 2.5 mm gate),
`joint_calib_real.py` (captures with JOINT-SPACE moves: move_to_start per pose, cartesian_impedance_controller only
holds; IK-chained targets, `plan_ik_check.py` joint-limit / table / fingertip clearance; stillness gate; `--ring` hold
test), `guided_capture.py` (hand-guided, gravity-comp free float, live OpenCV window, one camera at a time),
`zed_capture.py` (pyzed direct, `sg zed`), `make_desk_ee_profile.py` (Desk EE profile from the bracket STL + hand +
cameras: hand version 0.973 kg, no-hand 0.243 kg). Session presets: boardcal / boardguide / zedcal / ringtest.
- Frame check: the Desk TCP is no longer the v0.1 profile (arm moved 8.8 mm along the tool axis on the first
  command); calibration now runs in the FLANGE frame (`desk_ee_none_flange` profile = scripts' default), independent
  of the Desk profile. arm_id_real.py presets still default to v0.1: pass --ee-profile.
- Hand-eye: every image fits the board to 0.08-0.13 px (PnP), but the chain scatters 2.75-4.1 mm rms (gate 2.5 mm),
  camera_1 vs camera_2 board 3.0-6.1 mm, hand-guided (boardguide_1537+1543) AND robot-driven without contact
  (boardcal_1554). Ruled out with leave-one-out: hand flex (robot-driven equally bad), intrinsics refinement (LOO
  worse, fits inconsistent), gravity-linear bracket sag (LOO worse, absurd tilts). Most likely: FR3 absolute kinematic
  error over the wide pose set (10-29: 1.36 mm with poses within +-6 cm / 0.25 rad of home); joint offsets cut the LOO
  median 3.0 -> 1.18 px but with implausible values. Next: kinematic calibration (joint offsets + hand-eye) with more
  poses. Not saved to config; run-dir results only.
- ZED: board at 1.03 m, 0.17-0.19 px; pose t (1.144, 0.450, 0.487) m (boardcal_1554/zed_static_camera.yaml), agrees
  with the hand-guided solve within ~8 mm; HD720 vs HD2K pose differ 2.1 mm. Hold-out bias not measured (1 placement).
- **Kinematic error confirmed (16:47 + 16:57 runs, kin_calib.py):** trained on placement A (boardcal_1647, 17 + 8
  images after skipping 5 ringing captures), predicting placement B (boardcal_1657, partial: user stop at pose 22; 12
  camera_2 images): hand-eye only 2.62 px fit, held-out camera_2 scatter **3.56 mm**; hand-eye + joint offsets j2-j6
  0.82 px, held-out scatter **0.45 mm** (offsets +12.2 / +10.0 / +3.1 / +17.3 / -4.3 mrad: large, may absorb other
  model errors, but they generalise to the new placement). Only camera_2 tested held-out (partial B has 1 camera_1
  image); ZED numbers invalid (ZED bumped during B, board centre shifted ~5 mm in its view). Next: one full run at a
  new placement (both cameras, both folds), then save offsets + hand-eye, then zedcal x2 for the moved ZED.
- **Wrist calibration SAVED (17:40): ci_mpc_perception/config/wrist_gemini_handeye.yaml = hand-eye (flange frame) +
  FR3 joint offsets j2-j6 +14.1 / +9.1 / +3.4 / +17.4 / -3.9 mrad (consumers: FK_flange(q + offsets) * T_ee_cam).**
  Three placements (boardcal_1647 / 1657 partial / 1721 at (0.451, -0.174), yaw 140), every one held out once:
  hand-eye only: scatter 1.9-5.7 mm, camera_1 vs camera_2 2.6-3.8 mm; with offsets: scatter 0.4-1.5 mm, camera_1 vs
  camera_2 **0.72 / 1.14 mm**; fit 3.08 -> 0.85 px; offsets reproduce across folds (2-run fit +12.2/+10.0/+3.1/+17.3/
  -4.3). Run 1721: 8/42 poses still ringing after 7 s (4-10 mrad, skipped). ZED after the bump, corrected chain, run
  1721 only: t (1.140, 0.464, 0.490) m, 0.23 px (boardcal_1721/zed_static_camera_kin.yaml; hold-out pending).
- **ZED vs wrist hold-out, first number (C = boardcal_1721 HD2K, D = boardcal_1738 HD720, converted with the
  HD2K<-HD720 transform from run A): in-plane bias 2.20 / 2.16 mm (rms 3.1 / 2.5).** Far from 0.5 mm. Causes: one
  oblique board per ZED fit (rotation weakly constrained, 28 cm lever), resolution conversion (repeats to ~0.7-1 mm),
  wrist chain ~1 mm. HD2K is a narrower crop (D's board out of view) and differs from HD720 by 2.6-2.8 mrad -> session
  now records the ZED at HD720 (tracker resolution). Next: 3-4 short placements at HD720, leave-one-out ZED fit; the
  0.5 mm may need the 10-30 plan (online ZED-vs-wrist offset from both looks at the object before each push). Run
  1738: 8/22 poses still ringing after 7 s (4-15 mrad).
- **Bracket plate between flange and hand is 3 mm (user), not 8 mm** (the sim config's hand_spacer 0.008 /
  fr3_spacer8.urdf came from misreading the STEP: the +-8 mm is a sleeve around the flange; the centre plate is thin).
  Desk profile regenerated: desk_ee_hand_2x_gemini_v2 (TCP 106.4 mm, CoM z 29.2 mm, 0.973 kg). The calibration is in
  the flange frame and unaffected. Sim spacer: src-f0 informed.
- Finger occlusion: camera_2 lost 11/20 views in run A to a hand finger over the board corner; planning now avoids a
  static-pixel mask (board_calib.py --make-masks; camera_1's automatic mask was wrong = a uniform band, not used).
- Hardware: camera_2 (CV2R46P000M6) dropped off USB while moving; camera_1 came up USB 2 on 3 ports (cable); both USB
  3.2 after reseating. The hand was removed and put back (Desk profile switched in between).
- Hold ringing (cartesian_impedance_controller after a move_to_start switch): 2.5 Hz j1/j3 nullspace mode (zeta ~0.46)
  and 3.3-4 Hz j5/j7 rotational mode (zeta ~0.31). Pose-dependent and repeatable (same poses ring), NOT machine load
  (calibration poses with / without Geminis + ZED: mean 0.95 / 1.19 mrad, max 5.9 / 6.8). Variants at the 26
  calibration poses, one lever each (ringtest_1614/1619/1625/1630): **rotational_damping_scale 0.65 -> 1.0: mean 0.63,
  max 3.87 mrad, slowest settle 1.0 s (base 2.5-2.8 s), no 25-60 Hz buzz (j5 dq 0.37 vs 0.45-0.47)**;
  friction_scale_rest 0.5 -> 0: worse (mean 1.53, max 14.1, 6 never still: rest compensation helps). Near home all
  variants settle in <= 0.5 s (test insensitive there). **V1 repeat (ringtest_1640) did NOT replicate: mean 1.03,
  max 6.42 mrad, 7 holds > 1 mrad, 4 never still = inside the baseline spread** (worst poses 10/20/24 still a bit
  lower, 2.8-3.5 vs 4.3-6.8). Not adopted; controller tuning parked (user, 2026-11-13: camera calibration first). The
  ring metric is noisy at n = 26 holds: next time >= 2 runs per variant.

### 2026-11-04: MuJoCo assembly tasks: IndustReal + Factory peg/hole (24) and Factory M16 nut/bolt (`mujoco_assembly/`)
- **Why:** more held-out assembly geometry for MuJoCo (user asked for IndustReal, Factory, FMB). Sim only, no robot.
- **Mesh SDF rejected:** MuJoCo 3.17 native octree SDF (`needsdf` via mjSpec) on the IsaacGymEnvs OBJs (not
  watertight): IndustReal 8 mm peg (57 um radial clearance) dropped into its hole drifted 2-3 mm sideways and ended
  8 mm below the bore floor (octree depth 6 and 8, one drop each), so it passes through walls.
- **Built instead:** exact convex wedges around a star-shaped hole outline (circle -> circumscribed polygon, <= 5 um
  outward) + native cylinder / box peg; dims from the IsaacGymEnvs YAMLs (`catalog.py`). Nut/bolt: mujoco_warp
  `benchmarks/franka_threading` scene (mjfit convex threads, 0.1 mm clearance), Panda stripped.
- **Smoke (`python -m mujoco_assembly.smoke`, mocap hand on a soft weld, 1 ms step): 25/25 pass.** Aligned peg seats at
  the bore bottom on all 24; offset by clearance + 1 mm: max penetration 3.8-82 um; rect pegs yawed 5 deg jam;
  0.005 ms/step (rect) - 0.039 ms/step (round 16 mm); nut rests on the thread (-0.15 mm in 1 s, 1.1 ms/step).
  Only resting is tested for the nut, not threading.
- **Bug found:** mjSpec weld default anchor is (0, 1, 0) -> peg pulled 1 m sideways; set to 0 in `add_mocap_hand`.
- **Open:** gears (need involute teeth: mjfit `gear()` blocked, installing GitHub code needs user permission; or own
  generator); FMB (CC BY 4.0, STEP only at functional-manipulation-benchmark.github.io/files/, no sim port; needs STEP
  -> outline conversion; star/cross pegs fit the wedge method); IndustRealKit printable CAD is NVIDIA non-commercial.

### 2026-10-30: LCS / C3 sandbox, step 1 (1D) done (docs/lcs_sandbox_plan.md)
- **Files:** `ci_mpc_planner/ci_mpc_planner/lcs_toy.py` (generic `build_lcs(model, x, params)` from a contact list,
  returns A..c plus the row / column labels; Lemke; independent impulse-unit plant with an Anitescu QP fallback; general
  C3+ ADMM with a weighted projection lam : eta = 1 : `w_eta`; `Sandbox` closed loop), `scripts/lcs_sandbox.py` (GUI,
  `--sweep`, `--screenshot`), `scripts/test_lcs_toy.py` (section 6 checks). Run with `~/ci_mpc_viz_venv/bin/python`.
- **1D model:** q = [x_c, x_f], u = finger force; contacts finger-face (normal only) and cube-table (friction only,
  fixed load m g, so mu m g sits in c). lam = [finger.n, table.t+, table.t-, table.gam], 4 pairs.
- **Checks: 4/4 pass, 2 pending (need 2D).** (1) LCS = plant, one step: 4e-16 over 200 random states; Anitescu
  fallback = Lemke 2e-12. (2) Coulomb onset within 0.05 % for 3 (mu, m). (5) C3 reaches the 100 mm goal at -0.48 mm,
  5.2 ms median solve. (3) tipping and (4) finger slip wait for the 2D model.
- **Defaults changed from the plan's first guesses, and why:**
  - `q_x` 100 -> 1000: at 100 the closed loop stalls 20 mm short. Mechanism: the friction deadband. At 20 mm error
    the cost saved over the horizon does not pay for breaking stiction (0.78 N), so C3 settles on "finger open,
    table stick".
  - `rho0` 1 -> 0.1: grid m {0.05, 0.2, 0.5, 1} x mu {0.2, 0.4, 0.8}, 3 s runs: rho0 1 gets 3/12 within 5 mm,
    rho0 0.1 gets 8/12. More ADMM iterations (20: 2/12) or a larger rho (3: 2/12) are *worse*. Mechanism: the light
    cube (m 0.05) never moved at rho0 1. Its forces are small (mu m g = 0.2 N), so the relaxed QP drives the cube with
    friction it isn't entitled to (lam_t+ = mu m g together with slip > 0) and with force at a distance. ADMM then
    stays at viol = 0.196 = mu m g, and u0 = 0 forever. A strong rho locks this "no push" mode early. Remaining failures
    are heavy cubes with high mu (friction 3.9-7.8 N against u_max 10 N and the finger mass).
  - Overshoot when mu is low or model mu > plant mu (mu 0.1: +35 mm; model 0.5 / plant 0.3: +41 mm) is physical: the
    finger cannot pull, so a cube that slides too far can't be brought back.
- **First experiment for free:** dual rescale off reproduces the 2026-10-26 bug: final error +2.7 vs -0.5 mm, solve
  12.8 vs 5.2 ms, and the per-round violation spikes (up to 8.1) and plateaus instead of falling. Median per solve of
  the max over the last 3 rounds: 0.355 vs 0.0089. *Correction (same day):* the "54x" I first quoted used the last
  round only. With rescale off that value jumps, and the JS port (identical through round 9) gets 0.013 there. Read
  the curve over the rounds, not the last value.
- *Correction:* the "q_x 100 stalls 20 mm short" above was measured with rho0 1. With the new default rho0 0.1, q_x
  100 stalls 8.2 mm short (same mechanism).
- **Browser lessons (user feedback: "too many parameters, I don't understand what each one does"):**
  `web/lcs_sandbox/` (`index.html` + `lcs_core.js`), published as https://claude.ai/artifact/9RYrwH9cQ7WVimGTgGzz2W.
  Six lessons, each starting from the defaults with 3-5 knobs and a what / where-in-the-LCS text per knob:
  (1) push by hand, with a live complementarity-pairs table; (2) the LCS matrices, with an explanation on hover per
  cell; (3) C3 with goal / Q_x / R / N; (4) ADMM with rho0 / growth / rounds / dual rescale / w_eta and the
  per-round violation chart; (5) model != plant; (6) every knob. "Try this" presets quote measured outcomes.
  `lcs_core.js` is a JS port: the QP is condensed (x and eta eliminated), solved by a dense OSQP-style ADMM.
  `web/lcs_sandbox/validate.py` checks it against `lcs_toy.py`: LCS matrices and an 80-step plant run are identical
  (0 diff), the first C3 u0 is identical at 3 states, and closed-loop final errors are within 0.11 mm on 7 lesson
  cases. JS solves take ~30 ms in node (Python 5 ms).
- **Next:** the user works through the lessons; then add z / theta / table corners (tipping) to both the Python and
  the JS core, then the impedance variant.
- **Projection-solver lesson (user ask: stick pushes the cube, choose among 4 projection solvers, show the
  consensus form, basic tunables and their effect).** DAIRLab/c3 `core/` (read on GitHub) has **3** projections:
  C3MIQP (big-M + Gurobi, M 1000), C3QP (alpha-weighted lam'F lam, *no* complementarity constraint), C3Plus (closed
  form per (lam, eta)). No `projection_type` option: the class is chosen. The 4th one here is sandbox-only, labelled
  as such: a Lemke projection (keep x, u; lam = the LCP solution). `lcs_core.js` C3 is now the general consensus form:
  consensus blocks per solver (C3+: lam, eta; MIQP / QP: x, u, lam with projection metric g_x on x, 1 on u and lam;
  Lemke: lam). Our MIQP is exact by active-set enumeration (3^4 per plan step) instead of big-M. Our QP keeps the lam
  weight and adds kappa/2 lam'F_sym lam. dairlib's version (lam weight replaced by alpha F) is unbounded here, because
  the Stewart-Trinkle gamma column of F has a zero symmetric part.
  Checks: the C3+ path is unchanged (validate.py identical to before). JS MIQP / QP projections vs independent
  Python (OSQP over 2^4 binaries; OSQP QP), 20 random cases each: 3e-13 / 3e-6.
  **Default push (100 mm, 4 s; node), each solver at its own defaults:**

  | solver | final error | first touch | peak push | solve |
  |---|---|---|---|---|
  | C3+ (w_eta 1) | -0.4 mm | 0.04 s | 6.6 N | 39 ms |
  | MIQP (g_x 1) | -0.6 mm | 0.32 s | 2.9 N | 136 ms |
  | QP (g_x 100, kappa 0.01) | -35.6 mm | 0.12 s | 2.1 N | 69 ms |
  | Lemke | -100 mm (cube never moves) | 0.54 s | 0.73 N | 116 ms |

  Mechanisms:
  - QP: the plan keeps full friction (mu m g = 0.785 N) while sliding (its last-round violation is exactly 0.785),
    because nothing enforces "friction at its limit, or no slip". It underpushes. No tunable fixes it (best -32 mm).
  - Lemke: lam only follows the QP's own (x, u). x and u are not in consensus, so ADMM has no lever to make the plan
    reach a motion that is consistent with contact. The push settles just under the friction limit.
  - MIQP g_x (0.1 / 1 / 10 / 100 / 1e4: -0.8 / -0.6 / -1.2 / -5.4 / -78 mm): a large g_x makes the projection
    restore complementarity by cutting force instead of moving the planned stick into contact.
  - C3+ w_eta 10: every pair zeroes lam, so there is no push.
  - Shared knobs (the lesson texts give the numbers): MIQP is hurt by rho0 1 (-25 mm) and by 3 rounds (-7.7 mm);
    C3+ overshoots with 20 rounds (+3.7 mm, 7.3 N peak).
  Lesson 4 replaced ("Projection step": consensus form, solver picker, scoreboard, per-solver effect notes); the stick
  is drawn as a horizontal rod and named "stick" in the page (contact label `stick.*` in JS; Python keeps
  `finger.*`). Published to the same URL (v2).
- *Correction (same day, from `docs/research/c3.pdf` section V-B.3):* the C3 paper defines **four** projections:
  (a) MIQP, (b) LCP (U with no lam weight; delta_x, delta_u = z + w; lam = LCP(E dx + H du + c, F)), (c) ADMM (nested
  QCQP; "fared poorly"), (d) convex projection (alpha/2 ||lam - lam_d||_F + (1-alpha)/2 ||lam||_F; **requires F PSD,
  i.e. the Anitescu LCS**). C3+ is none of the four: it is from the later Push Anything paper
  (`push_anything_ci_mpc.pdf`), which adds eta as a slack and projects each (lam, eta) pair in closed form. So the
  sandbox's "Lemke" is the paper's (b), not a sandbox invention, and its "QP" is (d) run on a Stewart-Trinkle LCS
  (F not PSD). That is outside the method's assumptions, and it explains the unbounded QP I took for a dairlib quirk.
  (c) is not implemented. Page labels corrected (v3).
- **2026-11-01: (c) ADMM projection added, so all five are in (the paper's four + C3+), plus a peg-insertion model
  (core only; the lesson is not built).**
  - (c) follows Park & Boyd sec. 4.4, as the paper cites: the projection as a QCQP (lam >= 0, gap >= 0,
    lam' gap <= 0), with an inner ADMM keeping one copy per constraint. Box and half-spaces are projected in closed
    form, the quadratic constraint exactly (Jacobi eigendecomposition + bisection).
    - Vs the exact MIQP, 60 random push cases: it reaches 0.6-0.9 x the exact cost, but only by violating
      complementarity (median 0.05-0.2) and feasibility (max 0.5-2.5). The paper reports the same.
    - Push closed loop: best g_x 1, rho_in 10, 100 inner rounds -> -2.4 mm at ~870 ms per solve (9 runs in parallel
      inflate this ~1.5x). Inner rounds 30 / 100 / 300: -4.1 / -2.4 / -1.7 mm. g_x 100: -10 mm. Defaults set to these;
      the page has five solvers (v4).
  - MIQP now switches to branch-and-bound above 4 pairs (incumbent from the LCP projection; most-violated-pair
    branching). It matches enumeration in cost to 1e-9 relative (push, and peg with up to 12 pairs); the minimisers
    differ where the optimum is not unique (flat gamma directions).
  - `PegInsert` model (JS): upright translating peg (r 4 mm) and hole (H 5 mm, 45-degree chamfer 1.5 mm, depth 15 mm),
    contacts corner/top, corner/chamfer, side/wall, tip/bottom, pruned to gap < 4 mm.
    - Checks: LCS = plant one step 1e-16. Pressing down from 2 mm off slides down the chamfer to the bottom; from 3 mm
      off the corner stays on the top.
    - **Finding: with the hole position known exactly, every solver inserts without touching anything** (3 mm start:
      peak force 0.0 N for C3+ and Lemke; the planner moves sideways in the air, then drops). An upright peg with exact
      geometry needs no contact, so the solvers cannot differ. Making contact necessary needs a design choice (hole
      position error, a tilted peg, or limited lateral motion). Asked the user.
- **2026-11-01 (later): pin insertion with a hole-position error; C3+ to the Push Anything code; online residual
  learning (all JS, `web/lcs_sandbox/`; page v5, lesson 5 "Pin insertion").**
  - **C3+ now follows the Push Anything code** (`DAIRLab/dairlib` branch `push_anything_dev`,
    `examples/sampling_c3/anything/parameters/sampling_c3plus_options.yaml`, sparse-cloned to the scratchpad):
    - admm_iter 3 + final QP, rho_scale 3, Anitescu contacts with 2 friction directions on planar contacts.
    - g_x = g_u = 0 (x and u are not in consensus; my paper-based guess of a pass-through was wrong).
    - G weights lam 0.4 / eta 0.2; projection weights u_lam 1000 / u_eta 1 (the projection keeps eta only if
      eta > 31.6 lam).
    - Final-QP weight 1000 on the end-effector-object contact (indices 0-3); N 7, dt 0.075.
    - The projection rule (paper eq. 12) equals ours. Their `scale_lcs` is not reproduced, so the weights carry over
      approximately.
    - JS options added: `passthrough_xu`, `final_weight` / `final_contacts`, `g_eta_qp` (G eta weight, separate from
      the projection's `w_eta`).
    - Push: code settings -3.1 mm at 36 ms (our earlier C3+ -0.4 mm at 38 ms). Variants: rho0 0.13 / 1.2: +1.5 / -6.0;
      w_eta 1e-4 / 1e-2 / 1: -3.5 / -1.4 / +0.6; growth 1.6: +1.1; 5+1 rounds: -4.8; no final weight: -5.7 mm.
    - Earlier paper-based guess (pass-through, x10, rho0 0.1): +0.6 mm, but without the final weight -11.5 mm.
    - Both C3+ variants are in the solver picker ("Push Anything" and "our settings").
  - **Anitescu LCS option** (`formulation: "anitescu"`, `eps_c`): one force per friction-cone edge, F PSD (+ eps_c I).
    Used by the peg planner; the push lessons keep Stewart-Trinkle. The truth plant stays Stewart-Trinkle.
  - **Online residual learning (r_comp)** after Huang, Aydinoglu, Jin & Posa (`docs/research/adaptive_CI_MPC.pdf`):
    buffer of 10, implicit loss, Adam every 2 steps.
    - The loss grouping (1/eps)[lam'eta + 1/(2 gamma)|...|^2] is my reading of the extracted text, chosen because
      it gives the paper's convexity condition gamma < sigma_min(F + F').
    - Known-error test: the planner's hole 1 mm too deep -> the bottom rows learn -0.051 m/s (exact -0.050) within
      ~1 s.
    - Side effect: never-touched wall rows drift (up to 0.12 m/s), because a vertical wall's friction edges can also
      explain vertical prediction errors (an attribution ambiguity of the constant-residual form).
  - **Hole-offset grid** (planner's hole at 0, true hole at delta; peg 2 mm above the planner's hole; 3 s; 6 solver
    configs x delta 1 / 2 / 2.5 / 3 / 4 mm x adaptation off/on): **adaptation changes no outcome, and no solver
    changes an outcome.**
    - delta 1 mm: in without contact (inside the 1 mm clearance).
    - delta 2 mm: in, guided physically by the true chamfer (peak 4.5-9.5 N).
    - delta >= 2.5 mm: stuck on the flat top for every solver (8.3-14.2 N).
    - Solvers differ only in force: MIQP / ADMM / convex press ~40 % less than C3+ / LCP.
    - Solve times: C3+ 12-26 ms, LCP ~50 ms, convex ~50 ms, ADMM ~570 ms, MIQP 3-17 s (branch-and-bound with 2-3
      contacts).
    - **Mechanism:** the planner's LCS holds only the contacts of its own geometry. Stuck on the true top, the planner
      believes the peg is above its open hole: its LCS has no contact rows (2-5 ms solves), so C3 sees free space and
      pushes down, and r_comp has no row to correct. A constant residual can shift contacts the model has; it cannot
      add a missing surface or move a hole.
    - So "CI-MPC adapts to imperfect contact" holds for state surprises within a correct model, not for geometry
      errors. Fixing these needs a geometry estimate updated from contact (our hole belief / probing, stage E), which
      is consistent with the 2026-10 finding "localization alone fixes 2-5 mm, C3 adds nothing on top".

### 2026-11-02: LCS sandbox page restructured + playback speed (UI only, no solver change)
- `web/lcs_sandbox/index.html` (artifact v6, same URL): playback speed selector 0.05-2x real time (default 0.25x,
  remembered per browser; readout flags "solver-limited" when C3 solves slower than the chosen rate), time bar,
  keys Space / Right / R. Lesson card split into sub-tabs Idea / Try this / Solver / Knobs; knob explanations fold out;
  "All knobs" grouped by section. Plan modes, ADMM, contact pairs, LCS matrices, residual moved into one tabbed
  "Look inside" panel. Old loop ran 1 step per ~16 ms frame (about 1.25x, hand lessons 2.5x), which was too fast to follow.

### 2026-11-01 19:20: LCS sandbox: C3+ "our settings" vs Push Anything code settings on the push grid + held-out
- **Result: ours wins 11/12 grid cases and 10/12 held-out; the driver is rho0 (0.1 vs 0.4), not the projection
  weight.** Push (1D, Stewart-Trinkle, model = plant unless noted), |final cube x error|:

  | setup | grid n<5 mm | grid med / sum [mm] | held-out n<5 mm | held-out med / sum [mm] |
  |---|---|---|---|---|
  | ours (10 rounds, rho0 0.1, x1.6, w_eta 1) | **8/12** | **0.9** / 88.7 | **10/12** | **0.5** / 70.9 |
  | Push Anything code (3+1, rho0 0.4, x3, w_eta 0.001, final w 1000) | 6/12 | 5.2 / 176.4 | 9/12 | 3.5 / 83.9 |
  | PA, w_eta 1 | 5/12 | 6.3 / 183.4 | 9/12 | 2.5 / 87.3 |
  | PA, rho0 0.1 | **8/12** | 3.2 / **84.8** | 8/12 | 2.7 / 92.6 |
  | PA, growth 1.6 | 5/12 | 5.3 / 138.1 | 8/12 | 2.5 / 88.1 |
  | PA, 10 rounds | 1/12 | 19.9 / 328.4 | 1/12 | 9.2 / 116.7 |
  | PA, final weight 1 | 5/12 | 8.6 / 206.4 | 2/12 | 5.7 / 85.2 |
  | PA, G eta 1 | 6/12 | 6.7 / 200.2 | 8/12 | 4.4 / 75.8 |
  | ours + final weight 1000 | 7/12 | 4.8 / 86.3 | 6/12 | 4.7 / 138.9 |

  - Grid: m {0.05, 0.2, 0.5, 1} x mu {0.2, 0.4, 0.8}, 3 s. Held-out (fixed before running), 4 s: model mu .3 /
    plant .5 and .5 / .3, model m .2 / plant .4 and .4 / .2, mu 0.1, m .1 mu .6, Anitescu planner LCS, goal 0.05 /
    0.15 / 0.2 m, start gap 5 / 50 mm.
  - PA stops short almost everywhere (-2 to -5 mm on easy cases, heavy cubes m 1: -12 / -34 / -81 vs ours -0 / -18 /
    -45). Its only wins are the 2 overshoot cases (model mu > plant, mu 0.1: +22 / +27 vs ours +31 / +35) and m 0.05
    mu 0.2 (-0.5 vs +7.9): the same short bias pushes less, and the finger cannot pull a cube back.
  - **Mechanism:** a high starting rho locks the "push less" mode in the first rounds (the same lock found for rho0 1
    on 2026-10-30). Only rho0 0.4 -> 0.1 brings PA to our grid score; 10 rounds at x3 (rho 0.4 -> 7900) locks even
    harder (1/12). w_eta 1 only flips the sign of the small errors on easy cases.
  - *Correction* of my earlier answer ("the main lever is the projection weight"): that holds on the default push
    only (-3.1 -> +0.6 mm). Across the grid it changes nothing (5/12 vs 6/12).
  - Caveats: rho0 0.1 was picked on this grid, so "PA, rho0 0.1" on the grid is in sample; on held-out it does not
    beat PA (sum 92.6 vs 83.9, med 2.7 vs 3.5). Ours still leads on held-out, but the margin there is median 0.5 vs
    3.5 mm on cases that all finish within 5 mm. Their scale_lcs is not reproduced. Solve times are not comparable
    (16 runs in parallel, 30-230 ms). On the peg both give identical outcomes (hole-offset grid above).
  - Script: `web/lcs_sandbox/c3plus_compare.js` (`ONLY=ours,pa,...`, one job index per call).

### 2026-11-01 15:00: CI-MPC stage B2a CLOSED: v5 fails as registered (factory PASS, dev FAIL); stop rule applied
- **v5 on fresh insertions** (`~/ci_mpc_runs/b2a5/`, 6/6 inserted; log `~/ci_mpc_runs/b2a5_score_v5.log`), scored once:

  | fresh b2a5 | factory (trans n 76) | dev (trans n 122) |
  |---|---|---|
  | proceed: vs no-contact (≤ 0.7×, 1- / 6-step) | 0.44 / 0.56 ✓ | **0.97 ✗** / 0.60 ✓ |
  | proceed: vs wrong 2 mm | 0.04 / 0.52 ✓ | 0.21 / 0.61 ✓ |
  | proceed: flat face SDF ≤ no-contact | 0.030 vs 0.139 mm ✓ | 0.035 vs 0.128 mm ✓ |
  | **proceed rule** | **PASS** | **FAIL** |
  | metric 1, 0.5 mm guard 1- / 6-step; F6 | 0.19 / 1.15 ✗; 0.64 | 0.42 / 1.07 ✗; 1.07 |
  | DM1 / DM2 (SDF vs no-contact) | 0.77 vs 0.72 ✗ / 0.88 vs 0.91 ✗ | 0.62 vs 0.63 ✗ / 0.77 vs 0.74 ✗ |

- **Matches the written prediction:** factory pass, dev the risk, overall more likely FAIL; dev failed on the same
  1-step ratio vs no-contact as b2a4 development (0.97).
- **Mechanism (depth buckets, reported by the script):**
  - Factory stuck in-bore samples are fixed by the arm stiction (n 14: 6-step 0.234 mm; v4 1.26 mm).
  - Dev transitional samples are mostly above the face (51) or shallow in the bore (41). There, at 0.1 s, the
    stiffer arm explains the motion without contact (SDF 0.044 vs no-contact 0.045 mm); contact matters only over
    0.6 s (0.199 vs 0.334 mm).
  - Deep in the tight dev bore (n 7) the SDF still over-predicts the walls (6-step 5.18 vs 2.23 mm).
- **Stop rule (user, in the v5 pre-registration): B2a stops here. No v6 tuning.**
- **B2a record:**
  - v2 failed on an explicit-integration blow-up.
  - v3 failed on stale pre-grasp truth (scoring bug) and the dev 2 mm guard.
  - v4 failed: the truth fix held, but stuck in-bore pegs (arm creep) and the dev guard.
  - v5 failed: arm stiction fixed factory, dev 1-step.
  - Throughout: the SDF contact model clearly beats no contact over 0.6 s (0.3–0.6×) and separates 2 mm geometry
    errors on factory; it does not separate 0.5 mm, and at 0.1 s on the chamferless dev hole contact adds nothing
    beyond a good arm model.
- **Conclusion: the arm model is the limit.** Its fitted friction is not physical (x F_s 6.7 N vs ~0.9 N real),
  and the width that helps contact scoring degrades free space. **B2a waits on the arm-model work:** the real-FR3
  armid with the z chirp (frozen 7-armature re-validation), then the 7-DOF joint-space replica if z still fails.
  B2b / B3 (closed loop vs the stage A baseline, per seed over ≥ 3 runs) is not started.

### 2026-11-01: CI-MPC stage B2a v5, pre-registered (before any v5 data; user approved option (a) via src-5a)
- **Model under test = arm model + contact model together (shared credit).** v4 + the arm friction tanh width
  **0.2 mm/s** (`--arm-veps 2e-4`), chosen by the free-space arm data (the narrowest width without a worse free-space
  fit), not by the contact score. **No contact friction** (`--mu 0`: it loses at this width on development data).
  **The no-contact baseline uses the same 0.2 mm/s arm**, so the ratios measure what the contact model adds to this
  arm. The wrong-geometry baselines also use the same arm.
- **Caveat:** the fitted arm friction in x is 6.7 N (y 2.3, z 3.2) vs ~0.9 N breakaway on the real FR3. x absorbs
  unmodelled terms (since B2a-0); the arm model is not clean physics.
- **Unchanged from v3 / v4:** metric 1, DM1, DM2, the proceed rule, the v4 truth filters (|dt| < 10 ms, peg held).
  b2a3 + b2a4 = development data.
- **Data:** 6 fresh insertions, `scripts/b2a5_log.sh` (same settings, `~/ci_mpc_runs/b2a5/`). Factory offsets
  (2.2, 1.4), (−1.8, −0.7), (0.9, −2.5), (−0.4, 2.0) mm; dev round 8 (2.4, 0.3), (−1.5, 1.6) mm. Non-inserting
  episodes stay in.
- **Score command (once; log outside the episode dir):**
  `~/IsaacLab/.venv/bin/python scripts/b2a2_predict.py --implicit 1 --truth-dt 0.01 --held-tol 0.002 --mu 0 --arm-veps 2e-4 --fit ~/ci_mpc_runs/b1v2/factory_7001 ~/ci_mpc_runs/b1v2/factory_7002 --score ~/ci_mpc_runs/b2a5/factory_* ~/ci_mpc_runs/b2a5/dev_* > ~/ci_mpc_runs/b2a5_score_v5.log`
- **Decision rule:** B2a v5 PASSES (go on to B2b / B3) iff the proceed rule passes on **both** sets (factory, dev):
  transitional SDF ≤ 0.7 × no-contact and ≤ 0.7 × wrong 2 mm at 1 and 6 steps, and flat-face SDF ≤ no-contact.
  Metric 1's 0.5 mm guard and DM1 / DM2 are reported; as in v3, they don't block the proceed rule.
- **Stop rule (user):** if v5 fails as registered, B2a stops. The conclusion is then that the arm model is the
  limit; B2a waits on the arm-model work (real-FR3 z chirp re-validation / 7-DOF replica). **No v6 tuning.**
- **Prediction from development data (b2a3 / b2a4 with these settings):** factory passes (0.28 / 0.30 and
  0.49 / 0.27 vs no-contact, both proceed PASS). **Dev is the risk:** b2a3 passes (0.43 / 0.13), b2a4 fails the 1-step
  ratio vs no-contact (0.97), because at 0.1 s dev's face / rim samples are predicted as well without contact. I
  expect a pass on factory and a coin flip on dev, so overall **more likely FAIL than PASS**. Metric 1's 0.5 mm guard
  and DM2 are expected to fail on both (as in v3–v5 development).

### 2026-10-30 (late morning): CI-MPC stage B2a v5 development: contact friction does not help, arm stiction does; width fails the physics check, NOT pre-registered
- Development data only (b2a3 + b2a4; logs `~/ci_mpc_runs/b2a5dev/`), v4 truth filters on. New options in
  `scripts/b2a2_predict.py`: `--mu` (regularized Coulomb per point, as SdfPlant, 2e-4 m/s ≙ its 2e-5 m per 0.1 s step;
  friction in the implicit velocity Jacobian), `--arm-veps` (arm friction tanh width; implicit when < 2e-3, so v2–v4
  scores reproduce), `--buckets` (depth buckets and the in-bore stuck subset, report only).
- **(1) Contact friction μ 0.75 alone (approved lever):** b2a4 factory stuck in-bore subset (n 33) 6-step 1.319 →
  1.263 mm (no-contact 1.390). It does not close the gap.
- **Mechanism of the stuck samples:** tip 1.3 mm in the bore, 8 wall points, model contact force 0.17 N (wrist 0.3
  N), setpoint 2 mm below. Logged sink −0.02 mm; SDF and no-contact both predict −1.3 mm. **The arm's static friction
  holds the peg, not the contact.** The predictor's arm friction (tanh, 2 mm/s wide) creeps under ~1 N. Wall
  compliance (approved step 2) targets another effect, so it was not added (user then approved v5 = arm stiction).
- **Width sweep (rule fixed before the ±1-step runs: most proceed-rule parts over b2a3/b2a4 × factory/dev, tie → the
  wider; μ kept only if it does not lose):**

  | μ / width | proceed parts | SDF 6-step b2a3 f / d, b2a4 f / d [mm] | free-space RMS x/y/z [mm] | F_s x/y/z [N] |
  |---|---|---|---|---|
  | 0.75 / 2 mm/s (v4) | 9/12 | 0.66 / 0.39 / 0.96 / 0.47 | 0.132 / 0.122 / 0.171 | 7.5 / 2.6 / 3.4 |
  | 0.75 / 1 | 9/12 | 0.49 / 0.26 / 0.66 / 0.36 | 0.122 / 0.107 / 0.170 | 7.3 / 2.4 / 3.4 |
  | 0.75 / 0.5 | 10/12 | 0.47 / 0.20 / 0.49 / 0.21 | 0.120 / 0.102 / 0.172 | 7.2 / 2.3 / 3.3 |
  | 0.75 / 0.2 | 10/12 | 0.46 / 0.17 / 0.37 / 0.16 | 0.121 / 0.100 / 0.173 | 6.7 / 2.3 / 3.2 |
  | 0.75 / 0.1 | 11/12 | 0.75 / 0.20 / 0.34 / 0.23 | 0.170 / 0.100 / 0.189 | 4.3 / 1.9 / 2.4 |
  | 0.75 / 0.05 | 10/12 | 0.92 / 0.32 / 0.90 / 0.46 | 0.292 / 0.144 / 0.212 | 2.4 / 1.2 / 2.0 |
  | 0 / 0.5 | 9/12 | 0.42 / 0.20 / 0.48 / 0.27 | (same fits as μ 0.75) | |
  | **0 / 0.2** | **11/12** | 0.36 / 0.15 / 0.31 / 0.16 | 0.121 / 0.100 / 0.173 | 6.7 / 2.3 / 3.2 |
  | 0 / 0.1 | 12/12 | 0.53 / 0.21 / 0.31 / 0.23 | 0.170 / 0.100 / 0.189 | 4.3 / 1.9 / 2.4 |
  | 0 / 0.05 | 8/12 | 1.33 / 0.45 / 1.56 / 0.68 | 0.292 / 0.144 / 0.212 | 2.4 / 1.2 / 2.0 |

  Stuck subset 6-step (μ 0.75): 1.26 (2 mm/s) → 0.26 (0.5) → 0.20 mm (0.2).
- **The rule picks 0.1 mm/s and drops μ** (μ 0: 12/12 vs 11/12 at that width; also 11 vs 10 at 0.2 mm/s).
- **Physics check (user condition): 0.1 mm/s FAILS.** Equivalent displacement 0.01 mm per 0.1 s step, 1/20 of the push
  plant's d_eps 0.2 mm (= 2 mm/s, the v4 width that creeps). Its own free-space data get worse at 0.1 mm/s (x RMS
  +40 %, z +10 %, F_s −35 %), so the contact score buys it at the arm's expense. μ falling out at narrow widths fits
  the same picture: the arm stiction absorbs contact friction. **0.2 mm/s is the narrowest width the free-space data
  accept** (lowest RMS on every axis; 0.02 mm per step, 1/10 of the push plant's band: plausible, since PhysX joint
  friction sticks and the push plant's band is a smoothing choice). Caveat at every width: F_s x 6.7–7.5 N is not
  arm-like (real-FR3 breakaway ~0.9 N; these are Isaac episodes; x has absorbed unmodelled terms since B2a-0).
- **Stopped before pre-registration (user condition 1).** Candidate for the user: μ 0, arm width 0.2 mm/s (11/12 on
  development data, consistent with the free-space fit), credit shared between the arm and contact models, and the
  no-contact baseline using the same arm model.

### 2026-10-30 09:45: CI-MPC stage B2a v4 on fresh insertions (b2a4, 6/6 inserted): FAILS as registered, both sets
- Scored once with the pre-registered command (log `~/ci_mpc_runs/b2a4_score_v4.log`).

  | fresh b2a4 | factory (trans n 106) | dev (trans n 80) |
  |---|---|---|
  | metric 1 vs no-contact (≤ 0.7×, 1- / 6-step) | 0.57 / **0.84 ✗** | 0.62 / 0.49 ✓ |
  | metric 1 vs wrong 0.5 mm; F6 | 0.52 / 1.16 ✗; 0.94 ✗ | 0.88 / 1.27 ✗; 1.25 ✗ |
  | DM1 / DM2 (SDF vs no-contact) | 0.69 vs 0.63 ✗ / 0.93 vs 0.94 ✗ | 0.63 vs 0.66 ✗ / 0.90 vs 0.86 ✗ |
  | proceed: 2 mm guard (≤ 0.7×) | 0.10 / **0.92 ✗** | 0.67 / **1.17 ✗** |
  | proceed: flat face SDF ≤ no-contact | 0.066 vs 0.223 ✓ | 0.234 vs 0.266 ✓ |

- **Against the written prediction:** dev fails the 2 mm guard ✓ (predicted). **Factory fails, predicted to pass ✗.**
  The truth lookup fix holds on fresh data (flat face 0.066 vs 0.223 mm; v3's blow-up gone).
- **Mechanism (diagnostic only, per-depth buckets, no re-cut):** the fresh factory set has 56 / 106 (53 %) samples
  with the tip > 1 mm in the bore (b2a3: 22 / 95, 23 %). There the peg is stuck: logged 6-step sink −0.04 mm
  (b2a3's in-bore samples slid in, −10.3 mm). The frictionless SDF lets it slide, so 6-step SDF 1.33 vs no-contact
  1.77 mm (0.75×). At the face the SDF is excellent (0.28 vs 1.28 mm) but there the hole xy barely matters (2 mm
  wrong 0.30 mm). So the per-set verdict follows the sample mix. **The common failure on both sets is the in-bore
  contact model: no friction (it cannot hold a jammed peg) and stiff walls at tight clearance (dev: worse than no
  contact).** The pass on b2a3 factory was the mix, not the model.
- **Stage B2a status: the contact model is not ready (v2, v3, v4 failed as registered).** Next is the model, not
  the scoring: (1) Coulomb friction in the forward predictor's contact (the MPC plant `SdfPlant` already has μ 0.75
  regularized friction; `b2a2_predict.py`'s `contact()` is normal-only); (2) wall compliance / clearance handling for
  tight holes; then a new pre-registration (v5) on fresh data. b2a4 becomes development data.

### 2026-10-30: CI-MPC stage B2a v4, pre-registered (before any v4 data; user approved via src-5a)
- **Development (b2a3 + b2a are development data now; logs `~/ci_mpc_runs/b2a4dev/`):**
  - *Truth lookup fix:* `--truth-dt 0.01` (drop samples whose nearest peg_truth row is > 10 ms away) and
    `--held-tol 0.002` (drop samples where the truth |peg − TCP| is > 2 mm off its episode median: the peg is not held
    yet). On b2a3, factory flat 1-step goes 1.562 → **0.076 mm** (no-contact 0.259), and the factory proceed rule
    PASSES. The v3 defaults reproduce the v3 scores exactly (regression run).
  - *Proceed line fix:* the script now prints the full rule per set, flat-face condition included.
  - **The "dev frame anomaly" is not a frame error:** seated pegs sit within 0.05 mm of the logged hole xy on every
    dev episode. Mechanism, from per-sample diagnostics on b2a3 dev: 161 of 202 transitional samples are a flat-ended
    peg on the chamferless top face / rim (tip at the face ± 0.1 mm or above, 1–2 rim points). There the force is
    vertical and the hole's xy barely matters, so a 2 mm shift predicts the same (0.088 vs 0.094 mm). In the bore
    (> 1 mm deep, n 21) the 2 mm hole is 4× worse (2.31 vs 0.59 mm), but **the SDF is worse than no contact there**
    (0.59 vs 0.37 mm): at 0.05 mm radial clearance, tilt / pose errors of tens of µm put points into the wall and the
    stiff frictionless penalty model produces wall forces that are not there. A model limitation; no fix in v4.
  - *Tried and rejected as a scoring change:* wrong-geometry guards only on samples where the wrong contacts differ.
    "Contact set differs" holds on 92–99 % of samples, so nothing changes. "Contact force differs > 0.5 / 1 / 2 N" passes
    dev b2a3 only at 2 N, fails old b2a dev at 1 N (0.199 / 0.655 vs wrong 0.182 / 0.548 mm), and on that subset the SDF's
    6-step error exceeds the 0.5 mm-wrong geometry's (factory 1.48 vs 1.06 mm). Choosing the threshold that passes
    would be fitting the test. `--guard-subset` stays in the script as a diagnostic, **not scored**.
- **v4 = v3 + the truth lookup fix + the full proceed line. Metric 1, DM1, DM2 and the proceed rule unchanged from
  v3; guards on all transitional samples.** Score command (once, after logging):
  `~/IsaacLab/.venv/bin/python scripts/b2a2_predict.py --implicit 1 --truth-dt 0.01 --held-tol 0.002 --fit ~/ci_mpc_runs/b1v2/factory_7001 ~/ci_mpc_runs/b1v2/factory_7002 --score ~/ci_mpc_runs/b2a4/*`
- **Data:** 6 fresh insertions, `scripts/b2a4_log.sh` (same settings as b2a3, `~/ci_mpc_runs/b2a4/`). Factory
  offsets (1.6, −1.1), (−2.6, 0.4), (0.3, 2.7), (−1.2, −2.9) mm; dev round 8 (1.9, −0.9), (−0.5, −2.4) mm. An
  episode that fails to insert stays in the set.
- **Prediction from development data, stated now:** factory passes the proceed rule (b2a3: 0.44 / 0.42 vs
  no-contact, 2 mm guard 0.33 / 0.62, flat 0.076 vs 0.259 mm). **Dev fails the 2 mm guard** (b2a3: 0.98 / 0.96),
  for the mechanism above. If so, the model is not ready on chamferless tight holes. The next step is then the contact
  model (friction, softer wall contact or a compliant in-hand pose), not the scoring.

### 2026-10-29 21:27: H1–H3 push-stop 1.0 vs 0.5 mm (velocity default, paired starts): no effect; keep 1.0 mm
- `~/ci_mpc_runs/heldout_pushstop` (`heldout_summary.py`), resumed after the shutdown; 32 runs per arm.

  | task | 1.0 mm (velnom) inserted / contact median | 0.5 mm (velnom_ps05) | wrist max (median) 1.0 / 0.5 | slip med 1.0 / 0.5 |
  |---|---|---|---|---|
  | H1 | 14/15, 9.7 s | 14/15, 12.5 s | 13.7 / 19.5 N | 0.42 / 0.43 mm |
  | H2 (reported separately) | 3/5, 41.0 s | 3/5, 19.0 s | 9.7 / 14.8 N | 0.58 / 0.90 mm |
  | H3 | 5/12, 27.8 s | 7/12, 46.8 s | 23.6 / 21.7 N | 0.35 / 0.81 mm (max 7.0) |

- **H2, the target of the change:** the near-miss mechanism (stopped 1.03 / 1.09 mm short) did not occur. Every H2
  failure is gross: 1.0 mm 19.0 / 21.5 mm short, 0.5 mm 8.5 / 21.5 mm short. The two arms swap one start each
  ((0.77, −3.87) fails at 1.0 and inserts at 0.5; (−1.79, −1.40) the reverse): flips, not an effect.
- H3 +2 at n 12 is within H3's run-to-run noise (7/36 flips with identical code). H1: equal success, 0.5 mm is
  +2.8 s and +5.8 N wrist max. Slip roughly doubles on H2 / H3 with 0.5 mm (the longer final push).
- **Decision: keep the 1.0 mm default (user-confirmed via src-5a, 2026-10-30).** No success gain on any task, and
  higher force / slip. The flag stays available.

### 2026-10-29 18:45: CI-MPC stage B2a v3 on fresh insertions (b2a3, 4 factory + 2 dev): FAILS as registered
- `b2a2_predict.py --implicit 1 ... --score ~/ci_mpc_runs/b2a3/*` (log `~/ci_mpc_runs/b2a3v3dev/score_v3.log`), once.

  | fresh b2a3 | factory (trans n 105) | dev (trans n 202) |
  |---|---|---|
  | metric 1 vs no-contact (≤ 0.7×, 1- / 6-step) | 0.43 / 0.47 ✓ | 0.46 / 0.32 ✓ |
  | metric 1 vs wrong 0.5 mm (≤ 0.7×) | 1.00 / 1.05 ✗ | 1.05 / 1.09 ✗ |
  | metric 1 F6 vs wrong 0.5 mm (≤ 0.7×) | 0.85 ✗ | 0.98 ✗ |
  | DM1 (≥ 0.75 and ≥ no-contact + 0.10) | 0.94 vs 0.68 ✓ | 0.75 vs 0.67 (+0.08) ✗ |
  | DM2 (same) | 0.87 vs 0.91 ✗ | 0.87 vs 0.86 ✗ |
  | proceed: vs wrong 2 mm (≤ 0.7×) | 0.20 / 0.64 ✓ | **0.96 / 1.00 ✗** |
  | proceed: flat face SDF ≤ no-contact (1-step) | **1.562 vs 0.247 mm ✗** | 0.158 vs 0.303 ✓ |

  (The script's "proceed parts" line omits the flat-face condition; applied by hand.) **The proceed rule fails, so the
  model is not ready for B2b / B3.** Absolute: transitional 1-step 0.12–0.13 mm (no-contact 0.28), 6-step 0.46–0.67 mm.
- **Mechanism, factory flat face (diagnostic only, no re-cut; scratchpad copy of the script with per-episode prints):**
  in all 4 factory episodes the outliers are at t ≈ 4.3–6 s. The true geometry there puts the peg 11–28 mm *inside*
  the fixture (all 169 points in contact), and the plant is thrown ~190 mm. Cause: `peg_truth.npz` starts only at
  ≈ 5.6 s in these episodes, and `peg_geom` takes the nearest truth sample without a time limit. Samples at 3.5–5 s
  therefore use a 0.6–2.1 s-old truth: the peg still in its fixture (z 0.200 m) before the grasp, with the pre-grasp
  in-hand offset (−40.6 mm vs −47.7 mm once held). **A scoring-data bug (sample selection), not the implicit step.**
  The old B2a episodes did not have it (the dev check passed).
- **Independent of that bug, the model still fails:** dev's 2 mm guard (0.96 / 1.00: a hole 2 mm off predicts as
  well as the true one, the dev frame anomaly again), the 0.5 mm guard on both sets, and DM2 (the SDF adds nothing to
  the lateral sign).
- **Not done (would be a re-cut):** rescoring without the pre-grasp samples. A fix belongs in a new pre-registration
  (v4): require |t_truth − t| < 10 ms and the peg held (after the grasp), plus the dev frame anomaly first.

### 2026-10-29 18:31: CI-MPC stage B2a v3 development check PASSES (gate: flat-face position error, old B2a episodes)
- `b2a2_predict.py --implicit 1` on `~/ci_mpc_runs/b2a/*` (log `~/ci_mpc_runs/b2a3v3dev/dev_check.log`). Flat face,
  SDF vs no-contact 1-step / 6-step: factory (n 99) 0.157 / 0.806 vs 0.215 / 0.911 mm; dev (n 112) 0.137 / 0.582 vs
  0.257 / 1.015 mm. **No blow-up: the implicit step fixes v2's flat-face divergence (v2: 1.89 vs 0.24 mm).**
- Not part of the gate, recorded: flat-face F6 is worse with the SDF than with zero force (no-contact),
  0.68 vs 0.53 N (factory), 0.75 vs 0.60 N (dev). The SDF over-predicts flat-face force. The "B2a v2" verdict lines
  (old 0.5 mm guard on development data) fail as before. Transitional, development: factory 1-step 0.116 vs
  no-contact 0.273 mm, wrong 2 mm 0.250; dev 0.171 vs 0.241, wrong 2 mm 0.156 (the dev frame anomaly persists).
- Item 3 (one-time scoring on b2a3, PID 50058, core 11) started 18:31.

### 2026-10-29 17:40: CI-MPC stage B2, real-FR3 arm model (armid_1639), pre-registered: fit on the steps, validate on the sines
- **Code:** `scripts/real/arm_model_fit.py <run>` (offline, one thread). Coupled 6D model
  S Λ(q) S v̇ = clip(−D (v − v_d) − K e) + J̄ᵀ (τ_ns + τ_fc − τ_f) + b, with the logged K / D (2500 ×3 / 130 / 130 / 45;
  337 / 214 / 231 / 6.4 / 11.2 / 6.7), the controller's own pose error (quaternion vec), clamps, nullspace damping
  2.0, hybrid compensation 0.75 / 0.5 (real_robot_controllers.yaml). Λ, J, M from pinocchio (URDF + the Desk TCP) at
  the logged q. Fitted (17): true joint Coulomb scale per joint c_i (× identified F_c), tanh ε, viscous scale, Λ scale
  translation / rotation, 6 constant wrenches b. 1 kHz semi-implicit, damper implicit. Six sender stalls (23–151 ms)
  ± 0.2 s and non-Move samples masked (1.0 %).
- **Check (before any fit):** the reconstructed controller torque vs the logged tau_J_d: residual rms 0.05–0.22 Nm
  per joint (signal 0.24–1.37 Nm), median 0.00. The controller law, frames and signs are reproduced.
- **Fit:** one-step (0.1 s) pose error on the step segments (1158 windows, every 50 ms; 1 mrad weighted as 0.1 mm).
- **Validation targets on the sines, fixed before the fitted model was scored on them** (a debug run had scored the
  unfitted θ0 there: translation one-step 0.16 / 0.23 / 0.46 mm):
  - translation one-step (0.1 s) RMS < 0.1 mm per axis (the B2a-0 target);
  - translation sine gain within ± 0.05 and phase within ± 10° of the measured value at every frequency (whole
    segment simulated open loop from its start);
  - rotation: reported only (no prior basis for a target).
- Measured gains reproduce src-54's quick look (5 Hz: x 0.685, y 0.771, z 0.909; 0.3 Hz 0.99–1.00).
- **Result (18:15; `~/ci_mpc_runs/real/mpc_free/armid_1639/arm_model/`): FAILS as registered** (both inertia forms).

  | sines (validation) | fit 1: 2 Λ scales | **fit 2: 7 armatures** | target |
  |---|---|---|---|
  | translation one-step RMS x / y / z | 0.118 / 0.134 / 0.156 mm | **0.107 / 0.115 / 0.150 mm** | < 0.1 ✗ |
  | 0.6 s RMS (hold-still 6.0–6.4 mm) | 0.205 / 0.150 / 0.168 | 0.187 / 0.130 / 0.169 | – |
  | x, y gain / phase, 0.3–5 Hz | y 5 Hz 0.709 vs 0.771 ✗ | **all within ± 0.05 / ± 10° ✓** | |
  | z gain 3 / 5 Hz (measured 1.075 / 0.909) | 1.035 / 0.819 ✗ | 0.998 / 0.783 ✗ | ± 0.05 |
  | rotation one-step (hold 7.8–8.6 mrad) | 1.25 / 0.79 / 1.15 mrad | 1.16 / 0.75 / 0.89 mrad | report |
  | steps (fit set) one-step | 0.047 / 0.060 / 0.060 mm | 0.034 / 0.051 / 0.048 mm | – |

  - Fit 1's Λ scales came out 1.39 (translation) / 1.48 (rotation): the URDF arm is ~40 % too light. The URDF hand
    (0.71 kg) vs the Desk load (0.88 kg) explains little; the rotor inertia, missing from crba, explains it. Hence
    fit 2. Its armatures: 0.35 / 0.20 / 0.11 / 0.36 / 0.03 / 0.09 / 0.10 kg m² (j7 identified 0.046 on 2026-10-28).
  - Fitted true joint Coulomb ≈ 0.8–1.0 × the identified F_c (j1 1.36), viscous 1.5×, ε 4 mrad/s. The 0.75
    compensation therefore leaves ~0.1–0.25 F_c net. b = (0.23, 0.17, −0.38) N, the step shortfall.
  - **Remaining miss: z at 3–5 Hz.** The real arm resonates in z (gain 1.075 at 3 Hz) and the model is too damped
    there. The steps carry little 3–5 Hz content, so the fit cannot see it (mechanism not identified: damping /
    Λ_z / a libfranka filter are candidates).
- **Dev lever after the registered test (the sines are development data from here):** command transport delay
  (fixed, armature model). 2 ms: one-step 0.115 / 0.113 / 0.152 mm; 5 ms: 0.114 / 0.146 / 0.161 (a1 to its 1.0
  bound, c1 2.5). **Delay loses:** the armature already removed the phase lead (x 5 Hz −23.4° vs −25.6° measured).
  Default stays 0 ms. (The gain/phase reference followed the shifted command in those two runs; fixed.)
- Whole-segment open-loop replay of rx 5 Hz runs through a 151 ms stall (masked in the window scores, not in the
  replay). In reality the controller held the pose during the stall, so ignore that row.
- **Next options (stage B owner / src-5a):** (a) accept fit 2 for B2 (x / y pass, z 0.15 mm one-step, 0.17 mm at 0.6
  s; that is 10× better than the quasi-static 0.6 mm); (b) refit on steps + sines and validate on a fresh armid run
  at the next robot session (one more `mpc_free_space_session.sh armid`, ~5 min), adding z chirps 2–6 Hz;
  (c) the 7-DOF joint-space replica (nullspace dynamics in the plant).

### 2026-10-29 17:00: real-arm approach false trigger: tare after >= 10 mm of descent (src-54's approach_1649, offline)
- src-54 (real FR3, 4 cm free-air descents at 5 / 10 / 20 mm/s x 5, tare at the top after an upward move): the stage-A
  contact detector (50 ms mean of -O_F_ext_z - tare > 1 N) false-triggers 15 / 15. Cause: a +-~1.7 N joint-friction
  state set by the last motion direction (a descent swings the estimate +3.1-3.6 N, flat, survives the stop).
- Offline (raw.npz, TCP z by FK at 200 Hz): **90 % of the plateau only after 5-9 mm of descent** (all speeds). Emulated
  tare after d0 mm of descent, worst max |50 ms mean - tare| over the rest of the descent (15 descents): **5 mm 1.52 N,
  8 mm 0.68, 10 mm 0.59, 12 mm 0.61, 15 mm 0.46 N.** Tare after >= 10 mm + a 1.5 N threshold: ~2.5x margin; 1 N needs
  >= 15 mm.
- Consequence: stage A's first approach (from 10 mm above, after a descending move) is fine with a >= 10 mm descent
  before the tare; every probe press (1 mm hover, lateral move, press) would false-trigger on the real arm: needs a
  lift-and-descend before each tare (~2 s / probe) or a sign(last dq) x friction correction. The sim's wrist observer
  has no direction state (CI_TAU_SOURCE=franka only partly). Asked src-54 for a closed-loop confirmation next session.

### 2026-10-29 16:00: stage A pipeline (opt-in flags) + D1 baseline, v3 vs v5-clamp (peg, `~/ci_mpc_runs/stageA`)
- **Flags (probe strategy, default path unchanged):** `--known-grasp` (truth part bottom from the bounding box after the
  grasp: tip height + xy offset shift the model frame; no calibration touch; the first flat contact still sets the
  surface height = the camera z error), detector `--pos-noise 0.002 --pos-noise-z 0.0005 --seed N` (camera estimate;
  z from a top-face plane fit is better than edge xy), `--prior-sigma 0.002` (N(estimate, 2 mm) belief prior instead
  of uniform), `--smooth-approach 0.02` (decelerating ramp gap / 0.15 s, 2-20 mm/s, to the hover height; observer
  Fz > 1 N stops it). res.json: `hole_est_err_mm` (estimate - truth), `approach` (peak speed, speed at the first
  observer contact, peak jerk; the jerk is triple-differentiated and noisy: comparative only). `peg_truth.npz`: 20 Hz
  truth part / TCP pose (for B1). `peg_benchmark.sh` SEEDS env; `scripts/queue_stage_a.sh` for H1 / H2 / H3 / H5.
- **D1 (camera seeds 1-20; true estimate errors 0.9-3.2 mm), plain push after the search, v3 vs v5-clamp (one lever):**

  | likelihood | inserted | contact median / mean / p90 | wrist peak median / p90 | speed at contact (median) |
  |---|---|---|---|---|
  | v3 | 19 / 20 | 16.1 / 29.7 / 73.9 s | 9.0 / 21.5 N | 0.1 mm/s |
  | v5-clamp | 19 / 20 | 30.4 / 30.0 / 53.2 s | 8.4 / 19.9 N | 0.1 mm/s |

  Paired: v5-clamp faster on 6 / 20 (sign test p 0.12), means equal (+0.3 s). **Equal; v3 kept for the baseline**
  (established default; v5-clamp is not validated on H). Both fail seed 3 only: the camera error on the peg detection
  put the grasp 3.9 mm off-centre in x; three probes sat 2.6-3.0 mm deep in the chamfer ~1 mm off the axis and the
  push stalled (mechanism open; a 3.5 mm grasp offset at seed 8 inserted). Camera noise on the peg detection gives
  grasp offsets up to ~4 mm along the pads (known to the controller with --known-grasp).
- **The stage-A detector noise also hits the peg grasp (not intended: stage A = camera error on the hole; peg-grasp
  noise belongs to stage D, src-5e).** Over the D1 seeds (19 parsed): in-hand xy offset median 1.52 mm, > 1 mm 12 /
  19, **> 2 mm 7 / 19 (37 %)**, > 3 mm 3 / 19; along the pads x -3.93..+3.52 mm, across y -0.45..-0.26 (the grasp
  tilt); axial tip height -0.85..+1.38 mm vs nominal. The running held-out queue keeps it (B compares on the same
  seeds, paired). For later stage runs: detector / demo `--noise-names hole` (e78865a) puts the error on the hole only
  (draws kept, so seed N gives the same hole error with or without peg noise).
- **Two baselines (labels; src-5e / user):**
  - **Stage A (official, what stage B must beat): `~/ci_mpc_runs/stageA/clean`**, `NOISE_NAMES=hole` (camera error on
    the hole only), D1 20 seeds (v3) + H1 15 / H2 5 / H3 12 / H5 10, domain 76, cores 16-31. Started 16:20.
  - **2026-10-29 16:30 STOPPED for a robot session (src-54).** Done: heldout H1 friction 0.5 3/3, friction 1.0 2/3,
    tilt 2 deg 3/3, grasp offset 3/3; clean D1 partial. Resume (after "robot session ended"): the same two commands with
    `SKIP_DONE=1` (peg_benchmark.sh keeps runs with res.json; the run that was killed mid-way has none and reruns).
  - **Stage D reference: `~/ci_mpc_runs/stageA/heldout`** (and the D1 table above, `~/ci_mpc_runs/stageA/d1`): the same
    seeds with the error on the peg detection too (grasp > 2 mm off in 37 %); paired by seed with the clean runs.
- Video: `headless_impedance_sim.py --record-video` (`VIDEO=path.mp4`), first run
  `~/ci_mpc_runs/video/peg_probe_2_0/peg_probe_2_0.mp4` (current pipeline, 2 mm offset, inserted).

### 2026-10-29 12:00: real-arm force estimate (O_F_ext_hat_K) reads joint friction: two-regime model (src-54's logs, offline)
- **Static (breakaway ramps, per-ramp tare, samples until 0.1 mm motion), slope of O vs the friction-held commanded
  force S = K(p - x) + F_ff:** `probe_1550` (no compensation) x 0.13-0.15, y 0.23-0.29, z 0.37; `probe_1714`
  (coulomb 0.5 at rest) 0.44-0.94 ("-" ramps higher): the compensation adds commanded joint torque that friction also
  holds and S does not contain, so O reads a fraction of the total held commanded torque. **Corrects the earlier
  "~0.75" (global tare, wrong).**
- **Sliding (free-space MPC `all_1627 / 1709 / 1724`, |v| > 10 mm/s, true external force 0):** O along the velocity
  median +1.71 / +1.91 / +1.73 N (per axis 1.4-1.9 N), independent of the velocity compensation (0 / 0.75): O reads
  about the full kinetic friction in motion. Static |O| 0.8-1.2 N median (held residuals).
- **Joint level, sliding (17 real move_to_start logs `<session>/move_*.npz`, measured tau_J and tau_J_d at 1 kHz):**
  tau_J - tau_J_d along sign(dq) while moving, median: j1 -0.73 / j3 -0.77 / j4 -0.75 Nm vs identified Coulomb
  0.82 / 0.77 / 0.88; wrist j5 -0.30 / j6 -0.20 / j7 -0.22 vs 1.16 / 0.71 / 0.40 (j2 gravity-confounded, -3.9). The
  torque sensors sit after the friction (tau_J = tau_d - friction): an estimate from tau_J vs the command reads the
  full kinetic friction on j1 / j3 / j4, ~0.25-0.55 of it on the wrist. Static per-joint alpha needs src-54's new
  recorder (27700c9: `<session>/robot_state.npz`, 200 Hz, tau_J, tau_J_d, tau_ext_hat_filtered, O_F_ext_hat_K) from
  the next robot session on. Consequence for probes on the real arm: the tare at a static hover carries held friction, a press
  held by stiction reads ~0.1-0.4x the held part, and every lateral move reads ~1.7 N along the motion.
- **Sim model (opt-in):** `CI_TAU_SOURCE=franka` in factory_fr3: observer torque = wrist + alpha (tau_cmd - wrist),
  alpha static 0.25 / kinetic 1.0 (`CI_FRANKA_ALPHA`), tanh blend over |dq| 0.01 rad/s.
- **Check (batched breakaway, observer slope vs feedforward while static, friction scale 1.0):** wrist +x 0.01 / -x
  -0.01 / +y 0.04 / -y -0.04 / +z 0.00 / -z 0.02 (reads no held friction); **franka +0.05 / +0.44 / 0.26 / 0.22 / 0.29 /
  0.25** vs real (no compensation) x 0.13-0.15, y 0.23-0.29, z 0.37: y matches, z a bit low, x asymmetric. Breakaway
  forces differ between the two runs by up to 0.8 N (y 1.27 vs 2.04) although the observer does not enter the control
  law: run-to-run variation of the stiction state. Sliding regime not checked in sim yet.
- **franka-observer data** (`collect_franka_s1.npz`, 10201 probes, 256 envs, sff 5.0, seed 1; stopped at 10201 /
  10240): vs v5's data (k < 20) Fz +0.3-0.6 N, lateral +0.2 N, engagement unchanged (49 vs 46 % at r < 4 mm).
  v5f = trained on it (v4 recipe, `--rcorr-clamp`: table held at -1.74 beyond 9.5 mm). Offline search replay, the
  correction ON, median error / P(2 mm), sensor errors x0 / x1 / x2:

  | model | held-out pipeline sweeps2 (31 runs) | franka-observer batched (41 runs, 20 % split) |
  |---|---|---|
  | hand | 1.79 / 2.00 / 2.00 mm | 2.25 / 2.10 / 2.09 mm |
  | v3 | 1.83 / 1.80 / 2.30 mm | 3.16 / 2.96 / 3.32 mm, P 0.24 |
  | **v5-clamp** | **1.58 / 1.49 / 1.57 mm**, P 0.43-0.46 | **1.31 / 1.26 / 1.17 mm**, P 0.42 |
  | v5f | 1.86 / 1.53 / 1.40 mm | 1.38 / 1.70 / 1.55 mm (in-sample: v5f trained on all franka runs) |

- **v5-clamp is robust to the friction-reading observer** (beats v5f even on v5f's own training runs); training on
  the franka observer adds nothing. **v3 is brittle to it** (worse than the hand model there; v3 also never saw
  batched probes, so partly a sim-domain shift). For real-arm probing v5-clamp is the better-placed candidate; the
  alpha model itself waits for real per-joint data (src-54's recorder). v5f not saved as a model.

### 2026-10-29 11:30: NIST H5 asset fidelity (item 4) + the systematic -0.3 mm in-hand y offset (`~/ci_mpc_runs/h5/assetcheck`)
- **Resolution vs clearance:** every NIST plug is 50 mm at SDF 256 (0.195 mm voxels) vs per-side clearance 0.048
  (round 4) - 0.13 mm (round 12); sockets 25 mm at 512 (0.049 mm). Collision meshes: NIST sockets 16 (rect) / 48
  (round) vertices, dev sockets 1024. Single-lever variants (`scripts/isaac/nist_asset_variants.py` ->
  `~/ci_mpc_assets/nist_var/{base,plug1024,plughull,densesock}`), insertion check at offset 0 with the H5 round-1
  plain command (asset check, not an H5 result).
- **rect 12 at 0 inserts with every variant:** base 15.7 s (depth err 0.08 mm), plug1024 6.2 s, plughull 9.5 s
  densesock 6.5 s. round 4 at 0: base 5.9 s, plug1024 5.9 s, **plughull FAILED** (depth err 2.87 mm, 27.3 s: PhysX's
  default 64-vertex hull limit coarsens the 154-vertex cylinder vs 0.048 mm per side; inferred). **Verdict: no asset
  change (base inserts at 0 on both tight parts; the hull variant is a regression for round parts), no H5
  re-measurement for this.** H5 r1's failure at 0 was the search path, not the asset: in both runs the peg sits
  ~0.3 mm off the TCP in hand y (> rect 12's 0.078 / 0.113 mm per side), probe 0 lands on the rim; r1's next probes
  went 1.6-4.3 mm away (belief std stuck 5.1 mm), the base check's went 0.15 mm off and dropped in.
- **The -0.21..-0.38 mm in-hand y offset (all scenes, src-f1) is a grasp-induced tilt, realistic:** static geometry is
  symmetric (finger joints j1 = j2 to 0.001 mm; finger collision boxes mirrored in hand y, pads parallel; TCP on the
  centre line). Live truth through a grasp (`object.json`): as the fingers close on the standing peg it tilts
  -0.43 deg in the finger plane about its base on the table; 40 mm (grasp to bottom) x tan 0.43 deg = 0.30 mm. Inferred
  cause: the hand is slightly off the peg centre at grasp, the first finger tips the top until the second clamps.
  Kept as part of the task (a real arm grasping a standing peg does the same); a grasp-strategy lever is src-f1's.
  **Correction (src-f1):** `--grasp-settle 0.0003` cut the TCP error at grasp 1.48 -> 0.30 mm but the offset stayed
  (round 8 -0.26 -> -0.23, rect -0.21 both): the approach error is not the main driver; the tilt comes from the
  closing itself (contact order, pad friction or the finger drive). Open, low priority (per-finger contact timing).
- Pre-grasp the standing pegs also rest tilted (one 1.47 deg about world y at spawn): not investigated.

### 2026-10-29 03:00: likelihood v5 (trained on batched sim probes only, peg only): equals v3 on held-out pipeline probes
- Data: `batched_collect.py --envs 256 --sff 5.0 --seed 0` (step 5c calibration), 10165 probes / 256 envs (stopped
  at 10165 / 10240: 49 envs still finishing; the loop waits for every env), Fz median 4.64 N, engaged by r 0-4 /
  4-5.5 / 5.5-9 mm 64 / 38 / 38 % (pipeline 74 / 43 / 35). Trained with the v4 recipe on batched only
  (`merge_probe_datasets.py` + `train_probe_likelihood.py --train-filter batched --val-filter sweeps2 --val 1.0`).
- **Held-out validation = pipeline sweeps2 w0_e009-e039** (31 runs, 1240 probes; e000-e008 are the sff calibration set,
  src-5e). v3 never saw sweeps2. New `--eval MODEL` scores a saved model on the same runs. Replay "search" (probes
  before the first > 1 mm sink), median error / P(within 2 mm), sensor errors x0 / x1 / x2:

  | model | with distance-prior correction | without (fair offline: the replay shares the prior bias, 2026-10-26) |
  |---|---|---|
  | hand | 1.79 / 0.47, 2.00 / 0.40, 2.00 / 0.41 | |
  | v3 (pipeline probes) | 1.83 / 0.33, 1.80 / 0.36, 2.30 / 0.32 | **1.01 / 0.64, 0.90 / 0.66, 0.94 / 0.63** |
  | v5 (batched probes) | 3.63 / 0.12, 3.08 / 0.13, 3.20 / 0.15 | **1.10 / 0.63, 0.97 / 0.63, 0.91 / 0.63** |

- **v5 = v3 offline** (without the correction both reach ~1 mm, P2mm ~0.63-0.66): the batched sim transfers to the
  pipeline for the peg. With the correction v5 is worse offline; the correction is for closed loop (the belief chases
  its own probes; the replay cannot show it). v5's table matches v3's in 0-9 mm (+1.15..-1.12 vs +1.07..-0.99) and is
  steeper beyond 10 mm (batched has no probes there). Search-phase features match (r, tip, Fz, lateral, lateral
  direction cos +0.44 vs +0.53 engaged).
- Saved `ci_mpc_planner/models/probe_likelihood_v5_batched.npz` ("batched, peg only"). **Closed loop running:** D1,
  plain probe, R2 settings, v3 vs v5 interleaved, 2 repeats, one instance (`~/ci_mpc_runs/vec/v5_d1/queue.sh`).
- **Closed-loop D1 (peg; plain probe, R2 settings; distance-prior correction ON, each model its own table):**

  | model | inserted | contact median / mean | per-repeat median |
  |---|---|---|---|
  | v3 | 20 / 20 | 30.2 / 37.3 s | 31.5 / 28.9 s |
  | v5 | 20 / 20 | 33.7 / 46.7 s | 38.2 / 30.5 s |

  Paired by offset: v5 faster on 5 / 10, median diff -4.3 s, mean +9.4 s; repeat noise is large (v3 at 5,0: 95 vs
  12 s). Consistent in both repeats: v5 slower at 3,3 (115 / 62 vs 17 / 11 s) and -3,0 (102 / 62 vs 29 / 27 s),
  faster at 5,0 / 0,4 / -5,0. **Verdict: v5 = v3 on D1 within noise (no regression, no gain).** v5's table beyond
  10 mm is extrapolation (no batched probes there) and the belief grid (+-6 mm) reaches it.
- **Held-out R set (1 repeat each, same settings): v3 10 / 10, contact median 23.1 / mean 25.7 s; v5 10 / 10, 43.8 /
  43.7 s;** paired v5 - v3 median +18.9 s, v5 faster on 2 / 10 (worst: -2.72,-2.08 96 vs 18 s; -1.20,-4.36 84 vs
  50 s). **Negative for v5 on contact time** (success equal). With D1 (slower at 3,3 / -3,0) the closed-loop picture
  matches the offline one with the correction on (v5 3.1-3.6 vs v3 1.8-2.3 mm). Running: table-swap arm (v5 network +
  v3's table) at D1 3,3 / -3,0, 2 repeats (`~/ci_mpc_runs/vec/v5_r/swap`).
- **Table swap (v5 network + v3's distance-prior table), D1:** -3,0 26.0 / 25.8 s (v5 102 / 62, v3 29 / 27); 3,3
  30.4 / 51.0 s (v5 115 / 62, v3 17 / 11). **v5's slowdown is mostly its own table, not the network.** Running on R
  (1 repeat each, `queue2.sh`): v5 own table clamped beyond 9 mm (no batched probes there; keeps v5 sim-only) and
  v5 + v3's table.
- **R set, v5 with its own table held constant beyond 9 mm (`v5_clamp9`, sim-only): 10 / 10, contact median 23.9 /
  mean 25.3 s vs v3 23.1 / 25.7 s (v5 unclamped 43.8 / 43.7);** paired vs v3 median +0.5 s. **The extrapolated table
  beyond the batched data was v5's whole closed-loop deficit; clamped, v5 (trained on sim probes only) = v3 on R.**
  Saved `ci_mpc_planner/models/probe_likelihood_v5_batched_clamp.npz` (peg only, opt-in). Trainer option
  `--rcorr-clamp` (data-driven: holds the table beyond the p99 training distance, 9.45 mm for this data = one 0.5 mm
  bin later than the tested model; default off). Not a default: H1-H4 first, and the model is peg-only.
  **R is no longer clean for v5-clamp** (the 9 mm clamp was chosen after seeing v5's unclamped R result); a peg-only
  held-out read for it would be H1. The v5 + v3-table R arm was skipped (the clamp answers it; src-5e).

### 2026-10-29 00:00: vectorized step 5c: press calibration: batched sff 5.0 matches the pipeline (peg only, `~/ci_mpc_runs/vec/step6`)
- Batched replay of the 320 step4d probes at press / hold feedforward 3.0 / 3.5 / 5.0 N (one lever) vs the pipeline
  (aligned true force, `holds_all_lag.npz`); tip classes (flat / > 0.3 mm / > 3 mm), engaged = tip < -0.3 mm:

  | | pipeline | sff 3.0 | sff 3.5 | **sff 5.0** |
  |---|---|---|---|---|
  | hold Fz median [N] | 4.81 (true) | 2.20 | 2.91 | **4.32** |
  | lateral abs(F) median [N] | 1.19 | 0.51 | 0.57 | **1.06** |
  | engaged r 0-4 / 4-5.5 / 5.5-9 mm | 74 / 43 / 35 % | 49 / 14 / 11 | 37 / 0 / 4 | **66 / 44 / 35** |
  | same, probes k < 12 | 45 / 0 / 0 % | 45 / 20 / 5 | 34 / 0 / 0 | 50 / 35 / 5 |
  | tip-class agreement (all / k < 12) | self 0.47-0.50 | 0.47 / 0.73 | 0.51 / 0.83 | **0.66** / 0.73 |

- **sff 5.0 matches force and the engagement distribution.** The far-from-hole "engagement" of late probes (in-hand
  slip, tip = TCP - offset) appears in the batched sim too once it presses as hard: slip is a press-force effect in
  both, not a pipeline-only artefact. Agreement 0.66 is above the pipeline's agreement with itself.
- Early probes (k < 12, little slip): pipeline never engages beyond 4 mm; batched sff 5.0 does at 4-5.5 mm in 35 %
  (n 20): small sample, chamfer-edge contact under the harder press; watch in v5.
- Replay script now writes partial results every 400 steps (two runs lost to the 90 min timeout on the shared GPU).
- **v5 collection started 00:01** at `--envs 256 --sff 5.0 --seed 0` (`~/ci_mpc_runs/vec/step5/collect_s0_sff50.*`).

### 2026-10-28 (evening): RETRACTION: there is no pipeline observer over-read; the wrist F/T log is 0.23 s late (step 4c / 4d / 5a / item 3 force numbers were an alignment artifact)
- `wrist_ft.csv` stamps (Kit timeline at render frames, ~60 Hz) are **0.23 s ahead of** the joint-state header stamps
  (Isaac stamps /joint_states ~0.24 s behind /clock: already in compare_wrench.py since 2026-10-23, dropped later).
  Two independent checks: (1) at each probe press the TCP stops (joint clock) and the observer rises at the same
  instant (median 0.000 s, 33 presses), the wrist Fz 0.246 s later; (2) the observer-vs-wrist Fz cross-correlation
  peaks at +0.230 s in every episode (0.95-0.97; nofric 0.235 s). All earlier comparisons interpolated the wrist at the
  joint stamps without the lag, so the "true" hold window started before the press force was built up.
- **Aligned (`hold_forces.py` / `joint_residual.py` now estimate the lag per episode): observer - true Fz -0.06 +-
  0.20 N over 325 holds (median 4.73 vs 4.81 N), lateral 1.18 vs 1.19 N; Isaac's effort state = J_hand^T (true wrist
  wrench) per joint to <= 0.03 Nm (corr 0.99-1.00); nofric_e001 -0.07 +- 0.29 N.** The pipeline observer is right in
  contact, as it was for known wrenches (2026-10-23).
- **Retracted:** "pipeline observer over-reads +1.42 N in contact" (step 4c / 4d), "v3 / v4 trained on an
  over-reading force" (they were trained on a force that matches the true force), the item-3 "1.8x in the effort
  state / mostly joint friction" result, and the step-5a reading "batched force within -0.3 N of the true force".
- **Corrected picture: the press itself differs.** Pipeline true hold force 4.81 N median vs batched 2.20 N (sff 3.0)
  / 2.91 N (sff 3.5); the command is ~3.5 N (ff 3 + 500 N/m x hold). Consistent with step 4b mechanism 2 (pipeline
  1.4 N above the impedance law, batched 0.85 N below): joint stiction keeps the pipeline arm preloaded from the
  deeper press command (up to K x 6 mm + 3 N), while the batched arm stalls short (step 4b: "stalls in the stiction
  band"). This, plus the confirmed pipeline in-hand slip, is the remaining fidelity gap; the v5 collection
  (batched, sff 3.0) was stopped at 19:38 before saving anything.
- Real-arm O_F_ext_hat_K result (held friction read as force, slope ~0.75) is unaffected (no wrist log involved).
- **Slip in the v3 / v4 training data** (likelihood sweeps + sweeps2, 99 episodes with >= 4 probes > 6 mm from the
  hole): per-episode linear fit of the far (flat-face) tips vs probe index: median -0.009 mm / probe; fitted tip at
  k 39 median -0.32 mm, p10 -0.85 mm; 54 % of episodes drift past the 0.3 mm "sunk" threshold by the last probe.
  Candidate lever (one at a time, after v5): v4 retrained on drift-corrected tips (tip - slope x k per episode).

### 2026-10-28 (evening): Isaac scene with the real FR3's identified joint friction does NOT match the real Cartesian breakaway (`~/ci_mpc_runs/vec/step6/breakaway_real1028`)
- `fr3_scene_real1028.usd` = `prepare_scene.py --params ci_mpc_sysid/config/fr3_joint_params_sim_real20261028.yaml`
  (real joint ID 2026-10-28: Coulomb / viscous per joint, static = max(static, Coulomb), j5 viscous 0, armature j7
  0.046, j1-j6 default; offsets dropped, not representable) + `isaac_pick_place_nofc.yaml` (no compensation, as on
  the robot). Batched: `FR3_PARAMS=<that yaml>` (factory_fr3, opt-in). Pipeline breakaway at the probe pose,
  symmetric / bias [N, Nm]:

  | scene | x | y | z | rx | ry |
  |---|---|---|---|---|---|
  | real FR3 (warm / cold) | 1.37 / 1.43 | 0.86 / 0.80 | 1.15 / 1.25 | 1.24 / 1.56 | 0.68 / 0.61 |
  | **real1028 (identified joints)** | **2.33 / -1.78** | **1.68 / +0.38** | **1.69 / -1.23** | +1.16, - none to 2 | 0.87 / +0.59 |
  | realfric (j1-4 x0.5, 10-27) | 1.49 / -0.91 | 1.08 / +0.42 | 1.40 / -0.65 | >= 1.55 | 0.57 / +0.34 |
  | nominal | 2.33 / +0.78 | 1.84 / +0.04 | 2.33 / +0.29 | | 0.54 / 0.00 |

- **The identified joint friction gives 1.4-2x the real Cartesian breakaway** (x 2.33 vs 1.37, y 1.68 vs 0.86), no
  better than the nominal scene in x / y. Same finding as src-54's J^T check (entry above): on the real arm the
  Cartesian breakaway sits below what its joint friction implies (joints preloaded near slip after the last motion);
  PhysX joint friction from rest has no such preload. **realfric (joints 1-4 at half the nominal, below the measured
  joint values) stays the Cartesian match; real1028 is not handed out as a default.** j7 armature 0.046: ran without
  wrist chatter in this run (breakaway only; no motion test).
- Faithful version would be a joint friction model with preload state (stick-slip with memory), not static values.

### 2026-10-28 (evening): vectorized step 5a: batched observer vs pipeline TRUE force on the validation set (peg only, `~/ci_mpc_runs/vec/step5`)
- Batched replay of the 8 step4d episodes (pipeline with wrist F/T, 320 probes; `fidelity_probe_replay.py --sweeps
  ~/ci_mpc_runs/vec/step4d`, `replay_val.npz`, 35 min with src-f1's instances on the GPU). Per-probe tared force,
  median [IQR] (batched: CI_TAU_SOURCE=wrist observer incl. the episode's sensor model; pipeline true: wrist F/T per
  hold, `holds_all.npz`):

  | source | Fz [N] | lateral abs(F) [N] |
  |---|---|---|
  | batched observer | 2.20 [1.40 3.31], mean 2.45 | 0.51 [0.27 1.29] |
  | **pipeline true (wrist F/T)** | **2.72 [1.53 4.06], mean 2.78** | **0.80 [0.44 1.38]** |
  | pipeline observer (what v3/v4 trained on) | 4.75 [3.06 5.42], mean 4.16 | 1.19 [0.83 1.85] |

- **Force: batched is within -0.3 N (mean) / -0.5 N (median) of the pipeline's true force, vs -1.7 / -2.6 N against
  the pipeline observer.** Lateral 0.3 N lower. Passes as a distribution match for v5 (decision: true force, no
  80 % class target).
- **Geometry does not match as well:** tip-only classes (flat / sunk 0.3-3 mm / in hole > 3 mm) pipeline 126 / 139 /
  55, batched 208 / 85 / 27; agreement 47 % (= the pipeline's agreement with itself, 47-50 %, step 4c). On flat both
  agree (tip diff 0.04 mm median); where the pipeline sinks the batched peg sinks less (median +0.49 mm in class 1,
  +3.4 mm in class 2). Engaged fraction by radius: r < 4 mm pipeline 85 % vs batched 54 %, 4-5.5 mm 60 vs 19 %,
  5.5-9 mm 47 vs 19 %. **Batched under-predicts engagement off the hole by ~2-3x** (mechanism open: chamfer contact /
  peg compliance / the pipeline's stiction-held press; pipeline repeat noise is large but not 3x). A likelihood trained
  on batched data will read "flat" more often at 4-9 mm; check v5 on these 320 probes before any benchmark.
- Calibration touch: z_bias log 0.63 mm vs batched 0.08 mm, corr 0.999, diff sd 0.03 mm: a constant 0.55 mm
  definitional offset, not a fidelity gap (flat tips agree).
- **Step 5b, press lever (one change: press / hold feedforward 3.0 -> 3.5 N, `--sff 3.5`, `~/ci_mpc_runs/vec/step6/
  replay_sff35.npz`): negative.** Batched Fz now 2.91 median / 3.06 mean (pipeline true 2.72 / 2.78), but engagement
  went DOWN, not up: tip classes 244 / 54 / 22 (was 208 / 85 / 27; pipeline 126 / 139 / 55); engaged r < 4 mm 42 %
  (was 54, pipeline 85), 4-5.5 mm 10 % (19, 60). The press force does not explain the gap.
- **Likely mechanism: the pipeline's "sinking" is cumulative peg slip in the grasp, not hole geometry.** Probes far
  from the hole (r > 6 mm, flat face only) drift down monotonically over the episode in the pipeline (ep 6: -0.09 ->
  -0.91 mm over 10 far probes; ep 0 0.02 -> -0.44; ep 4 -0.15 -> -0.60), batched stays within -0.16 mm. The tip is
  TCP - fixed offset, so a peg pushed up into the fingers reads as a sunk tip. (Already found 2026-10-27, entry
  "vectorized step 4" mechanism 1 / step 4b; re-found here before reading it.)
- **Ground truth (nofric_e001 = w0_e001 on the frictionless arm + no compensation, `peg_slip_hand_mm` from src-f1's
  66aa91b):** after 40 probes the peg moved **z -2.11 mm (up into the fingers), x +3.44 mm (along the pads)** in the
  hand frame; far-probe tips -0.08 -> -1.22 mm. So the slip is the pipeline grasp, not arm friction, and it also
  shifts the probe xy by up to ~3 mm (the likelihood's TCP-relative positions). (The detections bag did not help:
  /perception/detections carries only the hole "box".) Decision: **v5 trains on batched data** (no slip, labels =
  true tip), collection released 19:35 at 256 envs (VRAM: src-f1 runs 6 instances); v3/v4 labels carry slip.
  Open for the real arm: does the real Franka Hand (70 N, rubber pads) slip? If so the real tips drift as in the
  pipeline and need a re-touch / slip estimate (src-f1's suggestion: tip = TCP - (offset + slip)).
- **Item 3, observer contact over-read vs arm joint friction (same episode, one lever):** observer - true Fz
  +1.54 +- 1.49 N with friction (w0_e001) vs **+0.87 +- 1.14 N without** (true press 2.75 -> 3.48 N; ratio observer /
  true 1.75 -> 1.11). Per joint (`scripts/isaac/joint_residual.py`, all step4d holds): the effort state changes by
  ~1.8x J_hand^T (true wrist wrench) on j2 / j4 / j6 (+2.49 vs +1.36, -2.18 vs -1.28, -0.43 vs -0.25 Nm), i.e. the
  over-read is already in Isaac's effort state, not in the observer math. Most of it goes with joint friction (posture
  differs without friction: null-space drift, a confound). Batched (wrist source) is unaffected.

### 2026-10-29 (17:10): CI-MPC stage B2a v3, pre-registered (before any v3 data): implicit contact step, decision metrics, proceed rule
- **Change vs v2 (correctness fix):** linearly implicit Euler on the stiff terms, per sub-step
  (Λ − dt J_v − dt² J_x) Δv = dt (F + dt J_x v), with J_x = −K + ∂F_contact/∂x (finite differences) and J_v = −D.
  `scripts/b2a2_predict.py --implicit 1`. Development check, before any fresh data: on the old B2a episodes the
  flat-face SDF error must be ≤ the no-contact error (no blow-up).
- **Data:** 6 fresh insertions (4 D1, 2 dev, new offsets; `~/ci_mpc_runs/b2a3/`), same fit episodes (b1v2
  factory_7001 / 7002, free space).
- **Metric 1, unchanged from B2a / v2:** transitional set, SDF 1-step and 6-step position error ≤ 0.7 × no-contact
  and ≤ 0.7 × wrong 0.5 mm; 6-step contact force error ≤ 0.7 × wrong 0.5 mm; n ≥ 50.
- **Metric 2, decision level** (what the MPC uses; transitional samples):
  - **DM1 depth outcome over the 6-step horizon:** "deeper" if the peg tip sinks > 0.1 mm, else "stall". Balanced
    accuracy of each model's predicted class vs the logged one. **Target: SDF ≥ 0.75, and SDF ≥ no-contact + 0.10.**
  - **DM2 lateral correction sign:** on samples where the logged lateral TCP displacement over the horizon is
    > 0.05 mm, does the predicted displacement point within 90° of the logged one? Agreement rate. **Target:
    SDF ≥ 0.75, and SDF ≥ no-contact + 0.10.**
  - Wrong 0.5 / 2 mm are reported against both.
- **Proceed rule (src-5e):**
  - Go on to B2b / B3 if, on both sets, the SDF plant beats no-contact *and* the 2 mm guard (≤ 0.7×) at 1 and 6
    steps, and the flat-face SDF error ≤ the no-contact error, even if the 0.5 mm guard fails. That limitation is
    then recorded, and the decisive test is closed-loop B3 vs the clean stage-A plain push in Isaac.
  - If no-contact or the 2 mm guard fails, the model is not ready.

### 2026-10-29 (16:45): CI-MPC stage B2a v2, pre-registered: the same forward-prediction test with the dynamic arm model, on fresh insertions
- **Changes vs B2a**, development on the b1v2 fit episodes and the B2a episodes (now development data):
  - **Arm:** coupled Cartesian dynamics with the operational-space inertia Λ(q) from pinocchio (with the scene's
    armature), the controller's own damping 2√K √Λ_ctrl, its reconstructed integrator, its velocity-mode friction
    compensation (known, from the joint velocities), the desired twist and the ±18 N clamp. Fitted: only F_s and b
    per axis, on free space. Free-space one-step RMS on a held-out episode: 0.139 / 0.106 / 0.188 mm (B2a
    quasi-static: 0.6 mm).
  - **SDF:** rim rounding ρ 20 µm (was 0.2 mm, wider than the dev hole's 0.025 mm radial clearance).
  - `scripts/b2a2_predict.py` (sub-stepped at the 240 Hz trace rate, 0.1 s and 0.6 s horizons).
- **Data:** fit episodes unchanged (b1v2 factory_7001 / 7002, free space only). **Scored: 6 fresh insertions**
  (`~/ci_mpc_runs/b2a2/`): D1 offsets (0.71, −0.71), (−1.77, −1.77), (2.5, 1.0), (−1, 2.8) mm, plain probe defaults;
  dev round 8 (2, 0.5), (−1, −2) mm, frozen chamferless flags; with bags (6D trace) and the truth pose.
- **Targets unchanged from B2a** (transitional set, medians, n ≥ 50 per set):
  - SDF plant one-step and 6-step position error ≤ 0.7 × no-contact and ≤ 0.7 × wrong geometry 0.5 mm;
  - 6-step contact force error ≤ 0.7 × wrong geometry 0.5 mm.
  - Pass per set (D1, dev). If it fails because the arm model's error swamps the geometry: the 7-DOF replica, timed
    against the MPC's 10 ms budget before committing to it (src-5e).
- **Result (17:00, fresh insertions, all 6 inserted): B2a v2 FAILS as registered.**

  | fresh, transitional | SDF plant 1-step / 6-step | vs no-contact | vs wrong 0.5 mm |
  |---|---|---|---|
  | D1 (n 86) | 0.114 / 0.718 mm | 0.40 / 0.50 ✓ | 0.74 / 0.91 ✗ (F6 0.99) |
  | dev (n 145) | 0.121 / 0.475 mm | 0.54 / 0.48 ✓ | 0.98 / 1.00 ✗ (F6 0.99) |

- **Root cause, a numerical bug in my plant (not the geometry, not the arm model):** the flat-face samples blow up
  with the contact model on. D1 flat 1-step 1.89 mm / 6-step 7.6 mm vs 0.24 / 0.98 mm with no contact (2 mm-wrong:
  10 mm); dev flat 0.73 vs 0.27 mm.
  - The contact stiffness (2e4 N/m per point, dozens of points on a flat face) against Λ ≈ 10 kg gives
    ω ≈ √(1e6 / 10) ≈ 300 rad/s.
  - My explicit sub-step at the trace rate (4.2 ms) has ω·dt ≈ 1.3, beyond explicit Euler's stability limit, so many
    simultaneous contacts oscillate or diverge.
  - That also inflates the transitional errors and every force prediction (F6 ratios 0.99). The B2a v2 result
    therefore does not measure the geometry.
- Development note: on the old B2a episodes the v2 plant halved the errors (D1 transitional 1-step 0.222 → 0.112 mm),
  and the dev anomaly persisted with ρ = 20 µm (so it was not the rim rounding either). The flat-face blow-up was
  visible there too (D1 flat 0.159 vs 0.228 mm) but milder; I missed it.
- **Fix (correctness, not tuning):** an implicit contact step (Newton per sub-step, as the quasi-static
  `SdfPlant.step`) or a sub-step below the contact time scale, checked on development data for no blow-up on
  flat-face samples (SDF error ≤ no-contact error there). Then B2a v3 on fresh insertions, same targets.
- Design note: the wrong-geometry target may be weak by construction. Over 0.1–0.6 s a peg in contact moves well
  under a millimetre, so a 0.5 mm geometry error changes the predicted motion in only part of the samples. That is
  worth discussing before more effort goes into the arm model.

### 2026-10-29 (16:10): CI-MPC stage B2a, pre-registered: forward prediction of the SDF plant vs Isaac, against two baselines
- **B1 record (src-5e):** contact presence PASS (M1 92.7–100 %); force direction untestable by inverse fit (v1–v3:
  friction-cone combinations span almost any wrench); dimension sensitivity 0.1–0.3 mm (chamfered holes).
- **Plant under test:** `ci_mpc_planner/sdf_mpc.py` `SdfPlant` (commit before this entry). Rounded-primitive SDF from
  asset dimensions, softplus normal force (k_c 2e4 N/m, ε 0.01 mm), regularized Coulomb friction, smooth arm friction
  F_s tanh(Δx / d_eps), impedance K from the log; a quasi-static step solved by damped Newton.
- **Data:**
  - *Fit episodes (arm friction only):* `~/ci_mpc_runs/b1v2/factory_7001`, `factory_7002` (bags; free-space moves +
    probe holds). Fit F_s (6) and d_eps by least squares of the one-step pose prediction on their free-space samples
    (no contact predicted), then frozen.
  - *Scored episodes (new):* 4 D1 insertions (offsets 1.5, −2, 2.5, 3 mm; plain probe, defaults) and 2 dev round 8
    insertions (frozen chamferless flags), with bags (`~/ci_mpc_runs/b2a/`). Peg pose = TCP pose × the known in-hand
    pose (`peg_truth.npz`).
- **Prediction:** at each sample k (10 Hz), from the logged TCP pose x_k:
  - one step: x_{k+1} under the logged setpoint u_k, feedforward and K;
  - multi-step: 6 steps (0.6 s, the MPC horizon) under the logged u_k…u_{k+5}.
  - Errors: TCP position (mm) vs the logged pose; contact force (N) vs the wrist F/T at the end of the step / horizon.
- **Scoring sets:** transitional samples (the true geometry has a contact on the chamfer, rim or bore wall: a contact
  point with |n_z| < 0.9 at gap < 0.2 mm) separately from flat-face samples (contacts only with n_z > 0.9).
- **Baselines:** (a) the no-contact plant (the same impedance + fitted friction, contacts off); (b) the SDF plant with
  the hole 0.5 mm and 2 mm off in x.
- **Targets on the transitional set, fixed now** (medians):
  - **one-step position error ≤ 0.7 × baseline (a) and ≤ 0.7 × baseline (b, 0.5 mm);**
  - **6-step position error ≤ 0.7 × (a) and ≤ 0.7 × (b, 0.5 mm);**
  - **6-step contact force error ≤ 0.7 × (b, 0.5 mm)** (baseline (a) has zero contact force; its error is |F_true|,
    reported as well).
  - At least 50 transitional samples per set (D1, dev), else untestable.
  - Absolute errors are reported, no absolute target (the quasi-static step ignores the controller dynamics: this
    is a relative test of what the contact model adds).
  - B2a passes per set if all targets hold. Flat-face samples are reported, not scored.
- **Result (16:05, `scripts/b2a_predict.py`; 6 insertions, all inserted): B2a FAILS as registered**, on the
  wrong-geometry baseline.

  | transitional samples | SDF plant 1-step / 6-step | vs no-contact (ratio) | vs wrong 0.5 mm (ratio) | vs wrong 2 mm (1-step) |
  |---|---|---|---|---|
  | Factory (n 205) | 0.222 / 1.186 mm, F6 1.45 N | **0.38 / 0.40 ✓** | 0.84 / 1.02, F6 0.89 ✗ | 0.58 mm (the SDF wins) |
  | dev round 8 (n 203) | 0.243 / 0.886 mm, F6 2.08 N | **0.42 / 0.41 ✓** | 1.41 / 1.08, F6 1.29 ✗ | 0.17 mm (the wrong model wins) |

  Flat-face (reported): Factory 0.144 / 0.479 mm vs no-contact 0.580 / 2.335; dev 0.249 / 1.206 vs 0.755 / 1.801.
  - **The contact model clearly adds to the plant:** 2.5× lower one-step and 6-step errors than no contact, and on
    Factory it separates a 2 mm geometry error.
  - **It cannot separate a 0.5 mm geometry error:** the quasi-static arm model's own error swamps it. The arm
    friction fitted on free space came out at F_s 9.7 / 5.8 / 3.1 N vs the 1.4 N breakaway, with 0.6 mm one-step
    RMS: the friction absorbs the unmodelled dynamics.
  - **Anomaly to investigate before v2:** on dev the 2 mm-wrong hole predicts *better* (0.17 vs 0.24 mm). That
    suggests a systematic 1–2 mm offset in how the dev peg / hole frames are placed (AutoMate truth frames), i.e. a
    frame bug rather than physics.
- **B2a-0 development (arm dynamics alone, free space; fit b1v2 factory_7001, score factory_7002; `scripts/b2a0_arm_dynamics.py`):**
  - Model per translation axis: M x'' = clip(K (u − x) − D (v − v_d) − I + ff, ±18 N) − F_s tanh(v / v_ε) + b.
  - The logged desired twist v_d (the demo sends one during moves) and the controller's integrator, reconstructed
    from the trace, are included.
  - One-step (0.1 s) RMS: **x 0.126, y 0.144, z 0.178 mm** (quasi-static 0.6 mm; hold-still 1.2–2.6 mm).
  - y / z look physical: M ≈ 20 kg, D 234–274 Ns/m (≈ critical 2√(KΛ)), F_s 1.5 / 0.8 N. x does not (M 154 kg,
    F_s 4.9 N); the velocity-mode joint friction compensation is the likely missing piece.
  - Correction: I first suspected the controller's 0.5 s setpoint filter. MPC commands bypass it
    (`mpc_command_callback` sets position_d_ and its target alike), so it plays no role, for C3 either.
- **Next (B2a v2, src-5e's ordering):** first finish and pre-register the arm model on free space (target < 0.1 mm
  one-step RMS on the scored episodes' free segments). Fix the dev frame anomaly. Then rescore contact vs no-contact
  vs wrong geometry with that arm model.

### 2026-10-29 (15:35): CI-MPC stage B1 v3, pre-registered: the contact model on transitional contacts (centering / push phases)
- **Why v3:** v2 showed the probe holds are flat-face contacts that every model explains (M4 failed). The CI-MPC acts
  on the chamfer, rim and bore, so test there (src-5e: v3 before B2).
- **Data:**
  - D1 (Factory peg): the 20 D1 insertions of the push-stop selection (`~/ci_mpc_runs/pushstop/d1_0.0003`,
    `d1_0.0007`). They have `peg_truth.npz` and the wrist F/T. Their outcomes are known, but no contact-model analysis
    has touched them.
  - Dev round 8: 3 new insertions with the frozen chamferless flags (`~/ci_mpc_runs/b1v3/dev_*`, offsets 1.5 / −2 /
    2.5 mm).
- **Samples:** every 0.1 s inside the `center` and `push` phases (res.json, joint-state time), without the last 0.15 s
  of the final push (the seating impact).
  - Peg pose: `peg_truth.npz`, nearest sample.
  - Wrench on the peg at the tip: wrist F/T (lag-corrected), mean over ±0.05 s, tared over the 0.25 s before
    `wrist_t_hover0`.
  - Model unchanged from v2 (asset dimensions, analytic SDF, same generators).
- **Metrics and targets, fixed now:**
  - M1 contact detection (all phase samples): ≥ 90 %.
  - M2v2 6D wrench residual (contact samples): median ≤ 0.20, p90 ≤ 0.45.
  - **M4 discrimination, only on samples where the wrong model's contact set differs** (contact flag differs, or the
    Jaccard index of the two contact-point sets < 0.5). Wrong models: hole 0.5 mm off in x (primary, about the radial
    clearance) and 2 mm off (secondary). Target: true-model median ≤ 0.5 × wrong-model median on those samples.
  - **Minimum count:** at least 30 differing samples per set for the primary wrong model. Fewer means **untestable**,
    not a pass.
  - B1 v3 passes per set (D1, dev) if M1, M2v2 and the primary M4 meet their targets with n ≥ 30.
- **Result, D1 (15:55, `scripts/b1v3_contact_model.py`; 20 insertions, 2757 samples): FAIL on M4.**

  | D1 metric | result | target |
  |---|---|---|
  | M1 contact detection | **93.0 %** | ≥ 90 % ✓ |
  | M2v2 6D wrench residual | median 0.012, p90 0.201 (n 2523) | ≤ 0.20 / 0.45 ✓ |
  | M4, hole 0.5 mm off, differing contact sets only | n 636 (testable); true 0.008 vs **wrong 0.000** | true ≤ 0.5 × wrong ✗ |
  | M4, hole 2 mm off | n 1446; the wrong model fits as well | ✗ |

  (The printed ratios are huge because the wrong-model median is ~1e-15.) **Even on transitional contacts where the
  wrong model predicts a different contact set, it explains the measured 6D wrench as well or better.**
  Dev (3 insertions, 443 samples): M1 97.1 % ✓, M2v2 median 0.000 / p90 0.336 ✓, M4 0.5 mm n 86: true 0.228 vs wrong
  0.000 ✗ (2 mm n 191 ✗). FAIL, the same pattern.
- **Conclusion on B1 (v1–v3):** an explanatory wrench test ("can this geometry's friction cones produce the measured
  wrench?") cannot discriminate geometry. With ~10+ candidate contacts, each with a cone (μ 0.5–0.9), non-negative
  combinations span almost any 6D wrench. This holds force-only or 6D, probe holds or insertions. What B1 does
  establish:
  - the asset-dimension SDF predicts contact presence: M1 92.7–100 % (holds) and 93.0 % (insertions), once the full
    in-hand pose is known;
  - its dimension sensitivity (B1b): stable at ±0.1 mm, collapsing at 0.3 mm on the clearance-setting dimensions of a
    chamfered hole.
- **Proposal: move the force validation into B2 as a predictive test** (the meaningful one for a controller model).
  Given the logged setpoint, stiffness and feedforward, the quasi-static plant (SDF contacts + impedance + arm
  friction) predicts the next pose and contact wrench. Compare them with the logged next state (one-step and
  multi-step error), with the same wrong-model guard (a prediction from a wrong geometry must be clearly worse).
  Pre-register before running. src-5e / user to decide.

### 2026-10-29 (14:50): H3-100 stopped (project restructure), partial results: C3 = plain over 77 assemblies; slip does not predict failure (`~/ci_mpc_runs/h3_100`)
- Stopped by PID at 14:00 (src-5e / user restructure: CI-MPC focus). Stage 1 (plain) is complete, stage 2 (c3) has 87
  of ~90 assemblies, stage 3 repeat 2 covers 29 assemblies; rep 3 was not run. Old pipeline (velocity default, C3
  old formulation, probe as of 10-28). `scripts/h3_100_classify.py`.

  | arm / rep | runs | inserted | search failed | off axis | jammed | lost plug | asset error | no grasp | timeout | not kept |
  |---|---|---|---|---|---|---|---|---|---|---|
  | plain rep 1 | 100 | 29 | 31 | 10 | 6 | 6 | 7 | 6 | 4 | 1 |
  | c3 rep 1 | 87 | 27 | 32 | 10 | 5 | 6 | 3 | – | 4 | – |
  | plain rep 2 | 29 | 10 | 10 | 4 | 3 | 1 | – | – | – | 1 |
  | c3 rep 2 | 29 | 10 | 14 | 3 | 1 | 1 | – | – | – | – |

- **Paired rep 1 (77 assemblies with both arms): plain 28 vs C3 27,** +11 / −12, sign test p = 1.0. No C3 gain at
  n ≈ 100 either, consistent with the 12-assembly H3 result.
- The plain arm inserts 29 of the 83 runs that loaded and grasped (35 %). The largest failure class is the search
  (31), then off axis (10, at depth but beside the hole on a socket feature) and jammed (6).
- **Slip does not predict failure:** plain rep 1 in-hand slip |xyz| median 0.44 mm on successes (n 29) vs 0.49 mm on
  failures (n 48, plugs lost > 10 mm excluded), Mann-Whitney p = 0.63.
- Asset errors (7): the plug mesh has no vertices within 5 mm of the grasp height, so `automate_scene.info()` finds no
  grasp band. Timeouts (4): the 1800 s wall clock on the loaded machine.

### 2026-10-29 (14:49): push stop tolerance (`--push-stop`) selected on D1 + dev: no effect there, frozen at 0.5 mm for H1–H3
- **Why:** the push stopped once the estimated remaining depth was < 1.0 mm, the same as the 1.0 mm success
  threshold, so a run passed only if the part settled the last mm by itself (H2 near-misses 1.03 / 1.09 mm,
  `peg_insert_demo.py` push loop). New flag `--push-stop` (default 1 mm, unchanged), src-5e plan: 0.5 mm, then ±1 step,
  D1 + dev first.

  | push-stop | D1 (10, nominal, defaults) | D1 contact median | D1 wrist max / 50 ms / pre-seat (median) |
  |---|---|---|---|
  | 1.0 mm (d1_noreg) | 10/10 | 30.7 s | 14.0 / 9.2 / 11.3 N |
  | 0.7 mm | 10/10 | 27.0 s | 16.9 / 11.4 / 8.7 N |
  | 0.5 mm | 9/10 (the failure is a search failure: probing failed at (−3, −2), no push) | 29.0 s | 18.6 / 10.5 / 9.2 N |
  | 0.3 mm | 10/10 | 18.6 s | 14.4 / 8.7 / 8.6 N |

  Dev round 8 / 10 with the frozen chamferless flags at 0.5 mm: 8/8 (contact median 34.0 s; the 1.0 mm sweep had
  12/12 at 34.5 s, on different starts).
- **No measurable effect on D1 / dev.** The peg already settles to ~0.02 mm (depth error medians 0.018–0.025 mm at
  every value), so the near-miss mechanism does not occur there. The force differences are within run-to-run noise
  at n = 10. **Frozen at 0.5 mm**, the a-priori choice (halfway between seated and the threshold; the 0.3 mm speed
  edge is likely noise). Next: H1–H3 once, paired, velocity default (1.0 vs 0.5), plus realfric hybrid if slots allow.
  H2 is where it can matter.

### 2026-10-29 (14:10): CI-MPC stage B1 v2, pre-registered: 6D wrench test of the primitive SDF on new episodes with the true peg pose
- **Why v2:** B1 v1 failed (entry below). The axial in-hand offset was missing, and the force-only metric was
  degenerate.
- **Data, new and not yet seen:** collect-mode probe episodes (40 holds each, random positions around the true hole,
  random hold depth / settle), WRIST_FT=1. src-35's always-on recorder (763db3d) logs the sim-truth part pose (6D)
  and the TCP pose / hand rotation at 20 Hz → `peg_truth.npz`.
  - Factory peg (D1 geometry, chamfered hole): 2 episodes (seeds 7001, 7002, hole offsets 1.5 / −2 mm).
  - Dev round 8 (chamferless): 1 episode (seed 7003, offset 1.5 mm).
  - Same hold selection as v1: ff z −3 N at K_z 500, mean over the last 0.3 s.
- **Model, unchanged from v1:** asset-spec dimensions only (Factory: `PegHoleGeometry`; dev round 8: peg 8.00 / hole
  8.10 / depth 15 mm, no hole chamfer), analytic axisymmetric SDF. The peg pose is the logged truth (= the known 6D
  in-hand pose of stages A / B).
- **Metrics and targets, fixed now:**
  - **M1, contact detection:** min gap < 0.2 mm vs |F_true| > 1 N. **Target ≥ 90 %.**
  - **M2v2, 6D wrench explained:** the measured wrench at the peg tip centre (force; moment = wrist torque moved from
    the hand frame origin to the tip) is NNLS-fitted on the generators (g, (p_i − tip) × g) of the predicted contacts
    (gap < 0.2 mm; g = n + μ t over 8 tangent directions). Scaled relative residual
    ‖[ΔF; Δτ / L]‖ / ‖[F; τ / L]‖, L = 4 mm. **Target median ≤ 0.20, p90 ≤ 0.45.**
  - **M4, discrimination (a guard against another degenerate metric):** the same M2v2 with a wrong model (hole xy
    shifted 2 mm) must be clearly worse. **Target: true-model median ≤ 0.5 × wrong-model median.**
  - **B1 v2 passes if M1, M2v2 and M4 all meet their targets,** on the Factory episodes and on the dev episode
    separately. Then B1b (dimension and pose sensitivity) runs on the same data.
- **Result (15:20, `scripts/b1v2_contact_model.py --perturb`; episodes `~/ci_mpc_runs/b1v2/{factory_7001,7002,dev_7003}`):
  B1 v2 FAILS on its guard M4.**

  | set | M1 | M2v2 median / p90 | M4: wrong-model median, ratio (target ≤ 0.5) | verdict |
  |---|---|---|---|---|
  | Factory (82 holds) | **92.7 %** ✓ | 0.000 / 0.083 ✓ | 0.000, ratio 0.97 ✗ | FAIL (M4) |
  | dev round 8 (39 holds) | **100 %** ✓ | 0.002 / 0.037 ✓ | 0.001, ratio 1.39 ✗ | FAIL (M4) |

  - **The guard worked:** a model with the hole 2 mm off explains the measured 6D wrench just as well. The probe holds
    are almost all flat-face contacts under the peg bottom, where every model predicts the same contacts. So the
    wrench fit cannot test the geometry on this data, even with the moment.
  - **M1 is the discriminating signal (B1b):**

    | perturbation | Factory M1 | dev M1 |
    |---|---|---|
    | none | 92.7 % | 100 % |
    | ±0.1 mm on R, a, c or the hole x | 92.7–93.9 % | 100 % |
    | R +0.3 mm / +1.0 mm | **59.8** / 46.3 % | 100 / 94.9 % |
    | a −0.3 mm / −1.0 mm | **59.8** / 45.1 % | 100 / 94.9 % |
    | c +0.3 / +1.0 mm | 91.5 / 76.8 % | 100 / 94.9 % |
    | hole x +0.3 / +1.0 mm | 96.3 / 86.6 % | 100 / 97.4 % |

    On the chamfered Factory hole, contact prediction collapses once the clearance-setting dimensions are 0.3 mm too
    loose, and it is unchanged at 0.1 mm. Tighter-than-true dimensions (R −, a +) do not show in M1 on these holds.
    The chamferless dev hole is forgiving for M1 (only 1 mm errors show). **For stage C:** the camera's estimate of
    hole and peg widths needs to be good to ~0.1–0.3 mm for the contact model to stay right on chamfered holes.
  - **What B1 does and does not establish:** the asset-dimension SDF predicts contact presence well (92.7–100 %) once
    the full in-hand pose is known, with the sensitivity above. Whether it predicts the force direction in the
    transitional contacts (chamfer, rim, bore) that the CI-MPC actually acts on is untested. Probe holds do not
    contain them.
  - **Proposed B1 v3 (src-5e / user to decide):** the same metrics on push / centering-phase samples (the peg on the
    chamfer, rim and bore wall), with M4 evaluated only on samples where the wrong model predicts a different contact
    set. The data exists in these episodes' push phases once the probes end; a few more insertions would be needed.

### 2026-10-29 (14:08): CI-MPC stage B1, pre-registered: the primitive SDF contact model vs Isaac wrist logs (targets fixed before the run)
- **What B1 tests.** The contact model alone (`docs/ci_mpc_design.md` §2), no controller. In quasi-static contact the
  force magnitude is set by the impedance (K × deflection), not by the geometry. So B1 tests what the geometry has to
  get right: where the contacts are, and which wrench directions they can carry.
- **Data:** src-35's pipeline validation episodes `~/ci_mpc_runs/vec/step4d/w0_e001..008` (Factory 8 mm peg, 40
  collect-mode probe holds each, friction 0.53–0.87, grasp offsets up to 1 mm). Per hold, the mean over its last
  0.3 s (as `hold_forces.py`):
  - TCP position from the bag trace (`trace.npz`), hand orientation from `wrist_ft.csv`;
  - the true contact force from the wrist F/T, tared, lag-corrected (`wrist_csv.WRIST_LAG`);
  - the known in-hand peg offset (stage A/B assumption: the grasp line's truth);
  - the true hole pose from `run.out` ("HOLE opening at").
  Main set: the 6 untilted episodes; e002 / e003 (hole tilted 0.44 / 0.63° about x) reported separately.
- **Model:** asset-spec dimensions only (`PegHoleGeometry`: hole R 4.5 mm, chamfer 1 mm, depth 25 mm; peg half width
  3.993 mm, tip chamfer 0.5 mm), no meshes. Analytic axisymmetric SDF of the hole (`profile_sdf`), peg as surface
  points (tip ring, chamfer edge ring, side rings up to 10 mm, bottom disk), μ from the episode.
- **Metrics and targets (fixed now):**
  - M1, contact detection: predicted contact (min gap < 0.2 mm) vs measured contact (|F_true| > 1.0 N).
    **Target ≥ 90 % agreement.**
  - M2, wrench explained: for contact holds, NNLS fit of F_true onto the friction-cone generators of the predicted
    contacts (gap < 0.2 mm). Relative residual |F − F̂| / |F|: **target median ≤ 0.15, p90 ≤ 0.35.**
  - M3, lateral direction: for holds with |F_lat,true| > 0.5 N, the angle between the measured lateral force and the
    fitted F̂_lat: **target median ≤ 20°.**
  - B1 passes if M1–M3 all meet their targets on the main set.
- **B1b, dimension sensitivity (user):** perturb R, a, c and the hole xy by ±0.1 / 0.3 / 1 mm, one at a time, and report
  M1–M3 per perturbation. Yaw (±1–3°) only applies to rect parts: deferred to a rect dataset (the dev rect logs have
  probe poses but no bag trace).
- **Result (14:10, `scripts/b1_contact_model.py`): B1 FAILS as registered.**

  | run | M1 contact agreement | M2 median / p90 | M3 median | verdict |
  |---|---|---|---|---|
  | as registered (main, 245 holds) | **50.2 %** (115 missed, 7 phantom) | 0.000 / 0.000 | 0.0° | FAIL (M1) |
  | tilted e002 / e003 (80) | 83.8 % | 0.000 / 0.000 | 0.0° | – |
  | diagnostic: + per-episode axial in-hand offset (the demo's height calibration) | **95.5 %** (4 / 7) | 0.000 / 0.000 | 0.0° | (would pass) |
  | diagnostic: + support set only (gap < min + 0.05 mm) | 95.5 % | 0.000 / 0.232 | 0.0° | – |

  - **M1:** the missed contacts sit at a predicted gap of 0.70 mm median, constant over the episode (first / second
    half 0.73 / 0.68 mm), so it is not slip drift. These logs know the in-hand offset only in xy. The axial offset
    (0.06–1.48 mm across the 8 episodes, the demo's calibration) is missing. With it, M1 = 95.5 %, so the primitive
    geometry is right. **Stage B's "known in-hand pose" must include the axial component.**
  - **M2 / M3 are degenerate, a flaw of the registered metric:** with free contact forces on a ring of contacts, the
    friction cones span all of R³, so every measured force fits exactly (residual 0, angle 0°), even on the support
    set. A force-only fit cannot test the geometry.
- **Proposed B1 v2 (to pre-register before running):** (1) data with the true 6D peg pose in the hand logged per step
  (sim truth), one short logging run on D1 + dev; (2) a 6D wrench metric: NNLS of the measured force *and* moment
  (wrist torque, about the tip) on generators (f, r × f) of the predicted contacts. The moment fixes where the
  contact is, which a force-only fit cannot. Targets to be fixed before that run.

### 2026-10-29 (03:00): held-out check of the real-robot items: hybrid friction compensation helps H1 time and H2, H3 within noise; the real C3 values gain nothing (`~/ci_mpc_runs/heldout_realarm`)
- **Setup** (`scripts/queue_heldout_realarm.sh`, src-54's controller 347044f): all arms on the real-arm-match scene
  `fr3_scene_realfric.usd` (src-5e: not `fr3_scene_real1028.usd`, which is 1.4–2× stickier). Same tasks / offsets as
  the C3 cross-task check (H1 5 conditions × 3, H2 5, H3 12), one run per start, plain probe unless C3, nothing tuned.
  Arms:
  - **base**: `friction_compensation none`, as the real robot today.
  - **hyb0**: hybrid, velocity part 0.75, rest 0.
  - **hyb05**: hybrid 0.75 / rest 0.5. Coulomb / viscous = the realfric scene's joint values.
  - **c3nofc**: base + C3 with the real warm values `1.37,0.86,1.15,1.24,0.68`, ff `1.4,1.25`, gate 3 mm.
  - **c3hyb05**: hyb05 + C3 with `0.84,0.66,0.61,0.67,0.39`, ff `0.50,0.31`.
  `heldout_summary.py`; force is the lag-corrected wrist max / 50 ms / pre-seat.

  | task | base | hyb0 | hyb05 | c3nofc | c3hyb05 |
  |---|---|---|---|---|---|
  | H1 | 15/15, 10.7 s | 15/15, 6.6 s | 15/15, **4.8 s** | 15/15, 11.3 s | 15/15, 11.1 s |
  | H2 | 1/5 | 3/5 | 3/5 | 2/5 | 4/5 |
  | H3 | 6/12 | 4/12 | **9/12** | 5/12 | 5/12 |
  | pre-seat force median (H1 / H2 / H3) | 5.5 / 10.4 / 9.2 N | 4.3 / 9.9 / 14.8 | 5.0 / 8.0 / 8.4 | 5.4 / 12.6 / 9.9 | 5.3 / 6.8 / 7.6 |
  | in-hand slip median (H1) | 0.10 mm | 0.41 | 0.32 | 0.11 | 0.33 |

- **Paired** (same start; gains / losses in success; Wilcoxon on time and pre-seat force where both inserted):

  | comparison | H1 | H2 | H3 |
  |---|---|---|---|
  | base → hyb0 | time −4.7 s (p 0.010), force −1.2 N (p 0.39) | +2 / −0 | +0 / −2 |
  | base → hyb05 | time **−4.9 s (p 0.015)**, force −0.1 N (p 0.68) | **+2 / −0** | +4 / −1 (sign test p ≈ 0.38) |
  | base → c3nofc | time ±0 (p 0.21), force +0.6 N (p 0.11) | +1 / −0 | +1 / −2 |
  | hyb05 → c3hyb05 | ±0 | +1 / −0 | **+0 / −4** |

- **Verdict:**
  - **hyb05 (hybrid 0.75 / rest 0.5) is the one positive candidate.** H1 is faster (significant) at the same pre-seat
    force, H2 +2, H3 +3 net. That H3 gain is within its run-to-run noise (7/36 flips with identical code), so it needs
    H3 repeats before it counts. Costs: the peg slips ~3× more in the fingers (0.32 vs 0.10 mm on H1, with the
    compensated arm pressing harder at contact) and the seating spike is higher (max 16.5 vs 8.9 N on H1).
  - hyb0 (velocity only) is as fast on H1 but −2 on H3, so the rest part matters, against src-54's "rest 0 for
    contact" prior.
  - **The real C3 values gain nothing:** with no compensation ±0 everywhere (H3 +1 / −2), and on top of hyb05 they cost
    4 H3 insertions. C3 stays out, consistent with the 10-28 cross-task verdict.
  - Nothing becomes a default from this (the user / src-54 decide). Next for hyb05: H3 reps 2–3 (24 runs) and D1.
- **H3 reps 2–3, base vs hyb05** (`~/ci_mpc_runs/heldout_realarm_rep2`, `_rep3`, same 12 starts, 07:00):

  | H3 rep | base | hyb05 |
  |---|---|---|
  | 1 | 6/12 | 9/12 |
  | 2 | 5/12 | 6/12 |
  | 3 | 4/12 | 8/12 |
  | **pooled** | **15/36 (42 %)** | **23/36 (64 %)** |

  Paired: 12 gains / 4 losses, sign test p = 0.077. Where both inserted (n 11): contact median 40.4 → 16.3 s (p 0.12),
  pre-seat force 9.4 → 11.3 N (paired +2.2 N, p 0.37), 50 ms 7.8 → 10.2 N (p 0.15), slip 0.41 → 0.49 mm (p 0.70).
  Per start (out of 3): hyb05 better on 7, worse on 4 (00388, 00638, 00700, 01041: −1 each), and 00301 never inserts.
- **Verdict:** hybrid friction compensation (0.75 velocity / 0.5 rest) is **the first controller change that is
  positive on every held-out task**: H1 −4.9 s (p 0.015), H2 +2 / −0, H3 +8 net of 36 (64 vs 42 %, p 0.077), with
  contact force not significantly different. Not significant at 0.05 on H3, and the force trend is up by ~2 N. **For
  the user to decide** whether it becomes the sim (and real-arm) contact default.
- **D1 (tuning set) with hyb05** (`~/ci_mpc_runs/d1_hyb05`, realfric, 10 offsets): **10/10, median contact 16.9 s**,
  against realfric no-comp 30/30 at 16.0 s (`night/real_plain_r1–3`, 10-28). No regression. Force / slip cannot be
  compared: the 10-28 runs predate the wrist F/T and slip logging; hyb05 itself is at pre-seat 9.1 N, 50 ms 9.5 N,
  slip 0.35 mm.
- "base" above = `friction_compensation none` on realfric (the real robot today), **not** the Isaac default
  (velocity 1.0, nominal scene). Proxy for the latter, hyb0 (velocity-only 0.75, realfric, rep 1): hyb05 vs hyb0 is
  H1 15/15 both, 6.6 → 4.8 s (p 0.59); H2 3/5 vs 3/5; H3 4/12 → 9/12 (+5 / −0). The real comparison, hyb05 on the
  nominal scene vs the cross_c3 plain arm (= the Isaac default, same starts), is queued
  (`~/ci_mpc_runs/heldout_hybnom`, arm `hyb05nom`, header friction values).
- **Isaac default check: hybrid 0.75 / 0.5 on the nominal scene vs the current Isaac default (velocity), paired with
  the cross_c3 plain arm** (`~/ci_mpc_runs/heldout_hybnom`, 09:30; the user approved hybrid "if it seems to be
  better"; rule from src-5e: switch only if success is ≥ on every task and H1 is not slower):

  | task | velocity (default) | hybrid | paired | contact, both inserted | pre-seat / 50 ms force |
  |---|---|---|---|---|---|
  | H1 | 15/15 | 15/15 | +0 / −0 | **12.7 → 4.9 s** (paired −7.5 s, p < 0.001) | 7.3 → 7.6 / 10.5 → 9.5 N |
  | H2 | 2/5 | **1/5** | +0 / **−1** | 5.3 → 3.1 s (n 1) | 17.9 → 13.6 / 8.1 → 13.7 N |
  | H3 (11 paired; 01041 missing in cross_c3) | 5/11 | 5/11 | +2 / −2 | 36.0 → 6.9 s | 10.5 → 13.9 / 8.7 → 12.9 N |

  **The condition fails on H2 (−1 of 5), so the Isaac default stays velocity.** Hybrid is much faster on every task
  and equal on H1 / H3 success. The H2 loss is one gear run, likely within noise but a strict loss under the rule.
  Force in H3 is ~3–4 N higher with hybrid. The real-robot default (src-54) rests on the realfric data (H3 23/36 vs
  15/36 there) and is a separate decision. If wanted: H2 reps (2 × 5 per arm) would resolve the gear task.
- **H2 reps 2–3 (velocity vs hybrid, nominal scene; rule set before the data by src-5e: switch if pooled hybrid ≥
  velocity − 1 of 15)** (`~/ci_mpc_runs/heldout_h2nom_rep{2,3}`, arms `velnom` = the frozen velocity config
  `isaac_pick_place_velocity.yaml` and `hyb05nom`):

  | H2 rep | velocity | hybrid |
  |---|---|---|
  | 1 | 2/5 | 1/5 |
  | 2 | 2/5 | 2/5 |
  | 3 | 3/5 | 2/5 |
  | **pooled** | **7/15** | **5/15** (+1 / −3) |

  When they insert, hybrid is much faster (median contact 3.1 vs 27.2 s) at a similar pre-seat force (12.0 vs
  11.5 N; 50 ms 12.8 vs 8.6 N). **The rule fails (5 < 6): the Isaac default stays velocity.** No config changed; all
  H numbers stay on velocity. On the gear the rest-part compensation seems to cost meshing in the nominal scene.
  On realfric hyb05 was +2 / −0 on H2 rep 1, so the real-arm and nominal-scene results differ on this task.
- **Realfric H2 reps 2–3, no comp vs hyb05** (the real-robot default check, `~/ci_mpc_runs/heldout_realarm_rep{2,3}`;
  rule set in advance by src-5e: back to the user if pooled hybrid < no-comp − 1 of 15):

  | realfric H2 rep | no comp | hybrid |
  |---|---|---|
  | 1 | 1/5 | 3/5 |
  | 2 | 3/5 | 3/5 |
  | 3 | 2/5 | 4/5 |
  | **pooled** | **6/15** | **10/15** (+5 / −1) |

  Contact median 36.8 → 20.4 s, pre-seat 9.9 → 10.1 N, 50 ms 7.4 → 8.8 N. **The robot default (hybrid) stands.** On the
  real-arm match scene hybrid is now better on all three tasks over 3 reps: H1 time −4.9 s, H2 10/15 vs 6/15, H3
  23/36 vs 15/36. On the nominal scene the gear goes the other way (5/15 vs 7/15). The two scenes disagree on H2: the
  nominal scene's full header friction with the rest compensation seems to cost the gear mesh, the halved realfric
  friction does not.

### 2026-10-28 (19:50): CAUTION: wrist F/T force numbers are clock-shifted (src-35), recompute pending
- `wrist_ft.csv` is stamped 0.23 s behind the joint-state time. `peak_force_wrist_engaged_N` slices it with joint-state
  phase windows, so every wrist peak from 10-28 is taken from shifted windows: the D1 true-force recheck, the C3
  cross-task table, the chamferless runs, and the H3-100 / held-out real-arm force columns. Success, time and slip are
  unaffected. Aligned, the observer matches the true force in contact (src-35: −0.06 ± 0.20 N over 325 holds), so the
  "+1.4 N observer over-read" is retracted.
- When src-35's lag-corrected helper lands: recompute offline from the saved CSVs and add corrected rows below the old
  ones (do not edit the old numbers).
- **Recomputed (20:40):** `recompute_wrist_peaks.py --write` over cross_c3, h3_100, heldout_realarm, nochamfer and
  c3_isaac/night (179 runs, all recovered). The new peaks jump mostly in the final phase. That max is often one or two
  16.7 ms samples when the peg seats: D1 plain (3, 0) Fz −24.4 N for one sample, then ~8 N. So
  `scripts/wrist_force_stats.py` reports three statistics: the max, the max of the 50 ms moving mean, and the max
  before seating (without the last 0.15 s of the final phase). `heldout_summary.py` now shows all three; the demo saves
  the tare time (`wrist_t_hover0`).
- **Corrected force verdict, paired (same starts; runs where both arms inserted; Wilcoxon signed-rank):**

  | comparison | pairs | max plain → C3 | 50 ms mean | pre-seat | p (max / 50 ms / pre-seat) |
  |---|---|---|---|---|---|
  | D1 true-force recheck (plain vs gated MF3) | 20 | 17.5 → 11.7 N | 10.4 → 9.3 | 9.3 → 9.0 | 0.22 / 0.20 / 0.57 |
  | cross-task H1 | 14 | 18.5 → 12.3 N | 10.9 → 9.1 | 7.0 → 7.8 | 0.43 / 0.27 / 0.76 |
  | cross-task H2 | 1 | 17.9 → 9.0 | 8.1 → 8.7 | 17.9 → 9.0 | too few |
  | cross-task H3 | 3 | 10.5 → 10.7 | 9.3 → 8.4 | 10.5 → 9.6 | too few |

  The verdict is unchanged: no significant force difference between plain and C3 anywhere. The lower C3 median of
  the lag-corrected max comes from the seating spike (unpaired medians); paired it is not significant, and before
  seating the two arms are equal (D1 +0.2 N, H1 +0.1 N median paired difference). The earlier wrist numbers (D1 9.3
  vs 9.0 N, cross-task 7.3 / 7.8 N etc.) were taken 0.235 s early and missed the seating spike, but their
  conclusion holds.

### 2026-10-28 (evening): H4 offline with the real FR3 arm stiction as the true plant (`~/ci_mpc_runs/h4_real`, `scripts/heldout_h4_real.sh`)
- **Setup:** same 30 fair starts as `heldout_h4.sh` (seeds 50–64 × 2). The true plant's Cartesian arm stiction is the
  probe-pose breakaway measured on the real FR3 today (x y z N, rx ry Nm). It is used directly, since the J^T mapping
  from the joint values does not reproduce it (entry "J^T check"). The MPC keeps its nominal model (2, 2, 3.5 N,
  0.05, 0.05 Nm). New flag `sampled_teacher_eval.py --plant-fa` sets the absolute true stiction. Nothing tuned.

  | true plant stiction | heuristic entered | steps median | peak p90 | GPU MPC entered | steps median | peak p90 |
  |---|---|---|---|---|---|---|
  | nominal (2, 2, 3.5 N; 0.05 Nm) | 20/30 | 35 | 4.96 N | 30/30 | 14 | 5.36 N |
  | real warm (1.37, 0.86, 1.15 N; 1.24, 0.68 Nm) | 30/30 | 8 | 3.61 N | 30/30 | 8 | 4.17 N |
  | real cold (1.43, 0.80, 1.25; 1.56, 0.61) | 30/30 | 9 | 3.51 N | 30/30 | 8 | 4.10 N |
  | real + coulomb comp 0.5 (0.84, 0.66, 0.61; 0.67, 0.39) | 30/30 | 8 | 4.06 N | 30/30 | 8 | 4.89 N |

- **The real arm is an easier plant than the nominal model in H4.** Its translational stiction is 2–3× lower than the
  model's, so the commanded steps happen. The heuristic loses its nominal failures (10 runs stuck in the stiction band)
  and both policies enter in ~8 steps. The real rotational stiction (1.2–1.6 Nm vs 0.05 in the model) does not hurt:
  the peg stays near upright in this task.
- **Lower stiction raises the peak force:** p90 3.5–3.6 N without compensation, 4.1–4.9 N with coulomb 0.5. Less of the
  commanded penetration is absorbed by the arm, so more turns into contact force. The GPU MPC's p90 rises past the 4 N
  gate with the compensation (4.89 N). Mechanism, not a verdict: its force cost is tuned on the nominal plant.
- **No change of defaults from H4:** the plant change is benign. The phase-dependent compensation (src-54's item)
  should be checked for the force rise in H1–H3, not only for entry.

### 2026-10-28 (evening): offline robot items: observer side model, hybrid friction compensation (controller 5c5749e + next)
- **Observer on the real arm:** `observer_side_model: true` (real config) builds a Pinocchio side model (URDF) for the
  momentum observer's C^T dq; mass matrix and gravity come from franka's model (gravity with the Desk load), torques =
  measured tau_J - g. The observer is also reset on every activation now (it kept the first activation's momentum).
  Isaac regression (run_impedance_test): hold / reach PASS. **Untested on the robot**: first check in the next session
  = a hold with a known load / a press against a scale, ~/external_wrench vs O_F_ext_hat_K (for src-35).
- **Hybrid friction compensation** (`friction_compensation: hybrid`): per joint, s = tanh(dq / friction_vel_eps);
  tau = C (friction_scale s + (1 - abs(s)) friction_scale_rest tanh(tau_imp / friction_tau_eps)) + friction_scale beta dq.
  Velocity direction while moving (no sign switching on the torque), torque direction at rest (lower breakaway).
  Isaac (hybrid 0.75 / rest 0.5, run_impedance_test): hold / reach PASS. Next robot session: `friction_session.sh
  hybrid 0.75 hold` (nudge), `... mpc all` (expect the 0.5 mm circle, no wobble), `... probe` (expect ~coulomb-0.5
  breakaway). `REST=` sets the rest scale.
  **Caveat (src-f1 offline H4, 8475e62, plant with real FR3 stiction):** contact peak force p90 3.5-4.2 N plain,
  4.1-4.9 N with coulomb 0.5 (over the 4 N gate). So the rest part is for free-space holds / breakaway only; in
  contact use velocity-only (`REST=0`, hybrid = velocity mode) until H1-H3 say otherwise.

### 2026-10-28 (evening): J^T check: the Cartesian breakaway is NOT the joint friction mapped through J^T in any simple model
- Probe pose (joint_id 'probe' q, the IK of the C3 probe pose; the breakaway goto may sit slightly elsewhere in the
  null space), joint static friction from probe_1643 (j2 / j6 from home_1721), EE = Desk-profile TCP:

  | dir | first joint to slip (s_i / abs(J^T d)_i) | 1 / norm(J^T d / s) | pure-motion dissipation LP | measured (warm) |
  |---|---|---|---|---|
  | x [N] | 2.24 (j6) | 1.50 | 6.19 | 1.37 |
  | y [N] | 1.11 (j3) | 0.86 | 2.81 | 0.86 |
  | z [N] | 1.63 (j2) | 1.22 | 3.71 | 1.15 |
  | rx [Nm] | 1.26 (j5) | 1.08 | 2.07 | 1.24 |
  | ry [Nm] | 0.49 (j6) | 0.38 | 1.97 | 0.68 |

- The measured breakaway is BELOW the first-joint-to-slip force in x / y / z (1.37 vs 2.24 N in x), so the joints are
  not unloaded when the ramp starts: after the goto they stick with residual torques near their friction limits
  (preload from the last motion, plus the gravity-model offsets j2 -0.66 / j4 +0.23 / j6 +0.23 Nm), and a small extra
  force tips one over. The pure-motion LP (motion only along d) is 2-4x too high: the 0.1 mm threshold is reached by a
  mixed motion the spring allows. The 1 / norm(J^T d / s) heuristic lands within 0-15 % for x, y, z, rx (ry 0.38 vs
  0.68) - probably a coincidence of scale, not a model.
- Consequence for C3: the Cartesian "box" friction is history-dependent (joint preload after the last motion), so a
  single per-axis value is an average at best; the measured values stay the right input. A joint-space friction model
  (with preload state) would be the faithful version - candidate for the sim side (src-35), not done here.

### 2026-10-28 (afternoon): first MPC runs on the real FR3, free space (`~/ci_mpc_runs/real/mpc_free/`)
- **Works:** stage-1 mpc_node -> cartesian_impedance_controller on the real arm; frame check 0.01 mm; 10 s hold drift
  0.02 mm; solves ~1.1 ms; command gaps <= 35 ms (timeout 50).
- **Final settings** (`steps_1625`, now `mpc_real.yaml`): K 2500/2500/2500/130/130/45, D 337/214/231/6.4/11.2/6.7,
  integral on. +-5 cm steps x/y/z: 0.61-0.66 s to 1 cm, 1.37-1.96 s to 1 mm, final 0.02-0.37 mm, overshoot <= 0.33 mm,
  rotation error after steps 1.5-10.5 mrad; no buzz.
- **Bugs found on the way, in order:**
  1. Desk profile had been switched to the plain Franka Hand (0.73 kg, TCP 103.4): start-up guard caught it (6.7 mm).
  2. Stale ros2 CLI daemon (`xmlrpc Fault !rclpy.ok()`): session scripts restart it.
  3. Loose Ethernet cable -> NetworkException; after replugging NetworkManager picked `netplan-enp3s0` (10.0.0.2);
     re-activated "Wired connection 1" (192.168.1.145). The frozen-state abort fired correctly.
  4. run_joint_id false "frozen" abort (blocking spawner, stale clock): fixed.
  5. **move_to_start commands zero torque once finished; with only the robot's gravity compensation joint 2 sank
     ~0.1 rad/s (0.38 rad before the session released it).** move_monitor.py now switches to the pre-loaded impedance
     controller the moment tau_J_d is exactly 0 (joint 2 then -0.784 of -0.785). Joint-ID test 15:59 ran at q2 -0.40.
  6. **Wrist buzz ~30-40 Hz (joint 6) after the first MPC move, self-sustaining and growing** (0.5-1.5 mrad). Not the
     integral (off: still), not translational K (1500: still), not the MPC commands (constant after the move). Once
     also in the controller's own hold before the MPC (16:16). Halving the rotational damping (commanded D) removed it
     in all later runs. Mechanism (inferred): D_rot = 1.3 x 2 sqrt(K Lambda) with the z floor 2 sqrt(K) is a fast
     derivative loop on the light wrist; with ~1 ms delay and raw dq it rings. TODO: make the 1.3 factor / z floor
     controller parameters so the controller's own hold has the margin too.
  7. **z stopped 4-6 mm short both ways at K_z 1000:** joint stiction at home (~4-5 N in z) > window x K (3 mm x 1000 =
     3 N), so the integrator never engaged. K_z 2500 -> 0.10-0.37 mm.
  8. Speed watchdog over 10 ms read arrival jitter (0.34 m/s at 0.1): now >= 50 ms.
- **Full set with the new defaults (`all_1627`, no extra args):** steps as above (final 0.02-0.34 mm, 1.38-1.94 s to
  1 mm); rotations +-0.3 rad z / +-0.2 rad x: 10 mrad in 1.3-3.9 s (one +rx back never got under 10 mrad), final
  2.9-11.5 mrad; circle r 4 cm at 6 cm/s: 1.92 mm RMS / 3.04 max vs the command, 1.37 mm radial (K_z 1000: 4.1 mm;
  Isaac 1.06 mm), back home 0.15 mm; no buzz.
- Warm breakaway at the probe (15:50, before the cable dropped): x 1.37, y 0.86, z 1.15 N (cold 1.43 / 0.80 / 1.25);
  rotations (16:59, 3 repeats, `probe_1659`): rx 1.24 Nm (repeats 0.80-1.59 per side; cold 1.56), ry 0.68 Nm (cold 0.61).
- **Friction compensation ramp** (`scripts/real/friction_session.sh`, identified Coulomb / viscous + joint torque
  offsets, nudge tests in hold): velocity 0.5 fine (no nudge done), 0.75 fine (a 1 cm nudge against K 2500 = 25 N
  tripped a cartesian_reflex = Franka's collision threshold, not over-compensation; gentle nudges OK), **1.0
  over-compensated (the arm kept moving around when returning) -> velocity 0.75**.
- **Static friction j2 / j6 fixed** (JointIdController ramp now starts from the holding torque, 9ead6bf; the old ramp
  started at 0 Nm, so the gravity-model error moved the joint at once): `home_1721` j2 static 0.82 (Coulomb 0.61,
  offset -0.72), j6 0.48 (Coulomb 0.69 - static below Coulomb: onset |dq| > 1e-3 catches creep; read as a lower bound).
- **Coulomb 0.5 compensation (also at rest):** hold + gentle nudges settle. Breakaway at the probe (`probe_1714`, 3
  repeats) vs warm without compensation: x 0.84 vs 1.37, y 0.66 vs 0.86, z 0.61 vs 1.15 N; rx 0.67 vs 1.24, ry 0.39 vs
  0.68 Nm (40-50 % lower; biases +0.04..+0.27). But the user saw a slight oscillation on the move to the probe: in
  the log z wobbles 0.40 mm at 0.6 Hz (no compensation 0.21 mm) and rx varies 22.7 mrad p2p during the move (3.7);
  settled after the move (< 0.01 mm). Reading (inferred): the sign of the impedance torque flips on lightly loaded
  joints during the move, so the 0.3 Nm tanh switches the compensation back and forth. Use velocity 0.75 for motion;
  coulomb only for holds / contact, not yet validated in sim (held-out rule before any default).
- **MPC full set with velocity 0.75 compensation (`all_1709`) vs none (`all_1627`):** circle 0.62 vs 1.92 mm RMS (radial
  0.67 vs 1.37; Isaac 1.06); steps to 1 mm 1.12-1.61 vs 1.39-1.94 s, line deviation 0.33-1.12 vs 0.47-2.03 mm, final
  0.06-0.73 vs 0.02-0.34 mm, overshoot <= 0.8 vs 0.32 mm (z); rotations to 10 mrad 1.03-2.45 vs 1.33-3.89 s, final
  3.1-8.3 vs 2.9-11.5 mrad; no buzz (joint 2 <= 0.84 mrad > 25 Hz, during x steps only).
  **Repeat (`all_1724`):** circle 0.52 mm RMS (radial 0.62), steps to 1 mm 1.10-1.66 s, final 0.05-0.81 mm, z overshoot
  0.75 mm again (+z, -z back: systematic with compensation), rotations final 1.9-8.8 mrad. Reproduces.
- **Joint identification, all 7 joints at home / probe / side** (`~/ci_mpc_runs/real/joint_id/{home_1634,probe_1643,
  side_1650}`, mean in `ci_mpc_sysid/results/real_fr3_20261028.yaml`). Coulomb [Nm], mean (spread over 3 poses) vs the
  controller header (another FR3): j1 0.82 (0.13) vs 1.03; j2 0.70 (0.16) vs 1.26; j3 0.77 (0.07) vs 0.84; j4 0.88
  (0.07) vs 0.96; j5 1.16 (0.07) vs 1.29; j6 0.71 (0.02) vs 0.42; j7 0.40 (0.01) vs 0.53. Offsets: **j2 -0.66
  (-0.69/-0.65/-0.63; header -0.70) = the gravity shortfall that made joint 2 sink under zero torque**; j4 +0.23, j6
  +0.23. Sweep fits 0.006-0.12 Nm RMS. Not usable yet: static on j2 / j6 (and j2 at home/probe: the joint was still
  settling, |dq| > onset 1e-3, when the ramp started, so the controller stopped it at once; fix: settle wait in
  JointIdController); armature j1-j6 (sine residual 0.2-1.1 Nm, j4 negative; ±0.15 rad at 0.5-1 Hz is too little
  excitation next to the posture-dependent gravity error); j5 viscous negative = real Stribeck drop (1.21 Nm at 0.05
  rad/s -> 0.97 at 0.4). Joint 7 armature 0.046 (Isaac scene 0.206).
- Free-space O_F_ext_hat_K at home, at rest: Fx -1.2 N, ty -0.8 Nm (model bias). The controller observer topic
  published nothing: updateExternalWrench() only runs `if (usePinocchio())` (needs pinocchio's coriolis_transpose_dq),
  and the real config uses model_source franka. Fix: a Pinocchio side model for the observer on the real arm.
- **src-35 (from the breakaway logs probe_1550 / probe_1714): O_F_ext_hat_K reads ~75 % of the stiction-held
  commanded force as external force in free space** (true external 0; slope 0.7-0.8, rough tare; unchanged with
  coulomb 0.5). Isaac's observer moved only 0.01-0.13 N in the same test. So a real probe press held by stiction
  reads friction as contact force; the learned likelihoods (trained in sim) need a friction term or a re-tare at the
  hold. Next robot test: a known load / a press against a scale to fix O's sign and offset.

### 2026-10-28: vectorized step 4c: the press-force gap is the pipeline observer's over-read; the pipeline is not repeatable (peg only, `~/ci_mpc_runs/vec/step4c`)
- Pipeline episode sweeps2 w0_e000 (seed 5000) rerun twice with a bag of /joint_states, mpc_command, external_wrench
  (`scripts/isaac/bag_trace.py`: TCP by FK, sim time from the joint-state stamps; the bag's record times are wall
  clock, RTF 0.3–0.6), the second with `WRIST_FT=1`; batched replay of the same episode with
  `fidelity_probe_replay.py --trace` (env 0 per env step: phase, set-point, TCP, ff, integral, controller F, F_ext).
- No command timeouts (0 "holding the current pose"), integral off in all probe commands, 1 publisher in the probe
  phase (~340 Hz sim): the command side is identical to the batched one.
- **Probe holds (39 per side), median, tared before the press:**

  | | commanded push (K e + ff) | true force through the hand (wrist F/T) | observer |
  |---|---|---|---|
  | pipeline | 3.84 N | **2.51 N** | **5.35 N** |
  | batched (`CI_TAU_SOURCE=wrist`) | 3.5–3.8 N | 2.1 N (its observer input is the hand wrench) | 2.11 N |
  | batched `CI_TAU_SOURCE=projected` | same | – | +0.13 N (proximal-joint error, class agree 0.375) |

  The arm does not move in the hold (z travel ≤ 0.01 mm). Pipeline observer − true = +2.50 ± 1.68 N per hold
  (corr 0.33); "observer = 2·commanded − true" fits the mean (−0.09 N) but not per hold (sd 2.5 N). Mechanism open: the
  observer runs on Isaac's ros2_control effort state, which was exact for known wrenches at rest (entry 2026-10-22),
  but in a stiction-held press it reads ~2.5 N high. The PhysX contact report on the hole (3.56 N) is not truth either
  (normal impulses only, 2× a resting weight; entry "Ground truth for contact").
- So the batched arm presses like the pipeline arm (2.1 vs 2.5 N true); the 2.8 vs 4.9 N "flat Fz" gap of step 4 is
  the pipeline observer's over-read. The learned likelihood (v3/v4) was trained on that over-read force.
- **The pipeline does not repeat itself:** same seed and probe targets, achieved probe xy differs (median 0.23 mm,
  up to 2 mm); probe-class agreement with itself 0.47 (0.50 where the two runs are within 0.5 mm, n 32); flat Fz
  repeats (5.28 / 5.23 N), the tip height not (flat tips +0.25 vs +0.08 mm). Batched vs pipeline class agreement
  (0.45–0.51) is at this floor: the ≥ 80 % target of step 4 is not reachable, use distributions (flat Fz, tip, engaged
  fraction by radius) and true force instead.
- **Validation set** (`~/ci_mpc_runs/vec/step4d`: sweeps2 w0_e001–e008 rerun with wrist F/T + bag, + the step-4c
  episode; `scripts/isaac/hold_forces.py`): 366 probe holds, observer − true Fz **+1.42 ± 1.54 N** (median 4.79 vs
  2.72 N), lateral |F| 1.18 vs 0.80 N.
- **Free space: no over-read** (`~/ci_mpc_runs/vec/step5/breakaway_obs`, pipeline `--breakaway`, peg in hand, bag +
  wrist F/T): feedforward ramped to the breakaway (x 3.13 / 1.54, y 1.75 / 1.83, z 2.04 / 2.61 N) with the arm held
  by stiction, the observer changes 0.01–0.13 N (0–4 % of the feedforward), the wrist ~0. So the observer does not read
  held joint friction; the over-read needs contact (mechanism still open: load path through the held peg / proximal
  joints under a contact load?). A free-space test on the real arm therefore does not answer the in-contact question.
- **Decision (user, via src-5e, 2026-10-28): validate on true force (option a).** The per-probe ≥ 80 % class-agreement
  target of step 4 is **dropped** (the pipeline agrees with itself 47–50 %). Batched vs pipeline is now compared on
  the wrist F/T force and on distributions (probe class rates by radius, Fz / xy distributions, success / time).
  **v3 / v4 likelihoods were trained on the over-reading Isaac observer force** (pipeline `external_wrench`); kept for
  reference. Next likelihood v5: trained on true force (or the batched observer where it matches the wrist F/T),
  benchmarked against v3 on D1 / R, then the H sets, one lever at a time.
- The step-4b hypothesis (the pipeline arm gets past stiction via the integrator and presses harder) is refuted for the
  holds: the pipeline arm is equally stuck and its true force is the batched one's.

### 2026-10-28: NIST task board #1 = held-out H5: assets in the AutoMate layout (`~/ci_mpc_assets/nist`)
- **License (checked 2026-10-28 evening):** NVIDIA's NIST USDs fall under the NVIDIA Isaac Sim Additional Software
  and Materials License (Isaac Sim license FAQ: NVIDIA 3D models not to be modified or redistributed except as that
  license permits). So `~/ci_mpc_assets/nist` (source USDs, wrappers, derived .obj) stays local, never in the repo
  or a release; only `nist_assets.py` (rebuilds from the asset server) is published. Results / numbers are fine.
  Redistributable route if needed: mesh NIST's own ATB #1 CAD (public information, attribution). AutoMate assets:
  CC BY 4.0 (`~/ci_mpc_assets/automate/LICENSE`): redistributable with attribution.
- Scoping (web, full report with sources in the session scratchpad, summary here): NVIDIA hosts simulation-ready
  USDs with SDF collision for all ATB #1 parts (Isaac/6.2/Isaac/IsaacLab/Factory/NIST/; Isaac Lab
  `contrib/nist`, gym id IsaacContrib-Factory-Franka); no CAD conversion needed. NIST originals: SolidWorks + an STL zip,
  "public information" (attribution), no license file; NVIDIA asset license unverified: **internal use only until
  checked**. No usable third-party contact sim (MuJoCo gym-taskboard: convex decomposition; RoCo: fixed-joint snaps).
  REASSEMBLE (CC BY 4.0, real FR3 + wrist F/T on ATB #1): no meshes, use only as a per-object insertion-force
  distribution check. NIST protocol: random board pose per trial, ≥ 30 trials, time + pass/fail with a binomial bound.
- `scripts/isaac/nist_assets.py` builds round 4/8/12 mm and rectangular 8/12 mm as `<id>/{plug,socket}.usd` (wrappers
  around the source bodies: metersPerUnit 1, Z-up, body `a_<id>_*`, socket SDF resolution 512) + `.obj` (subdivided to
  2 mm edges for `info()`) + `plug_grasps.json` (TCP 10 mm below the peg top), `disassembly_dist.json`, `nist.json`.
  Plug and socket share the seated frame (peg bottom at z 0 = the table; 9 mm through-holes in a 25 mm block; pegs
  50 mm long, 0.5 mm end chamfers, **holes without chamfer**).
- Clearance (diametral, mid-depth cross-section, area-equivalent diameter for round): round 4 / 8 / 12 mm
  0.095 / 0.144 / 0.261 mm; rect 8 0.185 × 0.153, rect 12 0.155 × 0.225 mm (our Factory 8 mm hole: 1.01 mm).
- The pipeline loads them as AutoMate assemblies: `automate_scene.py` reads `AUTOMATE_ASSETS` (default unchanged),
  `run_impedance_test.sh` passes it through `env -i`:
  `AUTOMATE_ASSETS=~/ci_mpc_assets/nist AUTOMATE=nist_round_8mm scripts/demo_automate.sh --headless ...` (hand-written
  likelihood via `--geo`; its chamfer guess 0.5 mm does not match the chamferless NIST holes).
- Unit metadata: `round_hole_4mm/8mm` (and our `factory_hole_8mm.usd`) declare metersPerUnit 0.01 / upAxis Y with
  metre, Z-up points. Composition ignores a referenced layer's stage metadata, and every peg result inserts into the
  9 mm bore at the right height, so **no existing peg result is affected**; the wrappers author the correct metadata,
  the shared Factory file is left unchanged.
- **Pipeline smoke test** (`~/ci_mpc_runs/h5/smoke`, nist_round_8mm, plain probe, `--geo`, wrist F/T logged, 1 run
  each, H5 = held out, no tuning): offset 0: **inserted** (depth err 0.00, xy 0.06 mm, 12.6 s; a direct hit with
  probe 0). Offset 2 mm (1.41, 1.41): **failed**, 24 probes / 155 s, belief std 5.16 → 5.19 mm (no information),
  probes drifted to +y 3–4 mm (true hole −1.4, −1.4). Mechanism: chamferless hole, 0.07 mm radial clearance: an upright
  peg partly over the hole is still carried by the face, so every probe > ~0.1 mm off reads flat (tip ±0.1 mm) and
  excludes almost nothing; the `--geo` 0.5 mm chamfer guess is wrong for these holes. Probing as built (tip height +
  chamfer contacts, tuned on the chamfered Factory hole) does not transfer; needs an edge cue (lateral force / tilt when
  the peg's 0.5 mm chamfer catches the hole edge) or a spiral / tilt search. Recorded as a peg-overfit result.
- **H5 round 1** (`~/ci_mpc_runs/h5/r1` + smoke; pipeline, plain probe, `--geo`, 25 probes / 150 s, 1 run each):

  | task (clearance) | 0 mm | 1 mm | 2 mm | 3 mm |
  |---|---|---|---|---|
  | round 4 mm (0.095) | ✓ 11.4 s | – | ✗ | – |
  | round 8 mm (0.144) | ✓ 12.6 s | ✓ 14.0 s | ✗ ✗ | ✗ |
  | round 12 mm (0.261) | ✓ 15.8 s | – | ✗ | – |
  | rect 8 mm (0.19 × 0.15) | ✓ 11.0 s | – | ✗ | – |
  | rect 12 mm (0.16 × 0.23) | ✗ | – | ✗ | – |

  6/6 successes within 1–2 probes (a direct hit at the estimate); 0/7 at ≥ 2 mm, all with 25 uninformative flat
  probes. rect 12 mm fails even at 0 mm (not investigated yet). H5 is a clean negative for the peg-tuned probe
  strategy: needs an edge cue or a search that does not rely on chamfer / tip height (next H5 step, held out: design
  on the Factory / AutoMate tasks, evaluate on H5).
- Batched design (after peg fidelity passes): one task per run (Factory, `ci_hole_top`, `batched_probe` and the
  likelihood assume one geometry); `CI_TASK=nist:<id>` / `automate:<id>` filled from the same `info()`; the
  `ep_override` randomization carries over, plus socket yaw. AutoMate-100: one assembly per run, H3-100's offsets
  (seed 1000 + id) for a paired comparison with src-f1's pipeline runs.

### 2026-10-28 (15:40): held-out cross-task check of C3 (MF3 + gate 3 mm): no gain anywhere, slower everywhere (`~/ci_mpc_runs/cross_c3`)
- `scripts/queue_cross_task_c3.sh`, D1 parameters unchanged, nominal scene, wrist F/T logged. Stopped at 15:36 for
  the robot session (src-54) with H3 22/24 done (01041 both arms and 00700 c3 missing); compared on paired runs only.

  | Task | Arm | Inserted | Contact median (successes) | **Wrist F/T peak median** | Observer peak median |
  |---|---|---|---|---|---|
  | H1 peg conditions (15) | plain | **15/15** | **12.7 s** | 7.3 N | 10.0 N |
  | | C3 | 14/15 | 17.9 s | 7.8 N | 7.9 N |
  | H2 gear (5) | plain | 2/5 | **18.3 s** | 14.0 N | 7.3 N |
  | | C3 | 2/5 | 36.0 s | 9.7 N | 8.4 N |
  | H3 AutoMate (10 paired) | plain | 5/10 | **23.9 s** | 13.3 N | 7.8 N |
  | | C3 | 5/10 | 41.5 s | 11.4 N | 7.6 N |

- Success: equal on H2 and H3 (H3 4 flips of 10, both directions, inside the 7/36 same-code noise), C3 one worse on H1
  (friction 1.0). Time: C3 slower on every task (+5 s, +18 s, +18 s median). Force (wrist F/T): equal on H1; lower on
  H2 / H3 (−4.3 / −1.9 N median) but on 2 + 5 successes, not significant. C3 handed over on all three tasks (6 / 7 / 14
  phases), so the gate does fire outside the peg (on H3 the hand belief often collapses below 3 mm).
- Verdict: the C3 candidate does not beat plain held out. It is a safe-but-slower controller, consistent with D1
  (equal success and true force). Not adopted; plain stays the default. The H2 / H3 force hint is worth a check
  only with more runs (H3-100).
- Resume: rerun the 3 missing H3 runs if needed (the queue script does not skip finished runs: run them by hand with
  the H3 offsets); H3-100 (`queue_h3_100.sh`, resumable, nothing ran yet) needs its WAIT_FOR set to "" (the cross-task
  log never got "queue done").

### 2026-10-28 (afternoon): chamferless hole search, dev set + tilted probe (in progress; H5 stays held out)
- Task (user, via src-5e): a hole search that works without a hole chamfer or tip-height cue (H5 NIST: ≥ 2 mm offsets
  0/7, all probes flat). Rules: design and tune on a dev set, H5 only at the end, wrist F/T as the force metric, one
  lever at a time, the chamfered default unchanged (new search behind a flag).
- **Dev set** (`scripts/isaac/dev_nochamfer_assets.py`, `~/ci_mpc_assets/dev_nochamfer`, AutoMate layout, procedural,
  no NIST parts): `dev_round_8mm` (peg 8.00 / hole 8.10 mm), `dev_round_10mm` (10.00 / 10.15), `dev_square_10mm`
  (10.00 / 10.15 square); 30 × 30 × 15 mm blocks, 40 mm pegs with a 0.5 mm end chamfer, no hole chamfer (NIST: 25 × 25
  × 9 mm, 50 mm pegs). Plain probe on dev round 8 reproduces H5: 0 mm inserted (4.9 s), 2 mm failed (25 flat probes, 123 s).
- **Lever: `--tilt-probe DEG`** (`peg_insert_demo.py`, off by default): probe with the peg tilted (ry), so its lowest
  rim point drops into a sharp-edged hole wherever it is over it; the belief (HoleBelief) models a sharp hole
  (R = peg half width + `--tilt-clearance`/2, chamfer 0) and probes place the low point; below `--tilt-std` (0.4 mm) the
  peg goes upright at the estimate and the usual probe / centering / push take over. Tilted calibration touch (low point
  9.5 mm off on the diagonal) sets the grasp height.
  Development iterations (dev round 8 mm, 10°, offsets (1.41, 1.41), (−2.5, 1.5), (0, −3), 1 run each):
  1. Plain HoleBelief rules, probe where P(hole under the low point) is highest: 1/2 inserted (2 mm: 58 s, 11 tilted
     probes, handover 0.6 mm off). The drop signal is strong (one drop: belief std 5.7 → 0.48 mm), but probes kept
     landing deep inside the hole (no new information).
  2. + face rings (the tilted face meets the edge with its interior) + edge-seeking probes (P(under) closest to 0.5):
     0/3. Cause found from the logs: the flat readings sank from −0.1 to −0.7 mm over a run (each press slips the peg up
     in the fingers), as deep as real drops.
  3. + flat reference = the highest of the last 4 raw low-point heights: flats back to ±0.1 mm, but still 0/3. The
     model (offline, true hole) predicts every measured height within ~0.1 mm (drops 0.2–1.5 mm, direction-dependent),
     so the physics is right; the belief rules are too loose: pen_tol 0.3 mm swallows the 0.2–0.4 mm drops.
  4. + contact likelihood (`HoleBelief(gap_sigma=1e-4)`: the smallest peg-hole gap at the measured pose ~ N(0, 0.1 mm)):
     offline replay of the logged probes converges to 0.1–0.5 mm (the in-hand offset), Isaac: 0/3, estimates 0.5–1.4 mm off but slow:
     edge-seeking probes put the low point barely inside, where drops are 0.1–0.3 mm.
  5. + information-based probe choice (`next_probe_info`: candidate with the largest weighted variance of the predicted
     drop over the belief): **localizes in 5–9 tilted probes**. 1/3 inserted ((1.41, 1.41): 32 s, 5 tilted probes,
     0.6 mm at handover). (0, −3): localized 0.06 mm off, but upright read flat several times, then stalled at 9.5 of 15 mm
     (suspect: tilted presses rotate the peg in the fingers, then it jams in the 0.1 mm hole). (−2.5, 1.5): estimate
     right, but std stayed 0.5–0.8 mm, never went upright.
  6. `--tilt-max-probes 12` + truth diagnostics (peg axis vs hand axis; peg position in the hand frame since the grasp,
     also `res.json` `peg_slip_hand_mm`), `~/ci_mpc_runs/nochamfer/tilt6`, `tilt7`: (0, −3) 0/3 over tilt5–7 with the
     ry tilt (each: localized 0.2–0.3 mm, then 11.4–11.8 mm short), (−2.5, 1.5) 0/2 (once 3 mm short). At the handover the
     peg sits 0.5–0.6° off the hand axis and has moved 0.3 mm. **Mechanism:** the fingers close along y, so an ry tilt
     loads the peg in the pad plane, where only friction holds it; with 0.10 mm diametral clearance a 0.58° peg wedges at
     0.10 / tan 0.58° ≈ 10 mm, where the earlier runs stalled.
  7. **`--tilt-axis x`** (one lever: tilt about x, across the pads): at the handover the peg is 0.06–0.48° off the hand
     axis and has moved 0.07–0.35 mm. Round 8: 2/5 ((0, −3) 35 s, 6.2 N; (−2.5, 1.5) 21 s, 7.7 N); round 10: **3/3**
     (54–102 s, 6.3–14.5 N); square 10: 0/3 (see below). Round-8 failures, three different mechanisms:
     - (1.41, 1.41), (3, 0): localized, entered 3–4 mm, then the **push wedged** 3 / 6.4 mm short. Wrist over 15 s: 2.2 N
       lateral, 2.8 N down, 0.27 Nm about x. The observer reads no torque (rotational stiction absorbs it), so the fix
       must not need sensing.
     - (−1, −2): localized 0.06 mm off in 3 probes and entered 1.3 mm; then **lateral centering** (built for chamfers)
       moved the hand 0.8 mm while the tip was in the bore, the peg slid 0.88 mm in the fingers, and the push stalled.
  8. Levers for these, each run alone first:
     - `--push-wiggle 0.5` (once the push stalls, cone the commanded axis at 0.5° at 1 Hz, +6 s push budget): (3, 0)
       **inserted** (wiggle started at −11.93 mm, 57.5 s, 11.0 N). (1.41, 1.41) did not reach the push this time: the
       tilted search looped (below).
     - **Search loop, found and fixed:** with the lateral force of a tilted press (1–2 N at 1500 N/m) the measured low
       point lands 0.7–1.3 mm short of its target, back towards the last probe. Excluding only measured points re-picked
       the same spot (probes 2–6 within 0.4 mm). The commanded targets are now excluded too (tilt mode only).
     - `--tilt-engage 0.0005` (in tilt mode, 0.5 mm deep counts as in the bore: push, no centering): opt-in, not run alone yet.
     - `--tilt-upright-at-est`: the first upright probe goes to the estimate. Upright `next_probe` keeps 1.5 mm from earlier
       probes, but on a sharp hole only the estimate (within the peg's 0.5 mm end chamfer) can capture. Square (0, −3):
       localized 0.04 mm off, then 17 upright probes wandered over the face. Running alone now (`tilt9_est`).
  - **Square 10: 0/3, parked.** The belief models a round peg in a round hole, but the tilted square peg's low point is a
    corner. The flats also let the peg turn 1.2° and move 0.5–0.9 mm in the hand, even with the x tilt. It needs a
    shape-aware hole model; H5 has rect 8 / 12 mm.
  9. Results of the single-lever runs:
     - `--tilt-upright-at-est`: no clean evidence. Of 4 runs, 1 inserted ((3, 0); that run did not stall), and the 3
       failures came from other causes (square model; centering slip; a flat-reference bug). Left out.
     - `--tilt-engage 0.0005`: 2/2 ((−1, −2), the centering-slip case: 18.8 s; (0, −3): 55 s).
     - **Flat-reference bug, found by offline replay** (`tiltpred` on (1.41, 1.41)): the model predicts the first 6
       tilted heights within 0.05 mm, then every later drop reads ~0.35 mm short. Four drops in a row (probes 2–5) had
       made a drop height the flat reference (max of the last 4 raw heights). Fix: only probes the belief predicts flat
       (`HoleBelief.predicted_drop` < 0.1 mm) update the reference. (1.41, 1.41) then inserted in 21.5 s.
  10. **Combined sweep** (`~/ci_mpc_runs/nochamfer/sweep1`; `--tilt-probe 10 --tilt-axis x --push-wiggle 0.5
      --tilt-engage 0.0005` + the flat-reference fix; 8 fresh offsets (seed 500, r 1–4 mm) per hole, plus (1.41, 1.41)):

      | dev hole | inserted | contact median (range) | wrist max / 50 ms / pre-seat (median, lag-corrected) | slip |
      |---|---|---|---|---|
      | round 8 (0.10 mm diametral) | **9/9** | 42.5 s (21–57) | 18.8 / 11.8 / 11.7 N | 0.39 mm |
      | round 10 (0.15 mm) | **8/8** | 42.0 s (21–51) | 15.9 / 9.7 / 8.9 N | 0.40 mm |

      Plain probe on the same hole: 0/2 at 2 mm. Force: the max is often a 1-sample spike at the drop into the bore
      or at seating (up to 25 N); `--tilt-engage` pushes from 0.5 mm deep, so the drop is fast. Open lever: a slower
      final descent.
  11. **H5 (held out), once, flags frozen** (`~/ci_mpc_runs/h5/tilt_r1`; same starts as H5 round 1 + smoke; 21:00–22:40,
      1 instance next to H3-100 and the held-out real-arm queue):

      | task (diametral clearance) | 0 mm | 1 mm | 2 mm (1.41, 1.41) | 3 mm (−2.12, 2.12) |
      |---|---|---|---|---|
      | round 4 (0.095) | ✓ 53.7 s (plain ✓ 11.4) | – | ✗ (plain ✗) | – |
      | round 8 (0.144) | ✓ 42.3 s (plain ✓ 12.6) | ✓ 17.0 s (plain ✓ 14.0) | **✓ 22.9 s** (plain ✗ ✗) | **✓ 24.2 s** (plain ✗) |
      | round 12 (0.261) | ✓ 32.1 s (plain ✓ 15.8) | – | **✓ 92.9 s** (plain ✗) | – |

      **7/8 vs plain 4/8; at ≥ 2 mm 3/4 vs 0/4.** At ≤ 1 mm both are 4/4, but the tilt search is 2–5× slower: it always
      runs the tilted search first, even when an upright probe at the estimate would hit. Round 4 failure: belief std
      5.11 → 5.18 mm after 12 tilted probes (no information). A 4 mm peg (radius 2 mm, tip 40 mm below the TCP) drops at
      most ~0.1–0.2 mm into a 4.1 mm sharp hole (probe 11, low point 1.8 mm from the centre: −0.12 mm), inside the
      flat-reading noise; the thin peg also turned 0.98° and moved 0.7 mm in the fingers. Wrist (lag-corrected) max
      6–22 N, pre-seat 4–22 N (round 4 at 2 mm: 22.5 N during the failed search). Round 12 at 2 mm localized after 11
      tilted probes (std 0.38 mm) but took 21 probes in all.
      Mechanisms for the next design round (dev set, not H5): an upright probe at the estimate first (a hit at ≤ 1 mm
      costs one probe; the tilt search only after a flat read), and a larger tilt or a shorter grasp for thin pegs
      (bigger drop per mm).
  12. **`--tilt-first-upright`** (dev set, one lever: one upright probe at the estimate after the tilted calibration,
      the tilted search only if it does not go in; `~/ci_mpc_runs/nochamfer/sweep2_upfirst` vs `sweep1`, same 14 starts:
      round 8 / 10 at 0, 1, 0.8 mm + 4 sweep offsets): **14/14 vs 14/14**, contact median at ≤ 1 mm **21.4 vs 41.0 s**
      (3 of 6 direct hits in 6.3–6.7 s; the baseline took 15–95 s there), at 1–4 mm 32.3 vs 36.1 s (a missed upright
      probe costs about one probe; the per-run spread is ±20 s). Pre-seat force median 9.1 vs 11.8 N. **Adopted** into the
      chamferless flag set: `--tilt-probe 10 --tilt-axis x --push-wiggle 0.5 --tilt-engage 0.0005 --tilt-first-upright`.
  13. **Thin peg** (dev set: new `dev_round_4mm`, 4.00 / 4.09 mm, as H5 round 4's 0.095 mm; adopted flags +
      `--tilt-first-upright`; 3 starts at 2–2.2 mm, `~/ci_mpc_runs/nochamfer/thin_t10`, `thin_t20`, `thin_t20s`).
      Offline first (model, low point grid ±4 mm): the area where a tilted press drops > 0.2 mm is 1.6 mm² for round 4
      vs 13 mm² for round 8 at 10°, and 3.9 / 5.0 mm² at 20° / 30°. A thin peg is a ~8× smaller target, so tilt alone
      cannot close the gap.

      | arm | inserted | localized (std < 0.4 mm) | failures |
      |---|---|---|---|
      | tilt 10 | 2/3 (one: upright centering luck at offset ≈ peg radius) | 0/3 | no information (std 5.1 → 5.3 mm) |
      | tilt 20 | 2/3 (one: same luck) | 2/3 | localized 0.25 mm off, then upright `next_probe` jumped ≥ 1.5 mm away |
      | tilt 20 + `--tilt-upright-spiral 0.00017` | 1/3 | 1/3 (+1 at 0.48 mm) | push jammed at −5.3 mm (peg pivoted 0.6 mm in the fingers; wiggle did not free it); push stalled at −0.13 mm; one start got no information (std 5.2) |

      **Not solved, nothing adopted.** Tilt 20 makes the search informative for thin pegs (as predicted offline). The
      spiral (new flag, default off) fixes the upright phase when the estimate is good. But a 4 mm peg in a 0.09 mm hole
      then jams on insertion, and the slip in a 4 mm grasp is the same order as the clearance. Three starts per arm is
      too few to rank the arms. Next ideas: a sliding tilted scan (continuous contact covers area much faster than
      discrete presses), and a compliant / lower-force push for thin pegs. H5 round 4 stays a known failure.
  14. **Thin-peg levers, one at a time** (src-5e: at most two, ≥ 3 starts each, adopt only if better than 1–2/3
      without slowing round 8 / 10; base = tilt 20 + upright spiral):
      - `--push-step 0.002` (softer push): **0/3**. One start got no information; one push crept to 4.8 mm short in its
        21 s budget (peg straight: 0.29°); one stalled at −3.1 mm with the peg 1.4 mm along the pads. Not adopted.
      - `--tilt-slide 0.003` (sliding tilted scan, belief updated every 0.3 s along the move). The first version never
        moved the pressed peg: each step commanded 0.3 mm past the measured pose, ~0.45 N, below the sliding friction.
        Fixed with its own advancing setpoint + 2.5 N lateral feedforward; that run set is in `thin_t20s_slide_bug`.
        Fixed: **3/3** (36, 9, 58 s), but the slide only worked in one of them ((2, 1): drops −0.82 / −0.40 mm,
        localized in 7 probes); the other two hit early.
      - **No-slowdown check of the whole thin set on round 8 / 10** (`sweep3_thinpkg`, 4 sweep starts each): **5/8 vs
        8/8** with upright-first alone on the same starts. All three failures localized (std 0.24–0.35 mm) and then
        wedged on the push at −4 to −12 mm. The 20° presses turn a wider peg 0.36–0.67° in the fingers (0.1–0.3° at
        10°; in one run it also moved 2.4 mm along the pads).
      - **Decision: the thin set, gated by size** (`--tilt-thin-auto 0.003`: peg half width < 3 mm → tilt 20, spiral,
        slide). Round 8 / 10 are unchanged by construction; the thin evidence is weak (n = 3).
  15. **Design frozen** for the final H5 pass: `--tilt-probe 10 --tilt-axis x --push-wiggle 0.5 --tilt-engage 0.0005
      --tilt-first-upright --tilt-thin-auto 0.003`. Rect / square (`--tilt-rect`, model only, not validated on the dev
      square) stays out.
  16. **Final H5 pass (held out, once, frozen design)** (`~/ci_mpc_runs/h5/tilt_final`, same 8 starts):

      | start | plain | H5 round 1 (iteration 11) | final |
      |---|---|---|---|
      | round 4, 0 mm | ✓ 11.4 s | ✓ 53.7 s | ✗ |
      | round 4, 2 mm | ✗ | ✗ | **✓ 17.7 s** |
      | round 8, 0 mm | ✓ 12.6 s | ✓ 42.3 s | ✓ **8.0 s** |
      | round 8, 1 mm | ✓ 14.0 s | ✓ 17.0 s | ✓ 19.2 s |
      | round 8, 2 mm | ✗ ✗ | ✓ 22.9 s | ✗ (1.09 mm short, threshold 1.0) |
      | round 8, 3 mm | ✗ | ✓ 24.2 s | ✓ 40.7 s |
      | round 12, 0 mm | ✓ 15.8 s | ✓ 32.1 s | ✓ **6.5 s** |
      | round 12, 2 mm | ✗ | ✓ 92.9 s | ✓ 50.6 s |

      **6/8 (round 1: 7/8, plain: 4/8); at ≥ 2 mm 3/4 in both passes.** Upright-first transferred: 0 mm on round 8 / 12
      takes 6.5–8 s (round 1: 32–42 s). The thin set solved the round 4 start nothing else did, and lost round 4 at
      0 mm. Two mechanisms there:
      - the upright first probe landed 0.9 mm off its target (the lateral move from the calibration spot had not
        settled; a thin peg captures within ~0.5 mm);
      - the slide read false drops (−0.16 to −0.30 mm, 4–5 mm from a 2 mm-radius hole). Sliding friction pushes the
        peg up in the fingers (−0.34 mm by the handover), and the flat reference only updates on presses, so the
        belief localized confidently 5 mm off.
      The round 8 2 mm failure is a marginal push (0.09 mm past the threshold). One run per start: 6/8 vs 7/8 is within
      the noise.
      **The chamferless design is done** (src-5e). Held-out verdict: at ≥ 2 mm it turns a 0/4 plain result into 3/4,
      and near the hole it is now as fast as plain. Known limits: thin pegs (slide false drops; grasp slip of the order
      of the clearance) and rect / square (no validated model).
  16b. **H5, 3 reps per arm** (measurement only, flags frozen; reps 2–3 in `~/ci_mpc_runs/h5/reps/{plain,tilt}`, rep 1 =
      `tilt_final` / H5 round 1 + smoke; contact s per success):

      | start | plain (rep 1 / 2 / 3) | frozen design (rep 1 / 2 / 3) |
      |---|---|---|
      | round 4, 0 mm | ✓3 ✓5 ✓5 | ✗ ✓8 ✓20 |
      | round 4, 2 mm | ✗ ✗ ✗ | ✓18 ✗ ✓50 |
      | round 8, 0 mm | ✓4 ✓6 ✓5 | ✓8 ✓8 ✓8 |
      | round 8, 1 mm | ✓6 ✓4 ✓5 | ✓19 ✓21 ✓11 |
      | round 8, 2 mm | ✗ ✗ ✗ | ✗ ✓27 ✓17 |
      | round 8, 3 mm | ✗ ✓113 ✓66 | ✓41 ✓40 ✓40 |
      | round 12, 0 mm | ✓7 ✓3 ✓4 | ✓6 ✓7 ✓7 |
      | round 12, 2 mm | ✗ ✗ ✓97 | ✓51 ✓41 ✓37 |

      **≥ 2 mm: 10/12 vs 3/12** (paired +7 / −0, sign test p = 0.016; median contact 40 vs 97 s). ≤ 1 mm: 11/12 vs 12/12
      (+0 / −1; 8.1 vs 5.2 s). All: 21/24 vs 15/24 (p = 0.07). **Held-out verdict:** the chamferless search solves
      2–3 mm errors on the NIST board where the probe as built mostly fails. It costs ~3 s near the hole and one round
      4 run (the thin-peg slide false drops).
  19. **Thin-peg slide false drops: `--tilt-slide-refresh`** (one lever: slide samples the belief predicts flat also
      update the flat reference; dev round 4, the frozen thin set, 4 starts each,
      `~/ci_mpc_runs/nochamfer/thin_refresh{_base,}`): **2/4 vs 1/4**.

      | start | base | + refresh |
      |---|---|---|
      | (1.41, 1.41) | ✓ (localized) | ✗ localized, push stalled at −4.65 mm |
      | (2, 1) | ✗ localized, push stalled at −4.10 mm | ✓ |
      | (−2.5, −1) | ✗ no information (std 5.25 mm, 10 slides) | ✗ no information (std 5.48) |
      | (0, 3) | ✗ no information (std 4.69) | ✓ 113 s (std 1.95) |

      Of the 6 failures, 3 are push jams after a good localization and 3 are searches with no information (10 slides
      over the area, no drop). Neither is what the refresh addresses. **Not adopted** (+1 of 4 is not separable from
      noise), no H5 re-measurement. **Round 4 is recorded as grasp-limited:** in-hand slip 0.3–1.1 mm and peg tilt
      0.4–1° over a run, for 0.045 mm radial clearance. The pushes wedge after good localizations, and the search
      signal of a thin tilted peg (≤ 0.2–0.6 mm drops over a few mm²) is small against that slip. Fixing it needs a
      grasp change (e.g. a deeper grasp or a centring touch), not more search tuning.
  18. **Square / rect (dev only, after the design freeze; src-5e item).**
      - **Rect 12 failure at 0 offset on H5 (diagnosis, no H5 runs):**
        - The NIST rect assets are consistent offline: plug tip and hole are centred and axis-aligned, with
          0.08–0.11 mm clearance per side.
        - In-grasp yaw (new `peg_yaw_hand_deg`) stays within 0.07° on the dev square and dev rect.
        - src-35's asset variants all insert rect 12 at 0 (15.7 / 6.2 / 9.5 s). The cause is a systematic in-hand
          y offset of the peg bottom, −0.21 to −0.38 mm in every scene. The hand arrives ~1.45 mm off-centre, and the
          first finger tips the standing peg ~0.4° before the second clamps (src-35). Probe 0 then lands on the rim,
          and plain probing variance does the rest.
      - **New dev assets:** `dev_rect_12x8mm` (12 along x, 8 along y; gripped across its 8 mm side, fingers
        8.0 mm in all 9 runs, as NIST rect 12) and `dev_rect_8x12mm` (rotated 90°, gripped across 12: the non-NIST
        orientation). Correction (13:00): I first misread "fingers 12.0 mm" grasp lines of NIST round 12 runs as the
        dev rect's and called it "gripped across 12".
      - **Plain probe on dev_rect_12x8mm:** (0, 0) ✓ 11.5 s, (1, 0) ✗, (0, −1) ✗. **Dev square:** (0, 0) ✓ 2.9 s,
        (1, 0) ✗, (0, −1) ✓ 4.7 s.
      - **Tilt search on dev_rect_12x8mm, round vs rect model** (`--tilt-rect 0.006,0.004`, frozen flags, 3 starts):
        round 2/3 (55, 85 s) vs rect model 2/3 (137, 16 s). The same start, (1.78, −1.35), fails in both with no
        information (std 4.8 mm after 12 tilted probes). **The rect model gives no gain here, not adopted.**
      - **`--grasp-settle 0.0003`** (one lever: the TCP within 0.3 mm of the grasp pose before closing; plain, 0
        offset): the TCP error at the grasp drops from 1.48 to 0.30 mm, but the in-hand y offset stays (round 8:
        −0.26 → −0.23 mm; rect: −0.21 mm both). **The approach error is not the main cause of the offset;** not adopted.
      - The dev rect is NIST-faithful in grip, and plain inserts it at 0. That matches src-35's diagnosis of the H5 r1
        rect 12 failure as plain-probing variance (their base asset also inserts at 0).
  17. **D1 no-regression** (`~/ci_mpc_runs/d1_noreg`, plain D1 arm, defaults, 10 offsets, 2026-10-29 05:00): **10/10**,
      median contact 30.7 s (10-28 plain batches: 10/10 at 27.3 s and 10/10 at 30.3 s). The default path is unchanged
      (all chamferless flags off; it only gained diagnostics). H1–H3 run the same default path; their 10-28 numbers
      (cross-task / held-out real-arm base arms) stand.
- **Resume here:** (1) D1 / H1–H3 no-regression: every new flag is off by default, and the default path only gained
  diagnostics (slip, tare time) and `c["tilt"]` reset after the push (a no-op without tilt). One D1 batch to confirm
  when capacity allows. (2) H5 round 4 / 8 / 12 with these flags, once only (held out), when capacity allows
  (src-5e: no new instances while H3-100 + item 3 + src-35 run). (3) Square / rect: a shape-aware hole model.

### 2026-10-28 (12:20): integrator in the C3 phase: it partly replaces the stiction feedforward but adds nothing on top of MF3 (`night/run_integ.sh`)
- One lever: `--c3-integral` turns the controller integrator on during the C3 phase only (the probe commands keep it
  off; `peg_insert_demo.py`). The controller's integral only acts near the target (|e| < 3 mm, slow), so it can push
  through the stiction band, where the spring force equals the stiction (src-35, vectorized step 4c). D1, 10 offsets
  per repeat, gate 3 mm in every arm. Force: true peak from the hole contact report (normal only; wrist F/T recheck running).

  | Arm | Reps | Inserted | Contact mean / median | C3 phases deep (≥ 21.9 mm) | True peak median / mean |
  |---|---|---|---|---|---|
  | MF3 + gate (baseline) | 4 | 40/40 | 30.9 / 25.1 s | 20/20 | 14.8 / 13.8 N |
  | MF3 + gate + integral | 4 | 39/40 | 32.1 / 28.9 s | 17/17 | 15.0 / 14.2 N |
  | no feedforward + gate | 3 | 30/30 | 36.8 / 32.3 s | **0/13** (median depth 12.8 mm) | 14.5 / 12.8 N |
  | no feedforward + gate + integral | 3 | 29/30 | 34.7 / 30.8 s | **7/11** | 14.8 / 13.9 N |
  | real-arm match: C3 + gate | 3 | 30/30 | 24.1 / 24.9 s | 9/10 | 7.6 / 8.1 N |
  | real-arm match: C3 + gate + integral | 3 | 30/30 | 26.2 / 20.2 s | 9/9 | 9.4 / 9.5 N |
  | real-arm match: plain | 3 | 30/30 | 20.7 / 16.0 s | – | 7.4 / 8.2 N |

- **The stall is the stiction band, confirmed.** Without feedforward, no C3 phase reaches depth (0/13); the integrator
  alone brings 7/11 down. So src-35's mechanism holds for C3: integral off + a spring that only reaches stiction.
- **On top of MF3 the integrator adds nothing:** MF3 already takes 100 % of phases deep; with the integral, the median
  is 3.8 s slower (within repeat noise) and there is one failure (-4,2: ran out of time without a C3 phase, so it is not C3's).
  The no-feedforward + integral failure (-5,0) is also a run without a C3 phase. Keep MF3, integral off.
- Real-arm match: the integrator speeds the median up (20.2 vs 24.9 s) but not the mean, and the true peak is higher
  (9.4 vs 7.6 N); plain (16.0 s, 7.4 N) still wins. No reason to try C3 on the robot.

### 2026-10-28: true contact force (wrist F/T): C3's engaged-peak gain was an observer artifact; the true peak is the same in plain and gated C3 (`scripts/c3_night_cmp.py`, `night/ft_*`)
- Prompted by src-35: with the wrist F/T in pipeline holds, the observer over-reads by ~2.5 N (stiction: the spring
  stretch counts as contact force). `peak_force_engaged_N` is the observer's |F|, so arms with different feedforward
  could shift its bias without any change in true force. Checked offline on every D1 run against the PhysX contact
  report on the hole block (`hole_contact.csv`, in each run dir; `c3_night_cmp.py` now prints both).
- **Caveat (src-35): the hole contact report is not full truth.** It carries normal impulses only (no friction), and a
  free peg resting in the hole reads 2x its weight (entry "Ground truth for contact"). In src-35's holds it read 3.56 N
  vs wrist F/T 2.51 N. Friction-carried load matters most in centering (lateral stick-slip). Recheck pending: D1 plain vs
  MF3 + gate 3 mm, 2 repeats each, with the wrist F/T (`night/run_ft.sh`, after the integrator queue).
- **Result (hole contact; confirmed by the wrist F/T below): the engaged peak is equal across arms.** (The 5–8 N
  observer offsets in this table are against the hole report, which reads high; see the correction below.)

  | Arm (nominal unless noted) | n | Observer peak median | True peak median / mean | Observer − true median |
  |---|---|---|---|---|
  | plain | 30 | 10.2 N | 14.8 / 13.7 N | −5.0 N |
  | MF3, never hand over | 40 | 9.1 N | 15.0 / 13.7 N | −5.9 N |
  | MF3 + gate 3 mm | 40 | 7.5 N | 14.8 / 13.8 N | −6.4 N |
  | MF3 + gate 2.5 mm | 40 | 7.5 N | 14.9 / 13.7 N | −7.0 N |
  | MF3 ungated | 40 | 8.3 N | 15.9 / 17.7 N (p90 26.8) | −8.2 N |
  | real-arm match: plain | 30 | 6.4 N | 7.4 / 8.2 N | −3.5 N |
  | real-arm match: C3 + gate 3 mm | 30 | 5.8 N | 7.6 / 8.1 N | −2.5 N |

  True peak plain − gated C3: mean −0.11 N (bootstrap 95 % CI −1.85 to +1.58, Mann-Whitney p = 0.92); real-arm
  match +0.18 N (p = 0.40). The "−1.46 N, p = 0.001" gain (entry above, observer) does not survive.
- **Wrist F/T recheck (2026-10-28 13:30, `night/run_ft.sh`, the truth incl. friction, tared at the first hover):**
  D1, plain vs MF3 + gate 3 mm, 2 repeats each (20 runs per arm), `WRIST_FT=1`.

  | Arm | Inserted | Contact median | **Wrist F/T peak median / mean / p90** | Hole contact median | Observer median |
  |---|---|---|---|---|---|
  | plain | 20/20 | 28.9 s | **9.3 / 9.3 / 12.2 N** | 14.9 N | 10.0 N |
  | MF3 + gate 3 mm | 20/20 | 33.7 s | **9.0 / 9.7 / 12.5 N** | 15.0 N | 8.3 N |

  Wrist plain − C3: mean −0.46 N (CI −1.75 to +0.84, p = 0.64): **equal, confirmed.** The peak sits in centering
  (17/20 plain, 15/20 C3; the rest in the C3 phase). Per-phase wrist peaks: centering 9.0 / 8.9 N, C3 phase 8.9 N,
  plain's push 5.1 N, push after C3 4.7 N. So the C3 phase presses ~1.7x harder than plain's push over the same depth.
- **Correction to the bias numbers above:** they were against the hole contact report, which over-reads the wrist
  F/T by ~5.7 N (14.9 vs 9.3 N, as src-35 warned). Against the wrist F/T, the observer reads +0.7 N for plain
  and −0.8 N for gated C3. The bias is small but differs between the arms by ~1.5 N, which is exactly the size of the
  "C3 gain". Use the wrist F/T (`peak_force_wrist_engaged_N` in res.json) as the force metric; the hole contact report
  only for relative checks within an arm.
- Where the true peak sits: in the **centering phase** in 27/30 plain, 34/40 never-hand-over and 32/40 gated runs.
  Centering runs before any C3 handover and is the same code in every arm, so the C3 phase cannot change the run's peak.
  Per-phase true peak medians: centering 11.4–14.5 N, push to the bottom 4.8–5.5 N, C3 phase 10.2 N. So C3's own
  phase presses about twice as hard as plain's push over the same depth. The observer under-reads centering (lateral wedge
  contact during a slow stick-slip move), which is why it ranked the arms wrongly.
- Mechanism of the artifact: the observer bias depends on the motion and the feedforward (stiction holds the spring
  stretch; src-35 step 4c), so it differs by arm. Don't compare arms on `peak_force_engaged_N`; use the true peak
  (hole contact on the peg scene, wrist F/T where logged).
- Consequence: on D1, gated C3 (MF3 + 3 mm) = plain on success (40/40 vs 30/30), time (25.1 vs 25.0 s) and true
  force. MF3 ungated is worse on true force (mean 17.7 N, p90 26.8 N). Gated C3 is safe, not better. The held-out
  check (`queue_cross_task_c3.sh`, H3-100) now logs the wrist F/T (`WRIST_FT=1`); gear / AutoMate scenes have no
  hole contact report.

### 2026-10-28: free-space MPC session for the real FR3 (`scripts/real/mpc_free_space_session.sh`; Isaac check `~/ci_mpc_runs/real_prep/sim_mpc_free*`)
- **Frame fix:** mpc_node planned in URDF `fr3_hand_tcp`, but on the robot the controller (model_source franka) tracks
  the Desk profile's TCP, 8.5 mm further along the tool (same orientation): starting the MPC would have moved the arm
  8.5 mm. New `ee_profile` parameter (EeModel adds the frame fr3_link8 * profile tcp); set in `mpc_real.yaml` (+ the
  controller's default K 2500/2500/1000/130/130/45 commanded explicitly). Isaac (`mpc_sim.yaml`) unchanged.
- `scripts/real/mpc_free_space_real.py`: starts mpc_node, runs hold / home / steps / rotate / circle via `~/goal_pose` and
  `~/path`, safety stops (entry in REAL_ROBOT.md 5), json + raw.npz. The session script moves to home in joint space
  first (move_to_start), so the start pose does not matter.
- **Isaac check** (same driver, `mpc_real.yaml` limits, no profile, sim time): mpc_node solves 1.2 ms mean / 2.8 ms max;
  ±5 cm steps 1.22–1.33 s to 1 cm, 1.9–3.9 s to 1 mm, overshoot ≤ 0.13 mm, line deviation ≤ 2.1 mm, final 0.3–1.1 mm,
  peak 0.14 m/s (v_max 0.1 per axis); rotations reach 10 mrad in 2.1–2.9 s, final 1–11 mrad (wrist stiction, as before);
  circle r 4 cm at 6 cm/s: 1.06 mm RMS / 2.5 mm max vs the command, 0.72 mm radial RMS. The frame check aborts after
  2.0 mm when the profile frame is used against the sim's fr3_hand_tcp controller (as intended). Command gaps up to
  120 ms in sim are wall time vs a slower-than-real-time sim; on the robot the controller logs gaps > 50 ms ("no MPC
  command"), the session counts them.
- Both real scripts (`mpc_free_space_real.py` raw.npz `wrench*`, `c3_breakaway_real.py` raw.npz cols `obs_*`, `o*`) now
  log the controller's external-wrench observer and Franka's O_F_ext_hat_K side by side: src-35 found the observer
  over-reads the hand force in Isaac probe holds (5.35 vs 2.5 N F/T: stiction stretch counted as contact), and the v3
  likelihood was trained on it; the real arm's bias needs measuring (free space first). Sim smoke test OK (Franka
  source absent in sim).

### 2026-10-27 (20:30): C3 overnight result: feedforward MF3 fixes the stiction stall, the handover estimate is now the limit; plain still wins (`~/ci_mpc_runs/c3_isaac/night`)
- 18 D1 queue runs (`night/run_night.sh`, 3 workers, 16:38–20:14, no tracebacks), pooled with the earlier repeats
  (`scripts/c3_night_cmp.py`). "Deep" = a C3 phase reached ≥ 21.9 mm.

  | arm (scene) | reps | inserted | contact mean / median | engaged peak median / p90 | C3 phases deep |
  |---|---|---|---|---|---|
  | M: measured friction, no ff (nominal) | 1 | 10/10 | 44.4 / 43.8 s | 10.4 / 12.7 N | 0/11 |
  | MF: ff 1.5 / 1.3 | 2 | 20/20 | 47.2 / 47.5 s | 9.3 / 11.3 N | 5/26 (19 %) |
  | MF2: ff 2.2 / 2.0 | 4 | 36/40 | 45.5 / 38.1 s | 8.6 / 11.4 N | 17/38 (45 %) |
  | **MF3: ff 2.9 / 2.7** | 4 | 35/40 | 40.5 / 35.3 s | 8.3 / 13.2 N | **25/42 (60 %)** |
  | MF2, lateral ff only above 5 mm | 3 | 27/30 | 45.4 / 42.0 s | 8.7 / 11.1 N | 0/30 |
  | **plain probe (nominal)** | 3 | **30/30** | **31.5 / 25.0 s** | 10.2 / 11.0 N | – |
  | real-arm match: C3 (real friction + ff 1.4 / 1.25) | 3 | 28/30 | 38.6 / 39.0 s | 6.6 / 8.8 N | 13/33 (39 %) |
  | **real-arm match: plain** | 3 | **30/30** | **20.7 / 16.0 s** | 6.4 / 7.7 N | – |

- **Feedforward ladder is monotone so far** (19 → 45 → 60 % deep): at MF3 the applied ff (2.9 / 2.7 N) is above the
  measured breakaway (x 2.3, y 1.85, z 2.2 N), so the commanded force no longer has to beat stiction. The **0,0 stall at
  3.9 mm is gone at MF3**: 4/4 reach 24–25 mm (MF2: 1/4, the rest 5 mm). Lateral ff gated to the first 5 mm: 0/30 deep.
  The lateral ff is needed in the bore too, so the stall is lateral stiction all the way down, not only at the chamfer.
- **The remaining limit is the hole estimate at the handover, not friction** (MF2 + MF3, 80 phases):

  | estimate error at handover | phases | deep | depth median |
  |---|---|---|---|
  | < 1 mm | 36 | 86 % | 24.2 mm |
  | 1–2 mm | 20 | 55 % | 22.4 mm |
  | 2–3 mm | 14 | 0 % | 10.3 mm |
  | ≥ 3 mm | 10 | 0 % | 0.7 mm |

  On the real-arm match it is the same (< 1 mm: 13/14; ≥ 1 mm: 0/19). All 11 failures (MF2 / MF3 / real C3) are at
  −5,0 / −4,2 / 5,0. The handover came with an estimate 1.6–4.9 mm off (belief std 4–6 mm), the peg wedged in the bore at
  7–11 mm, and push-to-bottom timed out. Belief std predicts it: std < 3 mm → 79 % deep (47 phases),
  std ≥ 3 mm → 27 %.
- **C3 vs plain: plain still wins** on success (30/30 vs 35/40) and time (median 25 vs 35 s nominal; 16 vs 39 s
  real-arm match). The force gain is small: engaged median 8.3 vs 10.2 N nominal, none on the real match (6.6 vs 6.4 N).
  Plain's peak is the push to the bottom, so even a working C3 phase removes only ~2 N. Not adopted; `--entry c3` stays off.
- Follow-ups (20:15–21:45, `night/run_mf4.sh`, `run_gate.sh`, 4 repeats each):

  | arm | inserted | contact mean / median | engaged peak median / p90 | C3 phases deep |
  |---|---|---|---|---|
  | MF3 (above) | 35/40 | 40.5 / 35.3 s | 8.3 / 13.2 N | 25/42 (60 %) |
  | MF4: ff 3.6 / 3.4 | 36/40 | 39.8 / 32.9 s | 8.2 / 13.3 N | 24/39 (62 %) |
  | **MF3 + `--c3-std-max 0.003`** | **40/40** | **30.9 / 25.1 s** | **7.5 / 9.9 N** | **20/20 (100 %)** |
  | plain (above) | 30/30 | 31.5 / 25.0 s | 10.2 / 11.0 N | – |

  - MF4 = MF3: the ff is already above breakaway, so more does not help. **Keep MF3** (less ff for the real arm).
  - **The std gate fixes the handover**: C3 starts only on 20 of 40 runs (the rest center until the push), and every
    phase reaches the bottom. Success and time now **equal plain**; the engaged peak is 2.7 N lower (median) and
    1.1 N lower (p90).
  - **Caveat, not yet attributed:** inside the gated arm, the push peak is the same with and without a C3 phase
    (7.2 vs 7.4 N). The c3-arm push peak was also lower than plain on D1 before any C3 phase worked (8.1 vs 10.8 N).
    So part or all of the force gain may come from the c3-arm path (how it reaches the push), not from C3.
- Sweep + control (21:46–00:13, `night/run_sweep.sh`, 4 repeats; real-arm match 3):

  | arm | inserted | contact mean / median | engaged peak median / p90 | C3 phases deep |
  |---|---|---|---|---|
  | plain | 30/30 | 31.5 / 25.0 s | 10.2 / 11.0 N | – |
  | MF3, never hand over (`--c3-std-max 0`) | 40/40 | 36.3 / 28.4 s | 9.1 / 11.0 N | – |
  | MF3 + gate 2.5 mm | 40/40 | 35.8 / 30.6 s | 7.5 / 10.3 N | 18/19 |
  | **MF3 + gate 3 mm** | **40/40** | **30.9 / 25.1 s** | **7.5 / 9.9 N** | **20/20** |
  | MF3 + gate 3.5 mm | 39/40 | 33.8 / 29.7 s | 8.0 / 10.5 N | 17/18 |
  | real-arm match: plain | 30/30 | 20.7 / 16.0 s | 6.4 / 7.7 N | – |
  | real-arm match: C3 + gate 3 mm | 30/30 | 24.1 / 24.9 s | 5.8 / 7.7 N | 9/10 |

  - **Gate: 3 mm is the best of the three** on time (25 vs 30–31 s) at the same force, so it is not on a slope. The
    time differences between gates (~5 s median) are close to repeat noise (MF2 repeats differed by more).
  - **Force attribution (nominal), corrected 2026-10-28:** the never-hand-over control's 1.1 N lower median is noise,
    not a code-path effect. With `--c3-std-max 0` the C3 branch never fires and the run takes plain's exact code (the
    model is only built; centering and push are shared). The peaks are bimodal (~5–7 N or ~10–11 N, a locked-in ramp
    force per src-35 step 4c), so the medians jump: mean difference plain − never 0.58 N, bootstrap 95 % CI −0.33 to
    1.47, Mann-Whitney p = 0.19. C3 phase vs never: mean −0.88 N (CI 0.12–1.69, p = 0.045). Gated C3 vs plain: mean
    −1.46 N (CI 0.57–2.33, p = 0.001); peaks above 9.5 N in 22 % of runs vs 63 % for plain. Across all gated runs, the push after a C3 phase
    peaks at 6.9–7.5 N vs 7.4–9.3 N without one. **So C3 does reduce force, by ~1.5 N (~15 %), at plain's time and success.**
  - **Real-arm match: no gain.** C3 + gate is 30/30 but 9 s slower than plain (median 24.9 vs 16.0 s), and the peak
    is only 0.6 N lower (p90 equal). With the real arm's lower friction, plain's push is already gentle (6.4 N).
    For the real robot, plain stays the default. Gated C3 is safe (no failures) but brings no benefit there yet.

### 2026-10-27: vectorized step 4b: fidelity levers: joint friction reproduces the slip, but the batched breakaway matches; the batched arm stalls in the stiction band (`~/ci_mpc_runs/vec/step4b`)
- 40-episode replays (`fidelity_probe_replay.py --max-episodes 40`), one lever each, sequential (the GPU is shared:
  5 Isaac processes time-sliced made 8-env runs crawl; one process at a time, ~35–50 min each next to 3 C3 Isaac
  instances). Summary by `scripts/isaac/fidelity_slip.py` (tip of probes > 6.5 mm from the hole, not class-filtered:
  a slipped tip reads "engaged"); the f1 baseline on the same 40 episodes:

  | run | switch | tip k 1–10 / 10–20 / 20–30 / 30–40 mm | after in-hole | flat Fz | class agree | xy track |
  |---|---|---|---|---|---|---|
  | pipeline | – | −0.03 / −0.08 / −0.20 / −0.20 | −0.37 (n 7) | 4.93 N | – | – |
  | f1 | – | flat (−0.15 offset) | −0.14 | 2.80 | 0.449 | 0.72 mm |
  | grip | `FR3_GRIP=pipeline` (force drive 20 N / finger) | 0.00 / −0.01 / −0.05 / −0.08 | +0.04 | 2.65 | 0.449 | 0.70 |
  | iters | `FR3_PEG_ITERS=32` | flat | +0.01 | 2.87 | 0.444 | 0.73 |
  | iters32 | + `FR3_ITERS=32,1` (robot) | flat | +0.01 | 2.76 | 0.453 | 0.70 |
  | grip_iters | grip + iters32 | 0.00 / 0.02 / −0.01 / −0.04 | 0.00 | 2.62 | 0.458 | 0.70 |
  | nojf2 | `--joint-friction-scale 0` | **−0.03 / −0.08 / −0.13 / −0.22** | −0.11 | **3.57** | **0.507** | **0.20** |

- Bugs on the way: `--joint-friction-scale 0` left the controller's velocity friction compensation on: it pushes
  along q̇ with nothing to cancel it, the arm ran away (xy 280 mm, run `nojf`); the replay now scales
  `ctrl.coulomb` / `ctrl.beta` with it (also why the pre-move attempt "stopped"). `FR3_PEG_ITERS` alone changed
  nothing: the held peg is in the robot's island, which runs at the max count (robot 192); the pipeline robot runs
  the PhysX default 32 (`fr3_scene.usd` authors none). The replay npz now stores `tip_off`.
- **Batched breakaway** (`scripts/isaac/batched_breakaway.py`, as `peg_insert_demo.py --breakaway`: peg in hand, 10 mm
  above the opening, K 1500 / 1500 / 500, 1 N/s to 0.1 mm, one env per direction × scale, compensation scaled too,
  set-point re-anchored at the settled pose; `breakaway2.json`): scale 1: +x 2.09, −x 2.93, +y 2.03, −y 1.67, +z 2.18,
  −z 2.43 → symmetric **x 2.51, y 1.85, z 2.30 N** vs the pipeline 2.33 / 1.85 / ~2.2 (rep_a): the static friction
  matches. Scale 0.75 / 0.5 / 0.25 / 0: x 2.17 / 1.87 / 1.07 / 0.29, y 1.58 / 0.94 / 0.20 / 0.33, z 1.98 / 1.45 /
  0.26 / 0.28 N.
- **The difference:** approaching the start pose by a set-point jump, the batched arm stops 4.5 mm short (spring =
  stiction); the pipeline's breakaway runs start 0.004–0.17 mm from x0 (its MPC approach runs the integrator).
  Without friction the batched arm reaches its set-points (xy track 0.72 → 0.20 mm), presses harder and the peg
  creeps: that is why friction off "fixes" the slip. So the pipeline gets past stiction somewhere in its command
  path that the batched replay lacks; not measured yet (Where to resume 1).
- First attempt (`breakaway.json`) invalid: full compensation on reduced-friction plants ran away (100–1000 mm), and
  the 4.5 mm stall preload biased + vs −.

### 2026-10-27: C3 in Isaac: arm stiction ~2 N is not above the model; stiction feedforward deepens C3 but does not fix it (`~/ci_mpc_runs/c3_isaac/{breakaway,d1_meas,d1_meas_ff}`)
- **Breakaway at the probe pose** (`peg_insert_demo.py --breakaway=-x,+x,...`, peg in hand, 10 mm above the opening,
  K 1500/1500/500, ramp 1 N/s to 0.1 mm; `breakaway/rep_a`, 2 repeats each, within 0.01 N): −x 2.05, +x 2.60, −y 2.01,
  +y 1.70, −z 2.08 / 2.30 N → symmetric x 2.33, y 1.85, z ~2.2 N (matches the real-tool smoke test below). C33Config
  2 / 2 / 3.5 N is right laterally and **1.3 N too high in z**: "the model underestimates the translational stiction"
  (entry "C3 friction") is wrong; the rotational one (0.05 vs 0.55–1.2 Nm, entry below) is the open candidate.
- **What stalls C3** (d1_trace): commanded lateral spring force median 0.4–2.8 N, mostly ~1 N, below the ~2 N
  breakaway, while the model's chamfer contact predicts motion. MF 0,0 trace: spring + feedforward 1.95 N in +x
  (breakaway 2.6), z total −1.9 / −2.4 N alternating (≈ breakaway + 0.2 N contact), TCP 0.6 mm off the axis (> 0.51 mm
  clearance), tilt 5.3 mrad, contact force 0.2–0.6 N (not jammed), violation 0.40 / 0.53 (2-cycle); 3.84 → 3.89 mm
  in 150 steps.
- **D1 queues** (new `--c3-arm-friction`, `--c3-stiction-ff lateral,z` in `peg_insert_demo.py`; 1 repeat each):

  | arm | inserted | contact mean / med | C3 phases ≥ 21.9 mm | C3 depth med | C3 peak med / p90 |
  |---|---|---|---|---|---|
  | d1_trace (model 2/2/3.5, no ff) | 9/10 | 66.7 / 55.5 s | 1 / 12 | 2.8 mm | 3.84 / 7.08 N |
  | M: model 2.2/1.9/2.2 | 10/10 | 44.4 / 43.8 s | 0 / 11 | 6.3 mm | 4.88 / 12.64 N |
  | MF: M + ff 1.5 / 1.3 N | 10/10 | 44.5 / 47.5 s | 2 / 13 | 8.5 mm | 4.86 / 10.96 N |

  MF with estimate error ≤ 0.4 mm: 22.5 / 21.7 / 20.3 mm, but 0,0 (0.4 mm) stuck at 3.9 mm. The contact-time gain is
  within the one-repeat spread (d1/c3 52.6 s). Reading: compensation at 60–70 % of the stiction leaves the total push
  just under breakaway in the stickiest direction; C3 does not finish alone.
- **Repeats + next levers** (`d1_meas_ff_r2`, `d1_meas_ff2`, `d1_meas_ff2_r2`, `d1_meas_ff_rot`):

  | arm | repeats | C3 phases ≥ 21.9 mm | C3 depth med per repeat | inserted | contact med per repeat |
  |---|---|---|---|---|---|
  | MF (ff 1.5 / 1.3) | 2 | 5 / 26 (19 %) | 8.5 / 15.3 mm | 20/20 | 47.5 / 47.0 s |
  | **MF2 (ff 2.2 / 2.0)** | 2 | **8 / 20 (40 %)** | 16.7 / 12.1 mm | 19/20 | 39.7 / 43.2 s |
  | MFR (MF + rot. friction 1.53 / 0.57 Nm in the model) | 1 | 1 / 10 | 11.9 mm | 9/10 | 49.6 s |

  - Repeat noise is large (MF 8.5 vs 15.3 mm median depth on identical settings): one repeat does not separate arms.
  - MF2 > MF: compensation near the full stiction. MF2's one failure (−5,0): C3 drove the peg to 9.5 mm from a 3 mm
    estimate error, then the push timed out 11.2 mm short (bore jam; lateral ff in the bore is the suspect).
  - **MFR negative:** the rotational friction in the model (correct value, 30× the default) does not help; 0,0 still
    stops at 3.9 mm in every arm (unexplained; same depth since d1_trace). **Offline and Isaac disagree on this
    lever:** offline (c3_stall_diag, real-arm plant) the measured model incl. rx/ry 1.56 / 0.61 inserts 16/16 (entry
    "Offline C3 check with real-arm stiction"). The quasi-static plant misses whatever stops C3 in Isaac (also: offline
    measured model without ff 16/16 vs Isaac M 0/11 phases), so offline C3 results are not predictive for Isaac yet.
- **Real-arm match in Isaac:** `fr3_scene_realfric.usd` = `prepare_scene.py --params
  ci_mpc_sysid/config/fr3_joint_params_sim_realfric.yaml` (joints 1–4 static/Coulomb ×0.5, wrist unchanged) **plus**
  `ci_mpc_sim_gripper/config/isaac_pick_place_nofc.yaml` (`friction_compensation: none`, as `real_robot_controllers.yaml`).
  Without the config change the velocity compensation (tuned to the full friction) drives the arm away (4–110 mm drift
  between ramps). `--breakaway` (now also ±rx, ±ry: torque ramp 0.1 Nm/s, 1 mrad) symmetric / bias:
  x 1.49 / −0.91, y 1.08 / +0.42, z 1.40 / −0.65 N, rx ≥ 1.55 Nm, ry 0.57 Nm; real FR3 (entry below) x 1.43, y 0.80,
  z 1.25 N, rx 1.56, ry 0.61 Nm, bias ≈ −1.1 / −0.85 / −0.9 N. Matches except the y bias sign. Nominal scene rotation:
  ry 0.54 / 0.54, rx +: none to 2 Nm / −: 0.88 Nm (src-54's tool: 1.53 / 0.57 symmetric).
- **Overnight** (`~/ci_mpc_runs/c3_isaac/night/run_night.sh`, 18 D1 queue runs, 3 workers, domains 170–190): MF2 r3–r4,
  MF3 (ff 2.9 / 2.7, one step above MF2) ×4, MF2 + `--c3-ff-lat-depth 5` ×3 (bore jam), plain probe ×3 (reference on
  this machine), real-arm match: plain ×3 and `--c3-arm-friction 1.43,0.80,1.25,1.56,0.61 --c3-stiction-ff 1.4,1.25` ×3.
  Throughput: every run at RTF 0.26 with 2–3 instances + src-35's batched replay vs 0.70–0.83 alone (the machine is
  saturated; ~13 min machine time per D1 queue run).
- Fixed on the way: `segment()` waits for the planner's path/goal subscriptions (a path published before discovery
  is lost and the arm stays home: seen with two Isaac instances starting together). `queue_c3_isaac.sh`:
  `DOMAIN_BASE` env for parallel queues.

### 2026-10-27: real-robot breakaway tool for the C3 stiction / feedforward parameters (robot not connected yet)
- `scripts/real/c3_breakaway_real.py`: standalone ROS node (no sim clock, no MPC node) for the real FR3 via
  `franka_hardware` + `cartesian_impedance_controller`: set-point fixed, integral off, contact K, feedforward ramp per
  direction until 0.1 mm / 1 mrad motion; repeats; stiction = (f+ + f−)/2, bias = (f+ − f−)/2; prints
  `--c3-arm-friction` / `--c3-stiction-ff` (offline ratios 2/3 lateral, 3/5 down). Safety: force / torque cap,
  abort outside a 5 mm ball or above 0.03 m/s, `--dry-run` read only, typed confirmation; killing it is safe
  (controller mpc_timeout holds the pose). Procedure: REAL_ROBOT.md 5b.
- Robot not reachable from omar-OMEN today (enp3s0 is on the shared lab LAN 10.0.0.0/24; 172.16.0.2 and the
  launch default 192.168.1.200 have no route); stock kernel, no RT. The user will say when the robot is connected.
- Smoke test on Isaac's ros2_control pipeline (home pose, no peg, velocity friction compensation 1.0,
  `~/ci_mpc_runs/real_prep/sim_smoke`, `sim_rot`): x 2.26 N (bias +0.22), y 2.65 (+0.09), z 2.15 (+0.06);
  **rx 1.21 Nm, ry 0.55 Nm** (2 repeats within 0.03 Nm). The C3 model's rotational arm friction is 0.05 Nm:
  10–25× below Isaac at this pose. Check at the probe pose before reading much into it.
- `--goto x,y,z` (user: no fixture at the robot, free space only, hand mounted): straight-line set-point move at
  15 mm/s, orientation kept, then measure where it settled. Isaac (`~/ci_mpc_runs/real_prep/sim_goto`, home →
  0.5, 0.1, 0.28, reached 0.8 mm off; 2 repeats): x 2.39 N, y 1.94, z 2.46 (down 2.65), rx 1.53 Nm, ry 0.57 Nm.
  Per-direction values move with the settled state (+x 1.53 / 2.23, −x 3.14 / 2.68) but the pair sums do not
  (4.67 / 4.90): use the symmetric stiction, not single directions. Abort path checked (`--goto-abort-mm 1` →
  exit 2, feedforward 0, controller holds).
- **Frame bug caught before the robot:** the real controller (`model_source: franka`) tracks
  `franka::Frame::kEndEffector` = the Desk profile TCP. The robot's profile (`desk_ee_hand_camera_mount_v0.1`, copied
  to `scripts/real/`: 0.88 kg, COM (−12.5, 4.4, 33.8) mm, TCP z 111.9 mm, yaw −45°) puts it 8.5 mm beyond the URDF
  `fr3_hand_tcp` (103.4 mm), so the script's set-points would have been 8.5 mm off (Isaac never shows it: there
  the controller uses the same URDF). Fix: `--ee-profile` (EE = fr3_link8 · profile TCP), `--goto` in fr3_hand_tcp
  coordinates (same posture as Isaac), start-up guard (abort if the arm moves > 2 mm when the hold starts).
  Isaac: matched frames → normal run (`sim_frameA`); profile vs Isaac's URDF controller → abort at 4.2 mm, before
  any ramp (`sim_frameB`). Side note: the mount makes the payload 0.88 kg vs 0.71 kg (hand + fingers) in our URDF;
  irrelevant on the robot (Franka's model uses the profile), relevant for the Isaac / Pinocchio model later.
- **Robot connected (15:00):** FR3 at 192.168.1.200 (PC 192.168.1.145, enp3s0), ping 0.12 ms, 0 % loss over 200.
  User added to the `realtime` group (rtprio 99). Kernel is not RT: libfranka examples refuse (kEnforce);
  franka_hardware falls back to kIgnore itself. Read-only `readOnce` (scratch tool, kIgnore): server version 10,
  Idle, no errors; Desk profile active (F_T_EE z 0.1119, yaw −45°, m_ee 0.88). **Pinocchio + profile vs Franka
  O_T_EE: 0.001 mm, 1e-5 rad** (REAL_ROBOT.md step 3 passes). `scripts/real/c3_breakaway_session.sh` (bringup →
  read-only check → [asks] activate → hold or measure; cleanup on exit) tested on the robot up to the activation
  prompt (no motion): /joint_states 200 Hz, clean shutdown. franka.launch.py needs `robot_type:=fr3`.
  Controller commit e56a1c5 (real_robot_controllers.yaml) is local only: the push was blocked by a permission check;
  backup in patches/ (base f8d5fe2, no local `main` on this machine).
- **First real measurement (probe pose, cold, `~/ci_mpc_runs/real/breakaway/probe_cold`, friction compensation none,
  K 1500/1500/500/260/260/90, 3 repeats):** x 1.44 N (+1.68 / −1.19), y 0.79 (+0.94 / −0.65), z 1.11 (down 1.02),
  rx 1.52 Nm, ry 0.61 Nm. Translational ~half of Isaac's (2.4 / 1.9 / 2.5 N), rotational about the same.
  The arm settled 0.5–0.8 mm off x0 between ramps (≈ 1 N of spring preload on the next ramp).
- **Home run aborted** (`home_cold`, after the goto, before the first ramp result): user: **fast buzz at the wrist after
  reaching home** (high-frequency wrist instability, as the Isaac wrist chatter without armature); no
  Franka reflex in launch.log, so the script's 5 mm / 0.03 m/s stop fired (message only on the terminal). Changes:
  rotational K 260/260/90 → 130/130/45 (controller default, held fine near home at activation), watchdog on TCP
  speed in every phase (was ramps only), raw 200 Hz log (`raw.npz`, also on abort), abort reason in the JSON,
  session tees the output; each ramp now starts from the settled pose (spring force 0). Isaac with the changes
  (`real_prep/sim_v3`): +x 2.45 / −x 2.48 N, +rx 1.67 / −rx 1.67 Nm: the single-direction "bias" in Isaac was the
  spring preload, now gone.
- **Second real runs (`breakaway/home_1544`, `probe_1539`, rot K 130/130/45, ramps from the settled pose):** no buzz,
  no aborts. But zeroing the spring was wrong for the real arm: the model / gravity bias (~1 N) then drifts the arm
  by itself and one side of a pair reads ~0 N (home −z 0.027, +x 0.045, +ry 0.012 N(m); probe −y 0.05 N). In Isaac
  (no model bias) zeroing removed a spurious bias; on the robot the spring at x0 is what holds the bias inside the
  friction cone. Pair average = stiction only if both sides are > 0 (f± = s ∓ b); a clipped pair gives s ≤ f_big/2.
  Spring zeroing is now opt-in (`--zero-spring`), default back to the set-point at x0.
  Valid probe-pose estimates agree across both methods: x 1.44 / 1.42, z 1.11 / 1.38, rx 1.52 / 1.60, ry 0.61 / 0.61,
  y 0.79 (first run; second clipped, ≤ 0.90). Model bias at the probe pose (second run): ≈ −1.1 N x, ≤ −0.85 N y,
  −0.9 N z (the arm drifts toward −x, −y, down when the spring is zeroed). Home: y 1.68, rx 0.97 N(m) valid; x, z, ry
  clipped (≤ 1.66 N, ≤ 1.8 N, ≤ 0.53 Nm).
- **Real-arm C3 values (probe pose, cold, friction compensation none): arm_friction ≈ 1.43, 0.80, 1.25, 1.56,
  0.61** (x, y, z [N], rx, ry [Nm]) vs C33Config 2.0, 2.0, 3.5, 0.05, 0.05: translational below the guess, rotational
  30× above. Feedforward by the offline ratios: ≈ 0.75 lateral, 0.75 down. Offline check running:
  `~/ci_mpc_runs/c3_stall/real_probe` (set16s offsets, plant = real values; model default / matched / matched + ff
  0.5, 0.75, 1.0).
- **Offline check with the real-arm values** (`c3_stall_diag.py`, set16s offsets / estimate errors / grasp offsets,
  plant arm friction = the real values; new `--plant-bias fx,fy,fz` = unmodelled constant force, real ≈ −1.1, −0.85,
  −0.9 N; `~/ci_mpc_runs/c3_stall/real_probe`):

  | plant | C3 model / compensation | inserted | steps med | peak \|F\| med / p90 / max |
  |---|---|---|---|---|
  | real friction | C33Config default (2, 2, 3.5, 0.05, 0.05) | 10/16 (fail 13.9–22.1 mm) | 52.5 | 2.67 / 3.03 / 3.50 N |
  | real friction | measured, no ff | **16/16** | 49 | **1.88 / 2.72 / 3.32 N** |
  | real friction | measured + ff 0.5 / 0.75 / 1.0 | 16/16 each | 46.5–47 | 1.99–2.32 / 2.61–2.94 / 3.25–3.64 N |
  | real friction | measured + ff 1.1/1.0, 1.4/1.25 | 16/16 each | 46.5–47 | 2.38–2.67 / 3.38–3.99 / 4.84–5.11 N |
  | real friction + bias | default | 13/16 (fail 20–22.6 mm) | 66 | 3.86 / 4.77 / 5.05 N |
  | real friction + bias | measured, no ff | 16/16 | 45.5 | 3.03 / 4.34 / 5.45 N |
  | real friction + bias | measured + ff 0.75/0.75 | 15/16 (one stuck at 0.4 mm) | 45 | 3.10 / 3.57 / 6.51 N |
  | real friction + bias | measured + ff 1.4/1.25 | **16/16** | 44 | 3.60 / 4.19 / **4.32 N** |

  - The lever is the friction model: measured values instead of the guesses +6/16 (bias-free) and +3/16 (with bias).
    The default fails in the bore with no contact (13.9–22.6 mm, contacts 0/0/0): the model's z stiction 3.5 N /
    rotational 0.05 Nm is wrong in both directions.
  - Feedforward is not needed on the real arm's (lower) friction without bias; above ~1 N it only raises the p90 / max
    force. With the bias, near-full compensation (1.4/1.25) is the most robust (lowest max force), consistent with
    src-f1's Isaac D1 (ff 2.2/2.0 5/12 vs ff 1.5/1.3 2–3/13). One-sample differences (15 vs 16 of 16) are noise.
  - **Recommendation for the real arm:** `--c3-arm-friction 1.43,0.80,1.25,1.56,0.61 --c3-stiction-ff 1.4,1.25`; fallback
    without ff. The bias was measured only at the probe pose and the plant is the quasi-static model.
- **Joint identification session prepared** (user: are two Cartesian poses enough / what does SotA do → per-joint
  identification, then predict the Cartesian breakaway via J^T and compare with the breakaway runs):
  `scripts/real/joint_id_session.sh test|home|probe|side|all` (bringup → move_to_start to the joint configuration →
  JointIdController → fit_joint_id.py; probe = IK of fr3_hand_tcp 0.5, 0.1, 0.28; side = 0.6, −0.4, 0, −2.4, 0, 2.0, π/4;
  limit margins ≥ 0.68 rad), `ci_mpc_sysid/config/real_sysid.yaml` (conservative vs Isaac: ±0.2 rad, ≤ 0.4 rad/s,
  accel 1, sines ≤ 0.5 rad/s, Franka's example gains), `run_joint_id.py --param-file` (spawner with the type;
  unloads at the end). Isaac test (`NO_LAUNCH=1 JOINTS=7 ... probe`): pose reached within 0.014 rad; joint 7 fit vs
  scene truth: static 0.550 / 0.534, Coulomb 0.531 / 0.534, viscous 0.459 / 0.450, armature 0.208 / 0.206.
  Not run on the robot yet. Note: the real hand + camera mount is 0.88 kg vs 0.71 kg in the URDF (RNEA residual).
- **Warm probe repeat broke** (`breakaway/probe_1552`): robot reflex `communication_constraints_violation` at the
  first +z ramp (rep 0); the arm stopped but /joint_states kept coming, so the script ramped on and logged "none up to
  8 N" for the other 26 ramps. Valid before the stop: x 1.44 N (+1.93 / −0.96), y 0.82 N (+1.01 / −0.64), same as
  cold. Cause: the user's terminal had no realtime priority (controller_manager "Could not enable FIFO RT
  scheduling", realtime group needs a new login) on top of the non-RT kernel. Fixes: both scripts abort when
  /franka_robot_state_broadcaster/robot_state leaves Move mode; both sessions send
  /action_server/error_recovery at the start and print reflexes from launch.log at the end; louder ulimit -r warning.
- **Warm probe, second try** (`breakaway/probe_1610`, controller_manager now SCHED_FIFO 98): reflex again after ~36 s
  (+z of rep 0), the robot_mode check did not fire (the state apparently stays at its last value). Valid before:
  x 1.45 N, y 0.71 N, +z 1.35 N (same as cold). Machine load at the time: other sessions' Isaac + MPC nodes (load 15,
  GPU 97 % / 10 GB): likely latency source on the non-RT kernel. Added: abort when the measured joint torques are
  bit-identical or /joint_states is silent for 0.3 s (both robot scripts; real robot only).
- Earlier Isaac run at the probe pose (`~/ci_mpc_runs/c3_isaac/breakaway/fric`, peg in hand): +x 3.10, −x 1.56,
  ±y 1.75 / 1.83, −z 2.04 N (x stiction 2.33, bias 0.77). `nofric` is invalid: the lift hit the planner's
  singularity stop (TCP 154 mm off), so the arm was not at the pose and drifted up to 570 mm.

### 2026-10-27: moved to the second workstation (omar-OMEN), all checks pass
- Machine: Ubuntu 22.04.5, RTX 4090 24 GB (driver 595.91.07), 62 GB RAM, 32 threads. Data from the T7 transfer
  (checksums OK); `cartesian_impedance_control` cloned from the bundle (branch `isaac-sim-pinocchio`, 7 commits on
  f8d5fe2), `messages_fr3` 9d5f4ab; Isaac Sim 6.2.0.0 + IsaacLab 46d6cc3d7, extras already at the old versions.
- Checks: `pinocchio_model_check` all OK (home TCP err 2.0e-5); `ci_mpc_planner` tests 13 passed + 1 xfail;
  impedance test hold 0.00 mm, reach 0.11 mm / 0.0083 rad, < 1 cm in 1.54 s (same as the W2 reference; the
  2.2 mm in MIGRATION.md predated W2, fixed there); `demo_peg.sh --offset 0,0 --headless`: success, depth err
  0.02 mm, xy 0.44 mm, insert 2.16 s, peak 4.65 N, RTF 0.70–0.83.
- Bug on the way: numpy 2.2.6 in `/usr/local` (ZED SDK) breaks apt-built ROS Python (scipy 1.8 `_ARRAY_API not
  found` via osqp, `pinocchio` segfault). Fix without touching the ZED stack: user scipy 1.15.3 + a numpy 1.26.4
  shim in `~/.local/ros_numpy1`, used by the `ros_franka` alias and by `run_impedance_test.sh` (MIGRATION.md B.3a).

### 2026-10-27: vectorized step 4: fidelity vs the ros2_control pipeline FAILS (grasp slip, press force) (`~/ci_mpc_runs/vec/step4`)
- `scripts/isaac/fidelity_probe_replay.py`: the 120 logged sweep episodes (sweeps + sweeps2, 4800 probes), one env
  per episode with its params.json (hole error, contact friction, tilt, grasp offset, sensor model), the demo's
  calibration touch, then the logged TCP positions with the logged hold depths / settle times
  (`BatchedProbe.hold_depth` / `settle_steps` now per env; `CiCtrlFactoryEnv.ep_override` fixes the episode
  parameters). Hole yaw / hand yaw noise 0 (pipeline geometry). ~25 min wall for N 120.
- Result (`f1.npz`):

  | metric | pipeline (logged) | batched |
  |---|---|---|
  | class agreement (flat / engaged / in hole) | – | **46 %** (58 % on probes 1–9) |
  | flat Fz (tared) | 4.98 N | 2.79 N |
  | flat lateral \|F\| median, probes > 6.5 mm from the hole | 0.92 N | 0.39 N |
  | "engaged" on probes 9–20 mm from the hole (flat face) | 43 % | 8 % |
  | sunk at r 0–1 / 1–2 / 2–3 mm (probes 1–9) | 0.99 / 0.81 / 0.17 | 0.92 / 0.64 / 0.23 |
  | in hole at r 0–1 mm (probes 1–9) | 0.52 | 0.24 |
  | flat tip difference (both flat) | – | +0.04 ± 0.29 mm |
  | grasp-height calibration | +0.49 mm | −0.05 mm (corr 0.96, constant offset) |
  | engaged lateral direction cos (median) | – | 0.35 |
  | TCP xy reached vs logged (median) | – | 0.74 mm |

- Sim geometry is right: in the batched sim engagement falls off cleanly with distance to the true hole (85 % < 2 mm,
  7 % > 5.5 mm); the hole-offset sign alternatives do not fit.
- **Mechanism 1, in-hand slip in the pipeline:** logged flat tips far from the hole drift with the probe index
  (median −0.03 / −0.16 / −0.20 / −0.28 mm for k 1–10 / 10–20 / 20–30 / 30–40; share below −0.3 mm 1 % → 47 %);
  a flat probe right after an in-hole probe reads −1.15 mm (n 15): the peg is pushed up into the fingers. Batched:
  0.00 mm in every block (stiff PD gripper). Half the "engaged" disagreements are slip-shifted flat probes.
- **Mechanism 2, press force:** flat Fz regressed on hold / settle: pipeline 3.17 + 0.75 N/mm·hold + 2.5 N/s·settle,
  batched 1.93 + 0.56·hold + 0.32·settle. The impedance law predicts 3 N feedforward + 500 N/m · hold ≈ 3.6 N;
  the pipeline sits 1.4 N above, batched 0.85 N below. Not the integrator (the demo sends integral_enabled false;
  the observer trace shows a flat −6.2 N plateau within ~0.2 s, no ramp), not the observer (both validated on known
  forces), **not the PhysX backend** (batched on CPU, 8 episodes: flat Fz 2.74 vs 4.86 N logged). Open; joint
  stiction holding preload or the gripper are the candidates. The larger pipeline lateral readings are likely the
  same effect.
- Verdict: batched probe data is not a substitute for pipeline data yet; the learned likelihood (trained on pipeline
  data) would see cleaner tips and ~half the force. Step 5 waits for the two fixes (Where to resume).

### 2026-10-27: C3 friction: the Isaac failure is underestimated stiction; true stiction + compensation fixes it offline
- **Handover estimate error** (14 handovers of the ungated D1 run, from the probe lines): errors 1.3–3.2 mm → all
  stuck at the entry (≤ 1.1 mm); 0.16–1.1 mm → 3 of 4 deep (≥ 21.9 mm); belief std at the sink 2.5–5.7 mm in 12/14.
- **Gated queue** (`--c3-std-max 0.0005`, `~/ci_mpc_runs/c3_isaac/d1_gate`): 0 handovers in the first 2 runs (the gate
  never opens), stopped by process group; a third run (3,0) was killed mid-run (its Traceback is the kill).
- **Trace queue** (`~/ci_mpc_runs/c3_isaac/d1_trace`, ungated, `--entry c3` now logs the estimate error and
  `c3_trace.json`): 0,0 handover with only 0.25 mm error still stopped at 3.95 mm; 3,0 (1.00 mm) → 12.9 mm; −3,0
  (1.11 / 0.80 / 0.46 mm) → 0.7 / 1.7 / 22.7 mm; 5,0 (4.85 / 3.96 / 1.42 mm) → 0.0 / 0.7 / 12.0 mm; 2,0, −5,0, 0,4, 3,3
  had no handover; −4,2 (0.84 / 1.10 mm) → 1.7 / 7.0 mm, inserted; **−3,−2 (3.98 / 4.24 mm) → 0.8 / 7.2 mm, FAILED
  8.8 mm short** (the first C3-arm failure in Isaac). 9/10 inserted, the push-to-bottom heuristic finishing the rest.
- **Replay** (`scripts/c3_isaac_replay.py`) of the 0,0 handover: from the exact Isaac start state, offline C3 inserts
  (24.4 mm / 57 steps / 3.4 N; with the true grasp offset (0.04, −0.32) mm in the plant: 24.0 mm / 77 steps). In Isaac
  the TCP sat 0.64 mm from the hole axis (> 0.51 mm clearance: the peg is off-centre in the fingers + 4.5 mrad tilt),
  measured z and xy motion 0.000 mm per step for 150 steps, while the model predicts ~0.16 mm lateral motion per step;
  C3 commanded only 1–3.8 mm z deflection (< 7 mm needed) and alternated rollout (~700 ms, violation 1.4) / shifted
  (~40 ms, 0.9) solves with the lateral force toggling 0 ↔ 2 N: a limit cycle on a plant stickier than the model.
- **Offline levers** (`c3_stall_diag.py`, 16 offsets, estimate error 0.3 mm, goal 11 mm below; `~/ci_mpc_runs/c3_stall/set16g`, `set16s`):

  | plant / C3 change | inserted | steps med | peak med / p90 |
  |---|---|---|---|
  | nominal plant | 16/16 | 64 | 2.08 / 2.40 N |
  | + grasp offset 0.3 mm (plant only) | 16/16 | 88 | 2.70 / 3.95 N |
  | + grasp offset + contact re-estimate (`--reest 0.3`, 0.5 N noise) | 16/16 | 62 | 2.62 / 6.16 N |
  | sticky plant (3, 3, 5 N) + grasp offset, model 2 / 3.5 N | **0/16** (0–6 mm) | – | 1.14 / 17.17 N |
  | + friction compensation 1.5 / 3 N (model friction reduced by it) | 11/16 | 111 | 1.04 / 5.92 N |
  | + compensation 1.0 / 3, 2.0 / 3, 1.5 / 4.5 N | 10 / 11 / 10 of 16 | 115 / 99 / 53 | |
  | + compensation 2.0 / 3 + re-estimate | 12/16 | 115 | 1.26 / 3.83 N (max 18.9) |
  | + compensation 2.0 / 3, lateral only above 1 mm depth | 7/16 (9/16 with re-estimate) | | negative: fails at the chamfer–bore transition |
  | model knows the true stiction, no compensation | 9/16 | 80 | 2.23 / 6.52 N |
  | **true stiction in the model + compensation 2.0 / 3** | **16/16** | **58** | **2.18 / 3.46 N** |

  - The contact re-estimate (hole = TCP + (R + c − d − (a − pc)) along the lateral force on the chamfer, (R − a) in
    the bore; it absorbs the grasp offset) needs contact: with a 1.1 mm estimate error and no lateral force it never
    triggers (C3 frozen at 0.5 mm). Marginal on its own (+1 of 16).
  - The fix is the pair: a correctly identified stiction **and** compensating it in the controller. The 2 / 3.5 N in
    `C33Config` / `gpu_mpc_server.py` are guesses; Isaac's effective value is not measured yet (Where to resume).

### 2026-10-27: 3D C3 handover in Isaac (D1): 10/10 but slower and no force gain, negative
- `peg_insert_demo.py --entry c3` (879d625): on a tip sink, 3D C3+ on the belief estimate, goal 11 mm below the bottom
  (`--c3-goal-below`), up to `--c3-steps` 150, one belief update per phase. `res.json` now has `phases` (name, start,
  end, peak |F| of the observer estimate) and `peak_force_engaged_N` for every strategy. Planner install rebuilt with
  `--symlink-install` (the stale 10-23 copy is gone; tests 13 passed + 1 xfail).
- `scripts/queue_c3_isaac.sh`, D1 × 1 repeat, interleaved per offset, one Isaac instance (`~/ci_mpc_runs/c3_isaac/d1`):

  | arm | inserted | contact mean / median | probes | engaged-phase peak median / p90 | push-phase peak median |
  |---|---|---|---|---|---|
  | plain probe + v3 (recommended) | 10/10 | **30.3 / 24.8 s** | 4.8 | centering 6.07 / 7.11 N | 10.81 N |
  | + `--entry c3` | 10/10 | 52.6 / 52.9 s | 4.1 | C3 phases 6.04 / **12.41 N** | 8.08 N |

  - 14 C3 phases (median 18.6 s, max 33.8 s): only 2 reached 24 mm; 7 stopped at 0.1–3.8 mm, 5 at 13–22 mm, and the
    push-to-bottom heuristic finished. Violation 0.3–1.2 (offline 0.1–0.3), 100–600 ms per decision (offline ~80).
  - Smoke test before (3,−2): the first handover came with the estimate 1.7 mm off and lost contact for ~24 s;
    the second (0.4 mm off) inserted.
- **Reading:** the offline gain (16/16 at 1.2–1.4 N) does not transfer. Likely causes, not yet separated: the hole
  estimate at the sink is ~1 mm off (offline 0.6 mm already broke it), and model mismatch (arm stiction / grasp /
  force estimate vs the quasi-static model; the high violation says the QP and the projection disagree on Isaac
  states). The peak forces are dominated by the push to the bottom in both arms (~8–11 N) and centering phases are
  ~6 N, so even a working C3 phase would have to beat ~6 N, not the offline heuristic's numbers.
- Not adopted; `--entry c3` stays off by default. Possible next: gate the handover on belief std < 0.5 mm
  (`--c3-std-max`), log the estimate error at handover, replay Isaac states offline to separate the two causes.

### 2026-10-27: 3D C3 stall at 18–21 mm solved offline: stiction trap + cost, fixed by a goal below the bottom
- Tool: `scripts/c3_stall_diag.py` (setup of `peg_c3_3d_offline.py` + per-step trace: depth, tilt, active contacts by
  type, arm friction, violation; policies c3 / follow / press; `--set` C33Config overrides, `--goal-below`). Set: 16
  offsets, r 0.8 / 1.13 / 1.47 / 1.8 mm × 4 directions (rotated 22.5° per radius), `~/ci_mpc_runs/c3_stall/set16`.
  Success = tip 24 mm deep, 150 steps. Planner imported from the source tree (the install is stale).
- **Not jamming:** at the stall tilt is ~1 mrad, contact force ~0, the arm is held by its own stiction.
  1. Stiction trap: arm z stiction 3.5 N at K_z 500 needs a 7 mm command deflection to move; horizon 4 × du_max
     0.5 mm reaches only 2 mm more, so once the deflection drops below 7 mm C3 never predicts motion again and
     relaxes the command (absorbing; also why zero warm start fails).
  2. Cost: r_force penalizes the whole deflection (contact + arm friction). Near the goal the position gain no
     longer pays for the 7 mm, so C3 stops ~1–6 mm short even when it could move.
  - The offline heuristic also stalls (2/16, 15.6–17 mm): its 3 N press while following is below the 3.5 N stiction.
    Oracle press on the true axis (5 N) stalls on the chamfer at 0.5–1.2 mm (lateral stiction 2 N vs 2.25 N spring).

  | variant (one lever vs base) | inserted | steps med | peak force med / p90 | entry (< 5 mm) / bore p90 |
  |---|---|---|---|---|
  | base (rollout every 4, du_max z 0.5) | 0/16 (17.9–18.5 mm) | – | 2.26 / 3.17 N | 3.06 / 2.60 N |
  | du_max z 2 mm | 3/16 | 50 | 2.97 / 3.89 | |
  | horizon 16 (3 offsets) | 0/3 (20.4, 23.7 mm, 1 at entry) | | | |
  | r_force z ×0.1 + du2 (3 offsets) | 0/3 | | | |
  | goal 5 mm below the bottom | 9/16 | 69 | 1.86 / 3.28 | |
  | **goal 8 mm below** | **16/16** | 61 | **1.37 / 1.93** | 1.93 / 1.63 |
  | **goal 11 mm below** | **16/16** | 60 | **1.18 / 1.96** | 1.79 / 1.80 |
  | goal 15 mm below | 16/16 | 61 | 1.60 / 2.05 | 2.03 / 2.00 |
  | du2 + goal 8 below | 16/16 | 40 | 5.11 / 5.31 | 3.12 / 5.31 |
  | du_max z 1 mm + goal 8 below | 16/16 | 42 | 2.41 / 4.28 | 2.36 / 4.28 |
  | follow heuristic | 2/16 | 124 | 3.82 / 6.59 | 6.59 / 2.25 |

  - The goal below the bottom is the lever (the bottom stops the peg, so it only keeps the press on). Force is
    non-monotone in it, best at 8–11 mm. A larger z step is faster (40 vs 60 steps) but loads a deeper spring that
    hits the bore wall at 7–9 mm (bore p90 5.3 N): not adopted. Solve ~80 ms (Python).
- **Hole-estimate error** (`set16e`, goal 11 below; direction varied per offset): 0.3 mm 16/16 at 2.08 / 2.40 N;
  0.6 mm 14/16 at 4.15 / 5.65 N (max 14 N, both misses at the entry). Bore clearance is 0.51 mm, so with a larger
  error C3 drives toward a wrong axis into the wall. In Isaac C3 needs a belief narrower than ~0.5 mm at handover;
  the heuristic does not depend on the estimate.
- Not changed: C33Config defaults (the goal is the caller's: `refine_mpc.py`, `sampled_teacher.py`, Isaac). Isaac
  `--strategy c3` still runs the planar `c3.py`; a 3D C3 handover needs wiring in `peg_insert_demo.py` (gear/vec
  session's active file) and the colcon rebuild. Planar c3 3 mm failure (arm friction 1.5 N, du_max 0.5) may be the
  same trap: not checked yet.

### 2026-10-27: README rewritten with the stricter create-readme skill
- The skill (`.claude/skills/create-readme`) now requires every number with its metric, set, n and baseline, every
  internal name (D1, R2, v3, GPU entry, ...) defined, a mechanism for each component and each dropped idea, and no
  filler words. The nightly prompt follows it.
- README: status table (result vs baseline per component), "How it works" per component, benchmark/term definitions,
  a recommended peg command. Run IDs stay in this log. Fixed on the way: the model path is
  `ci_mpc_planner/models/...` (the old README said `models/...`).

### 2026-10-27: vectorized step 3: batched probe strategy, first 1024-episode benchmark (`~/ci_mpc_runs/vec/step3`)
- `scripts/isaac/batched_probe.py`: the probe strategy of `peg_insert_demo.py` as per-env state machines (touch:
  hover / move / settle / tare / press / hold / measure; calibration touch; learned v3 belief batched in torch;
  next probe; centering; push; jam recovery), planning step 0.1 s = one env step, recommended settings (v3,
  track-height 5, centering bound 8 mm, stuck dither 0.8 mm, 25 probes, 150 s). `run_batched_probe.py` scores with
  the demo's rule (peg bottom within 1 mm of the hole bottom, xy within 1.5 mm, hole frame) on randomized episodes.
- Seed 1, 1024 episodes (step-2 randomization), one process; jam recovery 3 / lift 3 mm / shift 0.6 mm vs off,
  same episodes (search identical: probes per env equal in all 1024):

  | arm | inserted | contact mean / median (successes) | probes | search failed | wedged |
  |---|---|---|---|---|---|
  | plain probe + v3 | 960 (93.8 %) | 28.6 / 17.1 s | 6.4 | 43 | 21 |
  | + jam recovery 3 | **974 (95.1 %)** | 29.4 / 17.6 s | 6.4 | 43 | 7 |
  | ros2_control held-out R (30 runs) | 30/30 | 23.9 / 17.5 s | 3.8 | | |

  Jam recovery: fixes 16, breaks 2 (McNemar exact p = 0.0013), same contact time on the common successes (28.6 s).
  The ros2_control D1 check (10/10, 0 false triggers) could not separate it; 1024 paired episodes can.
- Failure modes (base): search failures grow with the estimate error (97.5 % at < 1 mm, 89.3 % at 4-5 mm; belief
  flat, std 4.6 mm, after 25 probes); wedges (peg ~3 mm in at 0.5 mm off-axis while the TCP slid ~19 mm down the
  peg, the H1 friction-1.0 mechanism) grow with friction (97.3 % at mu < 0.67, 89.2 % > 0.83). Tilt and grasp offset:
  no effect.
- Throughput: 1024 episodes x 160 s in 29-33 min wall (82-93 sim s / wall s, with a ros2_control Isaac instance of the
  C3 session on the same GPU). The ros2_control pipeline needs ~4 h for 30 episodes.
- Caveat: step 4 (fidelity vs ros2_control) not done; until then these are statements about the batched sim. The
  batched rate (93.8 %) is below the ros2_control R result (30/30) on a harder distribution (|e| U(0, 5 mm) incl.
  tilt / friction / grasp / sensor randomization vs R's fixed offsets); a matched comparison is step 4.

### 2026-10-27: vectorized step 2: per-env episode randomization (`~/ci_mpc_runs/vec/step2`)
- `factory_fr3.TASK_CI` (cfg `FactoryFR3CiCfg`, `RAND`): per env and episode, the ranges of `collect_probes.sh`:
  hole estimate error |e| U(0, 5 mm), contact friction (peg, hole) U(0.5, 1.0), hole tilt U(0, 1.5 deg) about its x
  in 1/3 of the episodes, grasp offset dx / dz U(-1, 1 mm), torque-sensor noise U(0.02, 0.12) Nm, per-joint offsets
  U(-0.3, 0.3) Nm, observer gain U(20, 40); joint friction scale U(lo, hi) (off by default). Our grasp (TCP 10 mm
  below the peg top + offset) replaces Factory's in-hand noise; `ci_hole_top()` / `ci_hole_estimate()` give the true
  opening and what the strategy is told.
- `scripts/isaac/test_ci_rand.py` (64 envs) reads every parameter back from the sim: friction, tilt (20/64 tilted,
  0.0004 deg), joint friction (scale 0.7-1.3 in the test), sensor model, hole error all exact; grasp offset as the
  peg's pose in the TCP frame: depth 0.0003 mm, across 0.11 mm (corr 1.0 / 0.997), new values on every reset; a 2 s
  press (K_z 500) stays stable (no NaN).
- Bug found: Factory starts the hand 47 +- 10 mm above the opening, sized for its grasp (peg 32 mm below the
  fingertip frame); with ours (40 mm) a low start put the peg into the block at the grasp (2/64 dropped it, others
  slipped up to 2.4 mm). Now 55 mm, no start noise (Factory's +-2 cm xy also pushed pegs off the block's side).

### 2026-10-27: vectorized step 1: our controller + observer batched in torch, validated (`~/ci_mpc_runs/vec/step1`)
- `scripts/isaac/ci_ctrl_torch.py` (BatchedImpedance): line-by-line port of `CartesianImpedanceController::update`
  with `isaac_sim_controllers.yaml` (critically damped D from Λ, conditional integral, 18 N / 9 Nm / 2 Nm clamps,
  velocity friction compensation, 1 Nm/ms rate limit, momentum observer K_O 30 with the sensor bias / noise model).
  `factory_fr3.py` env `TASK_CI` runs it every physics step (240 Hz, like ros2_control); Factory's controller only
  does the reset. FR3 joints now get static / Coulomb / viscous friction (was static only).
- Checks (`scripts/isaac/test_ci_ctrl.py`, 16 envs):

  | check | batched | ros2_control |
  |---|---|---|
  | M / C q̇ / J / TCP vs Pinocchio | 0.17 % / 0.03 of 4.8 Nm / 4e-7 / 0.0004 mm | (Pinocchio) |
  | circle r 5 cm pose+twist RMS | **1.25 mm** | 1.29 mm |
  | observer, known 10.6 N at the TCP | **0.26 N** mean error | exact (no sensor model) |
  | observer, free motion (circle) | 0.27 N RMS | 0.1–0.4 N RMS |
  | press with K_z 500, 1 cm (N 1024) | F_ext 5.05 N mean | (5 N commanded) |

- Bugs found on the way:
  - Factory adds 0.01 kg m² to every body's inertia (IsaacGymEnvs armature workaround): M 30 % off → removed in TASK_CI.
  - PhysX's mass matrix **excludes** joint armature (diag = Pinocchio); subtracting it gave negative diagonals,
    garbage Λ / D, circle 2.09 mm.
  - **PhysX joint-force reporting is wrong on the proximal joints** of this imported FR3: with a known force at the TCP
    at rest, joint 2 reads −0.6 instead of −2.6 Nm (joints 5–7 right), and the link incoming forces are not even
    consistent along the chain (9.7 N at links 6–7, 8.8 at 4–5, 4.2 at 2–3). Observer 4.6 N off. Not friction,
    armature, solver iterations (32/192, vel 1–32), GPU vs CPU, link inertia, force body, physics rate (960 Hz).
    Root cause open (our ros2_control scene's effort state was exact; different importer / asset).
    Fix: link-side torque = M q̈ + C q̇ + J_handᵀ W_hand from the hand's incoming wrench (the pipeline's wrist F/T,
    correct to 0.003 N), i.e. exact for everything acting through the hand / fingers / held part; neglects the hand
    subtree's inertial force and forces on links 1–7 (`CI_TAU_SOURCE=projected` keeps the PhysX value).
- Throughput with our controller + observer, FR3, 240 Hz, contact press, N 1024: **124 sim s / wall s**
  (29,800 physics steps/s, GPU 5.1 GB, RSS 6.2 GB): ~100× the ros2_control pipeline. (FR3 with Factory's controller
  measured 64 yesterday; that run had other Isaac jobs on the machine.)
- Fingertip frame: the stock Panda's `panda_fingertip_centered` is 112.1 mm from the hand, ours = `fr3_hand_tcp`
  103.4 mm (the frame ros2_control / the FR3 control). Kept ours; Factory's grasp then holds the peg 8.7 mm higher in
  the fingers than the stock task. Grasp offset parity with our pipeline → step 2.
- Next: step 2 (per-env randomization incl. grasp offset) / 3 (batched probe strategy).

### 2026-10-27: gear round 3 (push dither 0.25 mm + per-step yaw drop check, `dev/yaw/r3`): 1/5, negative
- Round-2 settings (`--yaw-search 9 --push-follow 2e-5`, release fix) + `--push-dither 0.00025` (1 Hz xy circle) and the
  yaw-drop check per sweep step instead of against the sweep start.
- yaw 1° (dwell 1 s): **1/3** (0.86 mm depth err, 21 s); the misses stall 5.2 / 3.6 mm short at xy 0.26–0.27 mm, the
  same clearance-limited off-axis wedge as round 2 (0/3). The sweep found no drop in all 3 (hand yaw −7°, back to 0).
- Nominal 0.77,−3.87 (tooth on tooth): run 1 dropped at −2° cmd, then stuck 9.8 mm short (tip −12.3 mm) for the rest
  of the push, push-follow moving the anchor at 0.6–0.8 N lateral; run 2 never found the shaft (search failed after 22
  probes, belief converged 6.8 mm off): a search failure, not a push one.
- Mechanism: the dither radius (0.25 mm) is the bore clearance, so the circle drags the bore along the shaft wall instead
  of onto the axis; the stall is still ~0.25 mm off-axis in every miss. Dither does not fix the H2 stall; kept off.
- Next candidates (not run): compliance in xy during the push (low lateral K so the shaft centres the bore) instead
  of commanding xy; a dither with 0.05–0.1 mm radius.

### 2026-10-26 (19:00): FR3 in the vectorized Factory env runs: 64 sim s / wall s at 240 Hz + contact (~50×)
- `scripts/isaac/factory_fr3.py` (fr3.urdf via the URDF importer, Panda body names in a generated `fr3_factory.urdf`,
  identified friction / armature, FR3 limits). Bugs on the way, each with its symptom:
  - `robot` lives in the scene cfg (`self.scene.robot`), not the env cfg (AttributeError at cfg build).
  - A link without `<inertial>` is dropped by the importer ("panda_fingertip_centered is not in list"): 10 g frame.
  - The massless `base` link + fixed `fr3_base_joint` and then `fix_base=True` alone both left the articulation
    **floating** (Jacobian (N, 12, 6, 15): 6 base columns; the first reset step threw the joints to 8–11 rad, NaN).
    Fix: drop `base` (fr3_link0 is the root) and set the spawner's `fix_root_link=True`.
  - The "increase totalAggregatePairsCapacity" PhysX error at N 1024 was a symptom of the exploding floating base;
    with the fixed base the default capacity suffices (`FR3_AGG_PAIRS` env override kept).
- Sanity (after 300 contact steps, N 1024): 0 NaN envs; fingertip z 0.026–0.138 m, held peg z −0.003–0.106 m vs
  Panda 0.027–0.150 / −0.003–0.118.
- **Throughput, 240 Hz + contact, N 1024: FR3 64 sim s / wall s (15,400 physics steps/s) vs Panda 157**: the full FR3
  link collision meshes cost 2.4×. vs ~1.2 for 3 ros2_control instances: ~50×. Simplifying the arm's collision
  (only hand / fingers touch the parts) is the obvious speed lever later.
- Still open before trusting data: the fingertip frame is the FR3 TCP (vs the Panda's fingertip frame), and the
  controller / observer are still Factory's (step 1), no fidelity check yet (step 4).

### 2026-10-26 (18:10): vectorized sim step 0b: realistic throughput ~130–190× (Panda, 240 Hz, contact)
N 1024 unless noted, one Isaac instance of mine plus the C3 session's offline jobs running (less contention than
step 0, whose N 1024 stock gave 126 sim s / wall s vs 358 here: the 3 cross-task instances cost ~3×):

| setting | physics steps/s | sim s / wall s |
|---|---|---|
| stock (120 Hz, random actions) | 43,000 | 358 |
| 240 Hz (decimation 16, same control rate) | 43,900 | 183 |
| contact-heavy (press on the hole) | 37,500 | 313 |
| **240 Hz + contact** | 37,600 | **157** |
| 240 Hz + contact, N 4096 | 53,800 | **224** (GPU 7.1 GB, RSS 7.4 GB) |

- Physics steps/s is the invariant: 240 Hz halves sim time per wall second; contact costs ~13 %; N 4096 gives 1.4×
  over 1024. vs ~1.2 sim s / wall s for 3 ros2_control instances: **~130× (N 1024) to ~190× (N 4096)**.
- The FR3 runs did not run (appended to the running script after bash had read it); queued as `vec/run_fr3.sh`
  after the gear round 2.

### 2026-10-26 (17:55): gear with yaw sweep ±9° + push-follow; release bug found
- `dev/yaw/both` (`--yaw-search 9 --push-follow 2e-5`, drop 2 mm): yaw 3° **2/3** (+ test C 1/1; weekend 0/3);
  yaw 1° 0/2 (the sweep turns past the mesh, drop at −8° cmd, then a wedge 4 mm short at 0.27 mm off); H2 nominal
  3/5 + the tooth-on-tooth case 0.77,−3.87 **seated** (0.17 mm, xy 0.06 mm, meshed at +6°) but scored as a failure.
- **Release bug:** after the push the demo opened the gripper to a fixed 30 mm; the gear is grasped at 30.1 mm (and
  AutoMate 00388 at 33.1 mm), so the fingers never let go and the part could ride up with the hand ("stays" check
  failed). Fixed: release to max(30 mm, `--open-width`). Depth is measured before the release, so earlier stall
  results are unchanged; only success flags of seated gear / 00388 runs can change (00388 failed in both X arms).
- Push-follow acts (lateral 0.9 N, xy command moving) but alone did not fix the nominal stall (test A).
- Next: 1 s dwell for the 1° case; rerun H2 nominal + 00388 with the release fix.

### 2026-10-26 (17:45): cross-task regression result (`queue_cross_task.sh`, `~/ci_mpc_runs/weekend/X`)
- base = weekend probe flags (`--max-probes 25`); new = + `--track-height 5 --centering-bound 0.008 --stuck-dither
  0.0008` (+ learned v3 belief on H1 only). Same offsets / seeds as the weekend held-out sets.

  | task | base | new | median contact (successes) base / new | weekend (old code) |
  |---|---|---|---|---|
  | H1 peg, 5 conditions x 3 | 15/15 | 14/15 | 11.3 / 12.8 s | 14/15 |
  | H2 gear nominal, 5 offsets | 2/5 | 3/5 | 44.4 / 28.6 s | 3/5 |
  | H3 AutoMate, 12 assemblies | 6/12 | 5/12 | 43.3 / 47.5 s | 5/12 (rerun 4/12) |

- **No regression and no gain outside D1**: the new flags were tuned on the 8 mm peg (D1) and transfer neither way.
  - H1: the one new failure is friction 1.0 at 0.63,1.57, the jam case that `--jam-recovery` now frees (16:45 entry).
  - H2: new inserts -2.06,-2.22 (base 4.4 mm off); the failures that remain are the 8-12 mm stalls at bore clearance
    (0.27 mm off) and a miss at 3.28,2.06 (8.7 mm off). Gear yaw-search + push-follow (gear session) targets the stall.
  - H3: the two arms differ on one assembly only (00211: base OK, new FAIL, 17.6 mm short; probe also failed there at
    the weekend). 6 assemblies fail in both arms (00028 00301 00319 00388 00700 01041): an AutoMate-specific problem,
    not the probe flags. Within H3's run-to-run noise (7/36 flips at the weekend with identical code).

### 2026-10-26 (17:43): cross-task regression done (`~/ci_mpc_runs/weekend/X`)
Today's code, two arms: base = weekend probe flags (`--max-probes 25`); new = + height tracking / centering bound /
stuck dither, + learned v3 belief on H1 only (no jam recovery, yaw search or push-follow in either arm).

| task | base | new | weekend (old code, probe) |
|---|---|---|---|
| H1 peg, 5 conditions × 3 | **15/15**, median 11.3 s, mean 29.0 s | 14/15, median 12.8 s, mean 22.4 s | 14/15 |
| H2 gear, nominal 5 | 2/5 | **3/5** (found the shaft 4/5) | 3/5 |
| H3 AutoMate, 12 | **6/12** | 5/12 | 5/12, rerun 4/12 |

- **H1:** the fixes since the weekend generalize to untuned conditions (base 15/15 vs 14/15 with the old code).
  The new arm is faster on the hard runs (mean 22 vs 29 s); its one miss is the friction-1.0 wedge at 0.63,1.57
  (an insertion problem, fixed by `--jam-recovery`, see 16:45), not the belief.
- **H2:** the new flags find the shaft more often (4/5 vs 2/5); the remaining failures are a 3.3 mm miss and the
  tooth-on-tooth stall (centering / yaw, see the 17:00 entry).
- **H3:** 10 of 12 assemblies give the same result in both arms; the only flip is 00211 (base OK, new 17.6 mm short;
  it also failed with probe at the weekend). With 7/36 same-code flips measured on H3, 6 vs 5 is noise. The same 6
  assemblies fail in both arms (00028, 00301, 00319, 00388, 00700 at 3 mm short, 01041 fallen over): assembly-specific,
  not strategy.
- **Conclusion:** no cross-task regression from the peg-tuned changes; gains carry over to H1 and the gear search.
  The learned belief stays peg-only (trained on the 8 mm peg).

### 2026-10-26 (17:30): codebase check of the eval path; planar C3 had the dual-rescale bug too
- **Stale planner install (not yet fixed):** `install/ci_mpc_planner` is a copy from 2026-10-23 (no symlink install):
  9 modules missing, `hole_belief.py` / `peg_hole_3d.py` differ. `peg_insert_demo.py` imports `HoleBelief`, `PegHole`,
  `C3`, `HoleEstimator` from the install and only `probe_likelihood.py` from src. No effect on results so far (the
  diffs are an unused `likelihood=` arg and solver tolerance args), but **an "Isaac C3 rerun with the fix" would run
  the old code**, and `--strategy c3` uses the *planar* `c3.py`, not `c3_3d.py` (where 6cedabc fixed the ADMM).
  Plan: `colcon build --symlink-install --packages-select ci_mpc_planner` once no benchmark is running.
- **Planar `c3.py` had the same ADMM bug** (scaled dual not divided by rho_growth): fixed (705cacd, `dual_rescale`).
  Offline nominal (`peg_c3_offline.py`): FAIL / violation 1.05 → inserted after 278 steps, violation 0.079. With a
  3 mm offset + estimator it still does not insert in 400 steps (with or without the fix): broken since b3d3574
  (arm friction, grasp_axial 10 → 4 N). `test_c3_inserts_at_3mm` is now a strict xfail with that reason.
- `nightly_update.sh` stages only README.md / docs / patches (the blanket `git add -A` pushed WIP `--jam-recovery`
  code in 1606d5f). OSQP `polish=` → `polishing=`; pyflakes 12 → 3 (deliberate side-effect imports).
- Baseline: planner tests 13 passed + 1 xfail (needs the workspace sourced: `test_translational_mpc` imports
  ci_mpc_msgs). `peg_insert_demo.py` pruned (2026-10-27): the planar `estimate` strategy, `--follow-force`,
  `--lateral-stiction-ff` and `--force-debias` (negative: 2.5 mm worse) are gone (-51 lines). `--strategy c3`
  (planar) stays until the planar line is decided. Isaac smoke test (D1, offset 2,1, probe + v3 belief):
  inserted, 4 probes, 15.4 s contact. Still open: `command()` is a 549-line closure.

### 2026-10-26 (17:20): vectorized sim step 0 (Isaac Lab Factory PegInsert, one process) + gear fixes, first runs
- **Step 0** (`scripts/isaac/bench_factory_vec.py`, random actions, 300 timed steps; 3 ros2_control Isaac
  instances and the C3 session's GPU jobs ran at the same time, so conservative):

  | N | env-steps/s | sim s per wall s (all envs) | GPU | RSS |
  |---|---|---|---|---|
  | 16 | 40 | 2.7 | 4.3 GB | 5.5 GB |
  | 64 | 93 | 6.2 | 4.4 GB | 5.5 GB |
  | 256 | 352 | 23.5 | 4.5 GB | 5.6 GB |
  | 1024 | 1889 | **126** | 5.0 GB | 6.0 GB |

  vs ~0.4 sim s / wall s per ros2_control instance (~1.2 with 3): **~100× at N = 1024**, memory flat in N (the
  4-instance RAM cap does not apply). Fixed overhead dominates below 256; 256 → 1024 gave 5.4×, so 4096 likely helps.
  Caveat: Panda at 120 Hz with random actions; FR3 at 240 Hz with contact-heavy probing will be slower.
  No `--headless` in this Isaac Lab (headless is the default).
- **Gear fixes, one run each:** A nominal + push-follow: fail (still 0.27 mm off). B yaw3 + sweep ±9°: fail (false
  "drop" at +7°, 1.2 mm of TCP creep, stopped the sweep). **C yaw3 + both: inserted** (real 2.4 mm drop at −5°,
  xy 0.12 mm, 19 s contact). Drop threshold now `--yaw-drop` 2 mm; push-follow logs its moves.
- Queued `dev/yaw/run4.sh` (both fixes): yaw3 ×3, yaw1 ×2, H2 nominal 5 offsets.

### 2026-10-26 (17:00): gear (H2) yaw search: two failure modes, yaw only matters for one
- `--yaw-search DEG` (+ `--yaw-step`, `--yaw-dwell`; off by default): when the push to the bottom stalls or presses
  > `--max-contact-force` for 1 s, sweep the hand yaw 0, +s, −s, … ±DEG under a light press; keep the first yaw with a
  > 1 mm drop. Commands carry `c["yaw"]` (rotation about world z on top of the grasp orientation). The code first
  landed in the C3 session's commit 209f713 (swept in while uncommitted, untested then); logging per step added here.
- Tests (one Isaac, `~/ci_mpc_runs/dev/yaw`), ±5° command: 3° yaw error 0/1, 1° 0/1, nominal 0.77,−3.87 0/1.
  The hand reaches only ~50 % of the command under contact (−5° → −2.5°).
- **Nominal tooth-on-tooth (0.77,−3.87): the gear is already at the meshing yaw** (truth +3.8…+5.2° vs mesh +4.5°)
  and barely turns (±0.7° while the hand turns ±2.3°): not a yaw problem. The "drop at +5°" was the TCP creeping 1 mm.
- **3° yaw error: the gear turns with the hand ~1:1** (truth +5.2…+9.6°); it needed hand −3° (gear +4.5°) and got
  −2.5° (gear +5.2°): the sweep was too small for the hand lag.
- **All 16 gear stalls 8–12 mm short (weekend + today) end 0.23–0.30 mm off the shaft axis** (one 0.09), i.e. at the
  bore clearance (bore r 5.0, shaft r 4.75), vs 0.02–0.16 mm for all 11 successes. Likely: the hand holds xy where
  centering ended, the bore leans on the shaft, the center distance to the fixed gears is off and the teeth interfere.
  (Could also be an effect of the jam; the next test separates it.)
- New `--push-follow GAIN` (off by default): during the push, move the xy command along the lateral contact force
  (max 0.1 mm per step, deadband `--push-follow-deadband` 0.7 N).
- Queued (`dev/yaw/run3.sh`, after step 0): A nominal + push-follow 2e-5 m/N; B yaw3 + sweep ±9°; C yaw3 + both.

### 2026-10-26 (16:45): jam recovery (`--jam-recovery`): wedge fixed, no false triggers
- Trigger case from the cross-task run: H1 friction 1.0 at 0.63,1.57 (same offset failed at the weekend). The peg
  reaches the hole on probe 0, then wedges: from 19 s it presses 5.5 N sideways on the hole wall and 0 N on the
  bottom (hole_contact.csv); the robot estimate shows +5 N lateral, +3.5 N up. The TCP keeps descending while the peg
  slips in the fingers (μ 1.0 wall > grip), so a stall check on the TCP-derived tip height never fires.
- Recovery: trigger on stall or 1 s mean lateral force > `--jam-force` (3 N); lift `--jam-lift`, press again from a
  fixed anchor shifted `--jam-shift` along the lateral force (the force on the peg points away from the wall).

  | variant (friction 1.0, 0.63,1.57) | inserted | wedged | freed |
  |---|---|---|---|
  | none (stall trigger only, never fired) | 0/3 | 3 | 0 |
  | lift 1 mm, shift 0.3 mm | 1/3 | 2 | 0 (anchor moved only 0.03 mm: tilt wedge) |
  | **lift 3 mm, shift 0.6 mm** | **8/8** | 4 | **4** (one needed 3 retries, 0.83 mm short) |

- False-trigger check on D1 (A7 config + jam recovery, 1 repeat): 10/10, **0 retries fired**, contact mean / median
  40.7 / 27.5 s vs A7 39.9 / 25.8 s. Recommended with `--jam-recovery 3 --jam-lift 0.003 --jam-shift 0.0006`
  (still off by default). Not used in the running cross-task queue (one lever at a time).

### 2026-10-26 (16:40): note: Isaac refine results predate the C3 dual-rescale fix (6cedabc)
- B5 (GPU entry + refine −1, 16/30), B7 and B9 (refine variants) ran with the buggy ADMM (scaled dual not rescaled
  when rho grew; see the "2026-10-26 (evening)" entry by the C3 session). Treat their refine conclusions as pre-fix.
  Unaffected: everything without `--gpu-refine-margin` (plain probe, GPU sampler alone: A*, B4, B6, B8, B10–B14,
  R*, R2*, X).

### 2026-10-26 (evening): our C3+ vs dairlib's C3 (DAIRLab/c3): ADMM dual-rescale bug found and fixed
Source comparison (DAIRLab/c3 `core/c3.cc`, `c3_plus.cc`, `c3_options.h`, read on GitHub; not built: needs Drake +
Bazel, and cloning was not permitted in this session):

| | ours (`c3_3d.py`) | dairlib C3+ |
|---|---|---|
| language / QP | Python, OSQP (direct) | C++, OSQP via Drake `MathematicalProgram` |
| complementarity slack eta | explicit variables + equality rows | same (`C3Plus`: eta = E x + F lam + H u + c) |
| projection | closed form, unweighted `a > b` | closed form, weighted `sqrt(U_eta) eta > sqrt(U_lam) lam`, clip at 0 |
| consensus on | complementarity pairs only | all of z = (x, lam, u, eta); x, u pass through (a proximal term) |
| rho schedule | rho 10, x1.8, 10 QPs | G x `rho_scale` (default 10), `admm_iter` 3 + final QP |
| **dual when rho grows** | **unchanged (bug)** | **w /= rho_scale** (scaled-dual ADMM) |
| delta init | physics rollout of a nominal / shifted previous | zeros, x part = x0 (`delta_option` 1) |
| model | quasi-static impedance, LCS built per solve | general LCS, optional `scale_lcs`, Lemke for lam0 if H = 0 |

- **The bug:** omega is the scaled dual (y / rho). Growing rho without dividing omega inflates the effective dual by
  1.8x per iteration (~200x after 10), so later QPs chase stale residuals of the first projection and lock in its mode.
- **A/B, offline engaged phase** (`peg_c3_3d_offline.py`, rollout warm start every 4th solve = the fast variant,
  ~70 ms/solve; "entered" = tip > 5 mm deep):

  | variant | entered (16 offsets, 0.8–1.8 mm) | depth reached | violation | peak force |
  |---|---|---|---|---|
  | old (no rescale) | 5/16 | others stuck at 0.3–1 mm | 0.4–5.9 | – |
  | **+ dual rescale** | **16/16** | 18–21 mm | 0.15–0.36 | 1.1–2.8 N |
  | dairlib schedule (x10, 3+1 QPs) + rescale | 2/4 deep, 2/4 partial | | 0.17–0.46 | |
  | dairlib schedule, no rescale | 2/4 deep, 1 partial | | 0.3–2.9 | |
  - Zero warm start: all variants stay at the surface (0/4 each), so the rollout warm start is still needed.
  - No run reaches the 24 mm success depth in 150 steps (all stall at 18–21 mm); not investigated yet.
- **Reading:** the "fast C3 variants get stuck at the opening" result (2026-10-23) was largely this bug. With it fixed,
  the cheap rollout-every-4 variant enters every offset at ~70 ms per solve (vs ~1.5 s for rollout every solve).
  Default changed to `dual_rescale=True`; this also affects `refine_mpc.py` and `sampled_teacher.py`, so their
  earlier numbers were with the buggy ADMM. Not yet rerun: refine / teacher / Isaac C3 benchmarks.

### 2026-10-26 (15:17): R2 (fresh held-out, seed 78) done: the confidence gate does not help, dropped
| job | inserted | contact mean / median / p90 [s] | probes per run | GPU phases per run |
|---|---|---|---|---|
| R2A_v3 plain probe + v3 | 30/30 | 39.4 / 40.8 / 70.7 | 6.4 | – |
| R2B_v3 GPU entry + centering + v3 | 30/30 | 39.6 / 32.9 / 72.8 | 5.6 | 1.23 |
| R2B_v3g same + `--gpu-std-max 1 mm` | 30/30 | 45.6 / 37.6 / 85.0 | 6.9 | 0.10 |
- Paired per offset (mean over 3 repeats, bootstrap 95 % CI): GPU − plain +0.2 s [−6.9, 8.3]; gated − plain +6.1 s
  [−5.0, 17.7]; gated − ungated +6.0 s [−3.7, 16.7]. Repeat-to-repeat means swing 32–56 s with the same code.
- **Gate: negative.** It opens rarely (0.10 GPU phases per run vs 1.23 ungated): the belief rarely gets below 1 mm std before
  the peg is already sliding in, so it effectively switches the GPU entry off, and the runs that wait for it take
  longer (more probes, 6.9). Not adopted.
- GPU entry vs plain probe: a tie on R2 (R had plain 24 vs GPU 41 s). With the learned belief, the GPU entry gives no
  measurable gain over plain probe on either held-out set. **Recommended default: plain probe + v3** (no GPU server).
- R2 offsets are larger than R (up to 5.0 mm), hence ~40 s vs R's 24 s.

### 2026-10-26 (14:40): v4 likelihood (+ 40 sweep episodes): marginal gain, the data lever is nearly used up
- sweeps2 done (40 episodes, seeds 5000+). Dataset `probes_v4.npz` = all logs + sweeps + sweeps2, **minus the
  held-out benchmark runs** (R*, R2*, X: 170 runs), 10741 probes / 748 runs. Train with `~/IsaacLab/.venv/bin/python`
  (system python has no torch).
- Ablation, same 16 held-out sweeps2 episodes (`--val-filter sweeps2 --val 0.4`, seed 0), one lever:

  | model | val loss | replay all: log p(true) x1 / x2 errors | replay search: mean err x1 / x2 [mm] |
  |---|---|---|---|
  | hand | – | −17.3 / −18.4 | 2.45 / 3.09 |
  | v3 recipe (logs + sweeps) | 1.019 | −5.19 / −5.26 | 2.09 / 2.52 |
  | **v4 (+ sweeps2)** | **1.008** | −5.15 / −5.19 | **1.99 / 2.18** |

- 24 % more sweep data buys 1 % val loss and a small search gain at 2× sensor errors. **Mechanism:** with a
  per-probe likelihood on 5 features the model is close to saturated; the remaining error is the information in a
  single probe (flat readings rule out ~1 mm), not data. Next levers: on-policy rounds (plan step B) only if the
  closed-loop probe distribution matters; better probe placement (information gain) for the slow flat-probe runs.
- Saved as `models/probe_likelihood_v4.npz`; not benchmarked yet (R2 and the cross-task queue keep v3, one lever at a time).

- Probe placement checked before building an information-gain selector: `HoleBelief.next_probe` maximizes
  p = P(hole within the 2 mm capture radius). For a sink-or-flat outcome the expected information is the binary
  entropy H(p), which rises with p for p < 0.5, so the current rule already maximizes the information for that
  outcome. A new selector would only help through the force direction on near misses, which the learned likelihood
  already uses. The slow R2 run is coverage: 12 flat probes 2.5–5 mm apart on a 5 mm-std prior (each rules out a
  ~12 mm² disc). Not built.
### 2026-10-26 (14:10): lateral force on flat probes is noise, not a bias (checked, no fix)
- Trigger: R2B_v3g rep1 at 1.79,−1.94 (106 s): belief std stayed 5.1–5.9 mm for 12 flat probes, all with Fy ≈ −1.4 N.
- All 8912 logged probes (benchmarks + sweeps), 4345 flat (true hole > 3.5 mm away, |tip| < 0.3 mm): mean Fx −0.10,
  Fy −0.08 N, so no global bias. Fy scatters more than Fx (sd 0.94 vs 0.54 N). Not drag from the previous move
  (regression on the move direction R² ≤ 0.03). Per run (414 runs with ≥ 4 flat probes): between-run sd Fx 0.25 /
  Fy 0.47 N, within-run 0.48 / 0.80 N.
- So a per-run debias would remove only ~25 % of the Fy variance; the rest is probe-to-probe noise. Not pursued.
  The slow run is a flat-probe information problem (a flat reading rules out only the ~1 mm disc under the tip),
  not a sensor bias.

### 2026-10-26 (12:49): held-out random offsets R (seed 77, 10 offsets × 3 repeats) done
| job | inserted | contact mean / median [s] | probes per run |
|---|---|---|---|
| RA_hand (plain probe, hand belief) | 30/30 | 45.7 / 40.2 | 8.0 |
| **RA_v3 (plain probe, learned v3)** | **30/30** | **23.9 / 17.5** | **3.8** |
| RB_hand (GPU entry + centering, hand) | 29/30 | 47.4 / 44.5 | 7.5 |
| RB_v3 (GPU entry + centering, v3) | 30/30 | 41.4 / 36.7 | 6.2 |
- v3 carries over to unseen offsets: half the contact time and half the probes of the hand model, no failures.
- The GPU entry gives back most of v3's gain (41 vs 24 s): the MPC takes over while the belief is still wide and
  pulls the peg out of the chamfer. The confidence gate (`--gpu-std-max 1 mm`) is now on the fresh set R2 (running).
- The one RB_hand miss (−2.72,−2.08 rep3) ended 0.96 mm off in xy and not seated.

### 2026-10-26: daily summary
- **Height tracking (A3/B10):** 29/30 each. Plain probe did not change (A2 29/30), and GPU entry went from 28 to 29/30.
  Contact time did not improve (61.6 / 59.8 s mean).
- **Learned likelihood v1 was negative in closed loop:** A4 27/30, B11 26/30, below the hand model. The 2.83 → 1.96 mm
  offline gain did not hold in closed loop. Mechanism: the strategy-chosen training probes carry a distance prior, so the
  belief chases its own probes, and the replay shares that bias. Fix: a distance-prior correction (`rprior_correction.py`).
  With it, **A5 29/30 at 27.0 s and B12 29/30 at 33.1 s mean contact** (hand ~58 s).
- **Combined candidate (learned + height tracking + centering bound):** A6 29/30. Its one miss is a new mode: the belief
  collapsed on 13 repeated same-spot readings, which were counted as independent evidence. New option `--stuck-dither`
  (off by default). **B13, A7 and B14 are 30/30**, the first setups with 30/30, at a median contact of ~22–29 s.
- **v2 / v3 likelihood with randomized probe sweeps (80 episodes, 3200 probes):** on held-out sweeps, logs + sweeps
  gives log p(true) −4.5 vs hand −18.9 (P within 2 mm 0.93–0.96). The logs-only model overfits the strategy probes:
  its sweep loss rises 2.02 → 2.35 during training.
- **Held-out R (random offsets, not D1), reps 1–2, 80/80 runs succeeded:** for plain probe, v3 halves contact time (44.0 → 20.6 s,
  8.0 → 2.9 probes per run). For GPU entry, v3 gives **no gain** (46.7 → 43.8 s, 6.7 vs 6.8 probes). Mechanism: on a
  wide belief the MPC drives toward a wrong estimate and pulls the peg out of the chamfer. New option `--gpu-std-max`
  (off by default); it is being tested on a fresh set R2 (`queue_heldout_r2.sh`).
- **Queued:** a cross-task regression (`queue_cross_task.sh`, 64 runs, ~3 h): H1/H2/H3 base vs new flags. All of
  this week's fixes were tuned on the peg only. Infra: the nightly update script now allows the Skill tool.

### 2026-10-26 (afternoon): cross-task regression queued
- Gap: every fix since the weekend (calibration touch, height tracking, centering bound, stuck dither, learned belief)
  was developed and benchmarked on the peg only (D1, R, R2). The held-out tasks H1 / H2 / H3 last ran with the old code.
- `scripts/queue_cross_task.sh` (starts after "r2 queue done", `~/ci_mpc_runs/weekend/X`): H1 (5 conditions × 3,
  same seeds), H2 nominal (5, seed 21), H3 (12 assemblies, same offsets), arms base (`--max-probes 25`) vs new
  (+ height / centering bound / dither, + v3 belief on H1 only: v3 is peg-trained, and `--geo` tasks keep the hand
  belief and skip the calibration touch). 64 runs, about 3 h.

### 2026-10-26 (night → morning): combined candidate, v2 / v3 learned likelihood, held-out test
- **D1 benchmark, all with the calibration touch** (3 × 10 offsets; contact time = successes, mean / median):

  | setup | success | contact | misses |
  |---|---|---|---|
  | A2 plain probe, hand model | 29/30 | 58.1 / 55.7 s | −5,0 |
  | A3 + height tracking | 29/30 | 61.6 / 58.2 s | −5,0 |
  | A5 + learned v1 + distance correction | 29/30 | 27.0 / 22.0 s | 3,3 (centering left the block) |
  | A6 + learned v1-rcorr + tracking + centering bound | 29/30 | 31.4 / 30.9 s | −5,0 (belief collapse, below) |
  | **A7 as A6 with v2 (logs + 43 sweep episodes)** | **30/30** | 40.0 / 21.8 s | – |
  | B8 GPU entry + lateral centering, hand | 28/30 | 58.1 / 48.5 s | ±5,0 |
  | B10 + height tracking | 29/30 | 59.8 / 55.4 s | 5,0 |
  | B12 + learned v1-rcorr | 29/30 | 33.1 / 28.4 s | −5,0 (drift) |
  | **B13 + learned v1-rcorr + tracking + bound** | **30/30** | 34.6 / 27.2 s | – |
  | **B14 as B13 with v2** | **30/30** | 36.8 / 28.9 s | – |

  - The learned likelihood (with the distance correction) halves the median contact time at equal or better success;
    the combined setups are the first with 30/30. A7's mean is pulled up by a few long runs (max 121 s; median 21.8 s).
  - Caveat: D1 is the set everything was tuned on → held-out test below.
- **v3 likelihood (logs + all 80 sweep episodes, 3200 probes)**, evaluated on 16 held-out sweep episodes (640 random
  probes): log p(true) hand −18.9 / logs-only −9.2 (its sweep loss rises 2.02 → 2.35 while training: overfits the
  strategy probes) / sweeps-only −4.2 / **logs + sweeps −4.5 with the best P(within 2 mm) 0.93–0.96**; at 2× sensor errors
  hand −20.8 vs −4.6. Final localization error ties (0.6–0.9 mm: 40 random probes include sinks); calibration is the
  discriminating metric. Model `models/probe_likelihood_v3_both.npz`.
- **New option `--stuck-dither`** (off by default) for the A6 rep3 collapse: after 3 probes within 0.4 mm, the next target
  is offset in a random direction.
- **Held-out R, reps 1–2 (all 80 runs succeeded):** plain probe hand 44.0 s vs **v3 20.6 s** contact (probes / run 8.0 →
  2.9); GPU entry hand 46.7 s vs v3 43.8 s (probes / run 6.7 vs 6.8: no gain). GPU phases end in the hole 42 % (hand) /
  71 % (v3), so they are not the bottleneck. **Mechanism:** when the first probe sinks into the chamfer, plain probe
  centers (follows the physical push) and slides in (8 / 20 runs in 1 probe), while the GPU entry hands over to the MPC,
  which drives toward the *belief estimate*; with a wide belief (std ~3 mm) that estimate is wrong and the MPC pulls the
  peg out of the chamfer (RB_v3 rep1 0.74,1.19: from (0.2, −0.2) to (0.77, −0.75), hole at (−0.7, −1.2)).
  - Option `--gpu-std-max` (off by default): GPU phase only when the belief std is below the threshold, else center.
    Motivated by an R run, so tested on a fresh set R2 (seed 78): `scripts/queue_heldout_r2.sh` (plain probe + v3,
    GPU + v3, GPU + v3 + gate 1 mm), after the R queue.
- **Running:** `scripts/queue_heldout_r.sh` — 10 random hole errors (seed 77, r 1–5.4 mm, not D1): RA / RB = plain probe /
  GPU entry + lateral centering, hand vs v3 + stuck dither (0.8 mm), all with tracking + bound; 3 repeats. Plus 40 more
  sweep episodes (`~/ci_mpc_runs/likelihood/sweeps2`, seeds 5000+, 1 worker).

### 2026-10-25: daily summary
- **Power-cut restart:** the B2 → B3 → H3_fix chain was restarted at 08:46. The drivers did not create `$OUT`, so with
  the directory missing they reported "done" at once and released the next job; fixed with `mkdir -p`. New live
  dashboard `scripts/watch_runs.sh`. Today's Isaac results are logged under "2026-10-24 (midday): sample, then
  QP-refine" below.
- **Grasp-height calibration bug (affected every Factory-peg probe run):** probe 0 skipped calibration on > 1.5 N
  lateral force, and then the belief froze. B2 (GPU entry) 22/30: 15/16 calibrated vs 4/11 not. Fix: a dedicated
  calibration touch on the top face (v2 at 9.5 mm; 14.5 mm went off the 12.5 mm half-wide face). Success now also needs
  xy < 1.5 mm, because one "success" ended 20 mm off. **Plain probe A2 29/30 (was 24/30).**
- **GPU entries vs plain probe (Isaac, 3 × 10 offsets):** B4 GPU entry 22/30, B5 refine 16/30 (negative). Cause: flat-face
  pushes > 1.2 N counted as engagement and started GPU phases, which collapsed the belief near the start. With sink-only
  engagement (B6/B7): 26/29 and 26/30, 24/24 inside ±5 mm, but only 2/5–2/6 at ±5 mm, because the push cue was lost.
  With the push used for centering (B8/B9): **28/30 and 27/30** (±5 mm 4/6 each). This ties plain probe within noise but
  does not beat it.
- **H3 rerun (AutoMate, entry-plane fix):** spiral 7/12, probe 4/12, GPU 4/12 (run 1: 6/5/5). 00700 is fixed, but 7 of
  36 cells flipped with the same code, so the strategy differences on H3 are noise.
- **Found in B8/B9:** the grasp height drifts ~0.005–0.011 mm per probe (peg creeping in the fingers), which can make the
  flat face read as sunk → `--track-height N` (A3/B10, running). Centering also has no travel bound and pushed the
  peg off the block once (B9 0,4); a bound is a to-do.
- **Learned probe likelihood (sensor-error randomized MLP, 3332 probes):** offline median belief error 2.83 → 1.96 mm
  (P within 2 mm 0.33 → 0.49), and the best calibration at 2× sensor errors. The evaluation is off-policy; closed loop
  (A4/B11) is queued. Randomized probe sweeps (`--collect`, `collect_probes.sh`) are running.
- **Infra:** 3 Isaac instances + 3 GPU servers + 2 collection workers filled RAM and swap (Isaac ~6 GB RSS each). One
  collection worker was stopped; limit is at most 4 Isaac instances. The colcon install of `ci_mpc_planner` is
  older than the source (rebuild after the queues).

### 2026-10-25 (evening): learned probe likelihood for the hole belief (idea #1, user request)
- **Why:** the remaining failures are at ±5 mm, search budget exhausted with a wide belief; the push that walks plain
  probe to the hole is ignored by the belief (`f_lateral=1e9`), and its hard thresholds sit at the force estimate's
  error level. The FR3 estimates the EE force from link-side joint torque sensors (model + Jacobian), which the sim
  already reproduces (momentum observer on Isaac's link-side torques, noise 0.05 Nm, offsets ≤ 0.15 Nm).
- **Data:** `scripts/probe_dataset.py` → 3873 probes from 321 Factory-peg runs (true hole known); training uses the 3332
  from calibrated runs. `~/ci_mpc_runs/likelihood/probes.npz`.
- **Model** (`ci_mpc_planner/probe_likelihood.py`, `scripts/train_probe_likelihood.py`): MLP on rotation-invariant
  features (hole–TCP distance, lateral force toward / across the hypothesis, Fz, tip height), trained contrastively
  (true hole vs 16 grid hypotheses; logit = log-likelihood ratio). **Sensor-error randomization** per sample: force
  gain σ 10 %, cross-axis σ 5 %, bias drift after the tare σ 0.3 N, noise σ 0.2 N; tip bias σ 0.15 mm, noise 0.03 mm
  (assumed until measured on the FR3). NumPy inference; models in `ci_mpc_planner/models/`.
- **Offline replay, search probes only (51 held-out runs):** median belief error / P(within 2 mm) / log p(true cell)

  | sensor errors | hand model (deployed) | learned, no rand | learned, randomized |
  |---|---|---|---|
  | 0× | 2.83 mm / 0.33 / −5.6 | 1.71 mm / 0.51 / −5.4 | 1.96 mm / 0.49 / −5.2 |
  | 1× | 3.09 mm / 0.32 / −5.6 | 1.53 mm / 0.48 / −5.6 | 1.99 mm / 0.48 / −5.3 |
  | 2× | 3.83 mm / 0.26 / −10.9 | 2.69 mm / 0.42 / −6.8 | 2.51 mm / 0.41 / −6.1 |

  - Learned beats the hand model everywhere (~1 mm better, mass near the truth 0.33 → ~0.5); the hand model becomes
    confidently wrong at 2× errors. Randomization trades ~0.3–0.5 mm at low error for the best calibration at 2×
    (one seed, 51 runs: small differences). The randomized model is the deployment candidate.
  - Caveat: off-policy (logged probe positions). Closed loop is the real test.
- **Isaac:** `peg_insert_demo.py --belief-model PATH [--belief-scale s]` (loads from the source tree; replaces the
  installed belief's update). Queued `scripts/queue_learned_belief.sh` after A3/B10: A4 (plain probe, vs A2) and B11
  (B8 + learned belief, vs B8).
- **A5 final (plain probe, learned v1 + distance correction): 29/30 at less than half the contact time.**

  | plain probe | success | contact time, successes: mean / median |
  |---|---|---|
  | A2 hand model | 29/30 | 58.1 / 55.7 s |
  | A3 hand + height tracking | 29/30 | 61.6 / 58.2 s |
  | A4 learned v1 | 27/30 | 35.6 / 28.5 s |
  | **A5 learned v1 + correction** | **29/30** | **27.0 / 22.0 s** |

  - First learned component that wins in closed loop: same success, ~2.5× faster localization. A5's one miss is the
    centering run-off (no bound in A5), not the belief.
- **B12 final (GPU entry + lateral centering, learned v1 + correction): 29/30 at 33.1 s mean contact** (successes;
  B8 28/30 at 58.1 s, B10 29/30 at 59.8 s, B11 26/30 at 29.8 s). One miss, −5,0 (grasp drift → mirror-spot lock;
  B12 has no height tracking).
- **A6 final (combined: learned v1 + correction + height tracking + centering bound):** see the totals in the next
  entry; repeats 1–2 10/10 each. The rep3 miss (−5,0) is a new mode: the belief locked on at std 0.00 mm, 0.7 mm off
  the true hole, with the peg resting 1.2 mm down the chamfer edge; every probe / centering step returned to that spot
  (next probe = belief peak; the 1.2 N centering push could not beat stiction) until time ran out. Mechanism: 13
  near-identical readings counted as independent evidence (the correlated-measurement problem again, now through the
  sharper learned likelihood). To do: skip / temper repeated probes at the same spot, a belief floor (~0.3–0.5 mm
  diffusion), or a "stuck at the same depth" detector → small local spiral.
- **v2 likelihood on the first probe sweeps (43 episodes, 1720 probes; worker 0 done, worker 1 resumed):** trained on
  logs / sweeps / both, all evaluated on the same 8 held-out sweep episodes (320 random probes, varied physics and
  sensors; `train_probe_likelihood.py --train-filter / --val-filter`, distance correction now added automatically):

  | trained on | val loss on sweeps | P(within 2 mm) | log p(true) | log p at 2× errors |
  |---|---|---|---|---|
  | hand model | – | 0.83 | −13.6 | −16.2 |
  | logs only | rises 1.37 → 1.61 | 0.75 | −10.2 | −9.5 |
  | sweeps only | 1.06 | 0.55 | −5.9 | −5.0 |
  | **logs + sweeps** | 1.07 | **0.94** | **−5.5** | **−4.5** |

  - The log-trained model overfits the strategies' probe distribution (its sweep loss grows with training): the
    off-policy problem measured directly. The hand model is often confidently wrong on random probes.
  - Small test set (8 episodes); retrain when the sweeps are complete. Model `models/probe_likelihood_v2_both_partial.npz`;
    queued `scripts/queue_v2_belief.sh` after A6/B13: A7 / B14 = A6 / B13 with the v2 model.
- **A5 / B12 so far (learned + distance-prior correction):** A5 10/10, 9/10 (miss: centering left the block, 3rd time);
  B12 9/10, 10/10 (miss −5,0: belief locked on the mirror spot (−5.2, −0.2) after grasp drift made flat probes read
  −0.5 mm; B12 has no height tracking and the learned model leans on tip height).
  - **Contact time ~2–3× shorter:** A5 32.5 / ~20 s per repeat vs A2 51.7 / 66.2 s, A3 63.4 s; B12 ~34 s (successes) vs
    B8 58.1 s, B10 59.8 s. The correction turns the learned belief from a loss (A4 27/30, B11 26/30) into a speed gain.
  - Centering bound now required (cost one run each in B9, A4, A5). Calibration-touch gate widened 1.5 → 2.5 mm (sweep
    episode w0_e035 read +1.56 mm with a deep grasp + tilt and fell back to probe 0).
  - Queued `scripts/queue_combined.sh` after A5/B12: A6 / B13 = learned (rcorr) + `--track-height 5` +
    `--centering-bound 0.008` (combined deployment candidate).
- **A4 / B11 final (learned likelihood v1, no distance correction):** A4 plain probe **27/30** (9 / 9 / 9; vs A2 / A3
  29/30), B11 GPU entry + lateral centering **26/30** (8 / 9 / 9; vs B8 28/30, B10 29/30).
  - **Negative in closed loop despite the offline gain** (belief error 2.83 → 1.96 mm in replay). B11's misses are at
    moderate offsets every centering setup had passed (−3,0, −4,2, −3,−2) and a −5,0 that ended 11 mm off: the belief
    walks away from the hole and becomes confidently wrong (B11 rep1 −3,0: std 0.69 mm at (−3.9, 5.4), hole at (3, 0)).
  - Mechanism: the distance prior of the strategy-chosen training probes (above); the replay shares it. A5 / B12 test
    the corrected model.
- **A4 rep1 (learned v1): 9/10, ±5 mm both OK; the miss shows the off-policy bias (user's point) in closed loop.** On 0,4
  the belief walked to +1.5 mm y while the hole was at −4, then a centering push left the block (TCP 13 mm, dropped 3.6
  mm, counted as "in the hole"; caught by the xy check).
  - Not the force bias: a constant per-run lateral bias up to 1 N barely moves the offline replay (2.00 vs 1.96 mm);
    `--force-debias` (median of recent flat lateral readings) even worsens it (2.5 mm). Kept as an option, off.
  - **Mechanism:** the contrastive logit is log p(meas | rel) + log p_pos(r) / p_neg(r). Training positives sit where the
    strategies probed (r histogram peaks at 4–5 mm), so a flat reading favoured holes ~4.5 mm away and fell off beyond
    (−1.1 at 8 mm, −2.6 at 12 mm): every probe pulls mass onto a ring around itself, the belief chases its own probes.
    The replay shares the bias, so it could not show this.
  - **Fix v1-rcorr** (`scripts/rprior_correction.py`, table in the model file, applied by `ProbeLikelihood`): subtract the
    smoothed histogram log ratio. Flat reading now flat beyond ~3 mm (−0.1 to −0.6). Side finding: a 1 N push toward the
    hole barely changes the likelihood: the lateral signal (0.17 N mean near the hole vs 0.6–0.9 N noise) is too weak in
    this data; the offline gain is the tip-height model. The sweeps sample chamfer contacts on purpose.
  - `--centering-bound` (stop centering / reject an "in the hole" drop beyond N m from the estimate) added, off.
  - Queued `scripts/queue_rcorr_belief.sh` after A4/B11: A5 / B12 = A4 / B11 + the correction only.
- **Better data than replayed strategy probes (user):** logged probes sit where the benchmark strategies went (75 %
  at 2–6 mm, 6 % within 1 mm), so training and the replay evaluation share that bias, and a closed-loop learned
  belief will probe elsewhere. Plan: (A) randomized probe sweeps, (B) on-policy rounds with the learned belief
  (only the likelihood is learned, labels exact: unlike the failed selector DAgger), (C) evaluation on held-out sweeps +
  closed loop at random offsets, later a small real-robot sweep on a fixture.
  - (A) `peg_insert_demo.py --collect N` (one grasp, calibration touch, N probes sampled around the true hole: r 0–9 mm,
    half in the 2–6 mm chamfer band; random hold depth 0.5–2 mm and settle 0.2–0.6 s; no insertion) and
    `scripts/collect_probes.sh` (per episode: friction U(0.5, 1), hole tilt 0–1.5° in 1/3, grasp dx/dz ±1 mm, and the
    controller's torque-sensor model: noise U(0.02, 0.12) Nm, joint offsets U(±0.3) Nm, observer gain U(20, 40), via a
    per-episode controller YAML). `demo_peg.sh` now honours `CONTROLLER_CONFIG`. No clearance knob (fixed USD asset).
  - Running: 2 workers × 40 episodes × 40 probes on cores 0–15 (~3200 probes, ~6–8 min per episode),
    `~/ci_mpc_runs/likelihood/sweeps`.
  - **Memory incident 21:53:** with B10's 3 Isaac instances + 3 GPU servers, the 2 collection workers pushed RAM to
    2 GB available and swap full (each Isaac instance ~6 GB RSS, not 3–4). Collection worker 1 stopped by PID (its
    episode reruns on restart: the script skips episodes with a res.json); worker 0 continues. Restart worker 1 when
    the benchmark queues are done (`WORKERS=2 scripts/collect_probes.sh ~/ci_mpc_runs/likelihood/sweeps 40`).
- **Centering can push the peg off the block (B9 rep3 0,4):** a misread push drove centering 9.6 mm to y = 14.2 mm, past the
  face edge (12.5 mm); the peg dropped 4.3 mm, counted as "in the hole" and was pushed down beside the block (caught by
  the new xy success check). Centering has no travel bound (60 × 0.4 mm). 41 of 825 logged centering moves went > 4 mm,
  some of them successful (B8 rep2 −5,0: 9.9 mm), so not a hard cap. To do: stop centering (and reject an "in the hole"
  drop) when the TCP leaves ~8 mm around the estimate (the belief grid is ±6 mm).
- **Found:** the colcon install of `ci_mpc_planner` is from 2026-10-23 and older than the source (`peg_hole_3d.py`
  differs, newer modules missing). The demo imports the install; not rebuilt mid-benchmark. To do: rebuild after the
  queues and check the D1 numbers do not move.

### 2026-10-25 (morning): power cut, B2 -> B3 -> H3_fix chain restarted
- The machine lost power at ~15:18 on 2026-10-24, during B2 repeat 1 (6 of 10 offsets started, 1 finished). B3 and
  the H3 rerun had not started. The partial B2 is kept in `~/ci_mpc_runs/weekend/B2_interrupted_20261024`.
- Restarted 08:46 with the same scripts: `rerun_track_b.sh` (B2, 3 repeats), then `track_b3_refine.sh` (B3), then
  `run_h3_fix.sh` (H3 with the entry-plane fix).
- **Restart bug fixed:** the drivers did not create `$OUT`. With the directory missing, every repeat failed at once
  and the driver still wrote "B2 done" / "B3 done", which released the next job in the chain. Both drivers now run
  `mkdir -p "$OUT"`. The early H3 waiter was killed before it started.
- **B2 result (probe + GPU entry, belief fix, no calibration fix): 22/30 (73 %)**, per repeat 6 / 7 / 9 of 10.
  Before the belief fix: 4/10 (B repeat 1). Plain probe (same calibration bug): 24/30.

  | B2, 0,0 excluded | success |
  |---|---|
  | grasp height calibrated on probe 0 | **15/16 (94 %)** |
  | not calibrated | **4/11 (36 %)** |

  - 7 of B2's 8 failures are uncalibrated runs; all failures but one end 1.9–9.9 mm off with the belief frozen.
  - So the belief fix works, and the GPU entry is about level with plain probe on equal footing (both ~93 % when
    calibrated). The calibration bug dominates both; A2/B4/B5 measure them with it fixed.
- **Grasp-height calibration bug (found 2026-10-25 in B2), affects every probe run on the Factory peg.**
  - Probe 0 calibrates the grasp height only if its lateral force is < 1.5 N. On many runs the press reads 1.5–2.6 N
    laterally on the flat face, the calibration is skipped, every hypothesis shows a gap, and the belief stops moving
    (B2 rep2 3,0: belief frozen at [2.08, −1.08] mm, std 5.55, for probes 5–19; ended 7.4 mm off).
  - Success vs calibration (0,0 excluded): plain probe A **14/15 calibrated vs 7/12 not** (5 of its 6 failures);
    B2 so far 5/6 vs 1/5.
  - **Fix (staged as `peg_insert_demo.next.py`, swapped in after B2):** a dedicated calibration touch on the top face
    14.5 mm from the estimate along a diagonal (hole R + chamfer + peg half width + 5 mm error; block 20 mm half
    wide), before probing. `--calib-touch` (default 0.0145; off with `--geo`, so gear / AutoMate are unchanged).
  - **Calibration touch, first try (14.5 mm) failed the gate (2/3):** the Factory hole's top face is a 25 mm square
  (12.5 mm half width) on a 40 mm base plate; the 20 mm I assumed was the plate. On −3,−2 the touch went past the
  face edge (tip −8.3 mm, no force) and the peg later slid down the block's side. That run also scored "success"
  20 mm off: success only checked depth.
  - **v2:** touch at 9.5 mm on the diagonal. The peg is held upright, so its tip sits at face height whenever part of
    its footprint is on the flat face (centre 2–16 mm from the hole); 9.5 mm keeps that for errors up to 5.4 mm.
    No lateral-force gate on the touch; probe 0 calibration stays as the fallback if the touch fails.
  - Success now also needs xy error < 1.5 mm. Of 119 earlier successes, none is affected (only this one, 20 mm).
- New queue `scripts/queue_calib_fix.sh` replaces B3 and the H3 waiter: gate on 3 offsets (abort unless 3/3
    calibrate), then A2 (plain probe), B4 (GPU entry), B5 (refine −1) interleaved per repeat, 3 repeats, then H3_fix.
  - The 24/30 baseline and B2 both carry this bug; compare B4/B5 against A2, not against 24/30.

### 2026-10-24 (midday): sample, then QP-refine (user request)
- **A2 rep1 (plain probe, calibration touch): 10/10**, every run calibrated (old A: 8/10 best repeat).
- **B4 rep1 early: ±5 mm both fail although calibrated (A2: both OK).** Mechanism: a lateral force > 1.2 N on the flat
  face counts as "engaged" (~22 % of flat probes in A2 and B4). Plain probe then only centers; the GPU entry runs a
  full MPC phase and its one belief update narrows the belief (std 1.75 mm) around the start, so the search never
  reaches the hole 5 mm away (A2's belief stays ~5.3 mm wide and walks out to it).
  - Option `--engage-lateral` (default 1.2 N, unchanged). Queued `scripts/queue_engage_sink.sh`: B6 (GPU) and B7
    (refine) with `--engage-lateral inf` (tip sink only), after H3_fix; compare with B4 / B5.
- **A3 / B10 final (grasp-height tracking, `--track-height 5`):** A3 plain probe **29/30** (9 / 10 / 10; miss −5,0 out of
  probes, like A2), B10 GPU entry + lateral centering **29/30** (10 / 9 / 10; miss 5,0, belief flat, time out).
  - Plain probe: no change (A2 29/30). GPU entry: B8 28/30 → B10 29/30, ±5 mm 4/6 → 5/6: within noise, but the one
    drift-caused B8 failure (−5,0, flat face read as sunk) did not recur. Tracking is cheap and does not hurt: keep it on.
  - Every remaining miss at ±5 mm is search budget (25 probes / 150 s) with a wide belief: the target for the learned
    likelihood (A4/B11) and the probe-sweep model.
- **B8 / B9 final (`--lateral-centering`: a push centers, only a sink starts the GPU phase):** B8 GPU entry **28/30**
  (8 / 10 / 10; ±5 mm 4/6), B9 refine **27/30** (9 / 9 / 9; ±5 mm 4/6, plus 0,4 pushed off the block by centering).

  | method (calibration touch) | success | inside ±5 mm | ±5 mm |
  |---|---|---|---|
  | A2 plain probe | 29/30 | 24/24 | 5/6 |
  | B4 / B5 push → GPU | 22 / 16 of 30 | 22 / 15 of 24 | 0 / 1 of 6 |
  | B6 / B7 push ignored | 26/29 / 26/30 | 24 / 24 | 2/5 / 2/6 |
  | **B8 / B9 push → centering** | **28/30 / 27/30** | 24 / 23 | **4/6 / 4/6** |

  - Using the push for centering closes most of the gap to plain probe; the GPU entries now tie it within noise
    (Wilson intervals overlap widely), but do not beat it. The open ±5 mm misses are search budget and grasp drift.
- **Grasp-height drift (found in B8 rep1 −5,0):** the flat-face tip reading creeps down ~0.005–0.011 mm per probe
  (median per method), likely the peg slipping in the fingers under the ~5 N presses. On long searches it reaches the
  −0.3 mm sink threshold (last probes ≤ −0.3 mm: A2 1/15, B6 4/17, B7 5/18 long runs); in B8 −5,0 the flat face then
  read as sunk and started GPU phases at probes 23–24, far from the hole.
  - Option `--track-height N` (off by default): the grasp offset becomes the median raw tip height of the last N
    flat-face probes (seeded with the calibration), so sink checks and belief updates follow the creep.
  - Queued `scripts/queue_track_height.sh` after B8/B9: A3 (plain probe, vs A2) and B10 (B8 + tracking), N = 5.
- **B6 / B7 final (sink-only engagement, `--engage-lateral inf`):** B6 GPU entry **26/29** (one setup failure
  excluded: B6 rep2 5,0, the arm never moved, TCP 310 mm off after 12 s; the only such run today), B7 refine **26/30**.

  | method (calibration touch) | success | inside ±5 mm (24 runs) | ±5 mm |
  |---|---|---|---|
  | A2 plain probe | **29/30** | 24/24 | 5/6 |
  | B4 GPU entry, push → GPU | 22/30 | 22/24 | 0/6 |
  | B5 refine, push → GPU | 16/30 | 15/24 | 1/6 |
  | B6 GPU entry, sink only | 26/29 | 24/24 | 2/5 |
  | B7 refine, sink only | 26/30 | 24/24 | 2/6 |

  - **Removing push → GPU fixes everything inside ±5 mm** (both entries 24/24, refine from 15/24). Refine's B5 deficit was
    entirely this trigger.
  - **±5 mm stays weak (2/5–2/6 vs plain probe 5/6):** ignoring the push loses plain probe's centering cue; the runs end
    out of probes (B6) or out of time (B7 rep2) with the belief wide. B8/B9 (`--lateral-centering`) test using it.
- **B6 rep1 (sink-only engagement): ±5 mm still fail, a different way.** No false GPU phases (0–1 per run) and only
  92–96 s used, but all 25 probes spent with the belief wide (std ~5.9 mm); −5,0 found the hole on probe 24.
  - Mechanism: the lateral push is the cue. In plain probe it triggers centering, which follows the chamfer push toward
    the hole; B4 turned it into a GPU phase (harmful), B6 ignores it (lost).
  - Option `--lateral-centering` (off by default): with `--entry gpu`, a push without tip sink centers as plain probe
    does; only a sink starts the GPU phase. Queued `scripts/queue_lateral_centering.sh`: B8 (GPU) and B9 (refine),
    after B6/B7.
- **H3 rerun (entry-plane fix, same 12 assemblies and offsets): spiral 7/12, probe 4/12, probe + GPU 4/12**
  (run 1: 6 / 5 / 5). `~/ci_mpc_runs/weekend/H3_fix.log`.
  - 00700, the setup artifact, now works: spiral and GPU succeed (probe still fails 3.1 mm short).
  - **Outcomes are not reproducible run to run:** 9 of 36 cells flipped, only 2 explained by the fix (00700). The 7
    others (e.g. 00021 probe, 00028 / 00499 / 00652 GPU, 00301 / 00319 spiral) flipped with the same assembly, offset and
    code. With 12 assemblies × 1 run, the H3 strategy differences (±1–3 of 12) are within this noise.
  - The calibration touch is off here (`--geo`); probe 0 calibrated in 11/12 probe runs (+0.56 to +0.80 mm). No run was
    rejected by the new xy < 1.5 mm check.
  - Conclusion stays: on non-round AutoMate parts the assembly decides, not the strategy; spiral is at least as good.
- **A2 / B4 / B5 final (calibration touch, 3 × 10 offsets, interleaved):**

  | method | success | Wilson 95 % | ±5 mm | 3,3 / −4,2 / 0,4 |
  |---|---|---|---|---|
  | A2 plain probe | **29/30** | 83–99 % | 5/6 | 9/9 |
  | B4 GPU entry | 22/30 | 56–86 % | 0/6 | 7/9 |
  | B5 refine −1 | 16/30 | 36–70 % | 1/6 | 1/9 |
  | (old A, uncalibrated) | 24/30 | 63–90 % | – | – |

  - **The calibration touch is the win: plain probe 24/30 → 29/30.** Its one miss (−5,0) ran out of probes/time with a
    wide belief (search speed, not belief error).
  - **GPU entries are worse than plain probe in Isaac**, B5 worse than B4. Failures are the far offsets; mechanism (see
    above): flat-face lateral pushes start GPU phases, the per-phase belief update collapses the belief near the start,
    the 150 s budget runs out. Refine spends more time per phase. B6/B7 (sink-only engagement) test this next.
- **Repeat 1 with the calibration touch (all runs calibrated):** A2 plain probe **10/10**, B4 GPU entry **7/10**
  (fails ±5,0 and 3,3), B5 refine −1 **5/10** (fails ±5,0, 0,4, 3,3, −4,2).
  - Every GPU-entry failure checked shows the false-engagement pattern: 3–9 GPU phases per run, mostly started on the
    flat face by > 1.2 N lateral force; the belief collapses (std 0.87–1.75 mm) near the start; the run hits the
    150 s budget. Refine is worse than the sampler because each phase is slower and it runs more of them.
  - The offline refine gain (30/30, p90 3.7 N) does not carry over to Isaac while flat-face pushes count as
    engagement. B6/B7 test sink-only engagement.
- **Idea:** the GPU sampler picks the mode (best sampled sequence); one 3D C3 solve warm-started from it refines
  the commands inside that mode.
  - Code: `ci_mpc_planner/refine_mpc.py` (`SampleRefineMPC`), `sampled_teacher_eval.py --policy refine
    --refine-margin m`.
  - The refined plan is used only if its score in the sampler's own rollout is ≥ the sample's + m.
- **Fair 30 starts, margin 0:** 30/30, steps median 14, peak median 2.56 N, **p90 5.36 N**, max 6.29 N; C3 used on
  8 % of steps. The sampler alone: 30/30, 14, 2.38 / 5.36 / 7.55 N.
  - **No change in the tail.** The gate makes C3 beat the sample on the cost the sampler already maximizes, so it
    rarely wins. That cost's force term did not move the tail before either (w_force 2.0: p90 5.42 N).
  - Lower margins let C3's own (force-regularized) objective decide more often.
- **Margin sweep** (fair 30 starts, sampler seed = start seed; `~/ci_mpc_runs/refine/fair_m*`):

  | margin | entered | steps median | peak median | **p90** | max | C3 used |
  |---|---|---|---|---|---|---|
  | sampler only | 30/30 | 14 | 2.38 N | 5.36 N | 7.55 N | 0 |
  | 0 | 30/30 | 14 | 2.56 N | 5.36 N | 6.29 N | 0.09 |
  | −0.25 | 30/30 | 13 | 2.48 N | 3.97 N | 6.44 N | 0.27 |
  | −0.5 | 30/30 | 15 | 2.04 N | 3.81 N | 5.77 N | 0.51 |
  | **−1** | **30/30** | 14 | **2.01 N** | **3.71 N** | 6.42 N | 0.78 |
  | −2 | 23/30 | 26 | 1.36 N | 3.46 N | 5.36 N | 0.97 |
  | always C3 | 4/30 | 34 | 2.10 N | 6.37 N | 11.93 N | 1.00 |

  - **First policy with 30/30 and p90 under the 4 N gate.** The non-monotone optimum is at −0.5 to −1.
  - **Mechanism:** a division of labour. The sampler picks the mode, which prevents C3's mode failures (C3 alone
    enters 4/30). C3's force-regularized QP smooths the commands inside that mode, cutting the force tail.
  - Below −1, C3 overrides even good samples and gets stuck again (−2: 23/30).
  - **The max is the start transient (verified):** the run reproduces exactly (p90 3.71 N), and the two largest
    peaks (6.42 / 5.65 N) both come at step 1 (10/30 episodes peak there).
    - Likely mechanism: the eval's engaging press preloads ~5 N (4 mm × 500 N/m + 3 N ff) before the policy
      acts, so step 1 reads the eval setup, not policy behaviour.
    - The largest mid-episode peak is 4.31 N (step 5). The eval now logs the peak step.
- **Sampler-seed check** (same 30 starts; sampler seed offsets 0 / 1 / 2; all 30/30):

  | policy | p90 per seed | mean p90 | mean peak median | steps median |
  |---|---|---|---|---|
  | sampler only | 5.36 / 5.38 / 4.71 N | 5.15 N | 2.30 N | 13–14 |
  | refine −0.5 | 3.81 / 4.21 / 3.87 N | 3.96 N | 2.09 N | 14–15 |
  | **refine −1** | **3.71 / 3.32 / 3.60 N** | **3.54 N** | **1.89 N** | 14–15 |

  Margin −1 is chosen: p90 is 31 % lower on every seed and always under 4 N, for about one extra step.
  Next: H4 (held out) with margin −1, then Isaac (the GPU server needs the refiner).
- **H4 (held out) for refine −1** (one sampler seed; `~/ci_mpc_runs/weekend/H4_refine/summary.txt`):

  | condition | heuristic | sampler | refine | p90 heur / sampler / refine | peak median sampler → refine |
  |---|---|---|---|---|---|
  | mu 0.5 | 30/30 | 30/30 | 30/30 | 2.80 / 2.75 / **2.28** N | 2.47 → **1.46** N |
  | mu 1.0 | 10/30 | 30/30 | 30/30 | 6.51 / 6.57 / **5.03** N | 3.90 → **2.13** N |
  | R 4.4 | 7/30 | 30/30 | 30/30 | 4.94 / 5.14 / 5.01 N | 2.29 → **1.89** N |
  | R 4.6 | 28/30 | 30/30 | 30/30 | 5.47 / **3.74** / 5.07 N | 2.14 → **1.86** N |
  | stiction ×0.5 | 30/30 | 30/30 | 30/30 | 3.01 / 3.79 / 3.95 N | 2.98 → 3.31 N |
  | stiction ×1.5 | 0/30 | 0/30 | 0/30 | no contact (degenerate) | – |

  - **Typical force transfers, the tail does not.** Success is unchanged and the median peak is lower in 4/5
    conditions (up to −45 %).
  - The held-out p90 averages 4.27 N for refine vs 4.40 N for the sampler (dev set: −31 %). Refine is better in 2,
    equal in 1, worse in 2.
  - Likely reasons: the margin was chosen on the dev starts (selection), and one sampler seed moves p90 by about
    ±0.6 N, so held-out p90 differences are mostly within noise.
  - The honest claim: refine lowers typical contact force robustly; the force tail is unproven.
- **ICNN cost-to-go (user's idea 2): negative** (`ci_mpc_planner/icnn.py`, `scripts/icnn_data.py`,
  `scripts/train_icnn.py`).
  - Setup: a PICNN convex in a continuous version of the sampler's candidate family (lateral step, press depth,
    tilt). Trained on 20000 engaged GPU-plant states × 64 actions, scored exactly like a sampler candidate.
  - Fit: validation MSE 0.010 (normalized); picking the lowest predicted cost among the 64 gives 0.14 mm regret
    (random action 0.45 mm).
  - **Alone:** 0/30, stuck 0.5–1 mm down the chamfer. Diagnosis at a stuck state:
    - the lateral direction is right (toward the hole);
    - the press is the box minimum (−1 mm, a lift), while the true best of 2048 actions is a ~4 mm press
      (true score −0.72 vs −0.28);
    - the true cost is non-convex in press depth (a light press jams and pays force; a deep press gains depth),
      so the convex fit puts its minimum on a box edge. Within-state correlation predicted vs true: 0.66–0.71.
  - **As the refiner behind the sampler** (box ±0.2 mm / ±1 mm press / ±5 mrad, margin −1): 28/30, p90 5.35 N,
    worse than the sampler alone.
    - Mechanism: it approximates the very score the sampler maximizes exactly, so a negative margin only lets
      it replace good samples with worse ones.
    - C3 refine works for a different reason: its own force-regularized, physics-constrained objective.
  - Conclusion: a learned convex surrogate of the same cost cannot beat exact sampling of it. Its only possible
    gain is speed, at the sampler's quality, which it does not reach.
- **H3 (held out, Isaac AutoMate; 12 assemblies × 1 random 1–4 mm error): spiral 6/12, probe 5/12, probe + GPU
  5/12; 0 grasp failures.**
  - All three succeed on 00016, 00021, 00499, 00652 and all fail on 00319, 00388, 00700, 01041.
  - Mixed: 00028 (GPU only), 00211 and 00301 (spiral only), 00638 (probe only).
  - **Setup bug found (00700 and, milder, all 12): run 1 does not count as a clean result.**
    - The scene's socket opening was the plug's seated bottom + the AutoMate disassembly distance. That lies 1.1–2.0
      mm above the socket's real top face around the hole, and 5.1 mm on 00700.
    - On 00700 the plug therefore "engaged" on the top face (−4.5 mm vs the opening), and no strategy searched.
      Its real entry depth is only 2.9 mm, below the demo's fixed 3 mm "in the hole" threshold.
    - Fix: the entry plane is now the socket's top face around the hole (`info()["entry"]`).
      `peg_insert_demo.py` uses `--engage` everywhere: still 3 mm by default; `demo_automate.sh` passes
      min(3 mm, entry / 2).
    - Dev check on 00015 (2,1 mm): contact on the top face (+0.6 mm), spiral search 22.8 s, seated 0.11 mm.
    - **H3 rerun queued after B3** (`~/ci_mpc_runs/weekend/H3_fix`); the table below is run 1.
  - Most other failures never entered (depth error ≈ the full travel). Their 4–9 mm xy errors are probably the
    plug falling over after release, so they say little about the search.
  - **Mechanism:** on non-round shapes the outcome depends mainly on the assembly, not the strategy. The
    round-peg contact model behind probe / GPU gives no edge, and the search has no yaw (as in H2).
  - Table: `~/ci_mpc_runs/weekend/H3/driver.log`.
- **H2 (held out, Isaac gear mesh) done:**

  | condition | spiral | probe | probe + GPU entry |
  |---|---|---|---|
  | nominal (5 random 1–4 mm errors) | 1/5 | 3/5 | 2/5 |
  | gear 1° off the meshing yaw | 0/3 | 0/3 | – |
  | gear 3° off | 0/3 | 0/3 | – |

  - **Main failure: tooth-on-tooth.** The gear is centred on the shaft axis (xy error ~0.25 mm) but stops 9–12 mm
    above the seat, the height where the 2° drop test jammed.
  - Even 1° fails, although it is inside the drop test's tolerance; the search motion probably adds rotation
    (gear yaw at the stall is not logged: unverified).
  - The rest are misses of the shaft at 3–4 mm errors.
  - **Mechanism:** our strategies find the shaft but never command rotation about it (the 5-D command has no
    yaw). A gear task needs a yaw search or compliance, e.g. a small yaw dither while pressing, or low rotational
    stiffness about z.
  - The GPU entry does not help here (2/5 vs 3/5). Its contact model is a round peg, so it has no notion of the
    teeth.
- **H1 (held out, Isaac; 5 conditions × 3 random 1–4 mm errors): probe 14/15, spiral 7/15.**
  - Probe per condition: friction 0.5 3/3, friction 1.0 2/3, grasp offset 3/3, hole elsewhere 3/3, hole tilt
    2° 3/3.
  - Spiral per condition: 2/3, 0/3, 1/3, 3/3, 1/3.
  - Probing generalizes to conditions it was never tuned on. Its only miss is at high friction, where the
    offline H4 heuristic also broke down.
- **Infra mistakes:**
  - 9 parallel PyTorch eval processes (~1.3 GB each) next to H1's 4 Isaac instances brought free memory down to
    1.0 GB. No OOM, but from now on at most 4 PyTorch processes run while Isaac is up.
  - A 7 s ICNN smoke test ran pinned to cores 0–1 (H1's half) by mistake.
  - argparse reads `--refine-margin -1e9` as a flag: use `--refine-margin=-1e9`.

### 2026-10-24 (midday): Track B (GPU MPC entry in Isaac) 4/10, a belief bug; AlphaNIST lever 2 negative
- **Track B repeat 1:** probe `--entry gpu` 4/10, vs plain probe 24/30. All 6 failures end 2.7–8.7 mm off.
  - **Mechanism (bug):** the GPU phase called `belief.update` on every MPC step (up to 80 per engagement).
    Correlated measurements taken while the peg moves counted as independent, so the belief collapsed to std
    0.02 mm on a wrong spot after the first engagement, and the MPC chased each false peak.
  - Plain probe updates once per probe, and its belief stays wide (std ~5.2 mm) until the peg drops.
  - Contributing: lateral force > 1.2 N counts as "engaged", so the GPU phase can start on the flat top face.
  - **Fix:** one update per engagement. Prepared and swapped in atomically when phase 3 starts, so repeats 2–3
    still run the code they started with. Clean rerun queued: `scripts/rerun_track_b.sh` (B2, 3 repeats) after
    H3. The offline 30/30 result is unaffected (no belief offline).
- **Lever 2, binary labels** (`scripts/relabel_binary.py`): same 3249 SGS states, labels "option, then the
  heuristic for up to 20 steps, enters 2 mm without exceeding 6 N"; 2722 kept.

  | labels | entered, seed 0 / 1 / 2 (of 30) | peak median |
  |---|---|---|
  | dense scores | 17 / 19 / 16 | 2.32–2.39 N |
  | binary, heuristic continuation | **3 / 4 / 4** | 0.69–2.17 N |

  - **Mechanism:** a label/deployment mismatch. ~8.5 of 10 options "enter" because the heuristic continuation does
    the work, and the force tie-break then prefers the lightest-contact option.
  - In closed loop no heuristic follows: the selector repeats that light option and never engages (median peak as
    low as 0.69 N).
- **Lever 2 follow-ups (same states, 3 seeds each):**

  | labels | entered (of 30) | peak median |
  |---|---|---|
  | binary, on-policy continuation (`sel_r0`) | 2 / 3 / 5 | 0.29–1.17 N |
  | the same, no force tie-break (pure success) | 2 / 7 / 8 | 0.29–2.24 N |

  - **Lever 2 is negative in all variants.** The tie-break is not the main cause; the label structure is.
  - A binary label says "this option once, then a fixed continuation, enters". About 8 of 10 options pass in most
    states, so the target is nearly uniform: it does not say which option to commit to step after step, while
    dense scores rank options by progress.
  - AlphaNIST's binary reward works because RL keeps re-estimating the closed-loop value under the current
    policy; one-step supervised labels are no analogue of that.
  - The selector line stays below the heuristic (best 19/30 vs 22/30). Sample-then-refine (above) is the stronger
    use of the same idea (choose the mode, then a convex solve).

### 2026-10-24 (late morning): AlphaNIST lever 1, success-guided starts for the selector: no gain
- **Setup:**
  - `ci_mpc_planner/start_cache.py`: 3 hole-error magnitude bins (0.3 / 0.8 / 1.3 / 1.8 mm, the fair eval's range)
    × 8 directions, weight (1 − Beta(1,1) posterior success) + 0.1.
  - Snapshots every 10 steps of earlier rollouts form a second pool (p_snap 0.3, the hardest 400 kept).
  - `selector_dagger.py --cache` / `--no-label`, `scripts/start_cache_update.py`, `scripts/sgs_round.sh`. Data in
    `~/ci_mpc_runs/selector/` (the earlier DAgger data was copied there from /tmp).
- **Only lever changed: the start distribution.** Same budget and settings as the old round 1: 16 × 5 episodes,
  β 0.5, rolled out with `sel_r0`, trained on r0 + this round, tau 0.3.
- **Pre-pass** (`sel_r0` alone, 96 episodes): success 0.75 / 0.69 / 0.48 by magnitude bin; 341 snapshots, mean
  success 0.55. The round drew 51 bin and 29 snapshot starts.
- **Baseline reproduces exactly:** `sel_r1` re-evaluates at 19/30, 2.41 / 4.18 N.
- **Result (fair 30 starts):**

  | training data | entered by training seed 0 / 1 / 2 / 3 | mean |
  |---|---|---|
  | r0 + r1 (uniform starts) | 19 / 19 / 18 / 19 | **18.75** |
  | r0 + SGS round | 16 / 19 / 14 / 20 | 17.25 |

  - Seed 0 also got a worse force tail: p90 6.92 N vs 4.18 N.
  - Validation regret across the 4 seeds: 0.16–0.54 with SGS data vs 0.32–0.37 for r0 + r1.
  - Neither beats the heuristic (22/30).
- **Mechanism (likely):** the starts are not the bottleneck; the labels are. The dense 4-step score is
  near-tied or misleading in hard states (jams, edge contact), so more such states add label noise, not signal.
  Training gets less stable (regret spread), and the mean does not move.
- **Binary-label check on 160 of these states** (each option, then the heuristic or `sel_r0` for 20 steps;
  entered = tip 2 mm in; force gate 6 N):
  - Options disagree in only 29–33 % of states; in 19–27 % no option enters.
  - Where any option enters, the dense-score best already enters 93–95 % of the time (the heuristic option
    65–75 %).
  - So binary labels mainly widen the target to "any of the ~8 entering options". That may be easier to learn
    than the dense argmax (top-1 only 0.3–0.5), but it cannot add much ranking information. Full test running
    (dense vs binary on the same 3249 states, 3 seeds each).

### 2026-10-24: AlphaNIST (NVIDIA, arXiv 2610.13354) checked, not adopted
- Sim-only RL from scratch, binary reward, one policy for all 20 NIST board tasks (98.2 % train success), up to
  256k envs (4k per GPU), point-cloud observations, joint-position targets at 25 Hz. No code or weights, no
  sim-to-real, no training time given.
- Not usable directly: the compute is ~64 GPUs (we have one shared RTX 4080 and 31 GB RAM), it skips our
  MPC → impedance stack, and it replaces CI-MPC instead of helping it.
- Ideas worth taking: success-guided sampling of start states (amortized-C3 / DAgger starts), and the finding
  that dense shaping rewards scored lower than binary ones.
- A cheaper RL baseline is already installed: Isaac Lab `contrib/factory` and `contrib/forge` (peg insert,
  gear mesh, nut thread; FORGE uses force feedback). Not run yet.

### 2026-10-24 (morning): weekend runs lost to an OOM, restarted; gear-mesh scene (H2)
- **OOM, 2026-10-23 18:52.** Every weekend job died at once, and nothing ran overnight.
  - The cause: 8 Isaac instances (Track A and Track B, 4 parallel each), plus the GPU MPC servers, the offline H4 and
    a browser, on 31 GB of RAM. The kernel OOM-killer then took the user session.
  - Kept: Track A repeat 1 (probe 8/10, spiral 3/10), the H4 mu0.5 lines and 2 bench_gpu runs (both inserted).
  - Fix: `scripts/run_weekend.sh` runs the phases one after another (A reps 2–3 together with H4, then B with
    3 repeats × 10 offsets at 3 parallel, then H1), started with `setsid nohup`.
  - Also, `peg_benchmark.sh` no longer starts an Isaac instance while `MemAvailable` < `MIN_MEM_GB` (7), and
    `repeat_benchmark.sh` takes `START=` to resume.
- **Track A done (D1 Isaac benchmark, 3 repeats × 10 offsets, cores 0–15):**
  - **probe 24/30 (80 %, Wilson 95 % CI 63–90 %)**, spiral **7/30 (23 %, CI 12–41 %)**. The intervals do not
    overlap, so probing is the better baseline beyond noise.
  - Per repeat, probe went 8 / 9 / 7 and spiral 3 / 2 / 2.
  - Probe is 3/3 at every offset ≤ 3 mm except (3, 3); its failures are at 3.6–5 mm. Successes there are slow
    (41–109 s median contact phase vs 3–9 s near 0).
  - Spiral fails even at 0,0 once (2/3) and is 0/3 at four offsets.
  - Table: `~/ci_mpc_runs/weekend/A/summary.md`.
- **H2 gear mesh** (`scripts/isaac/gear_scene.py`, `GEAR=1`, `GEAR_DROP_TEST=1`): Factory gear base plus the
  small and large gears (kinematic); the medium gear lies free on the table. SDF collision is already in the assets.
  - Measured geometry: shaft r 4.75 mm, top at z 25 mm (0.5 mm chamfer); bore r 5.00 mm, so 0.25 mm radial clearance;
    20 mm travel to seated. Teeth: medium 40, small 20, large 60, with no tooth chamfer.
  - **The asset frame is not in mesh at yaw 0:** tooth on tooth, a dropped gear stuck 10 mm above the seat. At
    yaw +4.5° (half a pitch) it meshes, so `MESH_YAW` = 4.5.
  - Drop test at `MESH_YAW`: aligned seats 0.12 mm high; 0.2 mm xy offset seats 0.04 mm; **2° yaw error jams at
    10 mm**.
  - So H2 tests a DOF our peg strategies never use (the 5-D command has no yaw). The yaw tolerance is < 2°, and
    either the grasp yaw must be that good or a yaw search is needed.
  - Demo: `scripts/demo_gear.sh`, the peg demo with `--geo` set to the contact model for the bore on the shaft
    (also passed to the GPU MPC server), `--open-width 0.05` and `--grasp-depth 0.004`.
    - Grasp failures before that: a 30 mm opening landed the fingers on the 30 mm hub; grasping 10 mm below the top
      put the pads on the teeth (closed at 42 mm).
    - Smoke tests at 0 offset (setup only, nothing tuned): spiral 0.15 / 0.11 mm in 6.3 s; probe 0.11 / 0.05 mm;
      probe + GPU entry 0.12 / 0.10 mm (456 ms per decision).
  - `scripts/heldout_h2.sh` is queued; it starts after `run_weekend.sh`'s "all done". Conditions:
    - nominal: 5 random errors × spiral / probe / GPU
    - yaw 1° and 3°: 3 errors each × spiral / probe
- **H3 AutoMate** (`scripts/isaac/automate_scene.py`, `AUTOMATE=ID`, `scripts/demo_automate.sh ID`): all 100
  assemblies downloaded (65 MB, without the 15 MB demonstration trajectories) to `~/ci_mpc_assets/automate`.
  - The grasp comes from AutoMate's `plug_grasps.json` (TCP = hand − 103.4 mm); the travel comes from
    `disassembly_dist.json`.
  - Setup-only criteria: top-down grasp ≤ 40 mm wide, TCP ≥ 10 mm above the socket when seated, travel ≤ 40 mm.
    56/100 pass, and seed 31 drew 12: 00016 00021 00028 00211 00301 00319 00388 00499 00638 00652 00700 01041.
  - Setup fixes on dev assembly 00015 (not in the set):
    - The plug does not stand on its own, so it now starts **seated in a second (source) socket**.
    - The assets carry mass 0, so PhysX used ~3 g and the 20 N fingers sank into the SDF (closed to 5.3 mm on a
      10.2 mm head). Now mass 0.05 kg and contact offset 5 mm, as Isaac Lab sets them.
  - 00015 spiral at 0 offset: inserted, depth 0.03 mm, xy 0.28 mm, 6.8 s.
  - `scripts/heldout_h3.sh` is queued after H2: 12 assemblies × 1 random error (r 1–4 mm) × spiral / probe / GPU.
    Grasp failures are reported separately.
- **Memory, measured:** each Isaac instance takes **~6.2 GB** RSS (not 3–4 GB). 4 instances plus H4's 3 workers leave
  ~3 GB free, so dev runs go through a ≥ 9 GB guard.
- **H4 so far** (offline, 30 fair starts; true plant varied, the MPC keeps its nominal model):

  | condition | heuristic entered | GPU MPC entered | GPU peak p90 |
  |---|---|---|---|
  | mu 0.5 | 30/30 | 30/30 | 2.75 N |
  | mu 1.0 | **10/30** | **30/30** | 6.57 N (heuristic 6.51 N) |
  | R 4.4 (0.4 mm clearance) | **7/30** | **30/30** | 5.14 N |
  | R 4.6 | 28/30 | 30/30 | 3.74 N |
  | stiction ×0.5 | 30/30 | 30/30 | 3.79 N (heuristic 3.01 N) |
  | stiction ×1.5 | **0/30** | **0/30** | – (no contact) |

  - **Stiction ×1.5 is degenerate, but it is a real gap.** The eval's setup press (4 mm × 500 N/m + 3 N = 5.0 N) is
    below the true z stiction of 5.25 N, so the arm never moves and the tip stays 0.5 mm above the hole.
  - Neither policy adapts when commanded motion does not happen: no integrator, no stiction estimate. The MPC's
    nominal model predicts that small commands move the arm (it picks the heuristic candidate on all 60 steps).
  - The Isaac demo has `--stiction-ff 3` for this. Online stiction identification (from command vs measured motion)
    would be the fix. Not tuned here: H4 is held out.

  The GPU MPC holds 30/30 under every plant change tested; the heuristic falls apart with high friction and tight
  clearance. The force gate (p90 < 4 N) is missed under mu 1.0 and R 4.4 by both: more friction and tighter clearance
  need more force to slide in.

### 2026-10-23: daily summary
- **Stage 2, planar pushing (sim):** pusher-slider LTV MPC with a sticking contact: straight 20 cm 2.2–2.3 mm
  final, 90° arc 0.9–1.0 mm final (8 mm RMS), 10° start corrected to < 1° yaw. Open: the contact slides 9 mm
  along the face on arcs (sticking-only model) → stage 3.
- **Stacking and perception:** 3-cube tower from stage-1 MPC, 1.2–3.2 mm per level. New `ci_mpc_perception`
  (simulated Gemini 305 wrist camera, depth noise, box detector): tower top 1.7 mm off the base from camera
  detections. A GUI run failed (brighter faces → 19.6 mm detection error); fixed with depth-grown top faces,
  then GUI and headless agree (1.9 / 2.0 mm).
- **Factory 8 mm peg-in-hole benchmark (sim, SDF):** the hand-written search-and-insert succeeds at 0–1 mm hole
  error, fails at ≥ 2 mm (jamming, in-hand slip). This is the CI-MPC target.
- **External wrench estimate (momentum observer on the measured joint torques):** against a simulated wrist F/T
  sensor, error RMS 0.17 / 0.31 / 0.80 N in contact, up to 7 N briefly at impacts (bandwidth ~5 Hz). The PhysX
  contact report was misleading (2× the weight, no friction).
- **CI-MPC, planar model + C3+:** offline, localization alone fixes 2–5 mm, and C3 adds nothing on top. In Isaac the
  planar model is wrong in 3D (the filter converged to the wrong side), so offsets ≥ 3 mm still failed.
- **3D model + active probing:** exact axisymmetric hole SDF, grid belief, information-driven probes. Offline
  12/12 offsets up to 5 mm; in Isaac 7/10 first, then 4/4 on the failed ones after fixes (force-controlled 40 N
  grasp, grasp-height calibration, wrench tare, tolerances). 3D C3+ gives 2–3× lower contact forces
  (1.1–1.7 N vs 3.6–5.7 N), but only with a ~1.5 s rollout warm start per solve; the fast variants get stuck.
- **Amortized C3, negative result:** with randomized starts the single-C3 teacher entered only 8/80 episodes, and
  the MSE student 1/10. The **sampled teacher** (9 warm starts + heuristic, scored in a plant copy) enters 9/10
  with 1.4–2.35 N peak force (heuristic 8/10, 2.2–5.8 N) at 1–6 s/step. The option selector + DAgger reaches 8/10
  at 2.1–2.5 N and 0.2–0.5 s/step. Fair 30-start test (separate RNGs): heuristic 22/30 (peak median 2.80 N, p90
  4.96 N), selector round 1 19/30 (2.41 / 4.18 N), round 2 16/30 (2.33 / 2.75 N): lower forces, fewer entries;
  DAgger made it worse (validation regret 0.18 → 0.45). Learned amortization does not beat the heuristic yet.
- **Clean Isaac benchmark (pinned to cores 0–15):** probing 6/10, spiral (40 N grasp) 5/10, estimator (planar)
  2/10. Run-to-run variance is large (probing 4/4, 7/10, 6/10 in earlier runs), so repeated runs are planned.

### 2026-10-23 (night): sampled C3 teacher, option selector + DAgger (step 3, second attempt)
- **Sampled teacher** (`sampled_teacher.py`): per step, C3 from 9 warm starts (rollouts of different nominal
  command sequences: centering with a light / firm press, press only, ±x / ±y lateral, ±tilt) plus the heuristic,
  each executed 4 steps in a plant copy and scored (depth, centering, force above 3 N). Privileged (true hole).
  Same 10 random engaged starts:

  | policy | entered | steps | peak force | time / step |
  |---|---|---|---|---|
  | force-following heuristic | 8/10 | 14–58 | 2.2–5.8 N | 0.1 s |
  | single C3 (rollout warm start), data runs | 8/80 episodes | | | 1.5 s |
  | **sampled teacher** | **9/10** | 8–53 | **1.4–2.35 N** | 1–6 s |

  With randomized data (30 % perturbed commands) it entered 70/80.
- **Command regression student (MSE): 1/10 entered.** NumPy export verified identical to the torch model. The
  causes are the teacher's multimodal actions (≈40 % heuristic, otherwise C3 options; z spread 3.5 mm, MSE
  averages them, mostly losing contact), 1775 samples, and no DAgger.
- **Option selector** (`C3Selector`, `train_c3_selector.py`): MLP → logits over the 10 options, soft targets
  softmax(score / 0.3); at runtime only the chosen option runs (heuristic, or one C3 with its warm start, on the
  *estimated* hole). DAgger (`selector_dagger.py`): the teacher labels every visited state with all option scores.
  - round 0 (teacher drives): validation top-1 0.52, score regret 0.18 (always heuristic: 2.18). Closed loop
    8/10, peak 2.1–2.5 N, 0.2–0.5 s/step.
  - round 1 (β 0.5): 8/10, peak 2.2–2.4 N; still stuck at one start (picks the same C3 option 60 times, light
    contact).
  - Evaluations so far shared one RNG for starts and noise, so only the first episode per seed matched the
    heuristic's start → separate RNGs, 30 starts.
- **Infra:**
  - CPU split: teacher / DAgger workers `taskset` 16–31, Isaac + ROS 0–15. The first final benchmark ran next to 16
    unpinned workers; its ROS side lagged (contact phases 27 s instead of 3 s at 0,0).
  - The estimator baseline in that run: 2/10 (planar model, x only: expected on 2D offsets).
  - Clean pinned rerun of probe / spiral running.
  - A wait loop after a session restart used `pgrep -f` on a pattern in its own command line (never ends); stopped
    by PID, replaced by a file check.

### 2026-10-23 (later): CI-MPC step 3, amortized C3 (student) — stopped, teacher not good enough
- **Pipeline (kept, works):**
  - `scripts/c3_teacher_data.py`: teacher = 3D C3+ with the rollout warm start every solve; random engaged starts
    0.3–1.8 mm, estimate error σ 0.2 mm, 30 % perturbed commands (DART); 16 workers, 80 episodes, 4622 samples.
  - `scripts/train_c3_student.py`: PyTorch (Isaac venv; pytorch-patterns: seeds, train/eval modes, set_to_none,
    grad clipping, state-dict checkpoint) → .npz.
  - `ci_mpc_planner/c3_student.py`: NumPy inference, so the controller side needs no PyTorch.
- **Result (negative):**
  - **The teacher is not reliable once the starts are randomized:** it entered the bore (tip < −5 mm) in only 8 of
    80 episodes within 60 steps (median 35 steps). The rest stall on the chamfer at −0.4…−1.4 mm. The earlier "2 of
    2" were two hand-picked starts without perturbation or estimate error.
  - Its actions are noisy (the z command changes 0.47 mm step to step, mean |z| 1.1 mm: ADMM variability).
  - Student: best validation at epoch 40, then overfits; validation R² 0.36 / 0.39 / −0.35 / 0.29 / 0.41 (x, y,
    z, rx, ry); RMSE z 3 mm.
  - Imitating a teacher that mostly stalls cannot beat the heuristic, so it was not evaluated further.
- **What this says about the CI-MPC (steps 2–3):**
  - The 3D C3 yields lower contact forces (2–3×) when its ADMM converges to the right mode sequence.
  - It is too local and warm-start sensitive to be the reliable layer.
  - The reliable parts of the stack are the belief / probing (localization) and the force-limited centering.
  - Next options, if pursued:
    - a global mode-sequence search on top of C3 (MIQP over a few modes per contact, or sampling the warm starts),
      as C3+ does with sampled initial conditions;
    - a C++ C3 (the C3 papers' speed);
    - a student trained on a better teacher (e.g. MIQP or sampled C3, offline, any speed).

### 2026-10-23 (later): CI-MPC plan, steps 1-2: 3D model, probing localization, 3D C3
- **User question: model the hole with a NN for a convex contact problem?** My answer:
  - The linearized contact force problem is already convex (Anitescu QP) whatever the geometry representation;
    the hard parts (mode switching, contact location vs pose over the horizon) remain with a learned SDF, and the
    hole's free space is concave (an ICNN cannot represent it).
  - The Factory hole is axisymmetric: an exact analytic SDF is cheaper and exact.
  - A NN is better used as an amortized estimator or as a C3 warm start (step 3).
- **Step 1, 3D model** (`peg_hole_3d.py`):
  - TCP pose (x, y, z, rx, ry)
  - exact axisymmetric hole SDF (2D profile in (r, z))
  - peg ring points vs the hole, hole rim points vs the peg side
  - friction pyramid, arm stiction box
  - convex plant
- **Key finding:** one contact does not localize the hole. Resting flat on the top face only rules out holes under
  the tip (~2 mm); a chamfer push only exists while the tip overlaps it. Static likelihood maps after one contact
  were flat (160 of 169 cells within 2 log-units) → **active probing**:
  - `hole_belief.py`: grid belief over the hole xy, vectorized SDF measurement model, ~6 ms per update
  - next probe = max P(hole within the capture radius)
  - offline: 12/12 offsets up to 5 mm in all directions, 0–18 misses.
- **Isaac** (`--strategy probe`), the issues on the way, each found from the logs:
  - The probes did not reach their targets (arm lateral stiction ~2 N) → lateral feedforward.
  - Probe positions were excluded as targets (crawl) → exclude measured positions of clear misses, 1.5 mm
    spacing.
  - In-hand slip at 5–6 N: the sim gripper was a spring drive (2000 N/m, 4 mm on the 8 mm peg = 8 N grip; the
    4 cm cube got 40 N) → force-controlled grasp (stiff drive saturating at 20 N per finger = 40 N, like the
    Franka Hand, also in the pick-place scene; REAL_ROBOT.md grasp force 40).
  - Grasp height offset +0.55–0.60 mm: every hypothesis showed a gap, so the belief never moved → calibrated on
    the first flat-top contact.
  - The wrench estimate's lateral offset (~1 N, torque sensor bias) read as chamfer pushes → tare before each
    probe. The lateral error while pressing (~1 N) stays the size of the chamfer push → the belief uses geometry
    only.
  - Penetration tolerance 0.3 mm: a 0.07 mm residual made every probe favour holes next to it.
  - Touch tolerance 0.15 mm: ring points over the chamfer counted as supported, so each probe excluded too
    little.
  - Results: first full benchmark 7/10 (±5, 3 mm failed), after the last two fixes 4/4 on those (5.2–81 s).
    The final 10-offset run is in the next entry.
- **Step 2, 3D C3+** (`c3_3d.py`, engaged phase after probing; offline vs the force-following heuristic):

  | variant | solve | result (3 offsets 1–1.6 mm on the chamfer) | peak contact force (heuristic: 3.6–5.7 N) |
  |---|---|---|---|
  | rollout warm start each solve (contact radius 2 mm, N 6) | ~1 s (40 contacts) | centers, enters | 0.5 N |
  | rollout each solve (radius 0.5 mm, N 4) | 1.5 s (rollout = cost) | centers, enters, 2 of 2 | 1.1–1.7 N |
  | zero warm start | 25 ms | enters | 5.8 N |
  | shifted previous targets | 13–42 ms | 1 of 2 inserted fastest (61 steps), 1 stuck at the opening | 3.6 N |
  | rollout every 4th solve | 38–74 ms | 1 of 3 (2 stuck at the opening, violation 1–5.6) | 1.9 N |

  - **Reading:** with a physics-consistent warm start, C3 centers and inserts with 2–3× lower contact forces than
    the heuristic; that is the CI-MPC benefit. But that variant costs ~1.5 s per solve in Python, and the fast
    variants fall into local minima (stuck at the opening) or lose the force advantage.
  - → step 3: learn the warm start / an amortized policy from the slow reliable C3 (teacher), or port to C++.

### 2026-10-23: CI-MPC step 3, Isaac: localization / C3 on the Factory peg (planar model along x)
- `scripts/peg_insert_demo.py --strategy spiral|estimate|c3`: 10 Hz model-based contact phase. The TCP pose comes
  from FK, the contact wrench from the controller's estimate (sign flipped, peg weight removed), plus the particle
  filter. estimate = localization + straight down; c3 = localization + C3+. Hole offset along world x only (planar
  model). `mpc_timeout` 0.2 s in the pick-place controller config (planning blocks the command stream briefly).
- **Bugs / traps found on the way (each was a wrong conclusion until fixed):**
  - The `model` name clash crashed two runs. Their orphaned `sim_object_detector` / `mpc_node` kept publishing stale
    detections on the same ROS domains, so later runs "saw" a peg above the hole and the grasp failed. Killed by
    PID; all demo scripts now kill their children with `atexit` (also on a crash).
  - Flat-belief estimate = the argmax of uniform weights = the first particle (−5.6 mm). It moved the peg there
    before any contact; that happened to make +3…+5 mm "succeed" and 0–2 mm fail → mean until the belief has a
    peak.
  - The straight-down press was limited relative to the hole bottom → up to 15 N while the peg sat at the
    opening; the peg slid up in the fingers at ~6–8 N (TCP 18 mm "deep", peg not inserted) → press at most 6 mm
    below the current TCP. C3 grasp axial limit 10 → 4 N.
  - 3 N of spring did not move the arm in free space (z stiction > 3 N at K_z 500, integral off) → 3 N
    feedforward along the descent, press stopped above 4 N measured contact force; the estimator gets the
    feedforward as an equivalent set-point offset.
- **Results** (Isaac, hole error along x; ✅ = peg bottom within 1 mm of the hole bottom):

  | strategy | −5 | −3 | −2 | 0 | 1 | 2 | 3 | 4 | 5 mm |
  |---|---|---|---|---|---|---|---|---|---|
  | spiral (hand-written) | | | | ✅/❌ | ✅/❌ | ❌ | ❌ | | |
  | localization + down, before the press / stiction fixes | ❌ | ❌ | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |
  | + stiction feedforward, force-limited press | | ❌ | | ✅ 19 s | | ✅ 7.9 s | ❌ | | ❌ |
  | + following the rim's lateral push (light normal force) | | ✅ 28 s | | ✅ 7.8 s | | ✅ 7.7 s | ❌ | | ❌ |
  | localization + C3 (arm stiction in the model) | | | | | | | ❌ stays in free space | | |

- **Why ≥ 3 mm still fails (mechanisms):**
  - **The planar model is wrong in 3D.** The round tip resting off-center on the round chamfer ring touches the
    cone at two points; their resultant pushes the peg sideways toward the axis. The planar cross-section sees
    a corner on the flat top face (no lateral force), so the particle filter converged to the wrong side
    (+1.8 mm, true −3).
  - **Friction cone:** pressing at ~6.5 N on the rim locks sideways motion (μ·F_n ≈ 4.9 N > spring +
    feedforward). Sliding needs a light normal force, which is exactly the trade-off a CI-MPC should make.
  - **Signal level:** the rim's lateral push is ~0.3–1.5 N, about the observer's contact error (0.2–0.3 N RMS)
    plus bias. Following it is asymmetric (−3 ✅, +3 ❌).
  - **C3 with arm stiction:** "stick, nothing moves" is a valid complementarity solution, and the ADMM settles
    there (local minimum); without stiction in the model it plans forces that never break it.
- **Next (decision):**
  - a 3D contact model (cylinder tip vs conical chamfer and bore) for the estimator, with 2D hole position
    particles; that is what makes the rim's push informative
  - then C3 on it with a mode-aware initialization (warm-start ADMM in "slide", not "stick").

### 2026-10-23: CI-MPC step 2, planar peg-hole model, C3+ and hole localization (offline)
- **Model** (`ci_mpc_planner/peg_hole.py`):
  - planar (x-z, tilt about y) Factory peg and hole: hole r 4.5 mm with a 1 mm chamfer, peg half width 3.993 mm
    with a 0.5 mm chamfer
  - contacts: 4 peg vertices vs the hole segments, 4 hole rim vertices vs the peg sides
  - quasi-static impedance x+ = u + C W λ (C = controller compliance)
  - Stewart-Trinkle complementarity for the MPC.
- **Offline plant:** Lemke on that LCP failed on most steps (ray termination with the friction rows, even after
  scaling to mm), so the plant uses the convex Anitescu relaxation (dual QP with OSQP: always solvable; sliding
  contacts separate by μ·slip). It reproduces the Isaac failure: at 1–2 mm offset a straight push jams on the
  chamfer (K_x 1500, μ 0.75 on a 45° chamfer), at 3 mm the peg rests on the top face.
- **C3+** (`ci_mpc_planner/c3.py`):
  - ADMM: OSQP QP plus a closed-form projection per complementarity pair, N 8, 12 iterations
  - grasp wrench limits and command steps as convex constraints
  - 20–25 ms per solve
  - ρ0 1 → 10: complementarity violation 3.0 → 0.14.
- **Hole localization** (`ci_mpc_planner/hole_estimator.py`): particle filter over the hole x; each particle predicts
  the step with the contact model, weighted by the measured TCP pose and contact wrench.
- **Results** (offline, true hole at +h, estimate 0; success = tip within 1 mm of the bottom):

  | policy | 1 mm | 2 mm | 3 mm | 4 mm | 5 mm | −3 mm |
  |---|---|---|---|---|---|---|
  | straight down, no localization | ✅ | ❌ jam | ❌ on top | | | |
  | C3, model at the wrong hole, no localization | ❌ 3 mm short | ❌ | ❌ | | | |
  | **straight down + localization** | | ✅ 53 steps | ✅ 52 | | ✅ 53 | |
  | **C3 + localization** | ✅ 63 | ✅ 91 | ✅ 92 | ✅ 126 | ✅ 95 | ✅ 68 |

- **Honest reading:** offline, localization from contact is what fixes it; the CI-MPC adds nothing on top (it is
  slower). The offline plant has a rigid grasp, no joint stiction and no tilt jamming, which are the effects the
  CI-MPC's force and grasp limits target and that broke the Isaac runs. Next: Isaac with three contact strategies
  (spiral / localization + straight down / localization + C3) on the same offsets.

### 2026-10-23: CI-MPC step 1, external wrench estimate in sim
- **Controller** (`cartesian_impedance_control` 153c12b):
  - generalized momentum observer r = K_O (M q̇ − ∫(τ + Cᵀq̇ − g + r)dt − p0), K_O 30
  - wrench at the TCP = −pinv(Jᵀ) r in Franka's sign convention (robot on environment positive); published on
    `/cartesian_impedance_controller/external_wrench` (WrenchStamped) and fed into F_ext (mode 1 now works in sim)
  - Pinocchio model gained Cᵀq̇ and g(q).
- **Torque source matters:**
  - On the *commanded* torque, joint friction (stiction at rest) is indistinguishable from an external force: with
    known wrenches at the TCP (sim hook) the estimate was 2–4.7 N off on the other axes.
  - Isaac's joint effort state is the *link-side transmitted torque*, like the FR3 joint torque sensors: from it
    the known wrenches come out exact (≤ 0.01 N / Nm), and in motion (circle) the error is ≤ 0.06 N.
  - Config: `observer_torque_source: measured` (M without rotor inertia; `observer_gravity` true on the FR3,
    whose τ_J includes gravity). Sensor model added in sim (Isaac's sensors are perfect): noise 0.05 Nm, fixed
    offsets ≤ 0.15 Nm (assumed, to be measured on the robot).
- **Ground truth for contact:**
  - The PhysX contact report on the hole block was misleading. With a free peg resting in a hole it reads 2× the
    weight (0.373 vs 0.186 N; factor unexplained), and it only carries normal impulses (no friction), so sideways
    loads carried by friction are missing.
  - Replaced by a simulated wrist F/T sensor (`WRIST_FT=1`, `scripts/isaac/wrist_ft.py`): the link incoming joint
    force of fr3_hand. Calibrated with known wrenches: world force = R_hand · raw = Franka sign, torque about the
    flange.
- **Result** (`scripts/compare_wrench.py`, peg insertion with probes):
  - estimate vs wrist F/T in contact: error RMS 0.17 / 0.31 / 0.80 N (true force RMS 0.5 / 1.6 / 4.1 N), mean
    ≤ 0.24 N; up to 7 N briefly at impacts (observer bandwidth ~5 Hz)
  - free motion 0.1–0.4 N RMS.
- The insertion at 1 mm hole error failed in this run (it succeeded in two earlier ones): the hand-written strategy
  is not reliable even at 1 mm, which sets the baseline for the CI-MPC.

### 2026-10-23 (night): Factory peg-in-hole benchmark in sim
- **Assets:** Isaac Lab Factory / FORGE 8 mm round peg and hole (`~/ci_mpc_assets/factory/`, from the Isaac 6.2 asset
  server), meshes with PhysX SDF collision.
  - Actual mesh geometry: hole r 4.5 mm with a 1 mm chamfer, peg r 3.993 mm with 0.5 mm chamfers, so the radial
    clearance is 0.51 mm. The 8.1 mm in the Factory task config is only a nominal number; I first quoted it wrongly
    as a 0.06 mm clearance.
  - Scene `scripts/isaac/peg_scene.py` (`PEG=1`): kinematic hole block, free peg on the table, Factory contact
    settings (μ 0.75, contact offset 5 mm, rest 0), 32 position iterations (Factory: 192; while the robot holds the
    peg it shares the island: RTF 0.19 → 0.7 at 32).
  - Drop test (`PEG_DROP_TEST=1`): pegs dropped 0 / 0.5 / 1.5 mm off all reach the bottom (32 and 192 iterations).
    First version put three pegs over one hole, 0.5 mm apart → they overlapped and blew apart (my bug).
- **Demo** `scripts/demo_peg.sh [--offset dx,dy]` → `scripts/peg_insert_demo.py`:
  - stage-1 MPC grasps the peg and carries it above the hole estimate
  - the MPC is paused (`/ci_mpc_planner/active`, new) and a contact phase commands the controller directly:
    descend until contact (lag 3 mm, stopped, near the expected opening) → spiral search with a push → insert
    (soft laterally) until the peg stalls at the bottom
  - success = peg bottom within 1 mm of the hole bottom (Factory: 4 % of the depth).
- **Fixes on the way:**
  - Contact detection by lag alone fires 10 mm above the hole: joint stiction holds the arm at the start of the
    descent with the soft z spring. Gated by "stopped" + expected height.
  - The insert phase stopped 1.5 mm early → stop when stalled at the bottom.
  - Negative offsets were parsed as options → `--hole-offset=...`.
- **Results (hole position error = perception error):**

  | variant | 0 mm | 1 mm | 2 mm | ≥ 3 mm |
  |---|---|---|---|---|
  | search K 1500 / push 2 N / 4 mm/s | ✅ 0.05 mm, search 1.6 s | ✅ 0.04 mm, search 9.8 s | ❌ jammed 2.4 mm short | ❌ not found (TCP lags the spiral 2.6 mm, ~stuck) |
  | K 2500 / push 1 N / 3 mm/s | ❌ (stiff laterally: the chamfer can't guide it, then stuck 21 mm short) | | ❌ | ❌ |
  | 1500 / 2 N + soft insert (500 N/m) | ✅ 0.04 mm, no search needed | | ❌ jammed 2.7 mm short | ❌ |
  | + dither 0.4 mm @ 8 Hz | ✅ 0.03 mm | | ❌ peg pushed up in the gripper → false "engaged" | ❌ same |

- **Mechanisms (why ≥ 2 mm fails):**
  - Joint stiction plus contact friction (push × 0.75) mean the TCP follows a slow spiral only in jumps.
  - Sideways forces at the tip (40 mm lever) tilt or slip the peg in the grasp; a tilted peg wedges (two-point
    jamming).
  - Engagement is detected from the TCP (assumes a rigid grasp), which is wrong once the peg slips.
  - None of these is in the controller's model → motivation for contact-implicit MPC: grasp and peg-hole contacts
    in the model (friction cones, complementarity), forces chosen to avoid slip and wedging, tilt-insertion
    strategies. Prerequisites: contact force estimate (sim: from joint torques, check against PhysX), planar
    peg-hole model, fast solver.

### 2026-10-23 (night): simulated Gemini 305 wrist camera, stacking from camera detections
- **Camera** (`scripts/isaac/wrist_camera.py`, `CAMERA=1`; config `ci_mpc_perception/config/gemini305_sim.yaml`):
  - generic Isaac camera with the 305's color FOV (94° H, f 298.4 px at 640 × 400) and a 42 × 42 × 23 mm, 68 g
    body (collider) on fr3_hand.
  - Assumed mount: 7 cm in front of the hand center, 3 cm below the flange, tilted 15° toward the fingers.
  - Isaac 6.2 has no 305 asset (Orbbec: Gemini 2 / 335 / 335L / Femto Mega); the 335 is a 50 mm baseline camera
    for 0.26–3 m, the 305 an 18 mm wrist camera for 7–50 cm.
  - Topics follow OrbbecSDK_ROS2: `/camera/color/image_raw`, `/camera/color/camera_info`, and depth aligned to
    color (same render pose = D2C).
- **Depth noise** (`ci_mpc_perception depth_noise`): Isaac depth (`/sim/camera/depth`, exact) → `/camera/depth/image_raw`
  (16UC1 mm):
  - stereo error σ_z = z²σ_d/(f b), b 18 mm, correlated in patches
  - holes at depth edges (2 px), 1 % dropout, range 4–100 cm, 60 ms latency.
- **Box detector** (`ci_mpc_perception box_detector`): HSV color masks (stand-in for YOLO: class → box name) →
  depth back-projection with the camera pose from FK + the mount → top face minAreaRect (center, yaw mod 90°,
  extent), height from the visible sides → Detection3DArray. `stack_demo.py --perception camera` looks from a
  viewing pose (TCP 0.5, 0, 0.45) before each pick and uses the median over 1 s.
- **Bugs on the way:**
  - The default renderer (real-time path tracing + DLSS at 640 × 400, below DLSS's 300 px minimum input) ran out
    of RTX resource descriptors and hung → RaytracedLighting without anti-aliasing for camera runs.
  - The scene had no lights (black image) → dome + distant light.
  - The camera published at 7 Hz: frameSkipCount counts app updates (~60 per sim second, 4 physics steps each),
    not physics steps.
  - The detector dropped every frame: `/joint_states` stamps are ~0.24 s behind the image stamps (Isaac's
    in-process controller manager, same offset as in stage 1) → joint states timed on arrival in sim
    (`joint_stamp: arrival`; `header` on the real robot).
- **Results (stacking, camera perception, headless):**

  | box | detection xy | z | yaw | size (true 40 mm) |
  |---|---|---|---|---|
  | box0 (red) | 3.0 mm | +2.4 | −0.2° | 37.7 / 37.5 / 37.2 |
  | box1 (green, base) | 2.6 | +1.7 | +0.1° | 37.1 / 37.8 / 38.7 |
  | box2 (blue) | 0.7 | +0.5 | +0.1° | 35.1 / 34.9 / 41.0 |

  Tower: box0 0.7 mm on box1, box2 1.3 mm on box0, top 1.7 mm off the base (ground-truth run: 2.1 mm). Total
  21.9 s sim (2 viewing moves). Sizes are 2–5 mm small: the edge holes eat the top face's border. Once box0 is on
  box1, box1's estimate is off by 20 mm (only a 4 mm strip visible). It isn't used (the demo places on the top
  box), but a real pipeline needs occlusion handling. Camera runs: RTF ~0.6 (render + physics).
- **GUI run failed, headless passed (user run):**
  - With the Isaac window open, the sunlit top faces render a bit brighter (saturation 90-110, the threshold was
    90). Green's mask was only its shaded side (a 1.2 mm sliver), so its center was 19.6 mm off. box0 was placed on
    it and fell off; box2's mask (17 mm) gave too small an opening, and the fingers landed on it (TCP stuck 24 mm).
  - Fix: saturation threshold 50 and the top face grown by depth (all pixels at the mask's top height connected
    to it, any color).
  - Also: slivers (< 1 cm top face) are dropped, and covered boxes (center under a higher detected box) are not
    published.
  - After the fix the window and headless runs are identical: base 2.6 mm, tower top 1.9 / 2.0 mm off the base.
  - The ~1.45 mm "TCP error" per segment is the segment end tolerance (1.5 mm), not a tracking error.

### 2026-10-23 (evening): box stacking demo (stage-1 MPC)
- `scripts/demo_stack.sh [--noise] [--headless]` → `scripts/stack_demo.py`:
  - three 4 cm cubes (box0 yaw 20°, box1 = base, yaw 10°, box2 yaw −25°); box0 and box2 go onto box1.
  - Every round re-reads the detections and places on the detected top box: bottom 2 mm above its top, hand yaw
    turned so the carried box matches the top box's yaw (mod 90°, hand within ±45° of home), safe height above
    the current stack.
- Scene: `pick_place_scene.add_objects(boxes=...)` (`BOXES='x,y,yaw;...'`). object.json has `objects` (all boxes);
  the detector publishes one detection per box (`id` = name, fixed per-box error).
- Results (sim, identified friction):

  | case | box0 on box1 | box2 on box0 | top vs base | yaw diff | time |
  |---|---|---|---|---|---|
  | exact detections | 1.2 mm | 1.3 mm | 2.1 mm | −0.3 / +1.2° | motion 12.9 s, total 20.1 s |
  | σ 3 mm / 2 mm / 3° per box | 1.4 mm | 3.2 mm | 4.5 mm | +2.0 / +0.4° | same |

  Placement error stays at the 1–3 mm level because each box goes onto the *detected* box below, so errors don't
  add up along the tower beyond the estimate error. Pick-and-place regression unchanged (1.1 mm).

### 2026-10-23 (evening): stage 2, planar pushing with a sticking contact (sim)
- **Task:** pusher-slider. An 8 × 8 × 5 cm, 300 g box on the table (μ table 0.5), pushed by a rod on the hand
  (capsule collider r 6 mm, 7–19 cm below the hand frame, μ pusher 0.3 with combine mode "min";
  `scripts/isaac/push_scene.py`, `PUSH=1`, `PUSH_XY`, `PUSH_YAW`). On the real robot the rod would be a pin held
  in the closed gripper.
- **Model** (`ci_mpc_planner/pusher_slider.py`):
  - quasi-static, ellipsoidal limit surface (c = m_max/f_max), sticking point contact (Lynch 1992):
    V = M(p_y) u; motion cone from μ_p
  - `step()` also simulates sliding along the face and separation, so the offline loop has a "true" contact.
- **MPC** (`PushingMpc`):
  - LTV around the reference slider path; OSQP, dt 0.1 s, N 50 (5 s)
  - constraints: v_n ≥ 2 mm/s while the reference moves; motion cone shrunk to 0.7
  - solve 11–17 ms in Isaac runs
- **Node** (`push_node`):
  - approach (min-jerk) → creep into contact → push (MPC at 20 Hz, commands at 200 Hz) → retreat
  - command: TCP = planned slider pose + R·[−a/2 − r + 0.5 mm, p_y], twist R·u, feedforward = quasi-static
    contact force, integral off in contact
  - p_y and the slider pose are re-measured every solve (from `/perception/detections`, sim detector at 30 Hz).
  - Harness: `scripts/push_test.py`; demo `scripts/demo_push.sh [line|arc|yaw10]`; offline loop
    `scripts/push_offline_sim.py`; unit tests `test/test_pusher_slider.py`.
- **What it took (Isaac, one lever at a time):**

  | change | straight 20 cm: final / RMS | arc 90° r 15 cm: final / RMS | box rotated 10°: final, yaw | why |
  |---|---|---|---|---|
  | first run (c 0.03, q_θ 0.1, N 30) | 1.94 / 1.88 mm | — | — | slider 1 mm behind (detection latency), 1.8 mm overshoot at the stop |
  | + latency comp. 30 ms (forward prediction) | 2.70 / 1.23 | 0.57 / **29.4** | 5.2 mm, **9.7°** | arc: contact slid 10 mm; yaw ignored (q_θ 0.1) |
  | c 0.03 → 0.045 (fitted from the logs) | 5.28 / 2.56 | 117 / 59 | 11.8, 11.6° | right ω gain, but steering at p_y 0 is weak and the arc is outside the cone |
  | **+ q_θ 3, N 50, contact p_y chosen for the curvature** | **2.34 / 1.20** | **0.88 / 8.19** | **4.77, 0.24°** | all pass |
  | repeat | 2.19 / 1.32 | 0.97 / 8.34 | 4.00, 0.78° | repeatable |
  | stiffness xy 2500 → 1000 (500) | 3.58 / 3.07 | 1.52 / 8.01 (6.43 / 7.14) | 35 mm, 22° (fail) | lost: contact still slides, rod tracks worse |

- **Findings:**
  - **c from the data:** fitting the rotation response gives c = 0.041–0.052 (median per run), above the 0.03
    "uniform pressure" guess (≈ 0.38 a). PhysX supports the box mostly at its corners (a/√2 = 0.057).
    μ_p 0.3 agrees best with when the contact slid (88 % of samples).
  - **Contact location is part of the plan:** with a sticking contact at the face center, the slider can only turn
    by pushing sideways inside the cone. An arc of r 15 cm needs v_t/v_n −0.43 at p_y 0 (cone ±0.54, ×0.7
    margin = ±0.38): infeasible. `contact_for_curvature` picks the p_y that centers the nominal input in the cone
    (−13.5 mm for r 15 cm, −8 mm for r 25 cm; left turns contact right of center). Offline arc: 50 → 1.8 mm.
  - **Heading weight:** q_θ 0.1 let the MPC correct lateral error with body slip (gain c²/D = 0.56 at c 0.045)
    at the price of heading. The heading then drifted it back after the horizon (Isaac yaw drift 12°).
    q_θ 3 with a 5 s horizon fixes it.
  - **Remaining:** on the arc the contact still slides 9 mm along the face (−15 → −6.5 mm). The cone itself is
    right; with ~1.5 N normal force the contact holds only ~0.45 N tangentially, and the rod's tracking error is
    ~1 mm, so small tracking or model errors leave the cone. The MPC tolerates it because it re-measures p_y, but
    a sticking-only model cannot plan it. The 10° start has a 14 mm transient: the slider has to drift sideways
    before sticking steering turns it. Both are the stage-3 case (sliding modes in the model).
- Offline (c 0.045, 30 ms latency, 0.3 mm noise): straight 0.6 mm, arc 1.6 mm, 10° start 1.4 mm / 0.8°. Isaac is
  worse mainly in the transients (arc RMS 8 mm), which the quasi-static model does not reproduce.

### 2026-10-23: blended waypoints, perception-driven grasp
- **Blending:** `ci_mpc_planner/path.py` `BlendedPath`: from the current plan pose through via points (corners =
  circular arcs, radius `path_blend` 3 cm, ≤ 40 % of the adjacent segments) to a stop point, timed with
  v ≤ 0.25 m/s, a ≤ 0.35 m/s² (tangential, and v ≤ √(a r) in arcs), v = 0 at the ends; rotation vector linear in arc
  length. mpc_node: `~/path` (geometry_msgs/PoseArray) → task "path", the MPC tracks the timed path with its 1 s
  preview. Unit test: corner within 3 cm, vertical final approach kept, faster than stopping.
- **Perception interface:** `vision_msgs/Detection3DArray` on `/perception/detections` (box center, yaw, size).
  Sim stand-in `scripts/sim_object_detector.py` = ground truth + a fixed per-run estimation error (σ position,
  size, yaw). The demo plans the grasp from the detection: center, hand yaw = object yaw (smallest 90°-multiple
  rotation that fits), opening = extent across the fingers + 2 cm, grasp check ± 8 mm. Object size / yaw
  configurable (`OBJECT_SIZE`, `OBJECT_YAW`).
- Results (sim, identified friction):

  | case | estimate error | grasp | placed | motion / total |
  |---|---|---|---|---|
  | 4 cm cube, stop at every waypoint | 0 | OK | 0.5 mm | 13.7 / 16.0 s |
  | 4 cm cube, **blended** | 0 | OK | 0.9 mm | **7.3 / 9.6 s** |
  | 3×5×4 cm box, yaw 30° | 0 | yaw +30°, opening 70 mm, closed 50.2 mm | 0.2 mm | 7.3 s |
  | same, σ 3 mm / 2 mm / 3° | 2.9 mm, −1.6° | OK (50.6 mm) | 2.5 mm | 7.3 s |
  | same, σ 6 mm / 2 mm / 6° | 4.2 mm, −2.0° | OK (50.4 mm) | 0.6 mm | 7.4 s |
  | cube, σ 3 mm (seed 3) | 9.9 mm, −6.1° | OK (40.0 mm) | **9.1 mm** | 7.4 s |

  The grasp is robust (opening margin, fingertip margin, tolerance); the parallel gripper centers the object
  along the finger axis and re-aligns a box's faces, but the estimate error along the other axis (and the hand yaw
  error on a cube) carries over to the placement → precise placing needs a better estimate along that axis,
  an in-hand re-estimate after the grasp, or placing relative to a detected target.

### 2026-10-23: pick-and-place demo in sim (stage-1 MPC)
- `PICK_PLACE=1` (sim): table (top z 0.2, x 0.5), 4 cm / 100 g cube (friction 1.0) at (0.45, −0.12); place at
  (0.45, +0.12); grasp TCP z 0.225, transport z 0.33 (σ_min 0.21, links ≥ 0.33 m above the table).
- Gripper = sim stand-in: new package `ci_mpc_sim_gripper` (`FingerWidthController`, position interfaces of both
  fingers, `/gripper/width`), config `isaac_pick_place.yaml` (Isaac controller config + gripper). Real robot:
  franka_gripper action server instead.
- Gotcha: isaacsim.ros2.control picks each joint's command kind from the USD drive (stiffness > 0 = position,
  else effort). The finger drives had stiffness 0 → position commands ignored (fingers stayed closed, the hand
  landed on the cube). Setting the drives in USD before Play (2000 N/m, 100, 40 N) fixed it; tensor-API gains
  alone do not change the command kind.
- `scripts/pick_place_demo.py`: starts mpc_node with `config/mpc_sim.yaml`, goal poses on
  `/ci_mpc_planner/goal_pose`, open → above → down → close → lift → above place → down → open → up → home.
- Result: every move within 1.5 mm in 1.2–1.9 s; grasp at 40.0 mm opening, cube lifted 106 mm, placed
  **0.6 mm** from the target, total 16 s sim.

### 2026-10-23: finishing stage 1 in sim
- **Orientation in the MPC:** second QP of the same form on the rotation vector φ (world, R = exp(φ) R_start),
  ω_max 0.6 rad/s, α_max 4 rad/s², box ±1.2 rad; commanded ω = J_l(φ) φ̇ (unit-tested vs finite differences);
  feedforward [F; τ] = Λ(6×6) [a; α]. Offline tuning: q_vel 50 → no overshoot, ~1.3 s to < 1 mrad.
- New tests: rotate, reach + rotate, retarget (~/goal_pose mid-motion), wall (goal outside the box), fast circle
  (2.5 s), figure-8; return-home + health check before each test; `--out` saves joints and commands.
- **First full run, three friction levels: two serious problems.**
  1. Friction ×0.7 with compensation scale 1.0 (over-compensation) → the closed loop went unstable with the
     MPC's faster motions (103 mm overshoot, then divergence). Same mechanism as the frictionless instability.
  2. Wall test drove the arm to x 0.7, where J is nearly singular (σ_min 0.04 vs 0.21 at x 0.4); the arm ran
     21 mm past the plan, the MPC became infeasible (measured state outside the box; 74–464 "primal
     infeasible", solves 20–90 ms, controller timeouts) and the later tests started from a wrecked state.
  Fixes: box x ≤ 0.6 (σ_min 0.137), measured state projected into the feasible set before a reset
  (position clipped, velocity towards a wall ≤ √(2 a d)), OSQP time limit 10 ms, singularity guard
  (σ_min < 0.08 → hold), harness health checks.
- **Friction compensation scale vs true friction** (fixed suite):

  | true friction / scale | reach out / back | circle / fast / figure-8 RMS | rotate / reach+rot |
  |---|---|---|---|
  | 1.0 / 1.0 | 0.28 / 0.79 mm | 1.27 / 1.67 / 1.06 mm | 2.2 / 7.5 mrad |
  | 0.7 / 0.7 | 0.26 / 0.24 | 0.79 / 2.22 / 0.87 | 1.1 / 3.0 |
  | 0.7 / 0.5 | 0.13 / 0.19 | 1.90 / 2.58 / 1.81 | 4.0 / 7.9 |
  | 1.0 / 0.7 | 0.53 / 0.28 | 2.53 / 3.78 / 2.22 | 5.3 / 11.4 |

  Over-compensation is unstable, under-compensation is stable and costs ~1–2 mm of tracking →
  **real robot: start with friction_scale 0.5.**
- **Rotational integral faster (50 → 300 / 1000, z clamp 0.5 → 1.5 Nm): lost.** Overshoots then sticks past the
  target (stick-slip): final 5.1 / 6.7 mrad vs 2.2 / 7.5 before. Rotation precision is a stiction deadband:
  joint 7 static 0.53 Nm vs rotational stiffness K/2 = 22.5 Nm/rad about z (and the old z clamp 0.5 Nm < 0.53).
- **Wall overshoot (14–22 mm) = force limit.** The plan braked at 2 m/s²; the arm managed ~1 m/s². Λ_x is
  20–30 kg with armature, so 2 m/s² needs 47–80 N, but the controller clamps at 18 N. The MPC's acceleration
  limits are now computed per solve from Λ: a_lim = force_limit / max row-sum |Λ_tt| (12 N), rotation with
  torque limits 6 / 6 / 1.5 Nm → a_lim 0.48–0.51 m/s², α_lim 4.3–4.9 rad/s². Wall: +21 mm → +1.0 mm past the
  box; reach to < 1 cm 0.75 → 0.91 s.
- **Rotational stiffness via MpcCommand** (the deadband scales with friction/K): rotate / reach+rot / retarget
  rotation error: default 2.2–4.0 / 6.5–7.5 / 4.1–7.1 mrad; ×2 0.8–3.1 / 4.0 / 5.9; ×3 2.5 / 1.2 / 5.0;
  ×4 2.2 / 1.8 / 2.5. Large run-to-run spread (stick-slip history); above ×2 no clear gain and more contact
  stiffness → **×2 in the sim config** (`stiffness: [2500, 2500, 1000, 260, 260, 90]`), real config: unset.
- Launch file `ros2 launch ci_mpc_planner mpc.launch.py config:=sim|real task:=... goal:=[...]`;
  `config/mpc_sim.yaml`, `config/mpc_real.yaml` (real: v 0.1 m/s, a 0.5 m/s², small box, σ stop 0.1, untested).
- Test criteria adjusted to the physics: rotation < 5 mrad (stiction deadband), wall = never > 1.5 mm past
  (stopping up to 2 mm short is stiction).
- **Final stage-1 result (sim, final config):**

  | test | friction 1.0 | 0.7 (comp. scale 0.5) | 1.3 (under-compensated) |
  |---|---|---|---|
  | reach 15 cm out / back | 0.25 / 0.42 mm | 0.16 / 0.14 | 0.10 / 0.31 |
  | overshoot, t < 1 cm | ≤ 0.5 mm, 0.9 s | 0, 0.9 s | ≤ 0.34 mm, 0.93 s |
  | circle 5 cm / 5 s | 1.04 mm RMS | 1.30 | 2.14 |
  | fast circle 2.5 s / figure-8 | 2.17 / 0.89 | 2.79 / 2.12 | 3.74 / 2.72 |
  | 10 N push, back to | 0.22 mm | 0.23 | 0.53 |
  | rotate / reach+rotate | 3.1 / 4.0 mrad | 1.9 / 6.2 | 5.2 / 7.8 |
  | retarget | 0.52 mm | 0.06 | 0.56 |
  | wall, past the box | 1.3 mm | 0.3 | 0 |
  | pass | 9 / 9 | 8 / 9 | 6 / 9 |

  Stable in all three; positions sub-mm; the failures are rotation (wrist stiction deadband) and the fast circle
  at friction ×1.3.

### 2026-10-23: task 5, stage-1 MPC
- New package `ci_mpc/ci_mpc_planner` (ament_python, OSQP 1.1.3 via `pip install --user osqp`):
  `TranslationalMpc` = double integrator on the EE position, input acceleration, dt 0.02 s, horizon 50 (1 s),
  |v| ≤ 0.3 m/s, |a| ≤ 2 m/s², workspace box; constant QP matrices (only x0 / reference / a_prev change),
  solve 1.5 ms mean, 4.3 ms max. `mpc_node`: solves at 50 Hz, streams MpcCommand at 200 Hz (plan
  interpolated: pose, twist, wrench = Λ_t(q)·a), tasks hold / reach / circle, sim time. Offline unit tests
  (`test/test_translational_mpc.py`). Test harness `scripts/mpc_stage1_test.py` (reach out/back 15 cm,
  circle r 5 cm / 5 s, 10 N disturbance while holding).
- **First design lost: replanning from the measured state.** The plan's first point is where the arm already
  is, so the impedance spring never builds up: the controller's position feedback is switched off and only
  the feedforward Λ·a drives the arm. Reach ended 10–15 mm short, 44 mm off the line, peak 0.14 m/s; the
  circle never moved (feedforward ~0.2 N < stiction). Fix: replan from the previous plan's state, reset to the
  measured state only beyond 2 cm.

  | variant | reach out final / t<1 mm | back final | peak speed (v_max 0.3) | off-line / overshoot |
  |---|---|---|---|---|
  | measured, no armature | 10.0 mm / never | 15.2 mm | 0.14 m/s | 44 / 3.8 mm |
  | measured + MPC armature | 9.6 / never | 13.6 | 0.25 | 32 / 4.8 |
  | **plan** | **0.29 / 0.61 s** | **0.50** | 0.38 | 9.5 / 5.8 |
  | plan + MPC armature | 0.57 / 1.46 s | 0.86 | 0.36 | 9.3 / 4.8 |

- "Exceeds the speed limit / overshoot" was mostly **the plan itself**: v_max is per axis, so a diagonal move
  plans 0.367 m/s total (each axis ≤ 0.245), and with q_vel 10 the plan overshoots 3.9 mm. The arm matched it
  (0.36–0.37 m/s, 3.6–4.6 mm). Hypothesis "controller underdamped (no armature in its model)" **lost**: added
  an optional `armature` to the controller's PinocchioModel, no measurable change (kept as param, not set).
- Cost sweep (offline, 15 cm diagonal / 5 cm x): terminal weight irrelevant; q_vel 10 → 3.9 mm overshoot,
  0.68 s to < 1 mm; 30 → 0.7 mm, 0.88 s; **50 → 0, 1.2 s (new default)**; 70 → 0, 1.5 s.
- **Result (plan replanning, MPC armature, q_vel 50; sim with identified friction):**

  | test | result |
  |---|---|
  | reach out / back (15 cm), final error | 0.37 / 0.30 mm |
  | overshoot | 0.94 / 0.91 mm |
  | time to < 1 cm / < 1 mm | 0.73 / 1.40–1.98 s |
  | circle r 5 cm / 5 s, RMS vs timed reference | 1.03 mm (shape 0.60 mm); direct MpcCommand streaming was 1.29 mm |
  | 10 N push 2 s while holding | 3.3 mm, back to 0.21 mm |
  | solve time | 0.9–1.5 ms mean, < 4.3 ms max, all "solved" |

- Measurement artifact: arm vs commanded plan looked like 16 mm RMS on the circle; with the command stamps
  shifted by −250 ms it is 0.99 mm. In sim the MPC's clock (/clock) and the /joint_states stamps differ by a
  constant 0.25 s. No effect on control (MPC uses one clock, the controller no stamps); matters for latency
  measurements later.
- Test bugs fixed: float parameters for the circle, fail fast if mpc_node exits, ROS_DOMAIN_ID must be ≤ 101
  (112 did not discover the Controller Manager: DDS ports collide with the ephemeral range).
- Test bug: `circle_laps:=2` (int) vs a float parameter → node did not start; the circle results above
  (70.7 mm, radial 0.00 = arm never moved) are invalid for the plan variants. Harness now fails fast.

### 2026-10-23: task 3, MPC interface in the controller
- New package `ci_mpc/ci_mpc_msgs` with `MpcCommand` (header, pose, twist, wrench, stiffness[6], damping[6],
  integral_enabled). Controller (`isaac-sim-pinocchio`): `/cartesian_impedance_controller/mpc_command` via a
  realtime buffer; newest command sets pose directly (no 0.5 s filter), desired twist (damping on the velocity
  error), feedforward wrench, optional K/D, integral gating (decays at `mpc_integral_off_leak` 5/s). No command
  for `mpc_timeout` 50 ms (counted in control cycles, because the controller node's clock is wall time while
  the CM runs on sim time) → hold current pose, drop twist/feedforward, reset the integral.
- `scripts/mpc_tracking_test.py` (circle 3 ways, timeout, feedforward, commanded K, integral gating):

  | test | no friction (comp. off) | identified friction (Isaac config) |
  |---|---|---|
  | circle r 5 cm / 5 s: reference_pose / MpcCommand pose / pose + twist (RMS) | 33.0 / 7.6 / **0.65 mm** | 33.3 / 7.9 / **1.29 mm** |
  | timeout drift over 2 s | 0.037 mm | 0.006 mm |
  | feedforward −10 N vs 10 N push | 4.00 → −0.01 mm | 3.16 → 0.23 mm |
  | commanded K 500, 5 N (10 mm expected) | 9.97 mm | 2.83 mm (stiction) |
  | integral on / off, 6 N (spring 2.40 mm) | 0.01 / 2.39 mm | 0.75 / 1.39 mm |

- Bug found by the test: at timeout the integral built for the old setpoint pushed the arm 1.85 mm away from
  the new hold pose → reset on hold (0.006 mm after).
- **Safety finding:** with velocity friction compensation on and no friction in the scene the arm went unstable
  (hundreds of mm): compensating friction that is not there = negative damping. Stable at friction ×0.7.
  → real robot: start with `friction_scale` < 1.

### 2026-10-22 (night): friction handling in the controller (option 1)
- Controller params (defaults = previous behavior): `integrator_weights`, `integrator_limits`,
  `friction_compensation` none|lugre|coulomb, `friction_offsets`, `friction_abs_threshold`, `friction_scale`,
  `friction_tau_eps`. Upstream issues found in the commented-out friction code: integrates with a fixed
  0.001 s and α = 0.1 per step (1 kHz only → now dt-scaled), thresholds `error < 0.8 mm` instead of
  `|error|` (zeroes all negative errors), a local `tau_impedance` shadowed the member it reads (always 0),
  and it was added after the torque-rate limit (now before). At rest the "LuGre" state integrates
  0.025·τ_impedance, i.e. it acts as a clamped (±3.5 Nm) joint-space integrator.
- Batch 1, friction scene, steps (worst error after 4 s) and 10 N / 1 Nm pushes (end deflection;
  frictionless ideal 3.0 / 3.0 / 10.0 mm / 22.1 mrad):

  | config | worst step | Fx / Fy / Fz / Tz |
  |---|---|---|
  | B0 baseline | 5.52 mm | 1.50 / 2.61 / 6.21 / 16.6 |
  | B1 z integral 350 | 3.21 | 1.58 / 2.62 / 6.54 / 16.6 |
  | B2 z integral + limits 8 N | 2.18 | 1.62 / 2.63 / 5.85 / 16.6 |
  | B3 coulomb feed-forward | 1.66 | 1.27 / 1.72 / 4.77 / 6.55 |
  | **B4 lugre (dt-scaled, abs threshold, no offsets)** | **0.98** | 2.85 / 1.99 / 5.20 / 22.8 |

  Coulomb feed-forward adds friction torque in the direction of the impedance torque, which under an external
  push is the restoring direction → 2.5× stiffer than without compensation (Tz): bad for contact, dropped.
  LuGre is best on accuracy and closest to frictionless compliance. Integrator changes only help accuracy.
- Batch 2 (+ robustness: scene friction scaled, controller unchanged):

  | config | worst step | Fx / Fy / Fz / Tz |
  |---|---|---|
  | B5 lugre + z integral | 0.79 | 2.88 / 1.99 / 3.33 / 23.1 |
  | B6 lugre, upstream threshold | 1.47 | 2.69 / 2.00 / 5.67 / 35.8 |
  | friction ×0.7: B0 / lugre | 3.89 / 1.07 | lugre Tz ≈ 1 mrad (nearly rigid) |
  | friction ×1.3: B0 / lugre | 7.17 / 1.10 | lugre Tz 17.0 |

  The threshold fix matters. LuGre's hidden joint integrator makes the compliance depend on friction level
  and on motion history: Tz under 1 Nm = 1 / 25 / 18 mrad at friction ×0.7 / 1.0 / 1.3, and the same B5
  config gave 23.1 and 32.7 mrad in two runs with different preceding tests.
- Batch 3 (`velocity` mode = Coulomb·tanh(q̇/0.02) + β·q̇, stateless; circle added):

  | config | worst step | Fx / Fy / Fz / Tz | circle RMS vs filtered ref |
  |---|---|---|---|
  | B0 baseline | 5.52 | 1.62 / 2.68 / 6.24 / 16.0 | 10.7 mm |
  | B5 lugre + z integral | 0.79 | 2.92 / 2.39 / 3.66 / 32.7 | 8.8 |
  | V1 velocity | 3.10 | 3.57 / 3.70 / 9.79 / 14.3 | 7.3 |
  | V1 velocity, friction ×0.7 | 1.63 | 4.30 / 3.06 / 12.5 / 31.0 | 5.6 |
  | V2 velocity + z integral + limits 8 N | 1.56 | 3.24 / 3.47 / 4.61 / 14.3 | 7.3 |

  (frictionless: 0.57 mm, 3.0 / 3.0 / 10.0 / 22.1, circle 6.8.) Velocity compensation restores the
  translational compliance and removes almost all friction lag while moving; it does nothing at rest
  (stiction), which the explicit integral handles (V2). Over-compensation at friction ×0.7 makes the arm
  softer but stays stable.
- V2 is **not** good enough (user): the trace shows it gets **stuck** at ~1 mm by 2.5 s (no joint moving):
  the stiction deadband, K·e = 2500 N/m × 1 mm = 2.5 N cannot break 0.4–1.3 Nm per joint, and the integral at
  350 builds only 0.35 N/s at 1 mm.
- Batch 4, integral speed (velocity comp., 8 s step holds; worst final error, behavior):

  | integral weight (limit) | worst at 8 s | behavior |
  |---|---|---|
  | 350 (8 N) | 3.30 mm | stuck ~1 mm, then a 2.3 mm slip at 7–8 s (wind-up breaks stiction, overshoots) |
  | 1000 (8 N) | 0.85 | converges 0.2–0.7 mm, up to 9 stick-slip bursts per step |
  | **3000 (8 N)** | **0.64** (most 0.11–0.41) | < 1 mm in ~2–3 s, 1–6 small slips per step |
  | 3000 (15 N) | 0.67 | similar, occasional jumps up to 2 mm |

  Sub-mm is reachable with friction, but the last fraction comes as stick-slip jumps (friction limit cycle,
  size depends on PhysX's stiction model). A fast integral = very high low-frequency stiffness (rigid for
  slow loads up to the clamp), so accuracy at rest and compliance at rest cannot come from one fixed set of
  gains → **gate the integral**: on in free space (velocity comp. + weight ~3000), off in contact
  (`integrator_limits` 0, velocity comp. stays). The MPC knows the phase → part of the task 3 interface.
- **Windup** (user question): yes. Cases: large moves saturate the integral (masked by the reset on every new
  reference_pose, which also means streamed MPC references never build an integral), blocked motion/contact
  winds it to the clamp → jump on release, stick-slip = small-scale windup. Added conditional integration
  params (`integrator_windows`, `integrator_velocity_window`, `integrator_freeze_on_saturation`,
  `integrator_leak`, `integrator_reset_on_target`; defaults = old behavior) and a suite `windup` test
  (hold 15 N 3 s, release). Batch 5 (velocity comp., integral 3000 / 8 N, steps held 8 s):

  | config | worst step | windup jump x / z | pushes Fx/Fy/Fz/Tz | circle |
  |---|---|---|---|---|
  | B0 original | 5.39 mm | 0 / 0 | 1.62 / 2.68 / 6.24 / 15.9 | 10.7 |
  | W0 unconditional | 0.89 | **2.90 / 7.01** | 1.20 / 1.14 / 2.71 / 19.6 | 7.1 |
  | W1 conditional (3 mm, 1 cm/s, freeze, leak 2/s) | 0.55 | 0.33 / 0.00 | 3.92 / 3.22 / 11.5 / 17.2 | 7.3 |
  | **W2 = W1 + no reset on target** | **0.38** | **0.09 / 0.00** | 3.92 / 3.96 / 11.3 / 19.5 | 7.3 |

  W2 costs: t90 1.05 → 1.3 s, step overshoot 1.3–3.1 %, settling still by stick-slip (4–5 bursts per step,
  one 1.9 mm transient); small contacts (< 3 mm deflection) still stiffened → gating in contact still useful.
- **Isaac config now W2** (`isaac_sim_controllers.yaml`); real-robot config unchanged. Regression hold/reach:
  hold 0.00 mm, reach **0.11 mm** (was 2.2 mm), rot err 0.0082 rad (was 0.0035).

### 2026-10-22 (evening): identification package, impedance test suite, controller audit
- **Published friction values compared** (details + sources in `docs/SYSID.md`): Franka publishes none
  (URDF `friction 0.2` for all joints = placeholder); upstream identification 0.42–1.29 Nm; Menagerie FR3
  frictionloss 1.14/0.76/0.44/0.25 Nm, armature 0.195/0.074 (3× below `motor_inertia·gear²` = 0.606/0.206,
  unresolved); Gaz 2019 Panda φ1/2 0.15–0.64 Nm. Plan: identify on the real FR3 through FCI.
- **New package `ci_mpc/ci_mpc_sysid`**: `JointIdController` (generic interfaces, runs in sim and on
  franka_hardware; sweep / breakaway / sine per joint, safety limits, log topic), `run_joint_id.py`,
  `fit_joint_id.py`. Joint parameters now live in `ci_mpc_sysid/config/fr3_joint_params_sim.yaml`, which
  `prepare_scene.py` reads (`--params`, `--no-friction`).
- **Validation, joint 7 in sim** (truth = scene values): static 0.550 (0.534, +3.0 %), Coulomb 0.537 (+0.5 %),
  viscous 0.436 (−3.0 %), armature 0.210 (+2.1 %). Static needed onset back-dating (+13 % with the
  controller's stop-detection torque).
- **Full 7-joint validation in sim:** Coulomb 0.0–0.4 %, viscous 0.1–2.0 %, armature 2.1–3.7 %, static 1.4–4.7 %
  (`ci_mpc_sysid/results/sim_validation_2026-10-22.yaml`). Fix that got there: select sweep samples by measured
  |ddq| < 0.05 rad/s² (time-based selection: viscous 10–23 % off on j1–4; joint friction+armature regression:
  up to 40 % off, dropped).
- First full 7-joint run lost at joint 5: the sim script's 600 s wall timeout ended Isaac, the recorder only
  saved at the end. Fixed (timeout 7200 s, recorder saves on interruption). Also: editing
  `run_impedance_test.sh` while a run executes it corrupts that run (bash reads incrementally).
- **Controller audit (sim usability):** works: impedance law, integrator, clamps, rate limit,
  `reference_pose`, `control_mode` 0/2/3. Does not work in sim: mode-1 automatic contact switch (needs
  Franka's `o_f_ext_hat_k` from `franka_robot_state_broadcaster`, nothing publishes it), friction
  compensation (commented out upstream), gripper (not driven). Force clamps ±18 N / ±9 Nm / ±2 Nm (tool z)
  → the controller is a spring only for ~7 mm at K 2500. z has K 1000 and **no integral term**.
- **Impedance suite (`scripts/impedance_suite.py`), with identified friction (GUI run):**
  steps 5 cm: final err after 4 s 3.0–3.9 mm (x/y), 4.4–5.5 mm (z), all undershoot; rotations 0.3 rad:
  0.006–0.021 rad; circle r 5 cm / 5 s: 36.5 mm RMS vs commanded (input filter alone 26.6 mm),
  **11 mm RMS vs the filtered reference** (damping acts on absolute velocity, not velocity error → lag
  ≈ D·v/K); pushes 10 N: effective stiffness 6180 / 3730 / 1600 N/m vs K 2500 / 2500 / 1000 (stiction
  carries part of the load), Tz 1 Nm: 63 vs 45 Nm/rad; mode 2 3 N push: 0.57 mm vs 3.3 mm predicted.
  The pass criteria assumed a frictionless arm.
- **Friction ablation (same suite, scene without friction):** steps 0.05–0.57 mm, rotations 0.007–0.011 rad,
  Fx/Fy 10 N → 3.00/2.99 mm (predicted (10−2.5)/2500 = 3.00), Fz → 10.02 mm (10/1000), Tz 1 Nm → 22.05 mrad,
  mode 2 → 2.86 mm (3.33 predicted), circle 6.8 mm RMS vs filtered reference. **The controller matches its
  equations exactly; friction causes the 3–5 mm steady errors and the higher apparent stiffness.**
  Rotational stiffness is K/2 per rad (error = quaternion vector part ≈ θ/2): predicted Tz deflection
  (1 − 0.5)/(45/2) = 22.2 mrad vs 22.05 measured. The circle lag without friction (6.8 mm) comes from damping
  on absolute velocity (task 3: damp the velocity error).
- Consequence for the real robot: precision is limited by friction handling (friction compensation, z has no
  integral term, integral clamps ±2.5 N ≈ 1 mm at K 2500), so the real-robot identification matters.
- Isaac GUI works (`GUI=1`); first GUI start 89 s (shader compile). RTF GUI 0.51 vs headless 0.55 (GPU free):
  rendering every physics step, not the window, limits speed.

### 2026-10-22 (later): identified joint friction in the sim
- User decision: use the **identified** friction (controller header `static_friction`, `coulomb_friction`,
  `beta`; upstream author's FR3), not Franka's URDF `<dynamics>` (`friction 0.2` for every joint = placeholder,
  units undocumented). Earlier claim "~1 Nm on joints 5 and 7" was wrong: identified j5 1.29, j7 0.53 Nm.
- `prepare_scene.py` applies `PhysxJointAxisAPI:angular`: staticFrictionEffort = static, dynamicFrictionEffort =
  Coulomb, viscousFrictionCoefficient = beta·π/180 (PhysX unit Nm·s/deg). Not representable, left out:
  `offset_friction` (asymmetric bias, j2 −0.70 Nm) and the LuGre states. `--no-friction` removes it.
  Scene backup before friction: `fr3_scene.usd.bak-armature`.
- Open-loop check, joint 7 at home: 0.30 / 0.45 Nm → no motion, 0.60 Nm → 0.144 rad/s after 0.5 s
  (hand calc with armature 0.206 kg m²: 0.157 minus viscous) → friction active and in the right units.
- Test (no friction compensation in the controller): hold 0.00 mm / 0.0000 rad (stiction), reach final
  **2.2 mm** / 0.0035 rad (was 0.47 mm frictionless), <1 cm in 1.58 s (was 1.47). The error creeps
  1.8 → 2.2 mm from t = 5 to 10 s instead of converging: the integral term does not beat stiction here.

### 2026-10-22 (later): task 4 passes, the fix was FR3 joint armature in the sim
- Ablation (single runs; hold rot drift / reach rot err / reach pos err):

  | scene | nullspace damping | hold rot | reach rot | reach pos | result |
  |---|---|---|---|---|---|
  | no armature | 0 | 0.72 rad | 0.70 rad | 1.1 mm | FAIL |
  | no armature | 0.3 | 0.50 | 0.33 | 1.9 | FAIL |
  | no armature | 1.0 | 0.21 | 0.38 | 2.3 | FAIL |
  | no armature | 3.0 | 1.94 | 0.015 | 1.4 | hold FAIL |
  | **armature** | **0** | **0.0003** | **0.0000** | **0.47** | **PASS** (3 of 3 runs) |
  | armature | 1.0 | 0.0002 | 0.0000 | 0.47 | PASS |

- **Mechanism:** joint 7 velocity reversed sign on 95–99 % of 240 Hz steps (period-2 chatter): the
  controller's rotational damping (`D(5,5) ≥ 2√K`) is explicit, and the bare hand's inertia about joint 7
  is a few 1e-3 kg m², so D·dt/I ≫ 2 → unstable; the ±2 Nm tool-z clamp turned that into a slow 0.2 Hz
  wander. The real FR3 has rotor inertia reflected through the gearbox. Armature = `motor_inertia ·
  gear_ratio²` from the URDF `<dynamics>` tags: 0.606 (j1–2), 0.462 (j3–4), 0.206 kg m² (j5–7). After:
  sign-flip rate 6 %, |q̇7| median 0.002 rad/s.
- Nullspace damping only reduced the elbow self-motion (j1 swing 2.05 → 0.28 rad) and did not fix the
  wrist; with armature it adds nothing measurable. Kept as a parameter (default 0), Isaac config = 0.
- Checked: sim kinematics = Pinocchio FK (0.02–0.04 mm, 0.000 rad at 5 random q), so no axis/frame bug.

### 2026-10-22 (later): controller runs in Isaac; position tracks, orientation drifts
- **Our plugin loads and runs in Isaac's bundled controller_manager** (no ABI problem). joint_state_broadcaster
  + cartesian_impedance_controller active, /joint_states at 4.2 ms (240 Hz), EE at home = (0.3069, 0, 0.4869).
- Three Isaac-side fixes were needed to get there (all in `scripts/isaac/`):
  1. **Controller Manager target must be `/fr3`, not the articulation root `fr3_link0`.** The URDF synthesizer
     (`isaacsim.ros2.control/urdf_synth.py`) collects joints under the target prim; our joints live in
     `/fr3/Physics`, so with `fr3_link0` the URDF had no arm joints → "None of requested interfaces exist".
  2. With `fr3_link0` as target the first `setup_cm` always failed ("did not match any articulations") and a
     retry succeeded; the ROS2ControlManager graph node latches the first failure until Stop→Play. We now call
     `Ros2ControlManager.setup()` directly with retries (`setup_controller_manager()`), graph = /clock only.
     With `/fr3` as target it succeeded on attempt 1.
  3. Play first, set home pose, then start the Controller Manager. `app.close()` can hang on RTX sync in
     headless mode → teardown + `os._exit`.
- **Result (runs 6, 7), nullspace damping 0:** reach position **0.2–0.5 mm** final error, <1 cm in 1.47 s.
  Orientation **fails**: hold rot drift 0.60 rad, reach rot err 0.17–1.12 rad.
- **Mechanism:** joint 7 wanders 0.9 rad (hold) / 2.7 rad (reach) at ~0.2 Hz, rotation error is purely about
  tool z; joints 1–3, 5 swing 1–2 rad during a 15 cm reach = undamped nullspace self-motion. The sim joints
  have zero damping/friction, the controller's nullspace term was commented out, and the tool-z torque is
  clamped to ±2 Nm, so it cannot hold the wrist once the self-motion couples in.
- Added controller param `nullspace_damping` (Nms/rad, default 0 = unchanged real-robot behavior),
  `(I − Jᵀ Jᵀ⁺)(−d·q̇)`; Isaac config sets it. Sweep 0 / 0.3 / 1 / 3 running.
- Also: zero-torque arm drifts before activation (q7 0.785 → 0.675 between home and activation).
- Tools: `check_impedance_tracking.py --dump x.npz`, `CONTROLLER_CONFIG=... run_impedance_test.sh`.

### 2026-10-22 (later): first full Isaac test run, scene had no physics
- Run 1 failed before the controller loaded: `ROS2ControlManager setup failed ... no ArticulationRootAPI
  prim under '/fr3/Geometry/base/fr3_link0'`, then `set_home_pose` crashed (prim path not found).
- **Cause:** `fr3_scene.usd` references `fr3/payloads/base.usda` and carries the `Physics` variant set
  (mujoco / none / physics / physx), but had **no variant selected**. So no physics payload was composed:
  no articulation root, no joints, no rigid bodies (`fr3_link0` was only an `over`).
- **Fix:** selected `Physics = physx` in the scene (backup: `fr3_scene.usd.bak-20261022`). Checked with pxr:
  articulation root at `/fr3/Geometry/base/fr3_link0`, joints 1–7 revolute, drive type `force` with
  stiffness/damping 0 (effort mode), maxForce 87, robot gravity off.
- `run_impedance_test.sh`: the checker now gets stopped if Isaac exits early (run 1 left it waiting forever).
- Isaac headless startup took ~500 s with the GPU shared with the YOLO jobs (94 % util, 5.9 GB free).
  The YOLO jobs stay running (user decision).

### 2026-10-22: Isaac end-to-end test (task 4), in progress
- Added a headless test: `scripts/isaac/run_impedance_test.sh` starts Isaac (`headless_impedance_sim.py`,
  clean `env -i`, `ROS_DOMAIN_ID=42`) and the ROS-side checker `scripts/check_impedance_tracking.py`
  (hold 3 s within 5 mm, then reach target within 1 cm / 0.05 rad in 10 s). The two sides sync through
  files in a temp dir. `scripts/isaac/add_ros2_control_graph.py` builds the Action Graph
  (`On Playback Tick → ROS2ControlManager` + `ROS2 Publish Clock`); also usable from the Script Editor.
- `scripts/isaac_ros.sh` now exposes the workspace plugins: `AMENT_PREFIX_PATH` = workspace + `/opt/ros/humble`,
  `LD_LIBRARY_PATH` = Isaac's bundled Humble libs first, then workspace, then `/opt/ros/humble/lib`.
  `--python script.py` runs a SimulationApp script in the same environment.
- Isaac bundles its own `controller_manager`, `hardware_interface`, `controller_interface`, `rclcpp`, so our
  plugin runs against those, not apt's. ABI mismatch is still the main open risk.
- First run (previous session) was cut off when the session ended, ~12 s into Isaac startup. No result.
- Note: the GPU is shared with the `ski_detection` YOLO training (~8.8 GB + 1.4 GB of 16 GB).

### 2026-10-22: Pinocchio model source (task 2), done
- Branch `isaac-sim-pinocchio` of `cartesian_impedance_control`: `PinocchioModel` (pimpl), params
  `model_source` (franka | pinocchio), `urdf_path`, `ee_frame`, `arm_id`, `enable_input_server`;
  rate-independent timing (integrator `* dt_`, filter `1-(1-a)^(dt/1ms)`, torque-rate limit scaled).
  Configs `config/isaac_sim_controllers.yaml` (240 Hz, pinocchio) and `config/real_robot_controllers.yaml`.
- Sanity check `pinocchio_model_check`: home TCP = (0.3069, 0, 0.4869), matches libfranka.
- **Bug found:** libfranka embeds its own Pinocchio and exports template instances (`ModelTpl`, `DataTpl`)
  with a different layout. If libfranka is linked first, `PinocchioModel` binds to them and crashes in
  `Model::operator=` (`std::length_error: vector::reserve`). Fix: link Pinocchio 4 before libfranka
  (CMakeLists). Same Eigen 3.4.0 on both sides, so that was not the cause.
- libfranka's own Model expects an arm-only URDF (our `fr3.urdf` has finger joints).
- Regression on mock hardware (isolated `ROS_DOMAIN_ID`): update loop runs, effort ≈ 1e-14 Nm at rest,
  torques respond to a reference pose and stay bounded (clamps/anti-windup saturate since mock doesn't move).
  `model_source: franka` path unchanged.

### 2026-11-20 evening: is the tracker's own confidence a usable "perception bad" signal? (offline, no)
User: drop the fixed 1.5 mm neighbour stop; contact is fine if we know where the pins are, rescan only when perception is bad.
Offline test on today's real pushes (`scripts/real/track_error_vs_scan.py`, `track_confidence.py --calibrate`): 26 pushes
followed directly by a scan, tracked list vs scan by assignment match.
- Pushed-pin error: neighbour-contact ends RMS 8.3 mm (n=7, max 18.4 mm, yaw up to 39 deg); other ends RMS 3.5 mm (n=19, max 7.5).
  Unwatched neighbours moved up to 17.7 mm.
- Predictors of that error: ended in contact +0.35, one-camera share +0.25, cam1-cam2 disagreement -0.14, max track step -0.07.
  The camera-disagreement stop fired on 41-100 of 110 pushes and caught the 1244/6 swap only ~22 s in. NOT built.
- Mechanism: when pins touch, both cameras fit the same (merged or wrong) blob consistently, so they agree while both are wrong.
  The tracker has no internal signal for it; contact itself is the best available one.
- Implication: pin_update's sigmas are under-set vs data (clean 2.2 mm vs measured 3.5; contact 6 mm vs 8.3).
  Open with the user: drop the in-push neighbour stop and keep contact -> rescan after (risk: pushing longer on a swapped track).
- Sigma-based neighbour guard replay (`scripts/real/guard_replay.py`, 107 real pushes): fixed 1.5 mm trips 28, k=1 29, k=2 28,
  almost all at the same frame: the measured gap falls from mm to ~0 within a frame or two, so the threshold barely matters.
  The sigma rule differs only next to uncertain neighbours (sigma 6-7 mm): it stops earlier without contact (1142/10 at a 6.2 mm gap,
  1257/7 12.6 vs 30 s) and, for close starts, misses a real contact (1549/7). No gain; not built.
- Graspable stop buffer sweep (e2e line, 16 scenes, merged code, `declutter_e2e/buf_ab`): 2 mm 122/125 (14/16), 175 pushes,
  60 scans, 3 final-check fails | 3 mm 122, 178, 61, 5 | 3.5 mm 122, 178, 61, 5 | 4.5 mm 123 (15/16), 180, 64, 6.
  No gain in the sim: its tracker noise (0.7 mm) is already inside the 2 mm buffer, so it cannot show the real case
  (1549: end error 3.5 mm RMS, two pins stopped at 12+2 mm scanned at 12.5 mm). Default stays 2 mm; the 3.5 mm buffer can only
  be judged on the robot (runner `--stop-buffer 0.0035`, no code change).

### 2026-11-21 online perception error model (pin_update.py --learn; opt-in use DECLUTTER_LEARN_SIGMA=1)
User idea: learn the current perception errors online. Ground truth = the scan that directly follows a push (same camera
system, so shared biases such as hand-eye stay invisible; contact / gripper width would be independent, not done).
- Offline first: the systematic part of the tracking error is small (y +1.1 +- 0.4 mm, x n.s.) vs ~3 mm random, so a bias
  correction would gain little (RMS 3.5 -> ~3.3 mm). Learned instead: the ERROR MODEL that drives rescans.
- Errors are heavy-tailed (swaps): a mean-square sigma blew up to ~6 mm (replay: rescans 15 -> 38 of 94). Now a mixture per
  situation (track / touch / stale): robust core sigma (Rayleigh median of inliers, scan noise removed, NU0=4 prior) +
  p_out (Beta prior) + outlier sigma; risk sampling draws from the mixture (common random numbers vs fresh-scan sigmas).
  Two-pass outlier cut starting from the prior (e2e smoke: 0.7 + 28.3 mm made a median-of-2 core 7.3 mm).
- Loop: after every scan, learn from the push RIGHT before it (LEARN_FROM, cleared per push / after learning); model file
  $PIN_SIGMA_MODEL (robot default ~/ci_mpc_runs/real/pin_sigma_model.json; each e2e run its own file).
- Replay (`scripts/real/sigma_learn_replay.py`, 94 real pushes 11-19/20; first version paired pushes across runs = fake
  36-85 mm errors, fixed): learned track sigma 2.15 mm, p_out 0.02 (fixed 2.2); touch 4.2 mm, p_out ~0.05 (fixed 6.0).
  Rescans: fixed 15 | learned causal 20 (start-up transient with 3 samples + 0.22-0.23 borderline cases) | learned steady 14.
- Verdict: the constants were already right; the model's value is adaptivity (calibration / lighting / tool drift), not
  fewer rescans today. Recording always on; use opt-in after ~20 observations on the current setup.

### 2026-11-23 21:43 — night1 Isaac batch stopped (tainted)
- Stopped after 15/33 runs (s0–s4 of PDGffa / PDGffaMulti / PDGexec). src-f1: on scenes 0–4, PDGffa gets 18/29 graspable with 0–1 of 8 pushes reached, vs qd2 PDGffa 26/29 with 3–6 reached; most stops are 'push / time limit'.
- Two confounds:
  - (a) src-f1's descent guards (c3_z_measured, c3_vertical_first, repos_target_check, repos_vertical_descent) are default-on in every config;
  - (b) load average ~42 on 32 cores from src-f1's concurrent guard_diag.
- Results kept in night1/ but are not to be used. Restart as night2 alone, after src-f1 decides which guards become opt-in.
- Correction (src-f1, 21:50): the load came from night1 itself. Load was already 39 before guard_diag started. Each C3+ eval-pool worker had uncapped BLAS (330–460 % CPU); 3 instances × eval_workers 2 oversubscribed the 32 cores (RTF 0.37 vs qd2 0.26).
- Fixed in df377ee: c3plus_batch ENV now sets OMP/OPENBLAS/MKL_NUM_THREADS=1 for all children.
- 22:05: since e36e7b8 the robot executor stack must pass the four descent guards explicitly: cp.c3_z_measured=True, cp.c3_vertical_first=0.002, cp.repos_target_check=True, cp.repos_vertical_descent=True. src-f1 chose explicit flags (opt-in) over a robot-side default.

### 2026-11-23 ~22:40 — pipeline review (user: "step back, real issues vs patches, SotA")
- docs/PIPELINE_REVIEW_2026-11-23.md, plus docs/research/pin_patch_inventory_2026-11-23.md and pin_pushing_sota_2026-11-23.md.
- ~145 patches; ~44 compensate for a C3+ plan that is not physical for a light pin (RC1 + RC2), ~38 for tip/pin geometry near contact plus the approach (RC3 + RC5).
- The only repeated closed-loop win is ForceAdapt (it puts the set-point into the pin).
- SotA: singulation systems use straight push primitives + re-observe; none uses CI-MPC.
- Proposed: option A (5-state push primitive executor) as a new executor / baseline, A/B against the C3+ executor stack. User decision pending (goal = decluttering vs C3+ result).
- The SotA memo's rolling hypothesis is refuted by the pin geometry (11-17 entry).
- 22:35 — night2 started (night2_queue.sh, alone, load 0.9): 33 runs (PDGffa / PDGffaMulti / PDGexec × 11 seeds), with BLAS caps (df377ee) and guards opt-in. PDGexec has 3 guards; c3_z_measured was dropped (e0e6c57; push_env: alone 56 vs 94 % reached). Robot command: drop `--set cp.c3_z_measured=True`.

### 2026-11-24 ~02:35 — night2 Isaac A/B (clean: alone, BLAS caps, guards opt-in; scenes 0–10, cap 8)
| config | scenes all graspable | pushes reached | repos/push | ADMM viol | sim s | moved mm |
|---|---|---|---|---|---|---|
| PDGffa (qd2 behaviour) | 8/11 | 56/67 (84 %) | 5.9 | 1.4 | 367 | 32.5 |
| PDGexec (executor stack, 3 guards) | 6/11 | 13/68 (19 %) | 5.1 | 1.9 | 603 | 12.1 |
| PDGffaMulti (multi-object, nearest neighbour) | 5/11 | 8/69 (12 %) | 4.8 | 23.5 | 569 | 23.7 |
- Reference: qd2 PDGffa got 9/11 and 54/64; exec1 line executor PDGc8L got 9/11, 50/52, 45 s.
- PDGffa reproduces qd2, so the night1 collapse was the guards plus the load.
- **PDGexec loses clearly** (13 vs 56 pushes reached). Its pins move less (12 vs 33 mm collateral), so the executor stack pushes less, not more carefully. The robot executor stack (1658 / 1749 / 1826) has no Isaac support.
- **Multi-object C3+ loses.** Its ADMM violation is 23.5 vs 1.4: the multi-object plans don't converge, consistent with the phantom neighbour motion (ci-mpc-e2, 11-23).
- Pipeline review updated: the line executor already exists (exec1 PDGc8L), and the user decided on 11-19 that C3+ stays with the line executor as a reference.

### 2026-11-24 ~09:40 — pinpush_0901: PIN_VERIFY abort and scan crash fixed (tool_session_real)
- **pinverify:** the push ends with the tip ~3.1 cm up, and the direct joint-linear move to the look pose started below --tool-clear (4 cm) → plan check FAIL → abort.
  - Now it lifts straight up first (relaxed: never below where it is now minus 3 mm), then makes the normal strict move to the look pose.
  - New dry-run check `tool_session_real.py pinverify --dry-run`: from 3 push-end poses, old (direct move) FAIL ×3, new (lift + look) OK ×3.
- **pinsee fallback crash (KeyError 'camera_1'):** wrist camera_1 stopped answering over USB at 09:03:09, 70 s into the session ('Device response size(0)', 255 errors in camera_1.log). The scan planner then indexed its missing intrinsics.
  - Now pinsee aborts with the reason (which camera, see its log, replug).
  - The camera drop itself is hardware or USB; it needs a replug or restart.

### 2026-11-24 ~10:15 — line-executor robot port; planner outcome model; 0937 fixes (src-40132)
- **Line executor (user-approved reference baseline; C3+ stays):** `push_c3plus_real.py --executor line` (324b1f0) runs push_c3plus._line_step (Isaac PDGc8L).
  - Robot additions, opt-in; Isaac defaults are byte-identical over 300 steps vs the old code:
    - set-point lead cap `--line-lead 0.002` (≈ 5 N at K 2500);
    - standoff landing check `--line-clear 0.002` against all pin footprints, own pin included (3.5 / 4.5 / 2.5 / 5.5 cm behind; else the roomiest).
  - ForceAdapt / ff-force are forced off; the runner skips its own descent (the line does standoff → vertical descent).
  - push_env `planner=dict(executor="line")`.
  - Closed-loop check `scripts/rl/line_check.py` (logged robot starts, C3+ robot settings vs line) is queued under the robot guard. No robot command until it passes and a fake-robot run checks the runner path.
- **Push outcomes on the robot** (`scripts/real/push_outcome_fit.py`, 130 pushes, 30 runs; `~/ci_mpc_runs/real/push_outcomes.json`):
  - the pin covers a median 0.42 of the planned distance; 38 % stop before half of the first-graspable point;
  - |side| median 5.1 / p75 11 / p90 19 mm;
  - end error vs target 24 mm median; vs the first graspable point on the line 18 mm.
- **pin_plan opt-ins (dfef9b5):**
  - DECLUTTER_REALISTIC=1: plans with landings at the first graspable point and scores fragility (±12 mm sideways, early stop at 50 %, W_FRAG 40); forces the lookahead, now parallel (5 forked workers: 0853 scan 18.6 s).
  - DECLUTTER_COMMIT=1: a step whose later steps need its target becomes 'loosen' (runner pushes to the target). 0937: pins 5 / 1 were re-pushed as blockers, 49 / 79 s each.
  - A/B: `scripts/real/plan_outcome_sim.py`, the real pin_plan loop on 48 robot first scans, outcomes from the robot data. Running under the guard.
  - A smoke test before a sim fix had blocker steps not moving; that test is void.
- **0937 abort 'no /joint_states'** in the full-scan fallback is the DDS discovery miss at process start; the robot was fine. declutter_loop now retries the scan once, as the push runner already did (8 past sessions).
- **0901 PIN_VERIFY abort:** fixed earlier (ed6611a). camera_1 USB reset at 09:03:08; the device is present again.
- 10:05 — **line_check** (push_env, 41 logged robot push starts × 4 seeds; robot tracker model, e 1.0, 2 mm tool offset):

  | | success | neighbour | landing | repos/push | t median | timeouts |
  |---|---|---|---|---|---|---|
  | C3+ (robot settings) | 41 % | 19 % | 6 % | 1.6 | 14 s | 34 % |
  | **line (robot port)** | **78 %** | 18 % | 1 % | 2.5 | 5 s | 3 % |
  | robot log (C3+) | 66 % | 27 % | 15 % | 2.4 | 7 s | |

  - The env is pessimistic for C3+ (calibration fail), so compare the two executors with each other, not with the robot.
  - The line executor passes the closed-loop check: no stalls (timeouts 34 → 3 %) and almost no landings (6 → 1 %).
  - Next: fake-robot check of the runner path (`scripts/real/line_fake_check.py`), which waits for the robot to be idle 5 min.
- 10:55 — **Line executor final checks:**
  - fake robot 8/8 reached, 0 aborts, tip ≥ 7.9 mm, t 3–17 s. v1 was 5/8 (near-goal re-approach dither, yaw-gated goal) → fixdir + position-only. v2 was 7/8 (parked beside the goal) → re-approach when past it.
  - line_check v2: line 80 % / landing 0 % / timeouts 2 % / t 3 s vs C3+ 41 % / 6 % / 34 % / 14 s.
  - → robot command given to the user: `--executor line`, same planner.
- 10:37 — **Planner A/B, base vs DECLUTTER_COMMIT** (plan_outcome_sim, 48 robot scans × 2 seeds, robot push outcomes):

  | | all graspable | graspable pins | replans per run |
  |---|---|---|---|
  | base | 59 % | 674/804 | 4.5 |
  | commit | **67 %** | 726/804 | 4.0 |

  - Paired: +0.54 graspable pins per run [0.23, 0.90]; replans −0.54 [−1.09, 0.00]; pushes −0.22 (n.s.).
  - Commit wins. Candidate for the robot after the line run (one lever per run). REALISTIC A/B running.
- 12:38 — **Planner A/B, base vs DECLUTTER_REALISTIC** (same harness):
  | | all graspable | graspable pins | plan time per run |
  |---|---|---|---|
  | base | 70 % | 709/804 | 199 s |
  | realistic | 74 % | 719/804 | 393 s |
  - Paired: +0.10 graspable pins [−0.24, 0.42]; replans +0.04 [−0.56, 0.69].
  - **Realistic: no measurable gain at twice the planning time → not recommended.** The landing model does not reduce replans: the robot's residual scatter (|side| p75 11 mm, 38 % early stops) breaks later steps either way, and the fragility term cannot avoid that in dense piles.
  - Commit (above) is the planner change that helps.
- Harness note: the outcome RNG was seeded with Python's hash(scene), which is salted per process. Paired runs drew different outcomes (more noise, no bias), which explains base 59 % vs 70 % between the two A/Bs. Fixed (crc32).
- Process note: my robot guard resumed the frozen realistic sim at 12:23 while Isaac app1 (src-f1) was running, about 15 min at 8 workers. Told src-f1.
