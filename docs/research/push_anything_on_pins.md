# Push Anything on 22.6 g pins in clutter: assumptions that do not hold

Push Anything (DAIRLab sampling C3+, `docs/research/dairlib_anything_params/`) was built and tuned for 1 kg letter-shaped
objects (G / R / A / S, longest footprint side 0.135-0.149 m) on an open table, pushed by a 19.5 mm-radius sphere. Our
task: 22.6 g steel pins (39 x 10 mm, 4:1) in clusters with 1-30 mm gaps, pushed 3-7 cm by a 3.04 mm screwdriver tip
(mu_ee 0.2). Each point below names the PA setting, why it breaks here, the evidence, and what we use instead.
Evidence = robot runs (`~/ci_mpc_runs/real/mpc_free/pinpush_*`) and offline replays (`scripts/sim/multi_pin/`); details in
`docs/PROGRESS.md` (dates given).

| # | PA setting | Why it breaks for pins in clutter | Evidence | Ours |
|---|---|---|---|---|
| 1 | LCS scale s = ‖A‖/‖D‖ (per object mass) | s ∝ mass: the ADMM penalties act as 1/s², slip ~1950x stiffer for the pin than for 1 kg; plans do not push | Isaac 9/166 goals vs 80/114 with s fixed (11-26) | `c3.scale_fixed=0.043` (the 1 kg value) |
| 2 | Sample clearance 27 mm / landing buffer 35 mm (pusher **centre** to object surface) | Set for a 19.5 mm sphere: 7.5 / 15.5 mm surface gaps. Copied to a 3 mm tip they meant 24 / 32 mm; scaled to our tip (10.6 / 18.6 mm) the 7.5 mm surface gap still blocks the spots behind a pin in a cluster | 1225 / 1229: 400/400 samples in front with 27 mm; 1643_2: 42 behind vs 1328 in front with 10.6 mm (neighbours 13.7 / 20.9 mm) (12-01) | clearance = tip radius + our measured 3 sigma pose error (4.4 mm, `approach.py`) = 7.5 mm centre (12-01); behind-the-pin samples +25-50 %, 1626 state 1 -> 44 / 400; landing buffer from the same rule, tip surface 5 mm (>= 4.4) from the pin = 8 mm centre (plans reach the real pin 80 % when C3 starts 0-6 mm away vs 3-26 % beyond, 1524) |
| 3 | Position/pose cost switch at 5 cm from the goal | A 39 mm pin with 3 cm declutter goals is in the pose phase from the start: any push turns the pin slightly and the orientation cost makes "no push" cheapest | 1438: pose phase 1289/1289 cycles; behind 387-457 vs front 81-88 (orientation 301-376) (12-01) | open (switch scaled to the object size tested; alone not enough) |
| 4 | Candidate ranking by rollout cost, no side preference | For a light thin pin a real push from behind spins it more than it gains toward a 3 cm goal within the 0.5 s horizon, so spots in front rank cheaper | Isaac NOS: without the learned "prefer behind" weight 29 vs 51 / 66 scenes done (12-01) | learned `cp.policy_s=(1.26,0,0)` |
| 5 | Cold start delta = 0 for every pair (incl. object-object) | The first QP is asked to close the pin-NEIGHBOUR gap too; with the cheap fake force the forecast pin moves toward the neighbour, away from the goal, and the tool lock holds the tip at that forecast | 1604: knot-1 forecast toward the neighbour cos +1.00, toward the goal -0.51 (12-01) | `c3.seed_oo` (object pairs start at their measured gap): forecast toward the goal +0.75..+0.94, 1626 5 / 6 pushes |
| 6 | Tool contact with the NEAREST object only | In a cluster a neighbour is often nearer than the pushed pin: the plan then has no tool contact with the pin it should push | 1524 push 2: real-pin reach 9 % (nearest) vs 100 % (all) in replay (12-01) | open (`pp.ee_contacts=all` worse on the robot: 1544 1 / 5) |
| 7 | Whole-perimeter sampling, near-square objects | On a 4:1 pin most of the perimeter is long side; contacts near an end turn the pin; with mu 0.2 the tip cannot steer it | 832 moving samples: pin vs goal cos +0.11, contact at |s| 0.82 of the half length, 89 % of tip motion outside the friction cone (12-01) | open |

Not a PA limitation but a consequence of 1 with a light object: the consensus penalty on a FORCE scales with mass, so a
fake table force that would cost PA a lot is ~1950x cheaper on the pin and the plan moves the pin instead of the tip
(planner mass 1 kg: real-pin reach 0 -> 100 %, 1459). A split scale fixed it in replays but not the robot outcome and was
removed (12-01).
