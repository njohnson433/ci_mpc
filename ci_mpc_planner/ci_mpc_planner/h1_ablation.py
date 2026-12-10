"""Ablation chain under the S1 / H1 protocol (user 2026-12-10, item 3): the run definition shared by the Isaac batch
(scripts/isaac/c3plus_batch.py builds ABL_* configs from it) and the vectorized sim (imports this module). Data + small
helpers only, no Isaac / ROS imports. Prepared, NOT launched.

Cumulative chain, one lever per step, from Push Anything's released planner settings to PDS2 ("ours"):
  A00 released settings (PAS + robot-matched runner: clutter-aware sampler obstacles, workspace box)
  A01 + neighbours in the planner model          A02 + ranking ("prefer behind" candidate weight)
  A03 + contacts from the measured gap           A04 + sampling distances (clearance 7.5 mm AND landing 8 mm)
  A05 + no unreachable candidates / vertical descent (= R1844)
  A06 + lam_nonneg   A07 + ground_dissipative   A08 + lam_off_gap   A09 + close_gap
  A10 + quasi-static ranking (rank_rollout qs, rank_cost position)
  A11 + robot repositioning (repos height 3 cm, speed 0.1 m/s)  -> = PDS2 (checked by test_h1_ablation.py)
A11 is not in the user's list: ROBOT_1706 (PDS2) also changes the repositioning, so without it the chain would not end
at PDS2. Old chain (PROGRESS 2026-12-10 "paper numbers"): A04 was two steps (C: clearance, L: landing / "buffer"); the
user's list names one "sampling distances" step, so both are here (split = one more step).

PROTOCOL (every step, so only the step's lever differs): H1 protocol (attempt = one planner goal, true pose within 5 mm
AND 0.1 rad, 90 s; no graspable stop / neighbour guard), stop-and-go K 4 (settled state, runner-driven first contact at
the h1_coarse standoff, hand-yaw cost), reach map ON for goal selection in every step (old chain: switched on only at
the R1844 step, confounding it), measured tool radius 3.184 mm, qp_solver hpipm, cp.switch_on_infeasible (no effect
with hpipm: it never returns an infeasible current plan), final_zero_tol 0, eval_workers 4 (compute only).
Scales: part scale (s = ||A|| / ||D|| of the true mass) and the best global s of the coarse pass (BEST_S: PLACEHOLDER).
Scenes: the pin tuning set (scripts/h1/scenes/tuning.json, 62 batch seeds), 1 replicate (as the coarse pass's pin).
"""
from __future__ import annotations

from . import h1_coarse as H1C

BEST_S = 0.13                 # PLACEHOLDER (pin best so far, PDS2 smoke): set to the coarse pass's best global s
BEST_S_IS_PLACEHOLDER = True
N_REPS = 1

# push_c3plus argv of the released start point (= c3plus_batch _PAS + _ROBOT; _C3N7 base params come from the batch)
RELEASED = ["--admm", "3", "--g-scale", "1.0", "--set", "c3.rho_scale=3.0", "--set", "cp.w_Q=80.0",
            "--set", "cp.w_Q_pos=50.0", "--set", "cp.progress_drop=0.5", "--set", "cp.progress_loops=16",
            "--set", "cp.buffer_distance=0.0186", "--set", "cp.sample_clearance=0.0106", "--set", "cp.repos_height=0.1064",
            "--set", "cp.repos_speed=0.18", "--set", "cp.repos_eval_contact=-1.0", "--set", "cp.policy_c=()",
            "--set", "cp.policy_r=()", "--set", "cp.policy_s=()", "--set", "cp.sample_parts=()",
            "--clutter-aware", "--obs-r-min", "0.004", "--set", "pp.n_obstacle=0", "--set", "cp.obstacle_clearance=-1.0",
            "--set", "cp.pos_tol=0.005", "--set", "cp.yaw_symmetry=6.283185307179586",
            "--set", "cp.ws_lo=(0.22,-0.38)", "--set", "cp.ws_hi=(0.78,0.38)",
            # old-protocol runner flags kept so the chain matches the batch configs; inert under --protocol h1 /
            # stop-and-go (no graspable stop / neighbour guard, 90 s attempt limit, latency drawn by the episode)
            "--neighbour-guard", "0.0015", "--stop-graspable", "--timeout", "120", "--min-plan-latency", "0.10",
            "--set", "c3.scale_fixed=0.043"]

# (id, label, argv added on top of the previous step)
STEPS = [
    ("A00", "released settings", []),
    ("A01", "+ neighbours in the planner model",
     ["--multi", "1", "--set", "cp.extra_stay=1.0", "--set", "pp.mu_oo=0.3", "--set", "cp.sample_objects=primary",
      "--multi-static", "--min-plan-latency", "0.30"]),
    ("A02", "+ ranking (prefer behind)", ["--set", "cp.policy_s=(1.26,0.0,0.0)"]),
    ("A03", "+ contacts from the measured gap", ["--set", "c3.seed_oo=True"]),
    ("A04", "+ sampling distances", ["--set", "cp.sample_clearance=0.0075", "--set", "cp.buffer_distance=0.008"]),
    ("A05", "+ no unreachable candidates / vertical descent",
     ["--set", "cp.reach_min=0.15", "--set", "cp.c3_vertical_first=0.002"]),
    ("A06", "+ lam_nonneg", ["--set", "c3.lam_nonneg=True"]),
    ("A07", "+ ground_dissipative", ["--set", "c3.ground_dissipative=True"]),
    ("A08", "+ lam_off_gap", ["--set", "c3.lam_off_gap=0.010"]),
    ("A09", "+ close_gap", ["--set", "cp.close_gap=True"]),
    ("A10", "+ quasi-static ranking", ["--set", "cp.rank_rollout=qs", "--set", "cp.rank_cost=position"]),
    ("A11", "+ robot repositioning (= PDS2)", ["--set", "cp.repos_height=0.03", "--set", "cp.repos_speed=0.1"]),
]

# protocol argv, identical for every step (see the docstring); the H1 flags and stop-and-go flags as in c3plus_batch
PROTOCOL = ["--protocol", "h1", "--set", "cp.ang_tol=0.1", "--artifact-travel",
            "--stop-and-go", "--set", "cp.use_predicted_x0=False", "--set", "cp.progress_window_s=5.1",
            "--sg-first-contact", "runner", "--sg-hand-yaw", "cost", "--sg-k", "4",
            "--ee-radius", "0.003184", "--set", "cp.eval_workers=4",
            "--set", "cp.switch_on_infeasible=True", "--set", "c3.qp_solver=hpipm"]


def scales():
    """[(tag, c3.scale_fixed)]: part scale and the best global s."""
    return [("p", 0.0), ("s" + H1C._tag(BEST_S), BEST_S)]


def step_argv(k):
    """cumulative argv of step k (released + steps 1..k), without the protocol and the scale."""
    out = list(RELEASED)
    for _, _, d in STEPS[:k + 1]:
        out += d
    return out


def argv(k, scale):
    """full planner argv delta of (step k, scale value) on top of the batch's base (_C3N7): later --set wins."""
    return step_argv(k) + PROTOCOL + ["--set", f"c3.scale_fixed={scale}"] + \
        (["--sg-start-head", f"{H1C.STANDOFF}"] if H1C.STANDOFF else [])


def overrides(args):
    """{'c3.x': value_str, 'cp.y': ..., 'pp.z': ...} of the --set pairs (last one wins) + [other args]."""
    sets, other, i = {}, [], 0
    while i < len(args):
        if args[i] == "--set":
            k, v = args[i + 1].split("=", 1)
            sets[k] = v
            i += 2
        else:
            other.append(args[i])
            i += 1
    return sets, other


def config_name(k, scale_tag):
    return f"ABL_{STEPS[k][0]}_{scale_tag}"


def scenes():
    return H1C.pin_scenes()


def runs():
    """[dict(step, label, scale, scene, rep)] of the whole chain."""
    return [dict(step=STEPS[k][0], label=STEPS[k][1], scale=t, scene=sc, rep=r)
            for k in range(len(STEPS)) for t, _ in scales() for sc in scenes() for r in range(N_REPS)]


def batch_runs():
    """[(config name, batch seed)]."""
    return [(f"ABL_{r['step']}_{r['scale']}", r["scene"]) for r in runs()]
