"""H1 coarse pass (user 2026-12-10): the run definition shared by the Isaac batch (scripts/isaac/c3plus_batch.py builds
its configs from it) and the vectorized sim (imports this module). Data + small helpers only, no Isaac / ROS imports.

H1: the right contact-force scale s depends on the object (mass). Per object (and per cube mass) every planner
variant below runs on the same scenes; everything else is PDS2 ("ours": the robot's planner configuration of
pinpush_1706, runner-driven first contact with the generalized approach rule, hand-yaw cost, S1 lockstep K 4 (stop-and-go during the coarse pass; plain lockstep at 100 Hz from 12-12),
qp_solver hpipm, cp.switch_on_infeasible, final_zero_tol 0), except the two intentional osqp references.

Objects: the training split without rolling / tipping objects (marker, mustard out): nut 6 g, pin 22.6 g, cube 50 g,
T 50 g, wrench 252 g. Mass sweep (sim only): cube_wood with every body at 5 / 22.6 / 50 / 200 / 500 / 1000 g (the 50 g
point IS the cube object; inertia follows from the colliders in PhysX, planner mass = true mass).
Scenes: pin = the 62-scene tuning set (scripts/h1/scenes/tuning.json batch seeds; 1 replicate); every other object and
mass = declutter layouts 0-19 of scripts/isaac/object_set_layouts.json, 3 replicates each (replicate r: planner +
episode seeds = scene seed + 7919 r, same scene); pa_T (user 12-12): the T layouts 0-19 overlap under the 12-11 box
colliders; the layouts where every config started from the same scene, no body was thrown and goals exist are kept
(T_KEEP, vec session confirms the list), every voided one is replaced by a clean layout from
scripts/h1/scenes/tuning_layouts_pa_T_v2.json (seeds 320.., in order; 0 overlap, spawn-checked).
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))

OBJECTS = ("pin", "nut_m8", "cube_wood", "pa_T", "ycb_wrench")
MASS_SWEEP_OBJECT = "cube_wood"
MASS_SWEEP_G = (5, 22.6, 50, 200, 500, 1000)          # 50 g = cube_wood's own mass (shared with the object runs)
S_COARSE = (0.005, 0.015, 0.043, 0.13, 0.4, 1.49, 4.47)   # fixed s (lam and eta); every other step of H1_S
CETA_COARSE = (0.043, 0.13, 0.4, 1.49)                # two-scale: lam at the part scale, eta at c_eta
N_LAYOUTS, N_REPS_OBJECT, N_REPS_PIN = 20, 3, 1
# kept T layouts (vec session 12-12, ~/ci_mpc_runs/vec_env/tspawn/keep_layouts.json): all 39 runs of a layout start
# from the same scene (first-frame xy within 0.3 mm), no body displaced > 50 mm, every run has goals
T_KEEP = (0, 8, 9, 10, 16)
T_REPLACE0 = 320                                      # replacements: 320, 321, ... one per voided layout
OBJECT_SCENES = {"pa_T": T_KEEP + tuple(range(T_REPLACE0, T_REPLACE0 + N_LAYOUTS - len(T_KEEP)))}
STANDOFF = 0.012                                      # runner-approach standoff [m]: 12 mm (user 2026-12-10, standoff sweep; 8 mm deferred until the pusher-tip calibration is fixed)

# planner variants: name -> (c3 overrides, cp overrides); applied on top of PDS2
PDS2_C3 = dict(qp_solver="hpipm")
PDS2_CP = dict(switch_on_infeasible=True)


def variants(obj):
    """[(name, c3 overrides, cp overrides)] of the coarse pass for one object (the pin also gets the osqp reference)."""
    v = [("pO", dict(scale_fixed=0.0, qp_solver="osqp"), dict(switch_on_infeasible=False)),    # released-like
         ("pH", dict(scale_fixed=0.0, **PDS2_C3), dict(PDS2_CP))]                              # PDS2 part scale
    v += [(f"s{_tag(s)}", dict(scale_fixed=s, **PDS2_C3), dict(PDS2_CP)) for s in S_COARSE]
    v += [(f"e{_tag(e)}", dict(scale_fixed=0.0, scale_eta=e, **PDS2_C3), dict(PDS2_CP)) for e in CETA_COARSE]
    if obj == "pin":
        v.append(("s013Q", dict(scale_fixed=0.13, qp_solver="osqp"), dict(PDS2_CP)))         # hpipm vs osqp at best s
    return v


def _tag(x):
    """0.043 -> '0043', 1.49 -> '149', 4.47 -> '447' (the H1 config naming)."""
    return f"{x:g}".replace(".", "")


def scenes(obj):
    """tuning scene / layout seeds of an object (pin: tuning.json; pa_T: 320-339; others 0-19)."""
    if obj == "pin":
        return pin_scenes()
    return list(OBJECT_SCENES.get(obj, range(N_LAYOUTS)))


def pin_scenes():
    return list(json.load(open(os.path.join(ROOT, "scripts", "h1", "scenes", "tuning.json")))["batch_seeds"])


def reach_map(obj):
    """per-object reach map (scripts/real/reach_map.py at the object's cp.z_push, tool_0937 like the pin map)."""
    return os.path.join(ROOT, "ci_mpc_planner", "config", f"reach_map_{obj}.npz")


def units():
    """[(object, mass_g or None)]: the five objects at their own mass + the cube mass sweep (50 g shared)."""
    u = [(o, None) for o in OBJECTS]
    u += [(MASS_SWEEP_OBJECT, g) for g in MASS_SWEEP_G if g != 50]
    return u


def runs():
    """every run of the coarse pass: dict(object, mass_g, variant, scene, rep)."""
    out = []
    for obj, g in units():
        scenes = globals()["scenes"](obj)
        reps = N_REPS_PIN if obj == "pin" else N_REPS_OBJECT
        for name, _, _ in variants(obj):
            for sc in scenes:
                for r in range(reps):
                    out.append(dict(object=obj, mass_g=g, variant=name, scene=sc, rep=r))
    return out


def config_name(obj, mass_g, variant, rep):
    """batch config name of one (object, mass, variant, replicate): pins PDS2H1_<v> (pin piles by batch seed), other
    objects OS_decH1<v>r<rep>_<obj>[__m<g>] (object-set declutter layouts by seed; mass suffix = every body)."""
    if obj == "pin":
        return f"PDS2H1_{variant}"
    return f"OS_decH1{variant}r{rep}_{obj}" + (f"__m{mass_g:g}" if mass_g is not None else "")


def qp_solver(variant_name, obj="pin"):
    """the intended qp_solver of a variant (push_c3plus --expect-qp-solver)."""
    return dict((n, c3.get("qp_solver", "osqp")) for n, c3, _ in variants(obj))[variant_name]


def batch_runs():
    """[(config name, batch seed)] of the whole coarse pass (seed = pin tuning scene or layout index)."""
    return [(config_name(r["object"], r["mass_g"], r["variant"], r["rep"]), r["scene"]) for r in runs()]
