#!/usr/bin/env python3
"""Robot launch presets taken from a sim run_config (user 2026-12-15): the robot runs EXACTLY a sim configuration,
except for the listed intentional deviations (real time instead of lockstep, perception instead of ground truth, ...).

Preset h1_pin_best = the H1 test-stage winner for the pin, arm s 0.13 (batch h1t, config PDS2H1_s013). Source of truth:
presets/h1_pin_best.run_config.json, a byte copy of
~/ci_mpc_runs/vec_env/h1/h1t/runs/PDS2H1_s013/s1040/run_config.json (sha256 below; all 133 runs of the arm have the
same planner_cfg and episode apart from the scene seed), code snapshot 69642f9 (h1t/code_69642f9990).

    push_c3plus_real.py --preset h1_pin_best ...    (runner: apply() below)
    robot_preset.py diff --robot-dump DUMP.json     (field-by-field diff vs the sim run_config; h1_pin_best.sh --dry-run)
    robot_preset.py env                             (export lines of the declutter-loop settings)

apply(a): the planner settings become the sim's planner_cfg.over (+ OVER_DEVIATIONS) as the runner's --set list (any
--set given on the command line, e.g. the pinpush PIN_DEFAULTS, is dropped and printed; --preset-set KEY=VAL is a
deliberate deviation on top), and the runner arguments listed in ARGS take the sim's values (+ ARG_DEVIATIONS).
Pure python (no ROS): the diff and the tests import it.
"""
import argparse
import copy
import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))

PRESETS = {
    "h1_pin_best": dict(
        run_config=os.path.join(HERE, "presets", "h1_pin_best.run_config.json"),
        sha256="a433ee1f202517e3c02adfa8d69978a29ef31832b9e131690ddd913d8c61ae6c",
        origin="~/ci_mpc_runs/vec_env/h1/h1t/runs/PDS2H1_s013/s1040/run_config.json (H1 test stage, arm s 0.13)",
        code="~/ci_mpc_runs/vec_env/h1/h1t/code_69642f9990 (commit 69642f9)",
        # declutter loop (declutter_loop.sh -> pin_plan.py), as the sim's goal setter s1_planner.PlanPushGoalSetter:
        # declutter.plan_push greedy, select score, grasp margin / w_sep / sep_cap of the sim run, no near-miss
        # ordering; failed pushes remembered (targets within 15 mm skipped) and the run goes on; 8 goals at most
        loop_env=dict(PIN_PLAN_ARGS="--planner greedy --grasp-margin 0.012 --w-sep 0.0 --sep-cap 0.03 --near-miss 0",
                      DECLUTTER_SELECT="score", DECLUTTER_LOOKAHEAD="0", DECLUTTER_REALISTIC="0",
                      DECLUTTER_AVOID="1", DECLUTTER_MISS="avoid", PIN_LOOP="8"),
    ),
}

# planner fields the robot sets differently on purpose: key -> (robot value, reason)
OVER_DEVIATIONS = {
    "cp.use_predicted_x0": (True, "real time: the arm keeps moving during the 0.1-0.4 s solve; the plan starts from the "
                                  "predicted state (latency compensation). The sim paused physics while solving, so its "
                                  "measured state WAS the start state (use_predicted_x0 False there)"),
    "cp.predict_clamp_dt": (0.025, "goes with the latency compensation above: the robot's 12-03 value (pinpush_1706)"),
    "cp.eval_workers": (4, "compute only (parallel candidate evaluation, same costs): keeps the robot's solve latency low; "
                           "the vec sim batched candidates itself (0)"),
}

# runner argument <- sim value: (runner arg, path in run_config, convert or None)
ARGS = [
    ("object", "planner_cfg.object", None), ("mass", "planner_cfg.mass", None),
    ("mu_ee", "planner_cfg.mu_ee", None), ("mu_ground", "planner_cfg.mu_ground", None),
    ("N", "planner_cfg.N", None), ("admm", "planner_cfg.admm", None), ("samples", "planner_cfg.samples", None),
    ("g_scale", "planner_cfg.g_scale", None), ("multi", "planner_cfg.multi", None),
    ("executor", "planner_cfg.executor", None),
    ("z_push", "episode.z_push", None), ("timeout", "episode.t_limit", None), ("yaw_air", "episode.yaw_air", None),
    ("max_speed_z", "episode.max_speed_z", None), ("max_rot_speed", "episode.max_rot_speed", None),
    ("start_z", "episode.approach_start_z", None), ("move_speed", "episode.approach_speed", None),
    ("first_contact", "episode.first_contact", None), ("hand_yaw", "episode.hand_yaw_rule", None),
    ("ff_force", "episode.ff_force", lambda v: "on" if v else "off"), ("ff_max", "episode.ff_max", None),
    ("start_head", "runner_args.sg_start_head", None),
    ("grasp_margin", "runner_args.grasp_margin", None), ("declutter_select", "runner_args.declutter_select", None),
    ("w_sep", "runner_args.w_sep", None), ("sep_cap", "runner_args.sep_cap", None),
    ("keep_free", "runner_args.keep_free", None), ("stop_buffer", "runner_args.stop_buffer", None),
    ("no_stop_graspable", "runner_args.stop_graspable", lambda v: not v),
    ("neighbour_guard", "runner_args.neighbour_guard", None), ("away_stop", "runner_args.away_stop", None),
    ("conv_gate", "runner_args.conv_gate", None), ("region", "runner_args.declutter_region", None),
]
# replanning interval: the sim plans every K knot intervals (plain lockstep, 12-12) -> the robot's replanning period
PERIOD_FROM = ("K", "episode.knot_dt")
# runner arguments the robot sets on purpose: arg -> (value, reason)
ARG_DEVIATIONS = {
    "fix_ee_velocity": (True, "the pusher velocity from J(q) dq (the sim computes it correctly; the runner's old "
                              "fk() left J = 0, so the planner saw velocity 0). Brings the robot TO the sim"),
    "plan_blend": (0.0, "the sim switches to each new plan at once (no cross-fade); the robot's 0.12 s blend is off "
                        "to match. Set-point speed limit (--max-speed) and leash still bound the step"),
}
# runner rules the sim does not have, switched off to match it: arg -> (value, reason)
MATCH_SIM = {
    "z_first": (0.0, "no height-first set-point rule in the sim (12-03 robot runs: 0 too)"),
    "sp_guards": ("off", "no set-point editing guards in the sim (pins: off by default anyway)"),
    "room_stop": ("off", "no make-room early stop in the sim (an attempt runs to its goal or the time limit)"),
}
# robot-only runner arguments (no sim counterpart) the launch sets or that differ from the runner default:
# arg -> reason. Any other argument that differs from its default makes the diff fail (unreviewed).
ROBOT_ONLY = {
    "tool": "the calibrated pusher tool of the session (tip, axis, radius)",
    "tracker": "perception: wrist-camera pin tracker (sim: ground truth + noise)",
    "gated_tracker": "perception: gated pin filter on the wrist track (12-03 setting)",
    "tracker_hold": "perception: hold gate of the pin tracker (pinpush_1647_2: track slid onto a neighbour)",
    "neighbour_overlap": "perception sanity: stop when the tracked pin INTERPENETRATES another (tracker swap; "
                         "real pins cannot overlap); touching / pushing in contact is allowed as in the sim",
    "neighbour_contact": "with neighbour_overlap: an overlap while the tip pushes the pin (pile contact) does not stop",
    "table_tilt_max": "perception: table-plane check of the scan",
    "flat_push": "robot safety: tip held at z_push in C3+ contact mode (the sim tip follows C3+'s z and the table "
                 "stops it; on the robot a z set-point below the table presses the tool into it)",
    "gripper_max_width": "the tool is held in the gripper: no gripper moves",
    "z_floor": "safety: set-point floor above the table", "table_guard": "safety: abort below this tip height",
    "max_force": "safety: external force abort", "max_speed": "safety: set-point speed limit (C3+ plans stay below "
                                                               "it; repos_speed 0.1 = the limit)",
    "zed_stills": "perception logging", "start_back": "box start rule (unused for --object pin: start_head)",
    "preset": "this preset", "preset_set": "deliberate planner deviations (see MISMATCH rows)",
    "preset_arg": "deliberate runner-arg deviations (see MISMATCH rows)",
    "dump_planner_cfg": "the dump itself", "out": "run dir", "pin_hint": "declutter loop input",
    "table_z": "measured table height (frame)",
    "ee_radius": "set from the tool calibration's radius; compared with the sim above as planner_cfg.ee_radius",
    "preset_source": "label of the preset source", "zed_fresh": "declutter loop: ZED stills freshness (perception)",
}
# robot runtime rules that stay at the runner defaults but act on execution (no sim counterpart): printed by the diff
ROBOT_RULES_AT_DEFAULT = {
    "leash": "set-point kept within 6 mm of the measured pusher per axis (controller force clamp)",
    "max_lag / max_lag_time": "abort if the pusher lags the set-point by > 4 cm for 0.25 s",
    "joint_margin": "abort (lift) 0.12 rad before a joint limit",
    "perc_hold / retreat_z / perc_abort": "stale pin track (> 1 s): no new solves, retreat; abort after 6 s",
    "max_pin_offset": "abort before contact if the wrist track is > 15 mm from the chosen pin",
    "look_z / look_back": "look pose over the pin before the push (wrist cameras)",
    "cmd_rate / max_speed": "200 Hz set-points, 0.10 m/s set-point speed limit",
}
# sim fields that have no robot counterpart, by group, with the reason (printed by the diff)
SIM_ONLY = {
    "episode.obs_pos_std / obs_yaw_std / runner_args.obs_*": "simulated perception noise / latency; the robot has real "
                                                            "perception (scan + wrist / ZED tracking)",
    "episode.start / preroll_* / retract_*": "sim episode reset between attempts; the robot moves between pushes by its "
                                            "own scan / look / lift poses",
    "episode.physics_dt / control_dt / contact_gap / series_rate / clutter_snapshot / diag": "simulator stepping and logging",
    "episode.approach_descent_speed / approach_settle": "runner approach of the sim (s1_planner.RobotApproach); the robot "
                                                       "runner descends at its fixed 0.03 m/s (= sim value) and settles by its own checks",
    "episode.max_goals / runner_args.declutter / declutter_budget": "the robot's declutter loop has its own push cap "
                                                                  "(PIN_LOOP)",
    "planner_cfg.seed / episode.seed": "scene seed of the sim; the robot planner uses --seed 0 (sampling seed only)",
    "planner_cfg.table_z": "frame: the sim table top is at z 0.2 in its world, the robot's is measured in the base "
                           "frame each run",
}


def get(d, path):
    for k in path.split("."):
        d = d[k]
    return d


def load(name):
    p = PRESETS[name]
    raw = open(p["run_config"], "rb").read()
    h = hashlib.sha256(raw).hexdigest()
    if h != p["sha256"]:
        sys.exit(f"robot_preset {name}: {p['run_config']} sha256 {h} != {p['sha256']} (source of truth changed)")
    return json.loads(raw)


def preset_over(rc):
    """the planner overrides the robot uses: the sim's planner_cfg.over + OVER_DEVIATIONS."""
    over = copy.deepcopy(rc["planner_cfg"]["over"])
    for k, (v, _) in OVER_DEVIATIONS.items():
        grp, key = k.split(".", 1)
        over[grp][key] = v
    return over


def _lit(v):
    """value -> --set literal (ast.literal_eval reads it back; lists stay lists like the sim's JSON)."""
    if isinstance(v, float) and math.isinf(v):
        return repr(v)
    return repr(v)


def preset_sets(rc):
    return [f"{grp}.{k}={_lit(v)}" for grp in ("cp", "c3", "pp") for k, v in preset_over(rc)[grp].items()]


def runner_values(rc):
    """{runner arg: value} the preset sets (sim values + ARG_DEVIATIONS)."""
    out = {}
    for arg, path, conv in ARGS:
        v = get(rc, path)
        out[arg] = conv(v) if conv else v
    out["period"] = float(get(rc, PERIOD_FROM[0])) * float(get(rc, PERIOD_FROM[1]))
    for k, (v, _) in list(ARG_DEVIATIONS.items()) + list(MATCH_SIM.items()):
        out[k] = v
    return out


def apply(a, name):
    """runner args namespace a -> preset applied in place (called right after argparse)."""
    rc = load(name)
    dropped = list(a.set)
    a.set = preset_sets(rc) + list(getattr(a, "preset_set", []) or [])
    changed = []
    for k, v in runner_values(rc).items():
        assert hasattr(a, k), f"robot_preset: runner has no --{k.replace('_', '-')}"
        if getattr(a, k) != v:
            changed.append(f"{k} {getattr(a, k)!r} -> {v!r}")
        setattr(a, k, v)
    import ast
    for kv in getattr(a, "preset_arg", []) or []:           # deliberate runner-arg deviations (diff: MISMATCH)
        k, v = kv.split("=", 1)
        k = k.strip().lstrip("-").replace("-", "_")
        assert hasattr(a, k), f"robot_preset: --preset-arg {kv}: runner has no --{k.replace('_', '-')}"
        try:
            v = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            pass
        changed.append(f"{k} {getattr(a, k)!r} -> {v!r} (--preset-arg, DEVIATION)")
        setattr(a, k, v)
    a.preset_source = PRESETS[name]["origin"]
    print(f"robot_preset {name}: planner settings = sim run_config over ({PRESETS[name]['origin']}) + "
          f"{len(OVER_DEVIATIONS)} intentional deviations; {len(dropped)} command-line --set dropped"
          + (f"; deliberate --preset-set: {a.preset_set}" if getattr(a, "preset_set", None) else ""), flush=True)
    if changed:
        print("robot_preset " + name + ": runner args " + "; ".join(changed), flush=True)
    return rc


# ---- diff (sim run_config vs a robot dump) ---------------------------------------------------------------------
def expand(cfg, code_root):
    """full effective dataclasses of a planner cfg dict (PlannerParams / C3Options / ControllerParams as both runners'
    SamplingC3 gets them), with the dataclass defaults of the code at code_root."""
    sys.path.insert(0, os.path.join(code_root, "ci_mpc_planner"))
    try:
        for m in [m for m in sys.modules if m.startswith("ci_mpc_planner")]:
            del sys.modules[m]
        from ci_mpc_planner.c3plus.c3plus import C3Options
        from ci_mpc_planner.c3plus.controller import ControllerParams
        from ci_mpc_planner.c3plus.lcs import PlannerParams
        import dataclasses as dc
        pp = PlannerParams(m_obj=cfg["mass"], inertia=None, mu_ee=cfg["mu_ee"], mu_ground=cfg["mu_ground"],
                           ee_radius=cfg["ee_radius"])
        for k, v in cfg["over"]["pp"].items():
            setattr(pp, k, v)
        c3 = C3Options(**{"N": cfg["N"], "admm_iter": cfg["admm"], **cfg["over"]["c3"]})
        cp = ControllerParams(**{"n_samples_c3": cfg["samples"], "seed": cfg["seed"], "g_scale": cfg["g_scale"],
                                 **cfg["over"]["cp"]})
        return {g: {f.name: getattr(o, f.name) for f in dc.fields(o)} for g, o in (("pp", pp), ("c3", c3), ("cp", cp))}
    finally:
        sys.path.pop(0)
        for m in [m for m in sys.modules if m.startswith("ci_mpc_planner")]:
            del sys.modules[m]


def norm(v):
    """comparable form: arrays / tuples -> lists, numpy scalars -> python, floats rounded to 1e-12."""
    try:
        import numpy as np
        if isinstance(v, np.ndarray):
            v = v.tolist()
        elif isinstance(v, np.generic):
            v = v.item()
    except ImportError:
        pass
    if isinstance(v, (list, tuple)):
        return [norm(x) for x in v]
    if isinstance(v, dict):
        return {k: norm(x) for k, x in v.items()}
    if isinstance(v, float):
        return round(v, 12)
    return v


def diff(name, robot_dump, code_sim=None):
    """[(field, sim, robot, kind, reason)] kind: same / intentional / MISMATCH / robot-only."""
    rc = load(name)
    code_sim = code_sim or os.path.expanduser(PRESETS[name]["code"].split(" ")[0])
    rd = json.load(open(robot_dump))
    rows = []
    s_cfg, r_cfg = rc["planner_cfg"], rd["planner_cfg"]
    cfg_reason = {"seed": SIM_ONLY["planner_cfg.seed / episode.seed"], "table_z": SIM_ONLY["planner_cfg.table_z"],
                  "period": "cfg.period only feeds the line executor (executor c3 here); the robot's --period is its "
                            "replanning interval = K x knot_dt"}
    for k in sorted(set(s_cfg) | set(r_cfg)):
        if k == "over":
            continue
        sv, rv = norm(s_cfg.get(k, "<absent>")), norm(r_cfg.get(k, "<absent>"))
        if k in ("line_lead", "line_clear", "line_others", "line_fixdir") and k not in s_cfg:
            rows.append((f"planner_cfg.{k}", "<absent>", rv, "robot-only", "line-executor options (executor c3: unused)"))
        elif sv == rv:
            rows.append((f"planner_cfg.{k}", sv, rv, "same", ""))
        else:
            rows.append((f"planner_cfg.{k}", sv, rv, "intentional" if k in cfg_reason else "MISMATCH",
                         cfg_reason.get(k, "")))
    E_s, E_r = expand(s_cfg, code_sim), expand(r_cfg, ROOT)
    for g in ("pp", "c3", "cp"):
        for k in sorted(set(E_s[g]) | set(E_r[g])):
            sv, rv = norm(E_s[g].get(k, "<absent>")), norm(E_r[g].get(k, "<absent>"))
            f = f"{g}.{k}"
            if f in ("cp.seed",):
                rows.append((f, sv, rv, "intentional" if sv != rv else "same",
                             SIM_ONLY["planner_cfg.seed / episode.seed"] if sv != rv else ""))
            elif sv == rv:
                rows.append((f, sv, rv, "same", ""))
            elif f in OVER_DEVIATIONS and norm(OVER_DEVIATIONS[f][0]) == rv:
                rows.append((f, sv, rv, "intentional", OVER_DEVIATIONS[f][1]))
            elif f == "pp.ee_radius" or (g == "pp" and k == "ee_radius"):
                rows.append((f, sv, rv, "MISMATCH", "tool radius: the robot uses the tool calibration's radius"))
            else:
                rows.append((f, sv, rv, "MISMATCH", ""))
    ra = rd["args"]
    want = runner_values(rc)
    for arg, path, conv in ARGS + [("period", "K x episode.knot_dt", None)]:
        sv = norm(want[arg]) if arg != "period" else norm(want["period"])
        rv = norm(ra.get(arg, "<absent>"))
        rows.append((f"arg {arg} <- {path}", sv, rv, "same" if sv == rv else "MISMATCH", ""))
    for arg, (v, why) in ARG_DEVIATIONS.items():
        rv = norm(ra.get(arg, "<absent>"))
        rows.append((f"arg {arg}", "(no flag in sim)", rv, "intentional" if rv == norm(v) else "MISMATCH", why))
    for arg, (v, why) in MATCH_SIM.items():
        rv = norm(ra.get(arg, "<absent>"))
        rows.append((f"arg {arg}", f"(sim: none) -> {v!r}", rv, "same" if rv == norm(v) else "MISMATCH", why))
    known = {x[0] for x in ARGS} | set(ARG_DEVIATIONS) | set(MATCH_SIM) | {"period", "set"}
    for arg in sorted(ra):
        if arg in known or norm(ra[arg]) == norm(rd["defaults"].get(arg)):
            continue
        rows.append((f"arg {arg}", "(no sim counterpart)", norm(ra[arg]), "robot-only" if arg in ROBOT_ONLY
                     else "MISMATCH", ROBOT_ONLY.get(arg, "UNREVIEWED robot argument differing from its default")))
    ra_ = rc["runner_args"]
    sim_loop = dict(PIN_PLAN_ARGS=f"plan_push greedy, margin {ra_['grasp_margin']}, w_sep {ra_['w_sep']}, r_cap "
                                  f"{ra_['sep_cap']}, near-miss ordering none",
                    DECLUTTER_SELECT=ra_["declutter_select"], DECLUTTER_LOOKAHEAD="no lookahead",
                    DECLUTTER_REALISTIC="target model", DECLUTTER_AVOID="failed pushes remembered (15 mm)",
                    DECLUTTER_MISS="failed attempt -> next goal", PIN_LOOP=f"max_goals {rc['episode']['max_goals']}")
    env = rd.get("loop_env") or {}
    for k, v in PRESETS[name]["loop_env"].items():
        rows.append((f"loop {k}", sim_loop[k], env.get(k), "same" if env.get(k) == v else "MISMATCH",
                     "" if env.get(k) == v else f"launch must set {k}={v!r}"))
    if rc["episode"]["max_goals"] != int(PRESETS[name]["loop_env"]["PIN_LOOP"]):
        rows.append(("loop PIN_LOOP", rc["episode"]["max_goals"], PRESETS[name]["loop_env"]["PIN_LOOP"], "MISMATCH", ""))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("diff")
    d.add_argument("--preset", default="h1_pin_best")
    d.add_argument("--robot-dump", required=True, help="push_c3plus_real.py --dump-planner-cfg output")
    d.add_argument("--code-sim", default="", help="code tree of the sim run (default: the preset's snapshot)")
    d.add_argument("--all", action="store_true", help="also print identical fields")
    s = sub.add_parser("show")
    s.add_argument("--preset", default="h1_pin_best")
    e = sub.add_parser("env", help="export lines of the preset's declutter-loop environment (the launcher evals them)")
    e.add_argument("--preset", default="h1_pin_best")
    a = ap.parse_args()
    if a.cmd == "show":
        rc = load(a.preset)
        print(json.dumps(dict(sets=preset_sets(rc), args=runner_values(rc), loop_env=PRESETS[a.preset]["loop_env"]),
                         indent=1))
        return
    if a.cmd == "env":
        load(a.preset)
        import shlex
        for k, v in PRESETS[a.preset]["loop_env"].items():
            print(f"export {k}={shlex.quote(v)}")
        return
    rows = diff(a.preset, a.robot_dump, a.code_sim or None)
    n = {}
    for f, sv, rv, kind, why in rows:
        n[kind] = n.get(kind, 0) + 1
        if kind != "same" or a.all:
            print(f"{kind:11s} {f}: sim {sv!r} | robot {rv!r}" + (f"  -- {why}" if why else ""))
    print("sim-only fields (no robot counterpart):")
    for f, why in SIM_ONLY.items():
        print(f"  {f}: {why}")
    print("robot runtime rules at their defaults (no sim counterpart, act on execution):")
    for f, why in ROBOT_RULES_AT_DEFAULT.items():
        print(f"  {f}: {why}")
    print("summary: " + ", ".join(f"{k} {v}" for k, v in sorted(n.items())))
    sys.exit(1 if n.get("MISMATCH") else 0)


if __name__ == "__main__":
    main()
