"""S1 object-set batch configs (2026-12-08; imported by c3plus_batch.py in its marked "OBJECT SET" block).

Config name OS_<task><arm>_<object>: task arr (arranging: one object, one goal pose per seed) / dec (decluttering:
N touching copies, push until each is graspable); seed = layout index 0-19 of object_set_layouts.json (same layouts for
every arm: paired). Arms (planner settings; no per-object tuning):
  B  = PDGc3pR1844s04: the current best hand-tuned pin configuration (PASM1RSOCL family + reach check + vertical
       descent, s fixed 0.4; S1 12-03 / 12-08 best arm)
  A  = PDGc3pPASM1R with Push Anything's released object model and s rule: every object planned at 1 kg,
       I diag(0.003, 0.003, 0.006), per-mass s (paper ablation A)
  Ap = PDGc3pPASM1R with the true mass and the per-mass s rule (paper A'; defined, not part of the first baseline)
H1 arms (2026-12-09, paper Sec. VII "Decisions": no fixed s beats the per-part scaled / learned s). All on the R1844 base,
true mass in the model, ONLY the s rule differs from B (B = fixed s 0.4 is the H1 reference "best hand-tuned fixed s"):
  F013 / F149 = fixed s 0.13 / 1.49 (one sweep step below / above B; the pin optimum 0.4 is non-monotone, S1 12-03)
  P    = per-part scale: s = ||A|| / ||D|| of each object's own LCS (released rule, scale_fixed 0; pins: R1844s0)
  T04  = two-scale: force (lam) scale per part = ||A|| / ||D||, slip / gap (eta) scale fixed = 0.4 (pins: R1844e04)
Per object (task geometry / truth, the same in every arm): --object, true --mass and pusher mu (planner = sim), cp.z_push
and cp.yaw_symmetry from object_set.py, Isaac PUSH_OBJECT / PUSH_MASS / PUSH_MU; declutter adds --declutter-shape
(grasp / clearance geometry of the object instead of the pin). Arranging drops --declutter and the pin goal list and
sends the layout goal (--goal-seq). Both arms use the reach map env (R1844_ENV), so the declutter high-level planner is
identical across arms and only C3+ differs.
Layouts: object_set_scenes.py (regenerate: python3 scripts/isaac/object_set_scenes.py --dump scripts/isaac/object_set_layouts.json).
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "ci_mpc_planner"))
from ci_mpc_planner.c3plus import object_set as OS  # noqa: E402

LAYOUTS = json.load(open(os.path.join(HERE, "object_set_layouts.json")))
# H1 (2026-12-12): extra declutter layout sets by seed, same generator: test layouts seeds 20-319 (test_layouts.json),
# pa_T tuning v2 seeds 320-339 (tuning_layouts_pa_T_v2.json; the T tuning layouts 0-19 overlap under the current
# colliders and are void)
_EXTRA_F = [os.path.join(os.path.dirname(HERE), "h1", "scenes", f) for f in ("test_layouts.json",
                                                                             "tuning_layouts_pa_T_v2.json")]
_EXTRA = None


def declutter_layout(name, s):
    """declutter layout of object `name` at batch seed s: 0-19 tuning (object_set_layouts.json), else the extra sets."""
    global _EXTRA
    if s < len(LAYOUTS[name]["declutter"]):
        return LAYOUTS[name]["declutter"][s]
    if _EXTRA is None:
        _EXTRA = [json.load(open(f))["objects"] for f in _EXTRA_F if os.path.exists(f)]
    for E in _EXTRA:
        if str(s) in E.get(name, {}).get("declutter", {}):
            return E[name]["declutter"][str(s)]
    raise KeyError(f"no declutter layout for {name} seed {s}")
ARMS = ("B", "A", "Ap", "F013", "F149", "P", "T04")
TASKS = ("arr", "dec")
PA_MODEL = ["--set", "pp.m_obj=1.0", "--set", "pp.inertia=(0.003,0.003,0.006)", "--set", "c3.scale_fixed=0.0"]


def _strip(args, flag, n_val):
    out, i = [], 0
    while i < len(args):
        if args[i] == flag:
            i += 1 + n_val
            continue
        out.append(args[i])
        i += 1
    return out


def kind(name):
    return "pin" if name == "pin" else "os_" + name


def object_args(name, task):
    o = OS.OBJECTS[name]
    sym = o["sym"] if o["sym"] > 0 else 2 * math.pi
    a = ["--object", kind(name), "--mass", f"{o['mass']}", "--mu-ee", f"{o['mu_ee']}",
         "--set", f"cp.z_push={OS.z_push(name):.4f}", "--set", f"cp.yaw_symmetry={sym!r}"]
    if task == "dec" and name != "pin":
        a.append("--declutter-shape")
    return a


def add_configs(CONFIGS, CONFIG_ENV, env_base):
    base = {"B": CONFIGS["PDGc3pR1844s04"], "A": CONFIGS["PDGc3pPASM1R"] + PA_MODEL,
            "Ap": CONFIGS["PDGc3pPASM1R"] + ["--set", "c3.scale_fixed=0.0"],
            "F013": CONFIGS["PDGc3pR1844s013"], "F149": CONFIGS["PDGc3pR1844s149"],
            "P": CONFIGS["PDGc3pR1844s0"], "T04": CONFIGS["PDGc3pR1844e04"]}
    for arm, b in base.items():
        for task in TASKS:
            bt = b if task == "dec" else _strip(_strip(b, "--declutter", 1), "--goals-from", 1)
            for name in OS.NAMES:
                o = OS.OBJECTS[name]
                c = f"OS_{task}{arm}_{name}"
                CONFIGS[c] = bt + object_args(name, task)
                CONFIG_ENV[c] = dict(env_base, PUSH_OBJECT=kind(name), PUSH_MASS=f"{o['mass']}",
                                     PUSH_MU=f"{OS.TABLE_MU},{o['mu_ee']}")


def mass_suffix(c):
    """'OS_decB_cube_wood__m1000' -> ('OS_decB_cube_wood', 1.0 kg); no suffix -> (c, None). Mass sweep (user 12-10): the
    suffix sets the true mass of EVERY body of the scene (sim PUSH_MASS / clutter masses and the planner's --mass)."""
    if "__m" in c:
        base, g = c.rsplit("__m", 1)
        return base, float(g) * 1e-3
    return c, None


def add_mass_variant(CONFIGS, CONFIG_ENV, c, grams):
    """CONFIGS[c + '__m<grams>'] = config c with every body at <grams> g (planner model = true mass; inertia follows
    in PhysX from the colliders and the mass); returns the name."""
    name = f"{c}__m{grams:g}"
    args = list(CONFIGS[c])
    i = len(args) - 1 - args[::-1].index("--mass")             # the last --mass wins in argparse
    args[i + 1] = f"{grams * 1e-3:g}"
    CONFIGS[name] = args
    CONFIG_ENV[name] = dict(CONFIG_ENV[c], PUSH_MASS=f"{grams * 1e-3:g}")
    return name


def parse(c):
    """'OS_decB_pa_book' -> ('dec', 'B', 'pa_book') (a mass suffix __m<g> is ignored)."""
    c = mass_suffix(c)[0]
    head, name = c[3:].split("_", 1)
    return head[:3], head[3:], name


def seed_extra(c, s):
    task, _, name = parse(c)
    o = dict(OS.OBJECTS[name])
    if mass_suffix(c)[1] is not None:
        o["mass"] = mass_suffix(c)[1]
    if task == "arr":
        L = LAYOUTS[name]["arrange"][s]
        (x, y, yaw), g = L["start"], L["goal"]
        return ["--goal-seq", f"{g[0]:.5f}", f"{g[1]:.5f}", f"{g[2]:.5f}"], \
            dict(PUSH_XY=f"{x:.5f},{y:.5f}", PUSH_YAW=f"{math.degrees(yaw):.3f}")
    P = declutter_layout(name, s)["poses"]
    k = kind(name)
    return [], dict(PUSH_XY=f"{P[0][0]:.5f},{P[0][1]:.5f}", PUSH_YAW=f"{math.degrees(P[0][2]):.3f}",
                    PUSH_CLUTTER=";".join(f"{k}:{p[0]:.5f},{p[1]:.5f},{math.degrees(p[2]):.3f}:{o['mass']}"
                                          for p in P[1:]))
