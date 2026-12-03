#!/usr/bin/env python3
"""Run DAIRLab's own Push Anything sim stack (dairlib push_anything_dev 9d988c8) headless and score it.

Two modes:
  --docker (EXACT): their image xuanhien070594/push-anything-env (container `pa-exact`, checkout
      ~/ext/dairlib_docker mounted at /home/pushanything/dairlib, built inside with `bazel build ...`),
      launched by THEIR procman script: `bot-procman-sheriff -l -n <demo pmd> start_experiment_no_logs`
      (anything: runs multi_rewrite itself). LCM = their default udpm://239.255.76.67:7667?ttl=0 (host network).
  native: ~/ext/dairlib_pa built on the host (build.sh); replicates the same script order
      ([anything: multiyaml_rewrite] -> franka_sim, franka_osc -> 50 ms -> sampling_c3), --lcm-port isolates.

Scoring is passive (LCM listener), one stack at a time (the controller is async in wall-clock time):
  every object-state message vs. the object goal in C3_FINAL_TARGET (their goal_generator test: xy error < 0.02 m
  and angle < 0.1 rad, all objects at once). A resampled OBJECT goal = goal reached (goal_mode 0 resamples only
  once all objects met their goals). The EE entries of C3_FINAL_TARGET follow the object and are ignored.
  sim_t (object-state utime) is logged to give the real-time factor.

  ~/ext/pa_venv/bin/python run_pa_sim.py --docker --demo push_t --duration 900 --out ~/ext/pa_runs/<name>
"""
import argparse
import json
import math
import os
import re
import select
import signal
import subprocess
import sys
import time

import lcm

sys.path.insert(0, os.path.expanduser("~/ext/pa_lcmtypes"))
from dairlib import lcmt_c3_state, lcmt_object_state  # noqa: E402

PMD = {"push_t": "push_t/franka_sim_t.pmd", "anything": "anything/franka_sim_anything.pmd",
       "jacktoy": "jacktoy/franka_sim_jack.pmd"}
CTRL_PATTERN = "bazel-bin/examples/sampling_c3"
DRIVER_PATTERN = "python3 - examples/sampling_c3"
HERE = os.path.dirname(os.path.abspath(__file__))


def quat_angle(q1, q2):
    d = abs(sum(a * b for a, b in zip(q1, q2)))
    n = math.sqrt(sum(a * a for a in q1)) * math.sqrt(sum(b * b for b in q2))
    return 2.0 * math.acos(min(1.0, d / max(n, 1e-12)))


def dexec(cmd):
    """Run a command inside the pa-exact container (no shell wrapper, so pgrep -f never matches itself)."""
    return subprocess.run(["sg", "docker", "-c", "docker exec pa-exact " + cmd], capture_output=True, text=True)


OBJ_FILES = {"sim": "examples/sampling_c3/urdf/push_t.sdf", "model": "examples/sampling_c3/urdf/push_t_control.sdf"}
C3PLUS_OPTS = "examples/sampling_c3/push_t/parameters/sampling_c3plus_options.yaml"
# --geom-scale (S3): files whose in-plane lengths scale with the object
EE_FILES = ["examples/sampling_c3/urdf/end_effector_full.urdf", "examples/sampling_c3/urdf/end_effector_simple_model.urdf"]
PT = "examples/sampling_c3/push_t/parameters/"
LEN_KEYS = {PT + "sampling_params.yaml": ["grid_x_limits", "grid_y_limits", "sample_projection_clearance", "c3_min_clearance",
                                          "unsuccessful_radius", "pos_error_sample_retention",
                                          "unsuccessful_pos_error_sample_retention"],
            PT + "goal_params.yaml": ["position_success_threshold"],
            PT + "progress_params_c3plus.yaml": ["cost_switching_threshold_distance"]}
ALL_OVERRIDE_FILES = list(OBJ_FILES.values()) + [C3PLUS_OPTS] + EE_FILES + list(LEN_KEYS)


def scale_sdf_mass(path, total):
    """Set the summed link mass of an SDF to `total` kg; masses and inertia tensors scale by the same factor."""
    s = open(path).read()
    old = sum(float(m) for m in re.findall(r"<mass>\s*([-+.\deE]+)\s*</mass>", s))
    k = total / old
    s = re.sub(r"<(mass|i[xyz][xyz])>\s*([-+.\deE]+)\s*</\1>", lambda m: f"<{m.group(1)}>{float(m.group(2)) * k:.9g}</{m.group(1)}>", s)
    open(path, "w").write(s)
    return old


def _num_fmt(x):
    return f"{x:.9g}"


def scale_sdf_geometry(path, k):
    """Push-T SDF: scale every box's x / y size and every pose's x / y by k (heights unchanged, so the table contact
    and the pusher height stay as theirs); each link's inertia is recomputed as a uniform box of the link's mass."""
    s = open(path).read()
    s = re.sub(r"<size>\s*([-+.\deE]+)\s+([-+.\deE]+)\s+([-+.\deE]+)\s*</size>",
               lambda m: f"<size>{_num_fmt(float(m.group(1)) * k)} {_num_fmt(float(m.group(2)) * k)} {m.group(3)}</size>", s)
    s = re.sub(r"<pose>\s*([-+.\deE]+)\s+([-+.\deE]+)\s+(.*?)\s*</pose>",
               lambda m: f"<pose>{_num_fmt(float(m.group(1)) * k)} {_num_fmt(float(m.group(2)) * k)} {m.group(3)}</pose>", s)

    def link(m):
        L = m.group(0)
        mass = float(re.search(r"<mass>\s*([-+.\deE]+)", L).group(1))
        a, b, c = (float(v) for v in re.search(r"<box>\s*<size>\s*(\S+)\s+(\S+)\s+(\S+)\s*</size>", L).groups())
        I = {"ixx": mass * (b * b + c * c) / 12, "iyy": mass * (a * a + c * c) / 12, "izz": mass * (a * a + b * b) / 12}
        return re.sub(r"<(i[xyz][xyz])>\s*[-+.\deE]+\s*</\1>",
                      lambda n: f"<{n.group(1)}>{_num_fmt(I.get(n.group(1), 0.0))}</{n.group(1)}>", L)
    s = re.sub(r"<link name=.*?</link>", link, s, flags=re.S)
    open(path, "w").write(s)


def scale_lengths(root, k):
    """--geom-scale: object footprint, pusher sphere (and the sim's peg, which would otherwise stick out past the
    smaller sphere and touch the T), and the sampler / goal / pose-switch lengths, all by k."""
    touched = []
    for key in ("sim", "model"):
        scale_sdf_geometry(os.path.join(root, OBJ_FILES[key]), k)
        touched.append(OBJ_FILES[key])
    for f in EE_FILES:
        path = os.path.join(root, f)
        s = open(path).read()
        s2 = re.sub(r'(<(?:sphere|cylinder) radius=")([-+.\deE]+)(")',
                    lambda m: m.group(1) + (_num_fmt(float(m.group(2)) * k) if float(m.group(2)) < 0.02 else m.group(2))
                    + m.group(3), s)
        assert s2 != s
        open(path, "w").write(s2)
        touched.append(f)
    for f, keys in LEN_KEYS.items():
        path = os.path.join(root, f)
        s = open(path).read()
        for key in keys:
            pat = re.compile(r"(?m)^(" + key + r":\s*)(\[[^\]]*\]|[-+.\deE]+)")
            m = pat.search(s)
            assert m, (f, key)
            v = m.group(2)
            if v.startswith("["):
                new = "[" + ", ".join(_num_fmt(float(x) * k) for x in v.strip("[]").split(",")) + "]"
            else:
                new = _num_fmt(float(v) * k)
            s = s[:m.start(2)] + new + s[m.end(2):]
        open(path, "w").write(s)
        touched.append(f)
    return touched


PIN = dict(L=0.039, W=0.010, H=0.040, tip_r=0.00304, z_center=-0.024, k_len=0.25)


def pin_sdf(control, mass=0.0226):
    """Our pin's footprint (39 x 10 mm) in their Push-T model slot. Their controller hard-codes the T's bodies
    (franka_sampling_c3_controller.cc: vertical_link volume + 3 ground spheres, horizontal_link volume, EE contact
    resolved to the nearer of the two), so the pin is two rigidly joined halves (19.5 x 10 mm) named like the T's
    links; vertical_link's origin = the pin centre (their base_names pose). Height stays 40 mm (their z parameters
    unchanged; the tip is lowered instead). Control model: three 1 mm ground spheres at the pin's ends."""
    L, W, H = PIN["L"], PIN["W"], PIN["H"]
    m, l = mass / 2, L / 2
    I = (m * (W * W + H * H) / 12, m * (l * l + H * H) / 12, m * (l * l + W * W) / 12)
    prox = ("<drake:proximity_properties><drake:compliant_hydroelastic/><drake:hydroelastic_modulus>3.0e7"
            "</drake:hydroelastic_modulus><drake:mesh_resolution_hint>0.18</drake:mesh_resolution_hint>"
            "<drake:hunt_crossley_dissipation>10</drake:hunt_crossley_dissipation><drake:mu_dynamic>0.3"
            "</drake:mu_dynamic></drake:proximity_properties>")

    def link(name, x, extra=""):
        pose = f"<pose>{x:.6g} 0 0 0 0 0</pose>"
        return (f'<link name="{name}"><inertial>{pose}<mass>{m:.9g}</mass><inertia><ixx>{I[0]:.9g}</ixx>'
                f'<iyy>{I[1]:.9g}</iyy><izz>{I[2]:.9g}</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>'
                f'<visual name="{name}">{pose}<geometry><box><size>{l} {W} {H}</size></box></geometry><material>'
                f'<diffuse>0 0.8 0.8 1</diffuse></material></visual><collision name="{name}_volume">{pose}<geometry>'
                f'<box><size>{l} {W} {H}</size></box></geometry>{prox}</collision>{extra}</link>')
    spheres = ""
    if control:
        for n, (x, y) in (("top_left_sphere", (-0.45 * L, 0.4 * W)), ("top_right_sphere", (-0.45 * L, -0.4 * W)),
                          ("bottom_sphere", (0.45 * L, 0.0))):
            spheres += (f'<collision name="{n}"><pose>{x:.6g} {y:.6g} {-H / 2:.6g} 0 0 0</pose>'
                        '<geometry><sphere><radius>0.001</radius></sphere></geometry></collision>')
    return ('<?xml version="1.0"?>\n<sdf version="1.7"><model name="t_shape">' + link("vertical_link", l / 2, spheres)
            + link("horizontal_link", -l / 2) + '<joint name="fixed_joint" type="fixed"><parent>vertical_link</parent>'
            '<child>horizontal_link</child><pose>0 0 0 0 0 0</pose></joint></model></sdf>\n')


def apply_pin(root):
    """--object pin: the pin in place of the T, our tip radius (sim peg thinned below it), the tip lowered to 5 mm
    above the table (a lone 10 mm bar pushed 25 mm up tips before it slides), sampler grid = the pin's box, and the
    other sampler / goal / switch lengths x0.25 (as --geom-scale 0.25, whose bar is the pin's footprint)."""
    touched = []
    for key in ("sim", "model"):
        open(os.path.join(root, OBJ_FILES[key]), "w").write(pin_sdf(key == "model"))
        touched.append(OBJ_FILES[key])
    for f in EE_FILES:
        path = os.path.join(root, f)
        s = open(path).read()
        s = re.sub(r'(<sphere radius=")0\.0195(")', lambda m: m.group(1) + str(PIN["tip_r"]) + m.group(2), s)
        s = re.sub(r'(<cylinder radius=")0\.0127(")', lambda m: m.group(1) + str(0.8 * PIN["tip_r"]) + m.group(2), s)
        open(path, "w").write(s)
        touched.append(f)
    k = PIN["k_len"]
    for f, keys in LEN_KEYS.items():
        path = os.path.join(root, f)
        s = open(path).read()
        for key in keys:
            pat = re.compile(r"(?m)^(" + key + r":\s*)(\[[^\]]*\]|[-+.\deE]+)")
            m = pat.search(s)
            v = m.group(2)
            if key == "grid_x_limits":
                new = f"[{-PIN['L'] / 2}, {PIN['L'] / 2}]"
            elif key == "grid_y_limits":
                new = f"[{-PIN['W'] / 2}, {PIN['W'] / 2}]"
            elif v.startswith("["):
                new = "[" + ", ".join(_num_fmt(float(x) * k) for x in v.strip("[]").split(",")) + "]"
            else:
                new = _num_fmt(float(v) * k)
            s = s[:m.start(2)] + new + s[m.end(2):]
        if f.endswith("sampling_params.yaml"):
            s2 = re.sub(r"(?m)^(z_height:\s*)[-+.\deE]+", lambda m: m.group(1) + str(PIN["z_center"]), s)
            assert s2 != s
            s = s2
        open(path, "w").write(s)
        touched.append(f)
    return touched


def apply_overrides(root, args):
    """Push-T only: edit their model files in place (their binaries read them at start-up through bazel runfiles).
    Returns the list of touched files; restore_overrides() puts their versions back."""
    touched = scale_lengths(root, args.geom_scale) if args.geom_scale is not None else []
    if args.object == "pin":
        touched = apply_pin(root)
    for key, val in (("sim", args.sim_mass), ("model", args.model_mass)):
        if val is not None:
            scale_sdf_mass(os.path.join(root, OBJ_FILES[key]), val)
            if OBJ_FILES[key] not in touched:
                touched.append(OBJ_FILES[key])
    if args.model_izz_scale is not None:  # after the mass override (which scales the whole tensor)
        path = os.path.join(root, OBJ_FILES["model"])
        t = open(path).read()
        t2 = re.sub(r"<izz>\s*([-+.\deE]+)\s*</izz>",
                    lambda m: f"<izz>{float(m.group(1)) * args.model_izz_scale:.9g}</izz>", t)
        assert t2 != t
        open(path, "w").write(t2)
        if OBJ_FILES["model"] not in touched:
            touched.append(OBJ_FILES["model"])
    if args.model_sphere_y_scale is not None:  # S3e: lateral spread of the model's 3 ground spheres
        path = os.path.join(root, OBJ_FILES["model"])
        t = open(path).read()
        t2, n = re.subn(r'(<collision name=\s*"[^"]*sphere"\s*>\s*<pose>\s*)(\S+)\s+(\S+)',
                        lambda m: f"{m.group(1)}{m.group(2)} {float(m.group(3)) * args.model_sphere_y_scale:.6g}", t)
        assert n == 3, n
        open(path, "w").write(t2)
        if OBJ_FILES["model"] not in touched:
            touched.append(OBJ_FILES["model"])
    if args.ee_radius is not None:  # after --geom-scale / --object pin, so it overrides their radius
        for f in EE_FILES:
            path = os.path.join(root, f)
            t = open(path).read()
            t = re.sub(r'(<sphere radius=")[-+.\deE]+(")', lambda m: m.group(1) + str(args.ee_radius) + m.group(2), t)
            t = re.sub(r'(<cylinder radius=")([-+.\deE]+)(" length="0\.1016")',
                       lambda m: m.group(1) + str(min(float(m.group(2)), 0.8 * args.ee_radius)) + m.group(3), t)
            open(path, "w").write(t)
            if f not in touched:
                touched.append(f)
    if args.z_height is not None:
        f = PT + "sampling_params.yaml"
        path = os.path.join(root, f)
        t = open(path).read()
        t2 = re.sub(r"(?m)^(z_height:\s*)[-+.\deE]+", lambda m: m.group(1) + str(args.z_height), t)
        assert t2.count("z_height:") == 1
        open(path, "w").write(t2)
        if f not in touched:
            touched.append(f)
    if args.scale_lcs is not None:
        path = os.path.join(root, C3PLUS_OPTS)
        s = open(path).read()
        s2 = re.sub(r"(?m)^scale_lcs:\s*\w+", "scale_lcs: " + ("true" if args.scale_lcs else "false"), s)
        assert s2.count("scale_lcs:") == 1
        open(path, "w").write(s2)
        touched.append(C3PLUS_OPTS)
    return touched


def restore_overrides(root, touched):
    if touched:
        subprocess.run(["git", "-C", root, "checkout", "--"] + touched, check=False)


def read_channels(root, demo):
    from ruamel.yaml import YAML
    path = f"{root}/examples/sampling_c3/{demo}/parameters/lcm_channels_simulation.yaml"
    if not os.path.exists(path):
        path = f"{root}/examples/sampling_c3/shared_parameters/lcm_channels_simulation.yaml"
    with open(path) as f:
        d = YAML(typ="safe").load(f)
    chans = d.get("object_state_channels") or [d.get("object_state_channel")]
    return [c for c in chans if c], path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", choices=list(PMD), required=True)
    ap.add_argument("--docker", action="store_true", help="exact mode (their image + their procman script)")
    ap.add_argument("--duration", type=float, default=600.0, help="wall seconds after launch")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lcm-port", type=int, default=7667, help="native only: separate port per run")
    ap.add_argument("--no-rewrite", action="store_true", help="native anything: skip multiyaml_rewrite")
    ap.add_argument("--pos-tol", type=float, default=0.02)
    ap.add_argument("--ang-tol", type=float, default=0.1)
    ap.add_argument("--lcmlog", action="store_true", help="record all LCM channels (passive lcm-logger)")
    ap.add_argument("--stale", type=float, default=20.0, help="stop if no object state for this many s")
    ap.add_argument("--sim-mass", type=float, help="push_t: total mass [kg] of the simulated T (theirs: 1.0)")
    ap.add_argument("--model-mass", type=float, help="push_t: total mass [kg] of the controller's T model (theirs: 1.0)")
    ap.add_argument("--scale-lcs", type=int, choices=[0, 1], help="push_t: C3+ scale_lcs (theirs: 1)")
    ap.add_argument("--geom-scale", type=float, help="push_t (S3): scale the T's footprint, the pusher sphere and the "
                    "sampler / goal-tolerance / pose-switch lengths by this factor (heights and masses unchanged)")
    ap.add_argument("--object", choices=["t", "pin"], default="t", help="push_t: 'pin' = our 39 x 10 mm pin in the T's "
                    "slot, our tip radius, tip 5 mm above the table (see apply_pin)")
    ap.add_argument("--model-izz-scale", type=float, help="push_t: multiply the controller model's yaw inertia "
                    "(every link's izz) by this factor (sim object unchanged)")
    ap.add_argument("--model-sphere-y-scale", type=float, help="push_t: multiply the lateral (y) offsets of the "
                    "controller model's 3 ground-contact spheres (sim object unchanged; diagnostic)")
    ap.add_argument("--pin-length", type=float, help="--object pin: bar length [m] (ours 0.039; width stays 0.010)")
    ap.add_argument("--ee-radius", type=float, help="push_t: pusher sphere radius [m] (theirs 0.0195), overrides "
                    "--geom-scale / --object pin")
    ap.add_argument("--z-height", type=float, help="push_t: sample (pusher centre) height [m] (theirs -0.004; table "
                    "top -0.029)")
    ap.add_argument("--scale-fixed", type=float, help="docker only: replace C3's LCS scale s = |A|/|D| by this constant "
                    "(needs the patched external/c3+/core/lcs.cc in pa-exact, which reads /tmp/c3_scale_fixed)")
    args = ap.parse_args()
    if args.scale_fixed is not None and not args.docker:
        sys.exit("--scale-fixed is implemented for --docker only")
    if args.pin_length is not None:
        if args.object != "pin":
            sys.exit("--pin-length needs --object pin")
        PIN["L"] = args.pin_length
    if args.object == "pin" and args.geom_scale is not None:
        sys.exit("--object pin sets its own lengths; no --geom-scale")
    if args.object == "pin" and args.pos_tol == 0.02:
        args.pos_tol = 0.02 * PIN["k_len"]
    if args.geom_scale is not None and args.pos_tol == 0.02:
        args.pos_tol = 0.02 * args.geom_scale
    os.makedirs(args.out, exist_ok=True)
    overrides = any(v is not None for v in (args.sim_mass, args.model_mass, args.scale_lcs, args.geom_scale,
                                         args.ee_radius, args.z_height, args.model_izz_scale,
                                         args.model_sphere_y_scale)) or args.object != "t"
    if overrides and args.demo != "push_t":
        sys.exit("--sim-mass / --model-mass / --scale-lcs / --geom-scale are implemented for push_t only")

    root = os.path.expanduser("~/ext/dairlib_docker" if args.docker else "~/ext/dairlib_pa")
    lcm_url = "udpm://239.255.76.67:7667?ttl=0" if args.docker else f"udpm://239.255.76.67:{args.lcm_port}?ttl=0"
    env = dict(os.environ, LCM_DEFAULT_URL=lcm_url, OMP_NUM_THREADS="1")
    procs = {}

    def launch(name, cmd):
        log = open(os.path.join(args.out, f"{name}.log"), "w")
        procs[name] = subprocess.Popen(cmd, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)

    def stop_all():
        if args.docker:
            for pid in dexec(f"pgrep -f '{DRIVER_PATTERN}'").stdout.split():
                dexec(f"kill -INT {pid}")
            for _ in range(20):
                if not dexec(f"pgrep -f {CTRL_PATTERN}").stdout.split():
                    break
                time.sleep(0.5)
            for pat in (CTRL_PATTERN, DRIVER_PATTERN, "bot-procman-deputy"):
                for pid in dexec(f"pgrep -f '{pat}'").stdout.split():
                    dexec(f"kill -9 {pid}")
        for name in ["sampling_c3", "franka_osc", "franka_sim", "sheriff", "lcm_logger"]:
            p = procs.get(name)
            if p and p.poll() is None:
                os.killpg(p.pid, signal.SIGINT)
        t0 = time.time()
        for p in procs.values():
            try:
                p.wait(timeout=max(0.1, 5 - (time.time() - t0)))
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)

    # --- launch -------------------------------------------------------------------------------------------
    if args.docker:
        if dexec(f"pgrep -f {CTRL_PATTERN}").stdout.split() or dexec("pgrep -f bot-procman-deputy").stdout.split():
            sys.exit("pa-exact already runs a sheriff / sampling_c3 processes; stop them first")
        dexec("rm -f /tmp/c3_scale_fixed")
        if args.scale_fixed is not None:
            dexec(f'sh -c "echo {args.scale_fixed!r} > /tmp/c3_scale_fixed"')
            got = dexec("cat /tmp/c3_scale_fixed").stdout.strip()
            if not got or abs(float(got) - args.scale_fixed) > 1e-12:
                sys.exit(f"could not write /tmp/c3_scale_fixed in pa-exact (got {got!r})")
        rev = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    else:
        if args.demo == "anything" and not args.no_rewrite:
            r = subprocess.run([sys.executable, "examples/sampling_c3/multiyaml_rewrite.py"], cwd=root, env=env,
                               capture_output=True, text=True)
            open(os.path.join(args.out, "multi_rewrite.log"), "w").write(r.stdout + r.stderr)
            if r.returncode != 0:
                sys.exit(f"multiyaml_rewrite failed, see {args.out}/multi_rewrite.log")
        rev = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

    def on_term(signum, frame):  # the queue stops a run with SIGTERM (SIGINT is ignored in background jobs)
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_term)

    touched = []
    if overrides:
        dirty = subprocess.run(["git", "-C", root, "status", "--porcelain", "--", *ALL_OVERRIDE_FILES],
                               capture_output=True, text=True).stdout.strip()
        if dirty:
            sys.exit("their tree already has edits in the override files (left over?):\n" + dirty)
        touched = apply_overrides(root, args)
        diff = subprocess.run(["git", "-C", root, "diff", "--"] + touched, capture_output=True, text=True).stdout
        open(os.path.join(args.out, "overrides.diff"), "w").write(diff)

    lc = lcm.LCM(lcm_url)
    state = {"goal": None, "goal_names": None, "obj": {}, "goals_reached": 0, "sim_t": -1.0, "last_obj": None,
             "last_plan": None}
    events = open(os.path.join(args.out, "events.jsonl"), "w")
    t_start = [None]
    chans = []

    def now():
        return time.time() - t_start[0] if t_start[0] else -1.0

    def on_goal(ch, data):
        state["last_plan"] = time.time()  # C3_FINAL_TARGET comes from the planner every solve
        m = lcmt_c3_state.decode(data)
        g = list(m.state)
        k = 3 + 7 * max(1, len(chans))
        if state["goal"] is None:
            state["goal_names"] = list(m.state_names)
            events.write(json.dumps({"t": now(), "sim_t": state["sim_t"], "ev": "first_goal", "goal": g,
                                     "names": state["goal_names"]}) + "\n")
        elif max(abs(a - b) for a, b in zip(g[3:k], state["goal"][3:k])) > 1e-4:
            state["goals_reached"] += 1
            events.write(json.dumps({"t": now(), "sim_t": state["sim_t"], "ev": "goal_changed",
                                     "n": state["goals_reached"], "goal": g}) + "\n")
            print(f"[{now():7.1f}s sim {state['sim_t']:7.1f}] GOAL reached #{state['goals_reached']}", flush=True)
        events.flush()
        state["goal"] = g

    def on_obj(ch, data):
        m = lcmt_object_state.decode(data)
        state["obj"][ch] = (now(), list(m.position), list(m.position_names))
        state["sim_t"] = m.utime * 1e-6
        state["last_obj"] = time.time()

    if args.lcmlog:
        launch("lcm_logger", [os.path.join(os.path.dirname(sys.executable), "lcm-logger"), f"--lcm-url={lcm_url}",
                              "-q", "-f", os.path.join(args.out, "run.lcmlog")])
    if args.docker:
        # their script runs multi_rewrite first: read the channel list only after the sheriff started it
        procs["sheriff"] = subprocess.Popen(
            ["sg", "docker", "-c", "docker exec -i pa-exact bash -lc 'cd /home/pushanything/dairlib && "
             f"PYTHONPATH=/opt/libbot2/lib/python3/dist-packages:/usr/lib/python3/dist-packages PATH=/opt/libbot2/bin:$PATH python3 - examples/sampling_c3/{PMD[args.demo]} start_experiment_no_logs'"],
            stdin=open(os.path.join(HERE, "procman_headless.py")), cwd=root, env=env,
            stdout=open(os.path.join(args.out, "sheriff.log"), "w"), stderr=subprocess.STDOUT, start_new_session=True)
        t_start[0] = time.time()
        time.sleep(3.0 if args.demo == "anything" else 0.5)
    chans[:], chan_file = read_channels(root, args.demo)
    lc.subscribe("C3_FINAL_TARGET", on_goal)
    for c in chans:
        lc.subscribe(c, on_obj)
    if not args.docker:
        launch("franka_sim", ["bazel-bin/examples/sampling_c3/franka_sim", f"--demo_name={args.demo}",
                              f"--lcm_url={lcm_url}"])
        launch("franka_osc", ["bazel-bin/examples/sampling_c3/franka_osc_controller", "--is_simulation=true",
                              f"--demo_name={args.demo}", f"--lcm_url={lcm_url}"])
        time.sleep(0.05)
        launch("sampling_c3", ["bazel-bin/examples/sampling_c3/franka_sampling_c3_controller",
                               "--is_simulation=true", f"--demo_name={args.demo}", f"--lcm_url={lcm_url}"])
        t_start[0] = time.time()
    state["last_obj"] = time.time() + 30  # grace for startup
    meta = {"demo": args.demo, "docker": args.docker, "dairlib_rev": rev, "channels": chans,
            "sim_mass": args.sim_mass, "model_mass": args.model_mass, "scale_lcs": args.scale_lcs, "scale_fixed": args.scale_fixed, "geom_scale": args.geom_scale, "object": args.object, "ee_radius": args.ee_radius,
            "z_height": args.z_height, "model_izz_scale": args.model_izz_scale,
            "model_sphere_y_scale": args.model_sphere_y_scale,
            "pin_length": args.pin_length,
            "channel_file": chan_file, "lcm": lcm_url, "start": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=1)

    # --- score --------------------------------------------------------------------------------------------
    errs = open(os.path.join(args.out, "errors.jsonl"), "w")
    last_err = -1.0
    exit_reason = "duration"
    last_crash_check = [time.time()]
    try:
        while now() < args.duration:
            if select.select([lc.fileno()], [], [], 0.1)[0]:
                lc.handle()
            for n, p in procs.items():
                if p.poll() is not None:
                    exit_reason = f"{n} exited rc={p.returncode}"
                    raise StopIteration
            if args.docker and time.time() - last_crash_check[0] > 5.0:
                # their sim keeps publishing when the planner dies, so a dead controller looks like a stall
                last_crash_check[0] = time.time()
                for line in open(os.path.join(args.out, "sheriff.log"), errors="replace"):
                    if re.search(r"\[(sampling_c3|franka_sim|franka_osc)\] (terminated|exited)", line):
                        exit_reason = "process died: " + line.strip()[-70:]
                        raise StopIteration
            if state["last_plan"] is not None and time.time() - state["last_plan"] > args.stale:
                # s3/k050 (12-01): the planner went silent at ~45 s without a sheriff 'terminated' line
                exit_reason = f"planner silent for {args.stale} s (no C3_FINAL_TARGET)"
                raise StopIteration
            if time.time() - state["last_obj"] > args.stale:
                exit_reason = f"no object state for {args.stale} s"
                raise StopIteration
            if now() - last_err >= 1.0 and state["goal"] is not None and state["obj"]:
                last_err = now()
                rec = {"t": round(now(), 2), "sim_t": round(state["sim_t"], 2),
                       "goals_reached": state["goals_reached"], "objs": []}
                g = state["goal"]
                for i, c in enumerate(chans):
                    if c not in state["obj"]:
                        continue
                    _, pos, _ = state["obj"][c]
                    q, p = pos[0:4], pos[4:7]  # object state: qw qx qy qz x y z
                    base = 3 + 7 * i           # c3 state: EE xyz, then qw qx qy qz x y z per object
                    gq, gp = g[base:base + 4], g[base + 4:base + 7]
                    e_pos = math.hypot(p[0] - gp[0], p[1] - gp[1])
                    e_ang = quat_angle(q, gq)
                    rec["objs"].append({"xy": [round(p[0], 3), round(p[1], 3)], "e_pos": round(e_pos, 4),
                                        "e_ang": round(e_ang, 3), "ok": e_pos < args.pos_tol and e_ang < args.ang_tol})
                if int(now()) % 30 == 0:
                    print(f"[{now():7.1f}s sim {state['sim_t']:7.1f}] goals {state['goals_reached']} errs " +
                          " ".join(f"{o['e_pos']*100:.1f}cm/{o['e_ang']:.2f}" for o in rec["objs"]), flush=True)
                errs.write(json.dumps(rec) + "\n")
                errs.flush()
    except (StopIteration, KeyboardInterrupt) as e:
        if isinstance(e, KeyboardInterrupt):
            exit_reason = "interrupted"
    finally:
        stop_all()
        restore_overrides(root, touched)
        if args.docker:
            dexec("rm -f /tmp/c3_scale_fixed")
        n_ctrl = None
        try:
            n_ctrl = open(os.path.join(args.out, "sheriff.log" if args.docker else "sampling_c3.log")).read().count("Detected goal change!") - 1
        except OSError:
            pass
        summary = {"exit": exit_reason, "elapsed": round(now(), 1), "sim_t": round(state["sim_t"], 1),
                   "rtf": round(state["sim_t"] / max(now(), 1e-6), 3), "goals_reached": state["goals_reached"],
                   "controller_goal_changes": n_ctrl}
        json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
