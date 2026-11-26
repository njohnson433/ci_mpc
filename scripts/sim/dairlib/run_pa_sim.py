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
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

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
        rev = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    else:
        if args.demo == "anything" and not args.no_rewrite:
            r = subprocess.run([sys.executable, "examples/sampling_c3/multiyaml_rewrite.py"], cwd=root, env=env,
                               capture_output=True, text=True)
            open(os.path.join(args.out, "multi_rewrite.log"), "w").write(r.stdout + r.stderr)
            if r.returncode != 0:
                sys.exit(f"multiyaml_rewrite failed, see {args.out}/multi_rewrite.log")
        rev = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

    lc = lcm.LCM(lcm_url)
    state = {"goal": None, "goal_names": None, "obj": {}, "goals_reached": 0, "sim_t": -1.0, "last_obj": None}
    events = open(os.path.join(args.out, "events.jsonl"), "w")
    t_start = [None]
    chans = []

    def now():
        return time.time() - t_start[0] if t_start[0] else -1.0

    def on_goal(ch, data):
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
            "channel_file": chan_file, "lcm": lcm_url, "start": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=1)

    # --- score --------------------------------------------------------------------------------------------
    errs = open(os.path.join(args.out, "errors.jsonl"), "w")
    last_err = -1.0
    exit_reason = "duration"
    try:
        while now() < args.duration:
            if select.select([lc.fileno()], [], [], 0.1)[0]:
                lc.handle()
            for n, p in procs.items():
                if p.poll() is not None:
                    exit_reason = f"{n} exited rc={p.returncode}"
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
