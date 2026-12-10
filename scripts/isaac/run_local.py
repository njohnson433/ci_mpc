#!/usr/bin/env python3
"""Local executor for S1 batches on this workstation (2026-12-10), next to Euler (scripts/isaac/euler/run_batch.sh).

    scripts/isaac/run_local.py NAME [--commit HEAD] [--parallel N] -- <c3plus_batch args>
    e.g.  run_local.py sg_smoke -- --configs PDS1pK1 PDS1pK2 PDS1pK4 --seeds 0 1000

Same as an Euler batch: the code of ONE committed state (git archive of --commit into ~/ci_mpc_runs/local_code/<sha>,
never the live working tree), the same data files (scene inputs in ~/ci_mpc_runs; hashes = Euler's isaac_runs/data,
checked 2026-12-10), the same per-run files and folder layout <root>/<NAME>/<config>/s<seed>; run_config.json gets
executor "local", host and the commit. Output root ~/ci_mpc_runs/isaac_local/<NAME> (Euler results are fetched to
~/ci_mpc_runs/isaac_euler/<NAME>): the two merge by config / seed without special cases. Rendering off, Kit threads 6.

THIS WORKSTATION DRIVES THE REAL FR3. Sim runs never overlap hardware experiments:
  * refuses to start while a robot session is detected: the lock file ROBOT_LOCK (created by
    scripts/real/mpc_free_space_session.sh while the robot is up) or any running franka / ros2_control robot process;
  * checks again every 10 s while running and, on a robot session, terminates its own batch (process group it started).
Shared machine: parallel runs are capped by free resources (6 CPUs + 10 GB per run; 4 CPUs / 8 GB for the system and
8 CPUs / 16 GB for the other sessions stay free) and by --parallel (max 3).
"""
import argparse
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ROBOT_LOCK = os.path.expanduser("~/.ci_mpc_robot.lock")
ROBOT_PATTERNS = ("franka.launch.py", "franka_hardware", "ros2_control_node", "push_c3plus_real.py")
CPU_PER_RUN, GB_PER_RUN = 6, 10
CPU_RESERVE, GB_RESERVE = 4 + 8, 8 + 16          # system + the other sessions (gpu-c3, vec)
MAX_PAR = 3


def robot_session():
    """reason string if a robot session is (or may be) running, else ''."""
    if os.path.exists(ROBOT_LOCK):
        return f"lock file {ROBOT_LOCK} (remove it only if no robot session runs)"
    out = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True).stdout
    me = str(os.getpid())
    for ln in out.splitlines():
        pid, _, args = ln.strip().partition(" ")
        if pid == me or "run_local.py" in args:
            continue
        for p in ROBOT_PATTERNS:
            if p in args and "defunct" not in args:
                return f"robot process {pid}: {args[:120]}"
    return ""


def free_slots():
    """(runs that fit now, detail): by MemAvailable and the 1-min load on the logical CPUs."""
    mem = {ln.split(":")[0]: int(ln.split()[1]) for ln in open("/proc/meminfo")}
    avail_gb = mem["MemAvailable"] / 1024 / 1024
    ncpu = os.cpu_count()
    load = os.getloadavg()[0]
    by_cpu = int((ncpu - load - CPU_RESERVE) // CPU_PER_RUN)
    by_mem = int((avail_gb - GB_RESERVE) // GB_PER_RUN)
    return max(0, min(by_cpu, by_mem, MAX_PAR)), f"{ncpu} CPUs, load {load:.1f}, {avail_gb:.0f} GB available"


def snapshot(commit):
    sha = subprocess.run(["git", "-C", ROOT, "rev-parse", commit], capture_output=True, text=True, check=True).stdout.strip()
    dst = os.path.expanduser(f"~/ci_mpc_runs/local_code/{sha[:12]}/ci_mpc")
    if not os.path.exists(os.path.join(dst, "scripts", "isaac", "c3plus_batch.py")):
        os.makedirs(dst, exist_ok=True)
        arc = subprocess.Popen(["git", "-C", ROOT, "archive", sha], stdout=subprocess.PIPE)
        subprocess.run(["tar", "-x", "-C", dst], stdin=arc.stdout, check=True)
        arc.wait()
    return sha[:12], dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--commit", default="HEAD")
    ap.add_argument("--parallel", type=int, default=MAX_PAR)
    ap.add_argument("--domain-base", type=int, default=150, help="ROS domains base..base+N (not the robot's)")
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)          # own options before "--", batch args after
    a = ap.parse_args(argv[:cut])
    args = argv[cut + 1:]
    why = robot_session()
    if why:
        sys.exit(f"run_local: NOT STARTING, robot session: {why}")
    n, detail = free_slots()
    n = min(n, a.parallel)
    if n < 1:
        sys.exit(f"run_local: no room for a run now ({detail}); try later")
    sha, code = snapshot(a.commit)
    out = os.path.expanduser(f"~/ci_mpc_runs/isaac_local/{a.name}")
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ, S1_EXECUTOR="local", S1_CODE_COMMIT=sha, NO_RENDER="1", KIT_THREADS=str(CPU_PER_RUN),
               OPENBLAS_CORETYPE="Haswell", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",  # run_env.REQUIRED
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cmd = [sys.executable, os.path.join(code, "scripts", "isaac", "c3plus_batch.py"), "--out", out, "--parallel", str(n),
           "--domain-base", str(a.domain_base), "--executor", "local"] + args
    print(f"run_local: {a.name}: commit {sha}, {n} parallel ({detail}) -> {out}", flush=True)
    log = open(os.path.join(out, "run_local.log"), "a")
    p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    open(os.path.join(out, "run_local.pid"), "w").write(f"{p.pid}\n")
    while p.poll() is None:
        time.sleep(10)
        why = robot_session()
        if why:
            print(f"run_local: ROBOT SESSION ({why}): stopping batch pgid {p.pid}", flush=True)
            os.killpg(p.pid, signal.SIGTERM)
            time.sleep(15)
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
            sys.exit(3)
    print(f"run_local: {a.name} finished rc {p.returncode}", flush=True)
    sys.exit(p.returncode)


if __name__ == "__main__":
    main()
