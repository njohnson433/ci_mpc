#!/usr/bin/env python3
"""H1 pass on vec (Euler): split a run manifest into vec launches, submit them as a Slurm job array, collect, resubmit.

    euler_h1.py plan    BATCH --manifest M.json [--executor vec] [--n 256] [--jobs-per-launch 320]
    euler_h1.py submit  BATCH [--concurrent 7] [--cpus 32] [--time 04:00:00] [--launches 0,3,...]
    euler_h1.py status  BATCH                 # per launch: runs done (summary.json) / planned, Slurm state
    euler_h1.py collect BATCH                 # rsync results back, label_sg.py (hand / goal-pose graspable labels)
    euler_h1.py resubmit BATCH                # new launches from the runs without summary.json, then submit

Manifest: the owner's format (scripts/h1/make_manifest.py): runs = [{config, seed[, executor]}]; as c3plus_batch, one
--seed = scene index = planner / episode seed. Launch = one vec process (sg_vec.py --jobs --layout h1): all its runs must
share the physics set-up (object, masses, friction, controller, camera: the env without the layout keys) and the body count
(sg_vec checks it again and refuses otherwise); a group larger than --jobs-per-launch is split. Results:
<scratch>/isaac_runs/vec_env/h1/BATCH/runs/<config>/s<seed>/ (= the owner's H1 layout), local copy
~/ci_mpc_runs/vec_env/h1/BATCH/. Per-env resets with the park reset (decision 12-10); slots by slots.assign.
"""
import argparse
import glob
import json
import shutil
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ISAAC = os.path.join(ROOT, "scripts", "isaac")
LOCAL = os.path.expanduser("~/ci_mpc_runs/vec_env/h1")
HOST = os.environ.get("EULER_HOST", "euler")
LAYOUT_KEYS = ("PUSH_CLUTTER", "PUSH_XY", "PUSH_YAW")
PHYS_FLAGS = ("--object", "--mass", "--pusher-offset", "--table-z", "--sg-frames", "--urdf")


def sh(cmd, check=True):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if check and r.returncode:
        raise RuntimeError(f"{cmd}\n{r.stderr}")
    return r.stdout


def scratch():
    return sh(f"ssh {HOST} 'echo $SCRATCH' 2>/dev/null").strip()


def group_key(config, scene):
    """physics set-up of (config, scene) from c3plus_batch (cheap; sg_vec does the strict check)."""
    sys.path.insert(0, ISAAC)
    import c3plus_batch as CB
    xargs, xenv = CB.seed_extra(config, scene)
    env = {**CB.ENV, **CB.CONFIG_ENV.get(config, {}), **xenv}
    argv = list(CB.CONFIGS[config]) + list(xargs)
    flags = {}
    for i, t in enumerate(argv[:-1]):           # later occurrences win, as argparse
        if t in PHYS_FLAGS:
            flags[t] = argv[i + 1]
    n_bodies = 1 + len([c for c in (env.get("PUSH_CLUTTER") or "").split(";") if c.strip()])
    items = [c.strip().split(":") for c in (env.get("PUSH_CLUTTER") or "").split(";") if c.strip()]
    kinds = sorted({f[0] for f in items})
    cmass = sorted({f[2] for f in items if len(f) > 2})
    phys = {k: v for k, v in env.items() if k not in LAYOUT_KEYS}
    return json.dumps(dict(env=phys, flags=flags, n_bodies=n_bodies, clutter_kinds=kinds, clutter_masses=cmass),
                      sort_keys=True)


def bdir(batch):
    return os.path.join(LOCAL, batch)


def cmd_plan(a):
    M = json.load(open(a.manifest))
    runs = [r for r in M["runs"] if not a.executor or r.get("executor") in (None, a.executor)]
    groups, unplanned = {}, {}
    for r in runs:
        try:
            k = group_key(r["config"], int(r["seed"]))
        except Exception as e:  # noqa: BLE001  (e.g. no layout for an object: reported, not planned)
            unplanned.setdefault(f"{type(e).__name__}: {e}", []).append(r)
            continue
        groups.setdefault(k, []).append(r)
    for why, rs in unplanned.items():
        print(f"NOT PLANNED: {len(rs)} runs ({sorted({r['config'] for r in rs})[:3]}...): {why}")
    diag = set()                    # --diag-sample: one run per config (first replicate is the config's own; lowest scene)
    if a.diag_sample:
        first = {}
        for rs in groups.values():
            for r in rs:
                if r["config"] not in first or int(r["seed"]) < int(first[r["config"]]["seed"]):
                    first[r["config"]] = r
        diag = {(c, int(r["seed"])) for c, r in first.items()}
    launches = []
    for k, rs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        rs = sorted(rs, key=lambda r: (r["config"], int(r["seed"])))
        sz = -(-len(rs) // -(-len(rs) // a.jobs_per_launch))     # equal parts of <= jobs_per_launch (no 17-job tails)
        for i in range(0, len(rs), sz):
            part = rs[i:i + sz]
            launches.append(dict(group=json.loads(k)["n_bodies"], n=min(a.n, len(part)),
                                 jobs=[dict(config=r["config"], scene=int(r["seed"]), seed=int(r["seed"]),
                                            **({"diag": True} if (r["config"], int(r["seed"])) in diag else {}))
                                       for r in part]))
    os.makedirs(bdir(a.batch), exist_ok=True)
    json.dump(dict(manifest=os.path.abspath(a.manifest), executor=a.executor, n=a.n, jobs_per_launch=a.jobs_per_launch,
                   n_runs=len(runs) - sum(map(len, unplanned.values())), n_groups=len(groups),
                   diag_sample=a.diag_sample or None, n_diag=len(diag),
                   unplanned={w: [dict(config=r["config"], seed=r["seed"]) for r in rs] for w, rs in unplanned.items()},
                   launches=launches),
              open(os.path.join(bdir(a.batch), "plan.json"), "w"), indent=1)
    if diag:
        print(f"planner-call logging (sg-diag) for {len(diag)} runs, one per config -> pds2_calls/{a.diag_sample}")
    print(f"{sum(map(len, groups.values()))} runs in {len(groups)} physics groups -> {len(launches)} launches "
          f"(jobs per launch {[len(L['jobs']) for L in launches]})")


def _push(a, S, launches_idx):
    P = json.load(open(os.path.join(bdir(a.batch), "plan.json")))
    R = f"{S}/isaac_runs/vec_env/h1/{a.batch}"
    code = f"{S}/isaac_code/vec_env_h1_{a.batch}"           # per batch, pinned commit (below)
    sh(f"ssh {HOST} 'mkdir -p {R}/launches {R}/runs {R}/logs {code} {S}/isaac_runs/data/vec_env/ref/PDGc3pR1844s04/s0' 2>/dev/null")
    # the batch's code is PINNED to one commit (plan.json "code_commit", set at the first submit): every later
    # submit / resubmit / split ships that commit's tree, never the worktree (12-11: a resubmit after the perception-3b
    # merge had shipped the merged code into h1c1's code dir mid-pass; restored within 2 min, no task had started)
    if not P.get("code_commit"):
        P["code_commit"] = sh(f"cd {ROOT} && git rev-parse HEAD").strip()
        assert not sh(f"cd {ROOT} && git status --porcelain -- ci_mpc_planner scripts").strip(), \
            "uncommitted changes in ci_mpc_planner/ or scripts/: commit before the first submit (the code is pinned)"
        json.dump(P, open(os.path.join(bdir(a.batch), "plan.json"), "w"), indent=1)
    cc = P["code_commit"]
    tree = os.path.join(bdir(a.batch), f"code_{cc[:10]}")
    if not os.path.isdir(tree):
        os.makedirs(tree)
        sh(f"cd {ROOT} && git archive {cc} | tar -x -C {tree}")
    npz = sh(f"cd {ROOT} && git ls-tree -r --name-only {cc} | grep '[.]npz$' | grep -v '^docs/' || true").split()
    inc = " ".join(f"--include=/{f}" for f in npz)
    sh(f"rsync -az --delete --exclude .git --exclude __pycache__ {inc} --exclude 'mujoco_push/runs' "
       f"--exclude 'mujoco_push/assets' --exclude docs --exclude hardware --exclude '*.mp4' --exclude '*.npz' "
       f"{tree}/ {HOST}:{code}/")
    print(f"code: {cc[:10]} (pinned for batch {a.batch})")
    sh(f"rsync -az ~/ci_mpc_runs/vec_env/ref/PDGc3pR1844s04/s0/physics_settings.json "
       f"{HOST}:{S}/isaac_runs/data/vec_env/ref/PDGc3pR1844s04/s0/")
    for i in launches_idx:
        L = P["launches"][i]
        p = os.path.join(bdir(a.batch), "launches", f"L{i:03d}.json")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        json.dump(L["jobs"], open(p, "w"))
        sh(f"rsync -az {p} {HOST}:{R}/launches/")
    return P, R, code


def submit(a, idx):
    S = scratch()
    P, R, code = _push(a, S, idx)
    excl = "eu-g3-062,eu-lo-g3-027"         # eu-lo-g3-027: GPU "busy or unavailable" at Kit start (h1t L005, L008 12-13)
    a100 = sh(f"ssh {HOST} \"sinfo -h -N -o '%N %G'\" 2>/dev/null").splitlines()
    a100 = sorted({ln.split()[0] for ln in a100 if "a100" in ln})
    if a100 and "a100" not in a.gpu_type:              # A100 only where asked for (gpupr): elsewhere excluded as before
        excl += "," + ",".join(a100)
    ns = {i: P["launches"][i]["n"] for i in idx}
    arr = ",".join(str(i) for i in idx)
    job = f"""#!/bin/bash
#SBATCH --job-name=vec_h1_{a.batch}
#SBATCH --array={arr}%{a.concurrent}
#SBATCH --gpus={a.gpu_type + ":1" if a.gpu_type else "1"}
#SBATCH --cpus-per-task={a.cpus}
#SBATCH --mem-per-cpu={a.mem_per_cpu}
#SBATCH --time={a.time}
#SBATCH --output={R}/logs/L%a_%A.out
#SBATCH --exclude={excl}
{f"#SBATCH --partition={a.partition}" if a.partition else ""}
set -uo pipefail
ulimit -u 65536 || true
I=$SLURM_ARRAY_TASK_ID; L=$(printf L%03d $I)
declare -A NS=({" ".join(f"[{i}]={n}" for i, n in ns.items())})
H={S}/isaac_home; SIF={S}/isaac_build/isaac_euler.sif
K=""; for t in 1 2 3; do K=$(apptainer exec $SIF cat /opt/kit_dir) && break; sleep 30; done
[ -n "$K" ] || {{ echo "container start failed on $(hostname)"; exit 1; }}
GL=""; for f in /usr/share/vulkan/icd.d/nvidia_icd.json /etc/vulkan/icd.d/nvidia_icd.json /usr/share/glvnd/egl_vendor.d/10_nvidia.json; do [ -f $f ] && GL="$GL --bind $f:$f"; done
{{ echo "launch $L job $SLURM_JOB_ID partition ${{SLURM_JOB_PARTITION:-?}} host $(hostname) start $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)"; lscpu | grep "Model name"; nvidia-smi --query-gpu=name --format=csv,noheader; }} > {R}/logs/$L.node
PROCS={a.procs}; W=$(( ({a.cpus} - 4) / PROCS )); [ $W -ge 1 ] || W=1
PIDS=""
# Kit sometimes segfaults at startup (rc 139 in the crash reporter / telemetry plugin: L005, L049): retry such a
# process up to twice; --skip-done makes a retry safe
run_p() {{
  local p=$1 LG={R}/logs/$L$( [ $PROCS -gt 1 ] && echo p$1 ).log r t t0
  for t in 1 2 3; do
    t0=$(date +%s)
    apptainer exec --nv --home $H:/home/njohnson $GL --bind /scratch --bind {code}:/opt/franka_ros2_ws/src/ci_mpc \\
      --bind $H/kit/cache:$K/cache --bind $H/kit/data:$K/data --bind $H/kit/logs:$K/logs --bind {S} $SIF \\
    bash -c "export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 && cd /opt/franka_ros2_ws/src/ci_mpc && /opt/IsaacLab/.venv/bin/python scripts/vec_env/sg_vec.py --jobs {R}/launches/$L.json --layout h1 --skip-done --part $p/$PROCS --n ${{NS[$I]}} --workers $W --out {R}/runs --tag $L.p$p {a.extra}" > $LG 2>&1 &
    c=$!; hung=0
    # startup watchdog: Kit can also hang at startup with no exit (L131 p1, 4 h): no "[sg]" line within 900 s -> kill, retry
    while kill -0 $c 2>/dev/null && ! grep -q "^\[sg\]" $LG 2>/dev/null; do
      [ $(( $(date +%s) - t0 )) -ge 900 ] && {{ hung=1; kill $c; sleep 20; kill -9 $c 2>/dev/null; break; }}
      sleep 10
    done
    wait $c; r=$?
    if [ $hung = 1 ]; then r=139; elif [ $r != 139 ] || [ $(( $(date +%s) - t0 )) -ge 300 ]; then return $r; fi
    mv $LG $LG.crash$t; echo "p$p Kit startup crash/hang (rc $r, hung $hung), retry $t" >> {R}/logs/$L.node; sleep 30
  done
  return $r
}}
for p in $(seq 0 $((PROCS - 1))); do
  run_p $p &
  PIDS="$PIDS $!"
  sleep 20                                   # staggered Kit starts
done
# any PhysX error (e.g. a GPU buffer overflow: "will miss interactions") invalidates the launch: stop it, fail the task
while true; do
  alive=0; for P in $PIDS; do kill -0 $P 2>/dev/null && alive=1; done
  [ $alive = 1 ] || break
  if grep -q "PhysX error" {R}/logs/$L*.log 2>/dev/null; then echo "PhysX error in $L: killed" >> {R}/logs/$L.node; kill $PIDS; sleep 20; kill -9 $PIDS 2>/dev/null; exit 3; fi
  sleep 15
done
rc=0; for P in $PIDS; do wait $P; r=$?; [ $r -gt $rc ] && rc=$r; done
grep -q "PhysX error" {R}/logs/$L*.log && {{ echo "PhysX error in $L" >> {R}/logs/$L.node; exit 3; }}
echo "end $(date +%T) rc $rc load $(cut -d' ' -f1-3 /proc/loadavg)" >> {R}/logs/$L.node
exit $rc
"""
    jf = os.path.join(bdir(a.batch), f"job_{'_'.join(map(str, idx))[:40]}.sbatch")
    open(jf, "w").write(job)
    sh(f"rsync -az {jf} {HOST}:{R}/")
    out = sh(f"ssh {HOST} 'sbatch {R}/{os.path.basename(jf)}' 2>/dev/null")
    print(out.strip(), f"(launches {arr})")
    with open(os.path.join(bdir(a.batch), "submissions.log"), "a") as fh:
        fh.write(f"{out.strip()} launches {arr}\n")


def cmd_submit(a):
    P = json.load(open(os.path.join(bdir(a.batch), "plan.json")))
    idx = _parse_idx(a.launches) if a.launches else list(range(len(P["launches"])))
    sup = [i for i in idx if P["launches"][i].get("superseded")]
    assert not (a.launches and sup), f"launches {sup} are superseded (split)"
    submit(a, [i for i in idx if i not in sup])


def _done_runs(a):
    S = scratch()
    out = sh(f"ssh {HOST} 'cd {S}/isaac_runs/vec_env/h1/{a.batch}/runs 2>/dev/null && ls -d */s*/summary.json' 2>/dev/null",
             check=False)
    return {tuple(p.split("/")[:2]) for p in out.split()}


def cmd_status(a):
    P = json.load(open(os.path.join(bdir(a.batch), "plan.json")))
    done = _done_runs(a)
    tot = 0
    for i, L in enumerate(P["launches"]):
        d = sum((j["config"], f"s{j['seed']}") in done for j in L["jobs"])
        tot += d
        print(f"L{i:03d}: {d}/{len(L['jobs'])} runs done ({L['group']} bodies, n {L['n']})"
              + (" [superseded]" if L.get("superseded") else ""))
    planned = {(j["config"], f"s{j['seed']}") for L in P["launches"] for j in L["jobs"]}
    print(f"total {len(planned & done)}/{P['n_runs']} runs done (unique; resubmitted launches repeat runs)")
    print(sh(f"ssh {HOST} 'squeue -u $USER -h -n vec_h1_{a.batch} -o \"%i %T %M %N\"' 2>/dev/null", check=False))


def cmd_incidents(a):
    """Kit startup crashes / hangs and retries per config group (object, mass, s variant), from the logs (collect
    rsyncs them). One process start = one (launch, part, try). Crash: rc 139 (log has [Fatal] lines, no [sg] line);
    hang: no [sg] line and no [Fatal] (killed by the watchdog, or by the time limit before it existed). Retried: the
    start was followed by another try of the same part (.crash<t> logs). A process's runs are launch_jobs[p::PROCS]."""
    import collections
    import re
    B = bdir(a.batch)
    lg = os.path.join(B, "logs")
    starts = collections.defaultdict(list)                      # (launch, part) -> [(kind, file)]
    for f in sorted(os.listdir(lg)):
        m = re.match(r"L(\d{3})(?:p(\d+))?\.log(?:\.crash(\d+))?$", f)
        if not m:
            continue
        txt = open(os.path.join(lg, f), errors="ignore").read()
        sg = re.search(r"^\[sg\]", txt, re.M) is not None
        kind = "ok" if sg else ("crash" if "[Fatal]" in txt else "hang")
        starts[(int(m.group(1)), int(m.group(2) or 0))].append((int(m.group(3) or 99), kind))
    nproc = collections.Counter(L for L, _ in starts)
    allk = [(L, p, t, k) for (L, p), tr in sorted(starts.items()) for t, k in sorted(tr)]
    print(f"process starts {len(allk)}: " + ", ".join(f"{k} {sum(x[3] == k for x in allk)}" for k in ("ok", "crash", "hang")))
    print("incidents: " + ", ".join(f"L{L:03d}p{p}{'' if t == 99 else f' try{t}'} {k}" for L, p, t, k in allk if k != "ok"))
    def grp(cfg):
        m = re.match(r"PDS2H1_(\w+)$", cfg)
        if m:
            return ("pin", "22.6 g", m.group(1))
        m = re.match(r"OS_decH1(\w+?)r\d_(\w+?)(?:__m([\d.]+))?$", cfg)
        return (m.group(2), (m.group(3) or "default") + (" g" if m.group(3) else ""), m.group(1))
    T = collections.defaultdict(lambda: collections.Counter())
    for (L, p), tries in starts.items():
        f = os.path.join(B, "launches", f"L{L:03d}.json")
        if not os.path.exists(f):
            continue
        jobs = json.load(open(f))[p::nproc[L]]
        tries.sort()
        for i, (_, kind) in enumerate(tries):
            retried = i + 1 < len(tries)
            for g in {grp(j["config"]) for j in jobs}:
                T[g]["starts"] += 1
                T[g][kind] += 1
                T[g]["retried"] += kind != "ok" and retried
                T[g]["runs_lost_to_resubmit"] += 0 if kind == "ok" or retried else sum(grp(j["config"]) == g for j in jobs)
    rows = sorted(T.items())
    print(f"{'object':12s} {'mass':9s} {'variant':7s} {'starts':>6s} {'crash':>5s} {'hang':>4s} {'retried':>7s} {'runs->resubmit':>14s}")
    for (o, m, v), c in rows:
        print(f"{o:12s} {m:9s} {v:7s} {c['starts']:6d} {c['crash']:5d} {c['hang']:4d} {c['retried']:7d} {c['runs_lost_to_resubmit']:14d}")
    tot = sum((c for _, c in rows), collections.Counter())
    print(f"process starts (with group overlap) {tot['starts']}, crash {tot['crash']}, hang {tot['hang']}, retried {tot['retried']}")
    by = collections.defaultdict(lambda: collections.Counter())
    for (o, m, v), c in rows:
        for k, key in (("object", o), ("mass", f"{o} {m}"), ("variant", v)):
            by[k][key + "|starts"] += c["starts"]
            by[k][key + "|bad"] += c["crash"] + c["hang"]
    for k, C in by.items():
        keys = sorted({x.split("|")[0] for x in C})
        print(f"by {k}: " + ", ".join(f"{x} {C[x + '|bad']}/{C[x + '|starts']}" for x in keys))


def validate_runs(root):
    """Only complete runs reach labelling: a run dir (<config>/s<seed>, one per run id, so a rerun overwrites it) is
    complete if summary.json (written last by sg_vec) and run_config.json parse, attempts.csv has n_attempts rows and
    traj.npz is a sound zip. Anything else (a process killed inside write(), never seen so far) is moved to
    runs_invalid/ and listed; resubmit reruns it (no summary.json -> not done)."""
    import csv
    import zipfile
    bad = []
    for d in sorted(glob.glob(os.path.join(root, "*", "s*"))):
        try:
            sm = json.load(open(os.path.join(d, "summary.json")))
            rc = json.load(open(os.path.join(d, "run_config.json")))
            n = sum(1 for _ in csv.DictReader(open(os.path.join(d, "attempts.csv"))))
            assert n == sm["n_attempts"] == rc["n_attempts"] == len(sm["results"]), "attempt count"
            assert zipfile.ZipFile(os.path.join(d, "traj.npz")).testzip() is None, "traj.npz"
        except Exception as e:                                  # noqa: BLE001  (any defect -> quarantine)
            bad.append((d, repr(e)[:100]))
    for d, why in bad:
        dst = d.replace(os.sep + "runs" + os.sep, os.sep + "runs_invalid" + os.sep, 1)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.rmtree(dst, ignore_errors=True)
        shutil.move(d, dst)
        print(f"invalid run moved to runs_invalid: {d} ({why})")
    print(f"validate: {len(glob.glob(os.path.join(root, '*', 's*')))} complete runs, {len(bad)} invalid")
    return bad


def cmd_collect(a):
    S = scratch()
    os.makedirs(os.path.join(bdir(a.batch), "runs"), exist_ok=True)
    sh(f"rsync -az {HOST}:{S}/isaac_runs/vec_env/h1/{a.batch}/runs/ {bdir(a.batch)}/runs/")
    sh(f"rsync -az {HOST}:{S}/isaac_runs/vec_env/h1/{a.batch}/logs/ {bdir(a.batch)}/logs/")
    validate_runs(os.path.join(bdir(a.batch), "runs"))
    Pv = json.load(open(os.path.join(bdir(a.batch), "plan.json")))
    if Pv.get("void"):
        write_void_md(Pv, os.path.join(bdir(a.batch), "runs"))
    py = os.path.expanduser("~/IsaacLab/.venv/bin/python")         # coal for the hand check
    env = "OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1"
    print(sh(f"{env} {py} {ROOT}/scripts/h1/label_sg.py {bdir(a.batch)}/runs"))
    P = json.load(open(os.path.join(bdir(a.batch), "plan.json")))
    if P.get("diag_sample"):
        collect_diag(a.batch, P)


DIAG_README = """# {name}: planner calls of the vec H1 coarse pass (batch {batch})

One run per config ({n_cfg} configs here, {n_have} collected so far): the config's lowest scene; the replicate is part
of the config name (r0/r1/r2). Logged with the vec equivalent of push_c3plus --sg-diag
(scripts/vec_env/sg_vec.py, job field "diag"): every planner call of the run.

<config>/diag_requests.pkl  pickle dict, push_c3plus --sg-diag format:
    planner_cfg, kinds, masses, args, K, cycles = [dict(req=PlanRequest, pre_v=pusher velocity over the last executed
    interval before the stop of the previous cycle (None for the first plan or if that cycle stopped before knot K-1), plan=Plan, state=C3Planner.snapshot() BEFORE
    the call)], plus sim="vec", config, scene, seed.
    Replay one call: P = s1_planner.C3Planner(planner_cfg, kinds=kinds, masses=masses, art_args=args)  (args: the dict);
    P.restore(c["state"]); P.plan(c["req"])  (thread env: OPENBLAS_CORETYPE=Haswell, *_NUM_THREADS=1).
<config>/run_config.json, summary.json, attempts.csv  the run itself (h1 layout copy).

Logging does not change results: the snapshot is serialized in the planner worker before plan() and nothing is fed
back (A/B check in docs/VEC_ENV.md: attempts / series / traj identical with and without logging).
Source runs: ~/ci_mpc_runs/vec_env/h1/{batch}/runs/<config>/s<scene>/. Objects not in this batch (nut, wrench) follow
with their launch.
"""


def void_reason(P, config):
    """plan.json "void": [{match (regex on the config name), reason, date}] -> the reason, or None."""
    import re
    for v in P.get("void", []):
        if re.search(v["match"], config):
            return v["reason"] + f" ({v['date']})"
    return None


VOID_MD = """# VOID results in this directory

Runs whose config matches a rule below are VOID: kept for reference, never to be used as results.

{rules}
"""


def write_void_md(P, root):
    os.makedirs(root, exist_ok=True)
    open(os.path.join(root, "VOID.md"), "w").write(VOID_MD.format(rules="\n".join(
        f"- `{v['match']}`: {v['reason']} ({v['date']})" for v in P.get("void", []))))


def cmd_void(a):
    """mark configs void (regex --match, --reason): plan.json "void", VOID.md in the local and Euler runs dirs."""
    import datetime
    P = json.load(open(os.path.join(bdir(a.batch), "plan.json")))
    P.setdefault("void", []).append(dict(match=a.match, reason=a.reason, date=str(datetime.date.today())))
    json.dump(P, open(os.path.join(bdir(a.batch), "plan.json"), "w"), indent=1)
    write_void_md(P, os.path.join(bdir(a.batch), "runs"))
    S = scratch()
    sh(f"rsync -az {bdir(a.batch)}/runs/VOID.md {HOST}:{S}/isaac_runs/vec_env/h1/{a.batch}/runs/")
    allc = {j["config"] for L in P["launches"] for j in L["jobs"]}
    print(f"void: {sum(void_reason(P, c) is not None for c in allc)}/{len(allc)} configs match the rules")


def collect_diag(batch, P):
    name = P["diag_sample"]
    dst = os.path.expanduser(f"~/ci_mpc_runs/pds2_calls/{name}")
    jobs = [j for L in P["launches"] for j in L["jobs"] if j.get("diag")]
    have = 0
    for j in {(j["config"], j["seed"]): j for j in jobs}.values():
        src = os.path.join(bdir(batch), "runs", j["config"], f"s{j['seed']}")
        if not os.path.exists(os.path.join(src, "diag_requests.pkl")):
            continue
        vr = void_reason(P, j["config"])
        d = os.path.join(dst, "VOID", j["config"]) if vr else os.path.join(dst, j["config"])
        os.makedirs(d, exist_ok=True)
        if vr:
            open(os.path.join(d, "VOID.txt"), "w").write(f"VOID: {vr}\n")
        for f in ("diag_requests.pkl", "run_config.json", "summary.json", "attempts.csv"):
            if os.path.exists(os.path.join(src, f)):
                shutil.copy2(os.path.join(src, f), d)
        have += 1
    os.makedirs(dst, exist_ok=True)
    rb = os.path.join(dst, f"README_{batch}.md")                # one section per batch (h1c1, h1c2, ... share the dir)
    open(rb, "w").write(DIAG_README.format(name=name, batch=batch, n_cfg=len({j["config"] for j in jobs}), n_have=have))
    if P.get("void"):
        open(rb, "a").write(
            "\n## VOID configs\n\nCalls of void configs are kept under VOID/<config>/ (with VOID.txt) and must not be "
            "used:\n\n" + "\n".join(f"- `{v['match']}`: {v['reason']} ({v['date']})" for v in P["void"]) + "\n")
    open(os.path.join(dst, "README.md"), "w").write("\n\n".join(open(os.path.join(dst, f)).read()
                                                               for f in sorted(os.listdir(dst)) if f.startswith("README_")))
    print(f"planner calls: {have}/{len({j['config'] for j in jobs})} configs in {dst}")


def cmd_split(a):
    """re-plan launches that have not run (--launches): their jobs go into new launches of <= --jobs-per-launch per
    physics group (the old ones are marked superseded and never submitted again); then submit the new ones."""
    P = json.load(open(os.path.join(bdir(a.batch), "plan.json")))
    old = [int(x) for x in _parse_idx(a.launches)]
    groups = {}
    for i in old:
        L = P["launches"][i]
        assert not L.get("superseded"), i
        L["superseded"] = True
        groups.setdefault(json.dumps(L["group"]) + "|" + group_key(L["jobs"][0]["config"], L["jobs"][0]["scene"]),
                          []).extend(L["jobs"])
    new = []
    for k, js in groups.items():
        sz = -(-len(js) // -(-len(js) // a.jobs_per_launch))
        for i in range(0, len(js), sz):
            part = js[i:i + sz]
            P["launches"].append(dict(group=json.loads(k.split("|")[0]), n=min(P["n"], len(part)), jobs=part,
                                      split_of=old))
            new.append(len(P["launches"]) - 1)
    json.dump(P, open(os.path.join(bdir(a.batch), "plan.json"), "w"), indent=1)
    print(f"{sum(map(len, groups.values()))} jobs of launches {old} -> new launches {new} "
          f"(sizes {[len(P['launches'][i]['jobs']) for i in new]})")
    submit(a, new)


def _parse_idx(spec):
    out = []
    for part in str(spec).split(","):
        if "-" in part:
            x, y = map(int, part.split("-"))
            out += list(range(x, y + 1))
        elif part:
            out.append(int(part))
    return out


def cmd_resubmit(a):
    P = json.load(open(os.path.join(bdir(a.batch), "plan.json")))
    done = _done_runs(a)
    only = set(_parse_idx(a.launches)) if a.launches else None
    missing = list({(j["config"], j["seed"]): j for i, L in enumerate(P["launches"])
                    if not L.get("superseded") and (only is None or i in only) for j in L["jobs"]
                    if (j["config"], f"s{j['seed']}") not in done and not void_reason(P, j["config"])}.values())
    jpl = a.resub_jobs or P["jobs_per_launch"]
    if not missing:
        print("nothing missing")
        return
    groups = {}
    for j in missing:
        groups.setdefault(group_key(j["config"], j["scene"]), []).append(j)
    new = []
    for k, js in groups.items():
        for i in range(0, len(js), jpl):
            part = js[i:i + jpl]
            P["launches"].append(dict(group=json.loads(k)["n_bodies"], n=min(P["n"], len(part)), jobs=part,
                                      resubmit_of=True))
            new.append(len(P["launches"]) - 1)
    json.dump(P, open(os.path.join(bdir(a.batch), "plan.json"), "w"), indent=1)
    print(f"{len(missing)} missing runs -> new launches {new}")
    submit(a, new)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "submit", "status", "collect", "resubmit", "split", "incidents", "void"])
    ap.add_argument("batch")
    ap.add_argument("--manifest")
    ap.add_argument("--executor", default="")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--jobs-per-launch", type=int, default=320)
    ap.add_argument("--concurrent", type=int, default=2, help="array tasks at once (vec_ limit 2; coarse pass: 7)")
    ap.add_argument("--cpus", type=int, default=16, help="CPUs per task (vec_ limit 16; coarse pass: 32)")
    ap.add_argument("--mem-per-cpu", default="3G")
    ap.add_argument("--time", default="03:00:00")
    ap.add_argument("--launches", default="")
    ap.add_argument("--partition", default="", help="Slurm partition; NOTE Euler's submit filter re-routes by --time and GPU model "
                    "(gpu.* = 2080 Ti / TITAN RTX / Quadro RTX 6000, gpuhe.* = + RTX 3090 / 4090, gpupr.* = A100; .4h / .24h by --time)")
    ap.add_argument("--gpu-type", default="", help="Slurm GPU model, e.g. nvidia_geforce_rtx_4090, nvidia_a100_80gb_pcie (selects the partition family)")
    ap.add_argument("--diag-sample", default="", help="plan: planner-call logging for one run per config (lowest "
                    "scene); collect copies them to ~/ci_mpc_runs/pds2_calls/<name>/<config>/")
    ap.add_argument("--resub-jobs", type=int, default=0, help="resubmit: jobs per new launch (default: the plan's); "
                    "--launches restricts resubmit to those launches' missing runs")
    ap.add_argument("--match", help="void: regex on config names")
    ap.add_argument("--reason", help="void: why")
    ap.add_argument("--procs", type=int, default=1, help="sg_vec processes per task (GPU shared; jobs split i::P, "
                    "workers (cpus-4)/P): a plan call blocks only its own process")
    ap.add_argument("--extra", default="", help="extra sg_vec arguments for every launch (configs as the owner defines them: none by default)")
    a = ap.parse_args()
    dict(plan=cmd_plan, submit=cmd_submit, status=cmd_status, collect=cmd_collect, resubmit=cmd_resubmit, split=cmd_split,
         incidents=cmd_incidents, void=cmd_void)[a.cmd](a)


if __name__ == "__main__":
    main()
