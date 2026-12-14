"""H1 simulation overview (coarse pass + test stage) from the run outputs, process logs and Slurm accounting.

    python3 scripts/h1/sim_overview.py [--h1 ~/ci_mpc_runs/vec_env/h1] [--fetch-sacct] [--procs 6]

Inputs per batch (<h1>/<batch>/): runs/<config>/s<seed>/ (run_config.json: t_end = simulated time, n_plans, host;
attempts.csv: one row per goal, `run` = launch.part that produced it; cycles.csv: one row per replan with
solve_wall_ms), logs/ and logs_local/ (L<launch>[p<part>].log[.crash<try>] = one vec process: progress lines
"[sg] sim S s, wall W s", "slot .. (seed X, order 0) done at sim S", "[sg] done: S sim s x N envs in W s wall";
L<launch>.node = host, GPU, start / end), launches/L<launch>.json (runs of a launch; part p gets jobs[p::parts]),
runs/VOID.md (void rules), sacct.txt (Slurm accounting of the batch's array jobs, cached; --fetch-sacct refreshes it
over ssh), and ../backup/round_*.txt (backup verification rounds).

Definitions (also printed in SIM_OVERVIEW.md):
- Coarse runs are "used" if no VOID.md rule matches and the scene is one of the object's tuning scenes
  (select_h1.void_rules / tuning_seeds, exactly as the selection); test-stage runs are the manifest.
- Simulated time per run = t_end. Every vec slot held exactly one run (queue length 1), so a run starts at process sim
  time 0 and its wall time is the process wall time at sim time t_end (linear interpolation of the progress lines):
  the run's latency inside a process that steps all its envs in lockstep on one GPU. Kit start-up (before sim 0) is
  not included; it is in the job wall time.
- Process start kinds (as euler_h1.py incidents): ok = has [sg] lines; crash = no [sg] line, [Fatal] in the log;
  hang = neither (watchdog / time limit).
- Compute: Euler = Slurm allocations with elapsed > 0 (all states): wall hours, GPU-hours (elapsed x GPUs) and
  CPU-core-hours (elapsed x allocated CPUs). Workstation = local launches (.node start / end), 1 GPU, 24 CPU cores
  (the runner's cap; the machine is shared).
"""
import argparse
import csv
import datetime as dt
import glob
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from zoneinfo import ZoneInfo

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import select_h1 as SEL  # noqa: E402

RES = os.path.join(REPO, "docs", "results", "h1_test")
TZ = ZoneInfo("Europe/Zurich")
BATCHES = [("coarse", "h1c1"), ("coarse", "h1c2"), ("coarse", "h1c2w"), ("coarse", "h1c2n"), ("coarse", "h1c2t"),
           ("test", "h1t")]
DESC = {"h1c1": "pin (cube and T runs of this batch are void)", "h1c2": "cube, 6 masses; T kept layouts",
        "h1c2w": "wrench", "h1c2n": "nut", "h1c2t": "T replacement layouts 320-334", "h1t": "test stage, all units"}
UNITS = ["pin", "nut", "T", "wrench", "cube 5 g", "cube 22.6 g", "cube 50 g", "cube 200 g", "cube 500 g", "cube 1000 g"]
OBJ = {"pin": "pin", "nut_m8": "nut", "pa_T": "T", "ycb_wrench": "wrench", "cube_wood": "cube"}
SHORT = {"NVIDIA GeForce RTX 4090": "RTX 4090", "NVIDIA GeForce RTX 2080 Ti": "RTX 2080 Ti",
         "NVIDIA TITAN RTX": "TITAN RTX", "NVIDIA GeForce RTX 3090": "RTX 3090", "Quadro RTX 6000": "Quadro RTX 6000",
         "nvidia_geforce_rtx_4090": "RTX 4090", "nvidia_geforce_rtx_2080_ti": "RTX 2080 Ti",
         "nvidia_titan_rtx": "TITAN RTX", "nvidia_geforce_rtx_3090": "RTX 3090", "quadro_rtx_6000": "Quadro RTX 6000"}
WS = "workstation (RTX 4090)"
WS_CPUS = 24
LOGRE = re.compile(r"L(\d{3})(?:p(\d+))?\.(first\.)?log(?:\.crash(\d+))?$")


def unit_label(cfg):
    u = SEL.unit_of(cfg)
    if u is None:
        return None, None
    o, m, v = u
    if o == "cube_wood":
        return f"cube {m or 50:g} g", v
    return OBJ[o], v


def pct(x, q):
    return float(np.percentile(x, q)) if len(x) else float("nan")


# ------------------------------------------------------------------ logs
def parse_proc_log(f):
    txt = open(f, errors="ignore").read()
    sg = re.search(r"^\[sg\]", txt, re.M) is not None
    kind = "ok" if sg else ("crash" if "[Fatal]" in txt else "hang")
    pts = [(0.0, 0.0)] + [(float(a), float(b)) for a, b in re.findall(r"^\[sg\] sim ([\d.]+) s, wall ([\d.]+) s", txt, re.M)]
    m = re.search(r"^\[sg\] done: ([\d.]+) sim s x (\d+) envs in ([\d.]+) s wall \(([\d.]+)x aggregate\)", txt, re.M)
    done = dict(sim=float(m.group(1)), envs=int(m.group(2)), wall=float(m.group(3)), agg=float(m.group(4))) if m else None
    if done:
        pts.append((done["sim"], done["wall"]))
    seeds = defaultdict(list)
    for s, t in re.findall(r"^\[sg\] slot \d+ job \d+ \(seed (\d+), order \d+\) done at sim ([\d.]+) s", txt, re.M):
        seeds[int(s)].append(float(t))
    ts = re.search(r"^(20\d\d-\d\d-\d\dT\d\d:\d\d:\d\d)Z", txt, re.M)
    t0 = dt.datetime.fromisoformat(ts.group(1)).replace(tzinfo=dt.timezone.utc).astimezone(TZ) if ts else None
    pts = sorted(set(pts))
    return dict(kind=kind, pts=pts, done=done, seeds=dict(seeds), t0=t0,
                mtime=dt.datetime.fromtimestamp(os.path.getmtime(f), TZ))


def parse_node(f):
    txt = open(f, errors="ignore").read()
    m = re.search(r"launch L(\d+) .*?host (\S+) start (\d\d:\d\d:\d\d)", txt)
    e = re.search(r"^end (\d\d:\d\d:\d\d) rc (\d+)", txt, re.M)
    g = re.search(r"^(NVIDIA .*|Quadro .*)$", txt, re.M)
    return dict(launch=int(m.group(1)), host=m.group(2), start=m.group(3), end=e.group(1) if e else None,
                rc=int(e.group(2)) if e else None, gpu=SHORT.get(g.group(1).strip(), g.group(1).strip()) if g else None,
                local="executor local" in txt)


def batch_logs(B):
    procs, nodes = {}, {}
    for where in ("logs", "logs_local"):
        d = os.path.join(B, where)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            m = LOGRE.match(f)
            if m:
                L, p, first, tr = int(m.group(1)), int(m.group(2) or 0), bool(m.group(3)), m.group(4)
                key = (where, L, p, "first" if first else (int(tr) if tr else 99))
                procs[key] = dict(parse_proc_log(os.path.join(d, f)), file=f, where=where, launch=L, part=p,
                                  tr=key[3], named_part=m.group(2) is not None)
            elif f.endswith(".node"):
                n = parse_node(os.path.join(d, f))
                n["local"] = n["local"] or where == "logs_local"
                nodes[(where, n["launch"])] = n
    return procs, nodes


def read_sacct(B, batch, fetch):
    f = os.path.join(B, "sacct.txt")
    if fetch or not os.path.exists(f):
        ids = ",".join(re.findall(r"batch job (\d+)", open(os.path.join(B, "submissions.log")).read()))
        out = subprocess.run(["ssh", "euler", f"sacct -j {ids} -X -n -P --starttime 2026-12-01 -o JobID,JobName,"
                              "Partition,State,Start,End,ElapsedRaw,AllocCPUS,AllocTRES,NodeList,ExitCode"],
                             capture_output=True, text=True).stdout
        open(f, "w").write("".join(x + "\n" for x in out.splitlines() if "|" in x))
    rows = []
    for line in open(f):
        x = line.rstrip("\n").split("|")
        if len(x) < 11:
            continue
        jid, _, part, state, start, end, el, cpus, tres, node, _ = x
        m = re.match(r"(\d+)_(\d+)$", jid)
        g = re.search(r"gres/gpu:([a-z0-9_]+)=(\d+)", tres)
        rows.append(dict(batch=batch, job=jid, launch=int(m.group(2)) if m else None, partition=part,
                         state=state.split()[0], elapsed=int(el or 0), cpus=int(cpus or 0),
                         gpus=int(g.group(2)) if g else (1 if "gres/gpu=" in tres else 0),
                         gpu=SHORT.get(g.group(1), g.group(1)) if g else None, node=node,
                         start=dt.datetime.fromisoformat(start).replace(tzinfo=TZ) if start[:2] == "20" else None,
                         end=dt.datetime.fromisoformat(end).replace(tzinfo=TZ) if end[:2] == "20" else None))
    return rows


# ------------------------------------------------------------------ runs
def one_run(d):
    rc = json.load(open(os.path.join(d, "run_config.json")))
    A = list(csv.DictReader(open(os.path.join(d, "attempts.csv"))))
    sw, mode = np.zeros(0, np.float32), np.zeros(0, bool)
    cf = os.path.join(d, "cycles.csv")
    if os.path.exists(cf):
        C = list(csv.DictReader(open(cf)))
        ok = [r for r in C if r.get("solve_wall_ms") not in (None, "")]
        sw = np.array([float(r["solve_wall_ms"]) for r in ok], np.float32)
        mode = np.array([r.get("plan_mode") == "c3" for r in ok], bool)
        keep = np.isfinite(sw)          # coarse cycles.csv: one placeholder row per run without a solve (nan)
        sw, mode = sw[keep], mode[keep]
    return dict(dir=d, cfg=d.split(os.sep)[-2], seed=int(d.split(os.sep)[-1][1:]), t_end=float(rc.get("t_end") or 0),
                n_plans=int(rc.get("n_plans") or 0), host=rc.get("host"), run=A[0]["run"] if A else None,
                attempts=len(A), att_t=[float(r["clock_end"]) for r in A],
                succ=sum(r["success"] == "True" for r in A), solve=sw, c3=mode)


def proc_for_run(r, procs_by_launch):
    """the process log that produced the run: launch from attempts.csv `run`, matched by seed and done-at-sim."""
    cands = []
    if r["run"]:
        m = re.match(r"L(\d+)(?:\.p(\d+))?", r["run"])
        cands = procs_by_launch.get(int(m.group(1)), [])
    else:
        cands = [p for ps in procs_by_launch.values() for p in ps]
    best = None
    for p in cands:
        for t in p["seeds"].get(r["seed"], []):
            if abs(t - r["t_end"]) < 0.06 and (best is None or p["launch"] > best["launch"]):
                best = p
    return best


def wall_at(p, t):
    s, w = zip(*p["pts"])
    return float(np.interp(t, s, w))


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h1", default=os.path.expanduser("~/ci_mpc_runs/vec_env/h1"))
    ap.add_argument("--out", default=RES)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--fetch-sacct", action="store_true")
    a = ap.parse_args()

    runs, procs, nodes, sacct, launches_json = [], {}, {}, [], {}
    for stage, b in BATCHES:
        B = os.path.join(a.h1, b)
        P, N = batch_logs(B)
        procs[b], nodes[b] = P, N
        sacct += read_sacct(B, b, a.fetch_sacct)
        for f in glob.glob(os.path.join(B, "launches", "L*.json")):
            launches_json[(b, int(os.path.basename(f)[1:4]))] = json.load(open(f))
        dirs = sorted(glob.glob(os.path.join(B, "runs", "*", "s*")))
        with Pool(a.procs) as pool:
            R = pool.map(one_run, dirs, chunksize=16)
        rules = SEL.void_rules(B)
        void_txt = {}
        vf = os.path.join(B, "runs", "VOID.md")
        if os.path.exists(vf):
            for m in re.finditer(r"^- `([^`]+)`: (.+)$", open(vf).read(), re.M):
                void_txt[m.group(1)] = m.group(2)
        for r in R:
            r["batch"], r["stage"] = b, stage
            r["unit"], r["arm"] = unit_label(r["cfg"])
            u = SEL.unit_of(r["cfg"])
            hit = [x.pattern for x in rules if x.search(r["cfg"])]
            if stage == "test":
                r["status"], r["reason"] = "used", ""
            elif hit:
                r["status"], r["reason"] = "void", f"VOID.md `{hit[0]}`: {void_txt.get(hit[0], '')}"
            elif r["seed"] not in SEL.tuning_seeds(u[0]):
                r["status"] = "excluded"
                r["reason"] = ("T tuning layout voided (12-12): its bodies overlapped at spawn under the 12-11 T colliders; "
                               "rule: keep a layout iff all 39 runs start from the same scene (<= 0.3 mm), no body is "
                               "displaced > 50 mm and every run has goals; kept 0, 8, 9, 10, 16, the 15 others replaced by "
                               "layouts 320-334 (h1c2t)") if u[0] == "pa_T" else "scene not in the tuning set"
            else:
                r["status"], r["reason"] = "used", ""
        runs += R
        print(f"{b}: {len(R)} runs, {len(P)} process logs, {len(N)} node files", flush=True)

    # run -> producing process, platform, wall
    by_launch = {b: defaultdict(list) for _, b in BATCHES}
    for b in procs:
        for p in procs[b].values():
            if p["kind"] == "ok":
                by_launch[b][p["launch"]].append(p)
    unmatched = Counter()
    for r in runs:
        p = proc_for_run(r, by_launch[r["batch"]])
        r["proc"] = p
        if p is None:
            unmatched[(r["batch"], r["attempts"] > 0)] += 1
            r["wall"], r["platform"], r["launch"] = None, None, None
            continue
        r["launch"] = p["launch"]
        n = nodes[r["batch"]].get((p["where"], p["launch"]))
        r["platform"] = WS if p["where"] == "logs_local" else (n["gpu"] if n else None)
        r["wall"] = wall_at(p, r["t_end"])
    if not all(x.get("platform") for x in runs if x["proc"]):
        sa = {(x["batch"], x["launch"]): x["gpu"] for x in sacct if x["launch"] is not None and x["gpu"]}
        for r in runs:
            if r["proc"] and not r["platform"]:
                r["platform"] = sa.get((r["batch"], r["launch"]))
    print("runs without a matched process log (batch, has goals):", dict(unmatched))

    # ---------------------------------------------------------------- compute + timeline
    jobs = []
    host_gpu = {}                     # node -> GPU model from the launch records (TITAN RTX nodes: untyped gres)
    for b in nodes:
        for n in nodes[b].values():
            if n["gpu"] and not n["local"]:
                host_gpu[n["host"]] = n["gpu"]
    for x in sacct:
        if not x["gpu"]:
            x["gpu"] = host_gpu.get(x["node"])
    for x in sacct:
        if x["elapsed"] > 0 and x["start"]:
            jobs.append(dict(stage=next(s for s, b in BATCHES if b == x["batch"]),
                             batch=x["batch"], platform=x["gpu"] or "?", start=x["start"],
                             end=x["end"] or x["start"] + dt.timedelta(seconds=x["elapsed"]), hours=x["elapsed"] / 3600,
                             gpus=x["gpus"], cpus=x["cpus"], state=x["state"], launch=x["launch"], where="euler"))
    for b in nodes:
        for (where, L), n in nodes[b].items():
            if where != "logs_local" or not n["end"]:
                continue
            ps = [p for p in procs[b].values() if p["where"] == "logs_local" and p["launch"] == L and p["t0"]]
            if not ps:
                continue
            t0 = min(p["t0"] for p in ps)
            st = t0.replace(hour=int(n["start"][:2]), minute=int(n["start"][3:5]), second=int(n["start"][6:]))
            if st > t0 + dt.timedelta(minutes=5):
                st -= dt.timedelta(days=1)
            en = st.replace(hour=int(n["end"][:2]), minute=int(n["end"][3:5]), second=int(n["end"][6:]))
            if en < st:
                en += dt.timedelta(days=1)
            jobs.append(dict(stage=next(s for s, bb in BATCHES if bb == b), batch=b, platform=WS, start=st, end=en,
                             hours=(en - st).total_seconds() / 3600, gpus=1, cpus=WS_CPUS, state=f"rc {n['rc']}",
                             launch=L, where="local"))

    def peak(J):
        ev = sorted([(j["start"], 1) for j in J] + [(j["end"], -1) for j in J], key=lambda e: (e[0], e[1]))
        c = m = 0
        when = None
        for t, d in ev:
            c += d
            if c > m:
                m, when = c, t
        return m, when

    # ---------------------------------------------------------------- write
    L = []
    w = L.append
    stage_runs = {s: [r for r in runs if r["stage"] == s] for s in ("coarse", "test")}
    used = [r for r in runs if r["status"] == "used"]
    w("# H1 simulation overview (coarse pass and test stage)")
    w("")
    w(f"Generated by `scripts/h1/sim_overview.py` on {dt.datetime.now(TZ):%Y-%m-%d %H:%M} from the run outputs, process "
      "logs, Slurm accounting (sacct) and backup rounds under `~/ci_mpc_runs/vec_env/h1/`. Definitions are in the "
      "script's docstring and repeated where they matter.")
    w("")
    w("**Not comparable across stages:** the coarse pass ran with stop-and-go coupling (240 Hz physics, the sim paused "
      "while the planner solved), the test stage with 100 Hz plain lockstep. Simulated time per goal is comparable "
      "(same 90 s attempt limit); wall time, throughput and compute are not like for like (different coupling, "
      "physics rate, code and job sizes).")
    w("")
    tot = lambda R, k: sum(r[k] for r in R)  # noqa: E731
    w("## Totals")
    w("")
    w("| | run dirs | used runs | attempts (goals) in used runs | simulated time, used runs (h) | void / excluded runs |")
    w("|---|---|---|---|---|---|")
    for s in ("coarse", "test"):
        R = stage_runs[s]
        U = [r for r in R if r["status"] == "used"]
        w(f"| {s} | {len(R)} | {len(U)} | {tot(U, 'attempts')} | {tot(U, 't_end') / 3600:.1f} | "
          f"{sum(r['status'] != 'used' for r in R)} |")
    w(f"| **total** | {len(runs)} | {len(used)} | {tot(used, 'attempts')} | {tot(used, 't_end') / 3600:.1f} | "
      f"{sum(r['status'] != 'used' for r in runs)} |")
    w("")
    w("Void / excluded runs were simulated (they count in time and compute below) but are not results.")
    w("")

    # 1. counts
    w("## 1. Counts")
    w("")
    w("### Per batch")
    w("")
    w("| stage | batch | content | run dirs | used | void | excluded | attempts (used) | scenes (used) |")
    w("|---|---|---|---|---|---|---|---|---|")
    for s, b in BATCHES:
        R = [r for r in runs if r["batch"] == b]
        U = [r for r in R if r["status"] == "used"]
        sc = len({(r["unit"], r["seed"]) for r in U})
        w(f"| {s} | {b} | {DESC[b]} | {len(R)} | {len(U)} | {sum(r['status'] == 'void' for r in R)} | "
          f"{sum(r['status'] == 'excluded' for r in R)} | {tot(U, 'attempts')} | {sc} |")
    w("")
    w("### Used runs per unit x arm")
    w("")
    w("Runs, attempts (one per goal) and simulated scenes (distinct layouts / pin scenes). Coarse: every variant of the "
      "grid with its replicates (r0-r2 for objects; pin one replicate); 0-attempt runs are scenes with nothing to push.")
    w("")
    for s in ("coarse", "test"):
        U = [r for r in stage_runs[s] if r["status"] == "used"]
        arms = sorted({r["arm"] for r in U}, key=lambda v: (v[0] != "p", v[0] != "s", v))
        w(f"**{s}** (cells: runs / attempts / scenes)")
        w("")
        w("| unit | " + " | ".join(arms) + " | total runs | total attempts |")
        w("|---|" + "---|" * (len(arms) + 2))
        for u in UNITS:
            cells = []
            for v in arms:
                C = [r for r in U if r["unit"] == u and r["arm"] == v]
                cells.append(f"{len(C)} / {tot(C, 'attempts')} / {len({r['seed'] for r in C})}" if C else "")
            UU = [r for r in U if r["unit"] == u]
            w(f"| {u} | " + " | ".join(cells) + f" | {len(UU)} | {tot(UU, 'attempts')} |")
        w("")
    w("### Void and excluded runs (coarse pass)")
    w("")
    w("| batch | unit | runs | attempts | reason |")
    w("|---|---|---|---|---|")
    grp = defaultdict(list)
    for r in runs:
        if r["status"] != "used":
            grp[(r["batch"], r["unit"], r["reason"])].append(r)
    for (b, u, why), R in sorted(grp.items()):
        w(f"| {b} | {u} | {len(R)} | {tot(R, 'attempts')} | {why} |")
    w("")
    w("Invalid runs: 0 in every batch (read-only validation of the coarse pass, `docs/results/h1_coarse/"
      "validate_final.txt`; test stage: 3840 / 3840 with an outcome, SUMMARY.md).")
    w("")

    # incidents
    w("### Process starts, crashes, hangs and how they were resolved")
    w("")
    w("A launch = one Slurm array task (or one workstation launch) running 1-3 vec processes on one GPU. Kinds as "
      "`euler_h1.py incidents`: crash = Kit start-up crash ([Fatal], no [sg] line), hang = no progress at all "
      "(watchdog / time limit). Retried = another try of the same process followed in the same job.")
    w("")
    w("| batch | process starts | ok | crash | hang | retried in the job | failed, not retried |")
    w("|---|---|---|---|---|---|---|")
    fail_parts = {}
    for s, b in BATCHES:
        st = defaultdict(list)
        for k, p in procs[b].items():
            st[(k[0], p["launch"], p["part"])].append((0 if k[3] == "first" else k[3], p["kind"]))
        ok = cr = hg = rt = nr = 0
        for key, tries in st.items():
            tries.sort()
            for i, (_, kind) in enumerate(tries):
                ok += kind == "ok"
                cr += kind == "crash"
                hg += kind == "hang"
                if kind != "ok":
                    if i + 1 < len(tries):
                        rt += 1
                    else:
                        nr += 1
                        fail_parts[(b,) + key] = kind
        w(f"| {b} | {sum(len(x) for x in st.values())} | {ok} | {cr} | {hg} | {rt} | {nr} |")
    w("")
    w("Slurm states of the array tasks (allocations with elapsed > 0, plus tasks cancelled before they started; a "
      "pending task is cancelled when the workstation runner takes its launch or when a launch is re-planned):")
    w("")
    w("| batch | COMPLETED | FAILED | TIMEOUT | CANCELLED (ran) | CANCELLED (never started) |")
    w("|---|---|---|---|---|---|")
    for s, b in BATCHES:
        X = [x for x in sacct if x["batch"] == b]
        c = Counter((x["state"], x["elapsed"] > 0) for x in X)
        w(f"| {b} | {c[('COMPLETED', True)]} | {c[('FAILED', True)] + c[('FAILED', False)]} | "
          f"{c[('TIMEOUT', True)]} | {c[('CANCELLED', True)]} | {c[('CANCELLED', False)]} |")
    w("")
    # resolution of failed launches / processes: where did their runs finish?
    final_by_run = {(r["batch"], r["cfg"], r["seed"]): r for r in runs}
    w("Resolution: for every launch that ended badly (Slurm FAILED / TIMEOUT, cancelled after running >= 6 min, or a "
      "process that failed at Kit start without a retry), where its planned runs finally completed (from the launch "
      "that produced each run's result). Runs of a timed-out or cancelled launch that finished before the end count as "
      "finished in this launch.")
    w("")
    w("| batch | launch | what happened | GPU | planned runs | finished in this launch | finished elsewhere | never run |")
    w("|---|---|---|---|---|---|---|---|")
    events = defaultdict(list)          # (batch, launch) -> [(order, text, gpu)]
    for x in sacct:
        if x["launch"] is None or x["elapsed"] <= 0:
            continue
        if x["state"] in ("FAILED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY") or (x["state"] == "CANCELLED" and x["elapsed"] >= 360):
            events[(x["batch"], x["launch"])].append((x["start"], f"Slurm {x['state']} after {x['elapsed'] / 3600:.1f} h ({x['node']})", x["gpu"]))
    short_cancel = Counter((x["batch"], x["launch"]) for x in sacct
                           if x["launch"] is not None and x["state"] == "CANCELLED" and 0 < x["elapsed"] < 360)
    for (b, where, Ln, part), kind in fail_parts.items():
        n = nodes[b].get((where, Ln))
        events[(b, Ln)].append((None, f"p{part} {kind} at Kit start", WS if where == "logs_local" else (n["gpu"] if n else None)))
    for (b, Ln), ev in sorted(events.items()):
        gpu = next((g for _, _, g in ev if g), "?")
        what = "; ".join(t for _, t, _ in ev)
        if short_cancel[(b, Ln)]:
            what += f"; {short_cancel[(b, Ln)]} other allocation(s) cancelled within 6 min"
        J = launches_json.get((b, Ln), [])
        here = elsewhere = never = 0
        where_to = Counter()
        why_never = Counter()
        for j in J:
            r = final_by_run.get((b, j["config"], j["seed"]))
            if r is None:
                never += 1
                rules = SEL.void_rules(os.path.join(a.h1, b))
                why_never["void unit, rerun in a later batch" if any(x.search(j["config"]) for x in rules) else "MISSING"] += 1
            elif r["launch"] == Ln:
                here += 1
            else:
                elsewhere += 1
                where_to[f"L{r['launch']:03d}" if r["launch"] is not None else "?"] += 1
        dest = ", ".join(f"{k} {v}" for k, v in sorted(where_to.items()))
        nv = f"{never} ({', '.join(why_never)})" if never else "0"
        w(f"| {b} | L{Ln:03d} | {what} | {gpu} | {len(J)} | {here} | {elsewhere}{' (' + dest + ')' if dest else ''} | {nv} |")
    w("")
    w("Notes on these incidents (from docs/VEC_ENV.md on vec-env and docs/PROGRESS.md):")
    w("")
    w("- h1c1 L000-L004, L006 (wave 1): one process with 136-195 envs per launch; all ran into the 4 h limit as "
      "predicted (about 0.013 sim s per wall s per env). Their unfinished runs were resubmitted in small launches "
      "(L121-L130, 3 processes of about 8 envs); later launches were split to <= 96 runs in 3 processes.")
    w("- Kit start-up crashes (rc 139 in the crash reporter / telemetry plugin, transient): from L049 on, the job "
      "script retries a process up to twice (`.crash<t>` logs). Launches submitted before that fix (L049, L050, "
      "L052, L125) lost the crashed process's runs to a resubmission.")
    w("- h1c1 'never run': cube and T runs of h1c1 were voided on 12-11 (VOID.md) while their launches were still "
      "queued or running; they were not rerun in h1c1 (relaunches such as L197 never ran) but in h1c2 / h1c2t after "
      "the fixes.")
    w("- h1t L005 / L008: node eu-lo-g3-027 reported the GPU 'busy or unavailable' at Kit start; the processes exited "
      "with rc 0 without simulating (classified as hang here). The node was excluded and the 18 runs resubmitted "
      "(L177 / L178); the test-stage monitor then flagged any ended launch with missing runs.")
    w("- h1t L132: Kit crashes and hangs on eu-g3-077; 11 runs resubmitted as L180 (one process, RTX 4090). "
      "L142: slow node, 4 h limit with 43 / 44 done; 1 run -> L179. L152: one process ran at 0.054 sim s per wall s; "
      "cancelled after 2.7 h with 30 / 36 done; 6 runs -> L181.")
    w("")
    missing = [r for r in used if r["attempts"] > 0 and r["proc"] is None]
    w(f"Every used run with goals is matched to the process log that produced it except {len(missing)}; all used runs "
      "have a result (validation above), so every failed launch's runs were completed by a retry, a resubmitted launch "
      "or the workstation.")
    w("")

    # 2. time per run
    w("## 2. Time per run")
    w("")
    w("Simulated time per run = t_end (includes approach, resets and every attempt). Wall time per run = the run's "
      "latency inside its vec process (process wall time at sim time t_end; all envs of a process step together on one "
      "GPU, so this is not a per-run cost; cost is in section 4). Runs with goals only.")
    w("")

    def tstats(x):
        x = np.asarray(x, float)
        return f"{np.mean(x):.0f} / {np.median(x):.0f} / {pct(x, 95):.0f}" if len(x) else "-"

    for key, title in (("unit", "Per unit"), ("arm", "Per arm")):
        w(f"### {title} (mean / median / p95, s)")
        w("")
        w(f"| {key} | coarse runs | coarse sim | coarse wall | test runs | test sim | test wall |")
        w("|---|---|---|---|---|---|---|")
        vals = UNITS if key == "unit" else sorted({r["arm"] for r in used}, key=lambda v: (v[0] != "p", v[0] != "s", v))
        for v in vals:
            row = [v]
            for s in ("coarse", "test"):
                R = [r for r in used if r["stage"] == s and r[key] == v and r["attempts"] > 0 and r["wall"] is not None]
                row += [str(len(R)), tstats([r["t_end"] for r in R]), tstats([r["wall"] for r in R])] if R else ["", "", ""]
            w("| " + " | ".join(row) + " |")
        w("")
    w("### Time per goal, all attempts (s)")
    w("")
    w("Attempt duration (clock_end) over every attempt, successful or not (failures run to the 90 s limit); and "
      "simulated time per goal = total simulated time of the runs / attempts (adds approach and reset time). Test stage, "
      "per unit x arm:")
    w("")
    T = [r for r in used if r["stage"] == "test"]
    arms_t = ["pH", "s013", "s0043", "s04", "e0043"]
    w("| unit | " + " | ".join(f"{v} attempt mean / median" for v in arms_t) + " | sim s per goal (all arms) |")
    w("|---|" + "---|" * (len(arms_t) + 1))
    for u in UNITS:
        cells = []
        for v in arms_t:
            x = [t for r in T if r["unit"] == u and r["arm"] == v for t in r["att_t"]]
            cells.append(f"{np.mean(x):.1f} / {np.median(x):.1f}" if x else "")
        RR = [r for r in T if r["unit"] == u and r["attempts"] > 0]
        w(f"| {u} | " + " | ".join(cells) + f" | {tot(RR, 't_end') / max(tot(RR, 'attempts'), 1):.1f} |")
    w("")
    C = [r for r in used if r["stage"] == "coarse"]
    w("Coarse pass, per unit (all variants pooled): attempt duration mean / median, sim s per goal:")
    w("")
    w("| unit | attempts | attempt mean / median | sim s per goal |")
    w("|---|---|---|---|")
    for u in UNITS:
        x = [t for r in C if r["unit"] == u for t in r["att_t"]]
        RR = [r for r in C if r["unit"] == u and r["attempts"] > 0]
        w(f"| {u} | {len(x)} | {np.mean(x):.1f} / {np.median(x):.1f} | {tot(RR, 't_end') / max(tot(RR, 'attempts'), 1):.1f} |")
    w("")

    # 3. throughput
    w("## 3. Throughput per platform")
    w("")
    w("Per run: simulated s per wall s of the run inside its process (one env). Per process: the aggregate over its "
      "envs (sum of env sim time / process wall). Per launch: simulated time of its runs / job wall time (includes Kit "
      "start-up and the 1-3 processes sharing the GPU). Replans per wall s: replans of the process's runs / process wall.")
    w("")
    w("| stage | platform | runs | per-run sim/wall median [p5, p95] | processes | per-process aggregate median | "
      "per-launch sim s / job wall s | replans per wall s per process, median |")
    w("|---|---|---|---|---|---|---|---|")
    for s in ("coarse", "test"):
        R = [r for r in stage_runs[s] if r["proc"] is not None and r["attempts"] > 0 and r["wall"]]
        for pl in sorted({r["platform"] for r in R if r["platform"]}):
            RR = [r for r in R if r["platform"] == pl]
            rate = np.array([r["t_end"] / r["wall"] for r in RR if r["wall"] > 0])
            P = {id(r["proc"]): r["proc"] for r in RR}.values()
            agg = [p["done"]["agg"] for p in P if p["done"]]
            plans = defaultdict(int)
            for r in RR:
                plans[id(r["proc"])] += len(r["solve"])
            rps = [plans[id(p)] / p["done"]["wall"] for p in P if p["done"] and p["done"]["wall"] > 0]
            JJ = [j for j in jobs if j["stage"] == s and j["platform"] == pl]
            simsum = sum(r["t_end"] for r in stage_runs[s] if r["platform"] == pl)
            jw = sum(j["hours"] for j in JJ) * 3600
            w(f"| {s} | {pl} | {len(RR)} | {np.median(rate):.3f} [{pct(rate, 5):.3f}, {pct(rate, 95):.3f}] | {len(P)} | "
              f"{np.median(agg):.2f}x | {(f'{simsum / jw:.2f}') if jw else '-'} | {np.median(rps):.1f} |")
    w("")
    for s in ("coarse", "test"):
        R = [r for r in stage_runs[s] if r["proc"] is not None]
        P = {id(r["proc"]): r["proc"] for r in R}.values()
        ws = sum(p["done"]["wall"] for p in P if p["done"])
        ss = sum(r["t_end"] for r in R)
        jw = sum(j["hours"] for j in jobs if j["stage"] == s) * 3600
        w(f"- {s}: {ss / 3600:.0f} simulated hours in {ws / 3600:.0f} process wall hours ({ss / ws:.2f} sim s per process "
          f"wall s) and {jw / 3600:.0f} job wall hours ({ss / jw:.2f} sim s per job wall s, all jobs incl. failed and void "
          f"work); replans {sum(len(r['solve']) for r in stage_runs[s])}.")
    w("")

    # 4. compute
    w("## 4. Compute used")
    w("")
    w("Euler: every allocation with elapsed > 0, whatever its state (failed and void work included). Workstation: "
      f"local launches, 1 GPU and {WS_CPUS} CPU cores each (the runner's cap on the shared machine).")
    w("")
    w("| stage | platform | jobs | wall hours | GPU-hours | CPU-core-hours |")
    w("|---|---|---|---|---|---|")
    comp = defaultdict(lambda: [0, 0.0, 0.0, 0.0])
    for j in jobs:
        c = comp[(j["stage"], j["platform"])]
        c[0] += 1
        c[1] += j["hours"]
        c[2] += j["hours"] * j["gpus"]
        c[3] += j["hours"] * j["cpus"]
    for s in ("coarse", "test"):
        S = [0, 0.0, 0.0, 0.0]
        for (ss, pl), c in sorted(comp.items()):
            if ss != s:
                continue
            w(f"| {s} | {pl} | {c[0]} | {c[1]:.1f} | {c[2]:.1f} | {c[3]:.0f} |")
            S = [x + y for x, y in zip(S, c)]
        w(f"| **{s} total** | | {S[0]} | {S[1]:.1f} | {S[2]:.1f} | {S[3]:.0f} |")
    A_ = [sum(c[i] for c in comp.values()) for i in range(4)]
    w(f"| **total** | | {A_[0]} | {A_[1]:.1f} | {A_[2]:.1f} | {A_[3]:.0f} |")
    w("")
    for s in ("coarse", "test"):
        m, when = peak([j for j in jobs if j["stage"] == s])
        me, whe = peak([j for j in jobs if j["stage"] == s and j["where"] == "euler"])
        w(f"- Peak concurrent jobs, {s}: {m} ({when:%Y-%m-%d %H:%M}); Euler alone {me} ({whe:%Y-%m-%d %H:%M}).")
    m, when = peak(jobs)
    w(f"- Peak concurrent jobs overall: {m} ({when:%Y-%m-%d %H:%M}).")
    w("")

    # 5. planner
    w("## 5. Planner")
    w("")
    w("Replans = planner calls logged in cycles.csv (one row per replan; C3 solves and repositioning plans). Solve time = "
      "solve_wall_ms (wall time of one planner call). All runs (used, void and excluded), since all consumed compute.")
    w("")
    w("| stage | replans | C3 share | solve ms median | p95 | C3 solves median / p95 | reposition plans median / p95 |")
    w("|---|---|---|---|---|---|---|")
    for s in ("coarse", "test"):
        R = stage_runs[s]
        sw = np.concatenate([r["solve"] for r in R]) if R else np.zeros(0)
        c3 = np.concatenate([r["c3"] for r in R]) if R else np.zeros(0, bool)
        w(f"| {s} | {len(sw)} | {c3.mean():.2f} | {np.median(sw):.0f} | {pct(sw, 95):.0f} | "
          f"{np.median(sw[c3]):.0f} / {pct(sw[c3], 95):.0f} | {np.median(sw[~c3]):.0f} / {pct(sw[~c3], 95):.0f} |")
    w("")
    w("Per unit, test stage (solve ms median / p95, all replans):")
    w("")
    w("| unit | replans | median | p95 |")
    w("|---|---|---|---|")
    for u in UNITS:
        R = [r for r in stage_runs["test"] if r["unit"] == u]
        sw = np.concatenate([r["solve"] for r in R])
        w(f"| {u} | {len(sw)} | {np.median(sw):.0f} | {pct(sw, 95):.0f} |")
    w("")
    w("**HPIPM vs fallback shares: not recorded.** Every run is configured with `c3.qp_solver=hpipm` and "
      "`expect_qp_solver=hpipm` (push_c3plus checks the configured solver, not each solve). The planner computes the "
      "solver actually used per QP (`qp_solver_used`: hpipm, hpipm_robust, osqp, fail; c3plus_hpipm.py), but neither "
      "cycles.csv nor the process logs store it, so the share of robust-mode and OSQP fallbacks cannot be reported for "
      "H1. Logging it would need a cycles.csv column in the episode runner (owner code).")
    w("")

    # 6. timeline
    w("## 6. Timeline")
    w("")
    w("First job start and last job end per batch (Euler from sacct; workstation from the launch records); all times "
      "Europe/Zurich.")
    w("")
    w("| stage | batch | content | first start | last end | span (h) | Euler jobs | workstation launches |")
    w("|---|---|---|---|---|---|---|---|")
    for s, b in BATCHES:
        J = [j for j in jobs if j["batch"] == b]
        st, en = min(j["start"] for j in J), max(j["end"] for j in J)
        w(f"| {s} | {b} | {DESC[b]} | {st:%Y-%m-%d %H:%M} | {en:%Y-%m-%d %H:%M} | {(en - st).total_seconds() / 3600:.1f} | "
          f"{sum(j['where'] == 'euler' for j in J)} | {sum(j['where'] == 'local' for j in J)} |")
    for s in ("coarse", "test"):
        J = [j for j in jobs if j["stage"] == s]
        st, en = min(j["start"] for j in J), max(j["end"] for j in J)
        w(f"| **{s}** | | | {st:%Y-%m-%d %H:%M} | {en:%Y-%m-%d %H:%M} | {(en - st).total_seconds() / 3600:.1f} | "
          f"{sum(j['where'] == 'euler' for j in J)} | {sum(j['where'] == 'local' for j in J)} |")
    w("")

    # 7. data
    w("## 7. Data and backups")
    w("")
    w("| batch | runs (GB) | logs (GB) | backup: last verified round | result |")
    w("|---|---|---|---|---|")
    rounds = sorted(glob.glob(os.path.join(a.h1, "backup", "round_*.txt")))
    gb = 0.0
    for s, b in BATCHES:
        B = os.path.join(a.h1, b)
        du = lambda p: int(subprocess.run(["du", "-sb", p], capture_output=True, text=True).stdout.split()[0]) if os.path.exists(p) else 0  # noqa: E731,E501
        r_, l_ = du(os.path.join(B, "runs")), du(os.path.join(B, "logs")) + du(os.path.join(B, "logs_local"))
        gb += (r_ + l_) / 1e9
        last, verdict = "-", "-"
        for f in reversed(rounds):
            t = open(f).read()
            m = re.search(rf"^{b} (.+)$", t, re.M)
            if m:
                last = os.path.basename(f)[6:-4]
                verdict = m.group(1) + (" | VERIFY OK" if "VERIFY OK" in t else " | VERIFY FAIL")
                break
        w(f"| {b} | {r_ / 1e9:.2f} | {l_ / 1e9:.2f} | {last} | {verdict} |")
    w(f"| **total** | | | | {gb:.1f} GB on the workstation |")
    w("")
    w("Backup locations (scripts/vec_env/backup_h1.sh on branch vec-env): (A) Euler scratch "
      "`$SCRATCH/isaac_runs/vec_env/h1/<batch>/` (where the jobs write; purged after inactivity), (B) Euler project space "
      "`/cluster/project/meboldt/vec_env_h1_backup/<batch>/runs/` (backed up, snapshots), (C) workstation "
      "`~/ci_mpc_runs/vec_env/h1/<batch>/`; each round checksums every run on all three. The coarse-pass evaluation "
      "worked on hard-linked copies of the verified backup (`coarse_eval/work`, no extra space).")
    w("")
    open(os.path.join(a.out, "SIM_OVERVIEW.md"), "w").write("\n".join(L) + "\n")
    json.dump(dict(compute={f"{s}|{p}": c for (s, p), c in comp.items()}), open(os.path.join(a.out, "sim_overview.json"), "w"),
              indent=1)
    figures(used, jobs, os.path.join(a.out, "figs"))
    print("written", os.path.join(a.out, "SIM_OVERVIEW.md"))


def figures(used, jobs, out):
    from plot_h1_test import INK, INK2, GRID, save, style
    plt = style()
    STAGE = {"coarse": "#a6a6a6", "test": "#404040"}
    fig, ax = plt.subplots(figsize=(7.16, 2.5))
    for i, u in enumerate(UNITS):
        for k, (s, dx) in enumerate((("coarse", -0.2), ("test", 0.2))):
            x = [r["wall"] / 60 for r in used if r["stage"] == s and r["unit"] == u and r["attempts"] > 0 and r["wall"]]
            if not x:
                continue
            bp = ax.boxplot([x], positions=[i + dx], widths=0.34, patch_artist=True, showfliers=True,
                            whis=(5, 95), medianprops=dict(color="white" if s == "test" else INK, lw=1.2),
                            boxprops=dict(facecolor=STAGE[s], edgecolor=STAGE[s], lw=0.8),
                            whiskerprops=dict(color=STAGE[s], lw=0.8), capprops=dict(color=STAGE[s], lw=0.8),
                            flierprops=dict(marker=".", ms=1.5, mfc=STAGE[s], mec=STAGE[s], alpha=0.5))
    ax.set_yscale("log")
    ax.set_xticks(range(len(UNITS)))
    ax.set_xticklabels([u.replace("cube ", "cube\n").replace("1000 g", "1 kg") for u in UNITS])
    ax.set_ylabel("wall time per run (min)")
    ax.yaxis.grid(True, color=GRID, lw=0.6, which="major")
    ax.tick_params(axis="x", length=0)
    h = [plt.Rectangle((0, 0), 1, 1, color=STAGE[s], label=lab) for s, lab in
         (("coarse", "coarse pass (stop-and-go, 240 Hz)"), ("test", "test stage (plain lockstep, 100 Hz)"))]
    ax.legend(handles=h, ncol=2, loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False, borderaxespad=0.2)
    save(fig, out, "fig_h1_sim_wall_per_run")
    plt.close(fig)

    plats = ["RTX 2080 Ti", "TITAN RTX", "Quadro RTX 6000", "RTX 3090", "RTX 4090", WS]
    COLP = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]    # categorical slots 1-6, fixed order
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.3))
    for ax, k, lab in zip(axs, ("hours", "gpuh", "cpuh"), ("job wall time (h)", "GPU-hours", "CPU-core-hours")):
        for i, s in enumerate(("coarse", "test")):
            bottom = 0.0
            for pl, c in zip(plats, COLP):
                J = [j for j in jobs if j["stage"] == s and j["platform"] == pl]
                v = sum(j["hours"] * (1 if k == "hours" else j["gpus"] if k == "gpuh" else j["cpus"]) for j in J)
                if v > 0:
                    ax.bar(i, v, 0.6, bottom=bottom, color=c, edgecolor="white", linewidth=0.6)
                    bottom += v
            ax.annotate(f"{bottom:,.0f}", (i, bottom), xytext=(0, 2), textcoords="offset points", ha="center",
                        va="bottom", fontsize=8, color=INK)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["coarse", "test"])
        ax.set_ylabel(lab)
        ax.set_xlim(-0.6, 1.6)
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
        ax.margins(y=0.12)
    h = [plt.Rectangle((0, 0), 1, 1, color=c, label=("Euler " + p) if p != WS else p) for p, c in zip(plats, COLP)]
    fig.legend(handles=h, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout()
    save(fig, out, "fig_h1_compute")
    plt.close(fig)


if __name__ == "__main__":
    main()
