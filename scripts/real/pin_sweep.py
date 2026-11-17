#!/usr/bin/env python3
"""Overnight sweep of the C3+ pin push on the fake robot (2026-11-17). Resumable, parallel workers (own ROS domains).

Each job = fake_push_robot.py (--pin --tool --track, realism: pusher-pin friction, measured track noise / rate / latency)
+ push_c3plus_real.py --tracker external with a config's planner / runner settings, one goal. Results append to
<out>/jobs.jsonl (a restart skips finished jobs). Phases:
  tune     every config on the tuning scenes (pin at the real tool_1528 pose, 8 directions x 3 cm, seeds 0-2)
  heldout  the baseline + the best --top tuning configs on held-out scenes (other pin poses / yaws, 2 and 5 cm goals)
Report: pin_sweep.py --report <out>

    pin_sweep.py --out ~/ci_mpc_runs/pin_sweep --workers 4 --phase tune
"""
import argparse
import collections
import json
import math
import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.expanduser("~/ci_mpc_runs/real/mpc_free/tool_1423/tipcal/tool_tip.yaml")
REAL_FAKE = ["--mu-push", "0.2", "--track-noise", "0.0007,1.0", "--track-rate", "9", "--track-latency", "0.05"]
V6 = ["--object", "pin", "--mass", "0.0226", "--tracker", "external", "--gripper-max-width", "-1", "--z-push", "0.008",
      "--z-floor", "0.006", "--table-guard", "0.004", "--mu-ee", "0.2", "--max-speed", "0.10", "--timeout", "120",
      "--max-force", "8.0", "--set", "cp.w_Q=8000.0", "--set", "cp.w_Q_pos=5000.0", "--set", "cp.repos_height=0.04",
      "--set", "cp.progress_loops=48", "--set", "cp.buffer_distance=0.015", "--set", "cp.sample_clearance=0.012",
      "--set", "cp.ang_tol=0.2", "--look-z", "0"]   # no look move: the first 24 V6 jobs ran before it existed


def cfg(**chg):
    """V6 with single-lever changes: key = runner flag (max_speed) or cp field (cp_progress_loops)."""
    out, sets = list(V6), {}
    for k, v in chg.items():
        if k.startswith("cp_"):
            sets[k[3:]] = v
        else:
            i = out.index("--" + k.replace("_", "-"))
            out[i + 1] = str(v)
    for k, v in sets.items():
        tag = f"cp.{k}="
        idx = [i for i, x in enumerate(out) if x.startswith(tag)]
        if idx:
            out[idx[0]] = f"{tag}{v}"
        else:
            out += ["--set", f"{tag}{v}"]
    return out


CONFIGS = {
    "V6": cfg(),
    "speed06": cfg(max_speed=0.06),
    "speed15": cfg(max_speed=0.15),
    "prog32": cfg(cp_progress_loops=32),
    "prog64": cfg(cp_progress_loops=64),
    "prog24": cfg(cp_progress_loops=24),     # 2026-11-17 night: prog32 won held-out (21/24 vs V6 17/24), one step further
    "buf25": cfg(cp_buffer_distance=0.025),
    "Q60": cfg(cp_w_Q=4800.0, cp_w_Q_pos=3000.0),
    "Q150": cfg(cp_w_Q=12000.0, cp_w_Q_pos=7500.0),
}


def scenes(phase):
    out = []
    if phase == "tune":
        for seed in (0, 1, 2):
            for k in range(8):
                ang = math.radians(45 * k)
                out.append(dict(pin=(0.443, -0.022, 171.0), goal=(0.03 * math.cos(ang), 0.03 * math.sin(ang)), seed=seed))
    else:
        for pin in ((0.50, 0.05, 30.0), (0.40, -0.10, 100.0), (0.48, 0.12, -60.0)):
            for dist in (0.02, 0.05):
                for k in range(4):
                    ang = math.radians(90 * k + 20)
                    out.append(dict(pin=pin, goal=(dist * math.cos(ang), dist * math.sin(ang)), seed=3))
    return out


def key(c, sc):
    return f"{c}|{sc['pin']}|{sc['goal'][0]:+.4f},{sc['goal'][1]:+.4f}|{sc['seed']}"


def run_job(c, sc, dom, out):
    name = key(c, sc).replace("|", "_").replace(" ", "").replace("(", "").replace(")", "").replace(",", "_")
    d = os.path.join(out, "runs", name)
    os.makedirs(d, exist_ok=True)
    env = dict(os.environ, ROS_DOMAIN_ID=str(dom), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    x, y, yaw = sc["pin"]
    fake = subprocess.Popen(["nice", "-n", "10", sys.executable, "-u", os.path.join(HERE, "fake_push_robot.py"), "--pin",
                             "--tool", TOOL, "--track", "--box", f"{x},{y},{yaw}", "--table-z", "0.0025",
                             "--truth", os.path.join(d, "truth.jsonl"), "--joint-offsets",
                             os.path.join(HERE, "..", "..", "ci_mpc_perception", "config", "wrist_gemini_handeye.yaml")]
                            + REAL_FAKE, stdout=open(os.path.join(d, "fake.log"), "w"), stderr=subprocess.STDOUT, env=env)
    time.sleep(3.0)
    t0 = time.time()
    gx, gy = sc["goal"]
    r = subprocess.run(["nice", "-n", "10", "timeout", "260", sys.executable, "-u", os.path.join(HERE, "push_c3plus_real.py"),
                        "--out", os.path.join(d, "run"), "--tool", TOOL, "--pin-hint", f"{x},{y},{yaw}", "--table-z", "0.0025",
                        "--seed", str(sc["seed"]), f"--goal-rel={gx:.4f},{gy:.4f},0"] + CONFIGS[c],
                       stdout=open(os.path.join(d, "runner.log"), "w"), stderr=subprocess.STDOUT, env=env)
    fake.terminate()
    try:
        fake.wait(5)
    except subprocess.TimeoutExpired:
        fake.kill()
    res = dict(key=key(c, sc), config=c, scene=sc, rc=r.returncode, wall=time.time() - t0)
    try:
        sm = json.load(open(os.path.join(d, "run", "summary.json")))
        g = (sm.get("results") or [{}])[0]
        res.update(reached=bool(g.get("success")), t=g.get("time"),
                   err_mm=None if g.get("pos_err") is None else 1e3 * g["pos_err"],
                   ang_err_deg=None if g.get("ang_err") is None else math.degrees(g["ang_err"]), aborted=sm.get("aborted"))
    except Exception as e:                                     # noqa: BLE001
        res.update(reached=False, error=f"summary: {e}")
    try:
        L = [json.loads(l_) for l_ in open(os.path.join(d, "truth.jsonl"))]
        c0, c1 = L[0]["com"], L[-1]["com"]
        tgt = (c0[0] + gx, c0[1] + gy)
        res.update(true_err_mm=1e3 * math.hypot(c1[0] - tgt[0], c1[1] - tgt[1]),
                   moved_mm=1e3 * math.hypot(c1[0] - c0[0], c1[1] - c0[1]),
                   pusher_min_z_mm=1e3 * (min(l_["pusher"][2] for l_ in L) - 0.0025))
    except Exception as e:                                     # noqa: BLE001
        res.update(error_truth=str(e))
    return res


def report(out):
    R = [json.loads(l_) for l_ in open(os.path.join(out, "jobs.jsonl"))]
    by = collections.defaultdict(list)
    for r in R:
        split = "tune" if r["scene"]["seed"] < 3 else "heldout"
        by[(split, r["config"])].append(r)
    print(f"{'split':8s} {'config':9s} {'n':>3s} {'reached':>8s} {'t med [s]':>9s} {'true err med [mm]':>17s} {'moved med':>9s} "
          f"{'pusher min z':>12s}")
    for (split, c), rs in sorted(by.items()):
        ok = [r for r in rs if r.get("reached")]
        def med(v):
            v = [x for x in v if x is not None]
            return sorted(v)[len(v) // 2] if v else float("nan")
        print(f"{split:8s} {c:9s} {len(rs):3d} {len(ok):4d}/{len(rs):<3d} {med([r.get('t') for r in ok]):9.1f} "
              f"{med([r.get('true_err_mm') for r in rs]):17.1f} {med([r.get('moved_mm') for r in rs]):9.1f} "
              f"{min([r.get('pusher_min_z_mm', 99) for r in rs]):12.1f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.expanduser("~/ci_mpc_runs/pin_sweep"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--phase", choices=["tune", "heldout"], default="tune")
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--top", type=int, default=2, help="heldout: the baseline + this many best tuning configs")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.report:
        return report(a.out)
    done = set()
    jf = os.path.join(a.out, "jobs.jsonl")
    if os.path.exists(jf):
        done = {json.loads(l_)["key"] for l_ in open(jf)}
    configs = a.configs.split(",")
    if a.phase == "heldout":
        R = [json.loads(l_) for l_ in open(jf)]
        score = collections.defaultdict(lambda: [0, 0.0])
        for r in R:
            if r["scene"]["seed"] < 3:
                score[r["config"]][0] += int(bool(r.get("reached")))
                score[r["config"]][1] -= (r.get("t") or 120.0)
        ranked = sorted([c for c in score if c != "V6"], key=lambda c: tuple(score[c]), reverse=True)
        configs = ["V6"] + ranked[:a.top]
        print(f"heldout configs: {configs} (tuning scores {dict((c, score[c]) for c in configs)})", flush=True)
    jobs = [(c, sc) for c in configs for sc in scenes(a.phase) if key(c, sc) not in done]
    print(f"{len(jobs)} jobs ({len(done)} already done), {a.workers} workers", flush=True)
    lock, it = threading.Lock(), iter(jobs)

    def worker(w):
        while True:
            with lock:
                try:
                    c, sc = next(it)
                except StopIteration:
                    return
            res = run_job(c, sc, 50 + w, a.out)
            with lock:
                open(jf, "a").write(json.dumps(res) + "\n")
                print(f"[w{w}] {res['key']}: reached {res.get('reached')} t {res.get('t')} true err "
                      f"{res.get('true_err_mm', float('nan')):.1f} mm moved {res.get('moved_mm', float('nan')):.1f} mm", flush=True)
    ths = [threading.Thread(target=worker, args=(w,)) for w in range(a.workers)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    print("SWEEP PHASE DONE", flush=True)
    report(a.out)


if __name__ == "__main__":
    main()
