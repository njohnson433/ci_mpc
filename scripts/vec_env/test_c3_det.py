"""vec_env: C3+ determinism test (no simulator).

Feeds the planner the states it saw in a logged pipeline run (log.jsonl replan times; pin / clutter state from
steps.npz, tip position from the log's sw.ee, goals = the run's declutter push targets), open loop, and checks that
every configuration returns bit-identical outputs:
  serial    : in this process, threads as inherited (reference)
  pool16    : 16 workers, 1 BLAS thread, identical input sequence in each
  pool16_cpu4 : same, all 16 workers squeezed onto 4 CPUs (timing / contention must not matter)
  evalw2    : 1 worker with the run's own cp.eval_workers (nested pool, as in the pipeline) vs eval_workers 0
  reinit    : w_init again mid-sequence then the same sequence (per-env reset gives a fresh planner)

    python3 scripts/vec_env/test_c3_det.py --run ~/ci_mpc_runs/vec_env/ref/PDGc3pR1844s04/s1 --n 120
"""
import os as _os
import sys as _sys
_ENV = {"OPENBLAS_CORETYPE": "Haswell",                  # numpy's OpenBLAS: same kernels on every machine (Euler AMD nodes
        "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}   # pick AVX-512 otherwise); 1 thread
if any(_os.environ.get(k) != v for k, v in _ENV.items()):     # must be set before Python loads numpy -> re-exec with them
    _os.environ.update(_ENV)
    _os.execv(_sys.executable, [_sys.executable] + _sys.argv)
import argparse
import ast
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from c3_pool import C3Pool  # noqa: E402

DROP = {"wall_ms"}


def enc(o, out):
    """deterministic byte encoding of the outputs without wall-clock fields (pickle's memo depends on object
    identity, e.g. interned strings, so pickled bytes of equal values can differ between processes)."""
    if isinstance(o, dict):
        out.append(b"{")
        for k in sorted(o):
            if k not in DROP:
                enc(k, out)
                enc(o[k], out)
        out.append(b"}")
    elif isinstance(o, (list, tuple)):
        out.append(b"[")
        for v in o:
            enc(v, out)
        out.append(b"]")
    elif isinstance(o, np.ndarray):
        out.append(f"nd{o.dtype.str}{o.shape}".encode() + np.ascontiguousarray(o).tobytes())
    elif isinstance(o, (float, np.floating)):
        out.append(b"f" + np.float64(o).tobytes())
    else:
        out.append(repr(o).encode())
    out.append(b",")


def h(o):
    out = []
    enc(o, out)
    return hashlib.sha1(b"".join(out)).hexdigest()[:12]


def cfg_from_args(a):
    over = {"cp": {}, "c3": {}, "pp": {}}
    for s in a["set"]:
        k, v = s.split("=", 1)
        grp, key = k.split(".", 1)
        try:
            v = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            pass
        over[grp][key] = v
    return dict(object=a["object"], mass=a["mass"], mu_ee=a["mu_ee"], mu_ground=a["mu_ground"],
                ee_radius=a["ee_radius"], N=a["N"], admm=a["admm"], samples=a["samples"], seed=a["seed"],
                g_scale=a["g_scale"], over=over, aware=a["clutter_aware"], route=a["route"],
                route_mode=a["route_mode"], multi=a["multi"], table_z=a["table_z"], obs_r_min=a["obs_r_min"],
                executor=a["executor"], line_v=a["line_v"], line_k=a["line_k"], line_lat=a["line_lat"],
                period=a["period"])


def build_sequence(run, n):
    """[(name, args)] worker calls reproducing the run's planner inputs (approximately: tip velocity 0)."""
    S = json.load(open(os.path.join(run, "summary.json")))
    a = S["args"]
    tz = a["table_z"]
    pushes = S["declutter"]["pushes"]
    st = np.load(os.path.join(run, "steps.npz"))
    T, pins, pv = st["t"], st["pins"], st["pins_v"]
    L = [json.loads(l_) for l_ in open(os.path.join(run, "log.jsonl"))]
    seq, g_prev = [], None
    for r in L[:n]:
        g = r["goal"]
        p = pushes[g]
        if g != g_prev:
            seq.append(("w_reset_goal", (np.array(p["target"][:2]), float(p["target"][2]))))
            g_prev = g
        k = int(np.clip(np.searchsorted(T, r["t"]), 0, len(T) - 1))
        i = p["pin"]
        x = np.zeros(19)
        # sw.ee is the planner's x[IPE], already table-relative (planner frame); fixed 2026-12-10 (the first version
        # subtracted table_z again: tip 0.2 m below the table, "curr" candidate infeasible in every call)
        x[0:3] = np.array(r["sw"]["ee"]) if r.get("sw") else pins[k, i, :3] - [0.05, 0, tz]
        x[3:7] = pins[k, i, 3:7]                 # wxyz (StepLogger)
        x[7:10] = pins[k, i, :3] - [0, 0, tz]
        x[13:16] = pv[k, i, 3:6]
        x[16:19] = pv[k, i, :3]
        clutter = [dict(kind=a["object"], pos=pins[k, j, :3].tolist(), quat_wxyz=pins[k, j, 3:7].tolist(),
                        lin_vel=pv[k, j, :3].tolist(), ang_vel=pv[k, j, 3:6].tolist(), mass=a["mass"])
                   for j in range(pins.shape[1]) if j != i]
        seq.append(("w_cycle", (x, float(r["t"]), r.get("solve_sim"), None, clutter)))
    return cfg_from_args(a), seq


def run_pool(pool, envs, cfg, seq, reinit_at=None):
    outs = {e: [] for e in envs}
    pool.init({e: cfg for e in envs})
    for j, (name, args) in enumerate(seq):
        if reinit_at is not None and j == reinit_at:
            pool.init({e: cfg for e in envs})
        r = pool.call(name, {e: args for e in envs})
        for e in envs:
            outs[e].append(r[e])
    return outs


def run_serial(cfg, seq):
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "isaac"))
    import push_c3plus as P
    cfg = dict(cfg, over={**cfg["over"], "cp": {**cfg["over"]["cp"], "eval_workers": 0}})
    P._C.clear()
    P.w_init(cfg)
    return [getattr(P, n)(*a) for n, a in seq]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--n", type=int, default=120, help="replans of the log to feed")
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--out", default=os.path.expanduser("~/ci_mpc_runs/vec_env/c3_det"))
    ap.add_argument("--skip", default="", help="comma list of tests to skip")
    ap.add_argument("--set", action="append", default=[], help="extra planner override grp.key=value (e.g. c3.qp_solver=hpipm)")
    a = ap.parse_args()
    skip = set(a.skip.split(",")) if a.skip else set()
    os.makedirs(a.out, exist_ok=True)
    cfg, seq = build_sequence(os.path.expanduser(a.run), a.n)
    for s_ in a.set:
        k, v = s_.split("=", 1)
        grp, key = k.split(".", 1)
        try:
            v = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            pass
        cfg["over"][grp][key] = v
    nc = sum(1 for n, _ in seq if n == "w_cycle")
    print(f"sequence: {len(seq)} calls ({nc} w_cycle), eval_workers in run cfg: "
          f"{cfg['over']['cp'].get('eval_workers', 0)}", flush=True)
    res, hashes = {}, {}

    def rec(name, outs, wall):
        hs = [h(o) for o in outs]
        res[name] = outs
        hashes[name] = dict(seq=h(outs), wall_s=round(wall, 1))
        modes = [o.get("mode", "goal") if isinstance(o, dict) else None for o in outs]
        print(f"{name:14s} {h(outs)}  {wall:6.1f} s  modes {dict(zip(*np.unique([str(m) for m in modes], return_counts=True)))}",
              flush=True)
        return hs

    envs = list(range(a.envs))
    if "pool16" not in skip:
        t0 = time.time()
        with C3Pool(a.envs) as pool:
            outs = run_pool(pool, envs, cfg, seq)
        w = time.time() - t0
        per_env = {e: h(outs[e]) for e in envs}
        print("pool16 per-env hashes:", sorted(set(per_env.values())), flush=True)
        hashes["pool16_envs_identical"] = len(set(per_env.values())) == 1
        rec("pool16", outs[0], w)
        # first divergence between env 0 and any other
        for e in envs[1:]:
            for j, (u, v) in enumerate(zip(outs[0], outs[e])):
                if h(u) != h(v):
                    print(f"  env {e} first differs at call {j}", flush=True)
                    break
    if "serial" not in skip:
        t0 = time.time()
        rec("serial", run_serial(cfg, seq), time.time() - t0)
    if "pool16_cpu4" not in skip:
        t0 = time.time()
        with C3Pool(a.envs, pin_cpus=[0, 1, 2, 3]) as pool:
            outs = run_pool(pool, envs, cfg, seq)
        per_env = {e: h(outs[e]) for e in envs}
        hashes["pool16_cpu4_envs_identical"] = len(set(per_env.values())) == 1
        rec("pool16_cpu4", outs[0], time.time() - t0)
    if "evalw2" not in skip:
        t0 = time.time()
        with C3Pool(1, force_serial_eval=False) as pool:
            outs = run_pool(pool, [0], cfg, seq)
        rec("evalw2", outs[0], time.time() - t0)
    if "threads_default" not in skip:
        t0 = time.time()
        with C3Pool(1, threads=8) as pool:
            outs = run_pool(pool, [0], cfg, seq)
        rec("threads8", outs[0], time.time() - t0)
    if "reinit" not in skip:
        t0 = time.time()
        with C3Pool(1) as pool:
            outs = run_pool(pool, [0], cfg, seq + seq, reinit_at=len(seq))
        hashes["reinit_second_half_equals_first"] = h(outs[0][len(seq):]) == h(outs[0][:len(seq)])
        rec("reinit", outs[0][len(seq):], time.time() - t0)
    ref = hashes.get("serial", hashes.get("pool16"))["seq"]
    hashes["all_equal_to_serial"] = {k: v["seq"] == ref for k, v in hashes.items() if isinstance(v, dict)}
    # where does a mismatching config first differ from the reference
    base = res.get("serial", res.get("pool16"))
    for k, outs in res.items():
        for j, (u, v) in enumerate(zip(base, outs)):
            if h(u) != h(v):
                hashes.setdefault("first_diff", {})[k] = j
                break
    print(json.dumps({k: v for k, v in hashes.items()}, indent=1), flush=True)
    tag = "_".join(x.replace("=", "-") for x in a.set)
    json.dump(hashes, open(os.path.join(a.out, f"det_{os.path.basename(os.path.normpath(a.run))}{tag}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
