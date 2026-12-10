"""Estimate a common replan grid (estimate only, nothing in the episode module changes).

An env that has settled waits at rest until the next grid tick (multiple of g in sim time) before requesting its plan.
Replay per env, from a vec run's cycles.csv: cycle i requested at sim_t_plan_i; the time from one request to the next
(execution + settle) stays as measured (dt_i), so with the grid: t'_0 = grid(t_0), t'_{i+1} = grid(t'_i + dt_i).
Requests on the same tick share one global pause; pause = max over workers of the summed solve walls of the envs on that
worker (env e on worker e % W, as c3_pool), + the measured per-pause overhead. Cost outside planning scales with sim time.
Model check: g = control tick (1/60 s) must give back the measured planning time and plans per paused tick.
Creep at rest during the wait: the settled speeds at the request (cycles.csv v_obj_max, v_pusher, mm/s) x the wait.
  python3 estimate_grid.py RUN_DIR [RUN_DIR ...]
"""
import csv
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

TICK = 1.0 / 60.0
GRIDS = (0.0, 0.025, 0.05, 0.1)


def load(run):
    tm = json.load(open(os.path.join(run, "timing.json")))
    W = tm.get("workers") or tm.get("n_workers")
    envs = []
    for f in sorted(glob.glob(os.path.join(run, "**", "cycles.csv"), recursive=True)):
        rows = list(csv.DictReader(open(f)))
        if not rows:
            continue
        slot = int(rows[0]["slot"])
        rows.sort(key=lambda r: float(r["sim_t_plan"]))
        envs.append(dict(slot=slot, t=np.array([float(r["sim_t_plan"]) for r in rows]),
                         solve=np.array([float(r["solve_wall_ms"]) / 1e3 for r in rows]),
                         v_obj=np.array([float(r["v_obj_max"]) for r in rows]),
                         v_pu=np.array([float(r["v_pusher"]) for r in rows]),
                         cap=np.array([r["settle_cap_hit"] == "True" for r in rows])))
    return tm, W, envs


def snap(t, g):
    if g <= 0:
        return t
    return math.ceil(t / g - 1e-9) * g


def replay(envs, W, g, T_end):
    ticks = defaultdict(lambda: defaultdict(float))       # tick -> worker -> summed solve
    nreq = defaultdict(int)
    waits, creep_o, creep_p, n_cyc, t_used = [], [], [], 0, 0.0
    for e in envs:
        dt = np.diff(e["t"])
        t = snap(e["t"][0], g)
        for i in range(len(e["t"])):
            if t > T_end:
                break
            w = t - (e["t"][0] if i == 0 else tprev_raw)
            waits.append(w)
            creep_o.append(e["v_obj"][i] * w)               # mm/s x s = mm
            creep_p.append(e["v_pu"][i] * w)
            k = int(round(snap(t, TICK) / TICK))            # requests land on control ticks
            ticks[k][e["slot"] % W] += e["solve"][i]
            nreq[k] += 1
            n_cyc += 1
            if i + 1 < len(e["t"]):
                tprev_raw = t + dt[i]
                t = snap(tprev_raw, g)
    pause = sum(max(v.values()) for v in ticks.values())
    return dict(pause=pause, paused_ticks=len(ticks), plans_per_tick=n_cyc / max(len(ticks), 1), n_plans=n_cyc,
                wait=np.array(waits), creep_o=np.array(creep_o), creep_p=np.array(creep_p))


def main():
    out = []
    for run in sys.argv[1:]:
        tm, W, envs = load(run)
        T = tm["timing_s"]
        wall = tm["wall_s"]
        n = len(envs)
        sim = tm.get("sim_s") or 61.0
        base = replay(envs, W, 0.0, sim)
        other = wall - T["plan"]                            # everything but the global planning pause
        over = (T["plan"] - base["pause"]) / max(base["paused_ticks"], 1)   # measured overhead per pause (IPC, logic)
        print(f"\n{os.path.basename(run.rstrip('/'))}: {n} envs, {W} workers, wall {wall:.0f} s, plan {T['plan']:.0f} s"
              f" | model g=0: pause {base['pause']:.0f} s over {base['paused_ticks']} paused ticks"
              f" ({base['plans_per_tick']:.1f} plans / tick), overhead {1e3 * over:.1f} ms / pause")
        for g in GRIDS:
            r = replay(envs, W, g, sim)
            plan = r["pause"] + over * r["paused_ticks"]
            # sim time per plan grows by the mean wait: fewer plans per sim second; outside-planning cost per sim s unchanged
            wall_g = other + plan
            agg = n * sim / wall_g
            cyc = np.mean(np.concatenate([np.diff(e["t"]) for e in envs]))
            row = dict(run=os.path.basename(run.rstrip("/")), n=n, W=W, grid_ms=1e3 * g, plans_per_tick=r["plans_per_tick"],
                       paused_ticks=r["paused_ticks"], plan_s=plan, wall_s=wall_g, aggregate=agg,
                       wait_mean_ms=1e3 * r["wait"].mean(), wait_max_ms=1e3 * r["wait"].max(),
                       cycle_mean_ms=1e3 * cyc, cycle_growth=r["wait"].mean() / cyc,
                       creep_obj_p50_um=1e3 * np.median(r["creep_o"]), creep_obj_p99_um=1e3 * np.percentile(r["creep_o"], 99),
                       creep_obj_max_um=1e3 * r["creep_o"].max(),
                       creep_pusher_p99_um=1e3 * np.percentile(r["creep_p"], 99), creep_pusher_max_um=1e3 * r["creep_p"].max())
            out.append(row)
            print(f"  grid {1e3 * g:4.0f} ms: plans/paused tick {r['plans_per_tick']:5.1f}  paused ticks {r['paused_ticks']:5d}"
                  f"  plan {plan:6.0f} s  wall {wall_g:6.0f} s  aggregate {agg:5.2f}x | wait mean {1e3 * r['wait'].mean():4.1f}"
                  f" max {1e3 * r['wait'].max():4.1f} ms (cycle {1e3 * cyc:.0f} ms, +{100 * r['wait'].mean() / cyc:.1f} %)"
                  f" | creep obj p50 / p99 / max {1e3 * np.median(r['creep_o']):.1f} / {1e3 * np.percentile(r['creep_o'], 99):.1f}"
                  f" / {1e3 * r['creep_o'].max():.1f} um, pusher p99 / max {1e3 * np.percentile(r['creep_p'], 99):.1f}"
                  f" / {1e3 * r['creep_p'].max():.1f} um")
    json.dump(out, open(os.path.expanduser("~/ci_mpc_runs/vec_env/sg/grid_estimate.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
