#!/usr/bin/env python3
# (src-pa 2026-12-02) usage: cand_audit.py RUN_DIR [RUN_DIR ...]
"""Per planning cycle: candidate spots offered by the sampler, how many are 'behind the middle' (|along| <= 10 mm,
on the side away from the goal, tip->centre vs goal cos > 0.7), their rank, and what the current spot is."""
import json, sys, glob, math, numpy as np
def classify(c, o, g):
    ax = np.array([math.cos(o[2]), math.sin(o[2])]); v = np.asarray(c[:2]) - o[:2]
    along = v @ ax; d = o[:2] - np.asarray(c[:2]); ug = (g - o[:2]) / np.linalg.norm(g - o[:2])
    cosg = d @ ug / max(np.linalg.norm(d), 1e-9)
    off = abs(ug[0] * d[1] - ug[1] * d[0])          # distance of the pin centre from the line tip + t * goal direction
    return cosg > 0.7 and off < 0.005, abs(along), cosg
tot = dict(cyc=0, offered=0, cur_good=0, best_good=0, good_best_when_offered=0, good_rank=[], n_good=[], cur_along=[])
for run in sys.argv[1:]:
    for pd in sorted(glob.glob(run + "/push_*/dash.jsonl")):
        s = json.load(open(pd.replace("dash.jsonl", "summary.json")))
        g = np.array([float(v) for v in s["args"]["goal"][0].split(",")][:2])
        for l in open(pd):
            m = json.loads(l)
            if m["type"] != "plan": continue
            d = m["data"]; C = d.get("cands"); o = np.array(d["obj"][0] if d.get("obj") else [np.nan] * 3, float)
            if not C or not np.all(np.isfinite(o)): continue
            tot["cyc"] += 1
            C = [c for c in C if c[3] is not None]
            if not C: continue
            cl = [(classify(c, o, g), float(c[3]), c[2]) for c in C]
            costs = np.array([x[1] for x in cl]); good = np.array([x[0][0] for x in cl])
            cur = [i for i, x in enumerate(cl) if x[2] == "curr"]
            best = int(np.argmin(costs))
            if good.any():
                tot["offered"] += 1
                rk = sorted(range(len(costs)), key=lambda i: costs[i])
                tot["good_rank"].append(min(rk.index(i) for i in np.where(good)[0]))
                tot["good_best_when_offered"] += bool(good[best])
            tot["n_good"].append(int(good.sum()))
            if cur:
                tot["cur_good"] += bool(good[cur[0]]); tot["cur_along"].append(1e3 * cl[cur[0]][0][1])
            tot["best_good"] += bool(good[best])
n = tot["cyc"]
print(f"{len(sys.argv)-1} run(s): {n} planning cycles with candidates (each: current spot + new samples)")
print(f"  cycles with >= 1 'behind the middle' candidate offered: {tot['offered']} ({100*tot['offered']/n:.0f} %); good candidates per cycle mean {np.mean(tot['n_good']):.2f} of {np.mean([0]) if False else ''}")
print(f"  when offered, a good candidate is the cheapest in {100*tot['good_best_when_offered']/max(tot['offered'],1):.0f} %; best rank of a good candidate p50 {np.median(tot['good_rank']) if tot['good_rank'] else float('nan'):.0f} (0 = cheapest)")
print(f"  current spot is 'behind the middle' in {100*tot['cur_good']/n:.0f} % of cycles; current spot |along| p50 {np.median(tot['cur_along']):.1f} mm (half length 19.5)")
