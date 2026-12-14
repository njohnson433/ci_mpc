"""mass sweep: per cube mass, success at each fixed s and the difference best - each other s with a layout-clustered
bootstrap 95 % interval (resample the 20 layouts; each layout carries its 3 replicates' goals); also the share of goals
already inside Push Anything's loose box (50 mm / 0.4 rad) at the attempt start."""
import csv, glob, json, os, random, sys
from collections import defaultdict
sys.path.insert(0, os.path.expanduser("~/wt_vecenv/scripts/h1")); sys.path.insert(0, os.path.expanduser("~/wt_vecenv/ci_mpc_planner"))
import select_h1 as SEL
from ci_mpc_planner import h1_coarse as H1C
D = os.path.dirname(os.path.abspath(__file__))
W = os.path.join(D, "work")
S = list(H1C.S_COARSE); tag = {s: "s" + H1C._tag(s) for s in S}
data = defaultdict(lambda: defaultdict(lambda: [0, 0]))     # (mass, s) -> layout -> [k, n]
loose0 = defaultdict(lambda: [0, 0])
for f in glob.glob(f"{W}/*/runs/*/s*/attempts.csv"):
    cfg, sd = f.split("/")[-3], int(f.split("/")[-2][1:])
    u = SEL.unit_of(cfg)
    if u is None or sd not in SEL.tuning_seeds(u[0]):
        continue
    o, g, v = u
    rows = list(csv.DictReader(open(f)))
    for r in rows:
        try:
            gd, gr = float(r["goal_dist"]), abs(float(r["goal_rot"]))
            lab = "cube" if o == "cube_wood" else SEL.OBJ_LABEL[o]
            loose0[lab][0] += (gd <= 50 if gd > 1 else gd <= 0.05) and gr <= 0.4
            loose0[lab][1] += 1
        except (KeyError, ValueError):
            pass
    if o != "cube_wood":
        continue
    sv = {t: s for s, t in tag.items()}.get(v)
    if sv is None:
        continue
    c = data[(g or 50.0, sv)][sd]
    for r in rows:
        c[0] += r["success"] == "True"; c[1] += 1
rnd = random.Random(1)
out = {}
print("mass  best_s  success_best | diff best - s [95% layout bootstrap] for s in grid")
for g in [5, 22.6, 50, 200, 500, 1000]:
    sc = {s: sum(k for k, n in data[(g, s)].values()) / max(1, sum(n for k, n in data[(g, s)].values())) for s in S}
    b = max(S, key=lambda s: sc[s])
    L = sorted(set(data[(g, b)]))
    diffs = {}
    for s in S:
        if s == b: continue
        bs = []
        for _ in range(2000):
            Ls = [rnd.choice(L) for _ in L]
            kb = sum(data[(g, b)][l][0] for l in Ls); nb = sum(data[(g, b)][l][1] for l in Ls)
            ks = sum(data[(g, s)][l][0] for l in Ls); ns = sum(data[(g, s)][l][1] for l in Ls)
            bs.append(kb / nb - ks / ns)
        bs.sort(); diffs[s] = (sc[b] - sc[s], bs[49], bs[1949])
    out[g] = dict(best_raw=b, success=sc, diff=diffs)
    print(f"{g:6g}  {b:<6g}  {sc[b]:.3f} | " + "  ".join(f"{s:g}: {d[0]:+.3f} [{d[1]:+.3f},{d[2]:+.3f}]" for s, d in diffs.items()))
print("goals already inside PA loose (50 mm / 0.4 rad) at start:", {k: f"{v[0]}/{v[1]} = {v[0]/max(1,v[1]):.2f}" for k, v in loose0.items()})
json.dump(dict(mass=out, loose_at_start={k: v for k, v in loose0.items()}), open(os.path.join(D, "mass_sweep_stats.json"), "w"), indent=1, default=str)
