"""H1 test stage: is first-goal success related to the GPU model within a unit x arm? (GPU model is fixed per launch
and launches are per unit x arm chunks, so GPU mix differs between arms.) Fisher / chi2 per unit x arm, and for each
comparison a GPU-matched McNemar (only scenes whose two runs ran on the same GPU model)."""
import csv, json, os, sys
from collections import defaultdict
import numpy as np
from scipy.stats import chi2_contingency, fisher_exact
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_test as ET
R = os.path.expanduser("~/ci_mpc_runs/vec_env/h1/h1t/runs")
M = json.load(open(os.path.expanduser("~/ci_mpc_runs/vec_env/h1t_manifest.json")))
S = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "summary_data.json")))
off = {}
for r in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "off_table_h1t_final.json")))["rows"]:
    c, s = r["run"].rstrip("/").split("/")[-2:]
    off[(c, int(s[1:]), r["attempt_id"])] = r["off_table"]
SH = {"NVIDIA GeForce RTX 4090": "4090", "NVIDIA GeForce RTX 2080 Ti": "2080Ti", "NVIDIA TITAN RTX": "TITAN",
      "NVIDIA GeForce RTX 3090": "3090", "Quadro RTX 6000": "Q6000"}
fg = defaultdict(dict)   # (unit, variant) -> seed -> (gpu, success)
unit_of = {(u["object"], u["mass_g"], v): lab for lab, u in M["units"].items() for v in u["variants"]}
seen = set()
for r in M["runs"]:
    k = (r["config"], r["seed"])
    if k in seen: continue
    seen.add(k)
    d = f"{R}/{r['config']}/s{r['seed']}"
    A = [x for x in csv.DictReader(open(f"{d}/attempts.csv")) if x["first_goal"] == "True"]
    if not A: continue
    g = SH[json.load(open(f"{d}/run_config.json"))["exec_env"]["gpu"]]
    s = int(A[0]["success"] == "True" and not off.get((r["config"], r["seed"], A[0]["attempt_id"]), False))
    fg[(unit_of[(r["object"], r["mass_g"], r["variant"])], r["variant"])][r["seed"]] = (g, s)
print("first-goal success by GPU within unit x arm (only cells with >= 2 GPU models; p: chi2 / Fisher on GPU x success)")
for (lab, v), d in sorted(fg.items()):
    by = defaultdict(list)
    for g, s in d.values(): by[g].append(s)
    if len(by) < 2: continue
    tab = np.array([[sum(x), len(x) - sum(x)] for x in by.values()])
    if tab[:, 0].sum() in (0, tab.sum()): p = 1.0
    elif tab.shape[0] == 2: p = fisher_exact(tab)[1]
    else: p = chi2_contingency(tab)[1]
    print(f"  {lab:12s} {v:6s} " + "  ".join(f"{g} {np.mean(x):.2f} (n {len(x)})" for g, x in sorted(by.items())) + f"   p {p:.3g}")
print("\nGPU-matched paired comparisons (scenes where both runs used the same GPU model)")
for c in S["comps"]:
    vx, vy = c["variants"].split(" - ")
    X, Y = fg[(c["unit"], vx)], fg[(c["unit"], vy)]
    k = [s for s in X if s in Y and X[s][0] == Y[s][0]]
    if len(k) < 10:
        print(f"  {c['unit']:12s} {c['variants']:16s} matched {len(k):3d}: too few"); continue
    diff, p, ci, b, cc, n = ET.mcnemar(np.array([X[s][1] for s in k]), np.array([Y[s][1] for s in k]))
    print(f"  {c['unit']:12s} {c['variants']:16s} matched {n:3d}: {diff:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] b/c {b}/{cc} p {p:.3g}"
          f"   (all {c['n']}: {c['diff']:+.3f}, p {c['p']:.3g})")
