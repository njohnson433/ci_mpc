"""Cumulative goals vs sim time from the released Push Anything code in its own simulator (PA-sim runs of
scripts/sim/dairlib/run_pa_sim.py, ~/ext/pa_runs). Writes figs/data/pa_<run>.dat (columns: t_min goals) for the
paper figure fig:pasim. Runs end at their recorded sim_t (duration, abort or planner stop; see summary.json)."""
import json, os, sys

ROOT = os.path.expanduser("~/ext/pa_runs")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
RUNS = {  # file tag: run dir
    # (a) 22.6 g simulated T, only the planner's model mass changed
    "m0226a": "mass_matrix/light_true", "m0226b": "mass_matrix2/light_true_r2",
    "m005": "mass_matrix2/m005", "m010": "mass_matrix2/m010", "m025": "mass_matrix2/m025",
    "m1a": "mass_matrix/light_nominal", "m1b": "mass_matrix2/light_nominal_r2",
    "noscale_a": "mass_matrix/light_true_noscale", "noscale_b": "mass_matrix2/light_true_noscale_r2",
    # (b) 40 mm T (k 0.25, low sample height), 1 kg model: support spheres +-20 mm vs +-4 mm (model only); our pin
    "sup20a": "s3pin/k025_low", "sup20b": "s3pin/k025_low_b",
    "sup4a": "s3pin/k025_low_narrow", "sup4b": "s3pin/k025_low_narrow_b",
    "pin": "s3pin/pin_nominal",
}

def series(d):
    rows = [json.loads(l) for l in open(os.path.join(ROOT, d, "errors.jsonl")) if l.strip()]
    pts, last = [(0.0, 0)], None
    for r in rows:
        g = r["goals_reached"]
        if g != last or r is rows[-1]:
            pts.append((r["sim_t"] / 60.0, g)); last = g
    return pts

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for tag, d in RUNS.items():
        pts = series(d)
        s = json.load(open(os.path.join(ROOT, d, "summary.json")))
        assert pts[-1][1] == s["goals_reached"], (d, pts[-1], s["goals_reached"])
        with open(os.path.join(OUT, f"pa_{tag}.dat"), "w") as f:
            f.write("t goals\n")
            prev = 0
            for t, g in pts:  # step plot: hold previous value until t
                f.write(f"{t:.3f} {prev}\n{t:.3f} {g}\n"); prev = g
        print(f"{tag:10s} {d:40s} goals {pts[-1][1]:3d}  end {pts[-1][0]:.1f} min  exit {s['exit'][:40]}")
