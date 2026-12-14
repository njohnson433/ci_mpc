"""off_table classification per attempt (user 12-13: parts that leave the table count as failures, own failure type).
An attempt is off_table if any body (target or neighbour) first drops > 50 mm below its start height inside the
attempt's sim-time window (previous attempt's end, this attempt's end]; sim start of an attempt = sim_t_plan of its
first C3 cycle (cycles.csv), end = start + clock_end. Already-fallen bodies are not counted again. No controller change:
eval-side only. Also flags NaN poses.

    python3 off_table.py RUNS_DIR... [--json out.json] [--quiet]
"""
import argparse, csv, glob, json, os, sys
from collections import defaultdict
import numpy as np

sys.path.insert(0, os.path.expanduser("~/wt_vecenv/scripts/h1"))
sys.path.insert(0, os.path.expanduser("~/wt_vecenv/ci_mpc_planner"))
import select_h1 as SEL  # noqa: E402

DROP = 0.05


def run_attempts(d):
    A = list(csv.DictReader(open(os.path.join(d, "attempts.csv"))))
    start = {}
    cf = os.path.join(d, "cycles.csv")
    if os.path.exists(cf):
        for r in csv.DictReader(open(cf)):
            a = r["attempt_id"]
            if a not in start:
                start[a] = float(r["sim_t_plan"]) - float(r["clock_start"])
    p = np.load(os.path.join(d, "traj.npz"))
    t, P = p["t"], p["pins"]
    nan = bool(np.isnan(P).any())
    z = np.where(np.isnan(P[:, :, 2]), np.inf, P[:, :, 2])
    dz = z - P[0, :, 2]
    first = {}
    for b in range(P.shape[1]):
        k = np.nonzero(dz[:, b] < -DROP)[0]
        if len(k):
            first[b] = float(t[k[0]])
    out, prev_end = [], -1.0
    for r in sorted(A, key=lambda r: int(r["attempt_idx"])):
        a = r["attempt_id"]
        s = start.get(a)
        end = s + float(r["clock_end"]) if s is not None else (float(t[-1]) if r is A[-1] else None)
        if end is None:
            end = prev_end
        fell = [b for b, tb in first.items() if prev_end < tb <= end]
        tgt = int(r["target_id"])
        out.append(dict(attempt_id=a, attempt_idx=int(r["attempt_idx"]), first_goal=r["first_goal"] == "True",
                        success=r["success"] == "True", end_reason=r["end_reason"], off_table=bool(fell),
                        off_bodies=fell, target_off=tgt in fell, target_id=tgt, t_window=(prev_end, end)))
        prev_end = end
    late = [b for b, tb in first.items() if tb > prev_end]
    return out, nan, late


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--json", default="")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    tab = defaultdict(lambda: [0, 0, 0, 0, 0])     # (unit, arm) -> attempts, off_table, target off, non-target off, off+NaN
    rows = []
    for root in a.roots:
        for d in sorted(glob.glob(os.path.join(root, "*", "s*"))):
            if not os.path.exists(os.path.join(d, "summary.json")):
                continue
            cfg = d.split(os.sep)[-2]
            u = SEL.unit_of(cfg)
            unit = (u[0] if u[1] is None else f"{u[0]} {u[1]:g} g") if u else cfg
            arm = u[2] if u else "?"
            try:
                at, nan, late = run_attempts(d)
            except Exception as e:  # noqa: BLE001
                print(f"ERROR {d}: {type(e).__name__}: {e}")
                continue
            for x in at:
                tab[(unit, arm)][0] += 1
                tab[(unit, arm)][1] += x["off_table"]
                tab[(unit, arm)][2] += x["target_off"]
                tab[(unit, arm)][3] += any(b != x["target_id"] for b in x["off_bodies"])
                tab[(unit, arm)][4] += bool(x["off_table"] and nan)
                rows.append(dict(run=d, unit=unit, arm=arm, nan=nan, **x))
                if x["off_table"] and not a.quiet:
                    print(f"OFF_TABLE {cfg}/{d.split(os.sep)[-1]} {x['attempt_id']} bodies {x['off_bodies']} target "
                          f"{x['target_off']} success {x['success']} end {x['end_reason']}")
            if nan:
                print(f"NAN pose in {d}")
            if late:
                print(f"fall after the last attempt end in {d}: bodies {late}")
    print(f"{'unit':12s} {'arm':8s} attempts off_table (target)  rate")
    for (u, v), (n, k, kt, kn, kz) in sorted(tab.items()):
        print(f"{u:12s} {v:8s} {n:8d} {k:9d} ({kt:3d})  {k / max(n, 1):.3f}")
    if a.json:
        json.dump(dict(table={f"{u}|{v}": dict(attempts=n, off_table=k, target_off=kt, nontarget_off=kn, off_nan=kz)
                              for (u, v), (n, k, kt, kn, kz) in tab.items()},
                       rows=rows), open(a.json, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
