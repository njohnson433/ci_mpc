"""-> lines 'OFFTABLE unit|arm k/n' and 'PAUSE <unit>|<launch idx,...>' for (unit, arm) over 5 % off_table (n >= 20)."""
import json, os, sys
sys.path.insert(0, os.path.expanduser("~/wt_vecenv/scripts/h1"))
sys.path.insert(0, os.path.expanduser("~/wt_vecenv/ci_mpc_planner"))
import select_h1 as SEL  # noqa: E402
T = json.load(open(sys.argv[1]))["table"]
P = json.load(open(sys.argv[2]))
held = set(open(sys.argv[3]).read().split("\n")) if os.path.exists(sys.argv[3]) else set()
for k, v in sorted(T.items()):
    if v["off_table"]:
        print(f"OFFTABLE {k} {v['off_table']}/{v['attempts']} (target {v['target_off']}, non-target {v.get('nontarget_off', 0)}, NaN {v.get('off_nan', 0)})")
# user 12-13: T (pa_T) pauses only if an arm's off_table rate passes 20 %, a non-target body goes off the table, or an
# off_table attempt does not end cleanly (NaN here; stalls / crashes are caught by the task-crash hold in the monitor);
# every other unit: > 5 % (judged from >= 20 attempts)


def trip(u, v):
    if u == "pa_T":
        return (v["attempts"] >= 20 and v["off_table"] > 0.20 * v["attempts"]) or v.get("nontarget_off", 0) > 0 \
            or v.get("off_nan", 0) > 0
    return v["attempts"] >= 20 and v["off_table"] > 0.05 * v["attempts"]


bad = sorted({k.split("|")[0] for k, v in T.items() if trip(k.split("|")[0], v)} - held)


def unit(L):
    u = SEL.unit_of(L["jobs"][0]["config"])
    return u[0] if u[1] is None else f"{u[0]} {u[1]:g} g"


for b in bad:
    print(f"PAUSE {b}|{','.join(str(i) for i, L in enumerate(P['launches']) if unit(L) == b)}")
