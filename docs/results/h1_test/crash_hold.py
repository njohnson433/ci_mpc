"""args: plan.json 'jobid_idx ...' -> 'HOLDOBJ <object>|<launch idx,...>' per object with a crashed task
(object = the launch's object; all cube masses together)."""
import json, sys
P = json.load(open(sys.argv[1]))
obj = lambda L: (L["jobs"][0]["config"].split("_", 2)[-1].split("__")[0] if L["jobs"][0]["config"].startswith("OS_") else "pin")  # noqa: E731
objs = {obj(P["launches"][int(t.split("_")[1])]) for t in sys.argv[2].split() if "_" in t}
for o in sorted(objs):
    print(f"HOLDOBJ {o}|{','.join(str(i) for i, L in enumerate(P['launches']) if obj(L) == o)}")
