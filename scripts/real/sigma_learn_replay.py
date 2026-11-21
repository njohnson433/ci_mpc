#!/usr/bin/env python3
"""Causal replay of the online perception error model (pin_update.py --learn) on recorded runs: per push the rescan
decision with fixed vs learned sigmas, a learning step at each scan that directly follows a push (same run only).
  cd ~/ci_mpc_runs/real/mpc_free; sigma_learn_replay.py OUT_DIR"""
import json,glob,os,subprocess,sys,re
S=sys.argv[1]; PU=os.path.expanduser("~/franka_ros2_ws/src/ci_mpc/scripts/real/pin_update.py")
M=S+"/model.json"
ev=[]
for run in sorted(glob.glob("pinpush_1[0-5]*")):
    for d in glob.glob(run+"/push_*"):
        if os.path.exists(d+"/summary.json") and os.path.exists(d+"/pins_after.json"): ev.append((os.path.getmtime(d+"/pins_after.json"),"push",d))
    for d in glob.glob(run+"/scan_*"):
        if os.path.exists(d+"/pinsee/pins.json"): ev.append((os.path.getmtime(d+"/pinsee/pins.json"),"scan",d))
ev.sort(key=lambda e:(e[2].split("/")[0] if False else 0, e[0]))
last=None; prev_run=None; tot={"fixed":0,"learned":0,"n":0}; rows=[]
for t,k,d in ev:
    run=d.split("/")[0]
    if run!=prev_run: last=None; prev_run=run          # never pair across runs (the live loop resets per run)
    if k=="scan":
        if last:
            r=subprocess.run([sys.executable,PU,"--learn","--pins",last,"--scan",d+"/pinsee/pins.json"],capture_output=True,text=True,env=dict(os.environ,PIN_SIGMA_MODEL=M))
            print("   ", r.stdout.strip()[:150])
        last=None; continue
    last=None                      # only the push RIGHT before a scan is learned from
    s=json.load(open(d+"/summary.json")); src=s.get("pin_source")
    if not src or not os.path.exists(src) or "declutter" not in s: continue
    res={}
    for mode in ("fixed","learned"):
        out=f"{S}/{d.replace('/','_')}_{mode}.json"
        env=dict(os.environ,PIN_SIGMA_MODEL=M,DECLUTTER_LEARN_SIGMA="1" if mode=="learned" else "0")
        r=subprocess.run([sys.executable,PU,"--pins",src,"--push",d,"--out",out],capture_output=True,text=True,env=env)
        m=re.search(r"(RESCAN|no rescan needed).*?by ([0-9.]+)",r.stdout); res[mode]=(r.returncode==1, m.group(2) if m else "hard")
        if mode=="learned": last=out
    tot["n"]+=1; tot["fixed"]+=res["fixed"][0]; tot["learned"]+=res["learned"][0]
    if res["fixed"][0]!=res["learned"][0]: print(f"{d}: fixed {'RESCAN' if res['fixed'][0] else 'no'} ({res['fixed'][1]}) -> learned {'RESCAN' if res['learned'][0] else 'no'} ({res['learned'][1]})")
print(f"\n{tot['n']} pushes replayed: rescan after {tot['fixed']} (fixed sigmas) vs {tot['learned']} (learned)")
m=json.load(open(M)); print({k:(v['n'],v['errs']) for k,v in m['situations'].items()})
