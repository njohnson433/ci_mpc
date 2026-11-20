#!/usr/bin/env python3
"""Tracked pin list at push end (push_N/pins_after.json) vs the scan that directly followed (assignment match, so track
swaps show): pushed-pin xy/yaw error, worst pin, and which in-push signals predict it. Run from ~/ci_mpc_runs/real/mpc_free."""
import json,glob,os,numpy as np
from scipy.optimize import linear_sum_assignment
def P(p): return np.array(p["pose"] if isinstance(p,dict) else p,float)
out=[]
for run in sorted(glob.glob("pinpush_1[0-5]*")):
    ev=[]
    for d in glob.glob(run+"/push_*"):
        if os.path.exists(d+"/pins_after.json"): ev.append((os.path.getmtime(d+"/pins_after.json"),"push",d))
    for d in glob.glob(run+"/scan_*"):
        f=d+"/pinsee/pins.json"
        if os.path.exists(f): ev.append((os.path.getmtime(f),"scan",d))
    ev.sort()
    for i,(t,k,d) in enumerate(ev):
        if k!="push" or i+1>=len(ev) or ev[i+1][1]!="scan": continue
        A=json.load(open(d+"/pins_after.json")); S=np.array([P(p) for p in json.load(open(ev[i+1][2]+"/pinsee/pins.json"))["pins"]])
        T=np.array([P(p) for p in A["pins"]]); sig=[p.get("sigma_mm") for p in A["pins"]]
        why=str(A.get("why",""))[:60]
        if len(T)!=len(S): out.append((d.replace("pinpush_",""),None,None,None,len(T),len(S),"",why,None)); continue
        C=np.linalg.norm(T[:,None,:2]-S[None,:,:2],axis=2); r,c=linear_sum_assignment(C)
        s=json.load(open(d+"/summary.json")); pi=s["declutter"]["pin"]; stop=(s.get("stop") or {}).get("reason")
        e=1e3*C[r,c]; j=list(r).index(pi)
        dy=lambda a,b: abs(((a-b+np.pi/2)%np.pi)-np.pi/2)
        ey=np.degrees(dy(T[pi,2],S[c[j],2]))
        out.append((d.replace("pinpush_",""),e[j],ey,e.max(),len(T),len(S),stop,why,sig[pi]))
print("push            pushed_err  yaw_err   max_any   sigma_used  stop        why")
for o in sorted(out,key=lambda o:-(o[1] if o[1] is not None else 99)):
    if o[1] is None: print(f"{o[0]:15s} count mismatch {o[4]} vs {o[5]}  {o[7]}"); continue
    print(f"{o[0]:15s} {o[1]:5.1f} mm  {o[2]:5.1f} deg  {o[3]:5.1f} mm  {str(o[8]):6s}  {str(o[6]):10s} {o[7]}")
L=[o for o in out if o[1] is not None]
v=np.array([o[1] for o in L]); y=np.array([o[2] for o in L])
print(f"\n{len(v)} pushes: pushed-pin xy err RMS {np.sqrt((v**2).mean()):.1f} mm, p90 {np.percentile(v,90):.1f}, max {v.max():.1f}; yaw RMS {np.sqrt((y**2).mean()):.1f} deg, max {y.max():.1f}")
tch=[o for o in L if o[6]=="neighbour"]
if tch: tv=np.array([o[1] for o in tch]); print(f"neighbour-stop ends ({len(tch)}): RMS {np.sqrt((tv**2).mean()):.1f} mm, max {tv.max():.1f}")
ot=[o for o in L if o[6]!="neighbour"]; tv=np.array([o[1] for o in ot]); print(f"other ends ({len(ot)}): RMS {np.sqrt((tv**2).mean()):.1f} mm, max {tv.max():.1f}")
print("\n-- in-push signals vs pushed-pin error --")
X=[]
for o in L:
    f="pinpush_"+o[0]+"/pin_tracks.jsonl"
    if not os.path.exists(f): continue
    R=[json.loads(l) for l in open(f)]
    tl=R[-1]["t"]; Lr=[r for r in R if r["t"]>tl-3]
    two=[r for r in Lr if r.get("n_cams")==2 and len(r["per"])==2]
    dis=np.array([1e3*np.linalg.norm(np.array(r["per"][0][:2])-np.array(r["per"][1][:2])) for r in two]) if two else np.array([0.])
    xy=np.array([r["xy"] for r in R]); st=1e3*np.linalg.norm(np.diff(xy,axis=0),axis=1)
    X.append((o[1], np.median(dis), np.mean([r["n_cams"]==1 for r in Lr]), st.max(), float(o[6]=="neighbour"), float(o[3]>8)))
X=np.array(X)
for j,n in [(1,"cam disagreement last 3 s"),(2,"one-camera share last 3 s"),(3,"max track step"),(4,"ended in neighbour contact")]:
    print(f"{n:28s} corr {np.corrcoef(X[:,j],X[:,0])[0,1]:+.2f}")
