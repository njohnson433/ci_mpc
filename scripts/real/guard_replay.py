#!/usr/bin/env python3
"""Replay the declutter neighbour guard on recorded pushes (pin_tracks.jsonl + summary others + pin_source sigmas):
fixed 1.5 mm vs sigma-based k*sqrt(s_track^2 + s_neighbour^2). Run from ~/ci_mpc_runs/real/mpc_free (2026-11-20)."""
import json,glob,os,sys,numpy as np
sys.path.insert(0,os.path.expanduser("~/franka_ros2_ws/src/ci_mpc/ci_mpc_planner"))
from ci_mpc_planner import declutter as DC
ST=0.0007
def sig_of(p):
    if p.get("sigma_mm") is not None: return 1e-3*p["sigma_mm"]
    return max(0.001, 0.5e-3*p.get("spread_mm",0.0))
rows=[]
for d in sorted(glob.glob("pinpush_1[0-5]*/push_*")):
    f=d+"/pin_tracks.jsonl"; sf=d+"/summary.json"
    if not (os.path.exists(f) and os.path.exists(sf)): continue
    s=json.load(open(sf)); R=[json.loads(l) for l in open(f)]
    oth=[np.array(o,float) for o in s.get("others",[])]
    if len(R)<5 or not oth: continue
    src=s.get("pin_source"); pl=json.load(open(src))["pins"] if src and os.path.exists(src) else None
    if pl:
        P=[np.array(p["pose"],float) for p in pl]
        sn=[]
        for o in oth:
            j=int(np.argmin([np.linalg.norm(o[:2]-q[:2]) for q in P])); sn.append(sig_of(pl[j]))
    else: sn=[0.001]*len(oth)
    gaps=[];nidx=[]
    for r in R:
        pose=np.array([r["xy"][0],r["xy"][1],r["yaw"]])
        ds=[DC.min_pin_dist(0,[pose,o]) for o in oth]; k=int(np.argmin(ds)); gaps.append(ds[k]); nidx.append(k)
    gaps=np.array(gaps); g0=gaps[0]; T=np.array([r["t"] for r in R])-R[0]["t"]
    def first(lims):
        i=np.where(gaps<lims)[0]; return None if len(i)==0 else i[0]
    old=first(np.full(len(gaps),min(0.0015,g0-0.001)))
    res={"old":old}
    for kk in (1.0,2.0):
        sg=np.array([np.hypot(ST,sn[k]) for k in nidx]); lim=kk*sg
        lim=np.where(g0<lim, g0-sg, lim)     # starts inside the band: must close one more sigma
        res[f"k{kk:g}"]=first(lim)
    stop=(s.get("stop") or {}).get("reason")
    rows.append((d.replace("pinpush_",""),stop,1e3*g0,res,T,1e3*gaps,[1e3*x for x in sn]))
def tt(i,T): return "-" if i is None else f"{T[i]:.1f}s"
print(f"{len(rows)} pushes replayed")
for key in ("old","k1","k2"):
    n=sum(r[3][key] is not None for r in rows); print(f"  {key}: trips on {n}")
print("\npush           real_stop   start_gap  old     k=1     k=2    sigma_nbr(nearest)  min_gap")
for r in rows:
    if r[1]=="neighbour" or any(r[3][k] is not None for k in r[3]):
        i=r[3]["k1"] if r[3]["k1"] is not None else int(np.argmin(r[5]))
        print(f"{r[0]:14s} {str(r[1]):10s} {r[2]:5.1f} mm  {tt(r[3]['old'],r[4]):7s} {tt(r[3]['k1'],r[4]):7s} {tt(r[3]['k2'],r[4]):7s} {min(r[6]):4.1f}-{max(r[6]):4.1f} mm  {r[5].min():5.1f} mm")
