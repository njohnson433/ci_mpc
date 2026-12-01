"""(2026-12-01) which contact pair moves the pushed pin in knot 0 of the multi-object plan (PA + s, tool-only lock), at
logged robot states: per pair kind, the pin velocity change along the goal and toward the tip [mm/s]."""
import sys, os, json, numpy as np
P_=sys.argv[1]
os.environ.setdefault("EE_CONTACTS","nearest"); os.environ["PA_PARAMS"]="1"; os.environ.setdefault("STAY","1")
sys.argv=[sys.argv[0], P_, "0.5", "0"]
exec(open(os.path.join(os.path.dirname(__file__), 'multi_forces.py')).read().split("tot={}")[0])
D_=[json.loads(l) for l in open(f"{P_}/dash.jsonl")]
PL=[d['data'] for d in D_ if d['type']=='plan' and d['data']['mode']=='c3']; PL=PL[::max(1,len(PL)//10)][:10]
from collections import defaultdict
tot=defaultdict(list)
for d in PL:
    o=np.array(d['obj'][0]); e=np.array(d['ee'][0]); nb=others[np.argmin(np.linalg.norm(others[:,:2]-o[:2],axis=1))]
    c,geo=make(); c.cp.sample_objects="primary"; c.reset_goal(g[:2], g[2]); c.c3.o.final_lock_oo=bool(int(os.environ.get("LOCKOO","0")))
    x=np.zeros(NX+13); x[IQ]=quat_yaw(o[2]); x[IPO]=[o[0],o[1],geo.h]; x[IPE]=[e[0],e[1],0.008]
    x[NX:NX+4]=quat_yaw(nb[2]); x[NX+4:NX+7]=[nb[0],nb[1],geo.h]; c.set_extras([geo])
    xg=c._goal_state(x); Q,Rm=c._costs(x,xg); cost,plan=c._evaluate(x,Q,Rm,xg)
    L_=c.fac.build(x); Lam=np.asarray(plan["Lam"]); K=np.array(L_.kinds); cts=c.fac.contacts(x)
    u=(g[:2]-o[:2]); u/=np.linalg.norm(u); n=(e[:2]-o[:2]); n/=np.linalg.norm(n)
    for i,kd in enumerate(K):
        a_,b_=cts[i][5:7] if len(cts[i])>5 else ("ee",0)
        key=f"{kd}:{a_}-{b_}"
        dv=1e3*(L_.D[16:18,4*i:4*i+4]@Lam[0][4*i:4*i+4])
        tot[key].append((dv@u, dv@n, 1e3*L_.phi[i]))
    nbg=1e3*DC.min_pin_dist(0,[tuple(o),tuple(nb)])
    tot["_nb_gap"].append((nbg,0,0))
for k,v in sorted(tot.items()):
    v=np.array(v)
    if k=="_nb_gap": print(f"pushed pin - neighbour gap p50 {np.median(v[:,0]):.1f} mm"); continue
    s=v.reshape(-1,3)
    print(f"{k:16s}: pin dv knot 0 along goal {np.median(s[:,0]):+7.1f}, toward tip {np.median(s[:,1]):+7.1f} mm/s (pair gap p50 {np.median(s[:,2]):.1f} mm)")
