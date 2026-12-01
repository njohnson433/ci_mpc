"""(2026-12-01) cost_roll (candidate ranking) broken down by state block for a candidate 10 mm BEHIND vs IN FRONT of the
pin at logged robot states (PA + s; SWITCH_FRAC env = position/pose switch at that fraction of the object size)."""
import sys, os, json, numpy as np
P_=sys.argv[1]; MULTI=0
os.environ.setdefault("EE_CONTACTS","nearest"); os.environ["PA_PARAMS"]="1"
sys.argv=[sys.argv[0], P_, "0.5", "0"]
exec(open(os.path.join(os.path.dirname(__file__), 'multi_forces.py')).read().split("tot={}")[0])
from ci_mpc_planner.c3plus.c3plus import solve_lcp
from ci_mpc_planner.c3plus.lcs import IVE
BL={"quat":slice(3,7),"pin xy":slice(7,9),"pin z":slice(9,10),"pin w":slice(13,16),"pin v":slice(16,19)}
def breakdown(c, x0, plan, Q, xg):
    cp=c.cp; L=c.fac_fine.build(x0); Qo=Q.copy(); Qo[0:3,0:3]=0; Qo[10:13,10:13]=0
    Xp,Up=plan["X_full"],plan["U_full"]; kp,kd=np.array(cp.kp_roll),np.array(cp.kd_roll); x=Xp[0].copy()
    out={k:0.0 for k in BL}; xs=xg if np.ndim(xg)==1 else xg[0]
    e=x-xs
    for k,sl in BL.items(): out[k]+=float(e[sl]@Qo[sl,sl]@e[sl])
    for i in range(len(Up)):
        for j in range(cp.roll_resolution):
            u=kp*(Xp[i][IPE]-x[IPE])+kd*(Xp[i][IVE]-x[IVE])+Up[i]
            lam=solve_lcp(L.F,L.E@x+L.H@u+L.c); x=L.A@x+L.B@u+L.D@lam+L.d
        xgi=xg if np.ndim(xg)==1 else xg[min(i+1,len(xg)-1)]; e=x-xgi
        for k,sl in BL.items(): out[k]+=float(e[sl]@Qo[sl,sl]@e[sl])
    out["pin moved mm"]=1e3*np.linalg.norm(x[IPO][:2]-x0[IPO][:2]); out["pin z mm"]=1e3*(x[IPO][2]-x0[IPO][2])
    return out
D_=[json.loads(l) for l in open(f"{P_}/dash.jsonl")]
PL=[d['data'] for d in D_ if d['type']=='plan' and d['data']['mode']=='c3']
for d in PL[::max(1,len(PL)//4)][:4]:
    o=np.array(d['obj'][0]); u=(g[:2]-o[:2]); u/=np.linalg.norm(u)
    for name,sgn in (("behind",-1),("front",+1)):
        r=0.0
        while r<0.1:
            pt=o[:2]+sgn*r*u
            if near_pt(pt, min(DC.pin_polys(tuple(o)), key=lambda Q_: near_pt(pt,Q_)[0]))[0] >= 0.00306+0.010: break
            r+=0.0005
        c,geo=make(); c.reset_goal(g[:2], g[2])
        x=np.zeros(NX); x[IQ]=quat_yaw(o[2]); x[IPO]=[o[0],o[1],geo.h]; x[IPE]=[pt[0],pt[1],0.008]
        xg=c._goal_state(x); Q,Rm=c._costs(x,xg); cost,plan=c._evaluate(x,Q,Rm,xg)
        b=breakdown(c,x,plan,Q,xg)
        print(f"{name:6s} cost_roll {cost:7.0f} crossed {c.crossed} | " + ", ".join(f"{k} {v:.0f}" if 'mm' not in k else f"{k} {v:+.2f}" for k,v in b.items()))
    print()
