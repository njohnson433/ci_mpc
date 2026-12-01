"""(2026-12-01) our Q x100 (w_Q 8000 / w_Q_pos 5000) vs Push Anything's (80 / 50) at logged robot states:
planned tip motion toward the goal, planned vs exact pin motion, does the planned tip reach the REAL pin."""
import sys, os, json, numpy as np
P_=sys.argv[1]; MULTI=int(sys.argv[2]) if len(sys.argv)>2 else 0; ALL=int(sys.argv[3]) if len(sys.argv)>3 else 0
os.environ.setdefault("EE_CONTACTS","nearest")
sys.argv=[sys.argv[0], P_, "0.5", "0"]
exec(open(os.path.join(os.path.dirname(__file__), 'multi_forces.py')).read().split("tot={}")[0])
def gapp(pt, pose): return 1e3*(min(near_pt(np.asarray(pt[:2]),Q)[0] for Q in DC.pin_polys(tuple(pose)))-0.00306)
D_=[json.loads(l) for l in open(f"{P_}/dash.jsonl")]
PL=[d['data'] for d in D_ if d['type']=='plan' and d['data']['mode']=='c3']
S_=PL if ALL else sel
S_=S_[::max(1,len(S_)//8)][:8]
agg={}
for d in S_:
    o=np.array(d['obj'][0]); e=np.array(d['ee'][0]); nb=others[np.argmin(np.linalg.norm(others[:,:2]-o[:2],axis=1))]
    row=[]
    for wq,wqp in ((8000.0,5000.0),(80.0,50.0)):
        c,geo=make(); c.cp.w_Q=wq; c.cp.w_Q_pos=wqp; c.cp.sample_objects="primary"; c.reset_goal(g[:2], g[2])
        x=np.zeros(NX+13*MULTI); x[IQ]=quat_yaw(o[2]); x[IPO]=[o[0],o[1],geo.h]; x[IPE]=[e[0],e[1],0.008]
        if MULTI: x[NX:NX+4]=quat_yaw(nb[2]); x[NX+4:NX+7]=[nb[0],nb[1],geo.h]; c.set_extras([geo])
        xg=c._goal_state(x); Q,Rm=c._costs(x,xg); cost,plan=c._evaluate(x,Q,Rm,xg)
        X=np.asarray(plan["X"]); u=(g[:2]-o[:2]); u/=np.linalg.norm(u)
        L_=c.fac.build(x); Xe,_=lcs_rollout(L_,x,np.asarray(plan["U"]),None)
        tip=1e3*(X[-1,0:2]-X[0,0:2])@u; tip3=1e3*np.linalg.norm(X[3,0:2]-X[0,0:2])
        reach=min(gapp(X[k,0:3],o) for k in range(1,len(X)))
        pin=1e3*(X[-1,7:9]-X[0,7:9])@u; ex=1e3*(Xe[-1,7:9]-Xe[0,7:9])@u
        row.append(f"Q {wq:5.0f}: tip->goal {tip:+6.1f} (knots 0-3 {tip3:4.1f}) mm, min gap to REAL pin {reach:5.1f}, pin plan {pin:+5.1f} exact {ex:+4.1f}")
        agg.setdefault(wq,[]).append((tip, reach<1.0, pin, ex))
    print(f"gap {gapp(e,o):5.1f} | " + " | ".join(row))
for wq,v in agg.items():
    v=np.array(v,float); print(f"SUMMARY Q {wq:.0f}: tip->goal p50 {np.median(v[:,0]):+.1f} mm, plans reaching the real pin {100*v[:,1].mean():.0f}%, pin plan p50 {np.median(v[:,2]):+.1f} / exact {np.median(v[:,3]):+.1f} mm")
