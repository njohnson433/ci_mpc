"""(2026-12-01) PA + s with the tool-only lock (PA) vs the lock on all contacts, at logged robot C3 states: does the
planned tip go to the TRACKED pin, does the plan then push (planned tip / pin along the goal), exact pin motion."""
import sys, os, json, numpy as np
P_=sys.argv[1]; MULTI=int(sys.argv[2]) if len(sys.argv)>2 else 0
os.environ.setdefault("EE_CONTACTS","nearest"); os.environ["PA_PARAMS"]="1"
sys.argv=[sys.argv[0], P_, "0.5", "0"]
exec(open(os.path.join(os.path.dirname(__file__), 'multi_forces.py')).read().split("tot={}")[0])
def gq(pt,pose): return 1e3*(min(near_pt(np.asarray(pt[:2]),Q)[0] for Q in DC.pin_polys(tuple(pose)))-0.00306)
D_=[json.loads(l) for l in open(f"{P_}/dash.jsonl")]
PL=[d['data'] for d in D_ if d['type']=='plan' and d['data']['mode']=='c3']
PL=PL[::max(1,len(PL)//12)][:12]
agg={}
for d in PL:
    o=np.array(d['obj'][0]); e=np.array(d['ee'][0]); nb=others[np.argmin(np.linalg.norm(others[:,:2]-o[:2],axis=1))]
    g0=gq(e,o); row=[]
    for lock in (0,3):
        c,geo=make(); c.c3.o.final_lock_all=(lock==1); c.c3.o.final_lock_oo=(lock==2); c.c3.o.seed_gaps=(lock==3); c.c3.o.seed_gaps_kinds=("oo","obs"); c.reset_goal(g[:2], g[2])
        x=np.zeros(NX+13*MULTI); x[IQ]=quat_yaw(o[2]); x[IPO]=[o[0],o[1],geo.h]; x[IPE]=[e[0],e[1],0.008]
        if MULTI: x[NX:NX+4]=quat_yaw(nb[2]); x[NX+4:NX+7]=[nb[0],nb[1],geo.h]; c.set_extras([geo])
        xg=c._goal_state(x); Q,Rm=c._costs(x,xg); cost,plan=c._evaluate(x,Q,Rm,xg)
        X=np.asarray(plan["X"]); u=(g[:2]-o[:2]); u/=np.linalg.norm(u)
        L_=c.fac.build(x); Xe,_=lcs_rollout(L_,x,np.asarray(plan["U"]),None)
        reach=min(gq(X[k,0:3],o) for k in range(1,len(X)))
        j1=1e3*np.linalg.norm(X[1,7:9]-X[0,7:9]); tip=1e3*(X[-1,0:2]-X[0,0:2])@u; pin=1e3*(X[-1,7:9]-X[0,7:9])@u; ex=1e3*(Xe[-1,7:9]-Xe[0,7:9])@u
        row.append(f"{['tool','all ','oo  ','seedoo'][lock]}: knot1 jump {j1:4.1f}, tip->goal {tip:+5.1f}, reaches REAL pin {reach:5.1f} mm, pin plan {pin:+5.1f} exact {ex:+4.1f}")
        agg.setdefault(lock,[]).append((g0, j1, tip, reach<1.0, pin, ex))
    print(f"gap {g0:5.1f} | " + " | ".join(row))
for lock,v in agg.items():
    v=np.array(v,float); far=v[:,0]>=3; near=v[:,0]<3
    for nm,m in (("tip >= 3 mm away",far),("tip at the pin",near)):
        if m.sum(): print(f"SUMMARY lock {['tool','all','tool+oo','seed_oo'][lock]} {nm} (n {m.sum()}): knot1 jump {np.median(v[m,1]):.1f} mm, tip->goal {np.median(v[m,2]):+.1f}, reach real pin {100*v[m,3].mean():.0f}%, pin plan {np.median(v[m,4]):+.1f} / exact {np.median(v[m,5]):+.1f} mm")
