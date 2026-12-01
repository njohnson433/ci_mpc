"""(2026-12-01) pinpush_1147: rank a candidate BEHIND the pin (push line) vs IN FRONT (mirror) at logged states with the
robot's multi config (ee_contacts nearest, extra_stay 1, fixed s, ADMM 16): cost_roll (candidate ranking), plan pin travel,
exact LCP pin travel. Usage: front_vs_behind.py PUSH_DIR [multi 0/1]"""
import sys, os, json, math, numpy as np
sys.argv += [] ; P_=sys.argv[1]; MULTI=int(sys.argv[2]) if len(sys.argv)>2 else 1
os.environ.setdefault("EE_CONTACTS","nearest")
sys.argv=[sys.argv[0], P_, "0.5", "0"]
exec(open(os.path.join(os.path.dirname(__file__), 'multi_forces.py')).read().split("tot={}")[0])
D_=[json.loads(l) for l in open(f"{P_}/dash.jsonl")]
PL=[d['data'] for d in D_ if d['type']=='plan' and d['data']['mode']=='c3']
for d in PL[::max(1,len(PL)//8)][:8]:
    o=np.array(d['obj'][0]); nb=others[np.argmin(np.linalg.norm(others[:,:2]-o[:2],axis=1))]
    u=(g[:2]-o[:2]); u/=np.linalg.norm(u)
    res=[]
    for name,sgn in (("behind",-1),("front",+1)):
        # walk from the pin centre along +-u until the tool surface is buffer (10 mm) from the outline
        r=0.0
        while r<0.1:
            pt=o[:2]+sgn*r*u
            if near_pt(pt, min(DC.pin_polys(tuple(o)), key=lambda Q: near_pt(pt,Q)[0]))[0] >= 0.00306+0.010: break
            r+=0.0005
        c,geo=make(); c.cp.extra_stay=1.0; c.cp.sample_objects="primary"; c.reset_goal(g[:2], g[2])
        x=np.zeros(NX+13*MULTI); x[IQ]=quat_yaw(o[2]); x[IPO]=[o[0],o[1],geo.h]; x[IPE]=[pt[0],pt[1],0.008]
        if MULTI: x[NX:NX+4]=quat_yaw(nb[2]); x[NX+4:NX+7]=[nb[0],nb[1],geo.h]; c.set_extras([geo])
        xg=c._goal_state(x); Q,Rm=c._costs(x,xg); cost,plan=c._evaluate(x,Q,Rm,xg)
        X=np.asarray(plan["X"]); L_=c.fac.build(x); Xe,_=lcs_rollout(L_,x,np.asarray(plan["U"]),None)
        res.append(f"{name}: cost_roll {cost:8.0f} plan pin {1e3*(X[-1,7:9]-X[0,7:9])@u:+5.1f} exact {1e3*(Xe[-1,7:9]-Xe[0,7:9])@u:+4.1f} tip {1e3*(X[-1,0:2]-X[0,0:2])@u:+5.1f} mm")
    print(" | ".join(res))
