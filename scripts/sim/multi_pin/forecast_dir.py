"""(2026-12-01) direction of the C3+ forecast pin (knot 1 and horizon) vs the goal at logged robot states, pose vs position
phase (SWITCH_FRAC env), PA + s, multi (arg 2 = 1) or single."""
import sys, os, json, numpy as np
P_=sys.argv[1]; MULTI=int(sys.argv[2]) if len(sys.argv)>2 else 1
os.environ.setdefault("EE_CONTACTS","nearest"); os.environ["PA_PARAMS"]="1"; os.environ.setdefault("STAY","1")
sys.argv=[sys.argv[0], P_, "0.5", "0"]
exec(open(os.path.join(os.path.dirname(__file__), 'multi_forces.py')).read().split("tot={}")[0])
def gq(pt,pose): return 1e3*(min(near_pt(np.asarray(pt[:2]),Q)[0] for Q in DC.pin_polys(tuple(pose)))-0.00304)
D_=[json.loads(l) for l in open(f"{P_}/dash.jsonl")]
PL=[d['data'] for d in D_ if d['type']=='plan' and d['data']['mode']=='c3']; PL=PL[::max(1,len(PL)//10)][:10]
R=[]
for d in PL:
    o=np.array(d['obj'][0]); e=np.array(d['ee'][0]); nb=others[np.argmin(np.linalg.norm(others[:,:2]-o[:2],axis=1))]
    c,geo=make(); c.cp.sample_objects="primary"; c.reset_goal(g[:2], g[2])
    x=np.zeros(NX+13*MULTI); x[IQ]=quat_yaw(o[2]); x[IPO]=[o[0],o[1],geo.h]; x[IPE]=[e[0],e[1],0.008]
    if MULTI: x[NX:NX+4]=quat_yaw(nb[2]); x[NX+4:NX+7]=[nb[0],nb[1],geo.h]; c.set_extras([geo])
    xg=c._goal_state(x); Q,Rm=c._costs(x,xg); cost,plan=c._evaluate(x,Q,Rm,xg)
    X=np.asarray(plan["X"]); u=(g[:2]-o[:2]); u/=np.linalg.norm(u)
    d1=X[1,7:9]-X[0,7:9]; dN=X[-1,7:9]-X[0,7:9]; cs=lambda a: float(a@u/max(np.linalg.norm(a),1e-9))
    yaw=[np.degrees(2*np.arctan2(X[k,6],X[k,3])) for k in (0,-1)]
    vnb=nb[:2]-o[:2]; vnb=vnb/np.linalg.norm(vnb); cnb=float(d1@vnb/max(np.linalg.norm(d1),1e-9)); vt=e[:2]-o[:2]; vt=vt/np.linalg.norm(vt); ctp=float(d1@vt/max(np.linalg.norm(d1),1e-9))
    R.append((1e3*np.linalg.norm(d1), cs(d1), 1e3*np.linalg.norm(dN), cs(dN), 1e3*(X[-1,0:2]-X[0,0:2])@u, yaw[1]-yaw[0], c.crossed, min(gq(X[k,0:3],o) for k in range(1,len(X)))<1, cnb, ctp, float(vnb@u), 1e3*DC.min_pin_dist(0,[tuple(o),tuple(nb)])))
R=np.array(R,dtype=float)
print(f"pose phase {100*R[:,6].mean():.0f}% | forecast knot1 {np.median(R[:,0]):.1f} mm cos(goal) {np.median(R[:,1]):+.2f} | horizon {np.median(R[:,2]):.1f} mm cos(goal) {np.median(R[:,3]):+.2f} | planned yaw change {np.median(R[:,5]):+.1f} deg | tip->goal {np.median(R[:,4]):+.1f} mm | reach real pin {100*R[:,7].mean():.0f}%")
print(f"  knot-1 forecast toward the NEIGHBOUR cos p50 {np.median(R[:,8]):+.2f}, toward the TIP cos {np.median(R[:,9]):+.2f}; neighbour direction vs goal cos {np.median(R[:,10]):+.2f}, pin-neighbour gap {np.median(R[:,11]):.1f} mm")
