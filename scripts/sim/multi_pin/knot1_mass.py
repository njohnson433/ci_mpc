"""(2026-12-01) first-knot pin jump vs planner mass at logged 1147 states (tip ~10 mm from the pin):
planned pin travel in knot 1, planned tip travel, contact with the planned vs real pin, for m 22.6 g / 1 kg."""
import sys, os, json, math, numpy as np
P_=sys.argv[1]; MULTI=int(sys.argv[2]) if len(sys.argv)>2 else 0
os.environ.setdefault("EE_CONTACTS","nearest")
sys.argv=[sys.argv[0], P_, "0.5", "0"]
exec(open(os.path.join(os.path.dirname(__file__), 'multi_forces.py')).read().split("tot={}")[0])
from ci_mpc_planner.c3plus.lcs import ObjectGeometry as OG
def gapp(pt, pose): return 1e3*(min(near_pt(np.asarray(pt[:2]),Q)[0] for Q in DC.pin_polys(tuple(pose)))-0.00306)
for d in sel[:6]:
    o=np.array(d['obj'][0]); e=np.array(d['ee'][0]); nb=others[np.argmin(np.linalg.norm(others[:,:2]-o[:2],axis=1))]
    out=[]
    for m in (0.0226, 1.0):
        c,geo=make()
        c.pp.m_obj=m; c.pp.inertia=None
        geo=OG(make_object("pin",m), c.pp.n_ground); c.geom=geo; c.fac.geom=geo; c.fac_fine.geom=geo
        c.reset_goal(g[:2], g[2])
        x=np.zeros(NX+13*MULTI); x[IQ]=quat_yaw(o[2]); x[IPO]=[o[0],o[1],geo.h]; x[IPE]=[e[0],e[1],0.008]
        if MULTI: x[NX:NX+4]=quat_yaw(nb[2]); x[NX+4:NX+7]=[nb[0],nb[1],geo.h]; c.set_extras([geo])
        xg=c._goal_state(x); Q,Rm=c._costs(x,xg); cost,plan=c._evaluate(x,Q,Rm,xg)
        X=np.asarray(plan["X"]); u=(g[:2]-o[:2]); u/=np.linalg.norm(u)
        tip=X[:,0:3]; po=X[:,7:9]
        j1=1e3*np.linalg.norm(po[1]-po[0]); tipm=1e3*(tip[-1,:2]-tip[0,:2])@u
        yaw=[np.arctan2(2*(X[k,3]*X[k,6]),1-2*X[k,6]**2) for k in range(len(X))]
        cp_=min(gapp(tip[k],(po[k][0],po[k][1],yaw[k])) for k in range(1,len(X))); cr=min(gapp(tip[k],o) for k in range(1,len(X)))
        out.append(f"m {m*1e3:6.1f} g: knot-1 pin jump {j1:4.1f} mm, pin->goal {1e3*(po[-1]-po[0])@u:+5.1f}, tip->goal {tipm:+5.1f} mm, tip-planned pin {cp_:5.1f} / tip-real pin {cr:5.1f}")
    print(f"gap {gapp(e,o):4.1f} | " + " | ".join(out))
