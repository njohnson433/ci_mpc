import sys
exec(open('/home/njohnson/franka_ros2_ws/src/ci_mpc/scripts/sim/multi_pin/multi_forces.py').read().split("tot={}")[0])
def one(d, multi, stay):
    o=np.array(d['obj'][0]); e=np.array(d['ee'][0]); nb=others[np.argmin(np.linalg.norm(others[:,:2]-o[:2],axis=1))]
    c,geo=make(); c.cp.extra_stay=stay; c.cp.sample_objects="primary"; c.reset_goal(g[:2], g[2])
    x=np.zeros(NX+13*multi); x[IQ]=quat_yaw(o[2]); x[IPO]=[o[0],o[1],geo.h]; x[IPE]=[e[0],e[1],0.008]
    if multi: x[NX:NX+4]=quat_yaw(nb[2]); x[NX+4:NX+7]=[nb[0],nb[1],geo.h]; c.set_extras([geo])
    xg=c._goal_state(x); Q,Rm=c._costs(x,xg); cost,plan=c._evaluate(x,Q,Rm,xg)
    X=np.asarray(plan["X"]); u=(g[:2]-o[:2]); u/=np.linalg.norm(u)
    nbm = 1e3*np.linalg.norm(X[-1,NX+4:NX+6]-X[0,NX+4:NX+6]) if multi else float('nan')
    return 1e3*(X[-1,0:2]-X[0,0:2])@u, 1e3*(X[-1,7:9]-X[0,7:9])@u, nbm
for d in sel:
    o=np.array(d['obj'][0]); e=np.array(d['ee'][0]); nb=others[np.argmin(np.linalg.norm(others[:,:2]-o[:2],axis=1))]
    gp=1e3*(min(near_pt(e[:2],Qq)[0] for Qq in DC.pin_polys(tuple(o)))-0.00306)
    gn=1e3*(min(near_pt(e[:2],Qq)[0] for Qq in DC.pin_polys(tuple(nb)))-0.00306)
    s0=one(d,0,1.0); m1=one(d,1,1.0); m0=one(d,1,0.0)
    print(f"gap pin {gp:4.0f} nb {gn:4.0f} mm | tip->goal / pin->goal / nb moved: single {s0[0]:+6.1f}/{s0[1]:+6.1f} | multi stay1 {m1[0]:+6.1f}/{m1[1]:+6.1f}/{m1[2]:5.1f} | multi stay0 {m0[0]:+6.1f}/{m0[1]:+6.1f}/{m0[2]:5.1f}")
