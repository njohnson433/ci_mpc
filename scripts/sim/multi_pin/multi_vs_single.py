import sys
exec(open(__import__('os').path.join(__import__('os').path.dirname(__file__), 'multi_forces.py')).read().split("tot={}")[0])
def one(d, multi, admm=16):
    o=np.array(d['obj'][0]); e=np.array(d['ee'][0]); nb=others[np.argmin(np.linalg.norm(others[:,:2]-o[:2],axis=1))]
    c,geo=make(); c.c3.o.admm_iter=admm; c.reset_goal(g[:2], g[2])
    x=np.zeros(NX+13*multi); x[IQ]=quat_yaw(o[2]); x[IPO]=[o[0],o[1],geo.h]; x[IPE]=[e[0],e[1],0.008]
    if multi:
        x[NX:NX+4]=quat_yaw(nb[2]); x[NX+4:NX+7]=[nb[0],nb[1],geo.h]; c.set_extras([geo])
    xg=c._goal_state(x); Q,Rm=c._costs(x,xg); cost,plan=c._evaluate(x,Q,Rm,xg)
    if not np.isfinite(cost): return None
    L=c.fac.build(x); X=np.asarray(plan["X"]); Lam=np.asarray(plan["Lam"]); U=np.asarray(plan["U"]); u=(g[:2]-o[:2]); u/=np.linalg.norm(u)
    K=np.array(L.kinds); gr=sum(1e3*(L.D[16:18,4*i:4*i+4]@Lam[0][4*i:4*i+4])@u for i,kd in enumerate(K) if kd=="ground")
    Xe,_=lcs_rollout(L,x,U,None)
    return 1e3*(X[-1,7:9]-X[0,7:9])@u, 1e3*(Xe[-1,7:9]-Xe[0,7:9])@u, 1e3*(X[-1,0:2]-X[0,0:2])@u, gr, (plan['viol'][-1] if np.ndim(plan['viol']) else plan['viol'])
for d in sel:
    o=np.array(d['obj'][0]); e=np.array(d['ee'][0]); gp=1e3*(min(near_pt(e[:2],Qq)[0] for Qq in DC.pin_polys(tuple(o)))-0.00306)
    r1=one(d,0); r2=one(d,1)
    f=lambda r: "fail" if r is None else f"pin {r[0]:+6.1f} (exact {r[1]:+4.1f}) tip->goal {r[2]:+6.1f} mm, table dv0 {r[3]:+6.1f} mm/s, viol {r[4]:.2f}"
    print(f"gap {gp:4.0f} | single: {f(r1)} | multi: {f(r2)}")
