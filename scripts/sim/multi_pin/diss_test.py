import sys,json,math,glob,numpy as np
sys.path.insert(0,'/home/njohnson/franka_ros2_ws/src/ci_mpc/scripts/real'); import phantom_annotate as PA
from ci_mpc_planner.c3plus.lcs import NX,IPO,IQ,IPE,IVO,IW,quat_yaw
def states(run,p):
    pd=f'/home/njohnson/ci_mpc_runs/real/mpc_free/{run}/push_{p}'
    D=[json.loads(l) for l in open(pd+'/dash.jsonl')]
    try: s=json.load(open(pd+'/summary.json')); goal=s['args']['goal'][0]; oth=np.array(s['others'])
    except OSError:   # stopped push: goal / others from the previous push's plan + pins_after
        prev=f'/home/njohnson/ci_mpc_runs/real/mpc_free/{run}/push_{p-1}'
        pl=json.load(open(prev+'/plan.json')); pins=[np.array(q['pose'] if isinstance(q,dict) else q,float) for q in json.load(open(prev+'/pins_after.json'))['pins']]
        st=pl['steps'][0]; i=st['pin']; goal='%f,%f,%f'%(st['target'][0],st['target'][1],math.degrees(st['target'][2]))
        oth=np.array([q for j,q in enumerate(pins) if j!=i])
    g=np.array([float(v) for v in goal.split(',')]); g[2]=math.radians(g[2])
    C=[m['data'] for m in D if m['type']=='plan' and m['data']['mode']=='c3']
    return g,oth,C[::max(1,len(C)//20)]
def work_violations(c,x,plan):
    """share of (knot, table contact) where the planned table friction does positive work on the pin"""
    L=c.fac.build(x); cts=c.fac.contacts(x); Lam=np.asarray(plan['Lam']); X=np.asarray(plan['X'])
    t=np.array([[1,0],[-1,0],[0,1],[0,-1]]); n=bad=0
    for k in range(len(Lam)):
        for i,ct in enumerate(cts):
            if ct[4]!='ground' or ct[6]!=0: continue
            rr=np.asarray(L.pts[i])-x[IPO]; v=(X[k+1][IVO]+np.cross(X[k+1][IW],rr))[:2]
            if np.linalg.norm(v)<1e-4: continue
            f=sum(Lam[k,4*i+j]*t[j] for j in range(4)); n+=1; bad+= f@v > 1e-6
    return bad/max(n,1)
cases=[('pinpush_1501',2),('pinpush_1501',6),('pinpush_1433',4)]
for run,p in cases:
    g,oth,sel=states(run,p)
    for lab,it,cou in (('as run (dir. only, no re-solve)',0,False),('Coulomb, no re-solve',0,True),('Coulomb + final consistency',3,True)):
        R=[]
        for d in sel:
            o=np.array(d['obj'][0]); e=np.array(d['ee'][0]); nb=oth[np.argmin(np.linalg.norm(oth[:,:2]-o[:2],axis=1))]
            ug=(g[:2]-o[:2])/np.linalg.norm(g[:2]-o[:2])
            c,geo=PA.make(3); oo=c.c3.o; oo.lam_off_gap=0.010; oo.scale_fixed=0.13; oo.ground_dissipative=True; oo.lam_nonneg=True; oo.seed_oo=True; oo.diss_final_iters=it; oo.diss_coulomb=cou
            c.reset_goal(g[:2],g[2])
            x=np.zeros(NX+13); x[IQ]=quat_yaw(o[2]); x[IPO]=[o[0],o[1],geo.h]; x[IPE]=[e[0],e[1],0.008]; x[NX:NX+4]=quat_yaw(nb[2]); x[NX+4:NX+7]=[nb[0],nb[1],geo.h]; c.set_extras([geo])
            xg=c._goal_state(x); Q,Rm=c._costs(x,xg)
            import time; t0=time.perf_counter(); cost,plan=c._evaluate(x,Q,Rm,xg); dt=time.perf_counter()-t0
            if not plan.get('ok'): R.append([np.nan]*6); continue
            X=np.asarray(plan['X_full']); H=PA.honest_knots(c,x,plan); S=PA.source_split(c,x,plan)
            R.append([1e3*np.linalg.norm(X[1][IPO][:2]-X[0][IPO][:2]), 1e3*np.array(S['table'][-1])@ug, 100*work_violations(c,x,plan),
                      1e3*(H[-1][IPO][:2]-H[0][IPO][:2])@ug, getattr(c.c3,'diss_final_resolves',0), 1e3*dt])
        R=np.array(R,float); ok=np.isfinite(R[:,0])
        j,tb,wv,hn,rs,dt=R[ok].T
        print(f"{run} push {p} {lab:32s} n {ok.sum():2d}/{len(R)}: knot-1 jump p50 {np.median(j):4.1f} mm | table term {np.median(tb):+5.1f} mm | table friction doing positive work {np.mean(wv):4.1f} % of knot-contacts | real push >= 2 mm {100*np.mean(hn>=2):3.0f} % | re-solves {np.mean(rs):.1f} | solve+rollout {np.median(dt):.0f} ms")
