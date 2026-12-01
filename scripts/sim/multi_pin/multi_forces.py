import sys, json, math, numpy as np
R='/home/njohnson/franka_ros2_ws/src/ci_mpc'
sys.path.insert(0,R+'/ci_mpc_planner'); sys.path.insert(0,R+'/scripts/isaac'); sys.path.insert(0,R+'/scripts/real')
from ci_mpc_planner import declutter as DC
from ci_mpc_planner.c3plus.c3plus import C3Options, lcs_rollout
from ci_mpc_planner.c3plus.controller import ControllerParams, SamplingC3
from ci_mpc_planner.c3plus.lcs import IPE, IPO, IQ, NX, ObjectGeometry, PlannerParams, quat_yaw, obstacle_discs
from ci_mpc_planner.c3plus.objects import make_object
from push_c3plus import DECLUTTER_CP
exec(open(__import__('os').path.join(__import__('os').path.dirname(__file__), 'hover.py')).read().split("def run")[0])
p=sys.argv[1]; uoo=float(sys.argv[2]) if len(sys.argv)>2 else 0.5; log=float(sys.argv[3]) if len(sys.argv)>3 else 0.0
D=[json.loads(l) for l in open(f"{p}/dash.jsonl")]; s=json.load(open(f"{p}/summary.json"))
g=np.array([float(v) for v in s['args']['goal'][0].split(',')]); g[2]=math.radians(g[2])
others=np.array(s['others'])
P=[d['data'] for d in D if d['type']=='plan' and d['data']['mode']=='c3']
sel=[]
for d in P:
    o=np.array(d['obj']); e=np.array(d['ee'])
    gp=min(near_pt(e[0,:2],Q)[0] for Q in DC.pin_polys(tuple(o[0])))-0.00306
    if gp>0.010: sel.append(d)
sel=sel[::max(1,len(sel)//8)][:8]
def make():
    cp=dict(n_samples_c3=4, g_scale=0.1, radius_lim=(0.28,0.78), pos_tol=0.005, ang_tol=0.2, repos_speed=0.1, yaw_symmetry=2*math.pi,
            w_Q=8000.0, w_Q_pos=5000.0, repos_height=0.04, progress_loops=64, buffer_distance=0.010, sample_clearance=0.008,
            obstacle_clearance=0.004, sample_parts=(0,), z_push=0.008, seed=1, extra_stay=1.0)
    PAM=bool(__import__("os").environ.get("PA_MODEL"))   # Push Anything's planner object model: 1 kg, I diag(0.003, 0.003, 0.006), per-mass s
    pp=PlannerParams(m_obj=1.0 if PAM else float(__import__("os").environ.get("MASS","0.0226")), inertia=(0.003,0.003,0.006) if PAM else None, mu_ee=0.2, mu_ground=0.46, ee_radius=0.00306); pp.n_obstacle=0; pp.ee_contacts=__import__("os").environ.get("EE_CONTACTS","all")
    geo=ObjectGeometry(make_object("pin",pp.m_obj), pp.n_ground)
    if PAM: geo.inertia=np.diag([0.003,0.003,0.006])          # the modelled neighbours get the same model (PA: every object)
    c=SamplingC3(geo, pp, C3Options(N=7, admm_iter=16, rho_scale=1.73, scale_fixed=float(__import__("os").environ.get("SCALE") or ("0.0" if PAM else "0.043")), u_lam_oo=uoo, lam_off_gap=log), ControllerParams(**cp))
    E_=__import__("os").environ
    if E_.get("PA_PARAMS"):           # Push Anything + s (PDGc3pPAS): Q 80 / 50, w_G x1, ADMM 3, rho 3, PA buffers
        c.cp.w_Q, c.cp.w_Q_pos, c.cp.g_scale = 80.0, 50.0, 1.0
        c.cp.buffer_distance, c.cp.sample_clearance, c.cp.extra_stay = 0.035, 0.027, float(E_.get("STAY", "0"))
        c.c3.o.admm_iter, c.c3.o.rho_scale = 3, 3.0
    if E_.get("SEED_OO"):             # c3.seed_oo
        c.c3.o.seed_oo = True
    if E_.get("SWITCH_FRAC"):         # position/pose switch at this fraction of the object size (cp.switch_frac)
        c.cp.switch_frac = float(E_["SWITCH_FRAC"]); c.switch_dist = c.cp.switch_frac * c.obj_size
    return c, geo
tot={}
for d in sel:
    o=np.array(d['obj'][0]); e=np.array(d['ee'][0])
    nb=others[np.argmin(np.linalg.norm(others[:,:2]-o[:2],axis=1))]
    c,geo=make(); c.reset_goal(g[:2], g[2])
    x=np.zeros(NX+13); x[IQ]=quat_yaw(o[2]); x[IPO]=[o[0],o[1],geo.h]; x[IPE]=[e[0],e[1],0.008]
    x[NX:NX+4]=quat_yaw(nb[2]); x[NX+4:NX+7]=[nb[0],nb[1],geo.h]
    c.set_extras([geo])
    xg=c._goal_state(x); Q,Rm=c._costs(x,xg)
    cost,plan=c._evaluate(x,Q,Rm,xg)
    if not np.isfinite(cost): print("fail"); continue
    L=c.fac.build(x); cts=c.fac.contacts(x)
    X=np.asarray(plan["X"]); Lam=np.asarray(plan["Lam"]); U=np.asarray(plan["U"])
    u=(g[:2]-o[:2]); u/=np.linalg.norm(u)
    Xe,_=lcs_rollout(L,x,U,None)
    iv=slice(16,18)
    row={}
    for i,ct in enumerate(cts):
        a,b=ct[5:7] if len(ct)>5 else ("ee",0)
        key=f"{ct[4]}:{a}-{b}"
        dv=sum(L.D[iv][:,4*i:4*i+4]@Lam[k][4*i:4*i+4] for k in range(len(U)))
        row[key]=row.get(key,0)+float(dv@u)*1e3*L.dt     # mm of pin travel attributed (sum over knots of dv*dt ~)
    trav=1e3*(X[-1,7:9]-X[0,7:9])@u; ex=1e3*(Xe[-1,7:9]-Xe[0,7:9])@u; tip=1e3*np.linalg.norm(X[-1,0:2]-X[0,0:2])
    gp=min(near_pt(e[:2],Qq)[0] for Qq in DC.pin_polys(tuple(o)))-0.00306
    print(f"gap {1e3*gp:4.0f} mm | plan pin {trav:+6.1f} exact {ex:+5.1f} tip {tip:5.1f} mm | attribution (dv*dt mm): "+", ".join(f"{k} {v:+.2f}" for k,v in sorted(row.items())))
    # residual / decomposition of the pin xy velocity change at each knot
    if d is sel[0] or True:
        for k in range(2):
            r=X[k+1]-(L.A@X[k]+L.B@U[k]+L.D@Lam[k]+L.d)
            print(f"   k{k}: dyn residual max {np.abs(r).max():.2e}; pin v rows: A {np.round(1e3*((L.A@X[k])[iv]-X[k][iv]),2)} B {np.round(1e3*(L.B@U[k])[iv],2)} D {np.round(1e3*(L.D@Lam[k])[iv],2)} d {np.round(1e3*L.d[iv],2)} ; pin v now {np.round(1e3*X[k+1][iv],1)} mm/s ; ee v {np.round(1e3*X[k+1][10:12],1)}")
        break
print("--- grouped by L.kinds (pair order of the LCS), knot 0, pin v change along goal [mm/s]")
for d in sel[:3]:
    o=np.array(d['obj'][0]); e=np.array(d['ee'][0]); nb=others[np.argmin(np.linalg.norm(others[:,:2]-o[:2],axis=1))]
    c,geo=make(); c.reset_goal(g[:2], g[2])
    x=np.zeros(NX+13); x[IQ]=quat_yaw(o[2]); x[IPO]=[o[0],o[1],geo.h]; x[IPE]=[e[0],e[1],0.008]
    x[NX:NX+4]=quat_yaw(nb[2]); x[NX+4:NX+7]=[nb[0],nb[1],geo.h]; c.set_extras([geo])
    xg=c._goal_state(x); Q,Rm=c._costs(x,xg); cost,plan=c._evaluate(x,Q,Rm,xg)
    L=c.fac.build(x); Lam=np.asarray(plan["Lam"]); u=(g[:2]-o[:2]); u/=np.linalg.norm(u)
    K=np.array(L.kinds); out=[]
    for i,kd in enumerate(K):
        v=1e3*(L.D[16:18,4*i:4*i+4]@Lam[0][4*i:4*i+4])@u
        if abs(v)>0.5: out.append(f"pair{i} {kd} phi {1e3*L.phi[i]:.1f}mm lam {np.round(Lam[0][4*i:4*i+4],4)} -> {v:+.1f}")
    print("gap", round(1e3*(min(near_pt(e[:2],Qq)[0] for Qq in DC.pin_polys(tuple(o)))-0.00306)), "mm:", "; ".join(out))
