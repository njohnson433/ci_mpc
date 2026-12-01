"""(2026-12-01) where the sampler's valid touch-downs lie (behind / side / front of the push) at a logged push start, for
PA's clearance 27 mm (applied to the other pins too, obstacle_clearance -1) vs ours 8 mm / 4 mm."""
import sys, os, json, numpy as np
R='/home/njohnson/franka_ros2_ws/src/ci_mpc'
sys.path.insert(0,R+'/ci_mpc_planner')
from collections import Counter
from ci_mpc_planner.c3plus.c3plus import C3Options
from ci_mpc_planner.c3plus.controller import ControllerParams, SamplingC3
from ci_mpc_planner.c3plus.lcs import IPE, IPO, IQ, NX, ObjectGeometry, PlannerParams, quat_yaw, obstacle_discs
from ci_mpc_planner.c3plus.objects import make_object
p=sys.argv[1]
L=[json.loads(l) for l in open(f"{p}/log.jsonl")]; D=[json.loads(l) for l in open(f"{p}/dash.jsonl")]
st=[d['data'] for d in D if d['type']=='state'][0]; o=np.array(st['box'][:3]); g=np.array(st['goal'][:2])
plan=json.load(open(os.path.join(os.path.dirname(p),'scan_1','plan.json'))); P=np.array(plan['pins'])
others=[q for q in P if np.linalg.norm(q[:2]-o[:2])>0.004]
obst=[dd for q in others for dd in obstacle_discs(make_object("pin"), q[0], q[1], q[2], r_min=0.004)]
u=(g-o[:2]); u/=np.linalg.norm(u)
for buf,clr,oc in ((0.035,0.027,-1.0),(0.00306+0.0155,0.00306+0.0075,-1.0),(0.010,0.008,0.004)):
    pp=PlannerParams(m_obj=0.0226, inertia=None, mu_ee=0.2, mu_ground=0.46, ee_radius=0.00306); pp.n_obstacle=0
    geo=ObjectGeometry(make_object("pin",0.0226), pp.n_ground)
    c=SamplingC3(geo, pp, C3Options(N=7), ControllerParams(buffer_distance=buf, sample_clearance=clr, obstacle_clearance=oc, z_push=0.008, seed=0))
    c.set_obstacles(obst); c.reset_goal(g, 0.0)
    x=np.zeros(NX); x[IQ]=quat_yaw(o[2]); x[IPO]=[o[0],o[1],geo.h]; x[IPE]=[o[0],o[1],0.05]
    C=Counter()
    for _ in range(400):
        sp=c._sample_point(x)
        if sp is None: C['none']+=1; continue
        v=sp[:2]-o[:2]; cs=float(-(v/np.linalg.norm(v))@u)
        C['behind' if cs>0.5 else ('front' if cs<-0.3 else 'side')]+=1
    print(f"buffer {buf*1e3:.0f} / clearance {clr*1e3:.0f} / to other pins {('= clearance' if oc<0 else f'{oc*1e3:.0f}')} mm: {dict(C)}")
