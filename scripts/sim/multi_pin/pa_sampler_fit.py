"""(2026-12-01) do Push Anything's sampling distances (buffer 35 mm, clearance 27 mm) leave any valid touch-down in our pin
layouts? Fraction of sampler calls that return a point, at the first state of each logged push (single-object, other
pins as obstacle discs, obstacle_clearance = sample_clearance as in PA)."""
import sys, os, json, glob, numpy as np
R='/home/njohnson/franka_ros2_ws/src/ci_mpc'
sys.path.insert(0,R+'/ci_mpc_planner')
from ci_mpc_planner.c3plus.c3plus import C3Options
from ci_mpc_planner.c3plus.controller import ControllerParams, SamplingC3
from ci_mpc_planner.c3plus.lcs import IPE, IPO, IQ, NX, ObjectGeometry, PlannerParams, quat_yaw, obstacle_discs
from ci_mpc_planner.c3plus.objects import make_object
for p in sys.argv[1:]:
    s=json.load(open(f"{p}/summary.json")); b=s['box_start']; g=[float(v) for v in s['args']['goal'][0].split(',')]
    obst=[dd for q in s['others'] for dd in obstacle_discs(make_object("pin"), q[0], q[1], q[2], r_min=0.004)]
    out=[]
    for buf,clr,oc in ((0.035,0.027,-1.0),(0.010,0.008,0.004)):
        pp=PlannerParams(m_obj=0.0226, inertia=None, mu_ee=0.2, mu_ground=0.46, ee_radius=0.00306); pp.n_obstacle=0
        geo=ObjectGeometry(make_object("pin",0.0226), pp.n_ground)
        c=SamplingC3(geo, pp, C3Options(N=7), ControllerParams(buffer_distance=buf, sample_clearance=clr, obstacle_clearance=oc, z_push=0.008, sampling="mesh_normal", seed=0))
        c.set_obstacles(obst); c.reset_goal(np.array(g[:2]), np.radians(g[2]))
        x=np.zeros(NX); x[IQ]=quat_yaw(b['yaw']); x[IPO]=[b['xy'][0],b['xy'][1],geo.h]; x[IPE]=[b['xy'][0],b['xy'][1],0.05]
        ok=sum(c._sample_point(x) is not None for _ in range(200))
        out.append(f"buffer {buf*1e3:.0f} / clearance {clr*1e3:.0f} mm: {100*ok/200:.0f}% valid")
    print(os.path.basename(os.path.dirname(p))+"/"+os.path.basename(p), "|", " | ".join(out))
