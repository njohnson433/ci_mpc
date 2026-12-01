"""(2026-12-01) which sides the C3+ sampler offers at a logged state: sample_parts (0,) (head only, robot default) vs
() (all faces, Push Anything), single vs multi (neighbour clearance)."""
import sys, os, json, numpy as np
P_=sys.argv[1]
os.environ.setdefault("EE_CONTACTS","nearest")
sys.argv=[sys.argv[0], P_, "0.5", "0"]
exec(open(os.path.join(os.path.dirname(__file__), 'multi_forces.py')).read().split("tot={}")[0])
from collections import Counter
L_=[json.loads(l) for l in open(f"{P_}/log.jsonl")]
o=np.array(L_[0]['sw']['obj']); nb=others[np.argmin(np.linalg.norm(others[:,:2]-o[:2],axis=1))]
obst=[dd for q in others for dd in obstacle_discs(make_object("pin"), q[0], q[1], q[2], r_min=0.004)]
c_,sn_=np.cos(o[2]),np.sin(o[2]); R_=np.array([[c_,-sn_],[sn_,c_]]); u=R_.T@(g[:2]-o[:2]); u/=np.linalg.norm(u)
for parts in ((0,),()):
    for multi in (0,1):
        c,geo=make(); c.cp.sample_parts=parts; c.cp.sample_objects="primary"; c.cp.obstacle_clearance=0.004
        c.faces=c._side_faces(); c.set_obstacles(obst if not multi else [dd for q in others if not np.allclose(q,nb) for dd in obstacle_discs(make_object("pin"), q[0], q[1], q[2], r_min=0.004)])
        c.reset_goal(g[:2], g[2])
        x=np.zeros(NX+13*multi); x[IQ]=quat_yaw(o[2]); x[IPO]=[o[0],o[1],geo.h]; x[IPE]=[o[0],o[1],0.05]
        if multi: x[NX:NX+4]=quat_yaw(nb[2]); x[NX+4:NX+7]=[nb[0],nb[1],geo.h]; c.set_extras([geo]); c.faces=c._side_faces()
        C=Counter()
        for _ in range(400):
            sp=c._sample_point(x)
            if sp is None: C['none']+=1; continue
            b=R_.T@(sp[:2]-o[:2]); n=-b/np.linalg.norm(b)
            # side by the outward direction from the pin centre vs the push direction
            cs=float((-b/np.linalg.norm(b))@u)
            C['behind' if cs>0.5 else ('front' if cs<-0.3 else 'side')]+=1
        print(f"sample_parts {parts!s:5s} {'multi ' if multi else 'single'}: {dict(C)}")
