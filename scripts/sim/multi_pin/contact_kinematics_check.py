"""Contact kinematics check with C3+'s own pin geometry (ObjectGeometry.nearest_to_sphere): does the material point
at the contact move along the contact normal? Isaac (true / observed pose) and robot logs."""
import glob,re,os,json,sys,numpy as np
sys.path.insert(0,"/home/njohnson/franka_ros2_ws/src/ci_mpc/ci_mpc_planner")
from ci_mpc_planner.c3plus.lcs import ObjectGeometry, quat_to_mat, quat_yaw
from ci_mpc_planner.c3plus.objects import make_object
G=ObjectGeometry(make_object("pin",0.0226),4); H=0.005; RTIP=0.00307
def ang(a,b): return np.degrees(np.arccos(np.clip(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12),-1,1)))
def Rz(y): c,s=np.cos(y),np.sin(y); return np.array([[c,-s,0],[s,c,0],[0,0,1.]])
def run(series):
    v=[]
    for t,B,E in series:     # B (n,3) x,y,yaw (object origin, planner convention), E (n,3) tip centre relative to the table
        for i in range(0,len(t),2):
            if E[i,2]>0.015: continue
            po=np.array([B[i,0],B[i,1],H]); R=Rz(B[i,2])
            phi,q,n=G.nearest_to_sphere(E[i],R,po)
            if phi-RTIP>0.004: continue
            l=R.T@(q-po); j=i+1
            while j<len(t) and np.linalg.norm((Rz(B[j,2])@l+np.r_[B[j,:2],H])[:2]-q[:2])<0.006 and t[j]-t[i]<3: j+=1
            if j>=len(t) or t[j]-t[i]>=3: continue
            dq=(Rz(B[j,2])@l+np.r_[B[j,:2],H])[:2]-q[:2]
            v.append(ang(dq,np.asarray(n)[:2]))
    v=np.array(v); return f"median {np.median(v):.0f} deg, < 30 deg {100*np.mean(v<30):.0f} %, > 90 deg {100*np.mean(v>90):.0f} %, n {len(v)}"
isaac=lambda src: [(Z["t"],np.c_[Z[src][:,:2],Z["yaw" if src=="obj" else "obs_yaw"]],Z["ee"]) for Z in (np.load(f,allow_pickle=True) for f in sorted(glob.glob("/home/njohnson/ci_mpc_runs/isaac_c3plus/side2/PDGlsRCside/s1*/traj.npz"))[:8])]
print("Isaac true pose:     ", run(isaac("obj")))
print("Isaac observed pose: ", run(isaac("obs_obj")))
ser=[]
for r in ("pinpush_0908","pinpush_1809","pinpush_1757","pinpush_1905"):
    for pd in [p for p in glob.glob("/home/njohnson/ci_mpc_runs/real/mpc_free/"+r+"/push_*") if re.search(r"push_\d+$",p)]:
        if not os.path.exists(pd+"/dash.jsonl"): continue
        S=[json.loads(l)["data"] for l in open(pd+"/dash.jsonl") if '"type": "state"' in l]
        S=[s for s in S if s.get("box") and s.get("ee")]
        if len(S)<5: continue
        ser.append((np.array([s["t"] for s in S]),np.array([s["box"] for s in S]),np.array([[s["ee"][0],s["ee"][1],s["ee"][2]-s["table_z"]] for s in S])))
print("robot (tracked pose):", run(ser))
