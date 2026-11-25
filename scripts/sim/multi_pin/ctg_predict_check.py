import sys,json,numpy as np
sys.path.insert(0,"/home/njohnson/franka_ros2_ws/src/ci_mpc/scripts/sim/multi_pin")
import ctg_rollout as C
from ci_mpc_planner.c3plus.lcs import quat_to_mat, quat_yaw
def ang(a,b): return np.degrees(np.arccos(np.clip(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12),-1,1)))
E=[];Ad=[];Ap=[];Rr=[]
for run in sys.argv[1:]:
    Z=np.load(run+"/traj.npz",allow_pickle=True); G,reached=C.goals_of(run); t=Z["t"]; last=-1e9
    for i in range(len(t)):
        gi=int(Z["goal"][i])
        if gi>=len(G) or Z["mode"][i]!=0 or t[i]-last<0.5: continue
        pin=np.array([Z["obj"][i,0],Z["obj"][i,1],Z["yaw"][i]]); tip=Z["ee"][i]
        ctg=C.CTG(G[gi]); R_o=quat_to_mat(quat_yaw(pin[2]))
        phi,_,_=ctg.g.nearest_to_sphere(np.array([tip[0],tip[1],0.008]),R_o,np.array([pin[0],pin[1],ctg.g.h]))
        if phi-C.R_TIP>0.004 or tip[2]>0.015: continue
        j=np.searchsorted(t,t[i]+0.6)
        if j>=len(t) or Z["mode"][j-1]!=0 or Z["goal"][j]!=gi: continue
        act=Z["obj"][j,:2]-pin[:2]
        if np.linalg.norm(act)<0.003: continue
        last=t[i]
        V,tp,dend,path=ctg.value(pin,tip[:2],G[gi][:2],trace=True)
        k=min(int(round(0.6/ctg.dt)),len(path)-1); pred=path[k]-pin[:2]
        if np.linalg.norm(pred)<1e-4: Rr.append(0); continue
        Rr.append(1); Ad.append(ang(pred,act)); E.append(1e3*np.linalg.norm(pred-act)); Ap.append((1e3*np.linalg.norm(pred),1e3*np.linalg.norm(act)))
Ad=np.array(Ad);E=np.array(E);Ap=np.array(Ap)
print(f"states {len(Rr)}, rollout moves the pin in {np.mean(Rr)*100:.0f} %")
print(f"0.6 s ahead: direction error predicted vs actual pin motion median {np.median(Ad):.0f} deg (p75 {np.percentile(Ad,75):.0f}); position error median {np.median(E):.1f} mm; predicted / actual distance median {np.median(Ap[:,0]):.1f} / {np.median(Ap[:,1]):.1f} mm")
