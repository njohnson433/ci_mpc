"""Offline re-fit of the wrist pin tracker (pin_detect_zed.refine, as pin_tracker.py) on a run's recorded wrist videos at one or more table heights; reports the camera_1 vs camera_2 disagreement (2026-11-25, deep dive).
  source ROS; refit_tracker_table_z.py RUN push_5,push_6 0.0061,0.0025   (STRIDE=3: every 3rd frame)"""
import json,os,sys,math,numpy as np,yaml,cv2
R="/home/njohnson/franka_ros2_ws/src/ci_mpc/scripts/real"; sys.path.insert(0,R); os.chdir(R)
import plan_ik_check as pik, pin_detect_zed as PD
RUN="/home/njohnson/ci_mpc_runs/real/mpc_free/"+sys.argv[1]; PUSHES=sys.argv[2].split(","); TZS=[float(v) for v in sys.argv[3].split(",")]
HE=yaml.safe_load(open("../../ci_mpc_perception/config/wrist_gemini_handeye.yaml"))
he={c["topic_name"]:np.array(c["T_ee_cam"],float) for c in HE["cameras"]}; q_off=np.array(HE["joint_offsets_rad"],float)
arm=pik.Arm(pik.URDF,"desk_ee_none_flange.endeffector-profile.json")
shots=json.load(open(RUN+"/scan_1/pinsee/shots.json"))["shots"]
K={}
for s_ in shots:
    K.setdefault(s_["cam"], s_["K"])
print("K:",{k:np.round(v,1).tolist() for k,v in K.items()})
tool=yaml.safe_load(open(json.load(open(RUN+"/push_1/summary.json"))["args"]["tool"]))
tip_f,ax_f,rad=np.array(tool["tip_flange"]),np.array(tool["axis_flange"]),float(tool["radius"])
caps={k:cv2.VideoCapture(f"{RUN}/cam_{k}.mp4") for k in ("camera_1","camera_2")}
fr={k:np.loadtxt(f"{RUN}/cam_{k}.avi.frames.csv",delimiter=",",skiprows=1) for k in caps}
res={tz:[] for tz in TZS}
for pu in PUSHES:
    pd=f"{RUN}/{pu}"; Z=np.load(pd+"/traj.npz",allow_pickle=True)
    S=[json.loads(l)["data"] for l in open(pd+"/dash.jsonl") if '"type": "state"' in l]; S=[s for s in S if s.get("wall")]
    st=np.array([s["t"] for s in S]); sw=np.array([s["wall"] for s in S]); a,b=np.polyfit(sw,st,1)
    T=[json.loads(l) for l in open(pd+"/pin_tracks.jsonl")]; tt_=np.array([x["t"] for x in T])
    w0,w1=tt_[0],tt_[-1]
    per={k:{tz:[] for tz in TZS} for k in caps}
    for k,cap in caps.items():
        F=fr[k]; idx=np.where((F[:,2]>=w0)&(F[:,2]<=w1))[0][::int(os.environ.get("STRIDE","3"))]
        tried=0
        for fi in idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(F[fi,0])); ok,img=cap.read()
            if not ok: continue
            stamp=F[fi,2]; tq=a*stamp+b
            if tq<Z["t"][0] or tq>Z["t"][-1]: continue
            q=np.array([np.interp(tq,Z["t"],Z["q"][:,j]) for j in range(7)])
            pf,Rf=arm.fk(q+q_off); Tb=np.eye(4); Tb[:3,:3]=Rf; Tb[:3,3]=pf
            j=np.searchsorted(tt_,stamp); j=min(max(j,0),len(T)-1); pose0=np.array(T[j]["xy"]+[T[j]["yaw"]])
            tried+=1
            for tz in TZS:
                cam=PD.Cam.from_KT(K[k],Tb@he[k]); ign=PD.robot_ignore_mask(cam,img.shape[:2],Tb,tip_f,ax_f,rad)
                pose,info=PD.refine(img,cam,pose0,tz,ignore=ign)
                if info["ok"]: per[k][tz].append((stamp,pose))
    print(pu,'frames tried', tried)
    for tz in TZS:
        A=per["camera_1"][tz]; B=per["camera_2"][tz]
        if not A or not B: continue
        tb=np.array([x[0] for x in B])
        for s_,p_ in A:
            m=np.argmin(abs(tb-s_))
            if abs(tb[m]-s_)<0.05: res[tz].append(1e3*np.linalg.norm(p_[:2]-B[m][1][:2]))
    print(pu, {tz:(len(per['camera_1'][tz]),len(per['camera_2'][tz])) for tz in TZS}, flush=True)
for tz in TZS:
    r=np.array(res[tz]); print(f"table_z {1e3*tz:.1f} mm: matched pairs {len(r)}, |cam1-cam2| median {np.median(r):.2f} mm, p90 {np.percentile(r,90):.2f} mm")
