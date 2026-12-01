import sys, json, numpy as np
sys.path.insert(0, '/home/njohnson/franka_ros2_ws/src/ci_mpc/ci_mpc_planner')
from ci_mpc_planner import declutter as DC
def near_pt(pt, P):
    P=np.asarray(P); best=(1e9,None); inside=True
    for i in range(len(P)):
        a,b=P[i],P[(i+1)%len(P)]; e=b-a; tt=np.clip((pt-a)@e/(e@e),0,1); q=a+tt*e; dd=np.linalg.norm(pt-q)
        if dd<best[0]: best=(dd,q)
        if e[0]*(pt[1]-a[1])-e[1]*(pt[0]-a[0])<0: inside=False
    return (0.0 if inside else best[0]), best[1]
def run(p):
    T=np.load(f"{p}/traj.npz"); s=json.load(open(f"{p}/summary.json"))
    g=np.array([float(v) for v in s['args']['goal'][0].split(',')[:2]])
    t=T['t']; obj=T['obj']; ee=T['ee']; pd=T['pd']; m=T['mode']; yaw=T['yaw']
    dt=np.median(np.diff(t))
    vo=np.r_[0,np.linalg.norm(np.diff(obj[:,:2],axis=0),axis=1)]/dt; ve=np.r_[0,np.linalg.norm(np.diff(ee[:,:2],axis=0),axis=1)]/dt
    k=np.ones(9)/9; vo=np.convolve(vo,k,'same'); ve=np.convolve(ve,k,'same')
    G=[];Q=[]
    for i in range(len(t)):
        best=(1e9,None)
        for P in DC.pin_polys((obj[i,0],obj[i,1],yaw[i])):
            r=near_pt(ee[i,:2],P); best=min(best,r,key=lambda z:z[0])
        G.append(best[0]-0.00306); Q.append(best[1])
    G=np.array(G); Q=np.array(Q)
    d=g-obj[:,:2]; d/=np.linalg.norm(d,axis=1,keepdims=True)
    n=Q-ee[:,:2]; n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-9)   # tip -> pin surface
    side=np.einsum('ij,ij->i',-n,d)        # +1: tip behind pin (pushing side), -1: in front
    hov=(G>0.0005)&(G<0.015)&(vo<0.0015)&(ee[:,2]<0.016)
    # episodes >= 1 s
    eps=[];i=0
    while i<len(t):
        if hov[i]:
            j=i
            while j<len(t) and hov[j]: j+=1
            if (j-i)*dt>=1.0: eps.append((i,j))
            i=j
        else: i+=1
    tot=sum((j-i) for i,j in eps)*dt
    print(f"{p}: {t[-1]-t[0]:5.1f}s, hover episodes >=1s (C3, tip low, gap 0.5-12 mm, tip+pin still): {len(eps)}, total {tot:.1f}s")
    for i,j in eps:
        sl=slice(i,j); lead_n=np.einsum('ij,ij->i',pd[sl,:2]-ee[sl,:2],n[sl])
        print(f"   t {t[i]-t[0]:6.1f}-{t[j-1]-t[0]:6.1f}: gap {1e3*np.median(G[sl]):4.1f} mm, side cos {np.median(side[sl]):+.2f}, set-point lead toward pin {1e3*np.median(lead_n):+5.2f} mm, along goal {1e3*np.median(np.einsum('ij,ij->i',pd[sl,:2]-ee[sl,:2],d[sl])):+5.2f} mm, tip z {1e3*np.median(ee[sl,2]):.1f} tip speed {1e3*np.median(ve[sl]):.1f} mm/s c3 {100*np.mean(m[sl]==0):.0f}%")
for p in sys.argv[1:]: run(p)
