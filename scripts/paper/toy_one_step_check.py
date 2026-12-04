import numpy as np, mpmath as mp
mp.mp.dps=60
rng=np.random.default_rng(0)
def solve(dt,m,mpu,mu,g,Q,R,ap,at,bp,bt,qs,vel_input=True):
    f=lambda *a:[mp.mpf(float(x)) for x in a]
    dt,m,mu,g,Q,R,ap,at,bp,bt,qs=f(dt,m,mu,g,Q,R,ap,at,bp,bt,qs)
    vp=mp.matrix([dt,(0 if vel_input else -dt/mp.mpf(mpu)),0,0]); v=mp.matrix([0,dt/m,dt*mu/m,-dt*mu/m]); vz=mp.matrix([0,0,dt/m,dt/m]); vz0=-dt*g
    H=mp.zeros(4); fv=mp.zeros(4,1)
    def add(a,c,w):
        nonlocal H,fv; H+=w*(a*a.T); fv+=w*c*a
    e=lambda i: mp.matrix([1 if j==i else 0 for j in range(4)])
    add(dt*v,-qs,Q); add(vp,0,Q); add(v,0,Q); add(e(0),0,R); add(e(1),0,ap); add(e(2),0,at); add(e(3),0,at)
    add(v-vp,0,bp); add(vz+mu*v,vz0,bt); add(vz-mu*v,vz0,bt)
    x=mp.lu_solve(H,-fv); 
    vv=(v.T*x)[0]; vzz=(vz.T*x)[0]+vz0
    return x,vv,vzz,mu
worst=0; neg=0; etap=[]
for k in range(500):
    dt=rng.uniform(.01,.2); m=10**rng.uniform(-2.5,0.5); mu=rng.uniform(.1,.9)
    Q,R,ap,at,bp,bt=10**rng.uniform(-3,3,6); qs=rng.uniform(.001,.1)
    x,v,vz,muu=solve(dt,m,1,mu,9.81,Q,R,ap,at,bp,bt,qs)
    D=x[2]-x[3]; r=muu*D/x[1]; pred=2*mu**2*ap/at
    worst=max(worst,abs(float(r/pred)-1))
    ok = v>0 and D>0 and x[2]>0
    neg+= (not ok)
    etap.append((float(vz+muu*v),float(vz-muu*v)))
etap=np.array(etap)
print('velocity input: max rel err',worst,'; cases without v>0, Delta>0, lam_+>0:',neg)
print('eta_+ >0 in',(etap[:,0]>0).mean(),' eta_- <0 in',(etap[:,1]<0).mean())
for mpu in [0.5,2,20]:
    rs=[]
    for k in range(300):
        Q,R,ap,at,bp,bt=10**rng.uniform(-3,3,6)
        x,v,vz,muu=solve(.075,.0226,mpu,.42,9.81,Q,R,ap,at,bp,bt,.03,vel_input=False)
        rs.append(float((muu*(x[2]-x[3])/x[1])/(2*0.42**2*ap/at)))
    rs=np.array(rs); print('force input, m_p',mpu,': share ratio/pred median %.3f, 5-95 %% %.3f..%.3f, min %.3g max %.3g'%(np.median(rs),*np.percentile(rs,[5,95]),rs.min(),rs.max()))
print('--- force input: signs')
for mpu in [0.5,2,20]:
    c=dict(v=0,D=0,lam=0,both=0,share=[]); n=400
    for k in range(n):
        Q,R,ap,at,bp,bt=10**rng.uniform(-3,3,6)
        x,v,vz,muu=solve(.075,.0226,mpu,.42,9.81,Q,R,ap,at,bp,bt,.03,vel_input=False)
        D=x[2]-x[3]; c['v']+=v>0; c['D']+=D>0; c['lam']+=x[1]>0; c['both']+=(v>0 and D>0)
        c['share'].append(float(muu*D/(x[1]+muu*D)))
    s=np.array(c['share']); print('m_p',mpu,'v>0 %.3f  Delta>0 %.3f  lam>0 %.3f  v>0&Delta>0 %.3f ; support share median %.2f, 5-95 %% %.2f..%.2f'%(c['v']/n,c['D']/n,c['lam']/n,c['both']/n,np.median(s),*np.percentile(s,[5,95])))
