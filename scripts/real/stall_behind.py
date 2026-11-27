"""C3-mode samples with the tip behind the pin and a small tracked gap: does the set-point push into the pin?"""
import numpy as np, json, sys, glob, os
rows=[]
for d in sys.argv[1:]:
    try:
        z=np.load(f'{d}/traj.npz',allow_pickle=True); L=[json.loads(l) for l in open(f'{d}/log.jsonl')]
        S=json.load(open(f'{d}/summary.json'))
        goal=np.array(S['args']['goal'][0].split(','),float)[:2]
    except Exception as e:
        continue
    if len(L)<5: continue
    tl=np.array([r["t"] for r in L]); gap=np.array([np.nan if r.get('ee_gap') is None else r['ee_gap'] for r in L])
    t=z['t']; ee=z['ee']; sp=z['sp']; obj=z['obj']; g=np.interp(t,tl,gap)
    c3=z['mode']==0
    dvec=goal-obj[:,:2]; dist=np.linalg.norm(dvec,axis=1); dvec/=np.maximum(dist[:,None],1e-9)
    rel=obj[:,:2]-ee[:,:2]; behind=(rel*dvec).sum(1)/np.maximum(np.linalg.norm(rel,axis=1),1e-9)
    lead=((sp[:,:2]-ee[:,:2])*dvec).sum(1)*1e3
    v=np.gradient(obj[:,:2],t,axis=0); vp=np.linalg.norm(v,axis=1)*1e3
    for lo,hi in ((-0.001,0.001),(0.001,0.005)):
        sel=c3&(behind>0.7)&(g>=lo)&(g<hi)&(dist>0.006)
        if sel.sum(): rows.append((os.path.basename(os.path.dirname(d))+'/'+os.path.basename(d),lo,sel.sum(),np.median(lead[sel]),np.median(vp[sel]),np.median(g[sel])*1e3))
for lo in (-0.001,0.001):
    R=[r for r in rows if r[1]==lo]
    if not R: continue
    n=sum(r[2] for r in R); w=lambda i: np.average([r[i] for r in R],weights=[r[2] for r in R])
    print(f"tracked gap {'-1..1' if lo<0 else '1..5'} mm, behind, C3: {n} samples in {len(R)} pushes | set-point lead {w(3):+.2f} mm | pin speed {w(4):.1f} mm/s | gap {w(5):.2f} mm")
    for r in sorted(R,key=lambda r:-r[2])[:6]: print(f"    {r[0]:28s} n {r[2]:4d} lead {r[3]:+.2f} mm pin {r[4]:.1f} mm/s gap {r[5]:.2f}")
