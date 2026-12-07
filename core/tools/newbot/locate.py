"""Per-frame, FK-free object localisation. For each wrist frame: fit the floor and the sill top from depth (camera
frame), build a level frame (fwd = optical axis projected on the floor, left, up; origin below the camera on the floor),
cluster points standing on the sill top, then rotate by the pan angle (j1 - J1C) into a robot-heading frame.
usage: locate.py TAG [TAG...]  -> per-frame objects (fwd, left, height above floor) in metres."""
import sys,os,json,math,numpy as np
sys.path.insert(0,os.path.dirname(__file__));from planecal import planes
from scipy import ndimage
J1C=1988;TICK=2*math.pi/4095;D='data/real/B/2026-11-06/wrist'
def level(tag):
    z=np.load(f'{D}/{tag}.npz');d=z['depth_mm'].astype(float)/1000;K=eval(str(z['intrinsics']))
    H,W=d.shape;v,u=np.mgrid[0:H,0:W];m=(d>0.15)&(d<1.6)
    P=np.stack([(u-K['cx'])/K['fx']*d,(v-K['cy'])/K['fy']*d,d],-1)[m]
    pl=planes(P[np.random.default_rng(0).choice(len(P),min(30000,len(P)),replace=False)],5)
    cands=[[q for q in pl if abs(q['n']@p['n'])>0.985] for p in pl if p['n'][1]>0.3]
    if not cands:return None,None,None,None
    grp=max(cands,key=lambda g:sum(q['cnt'] for q in g))
    hz=sorted(grp,key=lambda q:-q['d']);fl=hz[0];up=-fl['n']
    fwd=np.array([0,0,1.])-up*up[2];fwd/=np.linalg.norm(fwd);left=np.cross(up,fwd)
    Q=np.c_[P@fwd,P@left,P@up+fl['d']]   # origin on the floor below the camera
    top=[q for q in hz[1:] if 0.08<fl['d']-q['d']<0.2];hs=fl['d']-top[0]['d'] if top else None
    j=json.load(open(f'{D}/{tag}.joints.json'))['joints'];a=-(j['1']['pos']-J1C)*TICK  # raw j1 up = camera turns right (measured)
    R=np.array([[math.cos(a),-math.sin(a),0],[math.sin(a),math.cos(a),0],[0,0,1]])
    return Q@R.T,fl['d'],hs,j
def objects(Q,hs,minpts=150):
    if hs is None:return []
    ob=Q[(Q[:,2]>hs+0.02)&(Q[:,2]<hs+0.30)&(Q[:,0]<1.3)]
    if len(ob)<minpts:return []
    g=np.floor(ob[:,:2]/0.01).astype(int);mn=g.min(0);G=np.zeros(g.max(0)-mn+1,int);np.add.at(G,tuple((g-mn).T),1)
    lab,n=ndimage.label(ndimage.binary_closing(G>1,iterations=1));out=[]
    for i in range(1,n+1):
        s=lab[tuple((g-mn).T)]==i
        if s.sum()<minpts:continue
        o=ob[s];out.append(dict(n=int(s.sum()),fwd=round(float(np.median(o[:,0])),3),left=round(float(np.median(o[:,1])),3),
              w=round(float(np.ptp(o[:,1])),3),depth=round(float(np.ptp(o[:,0])),3),top=round(float(np.percentile(o[:,2],98)),3)))
    return sorted(out,key=lambda o:-o['n'])
if __name__=='__main__':
    for t in sys.argv[1:]:
        Q,hc,hs,j=level(t)
        if Q is None:print(t,'no floor');continue
        print(t,'cam %.3f above floor, sill top %s'%(hc,None if hs is None else round(hs,3)),objects(Q,hs)[:4])
