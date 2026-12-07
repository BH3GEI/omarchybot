"""Runs ON B, offline on saved frames: joint-zero offsets (j2,j3,j4) from (a) lever reprojection between the far view and
extended poses (fit-*), (b) floor-plane consistency over every saved frame (same floor, any base pose): normals agree,
heights agree, small tilt. Writes /tmp/valve-skill/fk_fit2.json."""
import sys,os,glob,json;sys.path.insert(0,os.path.expanduser('~/valve-skill'))
from valve_bot import *
Rx,tx,S,_,_=load_calib()
def T(r,d):p,R=kin.CHAIN.forward(ARM.q(r)+d);return p+R@tx,R@Rx
def ld(tag):return np.load(f'{OUT}/{tag}.npy'),json.load(open(f'{OUT}/{tag}.json'))
import cv2
D0,i0=ld('fit-far');r0=i0['joints'];img=cv2.imread(f'{OUT}/fit-far.jpg');m=orange_mask(img)
vs,us=np.nonzero(m);z=D0[vs,us].astype(float)/1000;ok=(z>0.1)&(z<1)
Pfar=np.c_[(us[ok]-i0['cx'])*z[ok]/i0['fx'],(vs[ok]-i0['cy'])*z[ok]/i0['fy'],z[ok]]*S
Pfar=Pfar[np.linalg.norm(Pfar-np.median(Pfar,0),axis=1)<0.06][::3]
lev=[]
for f in sorted(glob.glob(f'{OUT}/fit-[0-9]*.jpg')):
    tag=os.path.basename(f)[:-4];D,i=ld(tag);m=orange_mask(cv2.imread(f))
    if m is None or m.sum()<300:continue
    vs,us=np.nonzero(m);sel=np.random.default_rng(0).choice(len(vs),min(300,len(vs)),replace=False);lev.append((i['joints'],i,np.c_[us[sel],vs[sel]].astype(float)))
fl=[]
for f in sorted(glob.glob(f'{OUT}/*.npy')):
    tag=os.path.basename(f)[:-4]
    try:D,i=ld(tag)
    except Exception:continue
    if 'joints' not in i:continue
    P,_=backproject(D,i,8);P=P[(P[:,2]>0.15)&(P[:,2]<1.2)]
    if len(P)<400:continue
    n,d,mm=plane_fit(P,iters=150)
    if mm.mean()<0.85:continue
    fl.append((tag,i['joints'],n,d*S))
log('lever frames',len(lev),'floor frames',len(fl),[t for t,*_ in fl])
def lever_cost(d):
    c0,R0=T(r0,d);Pb=c0+Pfar@R0.T;tot=[]
    for r,i,px in lev:
        c,Rc=T(r,d);Pc=(Pb-c)@Rc/S;Pc=Pc[Pc[:,2]>0.02]
        if len(Pc)<10:tot.append(400.);continue
        q=np.c_[i['fx']*Pc[:,0]/Pc[:,2]+i['cx'],i['fy']*Pc[:,1]/Pc[:,2]+i['cy']]
        dd=np.sqrt(((px[:,None,:]-q[None,::4,:])**2).sum(-1));a=dd.min(1).mean()
        inn=(q[::4,0]>=0)&(q[::4,0]<848)&(q[::4,1]>=0)&(q[::4,1]<480);b=dd.min(0)[inn].mean() if inn.any() else 200.
        tot.append(min(400,(a+b)/2))
    return float(np.mean(tot))
def floor_terms(d):
    N=[];H=[]
    for tag,r,n,dist in fl:
        c,Rc=T(r,d);nb=Rc@n;nb=nb if nb[2]>0 else -nb;N.append(nb);H.append(c@nb-dist)   # plane nb.p = H  (H = -h)
    N=np.array(N);H=np.array(H);nm=N.mean(0);nm/=np.linalg.norm(nm)
    spread=np.degrees(np.arccos(np.clip(N@nm,-1,1))).mean();tilt=np.degrees(np.arccos(nm[2]))
    return spread,float(H.std()),tilt,nm,float(H.mean())
MODE=os.environ.get('FITMODE','both')
def cost(d):
    sp,hs,tilt,_,_=floor_terms(d)
    return (0 if MODE=='floor' else lever_cost(d))+3*sp+300*hs+(0.5 if MODE!='floor' else 0.2)*tilt
best=None
for start in (np.array(kin.DELTA['B']),np.array([0,0.0169,0.1854,0.2344,0]),np.array([0,0.1,0.1,0.1,0])):
    d=start.astype(float).copy();c=cost(d)
    for step in (0.08,0.04,0.02,0.01,0.005):
        imp=True
        while imp:
            imp=False
            for j in (1,2,3):
                for sg in (1,-1):
                    t=d.copy();t[j]+=sg*step;ct=cost(t)
                    if ct<c-0.02:d,c,imp=t,ct,True
    log('start',start.round(3).tolist(),'->',d.round(4).tolist(),'cost',round(c,2))
    if best is None or c<best[0]:best=(c,d)
c,d=best
for name,dd in (('old',np.array(kin.DELTA['B'])),('best',d)):
    sp,hs,tilt,nm,Hm=floor_terms(dd);log(name,dd.round(4).tolist(),'lever px',round(lever_cost(dd),1),'floor normal spread deg',round(sp,2),'height std mm',round(hs*1000,1),'tilt deg',round(tilt,2),'normal',nm.round(4).tolist(),'h',round(-Hm,4))
sp,hs,tilt,nm,Hm=floor_terms(d)
json.dump({'mode':MODE,'delta':d.tolist(),'floor_n':nm.tolist(),'floor_h':-Hm,'lever_px':lever_cost(d),'floor_spread_deg':sp,'floor_h_std':hs,'n_lever':len(lev),'n_floor':len(fl)},open(f'{OUT}/fk_fit2_{MODE}.json','w'))
if len(sys.argv)>1:
    for name,dd in (('old',np.array(kin.DELTA['B'])),('best',d)):
        print(name)
        for tag,r,n,dist in fl:
            c,Rc=T(r,dd);nb=Rc@n;nb=nb if nb[2]>0 else -nb;print(f'  {tag:14s} h={dist-(c@nb):.3f} tilt={np.degrees(np.arccos(nb[2])):.1f} cam_z={c[2]:.3f}')
    for js in ({'1':1935,'2':3013,'3':1332,'4':2546,'5':1921,'6':2749},{'1':2046,'2':2608,'3':2243,'4':1886,'5':2038,'6':2750}):
        for name,dd in (('old',np.array(kin.DELTA['B'])),('best',d)):
            p,R=kin.CHAIN.forward(ARM.q(js)+dd);print('grasp pose',name,'tcp',p.round(3))
