"""Runs ON B, offline: joint-zero offsets (j2,j3,j4) + depth scale from three independent kinds of evidence:
(1) floor-plane consistency over all saved RGB-D frames (same floor from any base pose: normals and heights agree),
(2) physical contact: the fixed-jaw tip pressed on the lever tip (blocked motion) at 3 logged poses of run try7,
    lever tip from that run's far view (re-expressed in the camera frame so it moves with the candidate model),
(3) RGB reprojection of the lever between the far view and 6 extended poses (fit-*).
Writes /tmp/valve-skill/fk_fit3.json."""
import sys,os,glob,json;sys.path.insert(0,os.path.expanduser('~/valve-skill'))
from valve_bot import *
import cv2
Rx,tx,S0,_,_=load_calib();OLD=np.array(kin.DELTA['B'])
JTIP=np.array([0,0.012,-0.027])     # fixed-jaw tip in the tcp frame (jaw pixel rays, camera-only)
def T(r,d):p,R=kin.CHAIN.forward(ARM.q(r)+d);return p,R
def camT(r,d):p,R=T(r,d);return p+R@tx,R@Rx
def ld(tag):return np.load(f'{OUT}/{tag}.npy'),json.load(open(f'{OUT}/{tag}.json'))
# (2) contact
V7={'1':2072,'2':1425,'3':3063,'4':1851,'5':1868};tip7=np.array([0.2376,0.0004,-0.087])
c,Rc=camT(V7,OLD);tip7_raw=Rc.T@(tip7-c)/S0     # raw-depth camera coordinates of the lever tip
CONTACT=[{'1':2019,'2':2636,'3':2196,'4':1899,'5':2009},{'1':2019,'2':2696,'3':2097,'4':1929,'5':2009},{'1':2019,'2':2723,'3':2047,'4':1953,'5':2009}]
# (1) floor
fl=[]
for f in sorted(glob.glob(f'{OUT}/*.npy')):
    tag=os.path.basename(f)[:-4]
    try:D,i=ld(tag)
    except Exception:continue
    if 'joints' not in i:continue
    P,_=backproject(D,i,8);P=P[(P[:,2]>0.15)&(P[:,2]<1.2)]
    if len(P)<400:continue
    n,dd,mm=plane_fit(P,iters=150)
    if mm.mean()<0.85:continue
    fl.append((tag,i['joints'],n,dd))
# (3) lever reprojection
D0,i0=ld('fit-far');r0=i0['joints'];m=orange_mask(cv2.imread(f'{OUT}/fit-far.jpg'))
vs,us=np.nonzero(m);z=D0[vs,us].astype(float)/1000;ok=(z>0.1)&(z<1)
Pfar=np.c_[(us[ok]-i0['cx'])*z[ok]/i0['fx'],(vs[ok]-i0['cy'])*z[ok]/i0['fy'],z[ok]]
Pfar=Pfar[np.linalg.norm(Pfar-np.median(Pfar,0),axis=1)<0.08][::3]
lev=[]
for f in sorted(glob.glob(f'{OUT}/fit-[0-9]*.jpg')):
    tag=os.path.basename(f)[:-4];D,i=ld(tag);mk=orange_mask(cv2.imread(f))
    if mk is None or mk.sum()<300:continue
    vs,us=np.nonzero(mk);sel=np.random.default_rng(0).choice(len(vs),min(250,len(vs)),replace=False);lev.append((i['joints'],i,np.c_[us[sel],vs[sel]].astype(float)))
def terms(x):
    d=OLD.copy();d[1:4]=x[:3];s=x[3]
    N=[];H=[]
    for tag,r,n,dd in fl:
        c,Rc=camT(r,d);nb=Rc@n;nb=nb if nb[2]>0 else -nb;N.append(nb);H.append(dd*s-c@nb)
    N=np.array(N);H=np.array(H);nm=N.mean(0);nm/=np.linalg.norm(nm)
    spread=float(np.degrees(np.arccos(np.clip(N@nm,-1,1))).mean());hstd=float(H.std());tilt=float(np.degrees(np.arccos(nm[2])))
    c,Rc=camT(V7,d);tipb=c+Rc@(tip7_raw*s)
    con=[float(np.linalg.norm((lambda pR:pR[0]+pR[1]@JTIP)(T(r,d))-tipb)) for r in CONTACT]
    c0,R0=camT(r0,d);Pb=c0+(Pfar*s)@R0.T;px=[]
    for r,i,obs in lev:
        c,Rc=camT(r,d);Pc=(Pb-c)@Rc;Pc=Pc[Pc[:,2]>0.02]
        if len(Pc)<10:px.append(300.);continue
        q=np.c_[i['fx']*Pc[:,0]/Pc[:,2]+i['cx'],i['fy']*Pc[:,1]/Pc[:,2]+i['cy']]
        dd=np.sqrt(((obs[:,None,:]-q[None,::4,:])**2).sum(-1));px.append(min(300,float(dd.min(1).mean())))
    return dict(spread=spread,hstd=hstd,tilt=tilt,floor_h=float(H.mean()),normal=nm.tolist(),contact=float(np.mean(con)),px=float(np.mean(px)))
def cost(x):
    t=terms(x);return 3*t['spread']+300*t['hstd']+0.3*t['tilt']+300*t['contact']+0.3*t['px']
best=None
for x0 in ([0.437,-0.08,-0.086,1.0],[0.3,0.0,0.0,1.1],[0.217,0.025,-0.086,S0]):
    x=np.array(x0,float);c=cost(x)
    for step in (0.08,0.04,0.02,0.01,0.005):
        imp=True
        while imp:
            imp=False
            for j in range(4):
                for sg in (1,-1):
                    t=x.copy();t[j]+=sg*(step if j<3 else step/2)
                    if not 0.6<t[3]<1.4:continue
                    ct=cost(t)
                    if ct<c-0.01:x,c,imp=t,ct,True
    log('start',x0,'->',np.round(x,4).tolist(),'cost',round(c,2),{k:(round(v,4) if isinstance(v,float) else v) for k,v in terms(x).items() if k!='normal'})
    if best is None or c<best[0]:best=(c,x)
c,x=best
t0=terms(np.r_[OLD[1:4],S0]);t1=terms(x)
log('OLD ',{k:(round(v,4) if isinstance(v,float) else np.round(v,4).tolist()) for k,v in t0.items()})
log('BEST',np.round(x,4).tolist(),{k:(round(v,4) if isinstance(v,float) else np.round(v,4).tolist()) for k,v in t1.items()})
d=OLD.copy();d[1:4]=x[:3]
json.dump({'delta':d.tolist(),'depth_scale':float(x[3]),'floor_n':t1['normal'],'floor_h':t1['floor_h'],'terms':t1,'old_terms':t0,'n_floor':len(fl),'n_lever':len(lev),'n_contact':len(CONTACT)},open(f'{OUT}/fk_fit3.json','w'),indent=1)
