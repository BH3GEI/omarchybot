"""Hand-eye + joint-zero calibration from scene planes (no target needed). Per wrist RGB-D frame, extract the floor,
the sill top (parallel, ~0.13 m higher) and the sill face (vertical). Unknowns: extra joint offsets j2..j4, camera
rotation delta (3) and translation (3) in the TCP frame, floor height H, floor tilt (2), sill-top height Hs,
face heading psi and offset D (arm base frame). Residuals: predicted vs observed plane normal + offset per frame."""
import sys,json,glob,os,numpy as np;sys.path.insert(0,'.');import kin
from scipy.spatial.transform import Rotation as Ro;from scipy.optimize import least_squares
c=json.load(open('valve_calib.json'));Rx0=Ro.from_rotvec(c['rotvec']).as_matrix();tx0=np.array(c['t']);S=1.04
BOT=os.environ.get('BOT','B')
RNGS={'B':{'1':(1064,2935),'2':(877,3371),'3':(870,3097),'4':(874,3148),'5':(662,3292),'6':(2027,3207)},
      'A':{'1':(1106,2975),'2':(934,3419),'3':(871,3095),'4':(795,3078),'5':(764,3323),'6':(2009,3167)}}
RNG=RNGS[BOT];A=kin.Arm(RNG,bot='B')   # old B geometry model as the starting point for both
base=np.array(kin.DELTA['B']);rng=np.random.default_rng(0)
def planes(P,k=5):
    out=[];P=P.copy()
    for _ in range(k):
        if len(P)<800:break
        best=None
        for _ in range(400):
            a,b,cc=P[rng.choice(len(P),3,replace=False)];n=np.cross(b-a,cc-a);l=np.linalg.norm(n)
            if l<1e-9:continue
            n/=l;m=np.abs(P@n-n@a)<0.007
            if best is None or m.sum()>best.sum():best=m
        Q=P[best];
        if len(Q)<600:break
        n=np.linalg.svd(Q-Q.mean(0),full_matrices=False)[2][2];d=n@Q.mean(0)
        if d<0:n,d=-n,-d          # n points away from camera; d = distance camera->plane
        out.append(dict(n=n,d=d,cnt=len(Q)));P=P[~best]
    return out
def frame(tag):
    f=f'data/real/{BOT}/2026-11-06/wrist/{tag}';raw={k:v['pos'] for k,v in json.load(open(f+'.joints.json'))['joints'].items()}
    z=np.load(f+'.npz');d=z['depth_mm'].astype(float)/1000*S;K=eval(str(z['intrinsics']))
    H,W=d.shape;v,u=np.mgrid[0:H:2,0:W:2];dd=d[::2,::2];m=(dd>0.15)&(dd<1.6)
    P=np.stack([(u-K['cx'])/K['fx']*dd,(v-K['cy'])/K['fy']*dd,dd],-1)[m];P=P[rng.choice(len(P),min(25000,len(P)),replace=False)]
    pl=planes(P)
    # horizontal group = parallel planes with most points
    grp=max(([q for q in pl if abs(q['n']@p['n'])>0.985] for p in pl),key=lambda g:sum(q['cnt'] for q in g))
    up=-grp[0]['n']  # floor normal points from camera down to floor, so 'up' = -n
    hz=sorted(grp,key=lambda q:-q['d']);out={'floor':hz[0]}
    if len(hz)>1 and 0.08<hz[0]['d']-hz[1]['d']<0.2:out['top']=hz[1]
    vert=[q for q in pl if abs(q['n']@up)<0.15 and q['cnt']>1200 and q['d']<1.2]
    fwd=np.array([0,0,1.])-up*up[2];fwd/=np.linalg.norm(fwd);right=np.cross(up,fwd)*-1
    fr=[q for q in vert if q['n']@fwd>0.8];sd=[q for q in vert if abs(q['n']@right)>0.8]
    if fr:out['face']=min(fr,key=lambda q:q['d'])
    if sd:q=min(sd,key=lambda q:q['d']);out['side_'+('r' if q['n']@right>0 else 'l')]=q
    return raw,out
if __name__=='__main__':
 TAGS=([os.path.basename(f)[:-12] for f in sorted(glob.glob('data/real/B/2026-11-06/wrist/[stc]*.joints.json')) if 'home' not in f]+['g2_back']) if BOT=='B' else \
      [os.path.basename(f)[:-12] for f in sorted(glob.glob(f'data/real/{BOT}/2026-11-06/wrist/c_*.joints.json')) if 'home' not in f]
 OBS=[]
 for t in TAGS:
     raw,o=frame(t);OBS.append((t,A.q(raw),o));print(t,{k:(np.round(v['n'],2).tolist(),round(v['d'],3),v['cnt']) for k,v in o.items()})
 def world_planes(x):
     H,tx_,ty_,Hs,psi,D=x[9:15];nf=Ro.from_rotvec([tx_,ty_,0]).apply([0,0,1.])
     Dr,Dl=x[15:17];nr=np.array([np.sin(psi),-np.cos(psi),0.])
     return {'floor':(-nf,H),'top':(-nf,H-Hs),'face':(np.array([np.cos(psi),np.sin(psi),0.]),D),'side_r':(nr,Dr),'side_l':(-nr,Dl)}   # n.p = d for points on plane, n pointing away from arm
 def cam(x,q):
     dl=base.copy();dl[1:4]+=x[:3];p,R=kin.CHAIN.forward(q+dl);Rc=R@Ro.from_rotvec(x[3:6]).as_matrix()@Rx0;return Rc,p+R@x[6:9]
 def res(x):
     W=world_planes(x);r=[]
     for t,q,o in OBS:
         Rc,pc=cam(x,q)
         for k,v in o.items():
             nw,dw=W[k];nc=Rc.T@nw;dc=dw-nw@pc   # plane in camera frame: nc.p = dc
             r+=list((nc-v['n'])*1.0)+[(dc-v['d'])*10]
     return np.r_[r,(x[6:9]-tx0)/0.01*0.05,x[3:6]/np.radians(3)*0.05]
 x0=np.r_[0,0,-0.49,0,0,0,tx0,0.23,0,0,0.13,0,0.6,0.5,0.5]
 lo=np.r_[[-1.3]*3,[-0.6]*3,tx0-0.06,0.1,-0.1,-0.1,0.05,-1.0,0.2,0.05,0.05];hi=np.r_[[1.3]*3,[0.6]*3,tx0+0.06,0.5,0.1,0.1,0.25,1.0,1.5,2.0,2.0]
 best=None
 for s in [(0,0,-.49),(-.49,0,0),(0,-.49,0),(.4,-.4,-.49),(-.3,.3,-.49)]:
     x=x0.copy();x[:3]=s;r=least_squares(res,x,bounds=(lo,hi),loss='soft_l1',f_scale=0.05,max_nfev=3000)
     rr=r.fun[:-6].reshape(-1,4);print('start',np.degrees(s).round(0),'-> j2..j4 %s cam rot %s t %s | H %.3f Hs %.3f psi %.1f D %.3f tilt %s side %s | normal err med %.2f deg, offset err med %.1f mm, cost %.4f'%(
         np.degrees(r.x[:3]).round(1),np.degrees(r.x[3:6]).round(1),r.x[6:9].round(3),r.x[9],r.x[12],np.degrees(r.x[13]),r.x[14],np.degrees(r.x[10:12]).round(1),r.x[15:17].round(3),
         np.degrees(np.median(np.linalg.norm(rr[:,:3],axis=1))),np.median(np.abs(rr[:,3]))/10*1000,r.cost),flush=True)
     if best is None or r.cost<best.cost:best=r
 J=best.jac;cov=np.linalg.pinv(J.T@J)*2*best.cost/max(1,len(best.fun)-len(best.x));print('1-sigma deg j2..j4',np.degrees(np.sqrt(np.diag(cov))[:3]).round(2),'cam rot',np.degrees(np.sqrt(np.diag(cov))[3:6]).round(2),'t mm',(np.sqrt(np.diag(cov))[6:9]*1000).round(1))
 json.dump(dict(x=best.x.tolist(),delta=(base+np.r_[0,best.x[:3],0]).tolist(),Rx=(Ro.from_rotvec(best.x[3:6]).as_matrix()@Rx0).tolist(),tx=best.x[6:9].tolist(),S=S),open(f'evidence/newbots/{BOT}_planecal.json','w'),indent=1)
 