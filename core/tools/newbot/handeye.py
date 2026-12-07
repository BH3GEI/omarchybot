"""Self-calibration of new B from multi-pose wrist RGB-D at one base position: point-to-plane ICP across frames.
params: extra joint offsets j2,j3,j4 (rad), camera rotvec delta (3), camera t (3, TCP frame), depth scale."""
import sys,json,glob,os,numpy as np;sys.path.insert(0,'.');import kin
from scipy.spatial.transform import Rotation as Ro;from scipy.optimize import least_squares;from scipy.spatial import cKDTree
SC=os.environ.get('SCRATCH','/tmp/dora-scratch')
c=json.load(open('valve_calib.json'));Rx0=Ro.from_rotvec(c['rotvec']).as_matrix();tx0=np.array(c['t']);S0=c['depth_scale']
RNG={'1':(1064,2935),'2':(877,3371),'3':(870,3097),'4':(874,3148),'5':(662,3292),'6':(2027,3207)};A=kin.Arm(RNG,bot='B')
base=np.array(kin.DELTA['B']);rng=np.random.default_rng(0)
F=[]
for f in sorted([g for g in glob.glob('data/real/B/2026-11-06/wrist/[st]_*.joints.json') if 'home' not in g])+[f'data/real/B/2026-11-06/wrist/{t}.joints.json' for t in ('g2_back','c1','c2','c3','c4')]:
    t=f[:-12];raw={k:v['pos'] for k,v in json.load(open(f))['joints'].items()}
    z=np.load(t+'.npz');d=z['depth_mm'].astype(float)/1000;K=eval(str(z['intrinsics']))
    H,W=d.shape;v,u=np.mgrid[0:H:3,0:W:3];dd=d[::3,::3];m=(dd>0.15)&(dd<1.1)
    P=np.stack([(u-K['cx'])/K['fx']*dd,(v-K['cy'])/K['fy']*dd,dd],-1)[m];P=P[rng.choice(len(P),min(3000,len(P)),replace=False)]
    _,nb=cKDTree(P).query(P,12);N=[]
    for idx in nb:
        Q=P[idx]-P[idx].mean(0);N.append(np.linalg.svd(Q,full_matrices=False)[2][2])
    F.append((os.path.basename(t),raw,P,np.array(N)))
Q0=[A.q(r) for _,r,_,_ in F]
def poses(x):
    dl=base.copy();dl[1:4]+=x[:3];Rx=Ro.from_rotvec(x[3:6]).as_matrix()@Rx0;tx=x[6:9];out=[]
    for q in Q0:
        p,R=kin.CHAIN.forward(q+dl);out.append((R@Rx,p+R@tx))
    return out,x[9]
def world(x):
    ps,s=poses(x);return [(P*s)@Rc.T+pc for (Rc,pc),(_,_,P,_) in zip(ps,F)],[N@Rc.T for (Rc,pc),(_,_,_,N) in zip(ps,F)]
def corr(x,maxd):
    W,Nw=world(x);tr=[cKDTree(w) for w in W];C=[]
    for i in range(len(F)):
        for j in range(len(F)):
            if i==j:continue
            d,k=tr[j].query(W[i],distance_upper_bound=maxd);ok=np.isfinite(d)
            if ok.sum()>100:C.append((i,j,np.nonzero(ok)[0][::2],k[ok][::2]))
    return C
def res(x,C):
    W,Nw=world(x);r=[]
    for i,j,a,b in C:r.append(np.sum(Nw[j][b]*(W[i][a]-W[j][b]),1))
    r=np.concatenate(r);return np.r_[r/np.sqrt(len(r))*30, (x[6:9]-tx0)*0.5]  # weak priors: scale ~1, t near old mount
LOa=np.r_[[-1.3]*3,[-0.5]*3,tx0-0.05];HIa=np.r_[[1.3]*3,[0.5]*3,tx0+0.05]
best=None
for SCALE in (1.04,):
 LO=np.r_[LOa,SCALE-1e-6];HI=np.r_[HIa,SCALE+1e-6]
 for start in [(0,0,-.49),(-.49,0,0),(0,-.49,0)]:
     x=np.r_[start,0,0,0,tx0,SCALE]
     for it,maxd in enumerate([0.10,0.07,0.05,0.04,0.03,0.03,0.02,0.02]):
         C=corr(x,maxd);r=least_squares(res,x,args=(C,),method='trf',bounds=(LO,HI),x_scale=np.r_[[.1]*6,[.02]*3,.05],max_nfev=60);x=r.x
     W,_=world(x);C=corr(x,0.03);rr=np.concatenate([np.abs(np.sum(world(x)[1][j][b]*(W[i][a]-W[j][b]),1)) for i,j,a,b in C])
     allp=np.vstack(W);fl=allp[allp[:,2]<np.percentile(allp[:,2],25)];n=np.linalg.svd(fl-fl.mean(0),full_matrices=False)[2][2];n*=np.sign(n[2])
     print('start',np.degrees(start).round(0),'-> joints deg',np.degrees(x[:3]).round(1),'cam rot deg',np.degrees(x[3:6]).round(1),'t',x[6:9].round(3),'scale %.3f'%x[9],
           '| p2plane median %.1f mm, inlier pairs %d, floor tilt %.1f h %.3f'%(np.median(rr)*1000,len(C),np.degrees(np.arccos(n[2])),-(n@fl.mean(0))),flush=True)
     if best is None or np.median(rr)<best[0]:best=(np.median(rr),x)
x=best[1];json.dump(dict(x=x.tolist(),delta=(base+np.r_[0,x[:3],0]).tolist(),Rx=(Ro.from_rotvec(x[3:6]).as_matrix()@Rx0).tolist(),tx=x[6:9].tolist(),S=x[9]),open(SC+'/newB_cal.json','w'))
