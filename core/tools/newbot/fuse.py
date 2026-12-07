"""Fuse wrist RGB-D frames into the arm base frame with the plane calibration (B_planecal.json); find objects on the
sill top. usage: fuse.py PREFIX  -> prints clusters (x fwd, y left, z up; m, arm base frame) and writes PREFIX_cloud.npz"""
import sys,os,glob,json,numpy as np;sys.path.insert(0,'.');import kin
from scipy.spatial.transform import Rotation as Ro
from scipy import ndimage
cal=json.load(open('evidence/newbots/B_planecal.json'));x=np.array(cal['x'])
RNG={'1':(1064,2935),'2':(877,3371),'3':(870,3097),'4':(874,3148),'5':(662,3292),'6':(2027,3207)};A=kin.Arm(RNG,bot='B')
Rx=np.array(cal['Rx']);tx=np.array(cal['tx']);S=cal['S'];dl=np.array(cal['delta'])
# floor plane in base frame from the fit
H,tlx,tly,Hs=x[9],x[10],x[11],x[12];up=Ro.from_rotvec([tlx,tly,0]).apply([0,0,1.])
def load(tag):
    f=f'data/real/B/2026-11-06/wrist/{tag}';raw={k:v['pos'] for k,v in json.load(open(f+'.joints.json'))['joints'].items()}
    z=np.load(f+'.npz');d=z['depth_mm'].astype(float)/1000*S;K=eval(str(z['intrinsics']));rgb=z['color_bgr'][...,::-1]
    Hh,W=d.shape;v,u=np.mgrid[0:Hh:2,0:W:2];dd=d[::2,::2];m=(dd>0.15)&(dd<1.5)
    P=np.stack([(u-K['cx'])/K['fx']*dd,(v-K['cy'])/K['fy']*dd,dd],-1)[m];C=rgb[::2,::2][m]
    p,R=kin.CHAIN.forward(A.q(raw)+dl);return P@(R@Rx).T+p+R@tx,C
def cam_pose(raw):
    p,R=kin.CHAIN.forward(A.q(raw)+dl);return R@Rx,p+R@tx
if __name__=='__main__':
    pre=sys.argv[1];Ps,Cs=[],[]
    for f in sorted(glob.glob(f'data/real/B/2026-11-06/wrist/{pre}_*.joints.json')):
        t=os.path.basename(f)[:-12]
        if t.endswith('home'):continue
        P,C=load(t);Ps.append(P);Cs.append(C)
    P=np.vstack(Ps);C=np.vstack(Cs);h=P@up+H   # height above floor
    print('points',len(P),'floor frac %.2f sill-top frac %.2f'%((abs(h)<0.01).mean(),(abs(h-Hs)<0.01).mean()))
    ob=(h>Hs+0.015)&(h<Hs+0.35)
    # occupancy grid 1 cm in x,y
    g=np.floor(P[ob,:2]/0.01).astype(int);mn=g.min(0);G=np.zeros(g.max(0)-mn+1,int);np.add.at(G,tuple((g-mn).T),1)
    lab,n=ndimage.label(ndimage.binary_closing(G>2,iterations=2))
    cl=[]
    for i in range(1,n+1):
        sel=lab[tuple((g-mn).T)]==i
        if sel.sum()<300:continue
        Q=P[ob][sel];hq=h[ob][sel];cq=C[ob][sel]
        cl.append(dict(n=int(sel.sum()),center=np.median(Q,0).round(3).tolist(),xmin=Q[:,0].min().round(3),ymin=Q[:,1].min().round(3),ymax=Q[:,1].max().round(3),
                       top=float(np.percentile(hq,98).round(3)),orange=float(((cq[:,0]>cq[:,1]+40)&(cq[:,0]>cq[:,2]+40)).mean().round(3))))
    for c in sorted(cl,key=lambda c:-c['n'])[:8]:print(c)
    print('sill top height above floor %.3f, floor %.3f below arm base'%(Hs,H))
    np.savez_compressed(f"{os.environ.get('SCRATCH','/tmp/dora-scratch')}/{pre}_cloud.npz",P=P[::3],C=C[::3],h=h[::3])
