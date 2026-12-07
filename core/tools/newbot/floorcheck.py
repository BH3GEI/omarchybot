import sys,json,glob,os,numpy as np
sys.path.insert(0,'.');import kin
from scipy.spatial.transform import Rotation
c=json.load(open('valve_calib.json'));Rx=Rotation.from_rotvec(c['rotvec']).as_matrix();tx=np.array(c['t']);S=c['depth_scale']
RNG={'1':(1064,2935),'2':(877,3371),'3':(870,3097),'4':(874,3148),'5':(662,3292),'6':(2027,3207)}
A=kin.Arm(RNG,bot='B')
def plane(P,it=300):
    rng=np.random.default_rng(0);best=None
    for _ in range(it):
        a,b,cc=P[rng.choice(len(P),3,replace=False)];n=np.cross(b-a,cc-a);l=np.linalg.norm(n)
        if l<1e-9:continue
        n/=l;d=-n@a;m=np.abs(P@n+d)<0.008
        if best is None or m.sum()>best[0].sum():best=(m,n,d)
    return best
def frames(delta):
    out=[]
    for f in sorted(glob.glob('data/real/B/2026-11-06/wrist/g*.joints.json')):
        tag=f[:-12];j=json.load(open(f))['joints'];raw={k:v['pos'] for k,v in j.items()}
        z=np.load(tag+'.npz');d=z['depth_mm'].astype(float)/1000*S;K=eval(str(z['intrinsics']))
        H,W=d.shape;v,u=np.mgrid[0:H:4,0:W:4];dd=d[::4,::4];m=(dd>0.15)&(dd<1.5)
        P=np.stack([(u-K['cx'])/K['fx']*dd,(v-K['cy'])/K['fy']*dd,dd],-1)[m]
        p,R=kin.CHAIN.forward(A.q(raw)+delta);Rc=R@Rx;pc=p+R@tx
        Q=P@Rc.T+pc
        out.append((os.path.basename(tag),raw,Q))
    return out
if __name__=='__main__':
    for tag,raw,Q in frames(np.array(kin.DELTA['B'])):
        # floor = lowest big horizontal-ish plane: take points with z below median
        m,n,d=plane(Q);n=n*np.sign(n[2]);d=-n@Q[m].mean(0)
        print(tag,{k:raw[k] for k in '234'},'plane frac %.2f n %s h %.3f tilt %.1f'%(m.mean(),np.round(n,3),d,np.degrees(np.arccos(n[2]))))
