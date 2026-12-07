"""Runs ON robot B: lever too close for depth -> intersect orange-pixel rays with the known horizontal lever plane z=Z
(arm base frame). Usage: valve_rgb.py [Z] (uses saved /tmp/valve-skill/scan-*.jpg/json)"""
import sys,glob,json,numpy as np,cv2
from valve_bot import *
Z=float(sys.argv[1]) if len(sys.argv)>1 else 0.08
def rgb_lever(img,i,r,z=Z):
    m=orange_mask(img)
    if m is None:return None
    vs,us=np.nonzero(m);c,Rc=cam_pose(r)
    d=np.c_[(us-i['cx'])/i['fx'],(vs-i['cy'])/i['fy'],np.ones(len(us))]@Rc.T
    t=(z-c[2])/d[:,2];ok=t>0;P=c+d[ok]*t[ok,None]
    ctr=P.mean(0);ax=np.linalg.svd(P[:,:2]-ctr[:2])[2][0];s=(P[:,:2]-ctr[:2])@ax
    a=ctr[:2]+ax*np.percentile(s,2);b=ctr[:2]+ax*np.percentile(s,98)
    return {'ctr':ctr.round(4).tolist(),'axis':ax.round(3).tolist(),'ends':[a.round(4).tolist(),b.round(4).tolist()],'len':round(float(np.linalg.norm(b-a)),3),'n':int(ok.sum()),'cam':c.round(3).tolist()}
if __name__=='__main__':
    for f in sorted(glob.glob(f'{OUT}/scan-*.json')):
        m=json.load(open(f));r={k:int(v) for k,v in m['joints'].items()};img=cv2.imread(f[:-5]+'.jpg')
        print(f.split('/')[-1],json.dumps(rgb_lever(img,m,r)))
