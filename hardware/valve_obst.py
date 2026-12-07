"""Runs ON robot B: from saved scan frames, obstacle points (>3 cm above floor) in the arm base frame -> nearest x per y band"""
import sys,glob,json,numpy as np
from valve_bot import *
pts=[]
for f in sorted(glob.glob(f'{OUT}/scan-*.npy')):
    D=np.load(f);m=json.load(open(f[:-4]+'.json'));r={k:int(v) for k,v in m['joints'].items()}
    Pc,_=backproject(D,m,4);P=to_base(Pc,r);h=height(P);P=P[(h>0.03)&(h<0.6)];pts.append(P)
P=np.vstack(pts);h=height(P)
for y0 in np.arange(-0.25,0.30,0.05):
    s=P[(P[:,1]>=y0)&(P[:,1]<y0+0.05)]
    if len(s)>30:
        hs=height(s);print(f'y {y0:+.2f}..{y0+.05:+.2f}: n={len(s):5d} x_min={np.percentile(s[:,0],2):.3f} top_h={np.percentile(hs,98):.3f}')
