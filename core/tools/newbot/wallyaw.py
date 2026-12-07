"""Robot yaw relative to the sill face from a wrist depth npz: angle of the face normal about the floor normal
(deg, + = face normal points to the camera's right). usage: wallyaw.py file.npz"""
import sys,os,json,numpy as np;sys.path.insert(0,os.path.dirname(__file__))
from planecal import planes
z=np.load(sys.argv[1]);d=z['depth_mm'].astype(float)/1000;K=z['intrinsics'].item() if z['intrinsics'].dtype==object else eval(str(z['intrinsics']))
H,W=d.shape;v,u=np.mgrid[0:H:2,0:W:2];dd=d[::2,::2];m=(dd>0.15)&(dd<1.6)
P=np.stack([(u-K['cx'])/K['fx']*dd,(v-K['cy'])/K['fy']*dd,dd],-1)[m];P=P[np.random.default_rng(0).choice(len(P),min(25000,len(P)),replace=False)]
pl=planes(P);fl=max(pl,key=lambda q:q['cnt']);up=-fl['n']
fwd=np.array([0,0,1.])-up*up[2];fwd/=np.linalg.norm(fwd);right=np.cross(fwd,up)
fr=[q for q in pl if abs(q['n']@up)<0.15 and q['n']@fwd>0.6 and q['cnt']>1200]
if not fr:print(json.dumps({'yaw_deg':None}));sys.exit()
q=min(fr,key=lambda q:q['d']);print(json.dumps({'yaw_deg':round(float(np.degrees(np.arctan2(q['n']@right,q['n']@fwd))),1),'face_m':round(float(q['d']),3),'cnt':q['cnt']}))
