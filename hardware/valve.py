"""Valve helpers (local): look() = wrist depth capture + head snapshot, saved as evidence/valve-<tag>-{wrist,head}.jpg/npy"""
import sys,shutil,subprocess
import numpy as np,json
from pathlib import Path
import depth
def look(tag,head=False):
    depth.capture()
    for e in ('jpg','npy','json'):shutil.copy(f'evidence/B-depth-latest.{e}',f'evidence/valve-{tag}-wrist.{e}')
    if head:subprocess.run(['./b','c','B'],capture_output=True);shutil.copy('evidence/B-now.jpg',f'evidence/valve-{tag}-head.jpg')
def floor():
    D=np.load('evidence/B-depth-latest.npy')/1000;i=json.load(open('evidence/B-depth-latest.json'))
    v,u=np.mgrid[0:480:8,0:848:8];z=D[v,u];m=(z>0)&(v>250)&(v<370)
    x=(u-i['cx'])*z/i['fx'];y=(v-i['cy'])*z/i['fy'];P=np.c_[x[m],y[m],z[m]]
    c=P.mean(0);n=np.linalg.svd(P-c)[2][2]
    if n@c>0:n=-n
    return n,-n@c
def where(u,v,r=3):
    """camera-frame xyz, height above floor, horizontal forward distance"""
    p=np.array(depth.point(u,v,r));n,h=floor();fwd=np.array([0,0,1.])-n*n[2];fwd/=np.linalg.norm(fwd)
    return p.tolist(),round(float(n@p+h),3),round(float(fwd@p),3)
if __name__=='__main__':
    if sys.argv[1]=='look':look(sys.argv[2],len(sys.argv)>3)
    else:
        for a in sys.argv[2:]:u,v=map(int,a.split(','));print(a,where(u,v))
