"""Runs ON robot B: folded-arm scan with the wrist RGB-D (pan x wrist-pitch grid), find the orange lever anywhere
(no floor-height assumption), print its base-frame centre/ends. Images -> /tmp/valve-skill/scan-*.jpg"""
import sys,json,numpy as np
from valve_bot import *
P1=int(sys.argv[1]) if len(sys.argv)>1 else 2074
cam=Cam();best=None
try:
    for j4 in [int(a) for a in (sys.argv[2] if len(sys.argv)>2 else "1560,1460,1360").split(",")]:
        for d1 in [int(a) for a in (sys.argv[3] if len(sys.argv)>3 else "0,150").split(",")]:
            joints_path({'1':P1+d1,'4':j4},'scan',correct=False,tol=400)
            img,D,i,r=cam.read(f'scan-{j4}-{d1:+d}');L=lever(img,D,i,r)
            if L:
                L.pop('P',None);L['h_above_floor']=L.get('h_above_floor');print('SEEN',j4,d1,json.dumps(L),flush=True)
                if 'ctr' in L and (best is None or L['n3d']>best[2]['n3d']):best=(j4,d1,L)
            else:print('none',j4,d1,flush=True)
finally:
    cam.close()
print('BEST',json.dumps(best))
