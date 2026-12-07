"""Runs ON robot B: raise the camera to a high viewing pose (TCP xyz, pitch) and measure the lever with DEPTH, then rest.
Usage: valve_view.py x y z pitch [tag]"""
import sys,json,numpy as np
from valve_run import *
x,y,z,p=map(float,sys.argv[1:5]);tag=sys.argv[5] if len(sys.argv)>5 else 'view'
lease(60);cam=Cam()
try:
    move_to([x,y,z],p,1867,'view high')
    for k in range(2):
        img,D,i,r=cam.read(f'{tag}{k}');L=lever(img,D,i,r)
        if L:L.pop('P',None)
        print('LEVER',json.dumps(L),flush=True)
finally:
    cam.close();joints_path(REST,'rest')
