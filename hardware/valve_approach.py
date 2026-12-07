"""Runs ON B: drive the base until the orange lever centre sits at (X,Y) in the arm base frame (closed loop on depth).
argv: X Y [tol]. Prints lever estimates; saves frames approach-NN."""
import sys,os;sys.path.insert(0,os.path.expanduser('~/valve-skill'))
from valve_bot import *
X,Y=float(sys.argv[1]),float(sys.argv[2]);tol=float(sys.argv[3]) if len(sys.argv)>3 else 0.02
V=0.05
cam=Cam()
try:
    for k in range(12):
        img,D,i,r=cam.read(f'approach-{k:02d}');L=lever(img,D,i,r)
        if not L or 'ctr' not in L:log('lever not seen',L);break
        L.pop('P');c=np.array(L['ctr']);log('lever',L)
        dx,dy=c[0]-X,c[1]-Y
        if abs(dx)<tol and abs(dy)<tol:log('ARRIVED',c.round(3));break
        if c[0]<0.17:log('too close, stop');break
        d=math.hypot(dx,dy);step=min(d,0.12);t=max(0.4,min(3,step/V))
        vel([dx/d*step/t,dy/d*step/t,0],t,f'base step {step:.3f}m')
        time.sleep(0.3)
finally:cam.close()
