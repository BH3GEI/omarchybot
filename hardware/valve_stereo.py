"""Runs ON B: depth-scale check by pan stereo. Two RGB-D frames at the viewing pose differing only in pan; the lever
centroid is triangulated from RGB alone (camera poses from FK; a pure pan rotation is exact) and compared with depth."""
import sys,os;sys.path.insert(0,os.path.expanduser('~/valve-skill'))
from valve_bot import *
import valve_run as V
ARM.delta=np.array(kin.DELTA['B'])
cam=Cam();fr=[]
try:
    for dp in (-150,150,0):
        V.joints_path(dict(V.VIEW2,**{'1':V.VIEW2['1']+dp}),f'pan {dp:+d}',correct=False);time.sleep(.3)
        img,D,i,r=cam.read(f'stereo{dp:+d}');m=orange_mask(img)
        vs,us=np.nonzero(m);z=D[vs,us].astype(float)/1000;ok=(z>0.1)&(z<1)
        fr.append((r,i,np.array([us.mean(),vs.mean()]),float(np.median(z[ok]))))
finally:cam.close()
Rx,tx,S,_,_=load_calib()
def ray(r,i,px):
    c,Rc=cam_pose(r);d=Rc@np.array([(px[0]-i['cx'])/i['fx'],(px[1]-i['cy'])/i['fy'],1.0]);return c,d/np.linalg.norm(d)
(c1,d1),(c2,d2)=ray(*fr[0][:3]),ray(*fr[1][:3])
A=np.c_[d1,-d2];t=np.linalg.lstsq(A,c2-c1,rcond=None)[0];P=(c1+t[0]*d1+c2+t[1]*d2)/2
gap=np.linalg.norm((c1+t[0]*d1)-(c2+t[1]*d2))
for k,(r,i,px,zr) in enumerate(fr[:2]):
    c,Rc=cam_pose(r);zc=float((Rc.T@(P-c))[2])
    log(f'frame {k}: baseline {np.linalg.norm(c1-c2):.3f} m; RGB-triangulated optical depth {zc:.3f} m; raw depth {zr:.3f} m -> scale {zc/zr:.3f} (calib uses {S}); ray gap {gap*1000:.1f} mm')
