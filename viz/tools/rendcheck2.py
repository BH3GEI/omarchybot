"""diagnose rendcheck mismatches: repeat old wrist render, then after each new-loop step; report diff pixels/max."""
import sys,json,math
from pathlib import Path
import numpy as np,mujoco
sys.path.insert(0,str(Path(__file__).resolve().parent));import handmount as HM
d=Path(sys.argv[1]);m=mujoco.MjModel.from_binary_path(str(d/'model.mjb'));da=mujoco.MjData(m)
z=np.load(d/'qpos.npz');t,q=z['t'],z['q'];yaw=json.loads((d/'meta.json').read_text())['joints']['base_yaw']
ro=mujoco.Renderer(m,480,640);rw=mujoco.Renderer(m,362,640);ow=mujoco.MjvOption();ow.geomgroup[2]=0
oo=HM.option();MT=HM.Mount(m);CV=HM.Collision(m)
def W():rw.update_scene(da,'wrist',ow);return rw.render().copy()
def D(a,b):x=np.abs(a.astype(int)-b);return int((x.max(-1)>0).sum()),int(x.max())
n=int(math.floor(t[-1]*10))+1
for k in range(0,n,max(1,n//8)):
    i=min(int(np.searchsorted(t,k/10)),len(t)-1);da.qpos[:]=q[i];mujoco.mj_forward(m,da)
    cam=mujoco.MjvCamera();B=da.body('B');cam.lookat[:]=B.xpos+B.xmat.reshape(3,3)@[0.3,0.0,0.05];cam.distance=0.9;cam.azimuth=math.degrees(q[i][yaw])+120;cam.elevation=-30
    a=W();b=W()
    ro.update_scene(da,cam);ro.render();c=W()
    ro.update_scene(da,cam,oo);MT.add(ro.scene,da);ro.render();e=W()
    with CV:ro.update_scene(da,cam,CV.o);ro.render()
    f=W()
    print(k,'repeat',D(a,b),'after_old_orbit',D(a,c),'after_new_orbit',D(a,e),'after_col',D(a,f),flush=True)
