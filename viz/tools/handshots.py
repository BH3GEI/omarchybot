"""Stills of the orbit-view change: per (trace, t) one PNG with
   video view before (URDF jaws) | after (real jaws + mount) | 显示碰撞体  (top row: the viewer's camera)
   close-ups of the hand, same three                                        (bottom row)
  $PY viz/tools/handshots.py OUT_DIR TRACE_DIR:t1,t2 ...   (mini only)"""
import sys,math,json
from pathlib import Path
import numpy as np,mujoco
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent));import handmount as HM
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True);W,H=640,480
for arg in sys.argv[2:]:
    td,ts=arg.rsplit(':',1);td=Path(td);m=mujoco.MjModel.from_binary_path(str(td/'model.mjb'));da=mujoco.MjData(m)
    z=np.load(td/'qpos.npz');T,Q=z['t'],z['q'];yaw=json.loads((td/'meta.json').read_text())['joints']['base_yaw']
    ro=mujoco.Renderer(m,H,W);ro.update_scene(da);ro.render()   # first frame of a fresh context can be garbage on macOS
    MT=HM.Mount(m);CV=HM.Collision(m);oo=HM.option()
    for t in [float(x) for x in ts.split(',')]:
        i=int(np.abs(T-t).argmin());da.qpos[:]=Q[i];mujoco.mj_forward(m,da)
        B=da.body('B');tcp=da.site('tcp').xpos.copy()
        def cam(close):
            c=mujoco.MjvCamera()
            if close:
                side=float(np.sign(np.cross(B.xmat.reshape(3,3)[:,0],tcp-B.xpos)[2]) or 1)
                c.lookat[:]=tcp;c.distance=0.3;c.azimuth=math.degrees(Q[i][yaw])+90*side;c.elevation=-15
            else:c.lookat[:]=B.xpos+B.xmat.reshape(3,3)@[0.3,0.0,0.05];c.distance=0.9;c.azimuth=math.degrees(Q[i][yaw])+120;c.elevation=-30
            return c
        rows=[]
        for close in (False,True):
            ro.update_scene(da,cam(close));a=ro.render().copy()
            ro.update_scene(da,cam(close),oo);MT.add(ro.scene,da);b=ro.render().copy()
            with CV:ro.update_scene(da,cam(close),CV.o);c=ro.render().copy()
            rows.append(np.hstack([a,b,c]))
        f=out/f'{td.name}_t{T[i]:05.1f}.png';Image.fromarray(np.vstack(rows)).save(f);print('wrote',f)
    ro.close()   # one GL context at a time: a second Renderer for another model reads stale buffers otherwise
