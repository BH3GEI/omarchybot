"""Live frames for "在线运行": follow a running recorded episode (DORA_TRACE + DORA_TRACE_LIVE) and keep TRACE_DIR/live.jpg
= third-person view on top, wrist camera below, rendered from the latest live.npy qpos sample.
  $PY viz/tools/liverender.py TRACE_DIR [period_s]      (on a mini; a separate process, so the episode itself is untouched)
Stops when TRACE_DIR/row.json appears (the worker finished) or after 2 h."""
import sys,os,time,json,math
from pathlib import Path
import numpy as np
d=Path(sys.argv[1]);per=float(sys.argv[2]) if len(sys.argv)>2 else 1.0
t_end=time.time()+7200
while not (d/'live.npy').exists():
    if time.time()>t_end or (d/'row.json').exists():sys.exit(0)
    time.sleep(0.5)
import mujoco
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent));import handmount as HM
m=mujoco.MjModel.from_binary_path(str(d/'model.mjb'));da=mujoco.MjData(m)
W,HO,HW=480,360,272
m.vis.global_.offwidth=max(m.vis.global_.offwidth,W);m.vis.global_.offheight=max(m.vis.global_.offheight,HO)
names=[m.joint(j).name for j in range(m.njnt)];yaw=int(m.jnt_qposadr[names.index('base_yaw')])
ro=mujoco.Renderer(m,HO,W);rw=mujoco.Renderer(m,HW,W)
oo=HM.option();MT=HM.Mount(m)   # orbit view as render.py: real jaws + drawn mount, URDF jaw meshes hidden
ow=mujoco.MjvOption();ow.geomgroup[2]=0   # as render.py / server.Twin.images('wrist'): URDF jaw meshes hidden
last=None
while time.time()<t_end:
    try:
        mt=os.path.getmtime(d/'live.npy')
        if mt!=last:
            last=mt;x=np.load(d/'live.npy');t,q=float(x[0]),x[1:]
            da.qpos[:]=q;mujoco.mj_forward(m,da)
            cam=mujoco.MjvCamera();B=da.body('B');cam.lookat[:]=B.xpos+B.xmat.reshape(3,3)@[0.3,0.0,0.05];cam.distance=0.9
            cam.azimuth=math.degrees(q[yaw])+120;cam.elevation=-30
            ro.update_scene(da,cam,oo);MT.add(ro.scene,da);a=ro.render().copy();rw.update_scene(da,'wrist',ow);b=rw.render()
            Image.fromarray(np.vstack([a,b])).save(d/'live.tmp.jpg',quality=78);os.replace(d/'live.tmp.jpg',d/'live.jpg')
            (d/'live.json').write_text(json.dumps(dict(t=round(t,2))))
    except Exception as e:   # a half-written file or a transient read: try again next period
        print('liverender:',e,file=sys.stderr,flush=True)
    if (d/'row.json').exists():break
    time.sleep(per)
