"""camera-angle trial stills: $PY viz/tools/stills.py TRACE_DIR OUTDIR t az_off,elev,dist ..."""
import sys,json,math
from pathlib import Path
import numpy as np,mujoco
from PIL import Image
d=Path(sys.argv[1]);o=Path(sys.argv[2]);o.mkdir(parents=True,exist_ok=True);tt=float(sys.argv[3])
m=mujoco.MjModel.from_binary_path(str(d/'model.mjb'));da=mujoco.MjData(m);z=np.load(d/'qpos.npz');J=json.loads((d/'meta.json').read_text())['joints']
i=int(np.searchsorted(z['t'],tt));da.qpos[:]=z['q'][i];mujoco.mj_forward(m,da);r=mujoco.Renderer(m,480,640)
for spec in sys.argv[4:]:
    az,el,di=map(float,spec.split(','))
    cam=mujoco.MjvCamera();B=da.body('B');cam.lookat[:]=B.xpos+B.xmat.reshape(3,3)@[0.3,0.0,0.05];cam.distance=di
    cam.azimuth=math.degrees(z['q'][i][J['base_yaw']])+az;cam.elevation=el;r.update_scene(da,cam);Image.fromarray(r.render()).save(o/f'{spec}.jpg')
