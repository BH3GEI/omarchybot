"""Render a recorded episode (evalsuite/trace.py) to one MP4: third-person orbit view on top, the wrist camera below.
Video time = sim time (FPS frames per sim second), so the page can seek the video by the events' sim timestamps.
  $PY viz/tools/render.py TRACE_DIR OUT.mp4 [FFMPEG]        (runs on a mini; never on the MBP)
Also writes TRACE_DIR/series.json: true valve angle and base pose every 0.1 s, and (VIZ_COL=0 skips) OUT_col.mp4: the
same video with the orbit view showing the collision geometry (handmount.Collision; the page's "显示碰撞体" switch).
Orbit view (twin-clip): the yellow URDF jaw meshes are hidden and the real jaws + camera case get a drawn mount
(handmount.py, render-time only); the wrist view is rendered exactly as before (= server.Twin.images)."""
import sys,json,math,subprocess,os
from pathlib import Path
import numpy as np,mujoco
sys.path.insert(0,str(Path(__file__).resolve().parent));import taskmeta as TMM,handmount as HM
FPS=10;W=640;HO=480;HW=362   # wrist 848x480 scaled to width 640 (even height for yuv420)
d=Path(sys.argv[1]);out=sys.argv[2]
ff=sys.argv[3] if len(sys.argv)>3 else os.path.expanduser('~/dora/vizvenv/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-macos-aarch64-v9.0')
m=mujoco.MjModel.from_binary_path(str(d/'model.mjb'));da=mujoco.MjData(m)
m.vis.global_.offwidth=max(m.vis.global_.offwidth,W);m.vis.global_.offheight=max(m.vis.global_.offheight,HO)
z=np.load(d/'qpos.npz');t,q=z['t'],z['q'];meta=json.loads((d/'meta.json').read_text())
J=meta['joints'];yaw=J['base_yaw']
task=d.name.split('-')[0] if d.name.split('-')[0] in TMM.TM else 'valve_turn';SERF=TMM.TM[task]['ser'];ctx={}
ro=mujoco.Renderer(m,HO,W);rw=mujoco.Renderer(m,HW,W)
ow=mujoco.MjvOption();ow.geomgroup[2]=0   # same as server.Twin.images('wrist'): URDF jaw meshes hidden
oo=HM.option();MT=HM.Mount(m);COL=os.environ.get('VIZ_COL','1')!='0';CV=HM.Collision(m) if COL else None
n=int(math.floor(t[-1]*FPS))+1
enc=lambda f:subprocess.Popen([ff,'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{HO+HW}','-r',str(FPS),'-i','-',
                    '-c:v','libx264','-pix_fmt','yuv420p','-crf','27','-preset','medium','-g',str(FPS),'-movflags','+faststart',f],stdin=subprocess.PIPE)
outc=out[:-4]+'_col.mp4';p=enc(out);pc=enc(outc) if COL else None
ser=dict(t=[],valve=[],prog=[],base=[],task=task)
for k in range(n):
    tk=k/FPS;i=min(int(np.searchsorted(t,tk)),len(t)-1)
    if i>0 and abs(t[i-1]-tk)<abs(t[i]-tk):i-=1
    da.qpos[:]=q[i];mujoco.mj_forward(m,da)
    cam=mujoco.MjvCamera();B=da.body('B');cam.lookat[:]=B.xpos+B.xmat.reshape(3,3)@[0.3,0.0,0.05];cam.distance=0.9
    cam.azimuth=math.degrees(q[i][yaw])+120;cam.elevation=-30
    ro.update_scene(da,cam,oo);MT.add(ro.scene,da);a=ro.render().copy()
    rw.update_scene(da,'wrist',ow);b=rw.render().copy()
    p.stdin.write(np.vstack([a,b]).tobytes())
    if COL:
        with CV:ro.update_scene(da,cam,CV.o);ac=ro.render().copy()
        pc.stdin.write(np.vstack([ac,b]).tobytes())
    ser['t'].append(round(tk,2));pv=round(SERF(m,da,J,q[i],ctx),2);ser['valve'].append(pv);ser['prog'].append(pv)
    ser['base'].append([round(float(q[i][J['base_x']]),4),round(float(q[i][J['base_y']]),4),round(math.degrees(q[i][yaw]),2)])
p.stdin.close();rc=p.wait()
if COL:pc.stdin.close();rc=rc or pc.wait()
(d/'series.json').write_text(json.dumps(ser))
print('frames',n,'rc',rc,'size',os.path.getsize(out) if os.path.exists(out) else None)
sys.exit(rc)
