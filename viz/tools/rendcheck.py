"""twin-clip: prove the orbit-view changes (handmount.Mount / option / Collision) are render-only.
For each trace: every STEP-th frame, render the wrist view the old way (58085a8 render.py = server.Twin.images('wrist'):
geomgroup[2]=0, nothing else) and inside the new render.py loop (orbit with option()+Mount.add, wrist, then the
Collision variant), and compare the wrist frames bit for bit; also hash the model and data before/after.
  $PY viz/tools/rendcheck.py OUT.json TRACE_DIR [STEP=env]      (mini only; ONE trace per process: re-creating
  Renderers for a second model in the same process gives spurious wrist differences, rendcheck2.py shows none)"""
import sys,json,math,os,hashlib
from pathlib import Path
import numpy as np,mujoco
sys.path.insert(0,str(Path(__file__).resolve().parent));import handmount as HM
STEP=int(os.environ.get('STEP','10'));W,HO,HW=640,480,362
def mhash(m):
    h=hashlib.sha1()
    for k in ('geom_rgba','geom_matid','geom_group','geom_contype','geom_conaffinity','geom_size','body_mass','dof_damping','dof_frictionloss'):h.update(np.ascontiguousarray(getattr(m,k)).tobytes())
    h.update(np.array([m.vis.scale.contactwidth,m.vis.scale.contactheight,m.vis.map.znear,m.stat.extent]).tobytes());return h.hexdigest()
res=[]
for tr in sys.argv[2:]:
    d=Path(tr);m=mujoco.MjModel.from_binary_path(str(d/'model.mjb'));da=mujoco.MjData(m)
    z=np.load(d/'qpos.npz');t,q=z['t'],z['q'];yaw=json.loads((d/'meta.json').read_text())['joints']['base_yaw']
    ro=mujoco.Renderer(m,HO,W);rw=mujoco.Renderer(m,HW,W)
    ow=mujoco.MjvOption();ow.geomgroup[2]=0
    h0=mhash(m);oo=HM.option();MT=HM.Mount(m);CV=HM.Collision(m)
    n=int(math.floor(t[-1]*10))+1;nf=same=0;orbit_diff=0;dh=0
    for k in range(0,n,STEP):
        i=min(int(np.searchsorted(t,k/10)),len(t)-1);da.qpos[:]=q[i];mujoco.mj_forward(m,da)
        cam=mujoco.MjvCamera();B=da.body('B');cam.lookat[:]=B.xpos+B.xmat.reshape(3,3)@[0.3,0.0,0.05];cam.distance=0.9
        cam.azimuth=math.degrees(q[i][yaw])+120;cam.elevation=-30
        s0=hashlib.sha1(da.xpos.tobytes()+da.geom_xpos.tobytes()+da.qpos.tobytes()).digest()
        # old
        ro.update_scene(da,cam);a0=ro.render().copy();rw.update_scene(da,'wrist',ow);b0=rw.render().copy()
        # new (render.py loop)
        ro.update_scene(da,cam,oo);MT.add(ro.scene,da);a1=ro.render().copy();rw.update_scene(da,'wrist',ow);b1=rw.render().copy()
        with CV:ro.update_scene(da,cam,CV.o);ac=ro.render().copy()
        # wrist again after the collision variant (state restored?)
        rw.update_scene(da,'wrist',ow);b2=rw.render().copy()
        dh+=hashlib.sha1(da.xpos.tobytes()+da.geom_xpos.tobytes()+da.qpos.tobytes()).digest()!=s0
        nf+=1;same+=bool(np.array_equal(b0,b1) and np.array_equal(b0,b2));orbit_diff+=bool(not np.array_equal(a0,a1))
    r=dict(trace=d.name,frames=nf,wrist_bit_identical=same,orbit_changed=orbit_diff,data_changed=int(dh),model_hash_same=mhash(m)==h0,mount_ok=MT.ok)
    print(r,flush=True);res.append(r)
Path(sys.argv[1]).parent.mkdir(parents=True,exist_ok=True);Path(sys.argv[1]).write_text(json.dumps(res,indent=1))
