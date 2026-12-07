"""jaw_check.py: twin vs real jaw tips in B's wrist image. The twin's arm is put at the logged raw joints of every
evidence/calib-* frame (same posing as validate_twin.py), the wrist view is rendered the way server.Twin.images does
(URDF jaw meshes hidden), and the tip of each finger = topmost pixel of its segmentation (mean u of the top 3 rows).
Also reports where the URDF fingertips project (the old jaws, hidden from the wrist view because they did not match).
    python sim/jaw_check.py        -> median pixel error per tip; side-by-side images in sim/out/jaw_check/"""
import sys,json,glob;from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path[:0]=[str(HERE),str(HERE.parent/'core')]
import numpy as np,mujoco,cv2,twin,kin
m=mujoco.MjModel.from_xml_string(twin.build('empty'));d=mujoco.MjData(m)
arm=kin.Arm(kin.CAL['B'],'B');I=twin.INTR;R=mujoco.Renderer(m,I['h'],I['w'])
opt=mujoco.MjvOption();opt.geomgroup[2]=0
real={k:np.array(v['uv']) for k,v in json.load(open(HERE/'jaw_tips_B.json'))['B_closed'].items()}
has=lambda n:mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,n)>=0
vis={'left':m.geom('rf_fixed_vis').id,'right':m.geom('rf_moving_vis').id} if has('rf_fixed_vis') else {}
cam=m.camera('wrist').id
def proj(P):
    c=(P-d.cam_xpos[cam])@d.cam_xmat[cam].reshape(3,3);return np.array([I['fx']*c[0]/-c[2]+I['cx'],I['fy']*-c[1]/-c[2]+I['cy']])
out=HERE/'out'/'jaw_check';out.mkdir(parents=True,exist_ok=True);E={'left':[],'right':[]};U={'left':[],'right':[]}
for f in sorted(glob.glob(str(HERE.parent/'core'/'evidence/calib-*/[0-9]*.json'))):
    j=json.load(open(f));raw=j.get('joints_after') or j['joints'];q=arm.q(raw)+arm.delta
    for i,n in enumerate(twin.JOINTS[:5]):d.joint(n).qpos=q[i]
    d.joint('gripper').qpos=arm.grip(raw)
    if vis:d.joint('rf_jaw').qpos=(raw['6']-twin.JAW_REF)*1.919863/(twin.CAL_G[1]-twin.CAL_G[0])   # what the equality holds it at
    mujoco.mj_forward(m,d)
    for side,g in (('left','finger_fixed'),('right','finger_moving')):   # URDF fingertip = far end of the URDF finger box
        gid=m.geom(g).id;p=d.geom_xpos[gid];Rg=d.geom_xmat[gid].reshape(3,3);s=m.geom_size[gid]
        ends=[p+Rg[:,2]*s[2],p-Rg[:,2]*s[2]];tip=max(ends,key=lambda e:-((e-d.cam_xpos[cam])@d.cam_xmat[cam].reshape(3,3))[2])
        U[side].append(np.linalg.norm(proj(tip)-real[side]))
    if not vis:continue
    R.enable_segmentation_rendering();R.update_scene(d,'wrist',opt);seg=R.render()[...,0].copy();R.disable_segmentation_rendering()
    for side,g in vis.items():
        ys,xs=np.nonzero(seg==g)
        if len(ys)==0:E[side].append(np.inf);continue
        top=ys.min();uv=np.array([xs[ys<=top+2].mean(),top]);E[side].append(np.linalg.norm(uv-real[side]))
    if f.endswith('calib-f1/00.json') or f.endswith('calib-w2/05.json'):
        R.update_scene(d,'wrist',opt);rgb=R.render()
        a=cv2.imread(f[:-5]+'.jpg');b=rgb[...,::-1].copy()
        for side in real:cv2.circle(a,tuple(int(x) for x in real[side]),6,(0,0,255),2);cv2.circle(b,tuple(int(x) for x in real[side]),6,(0,0,255),2)
        cv2.imwrite(str(out/f'{Path(f).parent.name}-{Path(f).stem}.jpg'),np.hstack([a,b]))
print('frames',len(U['left']))
for side in real:
    print(f"{side:5s} real tip {real[side].round(1)}  URDF fingertip proj median err {np.median(U[side]):6.1f} px"+(f"  twin finger tip median err {np.median(E[side]):5.1f} px (p90 {np.percentile(E[side],90):.1f})" if vis else ''))
