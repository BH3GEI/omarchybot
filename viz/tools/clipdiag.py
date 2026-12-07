"""Clipping (geometric penetration) diagnosis of a recorded episode (evalsuite/trace.py: model.mjb + qpos.npz). Runs on a mini.
  $PY viz/tools/clipdiag.py TRACE_DIR OUT_DIR [--grid GRID.jpg] [--t 12.3,45.6] [--auto N]
For every recorded sample (0.1 s) it replays qpos (mj_forward, same state the video shows) and measures
  phys    real contacts (d.contact): geom pair, dist (<0 = penetration)
  ghost   robot visual geoms (meshes the video shows, no collision) vs world geoms: signed distance (mj_geomDistance)
  excl    pairs that never collide by contype/conaffinity: robot collision geoms vs chassis, vs non-colliding world
          geoms (zone, door post); robot visual vs chassis
  near    wrist camera: closest surface along a 33x19 ray grid over the image vs the near clip plane
Writes OUT_DIR/summary.json (per pair: max penetration, time, #samples) and overlay PNGs at the requested / worst times:
4 panels = video view | collision view (robot collision boxes red, robot visual ghosted, world 50 %) around the TCP |
wrist as rendered | wrist with a 1 mm near plane.  --grid: find the sample times of the 16 tiles of a 4x4 contact sheet
(viz grid of the video: tiles 640x842 scaled) by matching the third-person view, and render those."""
import sys,json,math,argparse
from pathlib import Path
import numpy as np,mujoco

ap=argparse.ArgumentParser();ap.add_argument('trace');ap.add_argument('out');ap.add_argument('--grid');ap.add_argument('--t',default='')
ap.add_argument('--auto',type=int,default=4);ap.add_argument('--tiles',default='');ap.add_argument('--stride',type=int,default=1)
a=ap.parse_args()
d=Path(a.trace);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
m=mujoco.MjModel.from_binary_path(str(d/'model.mjb'));da=mujoco.MjData(m)
z=np.load(d/'qpos.npz');T,Q=z['t'],z['q'];meta=json.loads((d/'meta.json').read_text());yaw_adr=meta['joints']['base_yaw']
W,HO,HW=640,480,362
m.vis.global_.offwidth=max(m.vis.global_.offwidth,1280);m.vis.global_.offheight=max(m.vis.global_.offheight,960)

bid_B=m.body('B').id
def in_B(b):
    while b>0:
        if b==bid_B:return True
        b=m.body_parentid[b]
    return False
def gname(g):
    n=m.geom(g).name;b=m.body(m.geom_bodyid[g]).name
    return f'{b}/{n}' if n else f'{b}/#{g}'
NG=m.ngeom;robot=[g for g in range(NG) if in_B(m.geom_bodyid[g])]
chassis=[g for g in robot if m.geom_contype[g]==8]
rcol=[g for g in robot if m.geom_contype[g]&2]
rvis=[g for g in robot if g not in chassis and m.geom_contype[g]==0 and m.geom_conaffinity[g]==0 and m.geom_group[g] in (0,1,2) and m.geom_rgba[g][3]>0]
housing=[g for g in rvis if m.geom(g).name=='cam_box']          # the real wrist camera's case: a solid object without collision
urdfjaw=[g for g in rvis if m.geom_group[g]==2]                  # URDF jaw meshes (group 2): orbit view only, no collision
rvis=[g for g in rvis if g not in housing]
world=[g for g in range(NG) if not in_B(m.geom_bodyid[g])]
wcol=[g for g in world if m.geom_contype[g] or m.geom_conaffinity[g]]
wnocol=[g for g in world if g not in wcol]
def collide(g1,g2):return bool((m.geom_contype[g1]&m.geom_conaffinity[g2]) or (m.geom_contype[g2]&m.geom_conaffinity[g1]))
info=dict(extent=float(m.stat.extent),znear_rel=float(m.vis.map.znear),znear_m=float(m.vis.map.znear*m.stat.extent),zfar_m=float(m.vis.map.zfar*m.stat.extent),
          robot_collision=[gname(g) for g in rcol],robot_visual=[gname(g) for g in rvis],chassis=[gname(g) for g in chassis],
          world_nocollision=[gname(g) for g in wnocol],timestep=float(m.opt.timestep))
PAIRS=[('ghost',g1,g2) for g1 in rvis for g2 in world]+[('housing',g1,g2) for g1 in housing for g2 in world+chassis]+[('excl',g1,g2) for g1 in rcol for g2 in chassis+wnocol]+[('excl_vis',g1,g2) for g1 in rvis for g2 in chassis]
cam_id=m.camera('wrist').id;cam_body=m.cam_bodyid[cam_id]
fx,fy=[float(v) for v in m.cam_intrinsic[cam_id][:2]] if hasattr(m,'cam_intrinsic') else (None,None)
res=m.cam_resolution[cam_id];
GG=np.array([1,1,0,0,0,0],np.uint8)   # groups the wrist camera renders (server.Twin.images hides group 2)
def wrist_rays():
    """min hit distance over a ray grid covering the wrist image (camera frame: -z forward, x right, y up)"""
    p=da.cam_xpos[cam_id];R=da.cam_xmat[cam_id].reshape(3,3)
    fovy=m.cam_fovy[cam_id];asp=res[0]/res[1];ty=math.tan(math.radians(fovy)/2)
    best=(1e9,None,None);gid=np.zeros(1,np.int32)
    for v in np.linspace(-1,1,19):
        for u in np.linspace(-1,1,33):
            dc=np.array([u*ty*asp,v*ty,-1.0]);dw=R@dc;dw/=np.linalg.norm(dw)
            r=mujoco.mj_ray(m,da,p,dw,GG,1,cam_body,gid)
            if r>=0:
                depth=r*abs(dc[2]/np.linalg.norm(dc))   # z-depth (what the near plane clips)
                if depth<best[0]:best=(depth,gname(int(gid[0])),(round(u,2),round(v,2)))
    return best
fromto=np.zeros(6)
def scan_sample(i):
    da.qpos[:]=Q[i];mujoco.mj_forward(m,da);rec={'phys':{},'ghost':{},'housing':{},'excl':{},'excl_vis':{}}
    for c in da.contact[:da.ncon]:
        k=f'{gname(c.geom1)} | {gname(c.geom2)}';rec['phys'][k]=min(rec['phys'].get(k,1),float(c.dist))
    for kind,g1,g2 in PAIRS:
        if m.geom_type[g2]==mujoco.mjtGeom.mjGEOM_PLANE and m.geom_type[g1]==mujoco.mjtGeom.mjGEOM_PLANE:continue
        dist=mujoco.mj_geomDistance(m,da,g1,g2,0.01,fromto)
        if dist<0.01:rec[kind][f'{gname(g1)} | {gname(g2)}']=float(dist)
    rec['near']=wrist_rays();return rec

idx=list(range(0,len(T),a.stride));summ={k:{} for k in ('phys','ghost','housing','excl','excl_vis')};near=[];per=[]
for i in idx:
    r=scan_sample(i);near.append((float(T[i]),)+tuple(r['near']));worst={}
    for k in summ:
        for pair,dist in r[k].items():
            s=summ[k].setdefault(pair,dict(min=1.0,t=None,n_pen1mm=0,n_pen5mm=0,n_touch=0))
            if dist<s['min']:s['min']=round(dist,4);s['t']=round(float(T[i]),2)
            s['n_touch']+=dist<0.001;s['n_pen1mm']+=dist<-0.001;s['n_pen5mm']+=dist<-0.005
        worst[k]=min(r[k].values()) if r[k] else None
    per.append(dict(t=round(float(T[i]),2),**{k:(round(v,4) if v is not None else None) for k,v in worst.items()},near=round(r['near'][0],4)))
for k in summ:summ[k]=dict(sorted(summ[k].items(),key=lambda kv:kv[1]['min']))
nz=np.array([n[1] for n in near]);zn=info['znear_m']
info['near_stats']=dict(min=float(nz.min()),n_below_znear=int((nz<zn).sum()),n=len(nz),worst=[n for n in sorted(near,key=lambda n:n[1])[:5]])
(out/'summary.json').write_text(json.dumps(dict(info=info,pairs=summ),indent=1,default=str))
(out/'per_sample.json').write_text(json.dumps(per))
print(json.dumps(info,default=str)[:1500])
for k in summ:
    print('==',k);[print(f'  {v["min"]*1000:7.1f} mm  t={v["t"]}  pen>1mm:{v["n_pen1mm"]} pen>5mm:{v["n_pen5mm"]}  {p}') for p,v in list(summ[k].items())[:12]]

# ---------------------------------------------------------------- rendering
ro=mujoco.Renderer(m,HO,W);rw=mujoco.Renderer(m,HW,W)
rgba0=m.geom_rgba.copy()
def view_cam(i,dist=0.9,az=120,el=-30,look=None):
    cam=mujoco.MjvCamera();B=da.body('B')
    cam.lookat[:]=look if look is not None else B.xpos+B.xmat.reshape(3,3)@[0.3,0.0,0.05]
    cam.distance=dist;cam.azimuth=math.degrees(Q[i][yaw_adr])+az;cam.elevation=el;return cam
def render_set(i,tag):
    da.qpos[:]=Q[i];mujoco.mj_forward(m,da)
    o=mujoco.MjvOption();ow=mujoco.MjvOption();ow.geomgroup[2]=0
    p1=(ro.update_scene(da,view_cam(i),o),ro.render())[1].copy()
    # close-up of the hand from the side, twice: as the video draws it, and what the physics sees (robot collision geoms
    # red, the camera case dark (no collision), every other robot geom hidden, world translucent blue, contact points)
    tcp=(da.site('tcp').xpos+da.geom_xpos[m.geom('cam_box').id])/2   # between the URDF tool point and the camera case
    side=float(np.sign(np.cross(da.body('B').xmat.reshape(3,3)[:,0],tcp-da.body('B').xpos)[2]) or 1)   # look from the outer side
    vc=view_cam(i,0.38,90*side,-15,tcp)
    ro.update_scene(da,vc,o);p2=ro.render().copy()
    for g in range(NG):
        if in_B(m.geom_bodyid[g]):m.geom_rgba[g][3]=0
    for g in rcol:m.geom_rgba[g]=[1,0.1,0.1,0.95]
    for g in housing:m.geom_rgba[g]=[0.05,0.05,0.05,0.85]
    for g in world:m.geom_rgba[g]=[0.45,0.6,0.85,0.3] if g!=0 else rgba0[g]
    oc=mujoco.MjvOption();oc.geomgroup[3]=1;oc.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT]=1
    ro.update_scene(da,vc,oc);p2b=ro.render().copy()
    m.geom_rgba[:]=rgba0
    rw.update_scene(da,'wrist',ow);p3=rw.render().copy()
    zn0=m.vis.map.znear;m.vis.map.znear=0.001/m.stat.extent
    rw2=mujoco.Renderer(m,HW,W);rw2.update_scene(da,'wrist',ow);p4=rw2.render().copy();rw2.close();m.vis.map.znear=zn0
    pad=lambda im:np.vstack([im,np.full((HO-im.shape[0],W,3),255,np.uint8)])
    img=np.vstack([np.hstack([p1,p2,p2b]),np.hstack([pad(p3),pad(p4),np.full((HO,W,3),255,np.uint8)])])
    from PIL import Image,ImageDraw
    im=Image.fromarray(img);dr=ImageDraw.Draw(im)
    r=scan_sample(i)
    lines=[f'{d.name} t={T[i]:.1f}s [{tag}]  panels: video | hand as drawn | physics (red=robot collision, dark=camera case: no collision, blue=world) || wrist | wrist znear=1mm']
    for k in ('phys','ghost','housing','excl','excl_vis'):
        for pair,dist in sorted(r[k].items(),key=lambda kv:kv[1])[:5]:
            if dist<0.002:lines.append(f'{k:8s} {dist*1000:6.1f} mm  {pair}')
    lines.append(f"wrist nearest surface {r['near'][0]*1000:.1f} mm ({r['near'][1]}), near plane {zn*1000:.1f} mm")
    for j,l in enumerate(lines):dr.text((W*2+10,HO+10+j*14),l,fill=(0,0,0))
    fn=out/f'{tag}_t{T[i]:06.1f}.png';im.save(fn);print('wrote',fn);return fn

times=[float(x) for x in a.t.split(',') if x]
if a.grid:
    from PIL import Image
    G=np.asarray(Image.open(a.grid).convert('RGB')).astype(np.float32);th,tw=G.shape[0]//4,G.shape[1]//4
    tiles=[G[r*th:r*th+int(th*480/842),c*tw:(c+1)*tw] for r in range(4) for c in range(4)]
    small=lambda im:np.asarray(Image.fromarray(im.astype(np.uint8)).resize((80,60))).astype(np.float32)
    ts=[small(t) for t in tiles];rs=mujoco.Renderer(m,HO,W);err=np.full((16,len(T)),1e9)
    for i in range(len(T)):
        da.qpos[:]=Q[i];mujoco.mj_forward(m,da);rs.update_scene(da,view_cam(i));s=small(rs.render())
        for k in range(16):err[k,i]=((s-ts[k])**2).mean()
    best=err.argmin(1);gm=[dict(tile=k,row=2*(k//4)+1,col=k%4+1,t=float(T[best[k]]),mse=float(err[k,best[k]])) for k in range(16)]
    (out/'grid_match.json').write_text(json.dumps(gm,indent=1));print('grid match',[(g['row'],g['col'],g['t'],round(g['mse'])) for g in gm])
    want=[int(x) for x in a.tiles.split(',') if x]
    for k in want:render_set(int(best[k]),f'R{2*(k//4)+2}C{k%4+1}')
for t in times:render_set(int(np.abs(T-t).argmin()),'t')
if a.auto:
    # worst moments: deepest ghost / physical / excluded overlap, at least 3 s apart
    for kind in ('ghost','housing','phys','excl'):
        vals=[(p[kind] if p[kind] is not None else 1,k) for k,p in enumerate(per)];vals.sort();picked=[]
        for v,k in vals:
            if v>-0.002 or len(picked)>=a.auto:break
            if all(abs(per[k]['t']-per[j]['t'])>3 for j in picked):picked.append(k)
        for k in picked:render_set(idx[k],f'worst_{kind}')
