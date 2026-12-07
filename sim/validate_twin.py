"""Twin vs reality on logged wrist RGB-D frames (evidence/calib-*/NN.{json,jpg,npy}): put the twin's arm at the
logged raw joints in an empty room, render the wrist camera and compare floor depth where the twin sees floor.
Prints per-frame median |depth error| (mm) and writes side-by-side images to out/validate/."""
import sys,json,glob;sys.path.insert(0,'../core')
from pathlib import Path
import numpy as np,mujoco,twin,kin
from PIL import Image
m=mujoco.MjModel.from_xml_string(twin.build('empty'));d=mujoco.MjData(m)
arm=kin.Arm(kin.CAL['B'],'B');R=mujoco.Renderer(m,480,848);floor=m.geom('floor').id
out=Path('out/validate');out.mkdir(parents=True,exist_ok=True);rows=[]
for f in sorted(glob.glob(f'../evidence/{sys.argv[1] if len(sys.argv)>1 else "calib-f1"}/[0-9]*.json')):
    j=json.load(open(f))
    if 'joints' not in j:continue   # intrinsics.json
    raw=j.get('joints_after') or j['joints'];q=arm.q(raw)+arm.delta
    for i,n in enumerate(twin.JOINTS[:5]):d.joint(n).qpos=q[i]
    d.joint('gripper').qpos=arm.grip(raw);mujoco.mj_forward(m,d)
    R.update_scene(d,'wrist');rgb=R.render()
    R.enable_depth_rendering();R.update_scene(d,'wrist');D=R.render();R.disable_depth_rendering()
    R.enable_segmentation_rendering();R.update_scene(d,'wrist');seg=R.render()[...,0];R.disable_depth_rendering() if False else R.disable_segmentation_rendering()
    real=np.load(f[:-5]+'.npy').astype(float)/1000*twin.DEPTH_SCALE
    mask=(seg==floor)&(real>0.12)&(real<1.5)
    err=np.abs(real[mask]-D[mask]);e=float(np.median(err))*1000 if mask.sum()>500 else float('nan')
    rows.append(e);name=Path(f).stem
    img=Image.open(f[:-5]+'.jpg').resize((848,480))
    side=Image.new('RGB',(848*2,480));side.paste(img,(0,0));side.paste(Image.fromarray(rgb),(848,0));side.save(out/f'{Path(f).parent.name}-{name}.jpg')
    print(f'{Path(f).parent.name}/{name} floor px {mask.sum():6d}  median |dz| {e:6.1f} mm  bias {float(np.median(real[mask]-D[mask]))*1000 if mask.sum()>500 else float("nan"):+6.1f} mm')
v=np.array([x for x in rows if x==x]);print('frames',len(rows),'median of medians %.1f mm'%np.median(v) if len(v) else 'no floor frames')
