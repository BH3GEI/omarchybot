"""twin-clip: does DORA_TWIN_COLL change anything the wrist camera sees besides physics? Prints per scene the model's
stat.extent / znear / zfar and a hash of the rendered wrist view at qpos0 (run once per DORA_TWIN_COLL value).
  DORA_TWIN_COLL=off $PY viz/tools/collvis.py       (mini only)"""
import sys,os,json,hashlib;sys.path.insert(0,'sim');sys.path.insert(0,'.')
import numpy as np,mujoco,twin
out={}
for sc in ['valve','room']:
    m=mujoco.MjModel.from_xml_string(twin.build(sc,0))
    d=mujoco.MjData(m);mujoco.mj_forward(m,d);r=mujoco.Renderer(m,480,848);o=mujoco.MjvOption();o.geomgroup[2]=0
    r.update_scene(d,'wrist',o);img=r.render()
    out[sc]=dict(extent=float(m.stat.extent),znear=float(m.vis.map.znear),znear_m=float(m.vis.map.znear*m.stat.extent),ngeom=m.ngeom,wrist=hashlib.sha1(img.tobytes()).hexdigest()[:12])
print(os.environ.get('DORA_TWIN_COLL','default'),json.dumps(out))
