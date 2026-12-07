"""twin-clip sanity: (1) DORA_TWIN_COLL=off builds the old XML byte for byte (vs HEAD copies passed as files);
(2) with the fixes: no robot-chassis / camera contacts at the home pose, cup scene compiles; a cup tilted 31 deg on its rim falls.
  DORA_TWIN_COLL=... $PY viz/tools/coll_check.py OLD_TWIN.py OLD_DEFS.py"""
import sys,os,math,importlib.util,hashlib
sys.path[:0]=['sim','.'];import numpy as np,mujoco
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
import twin
from evalsuite.gen import defs
h=lambda s:hashlib.sha1(s.encode()).hexdigest()[:12]
print('COLL',sorted(twin.COLL))
old=load('twin_old',sys.argv[1]);od=sys.modules  # old twin (HERE resolves to /tmp: patch to sim/)

for sc in ('valve','empty'):
    a,b=twin.build(sc,0),old.build(sc,0);print(sc,'xml new',h(a),'old',h(b),'IDENTICAL' if a==b else 'differs')
rng=np.random.default_rng(3)
cupx=defs.cup_scene(np.random.default_rng(3),{'mass':0.2});print('cup joint xml',cupx[0][cupx[0].index('<joint'):cupx[0].index('<geom')][:300])
for sc in ('valve',):
    m=mujoco.MjModel.from_xml_string(twin.build(sc,0));d=mujoco.MjData(m);mujoco.mj_forward(m,d)
    B=m.body('B').id;cons=[(m.geom(c.geom1).name or c.geom1,m.geom(c.geom2).name or c.geom2,round(c.dist,4)) for c in d.contact[:d.ncon] if m.geom_bodyid[c.geom1]==B or m.geom_bodyid[c.geom2]==B or 'cam_col' in (m.geom(c.geom1).name,m.geom(c.geom2).name)]
    print(sc,'ngeom',m.ngeom,'robot-chassis/cam contacts at home',cons)
    # sweep the arm through random joint configs: how often do arm geoms touch the chassis?
    lo=m.jnt_range[[m.joint(j).id for j in twin.JOINTS[:4]]];hits=0;N=2000;r=np.random.default_rng(0)
    for k in range(N):
        for j,(a,b) in zip(twin.JOINTS[:4],lo):d.qpos[m.jnt_qposadr[m.joint(j).id]]=r.uniform(a,b)
        mujoco.mj_forward(m,d);hits+=any(m.geom_bodyid[c.geom1]==B or m.geom_bodyid[c.geom2]==B for c in d.contact[:d.ncon])
    print('random arm poses touching the chassis',hits,'/',N)
# cup on the floor, tilted 31 deg about x on its rim, nothing else
xml=f'''<mujoco><option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/><default><joint damping="0.6" armature="0.02" frictionloss="0.03"/>
<default class="prop"><geom contype="1" conaffinity="11" friction="1.0 0.02 0.002" condim="4"/></default><default class="obst"><geom contype="1" conaffinity="11"/></default></default>
<worldbody><geom name="floor" type="plane" size="4 4 0.05" contype="1" conaffinity="3"/>{''.join(cupx)}</worldbody></mujoco>'''
m=mujoco.MjModel.from_xml_string(xml);d=mujoco.MjData(m);th=math.radians(31);c=m.body('cup').id
mujoco.mj_forward(m,d);p0=d.xpos[c].copy()
# set the pose through the joints (free: qpos[0:7]; slides+ball: x,y,z,quat -> same layout)
d.qpos[2]=0.075*math.cos(th)+0.035*math.sin(th)+0.0005-p0[2];d.qpos[3:7]=[math.cos(th/2),math.sin(th/2),0,0]
if m.jnt_type[0]==0:d.qpos[0:3]=p0+[0,0,d.qpos[2]]
out=[]
for s in range(1501):
    if s%250==0:R=d.xmat[c].reshape(3,3);out.append(round(math.degrees(math.acos(max(-1,min(1,R[2,2])))),1))
    mujoco.mj_step(m,d)
print('cup tilted 31 deg, tilt every 0.5 s:',out)
