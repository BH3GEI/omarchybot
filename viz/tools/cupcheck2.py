"""cup tilt: CoM vs contact points at the most tilted floor-only sample, and the same cylinder alone on a plane"""
import sys,json,math
import numpy as np,mujoco
from pathlib import Path
d=Path(sys.argv[1]);m=mujoco.MjModel.from_binary_path(str(d/'model.mjb'));da=mujoco.MjData(m)
z=np.load(d/'qpos.npz');T,Q=z['t'],z['q'];k=int(np.abs(T-float(sys.argv[2])).argmin())
cup=m.body('cup').id;g=[i for i in range(m.ngeom) if m.geom_bodyid[i]==cup][0]
print('cup ipos',m.body_ipos[cup],'mass',m.body_mass[cup],'inertia',m.body_inertia[cup],'geom size',m.geom_size[g],'geom pos',m.geom_pos[g],'friction',m.geom_friction[g],'condim',m.geom_condim[g],'priority',m.geom_priority[g])
print('gravity',m.opt.gravity,'cone',m.opt.cone,'impratio',m.opt.impratio,'disableflags',m.opt.disableflags, 'enableflags',m.opt.enableflags)
da.qpos[:]=Q[k];mujoco.mj_forward(m,da)
print('t',T[k],'cup com',da.xipos[cup],'geom center',da.geom_xpos[g])
for c in da.contact[:da.ncon]:
    if cup in (m.geom_bodyid[c.geom1],m.geom_bodyid[c.geom2]):print(' contact',m.geom(c.geom1).name or c.geom1,m.geom(c.geom2).name or c.geom2,'pos',np.round(c.pos,4),'dist',round(c.dist,5),'dim',c.dim,'friction',c.friction)
# isolated: same cylinder on a plane, tilted 31 deg, at rest
for tilt in (20,31,40):
  for cd in (3,6):
    xml=f'''<mujoco><option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/><worldbody><geom type="plane" size="1 1 .1" solref="0.004 1" solimp="0.95 0.99 0.001"/>
    <body name="c" pos="0 0 0.3"><joint type="free"/><geom type="cylinder" size="0.035 0.075" mass="{m.body_mass[cup]}" condim="{cd}" friction="0.8 0.01 0.001" solref="0.01 1" solimp="0.9 0.95 0.001"/></body></worldbody></mujoco>'''
    mm=mujoco.MjModel.from_xml_string(xml);dd=mujoco.MjData(mm);th=math.radians(tilt)
    dd.qpos[2]=0.075*math.cos(th)+0.035*math.sin(th)+0.0005;dd.qpos[3:7]=[math.cos(th/2),math.sin(th/2),0,0]
    out=[]
    for s in range(1500):
        mujoco.mj_step(mm,dd)
        if s%300==0:out.append(round(math.degrees(math.acos(min(1,max(-1,1-2*(dd.qpos[4]**2+dd.qpos[5]**2))))),1))
    print('isolated tilt',tilt,'condim',cd,'-> tilt every 0.6 s',out,'ncon',dd.ncon)
