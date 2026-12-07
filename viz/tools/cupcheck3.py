"""cup free-joint variants from the recorded tilted state (arm held still): which joint parameter holds the cup up?"""
import sys,math
import numpy as np,mujoco
from pathlib import Path
d=Path(sys.argv[1]);z=np.load(d/'qpos.npz');T,Q=z['t'],z['q'];k=int(np.abs(T-float(sys.argv[2])).argmin())
for name,dmp,fl,arm in (('as built',None,None,None),('damping 0',0,None,None),('frictionloss 0',None,0,None),('armature 0',None,None,0),
                        ('frictionloss 0 + armature 0 (damping 5)',None,0,0),('all 0 (= <freejoint/>)',0,0,0)):
    m=mujoco.MjModel.from_binary_path(str(d/'model.mjb'));j=m.joint('cupfree').id;a=m.jnt_dofadr[j]
    if name=='as built':print('cupfree dof damping',m.dof_damping[a:a+6],'frictionloss',m.dof_frictionloss[a:a+6],'armature',m.dof_armature[a:a+6])
    for v,arr in ((dmp,m.dof_damping),(fl,m.dof_frictionloss),(arm,m.dof_armature)):
        if v is not None:arr[a:a+6]=v
    da=mujoco.MjData(m);da.qpos[:]=Q[k];da.qvel[:]=0
    for i in range(m.nu):da.ctrl[i]=da.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] if m.actuator(i).name in ('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper') else 0
    ad=m.jnt_qposadr[j];out=[]
    for s in range(1501):
        if s%250==0:R=np.zeros(9);mujoco.mju_quat2Mat(R,da.qpos[ad+3:ad+7]);out.append(round(math.degrees(math.acos(max(-1,min(1,R[8])))),1))
        mujoco.mj_step(m,da)
    print(f'{name:42s} tilt every 0.5 s: {out}')
