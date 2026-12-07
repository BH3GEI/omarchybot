"""creep.py OUT.json : the twin's valve lever after it is let go. The lever is set to a series of angles with nothing
touching it (arm parked at rest), and its angle is read every 0.5 s for T s. The same is repeated on copies of the model
with a stiffer joint-friction constraint (solreffriction) or a larger frictionloss, to see what would stop the creep.
The twin itself is not changed. Run from the worktree root."""
import sys,json,math;sys.path[:0]=['harness','../sim','.']
import mujoco
import twin
from env import SimEnv
out=sys.argv[1];T=float(sys.argv[2]) if len(sys.argv)>2 else 20.0
J='frictionloss="0.08" armature="0.0005"/>'
VARIANTS={'twin (frictionloss 0.08, solreffriction default 0.02 1)':'',
          'solreffriction 0.005 1':' solreffriction="0.005 1"',
          'solreffriction 0.001 1':' solreffriction="0.001 1"',
          'frictionloss 0.8':None,
          'solreffriction 0.002 1 + solimpfriction 0.99 0.999 0.001':' solreffriction="0.002 1" solimpfriction="0.99 0.999 0.001"',
          'solreffriction 0.002 1 + solimpfriction 0.999 0.9999 0.001':' solreffriction="0.002 1" solimpfriction="0.999 0.9999 0.001"'}
ONLY=sys.argv[3] if len(sys.argv)>3 else ''
res=dict(T=T,dt=0.5,runs=[])
for name,extra in VARIANTS.items():
    if ONLY and ONLY not in name:continue
    xml=twin.build('valve',0);assert xml.count(J)==1
    xml=xml.replace(J,'frictionloss="0.8" armature="0.0005"/>') if extra is None else xml.replace(J,J[:-2]+extra+'/>')
    env=SimEnv('valve',0,'random',xml=xml,render=False);j=env.tw.d.joint('valve')
    for deg0 in (10,30,50,70,89):
        j.qpos[0]=math.radians(deg0);j.qvel[0]=0;mujoco.mj_forward(env.tw.m,env.tw.d);tr=[]
        for _ in range(int(T/0.5)):env.wait(0.5);tr.append(round(math.degrees(j.qpos[0]),3))
        rate=(tr[-1]-tr[1])/(T-1.0)   # deg/s after the first second
        res['runs'].append(dict(model=name,deg0=deg0,trace=tr,rate_dps=round(rate,4),drop_T=round(tr[-1]-deg0,3)))
        print(f'{name:58s} start {deg0:3d} deg: after {T:.0f} s {tr[-1]:7.2f} deg  rate {rate:+.4f} deg/s',flush=True)
# gravity torque of the lever about the stem vs its friction loss
m=env.tw.m;b=m.body('valve_lever');g=abs(m.opt.gravity[2])
import numpy as np
j.qpos[0]=0;mujoco.mj_forward(m,env.tw.d)
com=env.tw.d.subtree_com[b.id];piv=env.tw.d.xanchor[m.joint('valve').id]
res['lever_mass_kg']=round(float(m.body_subtreemass[b.id]),4);res['com_arm_m']=round(float(np.hypot(*(com-piv)[[0,2]])),4)
res['gravity_torque_Nm_at_0deg']=round(res['lever_mass_kg']*g*res['com_arm_m'],5)
print('lever',res['lever_mass_kg'],'kg, com',res['com_arm_m'],'m from the stem, gravity torque',res['gravity_torque_Nm_at_0deg'],'Nm vs frictionloss 0.08 Nm')
json.dump(res,open(out,'w'),indent=1)
