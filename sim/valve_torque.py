"""valve_torque.py OUT.json : push the valve lever with a constant joint torque (nothing touching it) from 20 deg and
record the angle every 0.1 s for 2 s: break-away torque and smoothness (velocity sign flips = chatter), for the current twin
and for the pre-11-16 soft friction constraint. Run from the worktree root."""
import sys,json,math;sys.path[:0]=['harness','../sim','.']
import numpy as np,mujoco,twin
from env import SimEnv
NEW='frictionloss="0.08" solreffriction="0.002 1" solimpfriction="0.999 0.9999 0.001" armature="0.0005"/>'
V={'new':NEW,'old':'frictionloss="0.08" armature="0.0005"/>'};res=[]
for name,rep in V.items():
    for tau in (0.05,0.075,0.09,0.12,0.2,0.5,1.0):
        xml=twin.build('valve',0).replace(NEW,rep);env=SimEnv('valve',0,'random',xml=xml,render=False);m,d=env.tw.m,env.tw.d;j=d.joint('valve')
        j.qpos[0]=math.radians(20);j.qvel[0]=0;mujoco.mj_forward(m,d);tr=[];v=[]
        dof=m.joint('valve').dofadr[0]
        for _ in range(20):
            d.qfrc_applied[dof]=tau;env.wait(0.1);tr.append(math.degrees(j.qpos[0]));v.append(d.qvel[dof])
        d.qfrc_applied[dof]=0
        v=np.array(v);flips=int(np.sum(np.diff(np.sign(v[v!=0]))!=0))
        res.append(dict(model=name,tau=tau,deg_after_2s=round(tr[-1],2),moved=round(tr[-1]-20,2),vel_flips=flips,vmax_dps=round(math.degrees(abs(v).max()),1)))
        print(res[-1],flush=True)
json.dump(res,open(sys.argv[1],'w'),indent=1)
