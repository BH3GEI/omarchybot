"""arm_drift.py OUT.json : does the arm (position servos, frictionloss 0.03, default soft friction constraint) creep with
the command held constant? Random poses, settle 5 s, then read every joint over the next 30 s. Variant 'hard' makes the
friction constraint of every joint as stiff as the valve's. Run from the worktree root."""
import sys,json,math;sys.path[:0]=['harness','../sim','.']
import numpy as np,mujoco,twin
from env import SimEnv
D='<joint damping="0.6" armature="0.02" frictionloss="0.03"/>'
V={'default':D,'hard':'<joint damping="0.6" armature="0.02" frictionloss="0.03" solreffriction="0.002 1" solimpfriction="0.999 0.9999 0.001"/>'}
rng=np.random.default_rng(0);poses=[]
res=[]
for name,rep in V.items():
    xml=twin.build('valve',0);assert D in xml;xml=xml.replace(D,rep)
    env=SimEnv('valve',0,'random',xml=xml,render=False);m,d=env.tw.m,env.tw.d
    for k in range(6):
        if name=='default':poses.append(rng.uniform(-1,1,len(env.tw.aid)))
        u=poses[k];ids=env.tw.aid
        for a,uu in zip(ids,u):
            lo,hi=m.actuator_ctrlrange[a] if m.actuator_ctrllimited[a] else (-1.5,1.5);d.ctrl[a]=lo+(uu+1)/2*(hi-lo)*0.6+0.2*(hi-lo)
        env.wait(5.0);q0=d.qpos.copy();tr=[]
        for _ in range(30):env.wait(1.0);tr.append(d.qpos.copy())
        dq=np.degrees(np.abs(np.array(tr)[-1]-q0))
        # arm and gripper joints only
        dofs=[m.jnt_qposadr[m.actuator_trnid[a][0]] for a in ids]
        res.append(dict(model=name,pose=k,max_drift_deg_30s=round(float(dq[dofs].max()),3),per_joint=[round(float(x),3) for x in dq[dofs]]))
        print(res[-1],flush=True)
json.dump(res,open(sys.argv[1],'w'),indent=1)
