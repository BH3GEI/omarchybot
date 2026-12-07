"""Why does the cup stay tilted? (clip task) Replays a cup_push trace: per sample the cup's tilt, height and contacts; then
from the most tilted free-standing sample, steps the physics with the arm parked away for 3 s with the free joint's
damping as built (5) and with 0, and reports the tilt.   $PY viz/tools/cupcheck.py TRACE_DIR OUT.json   (mini only)"""
import sys,json,math
from pathlib import Path
import numpy as np,mujoco
d=Path(sys.argv[1]);m=mujoco.MjModel.from_binary_path(str(d/'model.mjb'));da=mujoco.MjData(m)
z=np.load(d/'qpos.npz');T,Q=z['t'],z['q']
jc=m.joint('cupfree').id;adr=m.jnt_qposadr[jc];dadr=m.jnt_dofadr[jc];cup=m.body('cup').id
def tilt(q):
    w,x,y,zq=q[adr+3:adr+7];R=np.zeros(9);mujoco.mju_quat2Mat(R,np.array([w,x,y,zq]));return math.degrees(math.acos(max(-1,min(1,R[8]))))
def gname(g):
    n=m.geom(g).name;return f'{m.body(m.geom_bodyid[g]).name}/{n or "#"+str(g)}'
rows=[]
for i in range(len(T)):
    da.qpos[:]=Q[i];mujoco.mj_forward(m,da)
    cs=sorted({gname(c.geom2 if m.geom_bodyid[c.geom1]==cup else c.geom1) for c in da.contact[:da.ncon] if cup in (m.geom_bodyid[c.geom1],m.geom_bodyid[c.geom2])})
    rows.append(dict(t=round(float(T[i]),1),tilt=round(tilt(Q[i]),1),z=round(float(Q[i][adr+2]),4),contacts=cs))
free=[r for r in rows if r['contacts']==['world/floor']]
print('samples',len(rows),'tilt>20 deg:',sum(r['tilt']>20 for r in rows),'of which only floor contact:',sum(r['tilt']>20 for r in free))
# long stretches of a tilted cup touching only the floor
runs=[];cur=None
for r in rows:
    ok=r['tilt']>20 and r['contacts']==['world/floor']
    if ok and cur is None:cur=[r['t'],r['t'],r['tilt'],r['tilt']]
    elif ok:cur[1]=r['t'];cur[3]=r['tilt']
    elif cur:runs.append(cur);cur=None
if cur:runs.append(cur)
print('tilted & floor-only runs [t0,t1,tilt0,tilt1]:',runs[:10])
k=max(range(len(rows)),key=lambda i:rows[i]['tilt'] if rows[i]['contacts']==['world/floor'] else -1)
print('most tilted floor-only sample',rows[k])
exp={}
for damp in (float(m.dof_damping[dadr]),0.0):
    m2=mujoco.MjModel.from_binary_path(str(d/'model.mjb'));m2.dof_damping[dadr:dadr+6]=damp;d2=mujoco.MjData(m2)
    d2.qpos[:]=Q[k];d2.qvel[:]=0
    for a in range(m2.nu):   # position servos hold the recorded pose, base velocity 0
        d2.ctrl[a]=d2.qpos[m2.jnt_qposadr[m2.actuator_trnid[a,0]]] if m2.actuator(a).name in ('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper') else 0
    tr=[]
    for s in range(int(3.0/m2.opt.timestep)):
        mujoco.mj_step(m2,d2)
        if s%250==0:tr.append(round(tilt(d2.qpos),1))
    cs=sorted({gname(c.geom2 if m2.geom_bodyid[c.geom1]==cup else c.geom1) for c in d2.contact[:d2.ncon] if cup in (m2.geom_bodyid[c.geom1],m2.geom_bodyid[c.geom2])})
    exp[f'damping={damp}']=dict(tilt_every_half_s=tr,contacts_end=cs);print('damping',damp,'tilt every 0.5 s',tr,'contacts at end',cs)
json.dump(dict(rows=rows,runs=runs,start=rows[k],exp=exp,cup_dof_damping=float(m.dof_damping[dadr]),cup_mass=float(m.body_mass[cup])),open(sys.argv[2],'w'))
