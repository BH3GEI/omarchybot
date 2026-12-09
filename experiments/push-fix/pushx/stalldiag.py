"""跑一局，机械臂每次跟踪误差报错（Stall）时打印当时所有碰撞对（几何名/所属刚体、接触点高度）。
用法（core/ 下）：[SPLIT=heldout] SUITE_GEN=1 DORA_TWIN_COLL=chassis,cam,cup $PY ../experiments/push-fix/pushx/stalldiag.py TASK PATH SEED"""
import sys
sys.path[:0]=['.','harness','../sim']
import mujoco
from evalsuite import worker as W
import motion
task,path,seed=sys.argv[1],sys.argv[2],int(sys.argv[3])
oj=motion.Motion.joints
def joints(s,tg,label='',**k):
    try:return oj(s,tg,label,**k)
    except motion.Stall as e:
        m,d=s.env.tw.m,s.env.tw.d;out=set()
        for c in d.contact[:d.ncon]:
            n=[(mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g) or f'g{g}')+'/'+m.body(m.geom_bodyid[g]).name for g in (c.geom1,c.geom2)]
            if any(x.endswith('/world') for x in n) and not any(k in ''.join(n) for k in ('jaw','gripper','rf_','arm','link','cam')):continue
            out.add(f'{n[0]} x {n[1]} @z{c.pos[2]*100:.1f}')
        print(f'  STALL {label}: {e}; contacts: '+'; '.join(sorted(out)),flush=True);raise
motion.Motion.joints=joints
from evalsuite import tasks as T
hard={'level':0.6} if task=='valve_turn' or T.TASKS[task].get('gen') else None   # as suite.py: difficulty only for these
W.run_harness(dict(task=task,path=path,seed=seed,split=__import__('os').environ.get('SPLIT','train'),error='random',hard=hard))
