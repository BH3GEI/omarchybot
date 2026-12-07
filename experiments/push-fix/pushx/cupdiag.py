"""推杯子诊断：跑一局 cup_push，每 0.1 s 记录杯子倾角、位置和机器人与杯子的接触点（几何名、离地高度）。
用法（core/ 下）：SUITE_GEN=1 DORA_TWIN_COLL=chassis,cam,cup $PY ../experiments/push-fix/pushx/cupdiag.py PATH SEED"""
import os,sys,json,math
sys.path[:0]=['.','harness','../sim']
import numpy as np,mujoco
import env as E
from evalsuite import worker as W
path,seed=sys.argv[1],int(sys.argv[2]);rec=[];lab=['']
orig=E.SimEnv.tick
def tick(s,n=1):
    orig(s,n)
    m,d=s.tw.m,s.tw.d;t=d.time
    if int(t*10)==int((t-0.02*n)*10):return
    try:b=m.body('cup').id
    except Exception:return
    q=d.xquat[b];R=np.zeros(9);mujoco.mju_quat2Mat(R,q);tilt=math.degrees(math.acos(max(-1,min(1,R[8]))))
    hits=[]
    for c in d.contact[:d.ncon]:
        b1,b2=m.geom_bodyid[c.geom1],m.geom_bodyid[c.geom2]
        if b in (b1,b2):
            o=c.geom2 if b1==b else c.geom1;nm=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,o) or f'g{o}';bn=m.body(m.geom_bodyid[o]).name
            if 'floor' in (nm+bn) or bn=='world':continue
            hits.append(f'{bn}/{nm}@z{c.pos[2]*100:.1f}')
    Bx=d.body('B').xpos;err=[round(sv.goal-s.tw.present(k)) for k,sv in s.tw.servo.items() if k in '234']
    rec.append((round(t,1),round(tilt,1),[round(float(x)*100,1) for x in d.xpos[b]],hits,lab[0],[round(float(x)*100,1) for x in Bx[:2]],err))
E.SimEnv.tick=tick
import motion
oj=motion.Motion.joints
def joints(s,tg,label=''):lab[0]=label;return oj(s,tg,label)
motion.Motion.joints=joints
ob=motion.Motion.base
def base(s,*a):lab[0]='base drive';return ob(s,*a)
motion.Motion.base=base
row=W.run_harness(dict(task='cup_push',path=path,seed=seed,split='train',error='random',hard={'level':0.6}))
prev=None
for r in rec:
    k=(r[3],r[4],int(r[1]//3))
    if k!=prev or r[1]>3 and r[1]<80:print(r)
    prev=k
