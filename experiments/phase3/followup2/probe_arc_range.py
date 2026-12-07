"""Planning-model probe (no ground truth): for the lever seen at the first look, rotated by phi about the estimated
hinge, which grasp pitch gives the longest rigid-follow arc (IK of grasp point + follow pitch every 5 deg)?"""
import sys,math
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path[:0]=[str(HERE),str(HERE.parent),str(HERE.parent/'followup')]
import numpy as np,warnings;warnings.filterwarnings('ignore')
import kp as K,episode as E
from env import SimEnv
from geom import Model
from skills import Skills,rot,unit
seed=int(sys.argv[1]) if len(sys.argv)>1 else 60000
env=SimEnv('valve',seed,'random');m=Model();net=K.ProposalKeypointNet(np.load(HERE.parent/'weights'/'kpnet_proposal.npy'))
per=K.KeypointPerceiver(env,m,net);sk=Skills(env,m,per,log=lambda *x:None)
look,ld=E.look_pose(seed,True);sk.mo.look(look,ld);f,kp=per.detect();R0,T0=kp['P3'];pivot,axis=K.hinge_from(R0,T0);seg=K.lever_seg(R0,T0,kp['cloud'])
raw=env.raw()
def arc_range(phi,p,step=5):
    R=rot(axis,math.radians(phi));g0,close=sk.grasp_geom(seg,'side');g0=R@(np.asarray(seg['ctr'])-pivot)+pivot
    a0=sk.approach_dir(p,g0)
    try:pre=sk.mo.solve(g0-a0*0.07,p,R@np.asarray(close),raw=raw);roll=pre['5'];sk.mo.solve(g0,p,roll=roll,raw=raw)
    except ValueError:return None
    got=0
    for th in range(step,181,step):
        Rt=rot(axis,math.radians(th));g=pivot+Rt@(g0-pivot);a=Rt@a0;pp=max(-0.2,min(1.55,math.asin(max(-1,min(1,-a[2])))))
        try:sk.mo.solve(g,pp,roll=roll,raw=raw)
        except ValueError:break
        got=th
    return got
ps=np.round(np.arange(-0.2,1.56,0.15),2)
print('seed',seed,'pitch:',ps.tolist())
for phi in (0,20,40,55,70):
    print(phi,[arc_range(phi,p) for p in ps])
