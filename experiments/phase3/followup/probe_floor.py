import sys,warnings;warnings.filterwarnings('ignore')
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,kp as K,episode as E
from env import SimEnv
from geom import Model,backproject,FLOOR_Z
from skills import Skills
import perception as pc
for err,seed in [('random',s) for s in range(10000,10010)]+[('fitted',s) for s in (8,9,10)]+[('none',0)]:
    env=SimEnv('valve',seed,err);m=Model();sk=Skills(env,m,None,log=lambda *a:None);sk.mo.lease(90)
    look,ld=E.look_pose(seed,True)
    try:sk.mo.look(look,ld)
    except ValueError:sk.mo.look(E.LOOK,E.LOOK_D)
    f=env.frame();d=env.tw.delta-env.tw.arm.delta
    Pc,_=backproject(f.depth,f.intr,4);P=m.to_base(Pc,f.raw)
    rem,hs=pc._planes(P,np.random.default_rng(0))
    print(err,seed,np.round(d[1:4],3),'n',len(P),'planes',np.round(np.array(hs)-FLOOR_Z,3),'zpct',np.round(np.percentile(P[:,2],[1,10,50,90])-FLOOR_Z,3),flush=True);env.tw.render.close();env.tw.render=None
