"""hard_check.py OUTDIR : sanity checks for the suite v2 difficulty axes (run from the worktree root, on a compute host).
 1. reach: IK feasibility of the lever grasp at 0 deg and at 70 deg (the success angle) for root offsets dx/dy/dz, with
    the TRUE arm (no model error), any of the skill approaches -> where the workspace edge is.
 2. every axis at u=1 (level 1) on seeds 0-19: the scene compiles, nothing overlaps at the start (contacts), the drawn values.
 3. orbit + wrist renders of each axis at u=1, seed 0 (png)."""
import sys,json,math;sys.path[:0]=['harness','../sim','.']
import numpy as np,mujoco
from pathlib import Path
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
import kin
from geom import Model
from motion import Motion
from skills import APPROACH
from evalsuite import hard as H
from evalsuite.envwrap import SuiteEnv
res={}
# ---------------------------------------------------------------- 1 reach
class E:
    def __init__(s):s.r={**{str(k):int(sum(v)/2) for k,v in kin.CAL['B'].items()}}
    def raw(s):return dict(s.r)
mo=Motion(E(),Model())
def feasible(g):
    ok=[]
    for name,p in APPROACH.items():
        r=np.r_[g[:2],0];r/=np.linalg.norm(r);a=r*math.cos(p)+np.array([0,0,-1.0])*math.sin(p)
        try:mo.solve(g-a*0.07,p,close_dir=[0,1,0]);mo.solve(g,p,close_dir=[0,1,0]);ok.append(name)
        except ValueError:pass
    return ok
root0=np.array([0.383,0.032,0.101]);L=0.064;rows=[]
for dx in np.arange(-0.02,0.081,0.01):
    for dy in (-0.06,-0.03,0.0,0.03,0.06):
        for dz in (-0.03,0.0,0.03):
            R=root0+[dx,dy,dz];g0=R+[-L/2,0,0]
            th=math.radians(70);g70=R+np.array([-L/2*math.cos(th),0,L/2*math.sin(th)])
            a0,a70=feasible(g0),feasible(g70)
            rows.append(dict(dx=round(dx,3),dy=dy,dz=dz,at0=a0,at70=a70,ok=bool(a0 and a70)))
res['reach']=rows
print('reach: max dx with grasp at 0 and 70 deg feasible')
for dy in (-0.06,-0.03,0.0,0.03,0.06):
    for dz in (-0.03,0.0,0.03):
        oks=[r['dx'] for r in rows if r['dy']==dy and r['dz']==dz and r['ok']]
        print(f'  dy {dy:+.2f} dz {dz:+.2f}: dx ok {oks}',flush=True)
# ---------------------------------------------------------------- 2/3 axes
res['axes']={}
for ax in H.ORDER:
    spec=H.parse(1.0,[ax],{ax:1.0});recs=[]
    for seed in range(20):
        env=SuiteEnv('suite_valve',seed,'random',hard=spec,render=(seed==0));m,d=env.tw.m,env.tw.d
        bad=[]
        for c in d.contact[:d.ncon]:
            n1,n2=m.body(m.geom_bodyid[c.geom1]).name,m.body(m.geom_bodyid[c.geom2]).name
            if c.dist<-0.001 and ('distract' in n1+n2 or 'valve' in n1+n2):bad.append((n1,n2,round(c.dist*1000,1)))
        recs.append(dict(seed=seed,P=env.hard,overlap=bad,valve_deg=env.truth().get('valve_deg')))
        if seed==0:
            from PIL import Image
            Image.fromarray(env.view()).save(out/f'orbit_{ax}.png');f=env.frame();Image.fromarray(f.rgb).save(out/f'wrist_{ax}.png')
            env.tw.render.close();env.tw.render=None
    res['axes'][ax]=recs;print(ax,'overlaps',sum(bool(r['overlap']) for r in recs),'example',recs[0]['P'],recs[1]['P'],flush=True)
# level-0 reference renders
env=SuiteEnv('suite_valve',0,'random');from PIL import Image;Image.fromarray(env.view()).save(out/'orbit_v1.png')
json.dump(res,open(out/'hard_check.json','w'),indent=1,default=str)
