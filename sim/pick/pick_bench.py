"""pick_bench.py OUT.jsonl SEEDS [K] : the pick_place plan from plans/pick_place.json executed once per (seed, variant) on a
fresh twin for the first K screened variants (no LLM, no world model: same tree -> same numbers). One json line per trial:
skill error, final block pose / success, and a trace of the TRUE block pose (and gripper contacts) after every motion line.
Run from the worktree root."""
import os,sys,json,time,shutil,tempfile;sys.path.insert(0,'harness');sys.path.insert(0,'.')
from pathlib import Path
import numpy as np
from evalsuite.envwrap import SuiteEnv
from evalsuite import tasks as T
from router import Harness,Memory
import executor
import skills
from skills import SkillError
for _k in('JAW_CLEAR','JAW_CLEAR_LOW','FLOOR_MARGIN','LOW_OBJ','FIT_MAX'):
    if os.environ.get('PB_'+_k):setattr(skills,_k,float(os.environ['PB_'+_k]))   # parameter sweeps without touching the tree
TEXT=T.TASKS['pick_place']['text']
out=Path(sys.argv[1]);out.parent.mkdir(parents=True,exist_ok=True);a,_,b=sys.argv[2].partition('-');seeds=range(int(a),int(b or a)+1);K=int(sys.argv[3]) if len(sys.argv)>3 else 1
def setup(seed):
    env=SuiteEnv('suite_pickplace',seed,'random',limits=T.TASKS['pick_place']['limits'],watch_held=('block',))
    tmp=Path(tempfile.mkdtemp())/'m.json';shutil.copy('plans/pick_place.json',tmp);lines=[]
    h=Harness(env,None,Memory(str(tmp)),log=lambda *x:lines.append(' '.join(map(str,x))),llm_budget=0,use_wm=False)
    _,segs,_=h.survey();plan,_=h.mem.get(TEXT,segs);ref=next(g for g in segs if g['id']==plan['target'])
    return env,h,segs,plan,ref,lines
def gerr(env):
    """TRUE grasp point minus TRUE block centre (arm frame, mm)"""
    from geom import GRIPPER
    d=env.tw.d;t=d.site('tcp');g=t.xpos+t.xmat.reshape(3,3)@GRIPPER['grasp'];B=d.body('B');R=B.xmat.reshape(3,3)
    b=d.body('block').xpos;return np.round(R.T@(g-b)*1000).astype(int).tolist()
def blk(env):
    t=env.truth();p=np.asarray(t['bodies']['block']['world'],float);return p
for seed in seeds:
    env,h,segs,plan,ref,_=setup(seed);variants=json.loads(os.environ['PB_VARIANTS']) if os.environ.get('PB_VARIANTS') else [h.mem.get(TEXT,segs)[1]] if K==0 else h.screen(plan,ref,segs=segs)[:K]
    for i,v in enumerate(variants):
        T0=time.time()
        if i:env,h,segs,plan,ref,lines=setup(seed)
        else:lines=[]
        p0=blk(env);trace=[];tr=env.tw.truth()
        def log(*x,L=lines):L.append(' '.join(map(str,x)))
        h.sk.log=log;mo=h.sk.mo
        for nm in('line','joints'):
            f0=getattr(mo,nm)
            def w(*ar,_f=f0,_n=nm,**kw):
                lab=kw.get('label',ar[1] if _n=='joints' and len(ar)>1 else '')
                try:return _f(*ar,**kw)
                finally:
                    p=blk(env);trace.append(dict(op=_n,label=lab,gerr=gerr(env),d_mm=np.round((p-p0)*1000,0).tolist(),held=env.truth().get('contacts_gripper')))
            setattr(mo,nm,w)
        err=None
        try:executor.run(h.sk,plan,v,ref,segs=segs)
        except SkillError as e:err={k:str(x) for k,x in e.info.items() if k in('what','stage','detail')}
        except Exception as e:err={'what':'exception','stage':repr(e)[:160]}
        env.wait(1.5);p=blk(env);t=env.truth()
        z=np.asarray(t['bodies']['zone']['world'],float)
        ok=bool(abs(p[0]-z[0])<=.065 and abs(p[1]-z[1])<=.065 and p[2]<T.SLAB_REST and 'block' not in t.get('contacts_gripper',[]))
        r=dict(seed=seed,variant=v,err=err,ok=ok,moved_mm=round(float(np.linalg.norm(p[:2]-p0[:2]))*1000),z_mm=round(float(p[2])*1000),
               dzone_mm=round(float(np.linalg.norm(p[:2]-z[:2]))*1000),trace=trace,log=[l.strip() for l in lines],wall=round(time.time()-T0,1))
        print(json.dumps({k:r[k] for k in('seed','variant','err','ok','moved_mm','z_mm','dzone_mm','wall')}),flush=True)
        with open(out,'a') as f:f.write(json.dumps(r)+'\n')
        env.tw.render.close();env.tw.render=None
