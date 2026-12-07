"""grasp_bench.py OUT.jsonl SEEDS [K] : the valve plan from the frozen memory, executed once per (seed, variant) on a
fresh twin, for the first K screened variants (no LLM, no world model, so the same tree gives the same numbers).
One json line per trial: variant, skill error, true lever angle, whether the first grasp held the lever, servo log.
Run from the worktree root (harness/ on the path)."""
import sys,json,time;sys.path.insert(0,'harness')
import numpy as np
import taskdef
from pathlib import Path
from env import SimEnv
from router import Harness,Memory
import executor
from skills import SkillError
TASK='Turn the orange valve lever up by 90 degrees.';HERE=Path(__file__).parent
out=Path(sys.argv[1]);a,_,b=sys.argv[2].partition('-');seeds=range(int(a),int(b or a)+1);K=int(sys.argv[3]) if len(sys.argv)>3 else 3
def lever_frame(env):
    """TRUE grasp point (tcp site + GRIPPER grasp) and approach axis in the lever box frame (m; x along the lever,
    y across its 8 mm thickness, z across its 16 mm height; origin at the box centre)"""
    import numpy as np
    from geom import GRIPPER
    d=env.tw.d;t=d.site('tcp');Rt=t.xmat.reshape(3,3);L=d.geom('lever');RL=L.xmat.reshape(3,3)
    p=RL.T@(t.xpos+Rt@GRIPPER['grasp']-L.xpos);a=RL.T@(Rt@GRIPPER['approach_axis'])
    return dict(p=np.round(p*1000,1).tolist(),a=np.round(a,2).tolist())
def setup(seed):
    env=SimEnv('valve',seed,'random');lines=[]
    h=Harness(env,None,Memory(str(HERE/'memory.json')),log=lambda *x:lines.append(' '.join(map(str,x))),llm_budget=0,use_wm=False)
    _,segs,_=h.survey();plan,_=h.mem.get(TASK,segs);ref=next(g for g in segs if g['id']==plan['target'])
    return env,h,segs,plan,ref,lines
for seed in seeds:
    rec={};env,h,segs,plan,ref,_=setup(seed);variants=h.screen(plan,ref,segs=segs)[:K]
    for i,v in enumerate(variants):
        rec={};T=time.time()
        if i:env,h,segs,plan,ref,lines=setup(seed)
        else:lines=[]
        def log(*x,L=lines,env=env):
            s=' '.join(map(str,x));L.append(s)
            if s.startswith('  turned') or s.startswith('  re-grasp'):
                t=env.truth();L.append(f"    TRUTH valve_deg {t.get('valve_deg')} contacts {t.get('contacts_gripper')}")
            if s.startswith('  holding') and 'held' not in rec:rec['held']='valve_lever' in (env.truth().get('contacts_gripper') or [])
        h.sk.log=log;mo=h.sk.mo;line0=mo.line;rec['ins']=[]
        def line(p0,p1,pitch,roll,label='',_l=line0,**kw):
            if label!='insert':return _l(p0,p1,pitch,roll,label=label,**kw)
            a=lever_frame(env);
            try:return _l(p0,p1,pitch,roll,label=label,**kw)
            finally:rec['ins'].append(dict(pre=a,post=lever_frame(env)))
        mo.line=line
        err=None
        try:executor.run(h.sk,plan,v,ref,segs=segs)
        except SkillError as e:err={k:str(x) for k,x in e.info.items() if k in('what','stage')}
        except Exception as e:err={'what':'exception','stage':repr(e)[:120]}
        deg=env.truth().get('valve_deg')
        r=dict(seed=seed,variant=v,err=err,deg=deg,ok=bool(deg is not None and deg>=taskdef.ROTATE_MIN_DEG),held=rec.get('held'),ins=rec['ins'],wall=round(time.time()-T,1),
               servo=[l.strip() for l in lines if any(w in l for w in ('servo','turned','re-grasp','TRUTH','grasp ','final4'))])
        if h.sk.final is not None:   # DORA_SKILL set: how each last-4-cm ended (twin truth) and the estimator's time
            r['final']=h.sk.final.hist;ms=getattr(h.sk.final.est,'ms',None)
            if ms:r['est_ms']=np.round(np.mean(ms,0),2).tolist()
        if h.sk.turn_est is not None:r['turn_log']=h.sk.state.get('turn_log')   # DORA_TURN set: the estimator's readings
        try:print(json.dumps({k:r[k] for k in ('seed','variant','err','deg','held','wall')}),flush=True)
        except OSError:pass
        for t in range(120):   # the shared machine's disk fills up now and then: wait it out
            try:
                with open(out,'a') as f:f.write(json.dumps(r)+'\n')
                break
            except OSError as e:
                if e.errno!=28 or t==119:raise
                time.sleep(30)
        env.tw.render.close();env.tw.render=None   # one live renderer per process (as harness/run.py does)
