"""One episode in one process:  python -m evalsuite.worker '<json job>'   (job: task path seed split error out)
Prints a last line 'ROW {json}' and writes the same row to <out>/<name>.row.json. Ground truth is read here, after the
episode, only to score it."""
import os,sys,json,time,shutil,tempfile,traceback,warnings
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('AISLE_SRC',str(ROOT.parent/'third_party'/'aisle'/'src'))
sys.path[:0]=[str(ROOT),str(ROOT/'harness'),str(ROOT.parent/'sim')]
warnings.filterwarnings('ignore')
import numpy as np
from evalsuite import tasks as T,paths as P
from evalsuite.envwrap import SuiteEnv,LimitHit

SKILL_ERR={'dropped','unreachable','empty_grasp','blocked','target_lost','cannot_look','rejected','bad_plan','exception','watcher'}

class LibMemory:
    """skill memory for a path: seeded from plans/<task>.json, never written back (episodes stay independent)"""
    def __init__(s,lib,text,use_variant):
        from router import Memory
        tmp=tempfile.mkdtemp(prefix='suitemem');f=Path(tmp)/'m.json';shutil.copy(lib,f);s.m=Memory(str(f));s.text=text;s.use_variant=use_variant;s.tmp=tmp
    def get(s,task,segs):
        """colour names flip at HSV boundaries (orange / orange-yellow): compare colour families"""
        fam=lambda g:dict(g,color=g['color'].split('-')[0])
        e=s.m.d.get(s.m.key(task))
        if e is None:return None
        saved=e['desc'];e['desc']=fam(saved)
        try:r=s.m.get(task,[fam(g)|{'_id':g['id']} for g in segs])
        finally:e['desc']=saved
        if r is None:return None
        plan,variant=r;return plan,(variant if s.use_variant else None)
    def put(s,*a,**k):pass

def save_plan(task,d):
    f=ROOT/'plans'/f'{task}.json';f.parent.mkdir(exist_ok=True);old=json.loads(f.read_text()) if f.exists() else {}
    old.update(d);f.write_text(json.dumps(old,indent=1))

def library(task):
    f=ROOT/'plans'/f'{task}.json'
    return f if f.exists() else None

def run_harness(job):
    task,path,seed,error=job['task'],job['path'],job['seed'],job['error'];spec=T.TASKS[task];cfg=P.PATHS[path];lim=spec['limits']
    import worldmodel as wmm
    from router import Harness
    from llm import STATS
    check,fail=T.CHECKS[task];log=lambda *a:print(*a,flush=True)
    from evalsuite import hard as HD
    env=SuiteEnv(T.scene_of(task),seed,error,limits=lim,watch_held=('block',),hard=HD.parse(**job['hard']) if job.get('hard') else None)
    t0=env.truth();mem=None;wm=None;tr=None
    from evalsuite import trace as TR
    if TR.wanted():   # viewer recording (viz/): reads state only, the episode is unchanged
        tr=env.trace=TR.Trace(env,f"{task}-{path}-{seed}");tr.install_som();log0=log
        def log(*a):tr.log(*a);log0(*a)
    from evalsuite import pen as PN
    if PN.wanted():env.pen=PN.Pen(env)   # twin-mj4b: penetration + step-speed stats (reads state only)
    if cfg['library']:
        lib=library(task)
        if lib is None:raise SystemExit(f'no plan library for {task}: run  suite.py teach {task}')
        mem=LibMemory(lib,spec['text'],cfg['library']=='plan+variant')
    if job.get('teach'):
        from router import Memory;tf=Path(tempfile.mkdtemp(prefix='suiteteach'))/'m.json';mem=Memory(str(tf))
    if cfg['wm']:wm=wmm.WorldModel(particles=3,workers=1)
    if path=='react':   # RoboWild react_move baseline: the LLM drives the arm directly (harness/react.py)
        from react import React;from geom import Model;h=React(env,Model(),log=log)
    elif path.startswith('codepol'):   # twin-amp code-as-policy (DORA_CODEPOL=1 registers the path; harness/codepol.py)
        import codepol as CP
        lib=os.environ.get('DORA_CODEPOL_LIB',str(ROOT/'plans'/'codepol_skills.json'))
        h=CP.CodePol(env,log=log,lib=lib,use_lib=(path=='codepol_mem'),task_id=task)
    else:h=Harness(env,wm,mem,log=log,llm_budget=cfg['llm'],use_wm=cfg['wm'],stats=None,task_id=task)
    llm0=STATS['calls'];tin0,tout0=STATS['in'],STATS['out'];crash=None;rec=None;w0=time.time()
    try:rec=h.episode(spec['text'],attempts=min(cfg['attempts'],lim['attempts']))
    except LimitHit as e:
        rec={'path':[],'attempts':[],'llm_calls':STATS['calls']-llm0,'llm_s':0,'wm_rollouts':0,'wm_s':0,'ok':False,'sim_s':round(env.clock()-env.t_start,1),'wall_s':round(time.time()-w0,1)}
        if (path=='react' or path.startswith('codepol')) and getattr(h,'rec',None):
            rec=dict(h.rec,ok=False,end=f'limit {e.kind}',attempts=[{'ok':False,'err':None,'evidence':f'limit {e.kind}'}],sim_s=rec['sim_s'],wall_s=rec['wall_s'],llm_s=round(h.rec['llm_s'],1))
        if getattr(h,'_rt0',None) is not None:   # robot-time accounting up to the limit (rtime.py)
            import rtime;rec['marks']=rtime.marks_rel(env.t_start,rtime.comp(h._rt0));rec['rt']=rtime.delta(h._rt0,rtime.snap());rec.update(rtime.summary(rec['rt'],rec['sim_s'],getattr(h,'_hidden',0.0)))
    except Exception as e:
        crash=repr(e)[:300];traceback.print_exc();rec={'path':[],'attempts':[],'llm_calls':0,'llm_s':0,'wm_rollouts':0,'wm_s':0,'ok':False,'sim_s':0,'wall_s':round(time.time()-w0,1)}
    # an episode that ended on its own is also scored after the scene settles
    try:env.hit=None;env.limits={};env.wait(1.5)
    except BaseException:pass
    t1=env.truth();aux={'hits':env.hits,'ever_held_block':'block' in env.ever_held}
    ok,info=check(t0,t1,aux)
    if wm:wm.close()
    if job.get('teach') and ok and mem.d:save_plan(task,mem.d)
    row=dict(task=task,path=path,seed=seed,error=error,ok=bool(ok),claim=bool(rec.get('ok')),info=info,route=rec['path'],n_attempts=len(rec['attempts']),
             llm_calls=rec['llm_calls'],llm_ok=STATS['calls']-llm0,llm_s=rec['llm_s'],wm_rollouts=rec['wm_rollouts'],wm_s=rec['wm_s'],sim_s=rec['sim_s'],wall_s=rec['wall_s'],limit=env.hit,
             cmds=env.cmds,errs=[(a.get('err') or {}).get('what') for a in rec['attempts']],evidence=[a.get('evidence') for a in rec['attempts']][-1:] )
    if STATS['calls']>llm0:row.update(llm_in=STATS['in']-tin0,llm_out=STATS['out']-tout0,llm_model=__import__('llm').MODEL,llm_cache=sum(c[2] for c in STATS.get('log',[])[-(STATS['calls']-llm0):]),llm_call_s=[c[0] for c in STATS.get('log',[])][-(STATS['calls']-llm0):])
    if path=='react':row.update({k:rec.get(k) for k in ('moves','move_fail','end','turns','done_note','llm_error')})
    if path.startswith('codepol'):row.update({k:rec.get(k) for k in ('end','cells','note','verified','debrief','llm_error')})
    for k in ('rt','stall_s','eq_s','move_frac','pipe','marks'):   # twin-pipe: equivalent real-robot time (harness/rtime.py), DORA_PIPE trace
        if k in rec:row[k]=rec[k]
    if 'critic_s' in rec:row['critic_s']=round(rec['critic_s'],3)
    sk=getattr(getattr(h,'h',h),'sk',None)   # DORA_WATCHER: per-step checks / redo / recoveries (harness/watcher.py)
    if getattr(sk,'watcher',None) is not None:row['watch']=sk.watcher.stats   # DORA_WM_CRITIC: wall time of the learned ranking
    row['failure']=None if ok else classify(row,fail(t0,t1,aux,info),crash,rec)
    if (path=='react' or path.startswith('codepol')) and not ok and str(rec.get('end'))=='llm_error':row['failure']='llm_error'   # infra, re-run with --retry-infra
    if crash:row['crash']=crash
    if env.hard:row['hard']=env.hard
    if env.pen:row['pen']=env.pen.row()
    if tr:tr.emit('truth',when='end',valve_deg=t1.get('valve_deg'));tr.close(row)
    if os.environ.get('SUITE_IMG'):
        from PIL import Image;Image.fromarray(env.view()).save(os.environ['SUITE_IMG'])
    return row

def classify(row,base,crash,rec):
    if crash:return 'crash'
    if row['limit']:return row['limit']
    if not rec['attempts']:return 'llm_error' if row['llm_calls']>row['llm_ok'] else 'no_plan'
    last=row['errs'][-1] if row['errs'] else None
    if last in SKILL_ERR and base in('no_turn','no_pick','out_of_reach','knocked','not_found'):return f'skill:{last}'
    if row['claim'] and base in('no_turn','partial_turn','no_pick'):return 'false_claim'
    return base

def main():
    job=json.loads(sys.argv[1]);t=T.TASKS[job['task']]
    if t['kind']=='harness':row=run_harness(job)
    elif t['kind']=='nav':
        from evalsuite.nav import run_nav;row=run_nav(job)
    else:
        from evalsuite.newbot import run_newbot;row=run_newbot(job)
    row['split']=job.get('split');Path(job['out']).parent.mkdir(parents=True,exist_ok=True);Path(job['out']).write_text(json.dumps(row,default=float))
    print('ROW',json.dumps(row,default=float),flush=True)
if __name__=='__main__':main()
