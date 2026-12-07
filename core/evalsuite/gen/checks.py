"""Automatic checks for generated tasks.   python -m evalsuite.gen.checks <stable|oracle|teach> TASK SEEDS [--level L] --out FILE
  stable  (a) physics: no action for 5 s of sim time; every body stays within 1 mm / 0.1 deg, and the task is not already solved
  oracle  (b) solvable: the plan in defs.GEN with the target bound from ground truth, variants from the production screen(), up to 4
          attempts, accepted/stopped by the TRUE check (not the robot's verify). Counts seeds solved.
  teach   write plans/<task>.json: the same plan run through Harness.episode (memory file written on the robot's own verified success)."""
import os,sys,json,time,argparse,tempfile,warnings
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
os.environ['SUITE_GEN']='1';os.environ.setdefault('AISLE_SRC',str(ROOT.parent/'third_party'/'aisle'/'src'))
sys.path[:0]=[str(ROOT),str(ROOT/'harness'),str(ROOT.parent/'sim')]
warnings.filterwarnings('ignore')
import numpy as np
from evalsuite import tasks as T
from evalsuite.envwrap import SuiteEnv,LimitHit
from evalsuite import hard as HD
from evalsuite.gen import defs

def spec(level):return HD.parse(level=level) if level>0 else None
def make_env(task,seed,level,limits=True):
    return SuiteEnv(T.scene_of(task),seed,'random',limits=T.TASKS[task]['limits'] if limits else None,watch_held=('block','cup'),hard=spec(level))
def nearest(segs,anchor,pick=None):
    """the segment for the true target: colour family and kind from the task's `pick` hint (what a perception-literate person would say), nearest to the true anchor"""
    c=[g for g in segs if (not pick or (g['color'].split('-')[0] in pick['colors'] and g['kind']==pick['kind'] and g['top_cm']>=pick.get('min_top',-99)))] or segs
    return min(c,key=lambda g:np.linalg.norm(np.asarray(g['ctr'])-anchor))

def stable(a):
    out=[]
    for seed in a.seeds:
        env=make_env(a.task,seed,a.level,limits=False);t0=env.truth();env.wait(5.0);t1=env.truth()
        dp=max(float(np.abs(np.subtract(t1['bodies'][k]['world'],v['world'])).max()) for k,v in t0['bodies'].items())*1000
        dq=max(float(np.abs(np.subtract(t1['bodies'][k]['quat'],v['quat'])).max()) for k,v in t0['bodies'].items())
        ok0,info=T.CHECKS[a.task][0](t0,t1,{})
        out.append(dict(seed=seed,dt=round(t1['time']-t0['time'],2),max_move_mm=round(dp,3),max_dquat=round(dq,5),solved_untouched=bool(ok0),stable=bool(dp<1.0 and dq<0.0017 and not ok0),axis=env.hard))
        print(out[-1],flush=True)
    return out

env_ref=[None]
def survey(a):
    import perception as pc
    from router import Harness
    from PIL import Image
    g=defs.GEN[a.task]
    for seed in a.seeds:
        env=make_env(a.task,seed,a.level,limits=False);t=env.truth();h=Harness(env,None,None,log=print,llm_budget=0,use_wm=False)
        views,segs,planes=h.survey();print('anchor',np.round(g['anchor'](t),3).tolist(),'planes',planes);print(pc.describe(segs))
        Image.fromarray(env.view()).save(f'gen_results/view_{a.task}_{seed}.png')
        for i,(v,c) in enumerate(views):Image.fromarray(v).save(f'gen_results/som_{a.task}_{seed}_{i}.png')
    return []

def graspdbg(a):
    from router import Harness,LAND_X
    from skills import APPROACH
    g=defs.GEN[a.task]
    env=make_env(a.task,a.seeds[0],a.level,limits=False);h=Harness(env,None,None,log=print,llm_budget=0,use_wm=False);views,segs,planes=h.survey()
    ref=nearest(segs,g['anchor'](env.truth()),g.get('pick'));print('ref',ref['id'],ref['color'],ref['kind'],ref['ext_cm'],np.round(ref['ctr'],3))
    raw=env.raw()
    for dx in (0.0,0.04,-0.04):
      from executor import shift
      r=shift(ref,[-dx,0,0])
      for ap,pitch in APPROACH.items():
        try:
            gp,close=h.sk.grasp_geom(r,ap);av=h.sk.approach_dir(pitch,gp);print(dx,ap,'g',np.round(gp,3),'low',h.sk.low)
            h.sk.mo.solve(gp-av*0.07,pitch,close,raw=raw);h.sk.mo.solve(gp,pitch,close,raw=raw);print('   ok')
        except Exception as e:print(dx,ap,'FAIL',repr(e)[:150])
    return []

class TruthPerceiver:
    """eye-in-hand perception from ground truth: the camera sees the true surface of the target geoms (faces towards the eye), projected through
    the robot's own camera model exactly like worldmodel.OraclePerceiver (no rendering, no clutter, no segmentation errors)"""
    def __init__(s,env,model,geoms):
        from worldmodel import OraclePerceiver
        s.env=env;s.geoms=geoms;s.o=OraclePerceiver(env,model,None);s.o.surface=s.surface;s.locate=s.o.locate
    def surface(s,eye,step=0.003):
        tw=s.env.tw;pts=[]
        for gid in s.geoms:
            typ=tw.m.geom_type[gid];h=tw.m.geom_size[gid];c=tw.d.geom_xpos[gid];R=tw.d.geom_xmat[gid].reshape(3,3);L=[];N=[]
            if typ==6:
                for a in range(3):
                    b,cc=[i for i in range(3) if i!=a]
                    for sg in (-1,1):
                        U,V=np.meshgrid(np.linspace(-h[b],h[b],max(2,int(2*h[b]/step)+1)),np.linspace(-h[cc],h[cc],max(2,int(2*h[cc]/step)+1)))
                        X=np.zeros((U.size,3));X[:,a]=sg*h[a];X[:,b]=U.ravel();X[:,cc]=V.ravel();L.append(X);n=np.zeros(3);n[a]=sg;N.append(np.tile(n,(len(X),1)))
            elif typ==5:
                th=np.linspace(0,2*np.pi,max(8,int(2*np.pi*h[0]/step)),endpoint=False);zz=np.linspace(-h[1],h[1],max(2,int(2*h[1]/step)+1))
                T,Z=np.meshgrid(th,zz);X=np.c_[h[0]*np.cos(T).ravel(),h[0]*np.sin(T).ravel(),Z.ravel()];L.append(X);N.append(np.c_[np.cos(T).ravel(),np.sin(T).ravel(),0*Z.ravel()])
                rr=np.arange(0,h[0],step);T2,R2=np.meshgrid(th,rr)
                for sg in (-1,1):
                    X=np.c_[(R2*np.cos(T2)).ravel(),(R2*np.sin(T2)).ravel(),sg*h[1]*np.ones(T2.size)];L.append(X);N.append(np.tile([0,0,sg],(len(X),1)))
            else:raise ValueError(f'geom type {typ}')
            X=np.vstack(L)@R.T+c;Nn=np.vstack(N)@R.T;pts.append(X[(Nn*(eye-X)).sum(1)>0])
        return np.vstack(pts) if pts else np.zeros((0,3))

def truth_ref(env,per,anchor):
    """the target segment as the robot's camera would give it from a good vantage (looked at from 0.24 m); returns a segment dict"""
    return None

def attempt_once(h,env,plan,variant,ref,segs):
    import executor;env_ref[0]=env
    from skills import SkillError
    err=None
    try:executor.run(h.sk,plan,variant,ref,segs=segs)
    except SkillError as e:err=e.info
    except LimitHit:raise
    except Exception as e:err={'what':'exception','detail':repr(e)[:120]}
    if err and os.environ.get('GEN_DBG'):
        m,d=env.tw.m,env.tw.d;pairs=set()
        for c in d.contact[:d.ncon]:
            a,b=m.body(m.geom_bodyid[c.geom1]).name,m.body(m.geom_bodyid[c.geom2]).name
            if a!='world' and b!='world':pairs.add((a,b))
        err['detail']=f"{err.get('detail','')} | contacts {sorted(pairs)} tcp {np.round(env.truth()['tcp_true_arm'],3).tolist()}" 
    return err

def oracle_t(a):
    """(b) with ground-truth perception: no survey, no segmentation; the target segment comes from the true geoms. Solvable-by-the-skill-stack test."""
    from router import Harness
    import perception as pc
    g=defs.GEN[a.task];out=[]
    for seed in a.seeds:
        t00=time.time();env=make_env(a.task,seed,a.level);t0=env.truth();h=Harness(env,None,None,log=(print if os.environ.get('GEN_V') else (lambda *x:None)),llm_budget=0,use_wm=False)
        tw=env.tw;bname,gname=g['target'];bid=tw.m.body(bname).id
        geoms=[i for i in range(tw.m.ngeom) if tw.m.geom_bodyid[i]==bid and (gname is None or tw.m.geom(i).name==gname)]
        h.sk.per=TruthPerceiver(env,h.m,geoms);tried=[];ok=False;info={};errs=[];n=0
        try:
            h.sk.mo.lease(90)
            for k in range(4):
                # a first look: bring the hand to a view of the target, then ask the truth perceiver for the segment
                tgt=g['anchor'](env.truth());h.sk.mo.look(tgt,0.24)
                seg=h.sk.per.locate({'axis':[1,0,0]})
                if seg is None:errs.append('not_visible');break
                P=np.asarray(seg['P']);ref=dict(seg,id='0',color='x',kind='object',ext_cm=(np.ptp(P,axis=0)*100).tolist(),top_cm=float((P[:,2].max()-pc.FLOOR_Z)*100) if hasattr(pc,'FLOOR_Z') else 10.0,floor_z=None)
                plan=dict(g.get('plan_fn',lambda t0,p:p)(t0,g['plan']),target='0');vs=[v for v in h.screen(plan,ref,segs=[ref]) if v not in tried]
                if not vs:errs.append('no_variant');break
                v=vs[0];err=attempt_once(h,env,plan,v,ref,[ref]);n+=1;errs.append(None if not err else f"{err.get('what')}:{err.get('stage','')}:{str(err.get('detail',''))[:120]}")
                dx=v.get('base_dx',0.0);h.sk.release();h.sk.retreat()
                env.hit=None;saved=env.limits;env.limits={};env.wait(1.5);env.limits=saved
                ok,info=T.CHECKS[a.task][0](t0,env.truth(),{'hits':env.hits})
                if ok:break
                tried.append(v);h.sk.release();h.sk.retreat();h.sk.rest()
                if abs(dx)>1e-3:h.sk.mo.base(-0.04*np.sign(dx),0,0,abs(dx)/0.04);env.wait(0.3)
        except LimitHit as e:errs.append('limit:'+e.kind)
        except Exception as e:
            import traceback;errs.append(repr(e)[:120]);
            if os.environ.get('GEN_V'):traceback.print_exc()
        out.append(dict(seed=seed,ok=bool(ok),attempts=n,errs=errs,variant=(tried+[v])[-1] if n else None,info=info,sim_s=round(env.clock(),1),wall_s=round(time.time()-t00,1),axis=env.hard))
        print(out[-1],flush=True)
    return out

def oracle(a):
    from router import Harness
    from skills import SkillError
    g=defs.GEN[a.task];out=[]
    for seed in a.seeds:
        t00=time.time();env=make_env(a.task,seed,a.level);t0=env.truth();h=Harness(env,None,None,log=(print if os.environ.get('GEN_V') else (lambda *x:None)),llm_budget=0,use_wm=False)
        tried=[];ok=False;info={};errs=[];n=0
        try:
            views,segs,planes=h.survey()
            for k in range(4):
                ref=nearest(segs,g['anchor'](env.truth()),g.get('pick'));plan=dict(g.get('plan_fn',lambda t0,p:p)(t0,g['plan']),target=ref['id'])
                vs=[v for v in h.screen(plan,ref,segs=segs) if v not in tried]
                if not vs:errs.append('no_variant');break
                v=vs[0]
                if os.environ.get('GEN_V'):print('ATTEMPT',v,'ref',ref['id'],ref['color'],ref['ext_cm'],'ctr',np.round(ref['ctr'],3).tolist(),'anchor',np.round(g['anchor'](env.truth()),3).tolist(),'P x range',np.round([np.min(ref['P'][:,0]),np.max(ref['P'][:,0])],3).tolist(),flush=True)
                err=attempt_once(h,env,plan,v,ref,segs);n+=1;errs.append(None if not err else f"{err.get('what')}:{err.get('stage','')}:{str(err.get('detail',''))[:200]}")
                dx=v.get('base_dx',0.0)
                if plan['success']['kind']!='lifted':h.sk.release();h.sk.retreat()
                env.hit=None;saved=env.limits;env.limits={};env.wait(1.5);env.limits=saved
                ok,info=T.CHECKS[a.task][0](t0,env.truth(),{'hits':env.hits})
                if ok:break
                tried.append(v);h.sk.release();h.sk.retreat();h.sk.rest()
                if abs(dx)>1e-3:h.sk.mo.base(-0.04*np.sign(dx),0,0,abs(dx)/0.04);env.wait(0.3)
                views,segs,planes=h.survey()
        except LimitHit as e:errs.append('limit:'+e.kind)
        except Exception as e:errs.append(repr(e)[:100])
        out.append(dict(seed=seed,ok=bool(ok),attempts=n,errs=errs,variant=(tried+[v])[-1] if n else None,info=info,sim_s=round(env.clock(),1),wall_s=round(time.time()-t00,1),axis=env.hard))
        print(out[-1],flush=True)
    return out

def teach(a):
    """plans/<task>.json from a plan I wrote, run through Harness.episode on a train seed. The library entry is written when the TRUE check passes
    (the robot's own verify sometimes cannot see a push/pull result: it re-finds the object near its old place); its claim is logged next to it."""
    from router import Harness,Memory
    from evalsuite.worker import save_plan
    g=defs.GEN[a.task];out=[]
    for seed in a.seeds:
        env=make_env(a.task,seed,a.level);t0=env.truth();tmp=Path(tempfile.mkdtemp())/'m.json';last={}
        class Seeded(Memory):
            def get(s,task,segs):
                seg=nearest(segs,g['anchor'](env.truth()),g.get('pick'));last['seg']=seg;return dict(g['plan'],target=seg['id']),None
        mem=Seeded(str(tmp));h=Harness(env,None,mem,log=print,llm_budget=0,use_wm=False)
        try:rec=h.episode(T.TASKS[a.task]['text'],attempts=3)
        except LimitHit:rec={'ok':False,'attempts':[]}
        env.hit=None;env.limits={};env.wait(1.5);ok,info=T.CHECKS[a.task][0](t0,env.truth(),{})
        out.append(dict(seed=seed,robot_claim=bool(rec['ok']),true_ok=bool(ok),info=info));print(out[-1],flush=True)
        if ok and rec['attempts']:
            if not mem.d:mem.put(T.TASKS[a.task]['text'],dict(g['plan'],target=last['seg']['id']),last['seg'],rec['attempts'][-1]['variant'])
            save_plan(a.task,mem.d);print('library written',a.task);break
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('cmd');ap.add_argument('task');ap.add_argument('seeds');ap.add_argument('--level',type=float,default=0.6);ap.add_argument('--out',default='');ap.add_argument('--jobs',type=int,default=3)
    a=ap.parse_args();s=a.seeds;a.seeds=list(range(int(s.split('-')[0]),int(s.split('-')[1])+1)) if '-' in s else [int(x) for x in s.split(',')]
    if a.cmd in('oracle','oracle_t','teach') and len(a.seeds)>1 and not os.environ.get('GEN_CHILD'):   # a Harness keeps process-global state: one episode per process
        import subprocess,concurrent.futures as cf
        def one(sd):
            f=tempfile.mktemp(suffix='.json');subprocess.run([sys.executable,'-m','evalsuite.gen.checks',a.cmd,a.task,str(sd),'--level',str(a.level),'--out',f],env=dict(os.environ,GEN_CHILD='1'),cwd=str(ROOT),stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            try:return json.load(open(f))
            except Exception:return [dict(seed=sd,ok=False,errs=['child_crash'])]
        with cf.ThreadPoolExecutor(a.jobs) as ex:r=[x for rr in ex.map(one,a.seeds) for x in rr]
        for x in r:print(x,flush=True)
        if a.out:Path(a.out).parent.mkdir(parents=True,exist_ok=True);Path(a.out).write_text(json.dumps(r,default=float,indent=0))
        sys.exit(0)
    r={'stable':stable,'oracle':oracle,'teach':teach,'survey':survey,'oracle_t':oracle_t,'graspdbg':graspdbg}[a.cmd](a)
    if a.out:Path(a.out).parent.mkdir(parents=True,exist_ok=True);Path(a.out).write_text(json.dumps(r,default=float,indent=0))
