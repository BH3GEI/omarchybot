"""Labelled (scene, candidate variant, twin outcome) samples for the success critic. No LLM.

    $PY tools_critic/gen.py --task valve_turn --seeds 0-19 --out tools_critic/out/gen [--imagine] [--hard 0.6]

Per seed, exactly the decision the wm path faces: survey, plan from the library (plans/<task>.json) re-bound to the
scene, IK screening (<= 6 variants), plus the widened set (offset +-0.5 on the top 3) the router imagines when every
screened variant fails. For every candidate: critic features (harness/critic.py), optionally the physics imagination
(p, progress, wall time; run in this process, no pool), and the REAL outcome: a fresh twin at the same seed, the same
survey, then that variant executed once and scored by the suite's success test. One process per seed list.
--hard LEVEL: suite v2 difficulty (evalsuite/hard.py), drawn per seed exactly as `suite.py run --hard LEVEL` does; the
drawn parameters are stored in the record (analysis only, never a critic feature).
--imagine: the world model as the wm path runs it (WorldModel(particles=3, workers=1), one worker process): first the
screened set (timed), then the widened set (timed); rollouts are independent per variant, so the wm path's pick
(screened, widened only when every screened p is 0 with execution-level errors) is reproduced offline exactly."""
import os,sys,json,time,argparse,traceback,warnings
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('AISLE_SRC',str(ROOT.parent/'third_party'/'aisle'/'src'))
sys.path[:0]=[str(ROOT),str(ROOT/'harness'),str(ROOT.parent/'sim')]
warnings.filterwarnings('ignore')
import numpy as np
from evalsuite import tasks as T
from evalsuite.envwrap import SuiteEnv,LimitHit
from evalsuite.worker import LibMemory,library

HARD=None   # evalsuite.hard.parse(...) spec, set by main() from --hard
def setup(task,seed,error):
    from router import Harness
    spec=T.TASKS[task];env=SuiteEnv(T.scene_of(task),seed,error,limits=dict(spec['limits']),watch_held=('block',),hard=HARD if task=='valve_turn' else None)
    mem=LibMemory(library(task),spec['text'],False);h=Harness(env,None,mem,log=lambda *a:None,use_wm=False)
    views,segs,planes=h.survey();got=mem.get(spec['text'],segs)
    if got is None:return env,h,segs,planes,None,None
    plan=got[0];ref=next((g for g in segs if g['id']==plan['target']),None)
    return env,h,segs,planes,plan,ref

def candidates(h,plan,ref,segs):
    v=h.screen(plan,ref,segs=segs);wide=[dict(x,offset=o) for x in v[:3] for o in (-0.5,0.5)]
    return v+[w for w in wide if w not in v],len(v)

def execute(task,seed,error,v,ref0):
    import executor
    from skills import SkillError
    check,fail=T.CHECKS[task];w=time.time()
    env,h,segs,planes,plan,ref=setup(task,seed,error);t0=env.truth();err=None;lim=None
    same=ref is not None and float(np.linalg.norm(np.subtract(ref['ctr'],ref0['ctr'])))
    if ref is None:return {'err':'no_target','ok':False}
    s0=env.clock()
    try:executor.run(h.sk,plan,v,ref,segs=segs)
    except SkillError as e:err=f"{e.info.get('what')} {e.info.get('stage','')}".strip()
    except LimitHit as e:lim=e.kind
    except Exception as e:err='exception '+repr(e)[:120]
    try:env.hit=None;env.limits={};env.wait(1.5)
    except BaseException:pass
    t1=env.truth();aux={'hits':env.hits,'ever_held_block':'block' in env.ever_held};ok,info=check(t0,t1,aux)
    return {'ok':bool(ok),'info':info,'failure':None if ok else fail(t0,t1,aux,info),'err':err,'limit':lim,'ref_shift_m':same,
            'exec_sim_s':round(env.clock()-s0,1),'wall_s':round(time.time()-w,1)}|_close(env)

def _close(env):
    try:env.tw.render.close()
    except Exception:pass
    env.tw.render=None;return {}

WM=None
def imagine(segs,plan,cands,raw,planes,n_screen):
    """world-model p / progress / errors for every candidate; wall time of the screened set and of the widened set"""
    global WM
    import worldmodel as wmm
    if WM is None:WM=wmm.WorldModel(particles=3,workers=1)   # = evalsuite.worker for the wm path
    out={};order=[];dts=[]
    for part in (cands[:n_screen],cands[n_screen:]):
        if not part:dts.append(0.0);continue
        t=time.time();res=WM.imagine(segs,plan,part,raw,planes);dts.append(time.time()-t)
        for v,p,outs in res:
            out[json.dumps(v,sort_keys=True)]={'p':p,'prog':round(float(np.mean([o['progress'] for o in outs])),3),'errs':[(o['err'] or {}).get('what') for o in outs],
                                              'deg':[o.get('deg') for o in outs]}
        order.append([json.dumps(v,sort_keys=True) for v,_,_ in res])
    return out,order,dts

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--task',default='valve_turn');ap.add_argument('--seeds',default='0-3')
    ap.add_argument('--error',default='random');ap.add_argument('--out',default=str(ROOT/'tools_critic'/'out'/'gen'));ap.add_argument('--imagine',action='store_true')
    ap.add_argument('--no-exec',action='store_true');ap.add_argument('--hard',type=float,default=0.0)
    a=ap.parse_args();import critic as C
    global HARD
    from evalsuite import hard as HD;HARD=HD.parse(a.hard)
    seeds=[]
    for part in a.seeds.split(','):
        lo,_,hi=part.partition('-');seeds+=list(range(int(lo),int(hi or lo)+1))
    od=Path(a.out);od.mkdir(parents=True,exist_ok=True)
    for seed in seeds:
        f=od/f'{a.task}_{seed}.json'
        if f.exists():continue
        w0=time.time()
        try:
            env,h,segs,planes,plan,ref=setup(a.task,seed,a.error)
            if ref is None:f.write_text(json.dumps({'seed':seed,'task':a.task,'error':'no_target','cands':[]}));continue
            cands,n_screen=candidates(h,plan,ref,segs);raw=env.raw()
            t=time.time();sc=C.scene_features(plan,ref,segs);sc.update(C.view_features(h,ref));feats=[C.features(h,plan,ref,segs,v,raw,sc) for v in cands];t_feat=time.time()-t
            rec={'seed':seed,'task':a.task,'error':a.error,'hard':env.hard,'ref_ctr':ref['ctr'],'survey_wall_s':round(t-w0,1),'feat_wall_s':round(t_feat,3),'n_screen':n_screen,'cands':[]}
            im,order,t_im=imagine(segs,plan,cands,raw,planes,n_screen) if a.imagine else ({},[],None)
            rec['imagine_wall_s']=None if t_im is None else [round(x,1) for x in t_im];rec['imagine_order']=order
            _close(env)
            for v,ft in zip(cands,feats):
                c={'variant':v,'feat':ft,'wm':im.get(json.dumps(v,sort_keys=True))}
                if not a.no_exec:c['real']=execute(a.task,seed,a.error,v,ref)
                rec['cands'].append(c)
                print(seed,v,c['wm'] and c['wm']['p'],c.get('real',{}).get('ok'),c.get('real',{}).get('info'),c.get('real',{}).get('err'),flush=True)
            rec['wall_s']=round(time.time()-w0,1);f.write_text(json.dumps(rec,default=float))
        except Exception as e:
            traceback.print_exc();f.with_suffix('.err').write_text(repr(e))
if __name__=='__main__':main()
