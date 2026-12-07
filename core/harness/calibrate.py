"""World-model calibration: imagine a fixed plan's variants, then run the SAME variants in the twin and compare.

    sim/.venv/bin/python harness/calibrate.py --seeds 0-3 --error random
Calibration tooling only: the lever segment is picked with the simulator's ground truth so that the comparison does
not depend on the agent. Prints per variant: imagined p / mean progress / failure modes vs the twin's real angle."""
import sys,os,json,time,argparse,math,warnings
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent));warnings.filterwarnings('ignore')
import numpy as np
import taskdef

PLAN={'object':{'motion':'hinge','pivot':'far_end','direction':'up'},
      'steps':[{'op':'grasp','approach':'auto'},{'op':'turn','deg':90},{'op':'release'},{'op':'retreat'}],
      'success':{'kind':'rotated','min_deg':70}}
LEVER=[0.351,0.032,0.101]   # valve_on_A lever centre (arm frame, true geometry)

def setup(seed,error):
    from env import SimEnv
    from router import Harness
    e=SimEnv('valve',seed,error);h=Harness(e,None,None,log=lambda *a:None,use_wm=False)
    views,segs,planes=h.survey()
    lev=min(segs,key=lambda g:np.linalg.norm(np.subtract(g['ctr'],LEVER))+(0 if 'orange' in g['color'] else 1))
    return e,h,segs,planes,dict(PLAN,target=lev['id']),lev

def real(args):
    seed,error,v=args
    import warnings;warnings.filterwarnings('ignore')
    import executor,probe
    from skills import SkillError
    e,h,segs,planes,plan,lev=setup(seed,error);err=None
    ev=probe.install(h.sk,probe.twin_truth(e))
    try:executor.run(h.sk,plan,v,lev,segs=segs)
    except SkillError as x:err=x.info.get('what')+' '+str(x.info.get('stage',''))
    except Exception as x:err=repr(x)[:80]
    t=e.truth()
    return {'deg':t['valve_deg'],'err':err,'ev':ev,'delta_err':(np.subtract(t['delta_true'],t['delta_model'])).round(4).tolist(),'base':t['base']}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seeds',default='0-3');ap.add_argument('--error',default='random')
    ap.add_argument('--particles',type=int,default=None);ap.add_argument('--out',default=str(Path(__file__).parent/'out'/'calib.jsonl'))
    ap.add_argument('--real-from',help='reuse the twin results of an earlier run (same seeds/variants; the twin is deterministic per host)')
    ap.add_argument('--true-particle',action='store_true',help='diagnostic: one extra rollout per variant with the TRUE joint error (weight 0, not in p)')
    a=ap.parse_args();os.environ['DORA_WM_PROBE']='1'
    seeds=[k for part in a.seeds.split(',') for lo,_,hi in [part.partition('-')] for k in range(int(lo),int(hi or lo)+1)]
    import worldmodel as wmm,concurrent.futures,multiprocessing as mp
    wm=wmm.WorldModel(particles=a.particles);rows=[];npart=len(wm.deltas);w0=wm.w.copy()
    cache={}
    if a.real_from:
        for l in open(a.real_from):
            r=json.loads(l);cache[(r['seed'],json.dumps(r['variant'],sort_keys=True))]={'deg':r['real_deg'],'err':r['real_err'],'ev':r.get('real_ev'),'delta_err':r.get('delta_err'),'base':r.get('real_base')}
    with concurrent.futures.ProcessPoolExecutor(int(os.environ.get('DORA_WM_WORKERS',6)),mp_context=mp.get_context('spawn')) as pool:
        for seed in seeds:
            e,h,segs,planes,plan,lev=setup(seed,a.error)
            cached=[json.loads(k[1]) for k in cache if k[0]==seed]
            if cached:variants=cached   # same seed -> same screen result (deterministic); router.screen costs ~15 min here
            else:
                variants=h.screen(plan,lev,segs=segs)
                variants+= [dict(v,offset=o) for v in variants[:2] for o in (-0.5,0.5)]
            wm.deltas=wm.deltas[:npart];wm.w=w0.copy()
            if a.true_particle:wm.deltas.append(np.asarray(e.truth()['delta_true'],float));wm.w=np.r_[w0,0.0]
            t=time.time();res=wm.imagine(segs,plan,variants,e.raw(),planes);tw=time.time()-t
            e.tw.render.close();e.tw.render=None
            key=lambda v:(seed,json.dumps(v,sort_keys=True))
            todo=[v for v,_,_ in res if key(v) not in cache]
            for v,r in zip(todo,pool.map(real,[(seed,a.error,v) for v in todo])):cache[key(v)]=r
            reals=[cache[key(v)] for v,_,_ in res]
            print(f'seed {seed}: imagined {len(variants)} variants in {tw:.0f} s')
            for (v,p,outs),r in zip(res,reals):
                tp=outs[npart] if len(outs)>npart else None;outs=outs[:npart]
                row={'seed':seed,'variant':v,'p':p,'wm_deg':[o.get('deg') for o in outs],'wm_err':[(o['err'] or {}).get('what') for o in outs],
                     'wm_stage':[(o['err'] or {}).get('stage') for o in outs],'real_deg':r['deg'],'real_err':r['err'],
                     'wm_prog':[o.get('progress') for o in outs],'wm_ev':[o.get('ev') for o in outs],'real_ev':r['ev'],'delta_err':r['delta_err'],'real_base':r['base']}
                if tp:row['tp']={'ok':tp['ok'],'deg':tp.get('deg'),'err':(tp['err'] or {}).get('what'),'stage':(tp['err'] or {}).get('stage'),'ev':tp.get('ev')}
                rows.append(row);open(a.out,'a').write(json.dumps(row,default=float)+'\n')
                print(f"  {v['approach']:8s} base{v['base_dx']:+.2f} off{v.get('offset',0):+.1f} | WM p={p:.2f} deg={row['wm_deg']} {row['wm_err']} | TRUE-P {row.get('tp',{}).get('deg')} | REAL {r['deg']:6.1f} {r['err']}",flush=True)
    wm.close()
    if rows:
        x=np.array([np.mean([d or 0 for d in r['wm_deg']]) for r in rows]);y=np.array([r['real_deg'] for r in rows])
        print(f'\nWM mean deg vs real deg: corr {np.corrcoef(x,y)[0,1]:.2f}; WM success {np.mean(x>=taskdef.ROTATE_MIN_DEG):.2f} vs real success {np.mean(y>=taskdef.ROTATE_MIN_DEG):.2f}')
if __name__=='__main__':main()
