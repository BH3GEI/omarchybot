"""How predictable is the twin itself? Re-run calibrate rows in the twin with a tiny perturbation of the true joint zeros
(N(0, EPS) rad on joints 2-4, ~1-2 mm at the TCP, far below anything perception can resolve) and count how often the
outcome (deg >= taskdef.ROTATE_MIN_DEG) flips. A row whose outcome flips under 1 mm is a coin toss for any predictor.
    python harness/tools_wm/ceiling.py ROWS.jsonl --seeds 16-21 --k 3 --out harness/out/ceiling.jsonl"""
import sys,os,json,argparse,warnings
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]));warnings.filterwarnings('ignore')
import taskdef
import numpy as np
EPS=0.002

def run(args):
    seed,v,k=args
    import warnings;warnings.filterwarnings('ignore')
    import calibrate,executor,env as E
    from skills import SkillError
    from router import Harness
    e0=E.SimEnv('valve',seed,'random',render=False);d=np.asarray(e0.truth()['delta_true'],float);del e0
    d=d+np.r_[0,np.random.default_rng(1000*seed+k).normal(0,EPS,3),0]
    e=E.SimEnv('valve',seed,'random',delta=d.tolist());h=Harness(e,None,None,log=lambda *a:None,use_wm=False)
    views,segs,planes=h.survey()
    lev=min(segs,key=lambda g:np.linalg.norm(np.subtract(g['ctr'],calibrate.LEVER))+(0 if 'orange' in g['color'] else 1))
    plan=dict(calibrate.PLAN,target=lev['id']);err=None
    try:executor.run(h.sk,plan,v,lev,segs=segs)
    except SkillError as x:err=x.info.get('what')
    except Exception as x:err=repr(x)[:60]
    return {'seed':seed,'variant':v,'k':k,'deg':e.truth()['valve_deg'],'err':err}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('rows');ap.add_argument('--seeds',default='16-21');ap.add_argument('--k',type=int,default=3);ap.add_argument('--out',required=True)
    a=ap.parse_args();lo,_,hi=a.seeds.partition('-');S=set(range(int(lo),int(hi or lo)+1))
    R=[json.loads(l) for l in open(a.rows)];R=[r for r in R if r['seed'] in S]
    import concurrent.futures,multiprocessing as mp
    jobs=[(r['seed'],r['variant'],k) for r in R for k in range(a.k)]
    with concurrent.futures.ProcessPoolExecutor(int(os.environ.get('DORA_WM_WORKERS',5)),mp_context=mp.get_context('spawn')) as pool:
        for o in pool.map(run,jobs):open(a.out,'a').write(json.dumps(o)+'\n')
    out=[json.loads(l) for l in open(a.out)];key=lambda x:(x['seed'],json.dumps(x['variant'],sort_keys=True))
    base={key(r):r['real_deg']>=taskdef.ROTATE_MIN_DEG for r in R};grp={}
    for o in out:grp.setdefault(key(o),[]).append(o['deg']>=taskdef.ROTATE_MIN_DEG)
    fr=[np.mean(v+[base[k]]) for k,v in grp.items() if k in base];fr=np.array(fr)
    flips=np.mean([(0<f<1) for f in fr])
    print(f'rows {len(fr)}: outcome flips under {EPS} rad jitter in {flips:.2f} of rows; mean p(1-p) {np.mean(fr*(1-fr)):.3f} '
          f'(Brier floor of a perfect probabilistic predictor); real success {fr.mean():.2f}')
if __name__=='__main__':main()
