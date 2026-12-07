"""Alternative to train_es.py (which did not get off the ground, see README): cross-entropy method over the weights of
the smallest keypoint net (kp.LinearKeypointNet, 24 weights). Same reward, outcome only (train_es.reward).

Each generation: --pop candidates ~ N(mu, diag sigma^2), every candidate runs the SAME --k training seeds (common random
numbers), elites = top --elite by mean reward, mu/sigma refit to the elites (smoothed), sigma floor --min-sigma.

  sim/.venv/bin/python phase3/train_cem.py --tag cem1 --gens 25 --pop 24 --k 2 --elite 6 --workers 8"""
import sys,json,time,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import numpy as np
import train_es
REWARD_MODE=True
def reward(rec,w):return train_es.reward(rec,w,collide_zero=REWARD_MODE)

NET='linear'
def _work(args):
    theta,seed,error,attempts,net=args
    import warnings;warnings.filterwarnings('ignore')
    import kp as K,episode as E
    try:return E.run_episode((K.ProposalKeypointNet if net=='proposal' else K.LinearKeypointNet)(theta),seed,error,jitter=True,attempts=attempts,diag=True)
    except Exception as e:return dict(seed=seed,truth_deg=0.0,truth_ok=False,ok=False,selfcheck_agree=True,crash=repr(e)[:200])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--tag',default='cem');ap.add_argument('--gens',type=int,default=25)
    ap.add_argument('--pop',type=int,default=24);ap.add_argument('--k',type=int,default=2);ap.add_argument('--elite',type=int,default=6)
    ap.add_argument('--sigma0',type=float,default=3.0);ap.add_argument('--min-sigma',type=float,default=0.3);ap.add_argument('--alpha',type=float,default=0.7)
    ap.add_argument('--workers',type=int,default=8);ap.add_argument('--error',default='random');ap.add_argument('--w-check',type=float,default=0.5)
    ap.add_argument('--seed',type=int,default=0);ap.add_argument('--reward',choices=['collision','held','none'],default='collision');ap.add_argument('--init-mu',default='');ap.add_argument('--net',choices=['linear','proposal'],default='linear');ap.add_argument('--val-every',type=int,default=5);ap.add_argument('--val-seeds',default='2000-2007')
    a=ap.parse_args()
    global REWARD_MODE
    REWARD_MODE={'collision':True,'held':'held','none':False}[a.reward]
    import kp as K
    import concurrent.futures,multiprocessing as mp
    pool=concurrent.futures.ProcessPoolExecutor(a.workers,mp_context=mp.get_context('spawn'))
    rng=np.random.default_rng(a.seed);D=(K.ProposalKeypointNet if a.net=='proposal' else K.LinearKeypointNet).n;mu=np.load(a.init_mu) if a.init_mu else np.zeros(D);sd=np.full(D,a.sigma0)
    out=HERE/'out'/'train'/a.tag;out.mkdir(parents=True,exist_ok=True);log=open(out/'log.jsonl','a');json.dump(vars(a),open(out/'args.json','w'))
    vlo,vhi=map(int,a.val_seeds.split('-'));vseeds=list(range(vlo,vhi+1));episodes=0;best=(-1,None)
    def validate(gen,theta,name):
        recs=list(pool.map(_work,[(theta,s,a.error,1,a.net) for s in vseeds]))
        row=dict(kind='val',gen=gen,which=name,reward=float(np.mean([reward(r,a.w_check) for r in recs])),success=float(np.mean([r['truth_deg']>=72 for r in recs])),
                 deg=float(np.mean([r['truth_deg'] for r in recs])),check=float(np.mean([r['selfcheck_agree'] for r in recs])),
                 px=[(r.get('diag_first') or {}).get('px_err') for r in recs])
        log.write(json.dumps(row)+'\n');log.flush();print('VAL',json.dumps(row),flush=True);return row
    for gen in range(a.gens):
        if gen%a.val_every==0 and gen:validate(gen,mu,'mean');np.save(out/f'mu_g{gen:03d}.npy',mu)
        t=time.time();C=mu+sd*rng.normal(0,1,(a.pop,D));seeds=[20000+a.seed*100000+gen*a.k+j for j in range(a.k)]
        jobs=[(c,s,a.error,1,a.net) for c in C for s in seeds];recs=list(pool.map(_work,jobs));episodes+=len(recs)
        R=np.array([reward(r,a.w_check) for r in recs]).reshape(a.pop,a.k).mean(1)
        el=np.argsort(-R)[:a.elite];mu=a.alpha*C[el].mean(0)+(1-a.alpha)*mu;sd=np.maximum(a.min_sigma,a.alpha*C[el].std(0)+(1-a.alpha)*sd)
        if R[el[0]]>best[0]:best=(float(R[el[0]]),C[el[0]])
        row=dict(kind='train',gen=gen,episodes=episodes,reward=float(R.mean()),reward_max=float(R.max()),elite=float(R[el].mean()),
                 success=float(np.mean([r['truth_deg']>=72 for r in recs])),deg=float(np.mean([r['truth_deg'] for r in recs])),
                 check=float(np.mean([r['selfcheck_agree'] for r in recs])),sd=float(sd.mean()),wall=round(time.time()-t,1))
        log.write(json.dumps(row)+'\n');log.flush();print('GEN',json.dumps(row),flush=True)
        np.save(out/'mu_last.npy',mu);np.save(out/'sd_last.npy',sd)
    validate(a.gens,mu,'mean');np.save(out/f'mu_g{a.gens:03d}.npy',mu);pool.shutdown()
if __name__=='__main__':main()
