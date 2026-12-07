"""CEM over the per-scene approach policy (approach.ApproachPolicy, 18 weights). The keypoint net is frozen
(weights/kpnet_proposal.npy). Outcome-only reward, random joint error, training seeds 30000+ (no overlap with eval 8-47
or the old training seeds), validation seeds 2000-2007.

reward = min(held_deg,90)/90 + 1*[final >= 72 and held_deg >= 72] + 0.5*[self-check == truth]
held_deg = true valve progress while the robot's own gripper reported holding (episode2). Progress by pushing earns
nothing, which is stricter than the old 'held' gate (old: any held part made the whole final angle count).

  sim/.venv/bin/python phase3/followup/train_approach.py --tag ap1 --gens 15 --pop 16 --k 4 --elite 4 --workers 6"""
import sys,json,time,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path[:0]=[str(HERE),str(HERE.parent)]
import numpy as np
KP=str(HERE.parent/'weights'/'kpnet_proposal.npy')

REWARD='v0'
def reward(r,w=0.5):
    if REWARD=='v0':   # ap1 (clean_ok was then the v0 definition, see episode2)
        h=float(r.get('held_deg',0.0));return min(max(h,0),90)/90+(1.0 if r.get('clean_ok_v0',r.get('clean_ok')) else 0.0)+w*float(r.get('selfcheck_agree',True))
    # 'hwm' (ap2): held high-water-mark progress + success (only if the gripper ever held) + 0.5 clean + 0.5 self-check
    h=float(r.get('hwm_hold_deg',0.0))
    return min(max(h,0),90)/90+(1.0 if r.get('truth_ok') and r.get('held') else 0.0)+0.5*bool(r.get('clean_ok'))+w*float(r.get('selfcheck_agree',True))

def sample_delta(seed,sd):
    """domain-randomised joint-zero error (ap2): planning-model delta + N(0, sd) on joints 2-4, per training seed.
    Same form as the twin's --error random (sd 0.04), only wider. The fitted delta is never used."""
    import kin
    r=np.random.default_rng(seed+7919);return np.asarray(kin.DELTA['B'],float)+np.r_[0,r.normal(0,sd,3),0]

def _work(args):
    theta,seed,error,attempts,sd=args
    import warnings;warnings.filterwarnings('ignore')
    sys.path[:0]=[str(HERE),str(HERE.parent)]
    import kp as K,episode2 as E2,approach as A
    net=K.ProposalKeypointNet(np.load(KP));pol=A.ApproachPolicy(theta)
    try:return E2.run_episode(net,seed,error,attempts=attempts,policy=pol,fallback=True,delta=sample_delta(seed,sd) if sd>0 else None)
    except Exception as e:return dict(seed=seed,truth_deg=0.0,truth_ok=False,ok=False,selfcheck_agree=True,held_deg=0.0,clean_ok=False,crash=repr(e)[:200])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--tag',default='ap1');ap.add_argument('--gens',type=int,default=15)
    ap.add_argument('--pop',type=int,default=16);ap.add_argument('--k',type=int,default=4);ap.add_argument('--elite',type=int,default=4)
    ap.add_argument('--sigma0',type=float,default=0.7);ap.add_argument('--min-sigma',type=float,default=0.15);ap.add_argument('--alpha',type=float,default=0.6)
    ap.add_argument('--workers',type=int,default=6);ap.add_argument('--attempts',type=int,default=2);ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--val-every',type=int,default=5);ap.add_argument('--error-sd',type=float,default=0.0,help='>0: domain-randomised joint error (sd rad) instead of the twin random 0.04')
    ap.add_argument('--reward',choices=['v0','hwm'],default='v0')
    a=ap.parse_args()
    global REWARD;REWARD=a.reward
    import approach as A
    import concurrent.futures,multiprocessing as mp
    pool=concurrent.futures.ProcessPoolExecutor(a.workers,mp_context=mp.get_context('spawn'))
    rng=np.random.default_rng(a.seed);mu=A.init_theta(np.load(KP));sd=np.full(A.N,a.sigma0)
    out=HERE.parent/'out'/'train'/f'fu_{a.tag}';out.mkdir(parents=True,exist_ok=True);log=open(out/'log.jsonl','a');json.dump(vars(a),open(out/'args.json','w'))
    vseeds=list(range(2000,2008));episodes=0
    def validate(gen):
        recs=list(pool.map(_work,[(mu,s,'random',a.attempts,0.0) for s in vseeds]))
        row=dict(kind='val',gen=gen,reward=float(np.mean([reward(r) for r in recs])),success=float(np.mean([r['truth_deg']>=72 for r in recs])),
                 clean=float(np.mean([bool(r.get('clean_ok')) for r in recs])),deg=float(np.mean([r['truth_deg'] for r in recs])),
                 approaches=[[x.get('approach') for x in r.get('attempts',[])] for r in recs])
        log.write(json.dumps(row)+'\n');log.flush();print('VAL',json.dumps(row),flush=True)
    np.save(out/'mu_g000.npy',mu)
    for gen in range(a.gens):
        if gen%a.val_every==0:validate(gen)
        t=time.time();C=mu+sd*rng.normal(0,1,(a.pop,A.N));C[0]=mu   # candidate 0 = the current mean
        seeds=[30000+a.seed*100000+gen*a.k+j for j in range(a.k)]
        recs=list(pool.map(_work,[(c,s,'random',a.attempts,a.error_sd) for c in C for s in seeds]));episodes+=len(recs)
        R=np.array([reward(r) for r in recs]).reshape(a.pop,a.k).mean(1)
        el=np.argsort(-R)[:a.elite];mu=a.alpha*C[el].mean(0)+(1-a.alpha)*mu;sd=np.maximum(a.min_sigma,a.alpha*C[el].std(0)+(1-a.alpha)*sd)
        aps=[x.get('approach') for r in recs for x in r.get('attempts',[])[:1]]
        row=dict(kind='train',gen=gen,episodes=episodes,reward=float(R.mean()),reward_max=float(R.max()),elite=float(R[el].mean()),
                 success=float(np.mean([r['truth_deg']>=72 for r in recs])),clean=float(np.mean([bool(r.get('clean_ok')) for r in recs])),
                 first_approach={k:aps.count(k) for k in set(aps) if k},sd=float(sd.mean()),wall=round(time.time()-t,1))
        log.write(json.dumps(row)+'\n');log.flush();print('GEN',json.dumps(row),flush=True)
        np.save(out/f'mu_g{gen+1:03d}.npy',mu);np.save(out/'sd_last.npy',sd)
    validate(a.gens);pool.shutdown()
if __name__=='__main__':main()
