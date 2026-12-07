"""Eval for follow-up 3 (episode4 = episode3 + Skills3), copy of followup2/eval3.py. Writes phase3/out/eval/<tag>.jsonl (one line per episode, same fields as
followup/eval2 plus the new per-attempt fields).

  sim/.venv/bin/python phase3/followup2/eval3.py --policy phase3/weights/approach_policy_ap2.npy --servo-abort \\
      --kw '{"measure_turn":true,"range_regrasp":true}' --seeds 8-47 --error random --tag fu2_x_random
  --error-sd 0.09: domain-randomised joint error (training-style, followup/train_approach.sample_delta) instead of
  the twin's error mode (used only on TRAINING seeds, >= 60000, for development)."""
import sys,json,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path[:0]=[str(HERE),str(HERE.parent/'followup2'),str(HERE.parent),str(HERE.parent/'followup')]
import numpy as np
KP=str(HERE.parent/'weights'/'kpnet_proposal.npy')

def sample_delta(seed,sd):
    import kin;r=np.random.default_rng(seed+7919);return np.asarray(kin.DELTA['B'],float)+np.r_[0,r.normal(0,sd,3),0]

def _work(args):
    pol,seed,error,attempts,fallback,abort_mm,kw,sd=args
    import warnings;warnings.filterwarnings('ignore')
    sys.path[:0]=[str(HERE),str(HERE.parent/'followup2'),str(HERE.parent),str(HERE.parent/'followup')]
    import kp as K,episode4 as E3,approach as A
    net=K.ProposalKeypointNet(np.load(KP))
    try:return E3.run_episode(net,seed,error,attempts=attempts,policy=None if pol is None else A.ApproachPolicy(pol),fallback=fallback,
                              servo_abort_mm=abort_mm,delta=sample_delta(seed,sd) if sd>0 else None,**kw)
    except Exception as e:return dict(seed=seed,error=error,truth_deg=0.0,truth_ok=False,ok=False,selfcheck_agree=True,held_deg=0.0,clean_ok=False,crash=repr(e)[:200])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--policy',default='');ap.add_argument('--seeds',default='8-47');ap.add_argument('--error',default='random')
    ap.add_argument('--attempts',type=int,default=3);ap.add_argument('--workers',type=int,default=6);ap.add_argument('--tag',required=True)
    ap.add_argument('--no-fallback',action='store_true');ap.add_argument('--servo-abort',action='store_true')
    ap.add_argument('--kw',default='{}');ap.add_argument('--error-sd',type=float,default=0.0)
    a=ap.parse_args();kw=json.loads(a.kw)
    pol=np.load(a.policy) if a.policy else None
    abort_mm=json.load(open(HERE.parent/'weights'/'servo_abort_threshold.json'))['threshold_mm'] if a.servo_abort else 0.0
    lo,_,hi=a.seeds.partition('-');seeds=list(range(int(lo),int(hi or lo)+1))
    import concurrent.futures,multiprocessing as mp
    fn=HERE.parent/'out'/'eval'/f'{a.tag}.jsonl'
    if fn.exists():fn.unlink()
    def emit(r):
        r.update(method='kpnet+policy+episode4',servo_abort_mm=abort_mm,policy=a.policy,fallback=not a.no_fallback,attempts_max=a.attempts,kw=kw,error_sd=a.error_sd)
        open(fn,'a').write(json.dumps(r,default=float)+'\n')
        print(r['seed'],'truth',r['truth_deg'],'hwmheld',r.get('hwm_hold_deg'),'clean',r.get('clean_ok'),'claim',r.get('ok'),round(r.get('claim_deg') or -1,1),
              [(x.get('approach'),x.get('err'),x.get('turn_log')) for x in r.get('attempts',[])],flush=True)
    # submit/wait with a stall guard: on 2026-11-06 one ProcessPoolExecutor.map lost a result (all workers idle, parent
    # waiting forever). Seeds whose result does not arrive within 20 min of the last completed one are re-run once in a
    # fresh pool (the episode is deterministic per seed).
    todo=list(seeds)
    for rnd in range(2):
        if not todo:break
        pool=concurrent.futures.ProcessPoolExecutor(min(a.workers,6),mp_context=mp.get_context('spawn'))
        fs={pool.submit(_work,(pol,s,a.error,a.attempts,not a.no_fallback,abort_mm,kw,a.error_sd)):s for s in todo};pend=set(fs)
        while pend:
            done,pend=concurrent.futures.wait(pend,timeout=1200,return_when=concurrent.futures.FIRST_COMPLETED)
            if not done:break
            for f in done:emit(f.result());todo.remove(fs[f])
        if pend:print('stalled seeds',sorted(fs[f] for f in pend),'-> fresh pool',flush=True)
        pool.shutdown(wait=False,cancel_futures=True)
        for p in list((getattr(pool,'_processes',None) or {}).values()):
            try:p.terminate()   # this pool's own workers only
            except Exception:pass
    for s in todo:emit(dict(seed=s,error=a.error,truth_deg=0.0,truth_ok=False,ok=False,selfcheck_agree=True,clean_ok=False,crash='stalled twice'))
    rs=[json.loads(l) for l in open(fn)];n=len(rs)
    print(f"{a.tag}: success(>=72) {sum(r['truth_ok'] for r in rs)}/{n}, clean {sum(bool(r.get('clean_ok')) for r in rs)}/{n}, "
          f"self-check agree {sum(r['selfcheck_agree'] for r in rs)}/{n}, false claims {sum(bool(r['ok']) and not r['truth_ok'] for r in rs)}")
if __name__=='__main__':main()
