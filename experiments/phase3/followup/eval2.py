"""Eval for the follow-up (episode2: instrumented, optional approach policy + fallback). Writes phase3/out/eval/<tag>.jsonl.

  # old net, old global approach, instrumented re-run (no fallback) -> clean-turn metric for the old policy
  sim/.venv/bin/python phase3/followup/eval2.py --seeds 8-47 --error random --tag fu_old_random --no-fallback
  # per-scene approach policy + fallback
  sim/.venv/bin/python phase3/followup/eval2.py --policy phase3/weights/approach_policy_ap1.npy --seeds 8-47 --error random --tag fu_ap1_random"""
import sys,json,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path[:0]=[str(HERE),str(HERE.parent)]
import numpy as np
KP=str(HERE.parent/'weights'/'kpnet_proposal.npy')

def _work(args):
    pol,seed,error,attempts,fallback,abort_mm=args
    import warnings;warnings.filterwarnings('ignore')
    sys.path[:0]=[str(HERE),str(HERE.parent)]
    import kp as K,episode2 as E2,approach as A
    net=K.ProposalKeypointNet(np.load(KP))
    try:return E2.run_episode(net,seed,error,attempts=attempts,policy=None if pol is None else A.ApproachPolicy(pol),fallback=fallback,servo_abort_mm=abort_mm)
    except Exception as e:return dict(seed=seed,error=error,truth_deg=0.0,truth_ok=False,ok=False,selfcheck_agree=True,held_deg=0.0,clean_ok=False,crash=repr(e)[:200])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--policy',default='');ap.add_argument('--seeds',default='8-47');ap.add_argument('--error',default='random')
    ap.add_argument('--attempts',type=int,default=3);ap.add_argument('--workers',type=int,default=6);ap.add_argument('--tag',required=True)
    ap.add_argument('--no-fallback',action='store_true');ap.add_argument('--servo-abort',action='store_true',help='servo pre-check, threshold from weights/servo_abort_threshold.json')
    a=ap.parse_args()
    pol=np.load(a.policy) if a.policy else None
    abort_mm=json.load(open(HERE.parent/'weights'/'servo_abort_threshold.json'))['threshold_mm'] if a.servo_abort else 0.0
    assert not (a.servo_abort and pol is None),'the servo pre-check needs a policy to pick the next approach'
    lo,_,hi=a.seeds.partition('-');seeds=list(range(int(lo),int(hi or lo)+1))
    import concurrent.futures,multiprocessing as mp
    out=HERE.parent/'out'/'eval';fn=out/f'{a.tag}.jsonl'
    if fn.exists():fn.unlink()
    with concurrent.futures.ProcessPoolExecutor(a.workers,mp_context=mp.get_context('spawn')) as pool:
        for r in pool.map(_work,[(pol,s,a.error,a.attempts,not a.no_fallback,abort_mm) for s in seeds]):
            r.update(method='kpnet+policy' if a.policy else 'kpnet(old approach)',servo_abort_mm=abort_mm,policy=a.policy,fallback=not a.no_fallback,attempts_max=a.attempts)
            open(fn,'a').write(json.dumps(r,default=float)+'\n')
            print(r['seed'],'truth',r['truth_deg'],'held',r.get('held_deg'),'clean',r.get('clean_ok'),'claim',r.get('ok'),
                  [(x.get('aborted'),x.get('approach'),x.get('err')) for x in r.get('attempts',[])],flush=True)
    rs=[json.loads(l) for l in open(fn)];n=len(rs)
    print(f"{a.tag}: success(>=72) {sum(r['truth_ok'] for r in rs)}/{n}, clean {sum(bool(r.get('clean_ok')) for r in rs)}/{n}, "
          f"self-check agree {sum(r['selfcheck_agree'] for r in rs)}/{n}, false claims {sum(bool(r['ok']) and not r['truth_ok'] for r in rs)}")
if __name__=='__main__':main()
