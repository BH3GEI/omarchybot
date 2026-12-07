"""Evaluate the hybrid keypoint pipeline on held-out seeds. Ground truth is read only for scoring and diagnostics.

  sim/.venv/bin/python phase3/eval.py --theta phase3/weights/kpnet.npy --seeds 8-47 --error random --attempts 3 --tag ours_random
  sim/.venv/bin/python phase3/eval.py --oracle ...     # diagnostic ceiling: true keypoint pixels + the same frozen geometry
  sim/.venv/bin/python phase3/eval.py --init 0 ...     # control: an untrained (random) proposal net
Writes phase3/out/eval/<tag>.jsonl."""
import sys,json,time,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import numpy as np

def _work(args):
    theta,seed,error,attempts,oracle,hid,kind,approach=args
    import warnings;warnings.filterwarnings('ignore')
    import kp as K,episode as E
    net=None if oracle else {'mlp':lambda t:K.KeypointNet(t,hid=hid),'linear':K.LinearKeypointNet,'proposal':K.ProposalKeypointNet}[kind](theta)
    if approach and net is not None:net.approach=approach
    if approach:E.APPROACH=approach
    try:return E.run_episode(net,seed,error,jitter=True,attempts=attempts,diag=True,oracle=oracle)
    except Exception as e:return dict(seed=seed,error=error,truth_deg=0.0,truth_ok=False,ok=False,selfcheck_agree=True,crash=repr(e)[:200])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--theta',default='');ap.add_argument('--init',type=int,default=-1)
    ap.add_argument('--oracle',action='store_true');ap.add_argument('--seeds',default='8-47');ap.add_argument('--error',default='random')
    ap.add_argument('--attempts',type=int,default=3);ap.add_argument('--workers',type=int,default=8);ap.add_argument('--tag',default='eval')
    ap.add_argument('--hid',type=int,default=8);ap.add_argument('--net',choices=['mlp','linear','proposal'],default='proposal');ap.add_argument('--approach',default='',help='DIAGNOSTIC override of the grasp approach')
    a=ap.parse_args()
    import kp as K
    theta=np.load(a.theta) if a.theta else (np.random.default_rng(a.init).normal(0,1,K.ProposalKeypointNet.n) if a.init>=0 else None)
    lo,_,hi=a.seeds.partition('-');seeds=list(range(int(lo),int(hi or lo)+1))
    import concurrent.futures,multiprocessing as mp
    out=HERE/'out'/'eval';out.mkdir(parents=True,exist_ok=True);fn=out/f'{a.tag}.jsonl'
    if fn.exists():fn.unlink()
    with concurrent.futures.ProcessPoolExecutor(a.workers,mp_context=mp.get_context('spawn')) as pool:
        for r in pool.map(_work,[(theta,s,a.error,a.attempts,a.oracle,a.hid,a.net,a.approach) for s in seeds]):
            r.update(net=a.net,method='oracle' if a.oracle else ('kpnet' if a.theta else f'init{a.init}'),theta=a.theta,attempts_max=a.attempts)
            open(fn,'a').write(json.dumps(r,default=float)+'\n')
            print(r['seed'],'truth',r['truth_deg'],'claim',r.get('ok'),r.get('claim_deg') and round(r['claim_deg'],1),
                  [x.get('err') for x in r.get('attempts',[])],(r.get('diag_first') or {}).get('px_err'),flush=True)
    rs=[json.loads(l) for l in open(fn)];n=len(rs)
    print(f"{a.tag}: success(>=72) {sum(r['truth_ok'] for r in rs)}/{n}, self-check agree {sum(r['selfcheck_agree'] for r in rs)}/{n}, "
          f"false claims {sum(bool(r['ok']) and not r['truth_ok'] for r in rs)}")

if __name__=='__main__':main()
