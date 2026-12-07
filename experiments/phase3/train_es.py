"""Train the keypoint net from the twin's episode outcome only: OpenAI-style evolution strategies over its weights.

reward(episode) = turned fraction  min(valve_deg, 90)/90        (continuous, from the twin's valve angle)
                + 1   if valve_deg >= 72 (80 % of the 90 deg target)  (the binary outcome)
                + w_check * [robot's self-check == binary outcome]     (still only the outcome; default 0.5)
No keypoint labels, no distances to the true lever, nothing else from the simulator.

Antithetic pairs share a training seed (kinematic error + look jitter): common random numbers. Centered-rank fitness,
Adam on the mean. Every --val-every generations the mean weights are evaluated on fixed validation seeds.

  sim/.venv/bin/python phase3/train_es.py --tag es1 --gens 60 --pairs 8 --workers 8"""
import sys,os,json,time,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import numpy as np

COLLIDE={'Stall','blocked','rejected'}
def reward(rec,w_check=0.5,collide_zero=True):
    """outcome reward. collide_zero (from cem2 on): an episode in which the robot's own controller reported a collision
    (stall / blocked / rejected) earns no turn reward: the lever must be turned by the grasp, not knocked by the arm.
    That flag is the robot's own signal, not ground truth."""
    d=float(rec['truth_deg']);hit=any((x.get('err') or '').split(' ')[0] in COLLIDE for x in rec.get('attempts') or [])
    turn=min(max(d,0),90)/90+(1.0 if d>=72 else 0.0)
    if collide_zero=='held':
        if not rec.get('held',False):turn=0.0   # cem4+: the lever counts only if the robot's gripper held a part
    elif collide_zero and hit:turn=0.0
    return turn+w_check*float(rec['selfcheck_agree'])

def _work(args):
    theta,seed,error,attempts,hid=args
    import warnings;warnings.filterwarnings('ignore')
    import kp as K,episode as E
    try:rec=E.run_episode(K.KeypointNet(theta,hid=hid),seed,error,jitter=True,attempts=attempts,diag=True)
    except Exception as e:rec=dict(seed=seed,truth_deg=0.0,truth_ok=False,ok=False,selfcheck_agree=True,crash=repr(e)[:200],sim_s=0,wall_s=0)
    return rec

class Adam:
    def __init__(s,n,lr):s.m=np.zeros(n);s.v=np.zeros(n);s.t=0;s.lr=lr
    def step(s,g):
        s.t+=1;s.m=0.9*s.m+0.1*g;s.v=0.999*s.v+0.001*g*g
        return s.lr*(s.m/(1-0.9**s.t))/(np.sqrt(s.v/(1-0.999**s.t))+1e-8)

def ranks(x):
    r=np.empty(len(x));r[np.argsort(x)]=np.arange(len(x));return r/(len(x)-1)-0.5

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--tag',default='es');ap.add_argument('--gens',type=int,default=60)
    ap.add_argument('--pairs',type=int,default=8);ap.add_argument('--workers',type=int,default=8);ap.add_argument('--sigma',type=float,default=0.3)
    ap.add_argument('--lr',type=float,default=0.05);ap.add_argument('--init-scale',type=float,default=0.5);ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--error',default='random');ap.add_argument('--attempts',type=int,default=1);ap.add_argument('--w-check',type=float,default=0.5)
    ap.add_argument('--val-every',type=int,default=5);ap.add_argument('--val-seeds',default='2000-2007');ap.add_argument('--hid',type=int,default=8)
    ap.add_argument('--resume',default='');ap.add_argument('--probe',type=int,default=0,help='only evaluate N random initial nets')
    a=ap.parse_args()
    import kp as K
    import concurrent.futures,multiprocessing as mp
    pool=concurrent.futures.ProcessPoolExecutor(a.workers,mp_context=mp.get_context('spawn'))
    rng=np.random.default_rng(a.seed);out=HERE/'out'/'train'/a.tag;out.mkdir(parents=True,exist_ok=True)
    if a.probe:
        thetas=[K.init_theta(rng,a.init_scale,a.hid) for _ in range(a.probe)]
        recs=list(pool.map(_work,[(t,1000+i,a.error,1,a.hid) for i,t in enumerate(thetas)]))
        for r in recs:print(r['seed'],r['truth_deg'],r.get('claim_deg'),[x.get('err') for x in r.get('attempts',[])],(r.get('diag_first') or {}).get('px_err'),r.get('wall_s'))
        return
    theta=np.load(a.resume) if a.resume else K.init_theta(rng,a.init_scale,a.hid);opt=Adam(len(theta),a.lr);g0=0
    log=open(out/'log.jsonl','a');vlo,vhi=map(int,a.val_seeds.split('-'));vseeds=list(range(vlo,vhi+1))
    json.dump(vars(a),open(out/'args.json','w'))
    def validate(gen):
        recs=list(pool.map(_work,[(theta,s,a.error,1,a.hid) for s in vseeds]))
        R=[reward(r,a.w_check) for r in recs]
        row=dict(kind='val',gen=gen,reward=float(np.mean(R)),success=float(np.mean([r['truth_deg']>=72 for r in recs])),
                 deg=float(np.mean([r['truth_deg'] for r in recs])),check=float(np.mean([r['selfcheck_agree'] for r in recs])),
                 px=[(r.get('diag_first') or {}).get('px_err') for r in recs])
        log.write(json.dumps(row)+'\n');log.flush();print('VAL',json.dumps(row),flush=True)
        np.save(out/f'theta_g{gen:03d}.npy',theta)
    episodes=0
    for gen in range(g0,a.gens):
        if gen%a.val_every==0:validate(gen)
        t=time.time();eps=rng.normal(0,1,(a.pairs,len(theta)))
        seeds=[10000+a.seed*100000+gen*a.pairs+i for i in range(a.pairs)]
        jobs=[(theta+a.sigma*e,s,a.error,a.attempts,a.hid) for e,s in zip(eps,seeds)]+[(theta-a.sigma*e,s,a.error,a.attempts,a.hid) for e,s in zip(eps,seeds)]
        recs=list(pool.map(_work,jobs));episodes+=len(recs)
        R=np.array([reward(r,a.w_check) for r in recs]);rk=ranks(R);n=a.pairs
        g=((rk[:n]-rk[n:])[:,None]*eps).sum(0)/(2*n*a.sigma)
        theta=theta+opt.step(g)
        row=dict(kind='train',gen=gen,episodes=episodes,reward=float(R.mean()),reward_max=float(R.max()),
                 success=float(np.mean([r['truth_deg']>=72 for r in recs])),deg=float(np.mean([r['truth_deg'] for r in recs])),
                 check=float(np.mean([r['selfcheck_agree'] for r in recs])),wall=round(time.time()-t,1),
                 errs=[(r.get('attempts') or [{}])[0].get('err') for r in recs])
        log.write(json.dumps(row)+'\n');log.flush();print('GEN',json.dumps(row),flush=True)
        np.save(out/'theta_last.npy',theta)
    validate(a.gens);pool.shutdown()

if __name__=='__main__':main()
