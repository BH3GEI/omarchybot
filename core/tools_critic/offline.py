"""Offline comparison on held-out seeds, same candidates: learned critic vs the world model's imagination.

    $PY tools_critic/offline.py --data tools_critic/out/v2_heldout --load tools_critic/models/v2_logreg.json [--K 1,2,3]

Needs gen.py --imagine records (the wm path's screened set and widened set imagined separately).
Candidate level: AUC, Brier, 5-bin calibration of
  critic            the exported model (trained on the train seeds only)
  wm p              the world model's success probability as is
  wm p (calibrated) isotonic map p -> real rate, fitted out-of-fold (5 seed-grouped folds on these held-out seeds);
                    also a Platt fit on (p, progress)
Decision level (per seed, the real twin outcome of the candidate each policy executes):
  random, oracle, screen_first, wm_path (the router's wm path exactly: imagine the screened set, rank by p + 0.5 progress,
  widen with offset +-0.5 only when every screened p is 0 with execution-level errors), wm_all (imagine every
  candidate), critic K=0, critic top-K -> imagine -> pick (K in --K), with the selection gain (pick - random) and
  paired differences, all with seed-bootstrap 95 % intervals; imagined variants and wall seconds per decision."""
import sys,json,glob,argparse
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'harness'));sys.path.insert(0,str(Path(__file__).resolve().parent))
from train import load,auc,brier,calib
SKILL={'dropped','unreachable','empty_grasp','blocked','target_lost','cannot_look','rejected'}   # = router.episode
K_=lambda v:json.dumps(v,sort_keys=True)

def wm_path(r):
    """-> (index of the executed candidate, imagined variants, imagination wall s): router.episode, wm path, critic off"""
    C=r['cands'];idx={K_(c['variant']):i for i,c in enumerate(C)};ns=r['n_screen'];o=r['imagine_order'];t=r['imagine_wall_s']
    res=[idx[k] for k in o[0]];wm=lambda i:C[i]['wm']
    kinds={e for i in res for e in wm(i)['errs']}
    if wm(res[0])['p']==0 and kinds<=SKILL|{None} and len(o)>1:
        key=lambda i:-(wm(i)['p']+0.5*wm(i)['prog'])
        res=sorted(res+[idx[k] for k in o[1]],key=key)   # stable: screened first among ties (router merge)
        return res[0],len(C),t[0]+t[1]
    return res[0],ns,t[0]

def critic_order(r,p):
    return sorted(range(len(r['cands'])),key=lambda i:(-p[i],abs(r['cands'][i]['variant'].get('base_dx',0))))
def critic_k(r,p,k,score='pp'):
    """top k by the critic, imagined, best imagined wins (ties keep the critic order). score 'pp' = p + 0.5 progress,
    the wm path's own score (= router.episode with DORA_WM_CRITIC_K=k); 'p' = p only (twin-critic's original rule)"""
    o=critic_order(r,p);C=r['cands']
    if k<=0:return o[0],0,0.0
    top=o[:k];f=(lambda i:C[i]['wm']['p']) if score=='p' else (lambda i:C[i]['wm']['p']+0.5*C[i]['wm']['prog'])
    best=sorted(top,key=lambda i:(-f(i),top.index(i)))[0]
    t=sum(r['imagine_wall_s'])/len(C)*k   # per-variant imagination cost (rollouts are per variant x particle)
    return best,k,t

def boot(per_seed,fn,B=4000):
    """seed bootstrap: per_seed array (n x m), fn -> scalar; -> (mean, lo, hi)"""
    x=np.asarray(per_seed,float);n=len(x);rng=np.random.default_rng(0)
    bs=[fn(x[rng.integers(0,n,n)]) for _ in range(B)];return fn(x),np.quantile(bs,0.025),np.quantile(bs,0.975)

def iso_fit(p,y):
    """isotonic regression (pool adjacent violators) -> step function"""
    o=np.argsort(p,kind='mergesort');xs=p[o];ys=y[o].astype(float);w=np.ones(len(ys));v=list(ys);ww=list(w);xx=[[x] for x in xs]
    i=0
    while i<len(v)-1:
        if v[i]>v[i+1]:
            v[i]=(v[i]*ww[i]+v[i+1]*ww[i+1])/(ww[i]+ww[i+1]);ww[i]+=ww[i+1];xx[i]+=xx[i+1];del v[i+1],ww[i+1],xx[i+1];i=max(i-1,0)
        else:i+=1
    lo=np.array([min(a) for a in xx]);val=np.array(v)
    return lambda q:val[np.clip(np.searchsorted(lo,q,side='right')-1,0,len(val)-1)]
def platt_fit(X,y):
    from sklearn.linear_model import LogisticRegression
    m=LogisticRegression(C=1.0,max_iter=1000).fit(X,y);return lambda Z:m.predict_proba(Z)[:,1]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',required=True);ap.add_argument('--load',required=True);ap.add_argument('--task',default='valve_turn')
    ap.add_argument('--K',default='1,2,3,4');ap.add_argument('--feat-s',type=float,default=None,help='critic wall s per decision (default: recorded feat_wall_s)')
    a=ap.parse_args();import critic as Cr
    S=[r for r in load(a.data,a.task) if r.get('imagine_order')];cr=Cr.Critic(a.load)
    y=np.array([c['real']['ok'] for r in S for c in r['cands']],float);g=np.array([r['seed'] for r in S for c in r['cands']])
    pc=np.concatenate([cr.p([c['feat'] for c in r['cands']]) for r in S])
    wp=np.array([c['wm']['p'] for r in S for c in r['cands']],float);wg=np.array([c['wm']['prog'] for r in S for c in r['cands']],float)
    seeds=np.array(sorted({r['seed'] for r in S}));folds=np.array_split(np.random.default_rng(0).permutation(seeds),5)
    wiso=np.zeros(len(y));wpl=np.zeros(len(y))
    for f in folds:
        te=np.isin(g,f);wiso[te]=iso_fit(wp[~te],y[~te])(wp[te]);X=np.c_[wp,wg];wpl[te]=platt_fit(X[~te],y[~te])(X[te])
    print(f'held-out: {len(S)} seeds ({seeds[0]}-{seeds[-1]}), {len(y)} candidates, real success rate {y.mean():.3f}; critic {a.load} ({cr.d["kind"]}, {cr.d.get("n_seeds")} train seeds, train rate {cr.d.get("rate",0):.3f})')
    # seed-bootstrap CIs for the candidate-level metrics
    sl={s:np.flatnonzero(g==s) for s in seeds}
    def cimetric(fn,p):
        rng=np.random.default_rng(1);bs=[]
        for _ in range(2000):
            ii=np.concatenate([sl[s] for s in rng.choice(seeds,len(seeds))]);bs.append(fn(y[ii],p[ii]))
        bs=np.array(bs);bs=bs[np.isfinite(bs)];return f'{fn(y,p):.3f} [{np.quantile(bs,0.025):.3f}, {np.quantile(bs,0.975):.3f}]'
    print('candidate level (seed-bootstrap 95% CI):')
    for name,p in [('critic',pc),('wm p',wp),('wm p+0.5prog',np.clip(wp+0.5*wg,0,None)),('wm p iso-cal (oof)',wiso),('wm Platt(p,prog) (oof)',wpl)]:
        print(f'  {name:24s} AUC {cimetric(auc,p)}  Brier {cimetric(brier,np.clip(p,0,1)) if "prog" not in name or "Platt" in name else "  n/a":>22s}  calib {calib(y,np.clip(p,0,1))}')
    print(f'  constant (train rate)    Brier {brier(y,np.full(len(y),cr.d.get("rate",y.mean()))):.3f}')
    hi=wp>=0.99;print(f'  wm p=1 candidates: {int(hi.sum())}, real success {y[hi].mean() if hi.any() else float("nan"):.2f}; wm p=0: {int((wp==0).sum())}, real {y[wp==0].mean():.2f}')
    within=[auc(y[sl[s]],pc[sl[s]]) for s in seeds];withw=[auc(y[sl[s]],wp[sl[s]]+0.5*wg[sl[s]]) for s in seeds]
    print(f'  within-seed AUC (seeds with both outcomes, n={int(np.isfinite(within).sum())}): critic {np.nanmean(within):.3f}  wm score {np.nanmean(withw):.3f}')
    # decisions
    off={};o=0
    for r in S:off[r['seed']]=np.arange(o,o+len(r['cands']));o+=len(r['cands'])
    Ks=[int(k) for k in a.K.split(',') if k]
    pol={};cost={}
    for r in S:
        yy=y[off[r['seed']]];p=pc[off[r['seed']]];fs=a.feat_s if a.feat_s is not None else r['feat_wall_s']
        def put(n,i,ni,t):pol.setdefault(n,[]).append(yy[i]);cost.setdefault(n,[]).append((ni,t))
        pol.setdefault('random',[]).append(yy.mean());cost.setdefault('random',[]).append((0,0.0))
        pol.setdefault('oracle',[]).append(yy.max());cost.setdefault('oracle',[]).append((len(yy),0.0))
        put('screen_first',0,0,0.0)
        i,ni,t=wm_path(r);put('wm_path',i,ni,t)
        C=r['cands'];sc=[C[j]['wm']['p']+0.5*C[j]['wm']['prog'] for j in range(len(C))];m=max(sc)
        put('wm_all',[j for j in range(len(C)) if sc[j]==m][0],len(C),sum(r['imagine_wall_s']))
        i,ni,t=critic_k(r,p,0);put('critic K=0',i,ni,t+fs)
        for k in Ks:
            i,ni,t=critic_k(r,p,k,'pp');put(f'critic K={k}',i,ni,t+fs)
            i,ni,t=critic_k(r,p,k,'p');put(f'critic K={k} p-only',i,ni,t+fs)
    R=np.array(pol['random'])
    print(f'decision (real success of the executed candidate; seed bootstrap 95% CI; n={len(S)} seeds):')
    print(f'  {"policy":18s} {"success":>22s} {"gain vs random":>24s} {"vs wm_path (paired)":>26s}  imagined/dec  wall s/dec')
    W=np.array(pol['wm_path'])
    for n,v in pol.items():
        v=np.array(v);m,lo,hi_=boot(v,np.mean);gm,glo,ghi=boot(v-R,np.mean);dm,dlo,dhi=boot(v-W,np.mean)
        ni=np.mean([c[0] for c in cost[n]]);t=np.mean([c[1] for c in cost[n]])
        print(f'  {n:18s} {m:.3f} [{lo:.3f},{hi_:.3f}]   {gm:+.3f} [{glo:+.3f},{ghi:+.3f}]   {dm:+.3f} [{dlo:+.3f},{dhi:+.3f}]   {ni:5.1f}  {t:7.1f}')
    for n in [k for k in pol if k.startswith('critic')]:
        v=np.array(pol[n]);b=int(((v>W)&(v-W>0.5)).sum());c=int(((W>v)&(W-v>0.5)).sum())
        from scipy.stats import binomtest
        print(f'  {n:18s} vs wm_path discordant seeds: better {b}, worse {c}, exact McNemar p={binomtest(b,b+c).pvalue if b+c else 1.0:.3f}')
    json.dump({'seeds':[int(s) for s in seeds],**{k:[float(x) for x in v] for k,v in pol.items()}},open(Path(a.data)/'offline_policies.json','w'))

if __name__=='__main__':main()
