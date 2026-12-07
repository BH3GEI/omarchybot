"""Two world models on the SAME twin outcomes (calibrate.py --real-from): side-by-side metrics with seed-bootstrap CIs.
    python harness/calib_compare.py OLD.jsonl NEW.jsonl [--thr taskdef.ROTATE_MIN_DEG]
score = p + 0.5 * mean progress (the ranking the harness uses, WorldModel.imagine)."""
import sys,json,argparse,gzip
import numpy as np
import taskdef
from calib_report import auc

def load(f):return {(r['seed'],json.dumps(r['variant'],sort_keys=True)):r for r in map(json.loads,(gzip.open(f,'rt') if f.endswith('.gz') else open(f)))}
def prog(r):return float(np.mean([x or 0 for x in r.get('wm_prog') or [0]]))
def metrics(R,thr):
    p=np.array([r['p'] for r in R]);y=np.array([r['real_deg']>=thr for r in R]);s=p+0.5*np.array([prog(r) for r in R])
    wd=np.array([np.mean([d or 0 for d in r['wm_deg']]) for r in R]);rd=np.array([r['real_deg'] for r in R])
    pick=[];rand=[];pdeg=[];wauc=[]
    for sd in sorted({r['seed'] for r in R}):
        rs=[r for r in R if r['seed']==sd];ys=np.array([r['real_deg']>=thr for r in rs])
        if 0<ys.sum()<len(ys):wauc.append(auc(np.array([r['p']+0.5*prog(r) for r in rs]),ys))
        sc=lambda r:(-(r['p']+0.5*prog(r)),abs(r['variant'].get('base_dx',0)))
        b=min(sc(r) for r in rs);top=[r for r in rs if abs(sc(r)[0]-b[0])<=1e-9 and sc(r)[1]==b[1]]   # ties: random pick among them
        pick.append(np.mean([r['real_deg']>=thr for r in top]));rand.append(np.mean([r['real_deg']>=thr for r in rs]))
        pdeg.append(np.mean([r['real_deg'] for r in top])-np.mean([r['real_deg'] for r in rs]))
    c=lambda a,b:float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else float('nan')
    return dict(n=len(R),real=y.mean(),mean_p=p.mean(),corr_p=c(p,y),auc_p=auc(p,y),auc_s=auc(s,y),brier=float(np.mean((p-y)**2)),
                brier0=float(np.mean((y.mean()-y)**2)),corr_deg=c(wd,rd),pick=float(np.mean(pick)),rand=float(np.mean(rand)),wauc=float(np.mean(wauc)) if wauc else float('nan'),pick_ddeg=float(np.mean(pdeg)))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('old');ap.add_argument('new');ap.add_argument('--thr',type=float,default=taskdef.ROTATE_MIN_DEG);ap.add_argument('--boot',type=int,default=1000)
    a=ap.parse_args();O,N=load(a.old),load(a.new);keys=sorted(set(O)&set(N))
    bad=[k for k in keys if abs(O[k]['real_deg']-N[k]['real_deg'])>1e-6]
    print(f'common rows {len(keys)} (old {len(O)}, new {len(N)}); twin outcomes differ on {len(bad)} rows (must be 0)')
    mo,mn=metrics([O[k] for k in keys],a.thr),metrics([N[k] for k in keys],a.thr)
    for f in ('real','mean_p','corr_p','auc_p','auc_s','brier','brier0','corr_deg','pick','rand','wauc','pick_ddeg'):print(f'  {f:9s} old {mo[f]:6.3f}   new {mn[f]:6.3f}')
    seeds=sorted({k[0] for k in keys});rng=np.random.default_rng(0);d_auc=[];d_gain=[];d_brier=[];g_o=[];g_n=[];d_w=[]
    for _ in range(a.boot):
        S=rng.choice(seeds,len(seeds));ks=[k for s in S for k in keys if k[0]==s]
        o,n=metrics([O[k] for k in ks],a.thr),metrics([N[k] for k in ks],a.thr)
        if not np.isnan(n['auc_s']) and not np.isnan(o['auc_s']):d_auc.append(n['auc_s']-o['auc_s'])
        d_gain.append((n['pick']-n['rand'])-(o['pick']-o['rand']));d_brier.append(n['brier']-o['brier'])
        g_o.append(o['pick']-o['rand']);g_n.append(n['pick']-n['rand'])
        if not np.isnan(n['wauc']) and not np.isnan(o['wauc']):d_w.append(n['wauc']-o['wauc'])
    q=lambda x:np.percentile(x,[2.5,97.5]).round(3).tolist()
    print(f'seed bootstrap 95% CI: AUC(score) new-old {np.mean(d_auc):+.3f} {q(d_auc)}; selection gain (pick-random) new-old {np.mean(d_gain):+.3f} {q(d_gain)}; Brier new-old {np.mean(d_brier):+.3f} {q(d_brier)}')
    print(f'  selection gain (pick-random): old {np.mean(g_o):+.3f} {q(g_o)}  new {np.mean(g_n):+.3f} {q(g_n)};  within-seed AUC new-old {np.mean(d_w):+.3f} {q(d_w)}')
if __name__=='__main__':main()
