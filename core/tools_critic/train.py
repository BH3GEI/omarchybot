"""Train and evaluate the success critic on tools_critic/gen.py output.

    $PY tools_critic/train.py cv   --data tools_critic/out/gen [--task valve_turn]        seed-grouped 5-fold CV, all models
    $PY tools_critic/train.py fit  --data tools_critic/out/gen --model gbt --save tools_critic/models/valve_gbt.json
    $PY tools_critic/train.py test --data tools_critic/out/heldout --load tools_critic/models/valve_gbt.json

Metrics: AUC, Brier (and the constant-rate Brier), 5-bin calibration, and the DECISION metric: per seed, the real
success of the candidate each scorer ranks first, against random (mean over the seed's candidates), the screen order
(first IK-screened variant), physics imagination (its first), and the oracle (any candidate succeeds)."""
import sys,json,glob,time,argparse
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'harness'))

def load(d,task):
    S=[]
    for f in sorted(glob.glob(f'{d}/{task}_*.json')):
        r=json.load(open(f))
        c=[x for x in r['cands'] if x.get('real') and x['real'].get('err')!='no_target']
        if c:
            for i,x in enumerate(r['cands']):x['feat']=dict(x['feat'],s_rank=float(i),s_wide=float(abs(x['variant'].get('offset',0.0))>0))   # = critic.with_order
            r['cands']=c;S.append(r)
    return S

DROP=[]   # --drop: feature names or prefixes left out (ablation)
def table(S,feats=None):
    keep=feats
    feats=feats or sorted(k for k in {k for r in S for c in r['cands'] for k in c['feat']} if not any(k==d or (d.endswith('*') and k.startswith(d[:-1])) for d in DROP))
    X=np.array([[c['feat'].get(k,0.0) for k in feats] for r in S for c in r['cands']],float)
    if keep is None:   # constant columns carry nothing (and would pin the exported model to dead features)
        live=X.std(0)>0;feats=[k for k,l in zip(feats,live) if l];X=X[:,live]
    y=np.array([c['real']['ok'] for r in S for c in r['cands']],float)
    g=np.array([r['seed'] for r in S for c in r['cands']])
    return X,y,g,feats

def auc(y,p):
    y=np.asarray(y,bool);p=np.asarray(p,float)
    if y.all() or (~y).all():return float('nan')
    o=np.argsort(p,kind='mergesort');r=np.empty(len(p));ps=p[o];i=0
    while i<len(p):   # average ranks for ties
        j=i
        while j+1<len(p) and ps[j+1]==ps[i]:j+=1
        r[o[i:j+1]]=(i+j)/2+1;i=j+1
    n1=y.sum();n0=len(y)-n1;return float((r[y].sum()-n1*(n1+1)/2)/(n1*n0))
def brier(y,p):return float(np.mean((np.asarray(p)-np.asarray(y))**2))
def calib(y,p,bins=5):
    q=np.quantile(p,np.linspace(0,1,bins+1));out=[]
    for i in range(bins):
        m=(p>=q[i])&((p<=q[i+1]) if i==bins-1 else (p<q[i+1]))
        if m.any():out.append((round(float(p[m].mean()),2),round(float(y[m].mean()),2),int(m.sum())))
    return out

# --------------------------------------------------------------------------------------------- models (sklearn)
def make(kind):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.neural_network import MLPClassifier
    if kind=='logreg':return make_pipeline(StandardScaler(),LogisticRegression(C=0.3,max_iter=2000))
    if kind=='gbt':return make_pipeline(StandardScaler(),GradientBoostingClassifier(n_estimators=150,max_depth=2,learning_rate=0.05,subsample=0.8,min_samples_leaf=8,random_state=0))
    if kind=='mlp':return make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(16,),alpha=0.03,max_iter=3000,random_state=0))
    if kind=='mlp5':return Ens([make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(16,),alpha=0.03,max_iter=3000,random_state=i)) for i in range(5)])
    raise ValueError(kind)
class Ens:
    """mean probability of several fitted pipelines (MLPs with different initialisations)"""
    def __init__(s,ms):s.ms=ms
    def fit(s,X,y):
        for m in s.ms:m.fit(X,y)
        return s
    def predict_proba(s,X):return np.mean([m.predict_proba(X) for m in s.ms],0)
KINDS=['logreg','gbt','mlp','mlp5']

def export(model,kind,feats):
    if isinstance(model,Ens):
        subs=[export(m,'mlp',feats) for m in model.ms];return {'kind':'ens','feats':feats,'mu':subs[0]['mu'],'sd':subs[0]['sd'],'subs':subs}
    sc,m=model[0],model[-1];d={'kind':kind,'feats':feats,'mu':sc.mean_.tolist(),'sd':np.where(sc.scale_>0,sc.scale_,1).tolist()}
    if kind=='logreg':d.update(w=m.coef_[0].tolist(),b=float(m.intercept_[0]))
    elif kind=='mlp':d.update(W=[w.tolist() for w in m.coefs_],B=[b.tolist() for b in m.intercepts_])
    elif kind=='gbt':
        p0=float(m.init_.class_prior_[1]) if hasattr(m.init_,'class_prior_') else float(np.clip(m.init_.predict_proba(np.zeros((1,len(feats))))[0,1],1e-6,1-1e-6))
        d.update(init=float(np.log(p0/(1-p0))),lr=float(m.learning_rate),trees=[{'f':t.tree_.feature.tolist(),'thr':t.tree_.threshold.tolist(),'l':t.tree_.children_left.tolist(),
                 'r':t.tree_.children_right.tolist(),'v':t.tree_.value[:,0,0].tolist()} for t in m.estimators_[:,0]])
    return d

# --------------------------------------------------------------------------------------------- decision metric
def decide(S,score):
    """score: function(seed record) -> array of scores per candidate (higher = pick). Returns per-seed real outcome of the pick."""
    out=[]
    for r in S:
        s=np.asarray(score(r),float);y=np.array([c['real']['ok'] for c in r['cands']],float)
        best=np.flatnonzero(s==s.max())
        out.append(float(y[best].mean()))   # ties: expected outcome of a random pick among the tied
    return np.array(out)
def wm_order(r):
    o=r.get('imagine_order') or [];keys=[json.dumps(c['variant'],sort_keys=True) for c in r['cands']]
    return np.array([-(o.index(k)) if k in o else -99 for k in keys],float)
def report_decisions(S,pick):
    """pick: {name: score fn}"""
    rows={}
    rows['random']=np.array([np.mean([c['real']['ok'] for c in r['cands']]) for r in S])
    rows['oracle']=np.array([float(any(c['real']['ok'] for c in r['cands'])) for r in S])
    rows['screen_first']=decide(S,lambda r:-np.arange(len(r['cands'])))
    if all(r.get('imagine_order') for r in S):rows['imagine']=decide(S,wm_order)
    for k,f in pick.items():rows[k]=decide(S,f)
    n=len(S)
    for k,v in rows.items():
        se=np.sqrt(max(v.mean()*(1-v.mean()),1e-9)/n)
        print(f'  pick {k:14s} {v.mean():.3f}  (+-{1.96*se:.2f}, n={n})')
    return rows

def cv(a):
    S=load(a.data,a.task);X,y,g,feats=table(S);seeds=np.array(sorted({r['seed'] for r in S}))
    print(f'{len(S)} seeds, {len(y)} candidates, success rate {y.mean():.3f}; features {len(feats)}')
    rng=np.random.default_rng(0);perm=rng.permutation(seeds);folds=np.array_split(perm,5)
    P={k:np.zeros(len(y)) for k in KINDS};P['const']=np.zeros(len(y));T={}
    for k in KINDS:
        t=time.time()
        for f in folds:
            te=np.isin(g,f);m=make(k).fit(X[~te],y[~te]);P[k][te]=m.predict_proba(X[te])[:,1]
        T[k]=time.time()-t
    for f in folds:te=np.isin(g,f);P['const'][te]=y[~te].mean()
    P['ik_frac']=X[:,feats.index('ik_frac')]
    wm=np.array([(c.get('wm') or {}).get('p',np.nan) for r in S for c in r['cands']],float)
    wmp=np.array([(c.get('wm') or {}).get('p',np.nan)+0.5*(c.get('wm') or {}).get('prog',np.nan) for r in S for c in r['cands']],float)
    if np.isfinite(wm).all():P['imagine_p']=wm;P['imagine_score']=wmp
    print('candidate level (pooled out-of-fold):')
    for k,p in P.items():
        print(f'  {k:14s} AUC {auc(y,p):.3f}  Brier {brier(y,np.clip(p,0,1)) if k not in("ik_frac","imagine_score") else float("nan"):.3f}'+(f'  train {T[k]:.1f}s' if k in T else ''))
    for k in KINDS:print(f'  calib {k}: (pred, real, n) {calib(y,P[k])}')
    # decision: out-of-fold scores per seed
    idx={};i=0
    for r in S:idx[r['seed']]=np.arange(i,i+len(r['cands']));i+=len(r['cands'])
    print('decision (real success of the pick, per seed):')
    rows=report_decisions(S,{k:(lambda r,k=k:P[k][idx[r['seed']]]) for k in KINDS+['ik_frac']})
    # top-K recall: does the critic's top K (out of fold) contain a candidate that really succeeds? (the ceiling of
    # "critic top K -> imagination picks", reached only if imagination were perfect)
    print('top-K recall, P(a real success among the top K) per seed (oracle = any candidate):')
    orc=np.mean([any(c['real']['ok'] for c in r['cands']) for r in S])
    for k in KINDS+['screen']:
        rr=[]
        for K in range(1,7):
            hit=[]
            for r in S:
                yy=np.array([c['real']['ok'] for c in r['cands']],bool)
                o=np.arange(len(yy)) if k=='screen' else sorted(range(len(yy)),key=lambda i:(-P[k][idx[r['seed']]][i],abs(r['cands'][i]['variant'].get('base_dx',0))))
                hit.append(yy[list(o[:K])].any())
            rr.append(np.mean(hit))
        print(f'  {k:8s} '+' '.join(f'K={K} {v:.3f}' for K,v in zip(range(1,7),rr))+f'   (oracle {orc:.3f})')
    for k in KINDS:
        for b in ('screen_first','random'):
            d=rows[k]-rows[b];print(f'  {k} - {b}: {d.mean():+.3f} (+-{1.96*d.std(ddof=1)/np.sqrt(len(d)):.2f}, paired)')
    Si=[r for r in S if r.get('imagine_order')]
    if Si and len(Si)<len(S):
        ii=np.concatenate([idx[r['seed']] for r in Si]);wi=np.array([(c.get('wm') or {}).get('p',np.nan) for r in Si for c in r['cands']],float)
        print(f'subset with physics imagination ({len(Si)} seeds, {len(ii)} candidates): imagine p AUC {auc(y[ii],wi):.3f} Brier {brier(y[ii],wi):.3f}; '
              +', '.join(f'{k} AUC {auc(y[ii],P[k][ii]):.3f}' for k in KINDS))
        ri=report_decisions(Si,{k:(lambda r,k=k:P[k][idx[r['seed']]]) for k in KINDS})
        for k in KINDS:d=ri[k]-ri['imagine'];print(f'  {k} - imagine: {d.mean():+.3f} (+-{1.96*d.std(ddof=1)/np.sqrt(len(d)):.2f}, paired)')
        print(f'  imagination wall per decision: {np.mean([r["imagine_wall_s"] for r in Si]):.1f} s (1 process, 3 particles); critic features {np.mean([r["feat_wall_s"] for r in S]):.2f} s')
    # importance from logreg on all data
    m=make('logreg').fit(X,y);w=m[-1].coef_[0];o=np.argsort(-np.abs(w))[:12]
    print('logreg weights (standardised):',', '.join(f'{feats[j]} {w[j]:+.2f}' for j in o))
    if a.save_oof:json.dump({'seeds':[int(s) for s in g],'y':y.tolist(),**{k:np.asarray(v).tolist() for k,v in P.items()}},open(a.save_oof,'w'))

def fit(a):
    S=load(a.data,a.task);X,y,g,feats=table(S);m=make(a.model).fit(X,y);d=export(m,a.model,feats)
    if a.platt:   # logistic recalibration of the logit, fitted on 5-fold out-of-fold predictions (train seeds only)
        from sklearn.linear_model import LogisticRegression
        seeds=np.array(sorted(set(g)));folds=np.array_split(np.random.default_rng(0).permutation(seeds),5);oof=np.zeros(len(y))
        for f in folds:te=np.isin(g,f);oof[te]=make(a.model).fit(X[~te],y[~te]).predict_proba(X[te])[:,1]
        z=np.log(np.clip(oof,1e-6,1-1e-6)/np.clip(1-oof,1e-6,1));lr=LogisticRegression(C=100).fit(z[:,None],y)
        d['platt']=[float(lr.coef_[0,0]),float(lr.intercept_[0])];print('platt',d['platt'],'oof Brier',brier(y,oof),'->',brier(y,lr.predict_proba(z[:,None])[:,1]))
    d.update(task=a.task,n_seeds=len(S),n=len(y),rate=float(y.mean()),trained=time.strftime('%Y-%m-%d %H:%M'))
    import critic as C
    Path(a.save).parent.mkdir(parents=True,exist_ok=True);json.dump(d,open(a.save,'w'))
    cr=C.Critic(a.save);rows=[c['feat'] for r in S for c in r['cands']];pn=cr.p(rows);ps=m.predict_proba(X)[:,1]
    if 'platt' in d:A,B=d['platt'];z=np.log(np.clip(ps,1e-9,1)/np.clip(1-ps,1e-9,1));ps=1/(1+np.exp(-(A*z+B)))
    print(f'saved {a.save}: {len(S)} seeds {len(y)} rows; numpy export max |dp| = {np.abs(pn-ps).max():.2e}')

def test(a):
    import critic as C
    S=load(a.data,a.task);cr=C.Critic(a.load);y=np.array([c['real']['ok'] for r in S for c in r['cands']],float)
    t=time.time();p=np.concatenate([cr.p([c['feat'] for c in r['cands']]) for r in S]);dt=(time.time()-t)/len(S)
    print(f'held-out: {len(S)} seeds, {len(y)} candidates, rate {y.mean():.3f}; model {a.load} ({cr.d["kind"]}, trained on {cr.d.get("n_seeds")} seeds)')
    print(f'  critic     AUC {auc(y,p):.3f}  Brier {brier(y,p):.3f}  (const at train rate {cr.d.get("rate",y.mean()):.3f}: Brier {brier(y,np.full(len(y),cr.d.get("rate",y.mean()))):.3f})')
    wm=np.array([(c.get('wm') or {}).get('p',np.nan) for r in S for c in r['cands']],float)
    if np.isfinite(wm).all():print(f'  imagine p  AUC {auc(y,wm):.3f}  Brier {brier(y,wm):.3f}')
    print(f'  calibration (pred, real, n): {calib(y,p)}')
    print(f'  time per decision: features {np.mean([r["feat_wall_s"] for r in S]):.3f} s as recorded (all features, 2 IK solves per candidate; '
          +('this model needs them' if cr.ik else 'this model needs no IK solve, see critic_s in the suite rows')+f') + model {dt*1000:.1f} ms; imagination '
          +(f'{np.mean([r["imagine_wall_s"] for r in S]):.1f} s (1 process, {np.mean([len(r["cands"]) for r in S]):.1f} candidates x 3 particles)' if all(r.get('imagine_wall_s') for r in S) else 'n/a'))
    idx={};i=0
    for r in S:idx[r['seed']]=np.arange(i,i+len(r['cands']));i+=len(r['cands'])
    print('decision (real success of the pick, per seed):')
    rows=report_decisions(S,{'critic':lambda r:p[idx[r['seed']]]})
    if 'imagine' in rows:
        d=rows['critic']-rows['imagine'];print(f'  critic - imagine: {d.mean():+.3f} (+-{1.96*d.std(ddof=1)/np.sqrt(len(d)):.2f}, paired)')
    for b in ('screen_first','random'):d=rows['critic']-rows[b];print(f'  critic - {b}: {d.mean():+.3f} (+-{1.96*d.std(ddof=1)/np.sqrt(len(d)):.2f}, paired)')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('cmd');ap.add_argument('--data',required=True);ap.add_argument('--task',default='valve_turn')
    ap.add_argument('--model',default='gbt');ap.add_argument('--save');ap.add_argument('--load');ap.add_argument('--save-oof');ap.add_argument('--drop',default='');ap.add_argument('--platt',action='store_true')
    a=ap.parse_args();DROP[:]=[x for x in a.drop.split(',') if x];{'cv':cv,'fit':fit,'test':test}[a.cmd](a)
