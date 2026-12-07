"""esum.py DIR [NET.npz ...] : turn-angle error at the ratchet's looks of gen.py episodes (teacher accounting), per method.
For every look after an arc (turn_log entry k>=0, i.e. a tag-0 row after the first), the turned angle so far by:
  count     the ratchet's commanded degrees (the default accounting)
  measure   the next grasp point's angle about the hinge (DORA_TURN=measure; read after that grasp closed, so it is
            compared with the truth at that moment)
  axis      the located segment's long axis about the hinge (the handwritten perception reading, as in verify)
  NET       the estimator: its reading minus its reading at the first look (what DORA_TURN=student uses), and 'abs'
            (its absolute reading against the absolute truth)
truth = true angle now minus the true angle at the first look. Prints MAE / p90 / max (deg), overall and by true angle
band; with --json OUT also writes them. Only tag-0 rows are used (the deployment look); tag-1 rows are data only."""
import sys,json,argparse
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'harness'));import turnest
ap=argparse.ArgumentParser();ap.add_argument('dir');ap.add_argument('nets',nargs='*');ap.add_argument('--json',default='')
ap.add_argument('--seeds',default='');a=ap.parse_args()
nets={Path(n).stem:{k:v.astype(np.float32) for k,v in np.load(n).items()} for n in a.nets}
lo,hi=(map(int,a.seeds.split('-')) if a.seeds else (-10**9,10**9))
rows=[]   # per look: truth, count, measure, axis, {net: rel}, {net: abs err}
eps=[json.loads(l) for l in open(Path(a.dir)/'episodes.jsonl')]
for ep in eps:
    if 'turn_log' not in ep or not (lo<=ep['seed']<=hi):continue
    f=Path(a.dir)/f"{ep['seed']}_{ep['i']}.npz"
    if not f.exists():continue
    z=np.load(f);t0=np.flatnonzero(z['tag']==0);tl=ep['turn_log']
    if len(t0)!=len(tl):print('skip (looks != turn log)',f.name,len(t0),len(tl));continue
    y=z['y'][t0];est={n:np.array([turnest.forward(P,z['img'][j],z['prop'][j]) for j in t0]) for n,P in nets.items()}
    gr=[e for e in ep.get('ev',[]) if e['ev']=='grasp']
    for j in range(1,len(tl)):
        e=tl[j];r=dict(seed=ep['seed'],i=ep['i'],k=e['k'],truth=float(y[j]-y[0]),count=e['cnt'],axis=float((z['prop'][t0[j],17]-z['prop'][t0[0],17])*90))
        if 'meas' in e:
            after=next((g for g in gr if g['t']>e['t']),None)
            if after is not None:r['measure']=e['meas'];r['truth_meas']=after['y']-float(y[0])
        for n in nets:r[n]=float(est[n][j]-est[n][0]);r[n+'_abs_err']=float(est[n][j]-y[j])
        rows.append(r)
def st(e):
    e=np.abs(np.asarray(e,float));return dict(n=len(e),mae=round(float(e.mean()),2),p90=round(float(np.percentile(e,90)),2),max=round(float(e.max()),1)) if len(e) else {}
res={}
methods=['count','measure','axis']+list(nets)+[n+'_abs' for n in nets]
for band,(b0,b1) in {'all':(-90,200),'0-30':(-90,30),'30-60':(30,60),'60-80':(60,80),'80+':(80,200)}.items():
    R=[r for r in rows if b0<=r['truth']<b1];res[band]={}
    for m in methods:
        if m=='measure':e=[r['measure']-r['truth_meas'] for r in R if 'measure' in r]
        elif m.endswith('_abs'):e=[r[m+'_err'] for r in R]
        else:e=[r[m]-r['truth'] for r in R]
        res[band][m]=st(e)
# the regime the default ratchet works in (it stops once its count reaches the goal), and the stop decision itself:
# the first look where a method's reading reaches the goal (count >= 90, estimator >= 90 - TOL), its error there
res['count<=95']={m:st([r['measure']-r['truth_meas'] for r in rows if 'measure' in r and r['count']<=95] if m=='measure' else
                      [r[m+'_err'] for r in rows if r['count']<=95] if m.endswith('_abs') else [r[m]-r['truth'] for r in rows if r['count']<=95]) for m in methods}
dec={}
for m,thr in [('count',90-1e-6),('measure',90-1e-6)]+[(n,90-turnest.TOL) for n in nets]:
    e=[];miss=0
    for key in {(r['seed'],r['i']) for r in rows}:
        R=[r for r in rows if (r['seed'],r['i'])==key and m in r]
        hit=next((r for r in R if r[m]>=thr),None)
        if hit is None:miss+=1;continue
        e.append(hit[m]-(hit['truth_meas'] if m=='measure' else hit['truth']))
    dec[m]=dict(st(e),never=miss,bias=round(float(np.mean(e)),2) if e else None)
res['decision']=dec
eps_n=len({(r['seed'],r['i']) for r in rows})
print(f'{a.dir}: {len(rows)} looks after an arc, {eps_n} episodes')
for band,d in res.items():
    if band=='decision':print('  stop decision (first look at the goal): '+'  '.join(f"{m} {v}" for m,v in d.items()));continue
    print(f'  {band:6s} '+'  '.join(f"{m} {v.get('mae','-')}/{v.get('p90','-')}/{v.get('max','-')}" for m,v in d.items())+f"  (n={d['count'].get('n',0)})")
# signed bias of count (the ratchet's systematic under-turn)
b=[r['count']-r['truth'] for r in rows];print(f'  count - truth: mean {np.mean(b):+.2f} deg')
for n in nets:print(f'  {n} - truth: mean {np.mean([r[n]-r["truth"] for r in rows]):+.2f} deg')
if a.json:Path(a.json).write_text(json.dumps(dict(dir=a.dir,nets=a.nets,n=len(rows),episodes=eps_n,res=res,rows=rows),indent=0))
