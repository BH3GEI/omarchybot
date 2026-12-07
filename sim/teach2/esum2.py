"""esum2.py DIR [DIR ...] [--net NAME=W.npz ...] [--json OUT] [--seeds a-b] : offline turn-angle error of gen.py episodes
(--hard data), per method, overall / by true-angle band / by the lower vs upper half of each difficulty axis, plus the
claim decision near the 70 deg success line. Pure numpy (no simulation).

Looks used: every look after an arc of the teacher ratchet (tag 0, turn-log k>=0: the re-grasp look, where the ratchet
decides whether to stop) and the extra looks from random distances (tag 1: what verify sees). truth = true angle at the
frame minus the true angle at the reference look (the look before the first grasp).
Methods:
  count    commanded degrees so far (default accounting; tag 0 only)
  measure  angle of the next grasp point about the hinge (DORA_TURN=measure; tag 0 only, compared with the truth after
           that grasp closed)
  axis     verify's reading: angle between the located segment's long axis now and at the reference look (acos |a.a0|)
  axish    the long axis about the hinge (handwritten, signed; feature 17)
  NET      the estimator's reading minus its reading at the reference look (what DORA_TURN=student uses)
  NET_abs  its absolute reading (the lever starts at ~0 deg)
"""
import sys,json,argparse,math
from pathlib import Path
from collections import defaultdict
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'harness'));import turnest
GOAL=70.0
ap=argparse.ArgumentParser();ap.add_argument('dirs',nargs='+');ap.add_argument('--net',action='append',default=[])
ap.add_argument('--json',default='');ap.add_argument('--seeds',default='');a=ap.parse_args()
nets={}
for s in a.net:n,_,w=s.partition('=');nets[n]={k:v.astype(np.float32) for k,v in np.load(w).items()}
rng=[tuple(map(int,r.split('-'))) if '-' in r else (int(r),int(r)) for r in a.seeds.split(',') if r]
def inseeds(s):return not rng or any(lo<=s<=hi for lo,hi in rng)
def sev(ax,v):
    if ax in('friction','joint'):return v
    if ax=='lever':return abs(v['len']-0.064)/0.036+abs(v['thick']-0.008)/0.006
    if ax=='reach':return abs(v['dx'])+abs(v['dy'])+abs(v['dz'])
    if ax=='clutter':return v['n']
    if ax=='camera':return v['a']
    return 0
rows=[]
for d in a.dirs:
    for l in open(Path(d)/'episodes.jsonl'):
        ep=json.loads(l)
        if 'turn_log' not in ep or not inseeds(ep['seed']):continue
        f=Path(d)/f"{ep['seed']}_{ep['i']}.npz"
        if not f.exists():continue
        z=np.load(f);tag=z['tag'];t0=np.flatnonzero(tag==0);tl=ep['turn_log']
        if len(t0)!=len(tl) or len(t0)<1:continue
        j0=t0[0];y0=float(z['y'][j0]);a0=z['axw'][j0] if 'axw' in z.files else None
        est={n:np.array([turnest.forward(P,z['img'][j],z['prop'][j]) for j in range(len(tag))]) for n,P in nets.items()}
        gr=[e for e in ep.get('ev',[]) if e['ev']=='grasp'];k0=dict(zip(t0,range(len(t0))))
        for j in range(len(tag)):
            if j==j0:continue
            r=dict(seed=ep['seed'],i=ep['i'],tag=int(tag[j]),dist=float(z['dist'][j]),truth=float(z['y'][j])-y0,hard=ep.get('hard',{}),
                   axish=float((z['prop'][j,17]-z['prop'][j0,17])*90))
            if a0 is not None:r['axis']=math.degrees(math.acos(min(1.0,abs(float(np.dot(z['axw'][j],a0))))))
            if tag[j]==0:
                e=tl[k0[j]];r['count']=e['cnt']
                if 'meas' in e:
                    after=next((g for g in gr if g['t']>e['t']),None)
                    if after is not None:r['measure']=e['meas'];r['truth_meas']=after['y']-y0
            for n in nets:r[n]=float(est[n][j]-est[n][j0]);r[n+'_abs']=float(est[n][j])
            rows.append(r)
methods=['count','measure','axis','axish']+[x for n in nets for x in (n,n+'_abs')]
def errs(R,m):
    if m=='measure':return np.array([r['measure']-r['truth_meas'] for r in R if 'measure' in r])
    return np.array([r[m]-r['truth'] for r in R if m in r])
def st(e):
    if not len(e):return {}
    ae=np.abs(e);return dict(n=int(len(e)),mae=round(float(ae.mean()),2),p90=round(float(np.percentile(ae,90)),2),bias=round(float(e.mean()),2))
res={}
def block(name,R):res[name]={m:st(errs(R,m)) for m in methods}
block('all',rows);block('tag0',[r for r in rows if r['tag']==0]);block('tag1',[r for r in rows if r['tag']==1])
for b,(lo,hi) in {'0-30':(-90,30),'30-60':(30,60),'60-80':(60,80),'80+':(80,999)}.items():block('truth '+b,[r for r in rows if lo<=r['truth']<hi])
axes=sorted({k for r in rows for k in r['hard']})
eps=sorted({(r['seed'],r['i']) for r in rows});H={(r['seed'],r['i']):r['hard'] for r in rows}
for ax in axes:   # split by episode: lower / upper half of the axis' severity
    s=sorted(eps,key=lambda k:sev(ax,H[k][ax]));h=len(s)//2;lo=set(s[:h])
    block(f'{ax} low',[r for r in rows if (r['seed'],r['i']) in lo]);block(f'{ax} high',[r for r in rows if (r['seed'],r['i']) not in lo])
# claim decision near the success line: looks with truth in 50..95 (where the decision matters); rule reading >= thr
near=[r for r in rows if 50<=r['truth']<=95]
cl={}
for m in ['axis','axish']+[x for n in nets for x in (n,n+'_abs')]:
    for thr in (70,72,75,78,80):
        R=[r for r in near if m in r];fc=sum(r[m]>=thr and r['truth']<GOAL for r in R);ms=sum(r[m]<thr and r['truth']>=GOAL for r in R)
        cl[f'{m}>={thr}']=dict(n=len(R),false_claim=fc,neg=sum(r['truth']<GOAL for r in R),miss=ms,pos=sum(r['truth']>=GOAL for r in R))
res['claim(truth 50-95)']=cl
print(f"{' '.join(a.dirs)}: {len(rows)} looks ({sum(r['tag']==0 for r in rows)} ratchet, {sum(r['tag']==1 for r in rows)} extra), {len(eps)} episodes")
for name,d in res.items():
    if name.startswith('claim'):
        print('  claim rule (looks with truth 50-95): false claims / truth<70, misses / truth>=70')
        for k,v in d.items():print(f"    {k:18s} {v['false_claim']:4d}/{v['neg']:<4d} {v['miss']:4d}/{v['pos']}")
        continue
    print(f'  {name:16s} '+'  '.join(f"{m} {v['mae']}/{v['p90']}/{v['bias']:+}" for m,v in d.items() if v)+f"  (n={max((v.get('n',0) for v in d.values()),default=0)})")
print('  (each: MAE / p90 |err| / mean signed err, deg)')
if a.json:Path(a.json).write_text(json.dumps(dict(dirs=a.dirs,nets=list(nets),n=len(rows),episodes=len(eps),res=res),indent=0))
