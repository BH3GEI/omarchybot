"""table.py OUTDIR [STAGE..] : four-group comparison (g317 g401 g401s g401sc) per (task, path) on common seeds.
success, Wilson 95 %, false claims, paired McNemar vs g317 and vs g401, penetration (pen) and step speed. Pure json.
Writes mj4b_results/table_<stages>.json as well (for the figure)."""
import sys,json,math,statistics as st
from pathlib import Path
from collections import Counter
G=['g317','g401','g401s','g401sc']
def mcn(b,c):
    n=b+c;k=min(b,c);return 1.0 if n==0 else min(1.0,2*sum(math.comb(n,i) for i in range(k+1))/2**n)
def wil(k,n,z=1.96):
    if n==0:return (0,0)
    p=k/n;d=1+z*z/n;c=p+z*z/(2*n);h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n));return ((c-h)/d,(c+h)/d)
O=Path(sys.argv[1]);stages=sys.argv[2:] or ['gen','mr','wm'];res=[]
for S in stages:
    R={}
    for g in G:
        f=O/f'{g}-{S}'/'rows.jsonl'
        if f.exists():R[g]={(r['task'],r['path'],r['seed']):r for r in map(json.loads,open(f))}
    if not R:continue
    tp=sorted({k[:2] for g in R for k in R[g]})
    for t,p in tp:
        ks=sorted(set.intersection(*[{k for k in R[g] if k[:2]==(t,p)} for g in R]))
        if not ks:continue
        n=len(ks);print(f'\n== {t} {p}  n={n} (seeds {ks[0][2]}-{ks[-1][2]})')
        print(f'  {"group":7s} {"succ":>6s} {"95%CI":>9s} {"false":>5s} {"vs317 b/c p":>14s} {"vs401 b/c p":>14s} {"housing mm max/med, ep>5mm":>27s} {"robot mm max":>12s} {"world mm":>8s} {"fast":>5s} {"us/step":>7s} {"sim/wall":>8s}  failures')
        for g in R:
            D=R[g];k_=sum(D[k]['ok'] for k in ks);lo,hi=wil(k_,n);fc=sum(D[k]['claim'] and not D[k]['ok'] for k in ks)
            def vs(ref):
                if ref not in R or ref==g:return '-'
                A=R[ref];b=sum(A[k]['ok'] and not D[k]['ok'] for k in ks);c=sum(D[k]['ok'] and not A[k]['ok'] for k in ks);return f'{c}/{b} {mcn(b,c):.2f}'
            P=[D[k]['pen'] for k in ks if D[k].get('pen')] or [{}]
            hd=[x.get('housing',{}).get('depth_mm',0) for x in P];rd=[x.get('robot',{}).get('depth_mm',0) for x in P];wd=[x.get('world',{}).get('depth_mm',0) for x in P]
            fa=[x.get('fast',0) for x in P];us=[x['us_per_step'] for x in P if x.get('us_per_step')];sw=[x['sim_per_wall'] for x in P if x.get('sim_per_wall')]
            fl=Counter(D[k]['failure'] for k in ks if not D[k]['ok'])
            row=dict(stage=S,task=t,path=p,group=g,n=n,ok=k_,lo=lo,hi=hi,false=fc,housing_max=max(hd),housing_med=st.median(hd),housing_ep5=sum(h>5 for h in hd),
                     robot_max=max(rd),robot_ep1=sum(r>1 for r in rd),world_max=max(wd),fast=max(fa),n_fast=sum(x.get('n_fast',0) for x in P),
                     us_step=st.median(us) if us else None,sim_wall=st.median(sw) if sw else None,wall_s=st.mean(D[k]['wall_s'] for k in ks),failures=dict(fl))
            res.append(row)
            print(f'  {g:7s} {k_:3d}/{n:<3d} [{100*lo:3.0f},{100*hi:3.0f}] {fc:5d} {vs("g317"):>14s} {vs("g401"):>14s} {max(hd):9.1f}/{st.median(hd):5.1f}, {sum(h>5 for h in hd):3d} {max(rd):12.2f} {max(wd):8.2f} {max(fa):5.2f} {row["us_step"] or 0:7.1f} {row["sim_wall"] or 0:8.0f}  {dict(fl)}')
(Path('mj4b_results')/f'table_{"_".join(stages)}.json').write_text(json.dumps(res,indent=0))
