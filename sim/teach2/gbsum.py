"""gbsum.py REF.jsonl B.jsonl [C.jsonl ...] : grasp_bench rows side by side (pure Python, no simulation). Per file: mean
final angle, >=60 / >=70 / >=90 counts, error kinds, seconds per trial. Against REF, paired by (seed, variant): McNemar exact
p for >=60 and >=90 (two-sided), and the mean angle difference with a paired sign-flip permutation p (two-sided, 20000
draws, fixed RNG seed)."""
import sys,json,random,collections
from math import comb
def load(f):
    R={}
    for l in open(f):
        try:r=json.loads(l)
        except ValueError:continue
        R[(r['seed'],json.dumps(r['variant'],sort_keys=True))]=r
    return R
def mcnemar(b,c):
    n=b+c
    if n==0:return 1.0
    k=min(b,c);return min(1.0,2*sum(comb(n,i) for i in range(k+1))/2**n)
def perm(d,draws=20000):
    rng=random.Random(0);obs=abs(sum(d));hit=0
    for _ in range(draws):
        if abs(sum(x if rng.random()<0.5 else -x for x in d))>=obs-1e-9:hit+=1
    return (hit+1)/(draws+1)
ref=load(sys.argv[1])
for f in sys.argv[1:]:
    R=load(f);D=[max(0.0,r['deg']) for r in R.values()];E=collections.Counter((r['err'] or {}).get('what','none') for r in R.values())
    line=(f"{f.split('/')[-1]:24s} n {len(R):2d}  mean {sum(D)/len(D):5.1f}  >=60 {sum(d>=60 for d in D):2d}  >=70 {sum(d>=70 for d in D):2d}  "
          f">=90 {sum(d>=90 for d in D):2d}  s/trial {sum(r['wall'] for r in R.values())/len(R):4.1f}  {dict(E)}")
    if f!=sys.argv[1]:
        keys=sorted(set(R)&set(ref))
        if keys:
            d=[max(0.0,R[k]['deg'])-max(0.0,ref[k]['deg']) for k in keys]
            for thr in (60,90):
                b=sum(R[k]['deg']>=thr and ref[k]['deg']<thr for k in keys);c=sum(R[k]['deg']<thr and ref[k]['deg']>=thr for k in keys)
                line+=f"  | >={thr} +{b}/-{c} p={mcnemar(b,c):.3f}"
            line+=f"  | mean diff {sum(d)/len(d):+.1f} p={perm(d):.3f} (paired n {len(keys)})"
            same=sum(abs(R[k]['deg']-ref[k]['deg'])<1e-9 and R[k]['err']==ref[k]['err'] for k in keys)
            line+=f"  identical {same}/{len(keys)}"
    print(line)
