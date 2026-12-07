"""gb_paired.py A.jsonl B.jsonl : paired final-angle difference B-A per trial (seed bootstrap CI, sign test). Pure python."""
import sys,json,random
from math import comb
L=lambda f:{(j['seed'],json.dumps(j['variant'],sort_keys=True)):j for j in map(json.loads,open(f))}
a,b=L(sys.argv[1]),L(sys.argv[2]);ks=sorted(set(a)&set(b))
d={k:b[k]['deg']-a[k]['deg'] for k in ks};v=list(d.values());m=lambda x:sum(x)/len(x)
print(f'common {len(ks)}; mean B-A {m(v):+.1f} deg; up {sum(x>0 for x in v)} down {sum(x<0 for x in v)} same {sum(x==0 for x in v)}')
S=sorted({k[0] for k in ks});r=random.Random(0);bs=sorted(m([d[k] for s in [r.choice(S) for _ in S] for k in ks if k[0]==s]) for _ in range(4000))
n=sum(x!=0 for x in v);k=min(sum(x>0 for x in v),sum(x<0 for x in v))
print(f'seed bootstrap 95% CI [{bs[100]:+.1f}, {bs[3899]:+.1f}]; sign test p {min(1,2*sum(comb(n,i) for i in range(k+1))/2**n):.3f}')
