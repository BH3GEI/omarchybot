"""cmp.py OFF_ROWS ON_ROWS [ON_ROWS ...] : paired comparison per path on the seeds both have (valve_turn): success,
exact McNemar p, false claims (claim and not ok), mean true angle, mean wall s per episode, failure types. Pure json."""
import sys,json,math
from collections import Counter
def mcnemar(b,c):
    n=b+c
    if n==0:return 1.0
    k=min(b,c);return min(1.0,2*sum(math.comb(n,i) for i in range(k+1))/2**n)
def wilson(k,n,z=1.96):
    if n==0:return (0,0)
    p=k/n;d=1+z*z/n;c=p+z*z/(2*n);h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n));return ((c-h)/d,(c+h)/d)
def load(f):return {(r['path'],r['seed']):r for r in map(json.loads,open(f)) if r['task']=='valve_turn'}
A=load(sys.argv[1])
for fb in sys.argv[2:]:
    B=load(fb);print(f'== {sys.argv[1]}  vs  {fb}')
    for p in sorted({k[0] for k in B}):
        ks=sorted(k for k in B if k[0]==p and k in A)
        if not ks:continue
        n=len(ks);b=sum(A[k]['ok'] and not B[k]['ok'] for k in ks);c=sum(B[k]['ok'] and not A[k]['ok'] for k in ks)
        def s(D):
            k_=sum(D[k]['ok'] for k in ks);lo,hi=wilson(k_,n)
            fc=sum(D[k]['claim'] and not D[k]['ok'] for k in ks);cl=sum(D[k]['claim'] for k in ks)
            return f"{k_}/{n} [{100*lo:.0f},{100*hi:.0f}]% false {fc} (claims {cl}) deg {sum(D[k]['info']['valve_deg'] for k in ks)/n:.1f} wall {sum(D[k]['wall_s'] for k in ks)/n:.0f}s sim {sum(D[k]['sim_s'] or 0 for k in ks)/n:.0f}s"
        print(f'  {p:7s} off {s(A)}\n  {"":7s} on  {s(B)}\n  {"":7s} on-only {c}, off-only {b}, McNemar p={mcnemar(b,c):.3f}')
        print(f'  {"":7s} failures off {dict(Counter(A[k]["failure"] for k in ks if not A[k]["ok"]))} on {dict(Counter(B[k]["failure"] for k in ks if not B[k]["ok"]))}')
