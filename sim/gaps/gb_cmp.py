"""gb_cmp.py A.jsonl B.jsonl : per-trial comparison of two grasp_bench runs (pure text). Trials matched by (seed, variant);
SAME = every field except wall time identical."""
import sys,json
def L(f):return {(j['seed'],json.dumps(j['variant'],sort_keys=True)):j for j in map(json.loads,open(f))}
a,b=L(sys.argv[1]),L(sys.argv[2]);n=0
for k in sorted(set(a)|set(b)):
    x,y=a.get(k),b.get(k);same=bool(x and y) and all(x.get(f)==y.get(f) for f in set(x)|set(y) if f!='wall');n+=same
    if not same:print('DIFF',k[0],k[1],x and x['deg'],y and y['deg'],x and (x['err'] or {}).get('what'),y and (y['err'] or {}).get('what'))
print(f'{n}/{len(set(a)|set(b))} trials identical')
