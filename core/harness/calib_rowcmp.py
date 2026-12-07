"""calib_rowcmp.py A.jsonl[.gz] B.jsonl[.gz] : per-row comparison of two calibrate.py runs (pure text). Rows matched by
(seed, variant). Reports rows whose imagined outcomes (p, wm_deg, wm_err, wm_stage, wm_prog, probe events) differ."""
import sys,json,gzip
def L(f):return {(r['seed'],json.dumps(r['variant'],sort_keys=True)):r for r in map(json.loads,(gzip.open(f,'rt') if f.endswith('.gz') else open(f)))}
a,b=L(sys.argv[1]),L(sys.argv[2]);F=('p','wm_deg','wm_err','wm_stage','wm_prog','wm_ev','real_deg');n=0;ks=sorted(set(a)|set(b))
for k in ks:
    x,y=a.get(k),b.get(k)
    if not(x and y):print('MISSING',k,bool(x),bool(y));continue
    d=[f for f in F if x.get(f)!=y.get(f)];n+=not d
    if d:print('DIFF',k[0],k[1],d,'p',x['p'],y['p'],'deg',x['wm_deg'],y['wm_deg'])
print(f'{n}/{len(ks)} rows identical on {",".join(F)}')
