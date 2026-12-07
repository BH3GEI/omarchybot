"""bench_sum.py A.jsonl [B.jsonl ...] : grasp_bench summary (pure text, no simulation)"""
import sys,json,collections
for f in sys.argv[1:]:
    R=[json.loads(l) for l in open(f)];E=collections.Counter((r['err'] or {}).get('what','none')+('/'+r['err'].get('stage','').split()[0] if r['err'] and r['err'].get('stage') else '') for r in R)
    first=[r['ins'][0]['post']['p'] for r in R if r.get('ins')]
    print(f"{f.split("/")[-1]:16s} >=70: {sum(r["deg"]>=70 for r in R):2d}  >=60: {sum(r["ok"] for r in R):2d} of {len(R)}  seeds with an ok {len({r['seed'] for r in R if r['ok']})}/{len({r['seed'] for r in R})}  mean deg {sum(max(0,r['deg']) for r in R)/len(R):.1f}  {dict(E)}")
