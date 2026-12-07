"""Results table from eval jsonl files (ours: out/eval/*.jsonl, baseline: out/baseline/*.jsonl).

  sim/.venv/bin/python phase3/summarize.py out/eval/ours_random.jsonl out/baseline/<stamp>-eval.jsonl ...
Success = true valve angle >= 72 deg (80 % of 90). Self-check accuracy = robot's own claim == that outcome."""
import sys,json,math
def wilson(k,n,z=1.96):
    if n==0:return (0,0)
    p=k/n;d=1+z*z/n;c=(p+z*z/(2*n))/d;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d;return max(0,c-h),min(1,c+h)
def row(fn):
    rs=[json.loads(l) for l in open(fn)];n=len(rs)
    deg=lambda r:float(r.get('truth_deg',(r.get('truth') or {}).get('valve_deg',0)) or 0)
    k=sum(deg(r)>=72 for r in rs);k70=sum(deg(r)>=70 for r in rs);lo,hi=wilson(k,n)
    claim=lambda r:bool(r.get('ok'))
    agree=sum(claim(r)==(deg(r)>=72) for r in rs);fc=sum(claim(r) and deg(r)<72 for r in rs);miss=sum((not claim(r)) and deg(r)>=72 for r in rs)
    llm=sum(int(r.get('llm_calls',0)) for r in rs)
    first=sum(1 for r in rs if (r.get('attempts') or [{}])[0].get('truth_deg',deg(r) if len(r.get('attempts') or [])<=1 else -1)>=72)
    return dict(file=fn,n=n,success=k,ci=(round(lo*100),round(hi*100)),s70=k70,agree=agree,false_claims=fc,missed=miss,llm=llm,
                mean_deg=round(sum(deg(r) for r in rs)/max(n,1),1),wall=round(sum(float(r.get('wall_s') or 0) for r in rs)/max(n,1),1))
if __name__=='__main__':
    print('| run | n | success >=72 deg | 95% CI | >=70 deg | mean deg | self-check agree | false claims | missed | LLM calls | wall s/ep |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    for fn in sys.argv[1:]:
        r=row(fn)
        print(f"| {fn.split('/')[-1]} | {r['n']} | {r['success']}/{r['n']} ({100*r['success']/max(r['n'],1):.0f}%) | {r['ci'][0]}-{r['ci'][1]}% | {r['s70']}/{r['n']} | {r['mean_deg']} | "
              f"{r['agree']}/{r['n']} ({100*r['agree']/max(r['n'],1):.0f}%) | {r['false_claims']} | {r['missed']} | {r['llm']} | {r['wall']} |")
