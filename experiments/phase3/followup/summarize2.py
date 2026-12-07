"""Table for the follow-up eval files (episode2 jsonl: held_deg / clean_ok present). Wilson 95 % CIs.

  sim/.venv/bin/python phase3/followup/summarize2.py phase3/out/eval/fu_*.jsonl"""
import sys,json
from collections import Counter
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[1]))
from summarize import wilson
def pct(k,n):lo,hi=wilson(k,n);return f'{k}/{n} ({100*k/max(n,1):.0f} %) [{100*lo:.0f}–{100*hi:.0f}]'
print('| file | success ≥ 72° [95 % CI] | clean (held progress ≥ 72°) [95 % CI] | mean ° | mean held-HWM ° | held-cmd ≥ 72° & success | self-check agree | false claims | first approach | approaches used |')
print('|---|---|---|---|---|---|---|---|---|---|')
for fn in sys.argv[1:]:
    rs=[json.loads(l) for l in open(fn)];n=len(rs)
    k=sum(r['truth_deg']>=72 for r in rs);c=sum(bool(r.get('clean_ok')) for r in rs)
    fa=Counter((r.get('attempts') or [{}])[0].get('approach') for r in rs)
    au=Counter(x.get('approach') for r in rs for x in r.get('attempts') or [] if x.get('approach'))
    print(f"| {fn.split('/')[-1]} | {pct(k,n)} | {pct(c,n) if 'clean_ok' in rs[0] else 'n/a'} | {sum(r['truth_deg'] for r in rs)/n:.1f} | "
          f"{sum(float(r.get('hwm_hold_deg',0)) for r in rs)/n:.1f} | {sum(bool(r['truth_deg']>=72 and r.get('held_cmd_deg',0)>=72) for r in rs)} | {sum(r['selfcheck_agree'] for r in rs)}/{n} | {sum(bool(r['ok']) and r['truth_deg']<72 for r in rs)} | "
          f"{dict(fa)} | {dict(au)} |")
