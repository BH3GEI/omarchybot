"""Table for follow-up 2: success, clean success, false claims with 95 % Wilson CIs, plus Fisher exact p (two-sided)
of each file against the first file given for the same error mode.
  sim/.venv/bin/python phase3/followup2/summarize3.py phase3/out/eval/fu_ap2s_random.jsonl phase3/out/eval/fu2_*_random.jsonl"""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from summarize import wilson
from scipy.stats import fisher_exact
def ci(k,n):lo,hi=wilson(k,n);return f'{k}/{n} ({100*k/n:.0f} %) [{100*lo:.0f}–{100*hi:.0f}]'
ref={}
print('| file | success ≥ 72° | clean | false claims | self-check agree | mean ° | p succ vs ref | p clean vs ref |')
print('|---|---|---|---|---|---|---|---|')
for fn in sys.argv[1:]:
    rs=[json.loads(l) for l in open(fn)];n=len(rs);e=rs[0]['error']+str(rs[0].get('error_sd',0) or '')
    s=sum(r['truth_deg']>=72 for r in rs);c=sum(bool(r.get('clean_ok')) for r in rs);fc=sum(bool(r['ok']) and r['truth_deg']<72 for r in rs)
    ag=sum(r['selfcheck_agree'] for r in rs)
    if e not in ref:ref[e]=(s,c,n);ps=pc='ref'
    else:
        S,C,N=ref[e];ps=f'{fisher_exact([[s,n-s],[S,N-S]])[1]:.3f}';pc=f'{fisher_exact([[c,n-c],[C,N-C]])[1]:.3f}'
    print(f'| {Path(fn).stem} | {ci(s,n)} | {ci(c,n)} | {ci(fc,n)} | {ag}/{n} | {sum(r["truth_deg"] for r in rs)/n:.1f} | {ps} | {pc} |')
