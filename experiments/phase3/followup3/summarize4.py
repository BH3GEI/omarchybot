"""Follow-up 3 table: success, clean success, false claims (95 % Wilson CIs), wall time per episode (mean, 95 %
bootstrap CI of the mean), Fisher exact p (two-sided) vs the first file of the same error mode.
  sim/.venv/bin/python phase3/followup3/summarize4.py phase3/out/eval/fu2_D_random.jsonl phase3/out/eval/fu3_X_random.jsonl ..."""
import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from summarize import wilson
from scipy.stats import fisher_exact
def ci(k,n):lo,hi=wilson(k,n);return f'{k}/{n} ({100*k/n:.0f} %) [{100*lo:.0f}–{100*hi:.0f}]'
def boot(x,B=4000):
    x=np.asarray(x,float);r=np.random.default_rng(0);m=x[r.integers(0,len(x),(B,len(x)))].mean(1);return x.mean(),*np.percentile(m,[2.5,97.5])
ref={}
print('| file | success ≥ 72° | clean | false claims | wall s/episode [95 % CI] | p succ / p clean vs ref |')
print('|---|---|---|---|---|---|')
for fn in sys.argv[1:]:
    rs=[json.loads(l) for l in open(fn)];n=len(rs);e=rs[0]['error']+str(rs[0].get('error_sd',0) or '')
    s=sum(r['truth_deg']>=72 for r in rs);c=sum(bool(r.get('clean_ok')) for r in rs);fc=sum(bool(r['ok']) and r['truth_deg']<72 for r in rs)
    w,wl,wh=boot([r.get('wall_s',0) for r in rs])
    if e not in ref:ref[e]=(s,c,n);p='ref'
    else:S,C,N=ref[e];p=f'{fisher_exact([[s,n-s],[S,N-S]])[1]:.3f} / {fisher_exact([[c,n-c],[C,N-C]])[1]:.3f}'
    print(f'| {Path(fn).stem} | {ci(s,n)} | {ci(c,n)} | {ci(fc,n)} | {w:.1f} [{wl:.1f}–{wh:.1f}] | {p} |')
