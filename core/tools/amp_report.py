"""twin-amp report: per task x route, success / 95% CI / false claims / LLM calls, tokens and per-decision latency, and
paired (same task+seed) comparisons of codepol against every other route. Reads suite rows only (no simulation).
    python3 tools/amp_report.py rows.jsonl [rows2.jsonl ...] [--focus codepol] [--md out.md]
Rows of the same (task, path, seed) in later files replace earlier ones."""
import sys,json,argparse,math
from pathlib import Path
def wilson(k,n,z=1.96):   # = suite.wilson (copied: this tool runs without numpy)
    if n==0:return (float('nan'),float('nan'))
    p=k/n;d=1+z*z/n;c=(p+z*z/(2*n))/d;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d;return (max(0.0,c-h),min(1.0,c+h))
def mcnemar_exact(b,c):   # = suite.mcnemar_exact
    n=b+c
    return 1.0 if n==0 else min(1.0,2*sum(math.comb(n,i)*0.5**n for i in range(min(b,c)+1)))

ORDER=['memory','wm','retry','llm','react','codepol','codepol_mem']
def main():
    ap=argparse.ArgumentParser();ap.add_argument('files',nargs='+');ap.add_argument('--focus',default='codepol');ap.add_argument('--md')
    ap.add_argument('--seeds',default='',help='lo-hi: only these seeds');a=ap.parse_args()
    R={}
    lo_hi=[int(x) for x in a.seeds.split('-')] if a.seeds else None
    for f in a.files:
        for l in open(f):
            r=json.loads(l)
            if lo_hi and not lo_hi[0]<=r['seed']<=lo_hi[1]:continue
            if r.get('failure')=='llm_error':continue   # infra: re-run, not a result
            R[(r['task'],r['path'],r['seed'])]=r
    med=lambda x:sorted(x)[len(x)//2] if x else float('nan')
    L=['| 任务 | 路线 | n | 成功 | 95% 区间 | 误报 | LLM 调用/局 | 输入 token/局 | 输出 token/局 | 每次决策 s（中位） | 墙钟 s/局（中位） |','|---|---|---|---|---|---|---|---|---|---|---|']
    tasks=sorted({k[0] for k in R})
    for t in tasks:
        for p in sorted({k[1] for k in R if k[0]==t},key=lambda p:ORDER.index(p) if p in ORDER else 99):
            rs=[r for k,r in R.items() if k[0]==t and k[1]==p];n=len(rs);k=sum(r['ok'] for r in rs);lo,hi=wilson(k,n)
            fc=sum(bool(r['claim']) and not r['ok'] for r in rs)
            calls=sum(r.get('llm_calls',0) or 0 for r in rs)/n
            tin=sum(r.get('llm_in',0) or 0 for r in rs)/n;tout=sum(r.get('llm_out',0) or 0 for r in rs)/n
            cs=[c for r in rs for c in (r.get('llm_call_s') or [])]
            L.append(f"| {t} | {p} | {n} | {k} ({k/n*100:.0f}%) | [{lo*100:.0f}, {hi*100:.0f}]% | {fc} | {calls:.1f} | {tin/1000:.1f}k | {tout/1000:.1f}k | {med(cs) if cs else 0:.1f} | {med([r['wall_s'] or 0 for r in rs]):.0f} |")
    L+=['',f'配对（同任务同种子，McNemar 精确；{a.focus} 对其他路线）：','','| 任务 | 对照 | n | 两者都成 | 仅 '+a.focus+' | 仅对照 | 都败 | p |','|---|---|---|---|---|---|---|---|']
    for t in tasks+['合计']:
        for p in ORDER:
            if p==a.focus:continue
            pairs=[(R[(tt,a.focus,s)],R[(tt,p,s)]) for (tt,pp,s) in R if pp==a.focus and (t=='合计' or tt==t) and (tt,p,s) in R]
            if not pairs:continue
            b=sum(x['ok'] and not y['ok'] for x,y in pairs);c=sum(y['ok'] and not x['ok'] for x,y in pairs)
            both=sum(x['ok'] and y['ok'] for x,y in pairs);none=len(pairs)-b-c-both
            L.append(f'| {t} | {p} | {len(pairs)} | {both} | {b} | {c} | {none} | {mcnemar_exact(b,c):.3f} |')
    fails={}
    for (t,p,s),r in R.items():
        if not r['ok']:fails.setdefault((t,p),{}).setdefault(r.get('failure'),0);fails[(t,p)][r.get('failure')]+=1
    L+=['','失败类型：']+[f'- {t} {p}: '+', '.join(f'{k} {v}' for k,v in sorted(d.items(),key=lambda x:-x[1])) for (t,p),d in sorted(fails.items())]
    out='\n'.join(L);print(out)
    if a.md:Path(a.md).write_text(out+'\n')
if __name__=='__main__':main()
