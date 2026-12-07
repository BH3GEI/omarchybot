"""watcher A/B report: same task+seed, watcher off vs on, per route. Reads suite rows only.
    python3 tools/watch_report.py --off rows.jsonl [...] --on state=rows.jsonl [--on vlm=rows.jsonl] [--md out.md]
Off rows of the same (task, path, seed) in later files replace earlier ones. llm_error rows are skipped."""
import json,argparse,math
from pathlib import Path
def mcnemar_exact(b,c):
    n=b+c
    return 1.0 if n==0 else min(1.0,2*sum(math.comb(n,i)*0.5**n for i in range(min(b,c)+1)))
def load(fs):
    R={}
    for f in fs:
        for l in open(f):
            r=json.loads(l)
            if r.get('failure')=='llm_error':continue
            R[(r['task'],r['path'],r['seed'])]=r
    return R
ORDER=['memory','retry','wm','llm','codepol','codepol_mem']
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--off',nargs='+',required=True);ap.add_argument('--on',action='append',required=True)
    ap.add_argument('--seeds',default='1000-1009');ap.add_argument('--md');a=ap.parse_args()
    lo,hi=map(int,a.seeds.split('-'));off={k:v for k,v in load(a.off).items() if lo<=k[2]<=hi}
    med=lambda x:sorted(x)[len(x)//2] if x else 0
    L=['| 任务 | 路线 | watcher | n | 成功 off→on | 仅 off 成 | 仅 on 成 | p | 误报 off→on | 检查/局 | 未满足 | 重做 | 恢复 | 放弃 | VLM 调用 | token/局 off→on | 墙钟中位 s off→on |',
       '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    tot={}
    for spec in a.on:
        mode,f=spec.split('=',1);on={k:v for k,v in load([f]).items() if lo<=k[2]<=hi}
        keys=[k for k in on if k in off]
        for t in sorted({k[0] for k in keys})+['合计']:
            for p in ORDER:
                ks=[k for k in keys if k[1]==p and (t=='合计' or k[0]==t)]
                if not ks:continue
                X=[off[k] for k in ks];Y=[on[k] for k in ks];n=len(ks)
                b=sum(x['ok'] and not y['ok'] for x,y in zip(X,Y));c=sum(y['ok'] and not x['ok'] for x,y in zip(X,Y))
                fc=lambda rs:sum(bool(r['claim']) and not r['ok'] for r in rs)
                W=[y.get('watch') or {} for y in Y];sw=lambda f:sum(w.get(f,0) for w in W)
                tok=lambda rs:sum((r.get('llm_in',0) or 0)+(r.get('llm_out',0) or 0) for r in rs)/n/1000
                L.append(f"| {t} | {p} | {mode} | {n} | {sum(x['ok'] for x in X)}→{sum(y['ok'] for y in Y)} | {b} | {c} | {mcnemar_exact(b,c):.2f} | {fc(X)}→{fc(Y)} | {sw('checks')/n:.1f} | {sw('unmet')} | {sw('redo')} | {sw('recovered')} | {sw('gave_up')} | {sw('vlm_calls')} | {tok(X):.0f}k→{tok(Y):.0f}k | {med([x['wall_s'] or 0 for x in X]):.0f}→{med([y['wall_s'] or 0 for y in Y]):.0f} |")
    rec=[]
    for spec in a.on:
        mode,f=spec.split('=',1)
        for k,r in sorted(load([f]).items()):
            w=r.get('watch') or {}
            if w.get('unmet'):rec.append(f"- {mode} {k[0]} {k[1]} {k[2]}: ok={r['ok']} off_ok={off[k]['ok'] if k in off else '-'} unmet {w['unmet']} redo {w['redo']} rec {w['recovered']} gave_up {w['gave_up']} by_op {w.get('by_op')} fail {r.get('failure')}")
    out='\n'.join(L+['','watcher 触发的局：']+rec);print(out)
    if a.md:Path(a.md).write_text(out+'\n')
if __name__=='__main__':main()
