"""twin-llm report: success / false claims / tokens / decision latency per route, paired (same seeds) against each other.
    python3 tools/llm_report.py NAME=rows.jsonl[,rows2.jsonl] ...   [--png out.png] [--ref memory,wm,retry]
Reads suite rows only (no simulation). Paired test: exact McNemar on the seeds both runs have."""
import sys,json,math,argparse
from pathlib import Path
def wilson(k,n,z=1.96):   # same as suite.py (kept here so the report needs no numpy)
    if n==0:return (float('nan'),float('nan'))
    p=k/n;d=1+z*z/n;c=(p+z*z/(2*n))/d;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d;return (max(0.0,c-h),min(1.0,c+h))
def mcnemar_exact(b,c):
    n=b+c;return 1.0 if n==0 else min(1.0,2*sum(math.comb(n,i)*0.5**n for i in range(min(b,c)+1)))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('runs',nargs='+',help='LABEL:path=rows.jsonl[,..]');ap.add_argument('--png');ap.add_argument('--md')
    a=ap.parse_args();routes=[]
    for spec in a.runs:
        lab,rest=spec.split(':',1);path,_,fs=rest.partition('=');rows={}
        for f in fs.split(','):
            for l in open(f):
                r=json.loads(l)
                if r['path']==path:rows[r['seed']]=r
        routes.append((lab,rows))
    L=['| 路线 | n | 成功 | 95% 区间 | 误报 | LLM 调用/局 | 输入 token/局 | 输出 token/局 | 每次决策 s（中位） | 墙钟 s/局（中位） |','|---|---|---|---|---|---|---|---|---|---|']
    med=lambda x:sorted(x)[len(x)//2] if x else float('nan')
    for lab,R in routes:
        rs=list(R.values());n=len(rs);k=sum(r['ok'] for r in rs);lo,hi=wilson(k,n)
        fc=sum(r['claim'] and not r['ok'] for r in rs)
        calls=sum(max(r.get('llm_ok',0),r.get('llm_calls',0)) for r in rs)/n
        tin=sum(r.get('llm_in',0) for r in rs)/n;tout=sum(r.get('llm_out',0) for r in rs)/n
        cs=[c for r in rs for c in (r.get('llm_call_s') or [])]
        L.append(f"| {lab} | {n} | {k} ({k/n*100:.0f}%) | [{lo*100:.0f}, {hi*100:.0f}]% | {fc} | {calls:.1f} | {tin/1000:.1f}k | {tout/1000:.1f}k | {med(cs) if cs else 0:.1f} | {med([r['wall_s'] or 0 for r in rs]):.0f} |")
    L.append('');L.append('配对（同种子，McNemar 精确）：')
    for i,(la,A) in enumerate(routes):
        for lb,B in routes[i+1:]:
            S=sorted(set(A)&set(B))
            if not S:continue
            b=sum(A[s]['ok'] and not B[s]['ok'] for s in S);c=sum(B[s]['ok'] and not A[s]['ok'] for s in S)
            L.append(f'- {la} vs {lb}（{len(S)} 种子）：{sum(A[s]["ok"] for s in S)} vs {sum(B[s]["ok"] for s in S)}，只 {la} 成功 {b}、只 {lb} 成功 {c}，p={mcnemar_exact(b,c):.2g}')
    txt='\n'.join(L);print(txt)
    if a.md:Path(a.md).write_text(txt+'\n')
    if a.png:plot(routes,a.png)

def plot(routes,fn):
    """SVG (stdlib only) -> PNG via rsvg-convert. Left: success rate per route with 95% Wilson whiskers. Right: LLM input
    tokens per episode (log). Blue = layered framework routes, orange = react_move (the LLM drives the arm)."""
    import random,subprocess;random.seed(0)
    INK,INK2,GRID,BG='#0b0b0b','#52514e','#e4e3df','#fcfcfb';C_FW,C_RE='#2a78d6','#eb6834'
    col=lambda l:C_RE if 'react' in l else C_FW
    W,H=1100,440;o=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="Helvetica, Arial, PingFang SC, sans-serif"><rect width="{W}" height="{H}" fill="{BG}"/>']
    T=lambda x,y,t,sz=12,c=INK,a='middle',w='normal':o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{sz}" fill="{c}" text-anchor="{a}" font-weight="{w}">{t}</text>')
    L=lambda x1,y1,x2,y2,c=GRID,w=1:o.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-width="{w}"/>')
    # left panel
    x0,x1,y0,y1=70,620,360,70;Y=lambda v:y0-(y0-y1)*v/100
    T(x0,34,'valve_turn 成功率（--hard 0.6，留出种子，the compute host，95% Wilson）',14,INK,'start','bold')
    for v in range(0,101,20):L(x0,Y(v),x1,Y(v));T(x0-8,Y(v)+4,f'{v}%',11,INK2,'end')
    n=len(routes);bw=(x1-x0)/n
    for i,(l,R) in enumerate(routes):
        k=sum(r['ok'] for r in R.values());m=len(R);lo,hi=wilson(k,m);p=k/m;cx=x0+bw*(i+0.5)
        h=max(y0-Y(p*100),2);o.append(f'<rect x="{cx-bw*0.3:.1f}" y="{y0-h:.1f}" width="{bw*0.6:.1f}" height="{h:.1f}" rx="4" fill="{col(l)}"/>')
        L(cx,Y(lo*100),cx,Y(hi*100),INK2,1.4);L(cx-6,Y(lo*100),cx+6,Y(lo*100),INK2,1.4);L(cx-6,Y(hi*100),cx+6,Y(hi*100),INK2,1.4)
        T(cx,Y(hi*100)-8,f'{k}/{m}',12,INK,'middle','bold')
        T(cx,y0+18,l,12,INK);T(cx,y0+34,f'误报 {sum(r["claim"] and not r["ok"] for r in R.values())}',11,INK2)
    L(x0,y0,x1,y0,INK2)
    o.append(f'<rect x="{x0}" y="{H-30}" width="12" height="12" rx="2" fill="{C_FW}"/>');T(x0+18,H-20,'分层框架（技能 + 记忆 / 世界模型 / LLM 规划）',11,INK2,'start')
    o.append(f'<rect x="{x0+300}" y="{H-30}" width="12" height="12" rx="2" fill="{C_RE}"/>');T(x0+318,H-20,'react_move：LLM 直接控制（move_robot + done）',11,INK2,'start')
    # right panel (log scale)
    llm=[(l,R) for l,R in routes if any(r.get('llm_in') for r in R.values())]
    a0,a1=700,1060;lo_,hi_=1.0,10000.0;YL=lambda v:y0-(y0-y1)*(math.log10(max(v,lo_))-math.log10(lo_))/(math.log10(hi_)-math.log10(lo_))
    T(a0,34,'每局 LLM 输入 token（千，对数轴）',14,INK,'start','bold')
    for v,t in ((1,'1k'),(10,'10k'),(100,'100k'),(1000,'1M'),(10000,'10M')):L(a0,YL(v),a1,YL(v));T(a0-8,YL(v)+4,t,11,INK2,'end')
    bw2=(a1-a0)/max(1,len(llm))
    for i,(l,R) in enumerate(llm):
        v=sorted(r.get('llm_in',0)/1000 for r in R.values() if r.get('llm_in'));cx=a0+bw2*(i+0.5)
        for x in v:o.append(f'<circle cx="{cx+random.uniform(-bw2*0.18,bw2*0.18):.1f}" cy="{YL(x):.1f}" r="4" fill="{col(l)}" stroke="{BG}" stroke-width="1.5"/>')
        md=v[len(v)//2];L(cx-bw2*0.3,YL(md),cx+bw2*0.3,YL(md),INK,2.5);T(cx+bw2*0.32,YL(md)+4,f'中位 {md:.0f}k',11,INK,'start')
        T(cx,y0+18,l,12,INK);T(cx,y0+34,f'合计 {sum(v)/1000:.2f}M',11,INK2)
    L(a0,y0,a1,y0,INK2)
    o.append('</svg>');sv=fn.rsplit('.',1)[0]+'.svg';open(sv,'w').write('\n'.join(o))
    subprocess.run(['rsvg-convert','-z','1.6','-o',fn,sv],check=True);print('wrote',fn,sv)
if __name__=='__main__':main()
