"""twin-ink2 report (reads rows / stress logs only, no simulation).
    python3 report.py --runs 'Inkling-LLM:llm=a.jsonl,b.jsonl' 'Kimi-LLM:llm=..' 'memory:memory=..' ... \
                      [--par 'Inkling 并发8:llm=..'] [--stress stress.jsonl] --md table.md --png1 success.png --png2 latency.png
Table: success, 95% Wilson, false claims, LLM calls / tokens per episode, per-decision latency p50/p90, wall per episode.
Paired: exact McNemar on the seeds both runs share."""
import json,math,argparse,subprocess,random
from pathlib import Path
def wilson(k,n,z=1.96):
    if n==0:return (float('nan'),)*2
    p=k/n;d=1+z*z/n;c=(p+z*z/(2*n))/d;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d;return (max(0.0,c-h),min(1.0,c+h))
def mcnemar(b,c):n=b+c;return 1.0 if n==0 else min(1.0,2*sum(math.comb(n,i)*0.5**n for i in range(min(b,c)+1)))
def q(x,p):
    if not x:return float('nan')
    x=sorted(x);i=(len(x)-1)*p;lo=int(i);return x[lo]+(x[min(lo+1,len(x)-1)]-x[lo])*(i-lo)
def load(spec):
    lab,rest=spec.split(':',1);path,_,fs=rest.partition('=');R={}
    for f in fs.split(','):
        for l in open(f):
            r=json.loads(l)
            if r['path']==path:R[r['seed']]=r
    return lab,R
def calls_s(R):return [c for r in R.values() for c in (r.get('llm_call_s') or [])]

def queue_s(R):return [c for r in R.values() for c in (r.get('llm_queue_s') or [])]
def hour_table(routes,stress):
    """Inkling calls by hour (PST): end-to-end vs server queue"""
    import time as _t;B={}
    for lab,R in routes:
        if 'Inkling' not in lab:continue
        for r in R.values():
            for t0,e,qq in zip(r.get('llm_t0') or [],r.get('llm_call_s') or [],r.get('llm_queue_s') or []):B.setdefault(_t.strftime('%m-%d %H:00',_t.localtime(t0)),[]).append((e,qq,'局内'))
    for r in stress or []:
        if r['status']==200 and r.get('t0'):B.setdefault(_t.strftime('%m-%d %H:00',_t.localtime(r['t0'])),[]).append((r['s'],r.get('queue_s') or 0,f"压测{r['level']}路"))
    L=['| 时段（PST） | 调用数 | 来源 | 端到端 s p50 / p90 | 服务端排队 s p50 / p90 | 排队外（推理+网络）s p50 |','|---|---|---|---|---|---|']
    for h in sorted(B):
        x=B[h];e=[a for a,_,_ in x];qq=[b for _,b,_ in x];src=','.join(sorted({c for _,_,c in x}))
        L.append(f'| {h} | {len(x)} | {src} | {q(e,.5):.1f} / {q(e,.9):.1f} | {q(qq,.5):.1f} / {q(qq,.9):.1f} | {q([a-b for a,b,_ in x],.5):.1f} |')
    return L
def table(routes):
    L=['| 路线 | n | 成功 | 95% 区间 | 误报 | LLM 调用/局 | token/局（入+出） | 每次决策端到端 s p50 / p90 | 其中服务端排队 s p50 / p90 | 墙钟 s/局 p50 |','|---|---|---|---|---|---|---|---|---|---|']
    for lab,R in routes:
        rs=list(R.values());n=len(rs);k=sum(r['ok'] for r in rs);lo,hi=wilson(k,n);fc=sum(r['claim'] and not r['ok'] for r in rs)
        calls=sum(r.get('llm_ok',0) for r in rs)/n;tok=sum(r.get('llm_in',0)+r.get('llm_out',0) for r in rs)/n;cs=calls_s(R)
        lat=f"{q(cs,.5):.1f} / {q(cs,.9):.1f}" if cs else '—';qs=queue_s(R);ql=f"{q(qs,.5):.1f} / {q(qs,.9):.1f}" if qs else '—'
        L.append(f"| {lab} | {n} | {k} ({k/n*100:.0f}%) | [{lo*100:.0f}, {hi*100:.0f}]% | {fc} | {calls:.2f} | {tok/1000:.1f}k | {lat} | {ql} | {q([r['wall_s'] or 0 for r in rs],.5):.0f} |")
    return L
def paired(routes,first):
    L=[]
    A=dict(routes)[first]
    for lb,B in routes:
        if lb==first:continue
        S=sorted(set(A)&set(B));b=sum(A[s]['ok'] and not B[s]['ok'] for s in S);c=sum(B[s]['ok'] and not A[s]['ok'] for s in S)
        L.append(f'- {first} vs {lb}（{len(S)} 种子）：{sum(A[s]["ok"] for s in S)} vs {sum(B[s]["ok"] for s in S)}，只 {first} 成功 {b}、只 {lb} 成功 {c}，p={mcnemar(b,c):.2g}')
    return L
def stress_table(f):
    R=[json.loads(l) for l in open(f)];lv=sorted({r['level'] for r in R});L=['| 并发路数 | 请求 | HTTP 200 | 429/5xx/其他 | 端到端 s p50 / p90 / max | 服务端排队 s p50 / p90 | 计划与原计划一致 |','|---|---|---|---|---|---|---|']
    for v in lv:
        x=[r for r in R if r['level']==v];ok=[r for r in x if r['status']==200];s=[r['s'] for r in ok];qs=[r.get('queue_s') or 0 for r in ok]
        bad=len(x)-len(ok);m=sum(bool(r.get('match')) for r in ok)
        L.append(f"| {v} | {len(x)} | {len(ok)} | {bad} | {q(s,.5):.1f} / {q(s,.9):.1f} / {max(s) if s else float('nan'):.1f} | {q(qs,.5):.1f} / {q(qs,.9):.1f} | {m}/{len(ok)} |")
    return L,R

INK,INK2,GRID,BG='#0b0b0b','#52514e','#e4e3df','#fcfcfb'
COL={'Inkling':'#2a78d6','Kimi':'#eb6834','other':'#8a8984'}
def colour(l):return COL['Inkling'] if 'Inkling' in l else COL['Kimi'] if 'Kimi' in l else COL['other']
def svg(W,H):
    o=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="Helvetica, Arial, PingFang SC, sans-serif"><rect width="{W}" height="{H}" fill="{BG}"/>']
    T=lambda x,y,t,sz=12,c=INK,a='middle',w='normal':o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{sz}" fill="{c}" text-anchor="{a}" font-weight="{w}">{t}</text>')
    L=lambda x1,y1,x2,y2,c=GRID,w=1:o.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-width="{w}"/>')
    return o,T,L
def save(o,fn):
    o.append('</svg>');sv=fn.rsplit('.',1)[0]+'.svg';open(sv,'w').write('\n'.join(o));subprocess.run(['rsvg-convert','-z','1.6','-o',fn,sv],check=True)
def plot_success(routes,fn):
    W,H=760,420;o,T,L=svg(W,H);x0,x1,y0,y1=70,W-30,340,70;Y=lambda v:y0-(y0-y1)*v/100
    T(x0,34,'valve_turn 成功率（--hard 0.6，留出种子 1000–1079，95% Wilson 区间）',14,INK,'start','bold')
    for v in range(0,101,20):L(x0,Y(v),x1,Y(v));T(x0-8,Y(v)+4,f'{v}%',11,INK2,'end')
    bw=(x1-x0)/len(routes)
    for i,(l,R) in enumerate(routes):
        k=sum(r['ok'] for r in R.values());m=len(R);lo,hi=wilson(k,m);cx=x0+bw*(i+.5);h=max(y0-Y(k/m*100),2)
        o.append(f'<rect x="{cx-bw*.3:.1f}" y="{y0-h:.1f}" width="{bw*.6:.1f}" height="{h:.1f}" rx="4" fill="{colour(l)}"/>')
        L(cx,Y(lo*100),cx,Y(hi*100),INK2,1.4);L(cx-6,Y(lo*100),cx+6,Y(lo*100),INK2,1.4);L(cx-6,Y(hi*100),cx+6,Y(hi*100),INK2,1.4)
        T(cx,Y(hi*100)-8,f'{k}/{m}',12,INK,'middle','bold');T(cx,y0+18,l,12,INK);T(cx,y0+34,f'误报 {sum(r["claim"] and not r["ok"] for r in R.values())}',11,INK2)
    L(x0,y0,x1,y0,INK2);save(o,fn)
def plot_latency(groups,stress,fn):
    """left: per-decision wall s (log axis) per route, dots + p50/p90 ticks; right: relay replay p50/p90 vs concurrency"""
    random.seed(0);W,H=1100,420;o,T,L=svg(W,H);y0,y1=340,70
    a0,a1=80,600;lo_,hi_=1,600;YL=lambda v:y0-(y0-y1)*(math.log10(min(max(v,lo_),hi_))-math.log10(lo_))/(math.log10(hi_)-math.log10(lo_))
    T(a0-50,34,'每次 LLM 决策耗时（端到端，秒，对数轴）',14,INK,'start','bold')
    for v in (1,3,10,30,100,300):L(a0,YL(v),a1,YL(v));T(a0-8,YL(v)+4,str(v),11,INK2,'end')
    bw=(a1-a0)/len(groups)
    for i,(l,xs) in enumerate(groups):
        cx=a0+bw*(i+.5)
        for x in xs:o.append(f'<circle cx="{cx+random.uniform(-bw*.2,bw*.2):.1f}" cy="{YL(x):.1f}" r="3.2" fill="{colour(l)}" fill-opacity="0.7"/>')
        for p,w in ((.5,2.5),(.9,1.2)):v=q(xs,p);L(cx-bw*.3,YL(v),cx+bw*.3,YL(v),INK,w)
        T(cx+bw*.32,YL(q(xs,.5))+4,f'p50 {q(xs,.5):.0f}',11,INK,'start');T(cx+bw*.32,YL(q(xs,.9))+4,f'p90 {q(xs,.9):.0f}',10,INK2,'start')
        for k,t in enumerate(l.split('|')):T(cx,y0+18+14*k,t,12 if k==0 else 11,INK if k==0 else INK2)
    L(a0,y0,a1,y0,INK2)
    if stress:
        b0,b1=700,1060;lv=sorted({r['level'] for r in stress});X=lambda k:b0+(b1-b0)*k/max(1,len(lv)-1)
        ok=[r for r in stress if r['status']==200];mx=max([r['s'] for r in ok]+[10]);top=10*math.ceil(mx*1.1/10);Yv=lambda v:y0-(y0-y1)*v/top
        T(b0-40,34,'relay 并发压测：端到端 s（实线 p50，虚线 p90）',14,INK,'start','bold')
        for v in range(0,top+1,max(10,top//5//10*10)):L(b0,Yv(v),b1,Yv(v));T(b0-8,Yv(v)+4,str(v),11,INK2,'end')
        for p,dash in ((.5,''),(.9,' stroke-dasharray="5 4"')):
            pts=[(X(k),Yv(q([r['s'] for r in ok if r['level']==v],p))) for k,v in enumerate(lv)]
            o.append(f'<polyline fill="none" stroke="{COL["Inkling"]}" stroke-width="2.2"{dash} points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in pts)}"/>')
            for x,y in pts:o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{COL["Inkling"]}"/>')
        for k,v in enumerate(lv):
            n=sum(r['level']==v for r in stress);e=sum(r['level']==v and r['status']!=200 for r in stress)
            T(X(k),y0+18,f'{v} 路',12,INK);T(X(k),y0+34,f'错误 {e}/{n}',11,INK2)
        L(b0,y0,b1,y0,INK2)
    save(o,fn)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--runs',nargs='+',required=True);ap.add_argument('--par',nargs='*',default=[]);ap.add_argument('--stress')
    ap.add_argument('--md');ap.add_argument('--png1');ap.add_argument('--png2')
    a=ap.parse_args();routes=[load(s) for s in a.runs];par=[load(s) for s in a.par]
    L=table(routes+par)+['','配对（同种子，McNemar 精确）：']+paired(routes+par,routes[0][0])
    st=None
    if a.stress:sl,st=stress_table(a.stress);L+=['','relay 并发压测（重放真实规划请求，每路一个独立会话）：']+sl
    L+=['','Inkling 调用按时段（端到端与服务端排队分开）：']+hour_table(routes+par,st)
    txt='\n'.join(L);print(txt)
    if a.md:Path(a.md).write_text(txt+'\n')
    if a.png1:plot_success(routes,a.png1)
    if a.png2:plot_latency([(l,calls_s(R)) for l,R in routes+par if calls_s(R)],st,a.png2)
