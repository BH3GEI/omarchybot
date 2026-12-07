"""推动作三任务（门/杯子/按钮）的配对比较：同任务、同路径、同种子。用法：python pcmp.py 旧目录 新目录 [旧目录 新目录 ...]"""
import json,sys,math,collections
def L(d):return {(r['task'],r['path'],r['seed']):r for r in map(json.loads,open(d+'/rows.jsonl')) if r['task'] in ('door_push','cup_push','button_press')}
def mcnemar(b,c):
    n=b+c;return 1.0 if n==0 else min(1.0,2*sum(math.comb(n,i) for i in range(min(b,c)+1))/2**n)
fc=lambda r:bool(r.get('claim') and not r['ok'])
for A,B in zip(sys.argv[1::2],sys.argv[2::2]):
    a,b=L(A),L(B);keys=sorted(set(a)&set(b));print(f'== {B} vs {A}: {len(keys)} paired episodes')
    g=collections.defaultdict(lambda:[0]*6)
    for k in keys:
        for kk in ((k[0],k[1]),('ALL','all')):
            ra,rb=a[k],b[k];v=g[kk];v[0]+=ra['ok'];v[1]+=rb['ok'];v[2]+=fc(ra);v[3]+=fc(rb);v[4]+=bool(rb['ok'] and not ra['ok']);v[5]+=bool(ra['ok'] and not rb['ok'])
    for kk,v in sorted(g.items()):print(f'  {kk[0]:13s} {kk[1]:7s} old {v[0]:2d} new {v[1]:2d} (better {v[4]}, worse {v[5]}, McNemar p={mcnemar(v[4],v[5]):.3g}) | false claims old {v[2]} new {v[3]}')
