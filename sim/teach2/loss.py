"""loss.py EPISODES.jsonl [...] : where the turn ratchet loses angle, from gen.py episodes (pure text, no simulation).
Per re-grasp cycle (twin truth): arc = true gain while the arc is driven (vs the commanded degrees); release->look = change
from the end of the arc to the look (released: creep); look->grasp = change from the look until the next grasp has
closed (creep + the insert pushing the lever back). Rates in deg/s use sim time."""
import sys,json
import statistics as stt
C=[]   # one dict per cycle
for f in sys.argv[1:]:
    for l in open(f):
        e=json.loads(l)
        if 'ev' not in e:continue
        ev=e['ev'];tl=e['turn_log'];y0=[x[0] for x in e['looks'] if x[1]==0]
        if len(y0)!=len(tl):continue
        arcs=[x for x in ev if x['ev']=='arc'];gr=[x for x in ev if x['ev']=='grasp']
        for j in range(1,len(tl)):
            k=tl[j]['k'];t=tl[j]['t']
            a=[x for x in arcs if x['t']<=t];g0=[x for x in gr if x['t']<=(a[-1]['t'] if a else -1)];g1=[x for x in gr if x['t']>t]
            if not a or not g0:continue
            a=a[-1];g0=g0[-1];cmd=tl[j]['cnt']-(tl[j-1]['cnt'] if j>1 else 0.0)
            c=dict(seed=e['seed'],k=k,cmd=cmd,arc=a['y']-g0['y'],start=g0['y'],rel=y0[j]-a['y'],rel_s=t-a['t'])
            if g1:c.update(gl=g1[0]['y']-y0[j],gl_s=g1[0]['t']-t)
            C.append(c)
def m(v):return f'{stt.mean(v):+.2f} (sd {stt.pstdev(v):.2f}, n {len(v)})' if v else '-'
print(f'{len(C)} cycles, {len({c["seed"] for c in C})} seeds')
for name,sel in (('all',lambda c:True),('start <30',lambda c:c['start']<30),('30-60',lambda c:30<=c['start']<60),('60-80',lambda c:60<=c['start']<80),('80+',lambda c:c['start']>=80)):
    S=[c for c in C if sel(c)]
    if not S:continue
    G=[c for c in S if 'gl' in c]
    print(f'{name:10s} commanded {m([c["cmd"] for c in S])}  arc true {m([c["arc"] for c in S])}  '
          f'release->look {m([c["rel"] for c in S])} in {stt.mean([c["rel_s"] for c in S]):.1f} s  '
          f'look->grasp {m([c["gl"] for c in G])} in {(stt.mean([c["gl_s"] for c in G]) if G else 0):.1f} s')
