"""tsum.py DIR|episodes.jsonl [...] : summary of gen.py runs (pure text). Per episode: final lever angle, skill error.
Per grasp (every final4 call): clamp ok = jaw stalled on the lever (holding) AND the gripper touches the lever;
gain = lever degrees between this grasp's close and the next grasp's start (or the episode end)."""
import sys,json,collections
from pathlib import Path
def load(p):
    p=Path(p);f=p/'episodes.jsonl' if p.is_dir() else p
    return [json.loads(l) for l in open(f) if l.strip()]
for arg in sys.argv[1:]:
    E=[e for e in load(arg) if 'grasps' in e];G=[];errs=collections.Counter()
    for e in E:
        errs[(e['err'] or {}).get('what','none')+('/'+e['err'].get('stage','').split()[0] if e['err'] and e['err'].get('stage') else '')]+=1
        gs=e['grasps']
        for i,g in enumerate(gs):
            nxt=gs[i+1].get('deg0') if i+1<len(gs) else e['deg']
            G.append(dict(g,gain=(nxt-g['deg']) if (nxt is not None and g.get('deg') is not None) else None,first=i==0))
    ok=[g for g in G if g.get('holding') and g.get('touch')];first=[g for g in G if g['first']]
    n=len(E);deg=[max(0,e['deg'] or 0) for e in E]
    gains=[g['gain'] for g in ok if g['gain'] is not None]
    push=[g['deg']-g['deg0'] for g in G if g.get('deg') is not None and g.get('deg0') is not None and not g['first']]
    print(f"{arg}: {n} episodes, mean deg {sum(deg)/max(n,1):.1f}, >=60: {sum(d>=60 for d in deg)}, >=70: {sum(d>=70 for d in deg)}, errors {dict(errs)}")
    print(f"   grasps {len(G)}: clamp ok {len(ok)} ({100*len(ok)/max(len(G),1):.0f}%), first grasps ok {sum(1 for g in first if g.get('holding') and g.get('touch'))}/{len(first)}, "
          f"holding-but-not-touching {sum(1 for g in G if g.get('holding') and not g.get('touch'))}, empty {sum(1 for g in G if not g.get('holding'))}, "
          f"steps mean {sum(g['k']+1 for g in G)/max(len(G),1):.1f}, gain/grasp mean {sum(gains)/max(len(gains),1):.1f} deg")
    if push:print(f"   re-grasps: lever moved by the insert+close mean {sum(push)/len(push):+.1f} deg, worst {min(push):+.1f}, pushed down >3 deg {sum(p<-3 for p in push)}/{len(push)}")
    T=[e.get('turned') for e in E if e.get('turned')]
    if T:
        import re;cm=[float(re.match(r'turned (\d+)',[x for x in t if x.startswith('turned')][-1]).group(1)) for t in T if any(x.startswith('turned') for x in t)]
        print(f"   commanded (accounted) turn at the end mean {sum(cm)/len(cm):.1f} deg vs true {sum(deg)/n:.1f}")
    ms=[e['ms'] for e in E if e.get('ms')]
    if ms:print(f"   estimate ms/step mean {sum(ms)/len(ms):.2f}")
