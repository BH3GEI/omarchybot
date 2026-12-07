"""hard_report.py RUN [RUN ...] : one line per (run, path): success, mean/median true valve angle, failure types, and,
for runs with difficulty axes, success in the lower vs upper half of each axis' drawn severity (does the axis bite?).
Pure json reading (no simulation): fine to run anywhere."""
import sys,json
from pathlib import Path
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import suite

def sev(ax,v):
    """scalar severity of a drawn axis value (0 = v1)"""
    if ax in('friction','joint'):return v
    if ax=='lever':return abs(v['len']-0.064)/0.036+abs(v['thick']-0.008)/0.006
    if ax=='reach':return abs(v['dx'])+abs(v['dy'])+abs(v['dz'])
    if ax=='clutter':return v['n']
    if ax=='camera':return v['a']
    return 0

def report(runs):
    for run in runs:
        rows=[json.loads(l) for l in (Path(run)/'rows.jsonl').read_text().splitlines()]
        by=defaultdict(list)
        for r in rows:by[r['path']].append(r)
        for p,rs in sorted(by.items()):
            n=len(rs);k=sum(r['ok'] for r in rs);lo,hi=suite.wilson(k,n);deg=sorted(r['info'].get('valve_deg',0) for r in rs)
            f=Counter(r['failure'] for r in rs if not r['ok'])
            line=f"{Path(run).name:28s} {p:7s} {k:3d}/{n:<3d} {100*k/n:4.0f}% [{100*lo:3.0f},{100*hi:3.0f}]  deg mean {sum(deg)/n:5.1f} med {deg[n//2]:5.1f}  false {sum(r['claim'] and not r['ok'] for r in rs)}  {dict(f.most_common())}"
            axes=sorted({a for r in rs for a in r.get('hard',{})})
            for a in axes:
                v=sorted(rs,key=lambda r:sev(a,r['hard'][a]));h=len(v)//2
                if h:line+=f"\n{'':37s}{a}: low half {sum(r['ok'] for r in v[:h])}/{h}, high half {sum(r['ok'] for r in v[h:])}/{len(v)-h}"
            print(line)
if __name__=='__main__':report(sys.argv[1:])
