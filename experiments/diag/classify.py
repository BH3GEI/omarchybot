"""classify.py ARCS.jsonl [ROWS.jsonl] : partial_turn causes from arcs.py output (per path), split by difficulty-axis halves.
cause of an episode that did not reach the goal (the LAST attempt in the trace decides):
  slip      the turn budget ran out and the lever followed < 60% of the hand's arc (pads sliding over the lever)
  armlag    budget ran out, lever followed the hand, but the hand moved < 60% of the commanded arc (arm torque limit)
  smallarc  budget ran out with lever following the command (>=60%): arcs too short (IK edge) for the budget
  regrasp   a re-grasp failed (unreachable / lost) before the budget ran out
  dropped / blocked   the skill error of the last arc
  other"""
import sys,json,collections,math
A=[json.loads(l) for l in open(sys.argv[1])]
def axes(h):
    return dict(friction=h['friction'],lever_len=h['lever']['len'],lever_thick=h['lever']['thick'],reach=math.hypot(h['reach']['dx'],h['reach']['dy']),
                joint=h['joint'],camera=h['camera']['a'],clutter=h['clutter']['n'])
def cause(r):
    end=' '.join(r['end'])
    arcs=r['arcs']
    if 'dropped' in end.split('verify')[0][-400:] and "'what': 'dropped'" in end:return 'dropped'
    if "'what': 'blocked'" in end:return 'blocked'
    if 'regrasp at' in end:return 'regrasp'
    if 'no progress after re-grasp' in end:return 'regrasp'
    if not arcs:return 'other'
    c=sum(a['cmd'] for a in arcs);hp=sum(a['hpos'] for a in arcs);lv=sum(a['lev'] for a in arcs)
    if hp>0 and lv/hp<0.6:return 'slip'
    if c>0 and hp/c<0.6:return 'armlag'
    return 'smallarc'
out=collections.defaultdict(list)
for r in A:
    r['cause']=None if r['ok'] else cause(r)
    out[r['path']].append(r)
for p,R in out.items():
    F=[r for r in R if not r['ok']]
    print(f'== {p}: n={len(R)} ok={sum(r["ok"] for r in R)} fail={len(F)}  failure types:',dict(collections.Counter(r['failure'] for r in F)))
    pt=[r for r in F if r['failure']=='partial_turn']
    print('  partial_turn causes:',dict(collections.Counter(r['cause'] for r in pt)),' all fails:',dict(collections.Counter(r['cause'] for r in F)))
    # arc efficiency
    def eff(rs):
        c=sum(a['cmd'] for r in rs for a in r['arcs']);hp=sum(a['hpos'] for r in rs for a in r['arcs']);lv=sum(a['lev'] for r in rs for a in r['arcs']);n=sum(len(r['arcs']) for r in rs)
        return f'arcs {n} ({n/max(1,len(rs)):.1f}/ep)  cmd {c/max(1,n):.1f}°/arc  hand-pos {hp/max(c,1e-9):.2f}×cmd  lever {lv/max(hp,1e-9):.2f}×hand  lever/cmd {lv/max(c,1e-9):.2f}'
    print('  ok  :',eff([r for r in R if r['ok']]));print('  fail:',eff(F))
    ax=collections.defaultdict(list)
    for r in R:
        for k,v in axes(r['hard']).items():ax[k].append(v)
    print('  axis      low half: ok/n  partial(slip,armlag,small,regrasp)   | high half')
    for k,vs in ax.items():
        med=sorted(vs)[len(vs)//2]
        row=[]
        for lo in (True,False):
            S=[r for r in R if (axes(r['hard'])[k]<med)==lo]
            pc=collections.Counter(r['cause'] for r in S if r['failure']=='partial_turn')
            row.append(f'{sum(r["ok"] for r in S):2d}/{len(S):2d}  pt {sum(pc.values()):2d} ({pc["slip"]},{pc["armlag"]},{pc["smallarc"]},{pc["regrasp"]})')
        print(f'  {k:11s} {row[0]}   | {row[1]}   (median {med:.3g})')
    # friction bins: lever/hand ratio
    print('  friction bin: lever/hand per arc, hand/cmd')
    for lo,hi in ((0,0.2),(0.2,0.35),(0.35,0.5),(0.5,1.1)):
        S=[a for r in R if lo<=r['hard']['friction']<hi for a in r['arcs']]
        if S:print(f'   [{lo},{hi}) arcs {len(S)} lever/hand {sum(a["lev"] for a in S)/max(1e-9,sum(a["hpos"] for a in S)):.2f} hand/cmd {sum(a["hpos"] for a in S)/max(1e-9,sum(a["cmd"] for a in S)):.2f} gripfrc {sum(a["gfrc"][0] for a in S if a.get("gfrc"))/len(S):.2f} shoulder-lift sat {sum(a["sat"][1] for a in S if a.get("sat"))/len(S):.2f}')
json.dump([{k:r[k] for k in ('dir','seed','path','ok','failure','cause','deg')} for r in A],open(sys.argv[1].replace('.jsonl','_cause.json'),'w'))
