"""Per-cell summary of suite runs: success, failure kinds, imagination / critic time per episode, per-seed outcome string.

    python3 tools_critic/cells.py evalsuite/out/critic_base_wm evalsuite/out/critic_k0 ...   (stdlib only)"""
import sys,json
from collections import Counter
for d in sys.argv[1:]:
    R=[json.loads(l) for l in open(d+'/rows.jsonl')]
    for p in sorted({r['path'] for r in R}):
        S=sorted([r for r in R if r['path']==p],key=lambda r:r['seed']);n=len(S)
        m=lambda k:sum((r.get(k) or 0) for r in S)/n
        print(f"{d.rstrip('/').split('/')[-1]:18s} {p:6s} {sum(r['ok'] for r in S):2d}/{n:<2d} wm_s {m('wm_s'):6.1f}  critic_s {m('critic_s'):.3f}  wall {m('wall_s'):5.0f} s  attempts {m('n_attempts'):.2f}  "
              +str(dict(Counter(r['failure'] for r in S if not r['ok']))))
        print(f"{'':25s} seeds {S[0]['seed']}..{S[-1]['seed']}: "+''.join('1' if r['ok'] else '.' for r in S))
