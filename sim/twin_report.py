"""twin_report.py [HOME]: per-episode outcome of a twin run against its ground truth.
For each episode: version, how it ended, the planner's own label, j6 at 'closed', and from twin_truth.jsonl at the
'closed' frame: held (both fingers on the handle), what each finger touched, lowest fingertip height above the
handle's top face, pipe tilt."""
import sys, json, glob
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
home = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent / 'out' / 'newbot') / 'dora-loop'
T = [json.loads(l) for l in open(home / 'twin_truth.jsonl')]; tt = np.array([r['t'] for r in T])
rows = []
for p in sorted(glob.glob(str(home / 'episodes' / 'A' / '*' / 'ep_*.npz'))):
    z = np.load(p, allow_pickle=True); meta = json.loads(str(z['meta'])); lab = json.loads(str(z['label']))
    names = json.loads(str(z['key_names'])); info = json.loads(str(z['key_info']))
    r = dict(ep=Path(p).stem, version=meta.get('version'), end=lab.get('failure') or lab.get('outcome'), label=lab.get('outcome'))
    if 'closed' in names:
        k = info[names.index('closed')]; tc = float(k['t']); r['j6'] = k['joints']['6']
        near = [T[i] for i in np.nonzero(np.abs(tt - tc) <= 0.5)[0]]
        if near:
            m = near[len(near) // 2]; top = m['handle_center'][2] + 0.004
            r.update(held=sum(x['held'] for x in near) * 2 > len(near), touch=m['jaw_contacts'],
                     tip_above_cm=round((min(t[2] for t in m['tips']) - top) * 100, 1), tilt=m['prop_tilt_deg'])
    rows.append(r)
for r in rows: print(json.dumps(r, ensure_ascii=False))
by = defaultdict(list)
for r in rows: by[r['version']].append(r)
print()
for v, rs in sorted(by.items()):
    c = [r for r in rs if 'held' in r]
    print(v, 'episodes', len(rs), 'closes', len(c), 'held', sum(r['held'] for r in c), 'ends', dict(Counter(r['end'] for r in rs)),
          'tip_above_cm median', np.median([r['tip_above_cm'] for r in c]) if c else None)
