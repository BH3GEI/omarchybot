"""print the ES learning curve: python curve.py out/train/<tag>/log.jsonl"""
import sys,json
for l in open(sys.argv[1]):
    r=json.loads(l)
    if r['kind']=='val':
        px=[p for p in r['px'] if p];import statistics as st
        print(f"VAL gen {r['gen']:3d} reward {r['reward']:.3f} success {r['success']:.2f} deg {r['deg']:5.1f} check {r['check']:.2f} median px err root/tip {st.median(p[0] for p in px):.0f}/{st.median(p[1] for p in px):.0f}")
    else:print(f"    gen {r['gen']:3d} reward {r['reward']:.3f} max {r['reward_max']:.2f} success {r['success']:.2f} deg {r['deg']:5.1f} check {r['check']:.2f} wall {r['wall']}")
