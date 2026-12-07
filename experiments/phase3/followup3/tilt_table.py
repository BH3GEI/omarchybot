"""closing-axis tilt (robot's own grasp_geom output, from the grasp log line) vs grasp result, from diag traces"""
import json,re,collections,sys
for fn in sys.argv[1:]:
    T=collections.Counter()
    for l in open(fn):
        r=json.loads(l);tr=r['trace']
        for g in sorted(set(t['g'] for t in tr if t['g']>0)):
            G=[t for t in tr if t['g']==g];st=[t for t in G if t['ev']=='grasp'];lg=[t['s'] for t in G if t['ev']=='log' and t['s'].startswith('grasp')];en=[t for t in G if t['ev']=='grasp_end']
            if not lg or not en:continue
            cz=float(re.search(r'close=\[([^\]]*)\]',lg[0]).group(1).split(',')[2])
            T[('first-look grasp' if st[0]['observe'] else 're-grasp','tilted' if abs(cz)>0.6 else 'level',en[0]['res'])]+=1
    print(fn.split('/')[-1]);[print('  ',k,v) for k,v in sorted(T.items())]
