"""print, per diag episode, the first attempt's grasp calls: result, stage, servo log, valve motion and contacts per command"""
import sys,json,sys
sys.path.insert(0,'phase3/followup3');from classify import classify
for fn in sys.argv[1:]:
    for l in open(fn):
        r=json.loads(l)
        if not r['attempts']:print(r['seed'],'CRASH',r.get('crash'));continue
        cat='clean' if r.get('clean_ok') else classify(r)
        if cat=='clean' and '-a' not in sys.argv:continue
        print(f"\n## {r['seed']} truth {r['truth_deg']} {cat} attempts {[(a.get('approach'),a.get('err'),a.get('held')) for a in r['attempts']]}")
        for t in r['trace']:
            if t['g']>3:break
            if t['ev']=='cmd' and not t['label'].startswith(('insert','approach','servo','pregrasp','turn')):continue
            print('   ',{k:v for k,v in t.items() if k not in('g',)})
