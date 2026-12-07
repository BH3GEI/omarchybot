"""rows where the true-particle imagination and the twin disagree, with both failure stages"""
import json,sys,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import taskdef
from calib_report import stage
R=[json.loads(l) for l in open(sys.argv[1])];C=collections.Counter()
for r in R:
    tp=r['tp'];tpos=(tp['deg'] or 0)>=taskdef.ROTATE_MIN_DEG;rpos=r['real_deg']>=taskdef.ROTATE_MIN_DEG
    if tpos==rpos:continue
    te=(str(tp['err'])+' '+str(tp['stage'] or '')).strip() if tp['err'] else None
    rs=stage(r['real_err'],r['real_ev']);ts=stage(te,tp['ev'])
    C[('TP+ twin:' if tpos else 'TP- tp:')+(rs if tpos else ts).split('(')[0]]+=1
    v=r['variant'];print(r['seed'],v['approach'],v['base_dx'],v['offset'],'| TP',tp['deg'],ts[:45],'| REAL',r['real_deg'],rs[:55])
for k,n in C.most_common():print(n,k)
