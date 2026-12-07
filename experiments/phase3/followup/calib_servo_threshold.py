"""Pick the servo-shift abort threshold from TRAINING episodes only: domain-randomised joint error (sd 0.09, as ap2),
seeds 50000-50047, side approach, 1 attempt. Label = the robot's OWN outcome signal: did the side grasp end
blocked/stalled/unreachable without the gripper ever holding (bad) or not. Threshold t = the cut on the first 7 cm
servo correction that best separates the two (abort side if shift > t). No ground truth, no fitted delta.
Writes out/eval/fu_calib_servo.jsonl and weights/servo_abort_threshold.json."""
import sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path[:0]=[str(HERE),str(HERE.parent)]
import numpy as np
def work(seed):
    import warnings;warnings.filterwarnings('ignore');sys.path[:0]=[str(HERE),str(HERE.parent)]
    import kp as K,episode2 as E2,train_approach as T
    r=E2.run_episode(K.ProposalKeypointNet(np.load(HERE.parent/'weights'/'kpnet_proposal.npy')),seed,'random',attempts=1,approach_override='side',delta=T.sample_delta(seed,0.09))
    a=(r['attempts'] or [{}])[0];bad=(not r['held']) and (a.get('err') or '').split(' ')[0] in E2.NOHOLD_FAIL
    return dict(seed=seed,servo7_first_mm=r['servo7_first_mm'],err=a.get('err'),held=r['held'],bad=bool(bad))
if __name__=='__main__':
    import concurrent.futures,multiprocessing as mp
    with concurrent.futures.ProcessPoolExecutor(6,mp_context=mp.get_context('spawn')) as pool:rs=list(pool.map(work,range(50000,50048)))
    open(HERE.parent/'out'/'eval'/'fu_calib_servo.jsonl','w').write(''.join(json.dumps(r)+'\n' for r in rs))
    rs=[r for r in rs if r['servo7_first_mm'] is not None]
    best=None
    for t in sorted({r['servo7_first_mm'] for r in rs}):
        acc=sum((r['servo7_first_mm']>t)==r['bad'] for r in rs)
        if best is None or acc>best[0]:best=(acc,t)
    for r in sorted(rs,key=lambda r:r['servo7_first_mm']):print(r)
    print('threshold',best[1],'mm, agreement',best[0],'/',len(rs))
    json.dump(dict(threshold_mm=best[1],agree=best[0],n=len(rs),source='fu_calib_servo.jsonl'),open(HERE.parent/'weights'/'servo_abort_threshold.json','w'))
