"""Analysis only: is the eye-in-hand servo's first correction (a non-contact robot signal, before the insert) larger
under the fitted joint error than under random error? Side approach, 1 attempt, training/val seeds only."""
import sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path[:0]=[str(HERE),str(HERE.parent)]
import numpy as np
def work(a):
    seed,err=a
    import warnings;warnings.filterwarnings('ignore');sys.path[:0]=[str(HERE),str(HERE.parent)]
    import kp as K,episode2 as E2
    r=E2.run_episode(K.ProposalKeypointNet(np.load(HERE.parent/'weights'/'kpnet_proposal.npy')),seed,err,attempts=1,approach_override='side')
    return dict(seed=seed,error=err,servo7_first_mm=r['servo7_first_mm'],err=r['attempts'][0].get('err') if r['attempts'] else None,held=r['held'],truth=r['truth_deg'])
if __name__=='__main__':
    import concurrent.futures,multiprocessing as mp
    jobs=[(s,'random') for s in range(2000,2012)]+[(s,'fitted') for s in range(2000,2012)]
    with concurrent.futures.ProcessPoolExecutor(6,mp_context=mp.get_context('spawn')) as pool:
        rs=list(pool.map(work,jobs))
    fn=HERE.parent/'out'/'eval'/'fu_probe_servo.jsonl';open(fn,'w').write(''.join(json.dumps(r)+'\n' for r in rs))
    for r in rs:print(r)
