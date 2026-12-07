"""wall-time profile of one episode (training seed) -> top cumulative functions"""
import sys,json,cProfile,pstats
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path[:0]=[str(HERE),str(HERE.parent/'followup2'),str(HERE.parent),str(HERE.parent/'followup')]
import numpy as np,kp as K,approach as A,importlib
seed=int(sys.argv[1]);ep=importlib.import_module(sys.argv[2]);kw=json.loads(sys.argv[3])
net=K.ProposalKeypointNet(np.load(HERE.parent/'weights'/'kpnet_proposal.npy'));pol=A.ApproachPolicy(np.load(HERE.parent/'weights'/'approach_policy_ap2.npy'))
thr=json.load(open(HERE.parent/'weights'/'servo_abort_threshold.json'))['threshold_mm']
pr=cProfile.Profile();pr.enable();r=ep.run_episode(net,seed,'random',attempts=3,policy=pol,servo_abort_mm=thr,**kw);pr.disable()
print('wall',r['wall_s'],'truth',r['truth_deg'])
st=pstats.Stats(pr);st.sort_stats("cumulative").print_callers(r"motion.py:16\(solve\)")
