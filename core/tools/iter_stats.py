import os,sys,numpy as np,time
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__))+'/..']
import kin
rng=np.random.default_rng(1);arm=kin.Arm(kin.CAL['B'],'B');raw0={str(i):int(arm.mid[str(i)]) for i in range(1,7)}
cnt=[];orig=kin.forward_batch
n=[0]
def fb(c,Q):n[0]+=1;return orig(c,Q)
kin.forward_batch=fb
for pitch in (None,0.8):
    for i in range(40):
        q=rng.uniform(kin.Q_MIN,kin.Q_MAX);p=kin.CHAIN.forward(q+arm.delta)[0];n[0]=0;t=time.time()
        try:arm.ik(p,raw0,pitch);r='ok'
        except ValueError:r='ERR'
        cnt.append((pitch,r,n[0],round((time.time()-t)*1e3,1)))
import collections
for k in ((None,'ok'),(None,'ERR'),(0.8,'ok'),(0.8,'ERR')):
    v=[c for c in cnt if c[:2]==k];print(k,len(v),'fk calls mean',np.mean([c[2] for c in v]) if v else 0,'ms mean',np.mean([c[3] for c in v]) if v else 0)
