"""IK tolerance study: ticks produced with early-exit threshold tol vs the never-exit reference, on random reachable targets taken from the poses
the harness uses (random q in the joint box), both pitch modes; also count FK calls"""
import os,sys,numpy as np,time
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__))+'/..']
os.environ['DORA_NO_MEMO']='1'
import kin
arm=kin.Arm(kin.CAL['B'],'B');raw0={str(i):int(arm.mid[str(i)]) for i in range(1,7)}
rng=np.random.default_rng(5);cases=[]
for i in range(150):
    q=rng.uniform(kin.Q_MIN,kin.Q_MAX);p=kin.CHAIN.forward(q+arm.delta)[0];cases.append((p,None if i%2 else 0.8))
n=[0];ofb=kin.forward_batch
def fb(c,Q):n[0]+=1;return ofb(c,Q)
kin.forward_batch=fb
def run():
    out=[];n[0]=0;t=time.process_time()
    for p,pt in cases:
        try:out.append(arm.ik(p,raw0,pt))
        except ValueError:out.append(None)
    return out,n[0],time.process_time()-t
kin.EARLY_EXIT=False;ref,nf,tt=run();print('ref (no early exit) FK calls',nf,'cpu',round(tt,2),'ok',sum(r is not None for r in ref))
kin.EARLY_EXIT=True
for tol in (1e-10,1e-9,1e-8,1e-7,1e-6,1e-5):
    kin.IK_TOL=tol;o,nf,tt=run();d=sum(a!=b for a,b in zip(ref,o));mx=max([max(abs(a[k]-b[k]) for k in a) for a,b in zip(ref,o) if a and b and set(a)==set(b)] or [0])
    print(f'tol {tol:g}: FK calls {nf}, cpu {tt:.2f}s, results differing {d}/{len(cases)}, max tick diff {mx}, solved {sum(r is not None for r in o)}')
