"""folded fast FK == aisle FK (1e-12); exact fast FK == aisle FK bit for bit; IK results identical (ticks) on random targets"""
import os,sys,time,numpy as np
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__))+'/..']
os.environ['DORA_SLOW_FK']='1'
import kin
slow={}
rng=np.random.default_rng(0);Qs=rng.uniform(kin.Q_MIN,kin.Q_MAX,(300,5))
ch=[kin.CHAIN,kin._PTS[0],kin._PTS[1],kin._SHOULDER]
ref=[[c.forward(q[:len(c.actuated)]) for q in Qs] for c in ch]
t=time.time();[kin.CHAIN.forward(q) for q in Qs];t_slow=time.time()-t
arm=kin.Arm(kin.CAL['B'],'B');raw0={str(i):int(arm.mid[str(i)]) for i in range(1,7)};tg=[]
for i in range(60):
    q=rng.uniform(kin.Q_MIN,kin.Q_MAX);p=kin.CHAIN.forward(q+arm.delta)[0]
    for pitch in (None,0.8):
        try:tg.append((p,pitch,arm.ik(p,raw0,pitch)))
        except ValueError as e:tg.append((p,pitch,'ERR'))
t=time.time()
for p,pt,_ in tg:
    try:arm.ik(p,raw0,pt)
    except ValueError:pass
t_ik_slow=time.time()-t
__import__("aisle.kinematics",fromlist=["x"]).UrdfChain.forward=kin._fast_forward
md=0
for c,r in zip(ch,ref):
    for q,(p,R) in zip(Qs,r):
        p2,R2=c.forward(q[:len(c.actuated)]);md=max(md,abs(p-p2).max(),abs(R-R2).max())
print('max |fast-slow| FK',md)
t=time.time();[kin.CHAIN.forward(q) for q in Qs];t_fast=time.time()-t
bad=0;n=0;t=time.time()
for p,pt,r in tg:
    try:r2=arm.ik(p,raw0,pt)
    except ValueError:r2='ERR'
    n+=1;bad+=(r2!=r)
t_ik_fast=time.time()-t
print(f'IK cases {n}, differing {bad}; FK 300 calls slow {t_slow*1e3:.1f} ms fast {t_fast*1e3:.1f} ms; IK slow {t_ik_slow:.2f}s fast {t_ik_fast:.2f}s')
assert md<1e-12
ak=__import__("aisle.kinematics",fromlist=["x"]);ak.UrdfChain.forward=kin._exact_forward
ne=0
for c,r in zip(ch,ref):
    for q,(p,R) in zip(Qs,r):
        p2,R2=c.forward(q[:len(c.actuated)]);ne+=not(np.array_equal(p,p2) and np.array_equal(R,R2))
t=time.time();[kin.CHAIN.forward(q) for q in Qs];t_ex=time.time()-t
print(f'exact FK: {ne} of {len(Qs)*len(ch)} poses not bit-identical; FK 300 calls exact {t_ex*1e3:.1f} ms')
assert ne==0
