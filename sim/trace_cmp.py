"""Deterministic physics + render trace of the twin for cross-version comparison:
    .venv/bin/python trace_cmp.py OUT.npz     (run under each MuJoCo; then diff with trace_cmp.py A.npz B.npz)
Scripted servo goals drive the arm into the valve lever and the tabletop props, closing the gripper on them."""
import sys,os;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np
def run(out):
    import mujoco,server
    res={'mujoco':np.array(mujoco.__version__)}
    for scene,seed in (('valve',3),('tabletop',3),('faucet',1)):
        tw=server.Twin(scene,seed,'random',render=True);rng=np.random.default_rng(0);q=[]
        mid=tw.mid
        for phase in range(6):
            for k in '12345':tw.servo[k].goal=mid[k]+rng.uniform(-500,500);tw.servo[k].speed=0
            tw.servo['6'].goal=2100+(phase%2)*600
            for _ in range(50):
                tw.step(20);q.append(np.r_[tw.d.qpos.copy(),tw.d.qvel.copy()])
        res[f'{scene}_q']=np.array(q);res[f'{scene}_ncon']=np.array([tw.d.ncon])
        rgb,D,raw=tw.images('wrist',depth=True);res[f'{scene}_rgb']=rgb;res[f'{scene}_depth']=D;res[f'{scene}_raw']=np.array(list(raw.values()))
        res[f'{scene}_nq']=np.array([tw.m.nq,tw.m.nbody,tw.m.ngeom])
    np.savez_compressed(out,**res)
def cmp(a,b):
    A,B=np.load(a),np.load(b);print('mujoco',A['mujoco'],'vs',B['mujoco'])
    for k in A.files:
        if k=='mujoco':continue
        x,y=A[k].astype(float),B[k].astype(float)
        if x.shape!=y.shape:print(f'{k:16s} SHAPE {x.shape} vs {y.shape}');continue
        print(f'{k:16s} max|d| {np.abs(x-y).max():.3e}  mean|d| {np.abs(x-y).mean():.3e}')
if __name__=='__main__':
    run(sys.argv[1]) if len(sys.argv)==2 else cmp(*sys.argv[1:3])
