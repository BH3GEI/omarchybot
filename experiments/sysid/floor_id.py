"""在线辨识关节零位误差（harness/sysid.py）的离线检验：每个种子做一次标准巡视（4 个视角），用看到的地面拟合
关节 2–4 的零位偏差，和孪生的真值比较。用法（core/ 下）：$PY ../experiments/sysid/floor_id.py TASK SEEDS [LEVEL]"""
import sys,json
sys.path[:0]=['.','harness','../sim']
import numpy as np
from evalsuite import tasks as T,hard as HD
from evalsuite.envwrap import SuiteEnv
from router import Harness
import sysid
task=sys.argv[1];a,b=map(int,sys.argv[2].split('-'));lv=float(sys.argv[3]) if len(sys.argv)>3 else 0.6;ERR=sys.argv[4] if len(sys.argv)>4 else 'random'
rows=[]
for seed in range(a,b+1):
    env=SuiteEnv(T.scene_of(task),seed,ERR,hard=HD.parse(level=lv) if lv>0 and task=='valve_turn' else None)
    h=Harness(env,None,None,log=lambda *x:None,use_wm=False);frames=[];of=env.frame
    def fr():f=of();frames.append(f);return f
    env.frame=fr;h.survey();env.frame=of
    t=env.truth();err=(np.array(t['delta_true'])-np.array(t['delta_model']))[1:4]
    V=[sysid.obs(f,h.m) for f in frames];x,info=sysid.fit(V,h.m)
    r=dict(seed=seed,true=err.round(4).tolist(),est=x.round(4).tolist(),err0=round(float(np.linalg.norm(err)),4),err1=round(float(np.linalg.norm(err-x)),4),**info)
    rows.append(r);print(json.dumps(r),flush=True)
E0=np.array([r['err0'] for r in rows]);E1=np.array([r['err1'] for r in rows])
T_=np.array([r['true'] for r in rows]);X=np.array([r['est'] for r in rows])
print(f'n={len(rows)}  |error| before {np.sqrt((E0**2).mean()):.4f} rad rms, after {np.sqrt((E1**2).mean()):.4f}; better on {int((E1<E0).sum())}/{len(rows)}')
for j in range(3):print(f'  joint {j+2}: true sd {T_[:,j].std():.4f}, residual sd {(T_[:,j]-X[:,j]).std():.4f}, corr {np.corrcoef(T_[:,j],X[:,j])[0,1]:.2f}')
