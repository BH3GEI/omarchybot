"""Same joints, twin vs belief (true particle): wrist RGB + segmentation, what match() picks.
    python harness/tools_wm/viewcmp.py SEED   -> harness/out/diag/view_SEED_{twin,belief}.jpg"""
import sys,os,warnings;from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]));warnings.filterwarnings('ignore')
import numpy as np,env,calibrate,kin,worldmodel as W,executor,perception as pc
from geom import Model
from PIL import Image
seed=int(sys.argv[1]);e,h,segs,planes,plan,lev=calibrate.setup(seed,'random');dt=e.truth()['delta_true']
sv=W.particle_view(segs,dt);rv=next(x for x in sv if x['id']==plan['target'])
xml=W.belief_xml(sv,plan['target'],executor.motion_model(plan,rv),planes)
b=env.SimEnv(xml=xml,delta=dt,render=True,raw0=e.raw());b.wait(0.3)
m=Model();out=Path('harness/out/diag')
for name,E in (('twin',e),('belief',b)):
    E.send({'kind':'lease','seconds':90})
    from motion import Motion
    import probe
    r0=E.raw();mo=Motion(E,m);tg=mo.look_solve(lev['ctr'],0.24);print(name,'start',r0,'target',tg)
    try:mo.joints(tg,'look')
    except Exception as x:print('  look failed',x)
    print('  contacts',probe.contacts(E.tw),'base',E.truth()['base'] if name=='twin' else '')
    c=E.tw.d.cam('wrist');print('  cam world',np.round(c.xpos,4).tolist(),'B body',np.round(E.tw.d.body('B').xpos,4).tolist(),'sag',round(E.tw.sag.v,4),'delta',np.round(E.tw.delta,4).tolist())
    gn='lever' if name=='twin' else 'target_geom';print('  target geom world',np.round(E.tw.d.geom(gn).xpos,4).tolist())
    f=E.frame();ss,_=pc.segment(f,m);hit=pc.match(ss,lev,0.07)
    print(f'== {name} raw {f.raw}')
    for g in ss:
        d=np.linalg.norm(np.subtract(g['ctr'],lev['ctr']))
        if d<0.12:print(f"  {g['id']:>3s} {g['kind']:6s} {g['color']:14s} n {g['n']:5d} ext {g['ext_cm']} ctr {np.round(g['ctr'],3).tolist()} d {d*100:.1f}cm")
    print('  match ->',None if hit is None else (hit['id'],hit['color'],np.round(hit['ctr'],3).tolist()))
    Image.fromarray(pc.som(f,[g for g in ss if np.linalg.norm(np.subtract(g['ctr'],lev['ctr']))<0.12])).save(out/f'view_{seed}_{name}.jpg')
print('ref',lev['color'],lev['ext_cm'],np.round(lev['ctr'],3).tolist())
