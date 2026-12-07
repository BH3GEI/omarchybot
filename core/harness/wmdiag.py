"""Diagnose one calibrate.py row: the twin run vs imagination (particle = nominal model, and = the TRUE kinematic error),
with the skill logs and probe events side by side.
    python harness/wmdiag.py SEED APPROACH BASE_DX [OFFSET] [--only real,nom,true]"""
import sys,os,json,argparse,warnings
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent));warnings.filterwarnings('ignore')
import numpy as np
import env  # sys.path: repo root + sim

def run_real(seed,v,error='random'):
    import calibrate,executor,probe
    from skills import SkillError
    e,h,segs,planes,plan,lev=calibrate.setup(seed,error);L=[]
    h.sk.log=lambda *a:L.append(' '.join(map(str,a)))
    ev=probe.install(h.sk,probe.twin_truth(e));probe.install_stall(h.sk,ev);err=None
    try:executor.run(h.sk,plan,v,lev,segs=segs)
    except SkillError as x:err=x.info
    from PIL import Image;Image.fromarray(e.view()).save(f'harness/out/diag/real_{seed}.jpg')
    t=e.truth();return dict(deg=t['valve_deg'],err=err,ev=ev,log=L,delta_true=t['delta_true'],lever=t['bodies'].get('valve_lever'),seg=dict(ctr=lev['ctr'],ext=lev.get('ext_cm'),axis=lev['axis'])),(e,segs,planes,plan,lev)

def run_wm(ctx,v,delta,a_snap=None):
    import worldmodel as W,executor,probe,time
    from env import SimEnv
    from geom import Model
    from skills import Skills,SkillError
    e,segs,planes,plan,lev=ctx
    sv=W.particle_view(segs,delta) if os.environ.get('DORA_WM_FRAMES','1')!='0' else segs;rv=next(x for x in sv if x['id']==plan['target'])
    mot=executor.motion_model(plan,rv);xml=W.belief_xml(sv,plan['target'],mot,planes);print('belief voxels',xml.count('class="obst"'))
    rend=os.environ.get('DORA_WM_PERCEPT','render')=='render'
    env=SimEnv(xml=xml,delta=delta,render=rend,raw0=e0raw[0]);m=Model();env.wait(0.3);t0=env.tw.d.body('target').xpos.copy();L=[]
    import perception as pc
    per=pc.CameraPerceiver(env,m) if rend else W.OraclePerceiver(env,m,W._slim(lev));sk=Skills(env,m,per,log=lambda *a:L.append(' '.join(map(str,a))))
    ev=probe.install(sk,probe.belief_truth(env));probe.install_stall(sk,ev);err=None
    try:executor.run(sk,plan,v,W._slim(lev),base=True)
    except SkillError as x:err=x.info
    if a_snap and rend:
        from PIL import Image;Image.fromarray(env.view()).save(f'harness/out/diag/belief_{a_snap}.jpg')
    ok,info=W.predicate(env,plan['success'],t0)
    return dict(ok=ok,**info,err=err,ev=ev,log=L,motion=mot)
e0raw=[None]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('seed',type=int);ap.add_argument('approach');ap.add_argument('dx',type=float);ap.add_argument('off',type=float,nargs='?',default=0.0)
    ap.add_argument('--only',default='real,nom,true');a=ap.parse_args()
    import calibrate,kin
    v={'approach':a.approach,'base_dx':a.dx,'offset':a.off}
    e,h,segs,planes,plan,lev=calibrate.setup(a.seed,'random');e0raw[0]=e.raw();ctx=(e,segs,planes,plan,lev)
    dtrue=e.truth()['delta_true'];e.tw.render.close();e.tw.render=None
    print('segments:',[(g['id'],g['color'],g['kind'],g['ext_cm'],np.round(g['ctr'],3).tolist()) for g in segs]);print('planes',planes)
    print('delta err (true-model):',np.round(np.subtract(dtrue,kin.DELTA['B']),3).tolist())
    import worldmodel as W
    def gext(P):
        P=np.asarray(P);c=P.mean(0);a=np.linalg.svd(P-c,full_matrices=False)[2][0];b=np.cross([0,0,1.0],a);b/=np.linalg.norm(b);cc=np.cross(a,b)
        q=(P-c)@np.c_[a,b,cc];return (np.ptp(np.percentile(q,[3,97],0),0)*1000).round(1).tolist()
    for name,sv in (('planning',segs),('true-particle',W.particle_view(segs,dtrue))):
        t=next(x for x in sv if x['id']==plan['target']);c,R,h=W.target_geom(t)
        print(f'target {name}: n {len(t["P"])} box ctr {np.round(c,4).tolist()} half_mm {np.round(h*1000,1).tolist()} grav-aligned ext_mm {gext(t["P"])}')
    out={}
    if 'real' in a.only:out['real'],_=run_real(a.seed,v)
    if 'nom' in a.only:out['nom']=run_wm(ctx,v,list(kin.DELTA['B']),f'{a.seed}_nom')
    if 'true' in a.only:out['true']=run_wm(ctx,v,dtrue,f'{a.seed}_true')
    for k,r in out.items():
        print(f'\n===== {k}: deg {r.get("deg")} err {r["err"]}')
        if k!='real':print('motion model',r['motion'])
        else:print('lever truth',r['lever'],'seg',r['seg'])
        for l in r['log']:print('   ',l)
        for x in r['ev']:print('  EV',x)
if __name__=='__main__':main()
