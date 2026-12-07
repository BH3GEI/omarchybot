"""gen.py OUT SEEDS [options] : demonstrations for the last 4 cm of the valve grasp (final4.py), one fresh twin per
(seed, variant): survey -> stored plan -> IK-screened variants -> grasp + 90 deg ratchet turn, as grasp_bench.py runs it,
with the last 4 cm of EVERY grasp (first grasp and re-grasps) done by --policy and labelled by the teacher (truth).

  --policy teacher|student   who acts (student = DAgger: the student acts, the teacher labels)
  --scene suite_valve        lever root jittered +-1.5 cm x/y, +-1 cm z per seed (evalsuite/scenes.py)
  --variants K               first K screened variants per seed
  --noise S                  DART: N(0,S) m added to every executed step (labels stay clean)
  --jitter J                 the pre-insert pose is moved by U(-J,J) m per axis before the first step
  --sag A                    elbow sag stiffness x U(1-A,1+A); --delta S: extra N(0,S) rad on joints 2-4 on top of the seed's error
  --frames                   also keep the full-resolution depth (probe)
Writes OUT/<seed>_<variant>.npz (per step: features, label, proprio, depth) and OUT/episodes.jsonl. Run from the worktree root."""
import sys,os,json,time,argparse,math
sys.path[:0]=['harness','../sim','.']
from pathlib import Path
import numpy as np
ap=argparse.ArgumentParser();ap.add_argument('out');ap.add_argument('seeds')
ap.add_argument('--policy',default='teacher');ap.add_argument('--scene',default='suite_valve');ap.add_argument('--variants',type=int,default=3)
ap.add_argument('--noise',type=float,default=0.0);ap.add_argument('--jitter',type=float,default=0.0);ap.add_argument('--sag',type=float,default=0.0)
ap.add_argument('--delta',type=float,default=0.0);ap.add_argument('--frames',action='store_true');ap.add_argument('--student',default='')
ap.add_argument('--stride',type=int,default=1,help='seeds a..b step stride');a=ap.parse_args()
import evalsuite.scenes  # registers suite_valve
from env import SimEnv
from router import Harness
from evalsuite.worker import LibMemory
import executor,final4,student,kin
from skills import SkillError
TASK='Turn the orange valve lever up by 90 degrees.'
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
lo,_,hi=a.seeds.partition('-');seeds=range(int(lo),int(hi or lo)+1,a.stride)

def make_env(seed):
    r=np.random.default_rng(seed*7+12345)
    delta=None
    if a.delta>0:
        d0=kin.Arm(kin.CAL['B'],'B').delta;rr=np.random.default_rng(seed+7919);delta=d0+np.r_[0,rr.normal(0,0.04,3),0]+np.r_[0,r.normal(0,a.delta,3),0]
    env=SimEnv(a.scene,seed,'random',delta=delta)
    if a.sag>0:env.tw.sag.k*=r.uniform(1-a.sag,1+a.sag)
    return env,r
def setup(seed):
    env,r=make_env(seed);lines=[]
    h=Harness(env,None,LibMemory('plans/valve_turn.json',TASK,True),log=lambda *x:lines.append(' '.join(map(str,x))),llm_budget=0,use_wm=False)
    _,segs,_=h.survey();got=h.mem.get(TASK,segs)
    if got is None:return env,h,segs,None,None,lines,r
    plan,_=got;ref=next(g for g in segs if g['id']==plan['target'])
    return env,h,segs,plan,ref,lines,r

class Rec:
    """per control step: student features (what the robot sees), the teacher label, and context"""
    def __init__(s,env):s.env=env;s.rows=[];s.grasp=-1
    def __call__(s,sk,k,e_used,ctx):
        if k==0:s.grasp+=1
        f=s.env.frame();_,R=sk.m.tcp(f.raw);feat=student.features(f.depth,f.raw,R.T@(ctx['g']-sk.m.grasp_point(f.raw)),k,final4.MAXK)
        s.rows.append(dict(img=feat['img'],prop=feat['prop'],y=final4.label(s.env.tw).astype(np.float32),k=k,grasp=s.grasp,
                           used=np.asarray(e_used,np.float32),lever=np.asarray(final4.lever_frame(s.env.tw),np.float32),
                           deg=np.float32(math.degrees(s.env.tw.d.joint('valve').qpos[0])),depth=f.depth if a.frames else None))

stu=student.Est(a.student) if a.policy=='student' else None
for seed in seeds:
    env,h,segs,plan,ref,lines,r=setup(seed)
    if plan is None:
        open(out/'episodes.jsonl','a').write(json.dumps(dict(seed=seed,err='no_plan'))+'\n');continue
    variants=h.screen(plan,ref,segs=segs)[:a.variants]
    for i,v in enumerate(variants):
        T=time.time()
        if i:env,h,segs,plan,ref,lines,r=setup(seed)
        est=final4.TeacherEst(env) if a.policy=='teacher' else stu
        n_ms=len(stu.ms) if stu else 0
        rec=Rec(env);fin=final4.Final(est,rec=rec,noise=a.noise,rng=r);h.sk.final=fin
        if a.jitter>0:   # start the last 4 cm from a perturbed pose
            run0=fin.run
            def run(sk,g,ap_,pitch,roll,cur,_r=run0):
                g2=np.asarray(g,float)+r.uniform(-a.jitter,a.jitter,3)
                try:sk.mo.joints(sk.mo.solve(g2-np.asarray(ap_)*cur,pitch,roll=roll),'jitter')
                except Exception:g2=np.asarray(g,float)
                return _r(sk,g2,ap_,pitch,roll,cur)
            fin.run=run
        err=None
        try:executor.run(h.sk,plan,v,ref,segs=segs)
        except SkillError as e:err={k:str(x)[:160] for k,x in e.info.items() if k in('what','stage','detail')}
        except Exception as e:err={'what':'exception','stage':repr(e)[:160]}
        deg=env.truth().get('valve_deg')
        R=rec.rows;n=len(R)
        if n:
            arr=dict(img=np.stack([x['img'] for x in R]),prop=np.stack([x['prop'] for x in R]),y=np.stack([x['y'] for x in R]),used=np.stack([x['used'] for x in R]),
                     k=np.array([x['k'] for x in R]),grasp=np.array([x['grasp'] for x in R]),lever=np.stack([x['lever'] for x in R]),deg=np.array([x['deg'] for x in R]))
            if a.frames:arr['depth']=np.stack([x['depth'] for x in R])
            np.savez_compressed(out/f'{seed}_{i}.npz',**arr)
        ep=dict(seed=seed,variant=v,i=i,policy=a.policy,err=err,deg=deg,n=n,grasps=fin.hist,turned=[l.strip() for l in lines if 'turned' in l or 're-grasp' in l],ms=round(float(np.mean(fin.ms)),2) if fin.ms else None,ms_split=np.round(np.mean(stu.ms[n_ms:],0),2).tolist() if stu and len(stu.ms)>n_ms else None,wall=round(time.time()-T,1))
        print(json.dumps({k:ep[k] for k in ('seed','i','err','deg','n','wall')}),flush=True)
        open(out/'episodes.jsonl','a').write(json.dumps(ep)+'\n')
        env.tw.render.close();env.tw.render=None
