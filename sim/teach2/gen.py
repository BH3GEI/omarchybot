"""gen.py OUT SEEDS [options] : samples for the turn-angle estimator (harness/turnest.py). One fresh twin per (seed,
variant): survey -> stored plan -> IK-screened variants -> grasp + 90 deg ratchet, with the ratchet's accounting done by
the teacher (DORA_TURN=truth logic: after every arc, release, look, read the TRUE lever angle, stop at 90), so the
episodes cover 0-95 deg. At every look the student's features are recorded with the true angle as the label, plus
(--extra) one more look from a random distance and aim point (labels the same way; data only).

  --scene suite_valve      lever root jittered +-1.5 cm x/y, +-1 cm z per seed
  --variants K             first K screened variants per seed
  --final off|student|mix  the last 4 cm of each grasp: handwritten, the final4 student, or alternate per variant
  --dist a,b               the look distance per look ~ U(a, b) m (deployment: 0.24)
  --sag A --delta S        elbow sag stiffness x U(1-A,1+A); extra N(0,S) rad on joints 2-4 on top of the seed's error
  --hard L                 suite v2 difficulty axes at level L (0.6 = the standard), drawn per seed as in suite.py
  --regrasp N              re-grasp budget (truth accounting needs more than the default 6 to reach 90)
  --student W              also run turnest.Student W on every recorded look (closed-loop check; it does not act)
Writes OUT/<seed>_<variant>.npz (per look: img, prop, y = true deg, tag 0 = the ratchet's look / 1 = extra, k, dist) and
OUT/episodes.jsonl (final angle, error, the turn log: count, measure and truth at every look). Run from the worktree root."""
import sys,os,json,time,argparse,math
sys.path[:0]=['harness','../sim','.']
from pathlib import Path
import numpy as np
ap=argparse.ArgumentParser();ap.add_argument('out');ap.add_argument('seeds')
ap.add_argument('--scene',default='suite_valve');ap.add_argument('--variants',type=int,default=3);ap.add_argument('--final',default='mix')
ap.add_argument('--dist',default='0.20,0.30');ap.add_argument('--extra',type=int,default=1);ap.add_argument('--sag',type=float,default=0.0)
ap.add_argument('--delta',type=float,default=0.0);ap.add_argument('--regrasp',type=int,default=10);ap.add_argument('--student',default='')
ap.add_argument('--stride',type=int,default=1);ap.add_argument('--hard',type=float,default=0.0,help='suite v2 difficulty level (evalsuite/hard.py; 0.6 = the standard)')
a=ap.parse_args()
import evalsuite.scenes  # registers suite_valve
from env import SimEnv
from router import Harness
from evalsuite.worker import LibMemory
import executor,final4,turnest,kin
from skills import SkillError,Skills
TASK='Turn the orange valve lever up by 90 degrees.'
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
lo,_,hi=a.seeds.partition('-');seeds=range(int(lo),int(hi or lo)+1,a.stride)
d_lo,d_hi=map(float,a.dist.split(','))
stu=turnest.Student(a.student) if a.student else None

def make_env(seed):
    r=np.random.default_rng(seed*7+54321);delta=None
    if a.delta>0:
        d0=kin.Arm(kin.CAL['B'],'B').delta;rr=np.random.default_rng(seed+7919);delta=d0+np.r_[0,rr.normal(0,0.04,3),0]+np.r_[0,r.normal(0,a.delta,3),0]
    if a.hard>0:   # suite v2 axes, drawn per seed exactly as the suite does (SuiteEnv without limits)
        from evalsuite.envwrap import SuiteEnv;from evalsuite import hard as HD
        assert delta is None,'--delta with --hard: the joint axis sets the error'
        env=SuiteEnv(a.scene,seed,'random',hard=HD.parse(a.hard))
    else:env=SimEnv(a.scene,seed,'random',delta=delta)
    if a.sag>0:env.tw.sag.k*=r.uniform(1-a.sag,1+a.sag)
    return env,r
def setup(seed):
    env,r=make_env(seed);lines=[]
    h=Harness(env,None,LibMemory('plans/valve_turn.json',TASK,True),log=lambda *x:lines.append(' '.join(map(str,x))),llm_budget=0,use_wm=False)
    _,segs,_=h.survey();got=h.mem.get(TASK,segs)
    if got is None:return env,h,segs,None,None,lines,r
    plan,_=got;ref=next(g for g in segs if g['id']==plan['target'])
    return env,h,segs,plan,ref,lines,r

class RecTruth(turnest.Truth):
    """the teacher accounting, recording the student's features at every look it is asked about"""
    def __init__(s,env,r):super().__init__(env);s.r=r;s.rows=[];s.k=-1;s.regrasp=a.regrasp
    def rec(s,sk,frame,seg,P,ax,tag,dist):
        F=turnest.features(frame.depth,frame.raw,frame.intr,sk.m,seg,P,ax)
        y=sk._ylook if tag==0 else turnest.Truth.angle(s,sk,frame,seg,P,ax)   # the truth when the frame was taken
        row=dict(img=F['img'],prop=F['prop'],axw=np.asarray(seg['axis'],np.float32),y=np.float32(y),tag=tag,k=s.k,dist=np.float32(dist),t=np.float32(s.env.clock()))
        if stu is not None:row['est']=np.float32(turnest.forward(stu.P,F['img'],F['prop']))
        s.rows.append(row);return y
    def angle(s,sk,frame,seg,P,ax):
        y=s.rec(sk,frame,seg,P,ax,0,sk._dist)
        if a.extra and s.k>=0:   # one more look at the same lever from elsewhere (labels only; the ratchet keeps its own
            # reading). Not at the first call: turn() asks for the reference reading while the first grasp still holds.
            for _ in range(a.extra):
                d=float(s.r.uniform(d_lo,d_hi));tgt=np.asarray(seg['ctr'])+s.r.uniform(-0.01,0.01,3)
                try:sk.mo.look(tgt,d)
                except Exception:continue
                seg2=sk.per.locate(seg)
                if seg2 is not None:s.rec(sk,sk.per.last[0],seg2,P,ax,1,d)
        s.k+=1;return y

def io(fn,tries=120):
    """a write that waits out a full disk (other users fill the shared machine's disk now and then)"""
    for t in range(tries):
        try:return fn()
        except OSError as e:
            if e.errno!=28 or t==tries-1:raise
            time.sleep(30)
def append(path,text):
    with open(path,'a') as f:f.write(text)
def say(x):
    try:print(x,flush=True)
    except OSError:pass
done=set()   # resume: (seed, variant index) already in episodes.jsonl
if (out/'episodes.jsonl').exists():
    for l in open(out/'episodes.jsonl'):
        try:e=json.loads(l);done.add((e['seed'],e.get('i',0)))
        except ValueError:pass
for seed in seeds:
    if all((seed,i) in done for i in range(a.variants)):continue
    env,h,segs,plan,ref,lines,r=setup(seed)
    if plan is None:
        io(lambda:append(out/'episodes.jsonl',json.dumps(dict(seed=seed,err='no_plan'))+'\n'));continue
    variants=h.screen(plan,ref,segs=segs)[:a.variants]
    for i,v in enumerate(variants):
        if (seed,i) in done:continue
        T=time.time()
        if i:env,h,segs,plan,ref,lines,r=setup(seed)
        fin=a.final if a.final!='mix' else ('off','student')[(seed+i)%2]
        if fin=='student':
            import student;h.sk.final=final4.Final(student.Est(str(Path('harness/final4_student.npz'))),h.sk.log)
        est=RecTruth(env,r);h.sk.turn_est=est
        sk=h.sk;obs0=Skills.observe
        def observe(ref_,dist=None,_sk=sk,_r=r):   # random look distance per look
            _sk._dist=float(_r.uniform(d_lo,d_hi));seg_=obs0(_sk,ref_,_sk._dist);_sk._ylook=_sk.env.truth().get('valve_deg');return seg_
        sk.observe=observe
        # twin truth at the end of every arc (still holding) and after every grasp (closed on the part): where the
        # ratchet loses angle (arc transmission, creep while released, insert push)
        ev=[];log0=sk.log;grasp0=sk.grasp
        def log(*x,_l=log0,_e=env):
            m=' '.join(map(str,x));_l(*x)
            if m.startswith('  turned'):ev.append(dict(ev='arc',t=round(_e.clock(),2),y=round(_e.truth().get('valve_deg'),2)))
        def grasp(*x,_g=grasp0,_e=env,**kw):
            r=_g(*x,**kw);ev.append(dict(ev='grasp',t=round(_e.clock(),2),y=round(_e.truth().get('valve_deg'),2)));return r
        sk.log=log;sk.grasp=grasp
        err=None
        try:executor.run(h.sk,plan,v,ref,segs=segs)
        except SkillError as e:err={k:str(x)[:160] for k,x in e.info.items() if k in('what','stage','detail')}
        except Exception as e:err={'what':'exception','stage':repr(e)[:160]}
        deg=env.truth().get('valve_deg');R=est.rows;n=len(R)
        if n:
            arr={k:np.stack([x[k] for x in R]) for k in ('img','prop','axw')}
            arr.update({k:np.array([x[k] for x in R]) for k in ('y','tag','k','dist','t')+(('est',) if stu else ())})
            io(lambda:np.savez_compressed(out/f'{seed}_{i}.npz',**arr))
        tl=sk.state.get('turn_log',[])
        ep=dict(seed=seed,variant=v,i=i,final=fin,err=err,deg=deg,n=n,turn_log=tl,ev=ev,looks=[(round(float(x['y']),2),int(x['tag']),round(float(x['dist']),3))+((round(float(x['est']),2),) if stu else ()) for x in R],
                hard=getattr(env,'hard',{}),turned=[l.strip() for l in lines if 'turned' in l or 're-grasp' in l or 'look after' in l],sim_t=round(env.clock(),1),wall=round(time.time()-T,1))
        say(json.dumps({k:ep[k] for k in ('seed','i','final','err','deg','n','sim_t','wall')}))
        io(lambda:append(out/'episodes.jsonl',json.dumps(ep,default=float)+'\n'))
        env.tw.render.close();env.tw.render=None
