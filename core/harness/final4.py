"""The last 4 cm of a grasp (insert + clamp) as a swappable policy. Selected by DORA_SKILL (default: off, i.e. skills.grasp's
handwritten 4 cm servo + straight insert):

  teacher   twin only. Reads the twin's truth (lever box pose, true TCP) and drives the grasp point onto a target fixed in
            the lever frame, re-reading the truth after every move.
  student   the same controller, but the target relative to the hand is predicted from what the robot has: the wrist
            depth image and proprioception (joint ticks, gripper). Weights: DORA_STUDENT (default final4_student.npz here).

Both run one loop (Final.run): from the pre-insert pose 4 cm out, every step estimates e = target - grasp point in the
hand (tcp) frame, corrects the lateral part fully and advances along the fingers by at most STEP, then closes when the
estimate is within tolerance. The estimate is the only thing the student learns (it imitates the teacher's correction)."""
import os,math,time
from pathlib import Path
import numpy as np
from geom import GRIPPER
from skills import SkillError,FLOOR_LOW
from motion import Stall
from env import Rejected

STEP=0.015        # m: largest advance along the fingers per step
TOL_LAT,TOL_ALONG=0.0012,0.0025   # m: close when the estimated target is this near (across / along the fingers)
MAXK=10           # control steps before closing anyway
TWO=os.environ.get('DORA_F4_MODE','').strip().lower()=='two'   # optional: one lateral correction, then one straight insert
CLEAR_APP,NEAR=0.003,0.006   # m: extra side clearance of the fixed pad while the target is more than NEAR ahead
# Teacher target (twin truth). Along the part: GRASP X_ALONG from the lever centre toward its free end (the gripper servo's
# hull starts 25 mm behind GRASP along the fingers and hit the lever when GRASP went deeper, side approach); moved further
# out if the servo would still come within SERVO_CLR. Across the finger width: GRASP + PAD_X on the lever's centre line
# (the pads span tcp x -2..15 mm around GRASP x=2; centring them, PAD_X 4.6 mm, turned the lever less). Along the closing axis: the fixed pad PAD_CLR from the lever, by exact
# box distances (mj_geomDistance with the lever moved virtually), so any roll of the hand relative to the lever is handled.
X_ALONG,PAD_X,PAD_CLR,SERVO_CLR=-0.006,0.0,0.002,0.002   # tuned on train seeds 0-3 x 4 (x -6/-10 mm, pad centring 0/4.6 mm): 59.5/58.8/55.0 deg
X_ALONG=float(os.environ.get('DORA_F4_X',X_ALONG));PAD_X=float(os.environ.get('DORA_F4_PADX',PAD_X))   # tuning (training seeds only)

def hand_true(tw):
    """true tcp rotation and true grasp point (world)"""
    t=tw.d.site('tcp');R=t.xmat.reshape(3,3).copy();return R,t.xpos+R@GRIPPER['grasp']
def _ids(tw):
    m=tw.m
    if getattr(tw,'_f4m',None) is not m:
        gl=m.body('gripper_link').id
        tw._f4=dict(lever=m.geom('lever').id,fixed=m.geom('rf_fixed').id,moving=m.geom('rf_moving').id,
                    servo=[g for g in range(m.ngeom) if m.geom_bodyid[g]==gl and m.geom_contype[g]]);tw._f4m=m
    return tw._f4
def dist(tw,g,shift):
    """signed distance (m) between the lever and hand geom g with the hand moved by shift (world): the lever is moved by
    -shift instead (relative pose is all that matters) and put back"""
    import mujoco
    i=_ids(tw)['lever'];x0=tw.d.geom_xpos[i].copy();tw.d.geom_xpos[i]=x0-shift
    try:return mujoco.mj_geomDistance(tw.m,tw.d,i,g,0.05,None)
    finally:tw.d.geom_xpos[i]=x0
def target_true(tw,Rt,G):
    """world point GRASP should reach (see X_ALONG ...) and info"""
    ids=_ids(tw);L=tw.d.geom('lever');RL=L.xmat.reshape(3,3);c=Rt@GRIPPER['close_axis'];x=X_ALONG
    for _ in range(6):
        T0=L.xpos+RL@np.array([x,0,0])-Rt@np.array([PAD_X,0,0])
        f=lambda s:dist(tw,ids['fixed'],T0-c*s-G)-PAD_CLR
        lo,hi=-0.01,0.02
        if f(lo)>0:s=lo
        else:
            for _ in range(16):
                mid=(lo+hi)/2
                if f(mid)>0:hi=mid
                else:lo=mid
            s=hi
        T=T0-c*s
        if min(dist(tw,g,T-G) for g in ids['servo'])>=SERVO_CLR:break
        x-=0.002
    return T,dict(x=x,s=s)
def lever_frame(tw):
    """true grasp point in the lever box frame (mm)"""
    R,G=hand_true(tw);L=tw.d.geom('lever');RL=L.xmat.reshape(3,3)
    return (RL.T@(G-L.xpos)*1000).round(1).tolist()
def valve_deg(tw):
    try:return round(math.degrees(tw.d.joint('valve').qpos[0]),2)
    except KeyError:return None
def label(tw):
    """teacher signal: target - true grasp point in the TRUE tcp frame (m)"""
    R,G=hand_true(tw);T,_=target_true(tw,R,G);return R.T@(T-G)
def clearances(tw):
    """present distances (mm) lever-fixed pad, lever-moving pad, lever-servo hull"""
    ids=_ids(tw);z=np.zeros(3)
    return [round(dist(tw,ids['fixed'],z)*1000,1),round(dist(tw,ids['moving'],z)*1000,1),round(min(dist(tw,g,z) for g in ids['servo'])*1000,1)]

class TeacherEst:
    def __init__(s,env):s.env=env
    def __call__(s,sk,k,ctx):return label(s.env.tw),{}

class Final:
    def __init__(s,est,log=print,rec=None,noise=0.0,rng=None):
        s.est=est;s.log=log;s.rec=rec;s.noise=noise;s.rng=rng or np.random.default_rng(0);s.hist=[];s.ms=[]
    def run(s,sk,g,a,pitch,roll,cur):
        """from the pre-insert pose (grasp point commanded at g - a*cur) to closed jaws. -> (commanded grasp point in the
        planning frame, jaw ticks, holding)"""
        c=np.asarray(g,float)-np.asarray(a,float)*cur;h=dict(k=0,steps=[]);s.hist.append(h);ax0=np.array([0,0,1.0])
        tw=getattr(sk.env,'tw',None)
        if tw is not None:h['deg0']=valve_deg(tw)
        for k in range(MAXK):
            ctx=dict(g=np.asarray(g,float),c=c)
            t0=time.perf_counter();e_h,info=s.est(sk,k,ctx);s.ms.append((time.perf_counter()-t0)*1000)
            if s.rec:s.rec(sk,k,e_h,ctx)
            _,Rm=sk.m.tcp(sk.env.raw());e=Rm@e_h;ax=Rm@ax0;along=float(e@ax);lat=e-ax*along;nl=float(np.linalg.norm(lat))
            h['steps'].append([round(float(x)*1000,1) for x in e_h])
            sk.log(f'  final4 {k}: target {np.round(e_h*1000,1).tolist()} mm in the hand (across {nl*1000:.1f}, along {along*1000:.1f})')
            if nl<TOL_LAT and abs(along)<TOL_ALONG:break
            if TWO and k>=1:   # second estimate: straight line to the target (lateral + full depth), then close
                b=c+lat+ax*along;b[2]=max(b[2],FLOOR_LOW)
                try:sk.mo.line(c,b,pitch,roll,label='insert')
                except ValueError as ex:raise SkillError('unreachable',stage='insert',detail=str(ex))
                except (Stall,Rejected) as ex:sk.log(f'  final4 {k}: stopped ({ex}); closing here');h['stall']=str(ex)[:80]
                c=b;break
            if along>NEAR:   # still out: keep the fixed pad CLEAR_APP further off the part (pad faces are yawed to it)
                lat=lat-Rm@GRIPPER['close_axis']*CLEAR_APP;lat=lat-ax*(lat@ax);nl=float(np.linalg.norm(lat))
            gate=1.0 if nl<0.003 else 0.5 if nl<0.006 else 0.0   # far off to the side: line up before going in
            if TWO:gate=0.0   # first estimate: lateral correction only
            d=lat+ax*float(np.clip(along,-STEP,STEP*gate))
            if s.noise:d=d+s.rng.normal(0,s.noise,3)*[1,1,1]   # DART: perturb the executed step, label stays clean
            c=c+d;c[2]=max(c[2],FLOOR_LOW)
            try:sk.mo.joints(sk.mo.solve(c,pitch,roll=roll),f'insert {k}')
            except ValueError as ex:raise SkillError('unreachable',stage='insert',detail=str(ex))
            except (Stall,Rejected) as ex:   # pressing on something: close here rather than give the grasp up
                sk.log(f'  final4 {k}: stopped ({ex}); closing here');h['stall']=str(ex)[:80];break
        h['k']=k;ticks,holding=sk.mo.close();h.update(jaw=int(ticks),holding=bool(holding))
        tw=getattr(sk.env,'tw',None)
        if tw is not None:   # twin: record how the grasp really ended (evaluation only, never fed back)
            h.update(lever=lever_frame(tw),touch='valve_lever' in tw._gripper_contacts(),deg=valve_deg(tw),clr=clearances(tw))
        return c,ticks,holding

def make(env,log=print):
    k=os.environ.get('DORA_SKILL','').strip().lower()
    if k in('','off','servo','0'):return None
    if k=='teacher':return Final(TeacherEst(env),log)
    if k=='student':
        import student
        return Final(student.Est(os.environ.get('DORA_STUDENT') or str(Path(__file__).with_name('final4_student.npz'))),log)
    raise ValueError(f'DORA_SKILL={k}: teacher|student|off')
