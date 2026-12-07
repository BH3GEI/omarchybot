"""Lever-angle estimator for the turn ratchet (skills.turn). Selected by DORA_TURN (default: off, the ratchet counts the
degrees it commanded; DORA_TURN=measure is the older grasp-point measurement inside skills.py):

  axis     handwritten: the located segment's long axis against the first reading (verify's old reading)
  truth    twin only: the lever's true angle (the teacher; data generation and the upper bound)
  student  estimated from what the robot has at the re-grasp look (24 cm, the lever fully visible): the wrist depth frame,
           the joint readings and the located segment, by a small network distilled from the teacher.
           Weights: DORA_TURN_NET (default turnest_net.npz here).

With an estimator, every arc of the ratchet is followed by release + the re-grasp's look; the estimate (relative to the
reading at the first grasp's look) replaces the count, and the turn stops at that look once it is within TOL of the goal.
features() is shared by data generation (sim/teach2/gen.py) and deployment; inference is plain numpy."""
import os,math
from pathlib import Path
import numpy as np

TOL=float(os.environ.get('DORA_TURN_TOL',2.0))   # deg: stop when the estimate is this close to the goal
REGRASP=os.environ.get('DORA_TURN_REGRASP','12')       # re-grasp budget with an estimator (default 12 with DORA_GRIP=enough, twin-grip; 6 = the ratchet's own)
CLAIM=os.environ.get('DORA_TURN_CLAIM')   # deg: verify claims success when the estimate reaches this (default: see claim())
def claim(deg):
    """the estimate verify needs to claim a turn of deg: the task's success line (taskdef, 70 for 90) plus a margin for
    the estimator's error near it (CLAIM_MARGIN, set from the offline error, sim/teach2/esum2.py)"""
    if CLAIM:return float(CLAIM)
    import taskdef;return min(float(deg),taskdef.ROTATE_MIN_DEG*deg/90.0)+CLAIM_MARGIN
CLAIM_MARGIN=float(os.environ.get('DORA_TURN_MARGIN',3.0))
CROP,DS=192,4      # px window around the located segment's centre, downsampled DS x DS -> 48 x 48
NPROP=23

def unit(v):v=np.asarray(v,float);return v/np.linalg.norm(v)
def hinge_deg(h0,v,ax):
    """signed angle (deg) about ax from h0 to v, both projected on the plane normal to ax"""
    ax=unit(ax);a=np.asarray(h0,float)-ax*(ax@h0);b=np.asarray(v,float)-ax*(ax@v)
    if np.linalg.norm(a)<1e-9 or np.linalg.norm(b)<1e-9:return 0.0
    return math.degrees(math.atan2(ax@np.cross(a,b),a@b))

def features(depth,raw,intr,model,seg,P,ax):
    """img [2,48,48]: valid fraction, depth relative to the segment centre (/5 cm, clipped); prop [NPROP]: the hinge
    axis, gravity and the segment centre in the camera frame (planning model), the segment's long axis there, its
    extents and size, the two handwritten angle readings (segment centre and long axis about the hinge, from the
    horizontal, /90) and joint ticks 1-5."""
    c,R=model.cam(raw);ctr=np.asarray(seg['ctr'],float);P=np.asarray(P,float);ax=unit(ax)
    pc=R.T@(ctr-c)
    fx,fy,cx,cy=(intr[k] for k in ('fx','fy','cx','cy'))
    from geom import DEPTH_SCALE
    zc=pc[2]/DEPTH_SCALE   # depth reading (m) at the centre
    u=fx*pc[0]/pc[2]+cx;v=fy*pc[1]/pc[2]+cy;H,W=depth.shape
    u0=int(np.clip(round(u)-CROP//2,0,W-CROP));v0=int(np.clip(round(v)-CROP//2,0,H-CROP))
    D=depth[v0:v0+CROP,u0:u0+CROP].reshape(CROP//DS,DS,CROP//DS,DS).astype(np.float32)/1000
    ok=(D>0);n=ok.sum((1,3));frac=n/(DS*DS);mean=np.where(n>0,(D*ok).sum((1,3))/np.maximum(n,1),zc)
    rel=np.where(n>0,np.clip((mean-zc)/0.05,-1,1),1.0)
    h0=np.cross([0,0,1.0],ax);h0=h0/np.linalg.norm(h0)   # the horizontal direction normal to the hinge (the lever at 0 deg)
    a=unit(seg['axis']);a=a if a@(ctr-P)>=0 else -a
    ext=np.asarray(seg.get('ext_cm',[0,0,0]),float)
    prop=np.r_[R.T@ax,R.T@np.array([0,0,-1.0]),pc/0.25,R.T@a,ext/10,len(seg['P'])/1000,
               hinge_deg(h0,ctr-P,ax)/90,hinge_deg(h0,a,ax)/90,[(raw[str(i)]-2048)/1000 for i in range(1,6)]].astype(np.float32)
    return dict(img=np.stack([frac,rel]).astype(np.float16),prop=prop,crop=(u0,v0))

# ------------------------------------------------------------------ numpy forward (same layers as sim/teach2/train.py Net)
def conv(x,Wt,b,stride,pad):
    C,H,W=x.shape;O,_,k,_=Wt.shape;x=np.pad(x,((0,0),(pad,pad),(pad,pad)))
    Ho=(H+2*pad-k)//stride+1;Wo=(W+2*pad-k)//stride+1
    s=x.strides;cols=np.lib.stride_tricks.as_strided(x,(C,k,k,Ho,Wo),(s[0],s[1],s[2],s[1]*stride,s[2]*stride))
    return (Wt.reshape(O,-1)@cols.reshape(C*k*k,Ho*Wo)).reshape(O,Ho,Wo)+b[:,None,None]
def relu(x):return np.maximum(x,0)
def forward(P,img,prop):
    z=(prop-P['pmu'])/P['psd']
    if 'c1.weight' in P:
        x=img.astype(np.float32)
        x=relu(conv(x,P['c1.weight'],P['c1.bias'],2,2));x=relu(conv(x,P['c2.weight'],P['c2.bias'],2,1));x=conv(x,P['c3.weight'],P['c3.bias'],1,1)
        C,H,W=x.shape;f=x.reshape(C,-1)*P['temp'];f=np.exp(f-f.max(1,keepdims=True));f/=f.sum(1,keepdims=True)
        gy,gx=np.meshgrid(np.linspace(-1,1,H),np.linspace(-1,1,W),indexing='ij')
        z=np.r_[f@gx.ravel(),f@gy.ravel(),relu(x).mean((1,2)),z]
    z=z.astype(np.float32);z=relu(P['f1.weight']@z+P['f1.bias']);z=relu(P['f2.weight']@z+P['f2.bias']);y=P['f3.weight']@z+P['f3.bias']
    return float(y[0]*P['ysd']+P['ymu'])

class Truth:
    """teacher: the twin's true lever angle (deg)"""
    def __init__(s,env):s.env=env;s.tol=TOL;s.regrasp=int(REGRASP) if REGRASP else None
    def claim(s,deg):return claim(deg)
    def angle(s,sk,frame,seg,P,ax):return math.degrees(s.env.tw.d.joint('valve').qpos[0])
class Student:
    def __init__(s,path):
        z=np.load(path);s.P={k:z[k].astype(np.float32) for k in z.files};s.path=path;s.tol=TOL;s.regrasp=int(REGRASP) if REGRASP else None
    def claim(s,deg):return claim(deg)
    # zero: the net reads the absolute lever angle (0 = at rest); offline (esum2, val and test seeds) its absolute reading
    # is a little better than reading minus the reading at the first look. DORA_TURN_ZERO=first: the relative one.
    absolute=os.environ.get('DORA_TURN_ZERO','abs')!='first'
    def angle(s,sk,frame,seg,P,ax):
        F=features(frame.depth,frame.raw,frame.intr,sk.m,seg,P,ax);return forward(s.P,F['img'],F['prop'])

class Axis:
    """handwritten: the angle between the located segment's long axis now and at the episode's first reading (what
    verify has always used, acos |a.a0|, 0..90 deg). No learning; a baseline for the student."""
    def __init__(s):s.tol=TOL;s.regrasp=int(REGRASP) if REGRASP else None;s.a0=None
    def claim(s,deg):return claim(deg)
    def angle(s,sk,frame,seg,P,ax):
        a=unit(seg['axis'])
        if s.a0 is None:s.a0=a
        return math.degrees(math.acos(min(1.0,abs(float(a@s.a0)))))

def make(env,log=print):
    k=os.environ.get('DORA_TURN','student').strip().lower()   # default student (integ4); off|'' disables
    if k in('','off','count','measure','0'):return None
    if k=='truth':return Truth(env)
    if k=='axis':return Axis()
    if k=='student':return Student(os.environ.get('DORA_TURN_NET') or str(Path(__file__).with_name('turnest_net.npz')))
    raise ValueError(f'DORA_TURN={k}: student|axis|truth|measure|off')
