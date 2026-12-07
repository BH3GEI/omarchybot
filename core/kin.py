"""SO-101 arm kinematics + kinematic safety. Pure (numpy); AISLE is used as a library:
official URDF chain (aisle.kinematics), joint limits/AABB (env/limits.toml via budget_guard.load_limits),
damped-least-squares IK (ik_trajectory._dls, position rows). Frame: URDF base_link = arm base,
x forward, z up, origin on the arm's mounting plane (= robot deck surface).
Per-bot geometry (B measured 2026-10-29, calib/B.json 'recommended_delta234_scale'): joint-zero corrections DELTA
(geometry only: raw<->q command mapping, joint limits and REST stay EEPROM-based), and the FLOOR plane. Keep-out:
every point sampled along the links (shoulder..TCP) must be >= Z_MIN above the deck while over the deck (x < DECK_X,
the deck's front face) and >= FLOOR_CLEAR above the measured floor elsewhere; bots without a floor model keep the
legacy z >= Z_MIN everywhere."""
import os,sys,math
from pathlib import Path
import numpy as np
for p in [os.environ.get('AISLE_SRC',''),str(Path(__file__).resolve().parents[1]/'third_party'/'aisle'/'src'),os.path.expanduser('~/aisle/src')]:
    if p and os.path.isdir(p+'/aisle'):sys.path.insert(0,p);break
from aisle.kinematics import so101_chain,load_urdf_chain,_SO101_URDF
from aisle.nodes.budget_guard import load_limits
from aisle.nodes.ik_trajectory import _dls,_SO101_CANONICAL_SEEDS

# ---- fast forward kinematics (same maths as aisle UrdfChain.forward, ~3x fewer numpy calls; batched for the IK Jacobian)
# T = F0 R(q0) F1 R(q1) ... Fn  with R(q) = I + sin(q) K + (1-cos(q)) K^2 (Rodrigues, 4x4): fold each fixed origin into its joint
# once (F, F@K, F@K^2), so one evaluation is n small matmuls on (N,4,4) stacks instead of 2n+ matmuls + n eye/norm/array calls.
_FKP={}
EARLY_EXIT=not os.environ.get('DORA_NO_EARLY_EXIT');IK_TOL=float(os.environ.get('DORA_IK_TOL',1e-10))
def _fk_prep(chain):
    out=_FKP.get(id(chain))
    if out is None:
        mats=[];F=np.eye(4)
        for j in chain.joints:
            F=F@j.origin
            if j.kind!='fixed':
                a=np.asarray(j.axis,float);a=a/np.linalg.norm(a);K=np.zeros((4,4));K[:3,:3]=[[0,-a[2],a[1]],[a[2],0,-a[0]],[-a[1],a[0],0]]
                mats.append((F.copy(),F@K,F@K@K));F=np.eye(4)
        out=_FKP[id(chain)]=(mats,F,chain)    # keep chain alive so id() stays unique
    return out
def forward_batch(chain,Q):
    """Q (N,n) -> positions (N,3), rotations (N,3,3)"""
    mats,tail,_=_fk_prep(chain);Q=np.asarray(Q,float).reshape(-1,len(mats));s=np.sin(Q);oc=1.0-np.cos(Q);T=None
    for i,(F,FK,FKK) in enumerate(mats):
        M=F+s[:,i,None,None]*FK+oc[:,i,None,None]*FKK;T=M if T is None else T@M
    T=T@tail;return T[:,:3,3],T[:,:3,:3]
def _fast_forward(self,q):
    """folded batch FK for one pose (DORA_FK=folded): fastest, but differs from aisle in the last bit, which contact-rich
    rollouts amplify (twin-gaps grasp_bench 12/32 trials identical)"""
    q=np.asarray(q,float).reshape(-1)
    if q.shape!=(len(self.actuated),):raise ValueError(f"expected {len(self.actuated)} joints, got {q.shape}")
    p,R=forward_batch(self,q[None]);return p[0].copy(),R[0].copy()
_FKX={}
def _exact_forward(self,q):
    """aisle UrdfChain.forward with the per-call axis normalisation and asarray work hoisted out: the same float operations
    in the same order (matmul order, Rodrigues terms), so results are bit-identical to aisle (default)"""
    st=_FKX.get(id(self))
    if st is None:
        st=[]
        for j in self.joints:
            if j.kind=='fixed':st.append((j.origin,None));continue
            a=np.asarray(j.axis,dtype=float);n=float(np.linalg.norm(a))
            if n==0.0:raise ValueError("actuated URDF joint has a zero axis")
            x,y,z=a/n;st.append((j.origin,(x,y,z)))
        st=_FKX[id(self)]=(st,self)   # keep the chain alive so id() stays unique
    values=np.asarray(q,dtype=float).reshape(-1)
    if values.shape!=(len(self.actuated),):raise ValueError(f"expected {len(self.actuated)} joints, got {values.shape}")
    T=np.eye(4);i=0;cos=math.cos;sin=math.sin
    for origin,ax in st[0]:
        T=T@origin
        if ax is not None:
            x,y,z=ax;ang=float(values[i]);i+=1;c,s,one_c=cos(ang),sin(ang),1.0-cos(ang)
            R=np.eye(4);R[:3,:3]=np.array([[c+x*x*one_c,x*y*one_c-z*s,x*z*one_c+y*s],[y*x*one_c+z*s,c+y*y*one_c,y*z*one_c-x*s],[z*x*one_c-y*s,z*y*one_c+x*s,c+z*z*one_c]])
            T=T@R
    return T[:3,3].copy(),T[:3,:3].copy()
# DORA_FK=exact (default: bit-identical to aisle, keeps fixed-seed benches such as sim/gaps/grasp_bench reproducible across
# the speed-up), folded (fastest single-pose FK, last-bit differences), aisle (unpatched). DORA_SLOW_FK=1 == aisle.
_FKMODE='aisle' if os.environ.get('DORA_SLOW_FK') else os.environ.get('DORA_FK','exact')
if _FKMODE!='aisle':
    import aisle.kinematics as _ak;_ak.UrdfChain.forward=_exact_forward if _FKMODE=='exact' else _fast_forward

# Servo EEPROM Min/Max_Position_Limit = lerobot range_min/max; lerobot DEGREES zero = range mid = URDF zero.
# A: EEPROM == ~/calibrate-so101/.calibration/SO101_1.14x.json. B: EEPROM was re-calibrated and NO LONGER
# matches that file (lerobot reports is_calibrated=False); the servo's own EEPROM is what raw ticks mean.
# On the bot the controller reads EEPROM live (Hardware.ranges); these copies serve the offline CLI/tests.
CAL={'A':{1:(1180,3038),2:(882,3384),3:(838,3100),4:(762,3063),5:(766,3422),6:(2037,3252)},
     'B':{1:(1105,2957),2:(837,3388),3:(846,3105),4:(783,3075),5:(741,3307),6:(2022,3175)}}
TICK=2*math.pi/4095          # rad per raw tick (lerobot: 360/4095 deg)
LIM=load_limits('so101')
Q_MIN=np.array(LIM.q_min[:5]);Q_MAX=np.array(LIM.q_max[:5])
WS_MIN=np.array(LIM.workspace_min);WS_MAX=np.array(LIM.workspace_max)
Z_MIN=0.02        # keep-out above the deck (arm mounting plane): links >= 2 cm above it while over the deck
FLOOR_CLEAR=0.02  # keep-out above the measured floor (bots with a FLOOR model), beyond the deck front face
# bot -> joint-zero corrections (rad, joints 1-5; true URDF angle = EEPROM angle + delta) and the floor plane
# n.p + h = 0 in that corrected arm base frame (n up). B, 2026-10-29 (valve_fk_fit3.py, on-robot): fitted jointly with
# the wrist depth scale (1.04) to (1) floor-plane consistency over 60 RGB-D frames from near-rest AND reaching-low poses,
# (2) three physical jaw-on-lever contacts, (3) RGB reprojection of the lever between far and close views. Versus the
# earlier near-rest-only fit (j2 +0.217, depth scale 0.81, floor 0.177, tilt 6 deg seen from low poses) this cuts the
# contact error 36->17 mm, reprojection 47->7.5 px and makes the floor level (0.9 deg). j3/j4 are weakly determined.
DELTA={'B':(0.0,0.455,-0.185,0.0,0.0)}
FLOOR={'B':((0.0039,0.0157,0.9999),0.2308)}
DECK_X={'A':0.06,'B':0.12}  # deck front face, x in arm base frame (m); behind it the deck is the keep-out surface
MAX_STEP=400      # raw ticks per joint per command (agent commands)
QD_MAX=1.0        # rad/s joint speed cap (agent commands)
RETRACT_QD=0.5    # rad/s for the automatic retract
ACC=1000          # ticks/s^2: STS3215 ACC register 10 x 100 step/s^2 (hardware.joints writes ACC=10)
R_EXT=0.13        # m: 'extended' if wrist is this far (horizontally) from the pan axis (folded rest ~0.06)
HOLD_S=8.0        # extended this long with no new command -> retract
EXT_MAX_S=30.0    # extended this long in total, commands or not -> retract
LEASE_MAX=90.0    # a 'lease' command (active manipulation task) may raise the total cap up to this, per extension
REST={'2':-1.05,'3':1.62,'4':-0.75}   # folded rest (A's verified rest pose); pan/roll/gripper kept
IK_SEEDS,IK_DLS=4,80  # bounded: IK runs inside the controller loop (~0.1 s/attempt on the Orange Pi)
CHAIN=so101_chain()
_PTS=[load_urdf_chain(_SO101_URDF,'base_link',l) for l in ('lower_arm_link','wrist_link')]
_SHOULDER=load_urdf_chain(_SO101_URDF,'base_link','upper_arm_link')
PAN=CHAIN.joints[0].origin[:2,3]

def speed_for(d,t,qd):
    """ticks/s so a trapezoid (ACC) covers d ticks in 0.8*t; None if > qd cap or infeasible."""
    T=0.8*t;cap=qd/TICK;disc=(ACC*T)**2-4*ACC*d
    if d<=0:return 1
    if disc<0:return None
    v=(ACC*T-math.sqrt(disc))/2
    return max(1,math.ceil(v)) if v<=cap else None
def min_duration(d,qd):
    cap=qd/TICK;return (d/cap+cap/ACC if d>=cap*cap/ACC else 2*math.sqrt(d/ACC))/0.8

def bot_for(ranges):
    """which bot an EEPROM range set belongs to (the controller reads ranges live; unknown -> None = legacy model)"""
    r={str(k):tuple(v) for k,v in ranges.items()}
    return next((b for b,c in CAL.items() if all(r.get(str(k))==tuple(v) for k,v in c.items())),None)

class Arm:
    def __init__(self,ranges,bot=None):
        self.rng={str(k):tuple(v) for k,v in ranges.items()};self.mid={k:(a+b)/2 for k,(a,b) in self.rng.items()}
        self.bot=bot or bot_for(ranges);self.delta=np.array(DELTA.get(self.bot,(0.0,)*5))
        f=FLOOR.get(self.bot);self.floor=(np.array(f[0])/np.linalg.norm(f[0]),f[1]) if f else None
        self.deck_x=DECK_X.get(self.bot,0.06)
    def q(self,raw):return np.array([(raw[str(i)]-self.mid[str(i)])*TICK for i in range(1,6)])
    def grip(self,raw):  # rad, lerobot RANGE_0_100 -> URDF gripper (dorabot_arm)
        lo,hi=self.rng['6'];return -0.174533+(raw['6']-lo)/(hi-lo)*1.919863
    def raw(self,q):return {str(i):int(round(self.mid[str(i)]+q[i-1]/TICK)) for i in range(1,6)}
    def points(self,q):
        """elbow, wrist, TCP (m, base frame) for EEPROM angles q"""
        q=np.asarray(q,float)+self.delta;return [_PTS[0].forward(q[:3])[0],_PTS[1].forward(q[:4])[0],CHAIN.forward(q)[0]]
    def samples(self,q,step=0.01):
        """points every ~step along shoulder->elbow->wrist->TCP"""
        qq=np.asarray(q,float)+self.delta;chain=[_SHOULDER.forward(qq[:2])[0]]+self.points(q);out=[]
        for a,b in zip(chain,chain[1:]):
            n=max(1,int(np.linalg.norm(b-a)/step));out.append(a+(b-a)*np.arange(1,n+1)[:,None]/n)   # same arithmetic as the scalar loop, vectorised
        return np.concatenate(out)
    def clearance(self,q):
        """min signed clearance (m) of the links to the keep-out surfaces (deck behind DECK_X, floor or legacy plane ahead)"""
        P=self.samples(q);deck=P[:,0]<self.deck_x;c=np.where(deck,P[:,2]-Z_MIN,np.inf)
        if self.floor is None:c=np.minimum(c,P[:,2]-Z_MIN)
        else:n,h=self.floor;c=np.minimum(c,np.where(deck,np.inf,P@n+h-FLOOR_CLEAR))
        return float(c.min())
    def fk(self,raw):return CHAIN.forward(self.q(raw)+self.delta)
    def reach(self,q):return float(np.hypot(*(self.points(q)[1][:2]-PAN)))
    def view(self,raw):
        q=self.q(raw);p,R=CHAIN.forward(q+self.delta)
        return {'q':[round(float(x),3) for x in q],'tcp':[round(float(x),3) for x in p],'pitch':round(math.asin(-R[2,2]),3),'reach':round(self.reach(q),3)}
    def ik(self,xyz,raw,pitch=None):
        """Gripper TCP to xyz (m, arm base frame); optional tool pitch (rad, + = pointing down). Returns raw
        targets for the joints that move; wrist_roll and gripper are kept. Raises if no solution within 5 mm."""
        x=np.asarray(xyz,float);q0=self.q(raw)+self.delta   # IK in true (DELTA-corrected) angles
        lo=np.r_[WS_MIN[:2],-1.0] if self.floor else WS_MIN
        if self._pt_clear(x)<0 or np.any(x<lo) or np.any(x>WS_MAX):raise ValueError(f'target {x.tolist()} in keep-out (deck x<{self.deck_x} z>={Z_MIN}, floor {self.floor and FLOOR_CLEAR}, AABB {WS_MIN.tolist()}..{WS_MAX.tolist()})')
        for seed in [q0,*_SO101_CANONICAL_SEEDS[:IK_SEEDS]]:  # current pose first (least motion), then AISLE's fixed seeds
            q=np.asarray(seed,float).copy();q[4]=q0[4]   # roll stays where it is
            if seed is q0:q=_refine(q,x,pitch,q0)      # least motion from the current pose
            else:q=_dls(q,x,np.eye(3),slice(0,3),IK_DLS,'so101');q[4]=q0[4];q=_refine(q,x,pitch)  # AISLE DLS bootstrap
            if q is not None:break
        else:raise ValueError(f'no IK solution for {list(map(float,x))} pitch={pitch}')
        new=self.raw(q-self.delta);return {k:v for k,v in new.items() if v!=raw[k]}
    def _pt_clear(self,p):
        if p[0]<self.deck_x or self.floor is None:return p[2]-Z_MIN
        n,h=self.floor;return float(p@n+h-FLOOR_CLEAR)
    def check(self,raw,targets,t,max_step=MAX_STEP,qd=QD_MAX):
        """Kinematic gate for one joint move (straight line in joint space: hardware syncs speeds).
        Returns {servo: goal speed ticks/s} for arm joints; raises ValueError. A pose that is already
        outside a limit may move, but never further out."""
        new={**raw,**{str(k):v for k,v in targets.items()}};q0=self.q(raw);q1=self.q(new)
        out=lambda q:np.maximum(0,np.maximum(Q_MIN-q,q-Q_MAX))
        for i in range(5):
            if out(q1)[i]>out(q0)[i]+1e-9:raise ValueError(f'joint {i+1} limit: {q1[i]:.3f} rad outside [{Q_MIN[i]:.3f},{Q_MAX[i]:.3f}]')
        d={k:abs(new[k]-raw[k]) for k in '12345'}
        if max(d.values())>max_step:raise ValueError(f'step {max(d.values())} ticks > {max_step}; split the move')
        v0=self._viol(q0)
        for s in np.linspace(0,1,13)[1:]:
            v=self._viol(q0+(q1-q0)*s)
            if v>max(v0,0)+1e-9:
                p=self.points(q0+(q1-q0)*s)[2];raise ValueError(f'workspace/floor keep-out at {s:.0%} of move (tcp {np.round(p,3).tolist()}, clearance {self.clearance(q0+(q1-q0)*s):.3f})')
        sp={k:speed_for(d[k],t,qd) for k in '12345'}
        if None in sp.values():raise ValueError(f'too fast: needs duration >= {max(min_duration(x,qd) for x in d.values()):.2f}s at {qd} rad/s')
        return sp
    def _viol(self,q):
        tcp=self.points(q)[2];v=max(0,-self.clearance(q));lo=np.r_[WS_MIN[:2],-1.0] if self.floor else WS_MIN
        return v+float(np.sum(np.maximum(0,lo-tcp)+np.maximum(0,tcp-WS_MAX)))
    def retract(self,raw):
        """(targets, duration, speeds) folding lift/elbow/wrist_flex to REST at RETRACT_QD under the same
        keep-out gate; wrist-only first stage if the direct fold is blocked. Raises if neither passes."""
        r=self.raw(np.array([0,REST['2'],REST['3'],REST['4'],0]))
        for keys in ('234','4'):
            tg={k:r[k] for k in keys}
            t=max(min_duration(abs(tg[k]-raw[k]),RETRACT_QD) for k in tg)*1.1+0.2
            try:return tg,t,self.check(raw,tg,t,max_step=4096,qd=RETRACT_QD)
            except ValueError as e:err=e
        raise err

def _refine(q,x,pitch,q0=None):
    """Position (+ optional tool pitch) DLS on joints 1-4, roll fixed; None if residual > 5 mm / 0.03 rad.
    With q0 and no pitch: first pass also pulls weakly toward q0 (least motion in the redundant DOF)."""
    for reg,iters in ((0.03 if q0 is not None and pitch is None else 0,40),(0,30)):
        def errs(Q):
            P,R=forward_batch(CHAIN,Q);E=x-P
            if pitch is not None:E=np.concatenate([E,0.1*(pitch-np.arcsin(np.clip(-R[:,2,2],-1,1)))[:,None]],1)
            return np.concatenate([E,reg*(q0[:4]-Q[:,:4])],1) if reg else E
        err=lambda q:errs(q[None])[0]
        e=err(q)
        for _ in range(iters):
            Qd=np.repeat(q[None],4,0);Qd[range(4),range(4)]+=1e-5
            J=((e[None,:]-errs(Qd))/1e-5).T
            solve=lambda J:J.T@np.linalg.solve(J@J.T+0.01**2*np.eye(len(e)),e)
            step=solve(J);pinned=((q[:4]>=Q_MAX[:4]-1e-6)&(step>0))|((q[:4]<=Q_MIN[:4]+1e-6)&(step<0))
            if pinned.any():step=np.zeros(4);step[~pinned]=solve(J[:,~pinned])   # active set: drop joints held at a limit
            if EARLY_EXIT and np.abs(step).max()<IK_TOL:break   # fixed point reached: the remaining iterations would repeat it
            for _h in range(4):
                c=q.copy();c[:4]=np.clip(q[:4]+step,Q_MIN[:4],Q_MAX[:4]);ce=err(c)
                if np.linalg.norm(ce)<np.linalg.norm(e):break
                step/=2
            q,e=c,ce
    if np.linalg.norm(e[:3])>0.005 or (pitch is not None and abs(e[3])>0.003):return None
    return q

# ---- exact memo of Arm.ik: a pure function of (arm, target, joint state, pitch). Rollouts of the same plan share long prefixes
# (the three error particles and the variants start from the same joint state and see nearly the same target), so a resident
# worker hits it often. Results are copied out, exceptions are cached too.
IK_CACHE=not os.environ.get('DORA_NO_MEMO');_IKM={};IKM_STATS={'hit':0,'miss':0}
_ik_raw=Arm.ik
def _ik_memo(self,xyz,raw,pitch=None):
    if not IK_CACHE:return _ik_raw(self,xyz,raw,pitch)
    k=(self.arm_key(),tuple(np.asarray(xyz,float).tolist()),tuple(sorted(raw.items())),pitch);h=_IKM.get(k)
    if h is None:
        IKM_STATS['miss']+=1
        try:h=(True,_ik_raw(self,xyz,raw,pitch))
        except ValueError as e:h=(False,str(e))
        if len(_IKM)>200000:_IKM.clear()
        _IKM[k]=h
    else:IKM_STATS['hit']+=1
    if h[0]:return dict(h[1])
    raise ValueError(h[1])
Arm.ik=_ik_memo
Arm.arm_key=lambda self:(self.bot,tuple(self.delta.tolist()),tuple(sorted(self.rng.items())),self.deck_x,None if self.floor is None else (tuple(self.floor[0].tolist()),self.floor[1]))
