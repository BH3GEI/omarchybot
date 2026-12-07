"""Follow-up: per-scene grasp-approach choice for the phase-3 keypoint pipeline.

The old net (weights/kpnet_proposal.npy) picks ONE global approach by an argmax over 3 constant logits ('side').
Here the approach is scored per scene from signals the real robot has, before any motion toward the lever:

  scene features s (5):   1, floor-plane height residual and slope seen at the look pose (depth + planning model;
                          a calibration-error signal), lever centre radial distance and height
  per-approach pre-check phi_a (3), computed in the PLANNING model only (kin IK + the observed point cloud; the twin's
                          true joint offsets are not visible to it):
      ok    = pregrasp (7 cm), 4 cm stand-off and insert grasp points all have an IK solution (harness Motion.solve)
      arc   = fraction of the 10-degree turn steps 10..90 deg the held grasp can follow before IK fails
              (same pitch-follow rule as harness Skills._arc)
      clear = min distance (cm, clipped at 5, /5) from the observed non-lever cloud to the finger line
              (insert point back 10 cm along the approach)
  logit_a = B[a] . s + w . phi_a          (B: 3x5, w: 3 -> 18 weights), approaches oblique / side / steep.

Fallback (frozen rule, the robot's own signal): if an attempt ended blocked / stalled / unreachable and the gripper
never reported holding during it, that approach is marked failed for this episode and the next attempt takes the best
remaining approach (features recomputed from the new look). The policy weights are trained by CEM on the outcome only
(train_approach.py); the keypoint net stays frozen."""
import sys,math
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent))
import numpy as np
import kp as K
from geom import backproject,FLOOR_Z

APPROACHES=('oblique','side','steep')
NS=5;NPHI=3;N=3*NS+NPHI

def init_theta(old):
    """start = the old global choice: constant logits from the old net's approach weights, everything else 0"""
    th=np.zeros(N);th[[0,NS,2*NS]]=np.asarray(old,float)[K.NPF:K.NPF+3];return th

def floor_features(frame,model):
    """height residual (m) and radial slope (deg) of the lowest large horizontal plane in the look frame. In the
    planning model the floor should sit at FLOOR_Z and be level; a joint-zero error shows up as an offset/tilt."""
    import perception as pc
    Pc,_=backproject(frame.depth,frame.intr,4)
    if len(Pc)<300:return 0.0,0.0
    P=model.to_base(Pc,frame.raw);_,hs=pc._planes(P,np.random.default_rng(0))
    if not hs:return 0.0,0.0
    h=min(hs);sel=P[np.abs(P[:,2]-h)<0.012]
    if len(sel)<50:return float(h-FLOOR_Z),0.0
    r=np.hypot(sel[:,0],sel[:,1]);A=np.c_[r,np.ones(len(r))];c=np.linalg.lstsq(A,sel[:,2],rcond=None)[0]
    return float(h-FLOOR_Z),float(math.degrees(math.atan(c[0])))

def scene_features(frame,model,seg):
    dz,slope=floor_features(frame,model);c=np.asarray(seg['ctr'],float)
    return np.array([1.0,dz/0.05,slope/5.0,(np.hypot(*c[:2])-0.35)/0.1,(c[2]-0.05)/0.1])

def precheck(sk,seg,pivot,axis,cloud,raw):
    """per-approach planning-model feasibility: (ok, arc, clear) for each approach. No motion."""
    from skills import pitch_of,rot
    out={}
    C=np.asarray(cloud) if cloud is not None else np.zeros((0,3))
    if len(C):
        R,T=np.asarray(seg['root']),np.asarray(seg['tip']);u=K.unit(T-R);L=np.linalg.norm(T-R)
        a_=(C-R)@u;d=np.linalg.norm(C-(R+np.clip(a_,0,L)[:,None]*u),axis=1);C=C[d>0.015]
    for ap in APPROACHES:
        try:
            g,close=sk.grasp_geom(seg,ap);p0=pitch_of(ap);a=sk.approach_dir(p0,g)
        except Exception:out[ap]=(0.0,0.0,0.0);continue
        ok=1.0;roll=None
        for so in (0.07,0.04,0.0):
            try:
                tg=sk.mo.solve(g-a*so,p0,close if roll is None else None,raw=raw,roll=roll)
                if roll is None:roll=tg['5']
            except ValueError:ok=0.0;break
        arc=0.0
        if ok:
            for i in range(1,10):
                th=math.radians(10*i);Rm=rot(axis,th);gi=pivot+Rm@(g-pivot);ai=Rm@a
                pitch=max(-0.2,min(1.55,p0+(math.asin(max(-1,min(1,-ai[2])))-p0)))
                try:sk.mo.solve(gi,pitch,raw=raw,roll=roll)
                except ValueError:break
                arc=i/9
        if len(C):
            s=np.linspace(0,0.10,21)[:,None];line=g-s*a
            dmin=min(np.linalg.norm(C-p,axis=1).min() for p in line)
            clear=min(dmin*100,5.0)/5.0
        else:clear=1.0
        out[ap]=(ok,arc,clear)
    return out

class ApproachPolicy:
    n=N
    def __init__(s,theta):th=np.asarray(theta,float);s.B=th[:3*NS].reshape(3,NS);s.w=th[3*NS:3*NS+NPHI]
    def logits(s,sf,pre):return {ap:float(s.B[i]@sf+s.w@np.asarray(pre[ap])) for i,ap in enumerate(APPROACHES)}
    def choose(s,sf,pre,failed=()):
        lg=s.logits(sf,pre);cand=[a for a in APPROACHES if a not in failed] or list(APPROACHES)
        return max(cand,key=lambda a:lg[a]),lg
