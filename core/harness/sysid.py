"""Online identification of the arm's joint-zero errors from the floor (FRAMEWORK C).

The robot knows where its floor is (kin.FLOOR: a plane in the arm base frame, measured on the real bot) and sees it in
every wrist depth frame. With a joint-zero error on joints 2-4 the camera pose the planning model computes is wrong,
so the floor seen from each pose lands at a different height and tilt. obs(frame, model) keeps a subsample of the floor
points (camera frame) and the joint readings of one view; fit(views, model) finds the offsets d2..d4 (added to the
model's delta) that put all of them back on the known floor plane, with a Gaussian prior N(0, PRIOR) on each offset
(the same sigma the twin draws its errors with). Pure numpy; a few ms per Gauss-Newton step.

Harness switch DORA_SYSID=floor: the survey's views are fitted and the planning model (perception, IK, verify) uses the
estimate for the rest of the episode. Off by default."""
import os
import numpy as np
from geom import backproject,DEPTH_SCALE,X_R,X_t
import kin

MODE=os.environ.get('DORA_SYSID','').strip().lower()
PRIOR=float(os.environ.get('DORA_SYSID_PRIOR',0.04))   # rad, prior sigma per joint (= sim/twin.JOINT_ERR_SIGMA)
NOISE=0.004            # m, floor point residual sigma (depth noise + floor texture)
KEEP=300               # floor points kept per view
BAND=0.05              # m, points this close to the model's floor are candidates

def floor_rows(model):
    n,h=model.arm.floor;return np.asarray(n,float),float(h)

def obs(frame,model,rng=None):
    """(camera-frame floor points, raw joints) of one wrist frame, or None if the floor is not seen"""
    rng=rng or np.random.default_rng(0)
    Pc,_=backproject(frame.depth,frame.intr,4)
    if len(Pc)<200:return None
    P=model.to_base(Pc,frame.raw);n,h=floor_rows(model);r=P@n+h
    near=np.abs(r)<BAND
    if near.sum()<150:return None
    m=np.median(r[near]);k=near&(np.abs(r-m)<0.012)   # the floor's band as this (biased) model sees it
    if k.sum()<150:return None
    idx=np.flatnonzero(k);idx=rng.choice(idx,min(KEEP,len(idx)),replace=False)
    return Pc[idx],dict(frame.raw)

def _res(views,model,x,base):
    model.arm.delta=base+np.r_[0,x,0];n,h=floor_rows(model)
    r=np.concatenate([(model.to_base(Pc,raw)@n+h)/NOISE for Pc,raw in views])
    return np.r_[r/np.sqrt(len(views)),x/PRIOR]   # each view counts once, whatever its point count

def fit(views,model,iters=8):
    """offsets (rad, joints 2-4) to add to model.arm.delta; the model is left unchanged"""
    views=[v for v in views if v is not None]
    base=np.asarray(model.arm.delta,float).copy();x=np.zeros(3)
    if len(views)<2:return x,{'views':len(views)}
    try:
        r0=_res(views,model,x,base);c0=float(r0@r0)
        for _ in range(iters):
            r=_res(views,model,x,base);J=np.empty((len(r),3))
            for j in range(3):
                e=np.zeros(3);e[j]=1e-4;J[:,j]=(_res(views,model,x+e,base)-r)/1e-4
            dx=np.linalg.lstsq(J,-r,rcond=None)[0];x=x+np.clip(dx,-0.05,0.05)
            if np.abs(dx).max()<1e-5:break
        r=_res(views,model,x,base);c1=float(r@r)
    finally:model.arm.delta=base
    return x,{'views':len(views),'cost0':round(c0,1),'cost':round(c1,1)}

def apply(model,x):
    model.arm.delta=np.asarray(model.arm.delta,float)+np.r_[0,x,0]
