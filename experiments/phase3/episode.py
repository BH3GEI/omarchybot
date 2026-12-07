"""One valve episode in the twin with the hybrid keypoint perception. No LLM, no world model.

Frozen procedure (hand-written, the same for training and evaluation):
  1. look at the work area in front of the robot (the baseline's 4th survey pose; jittered per seed by +-3 cm)
  2. keypoint net -> root R0, tip T0 -> hinge (pivot R0, horizontal axis perpendicular to the lever, tip goes up)
  3. harness skills: grasp the lever segment (oblique approach, eye-in-hand servo by the SAME keypoint net), ratchet
     turn 90 deg about the hinge, release, retreat
  4. self-check: look where the hinge model puts the lever, keypoint net again, lever angle from the keypoints;
     claim success if the angle >= 80 % of 90 deg
  5. (eval only, attempts>1) on a failed claim: re-look, measure the present angle, turn the remainder.
Ground truth is read only after the episode (outcome) and, with diag=True, for keypoint pixel errors."""
import math,time,warnings
import numpy as np
warnings.filterwarnings('ignore')
import kp as K
from kp import KeypointNet,KeypointPerceiver,lever_seg,hinge_from,lever_angle,unit
from env import SimEnv
from geom import Model
from skills import Skills,SkillError,rot
from motion import Stall
from env import Rejected

LOOK=(0.40,0.0,0.08);LOOK_D=0.32   # = harness/router.SURVEY[3]
TARGET=90.0;SUCCESS_FRAC=0.8
APPROACH='oblique'   # frozen grasp approach (the baseline's remembered winning variant, harness eval7)
OR_IN=0.008   # oracle keypoints sit this far in from the lever ends

def look_pose(seed,jitter):
    if not jitter:return np.array(LOOK),LOOK_D
    r=np.random.default_rng(seed*31+5);return np.array(LOOK)+r.uniform(-.03,.03,3),LOOK_D+r.uniform(-.03,.03)

# ------------------------------------------------------------------ ground truth helpers (reward / diagnostics only)
def gt_keypoints_world(tw):
    """lever root / tip as points ON the lever, 8 mm in from each end (the lever box spans 0..-64 mm along its x)"""
    b=tw.d.body('valve_lever');M=b.xmat.reshape(3,3);return b.xpos+M@[-OR_IN,0,0],b.xpos+M@[-0.064+OR_IN,0,0]
def project_true(tw,X):
    """world points -> pixels in the TRUE wrist camera (the twin's own pose, not the planning model)"""
    c=tw.d.cam('wrist');Rm=c.xmat.reshape(3,3);p=(np.atleast_2d(X)-c.xpos)@Rm;x,y,z=p[:,0],-p[:,1],-p[:,2]
    import twin
    # the twin RENDERS with the principal point mirrored about the image centre (MuJoCo principalpixel sign; ~8 px in
    # x). Diagnostics must match the rendered image, so use the rendered principal point here.
    I=twin.INTR;cx=I['w']-I['cx'];cy=I['h']-I['cy']
    return np.c_[I['fx']*x/z+cx,I['fy']*y/z+cy]

class OracleNet:
    """DIAGNOSTIC upper bound, never used for training: the true keypoint pixels, then the same frozen geometry
    (depth at the pixel + planning model). Shows what perfect keypoints buy with this geometry and these skills."""
    def __init__(s,env):s.env=env
    def __call__(s,frame,model):
        from geom import backproject
        uv=project_true(s.env.tw,np.array(gt_keypoints_world(s.env.tw)));D=frame.depth;out=[]
        for u,v in uv:
            u,v=int(round(u)),int(round(v))
            if not(0<=u<D.shape[1] and 0<=v<D.shape[0]):return None
            w=D[max(0,v-2):v+3,max(0,u-2):u+3];w=w[w>0]
            if len(w)==0:   # keypoint inside the camera's 12 cm blind range: nearest pixel with depth (<= 40 px)
                vv,uu=np.nonzero(D[max(0,v-40):v+41,max(0,u-40):u+41]>0)
                if len(vv)==0:return None
                i=np.argmin((vv+max(0,v-40)-v)**2+(uu+max(0,u-40)-u)**2);v,u=vv[i]+max(0,v-40),uu[i]+max(0,u-40)
                w=D[max(0,v-2):v+3,max(0,u-2):u+3];w=w[w>0]
            z=np.median(w)/1000;Pc=np.array([[(u-frame.intr['cx'])*z/frame.intr['fx'],(v-frame.intr['cy'])*z/frame.intr['fy'],z]])
            out.append(model.to_base(Pc,frame.raw)[0])
        Pc,_=backproject(D,frame.intr,K.STEP)
        return dict(uv=uv,P3=np.array(out),neff=np.array([1.0,1.0]),cloud=model.to_base(Pc,frame.raw))

# ------------------------------------------------------------------ the episode
def graspable_part(R,T):
    """frozen sanity gate before any motion (added after cem1 learned to put the keypoints in the image corners so that
    the arm swept the lever up while looking): a part the gripper can act on is 2-15 cm long, both keypoints at least
    2 cm above the floor and within 0.6 m of the arm base"""
    from geom import FLOOR_Z
    L=np.linalg.norm(np.subtract(T,R))
    return 0.02<=L<=0.15 and min(R[2],T[2])>=FLOOR_Z+0.02 and max(np.hypot(*R[:2]),np.hypot(*T[:2]))<=0.6
def verify(sk,per,R0,T0,pivot,axis,got):
    """port of router.Harness.verify ('rotated') onto the keypoint geometry"""
    seg0=lever_seg(R0,T0);cands=[]
    for a in (got,TARGET,0.7*TARGET,0.35*TARGET,0.0):
        if all(abs(a-b)>8 for b in cands):cands.append(a)
    def pred(a):
        R=rot(axis,math.radians(a));return dict(seg0,P=(seg0['P']-pivot)@R.T+pivot,ctr=(R@(np.asarray(seg0['ctr'])-pivot)+pivot).tolist())
    L0=np.linalg.norm(T0-R0)
    for dist in (0.26,0.32):
        for a in cands:
            try:seg=sk.observe(pred(a),dist)
            except SkillError:continue
            except (Stall,Rejected):continue
            L1=np.linalg.norm(seg['tip']-seg['root'])
            if not 0.6<=L1/max(L0,1e-3)<=1.5:continue
            if np.linalg.norm(seg['P']-pivot,axis=1).min()>0.025:continue
            ang=lever_angle(R0,T0,seg['root'],seg['tip'])
            return ang>=SUCCESS_FRAC*TARGET,ang
        sk.release();sk.rest()
    return False,None

def run_episode(net,seed,error='random',jitter=True,attempts=1,diag=False,verbose=False,oracle=False):
    t0=time.time();env=SimEnv('valve',seed,error);m=Model()
    if oracle:net=OracleNet(env)
    per=KeypointPerceiver(env,m,net)
    logs=[];sk=Skills(env,m,per,log=(print if verbose else (lambda *x:logs.append(x))))
    rec=dict(seed=seed,error=error,attempts=[],ok=False,claim_deg=None)
    oc=sk.mo.close;held=[False]
    def close():
        g,h=oc();held[0]|=bool(h);return g,h
    sk.mo.close=close
    look,ld=look_pose(seed,jitter)
    try:
        sk.mo.lease(90)
        try:sk.mo.look(look,ld)
        except ValueError:sk.mo.look(LOOK,LOOK_D)
        f,kp=per.detect()
        if diag:
            uvt=project_true(env.tw,np.array(gt_keypoints_world(env.tw)))
            rec['diag_first']=dict(gt_uv=uvt.round(1).tolist(),kp_uv=None if kp is None else kp['uv'].round(1).tolist(),
                                   px_err=None if kp is None else np.linalg.norm(kp['uv']-uvt,axis=1).round(1).tolist(),
                                   neff=None if kp is None else kp['neff'].round(1).tolist())
        if kp is None or not graspable_part(kp['P3'][0],kp['P3'][1]):
            rec['attempts'].append(dict(err='nothing_found'));raise StopIteration
        R0,T0=kp['P3'][0].copy(),kp['P3'][1].copy();pivot,axis=hinge_from(R0,T0)
        rec['kp0']=dict(R=R0.round(4).tolist(),T=T0.round(4).tolist(),uv=kp['uv'].round(1).tolist())
        seg=lever_seg(R0,T0,kp.get('cloud'));todo=TARGET;cur=0.0
        for k in range(attempts):
            err=None
            try:
                sk.grasp(seg,getattr(net,'approach',APPROACH),0.0)
                piv=pivot+sk.state['reg'];sk.turn(piv,axis,todo)
            except SkillError as e:err=e.info.get('what')
            except (Stall,Rejected) as e:err=type(e).__name__
            except Exception as e:err='exception:'+repr(e)[:120]
            got=cur+float(sk.state.get('turned',0.0) or 0.0)
            sk.release();sk.retreat()
            try:ok,ang=verify(sk,per,R0,T0,pivot,axis,got)
            except Exception as e:ok,ang=False,None;err=(err or '')+' verify:'+repr(e)[:80]
            rec['attempts'].append(dict(err=err,cmd_deg=round(got,1),claim_ok=bool(ok),claim_deg=None if ang is None else round(ang,1),truth_deg=round(env.truth().get('valve_deg',0),2)))
            rec['claim_deg']=ang;rec['ok']=bool(ok)
            if ok or k==attempts-1:break
            # retry: re-look, measure where the lever is now, turn the rest
            sk.release();sk.retreat();sk.rest()
            try:sk.mo.look(look,ld)
            except ValueError:sk.mo.look(LOOK,LOOK_D)
            f,kp=per.detect()
            if kp is None:break
            Rn,Tn=kp['P3'][0],kp['P3'][1];cur=lever_angle(R0,T0,Rn,Tn)
            if np.linalg.norm(Rn-R0)>0.03:cur=0.0;Rn,Tn=R0,T0   # not the same lever: start over from the first look
            todo=max(15.0,TARGET-cur);seg=lever_seg(Rn,Tn,kp.get('cloud'))
    except StopIteration:pass
    except Exception as e:rec['crash']=repr(e)[:200]
    tr=env.truth();deg=float(tr.get('valve_deg',0.0))
    rec.update(held=held[0],truth_deg=round(deg,2),truth_ok=deg>=SUCCESS_FRAC*TARGET,truth_ok70=deg>=70,net_calls=per.calls,
               sim_s=round(env.clock(),1),wall_s=round(time.time()-t0,1),llm_calls=0)
    rec['selfcheck_agree']=bool(rec['ok'])==bool(rec['truth_ok'])
    try:env.tw.render.close();env.tw.render=None
    except Exception:pass
    if verbose:print(rec)
    return rec

if __name__=='__main__':
    import argparse,json
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,default=100);ap.add_argument('--oracle',action='store_true')
    ap.add_argument('--theta',default='');ap.add_argument('--error',default='random');ap.add_argument('--attempts',type=int,default=1)
    a=ap.parse_args()
    net=KeypointNet(np.load(a.theta)) if a.theta else KeypointNet(K.init_theta(np.random.default_rng(0)))
    r=run_episode(net,a.seed,a.error,attempts=a.attempts,diag=True,verbose=True,oracle=a.oracle)
    print(json.dumps(r,default=float))
