"""Follow-up 2: copy of followup/episode2.run_episode (itself a copy of phase3/episode.run_episode) with
  (1) Skills2 (skills2.py): a held turn that caps the tool pitch instead of stopping, optional over-command with
      end-stop detection from joint tracking (robot signals only);
  (2) verify2: the self-check angle is the SIGNED rotation about the hinge axis between the first-look lever and the
      lever measured by the keypoint net at the check pose, with root/tip ordered by which end is nearer the pivot
      (robot signals only: keypoints + planning model). The old verify used the unsigned angle between root->tip
      directions as the net ordered them, which reads 180-x when the net swaps the ends of a near-vertical lever;
  (3) optional pivot re-estimate (pivot_fix) from the first look and the lever line measured after a partial turn
      (both lines pass through the hinge axis).
Instrumentation (ground truth for scoring only) is the same as episode2 (clean_ok = >= 72 deg of new angle gained
while the gripper reported holding)."""

import sys,time,warnings,math
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent));sys.path.insert(0,str(HERE.parent/'followup'));sys.path.insert(0,str(HERE))
import numpy as np
warnings.filterwarnings('ignore')
import episode as E
from episode import look_pose,LOOK,LOOK_D,TARGET,SUCCESS_FRAC,graspable_part,verify,project_true,gt_keypoints_world
from kp import KeypointPerceiver,lever_seg,hinge_from,lever_angle
from env import SimEnv,Rejected
from geom import Model,GRIPPER
from skills import Skills,SkillError,rot,unit,hinge_angle
from skills2 import Skills2
from motion import Stall
import approach as A

NOHOLD_FAIL=('blocked','Stall','unreachable','Rejected')

def oriented_angle(R0,T0,R1,T1,pivot,axis):
    """signed lever rotation (deg, + = tip up) about the hinge axis from (R0,T0) to (R1,T1); the measured ends are
    ordered so that the root is the end nearer the pivot (the keypoint net's own order is not trusted)"""
    R1,T1=np.asarray(R1,float),np.asarray(T1,float);sw=bool(np.linalg.norm(T1-pivot)<np.linalg.norm(R1-pivot))
    if sw:R1,T1=T1,R1
    ax=unit(axis);p0=np.subtract(T0,R0);p1=T1-R1;p0=p0-ax*(ax@p0);p1=p1-ax*(ax@p1)
    return math.degrees(math.atan2(ax@np.cross(p0,p1),p0@p1)),sw

def line_pivot(R0,T0,R1,T1,pivot,axis,max_shift=0.025):
    """intersection of the lines R0-T0 and R1-T1 projected on the plane normal to the axis through pivot; None if
    the lines are near parallel or the result moves the pivot by more than max_shift"""
    ax=unit(axis);e1=unit(np.subtract(T0,R0)-ax*(ax@np.subtract(T0,R0)));e2=np.cross(ax,e1)
    def P2(X):d=np.asarray(X,float)-pivot;return np.array([d@e1,d@e2])
    a0,b0,a1,b1=P2(R0),P2(T0),P2(R1),P2(T1);u=b0-a0;v=b1-a1
    A=np.c_[u,-v]
    if abs(np.linalg.det(A))<1e-6 or abs(math.degrees(math.atan2(u[0]*v[1]-u[1]*v[0],u@v)))<12:return None
    s_,t=np.linalg.solve(A,a1-a0);x=a0+s_*u;new=np.asarray(pivot,float)+x[0]*e1+x[1]*e2
    return new if np.linalg.norm(new-pivot)<=max_shift else None

def oracle_hinge(tw,g):
    """DIAGNOSTIC ONLY: true hinge point/axis expressed in the planning frame, anchored at the commanded grasp point g
    (= where the planning model believes the jaws are) via the true jaw-lever contact points"""
    d,m=tw.d,tw.m;b=d.body('valve_lever');M=b.xmat.reshape(3,3);ax=M@m.jnt_axis[m.joint('valve').id]
    lev=m.geom('lever').id;jaw={m.body('moving_jaw_so101_v1_link').id,m.body('gripper_link').id}
    C=[c.pos.copy() for c in d.contact[:d.ncon] if (c.geom1==lev and m.geom_bodyid[c.geom2] in jaw) or (c.geom2==lev and m.geom_bodyid[c.geom1] in jaw)]
    if not C:return None
    RB=d.body('B').xmat.reshape(3,3);v=RB.T@(np.mean(C,0)-b.xpos)
    a=RB.T@ax;a=a if a@[0,1,0]>=0 else -a   # hinge_from's axis convention (axis x lever = up) for a lever pointing at the robot
    return np.asarray(g,float)-v,unit(a)

def verify2(sk,per,R0,T0,pivot,axis,got,info):
    """router.Harness.verify port as in episode.verify, but the angle is oriented_angle. The look poses are still
    predicted from the hinge model; the measured angle never uses the commanded arc."""
    seg0=lever_seg(R0,T0);cands=[]
    for a in (min(got,TARGET+10),TARGET,0.7*TARGET,0.35*TARGET,0.0):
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
            ang,sw=oriented_angle(R0,T0,seg['root'],seg['tip'],pivot,axis)
            info.update(old_angle=round(lever_angle(R0,T0,seg['root'],seg['tip']),1),swapped=sw,look_at=round(a,1),root=np.round(seg['root'],4).tolist(),tip=np.round(seg['tip'],4).tolist())
            return ang>=SUCCESS_FRAC*TARGET,ang
        sk.release();sk.rest()
    return False,None

def run_episode(net,seed,error='random',jitter=True,attempts=1,policy=None,fallback=True,approach_override=None,
                diag=True,verbose=False,delta=None,servo_abort_mm=0.0,abort_for=('side',),
                pitch_cap=False,overcmd=0.0,stop_ticks=0,new_verify=True,pivot_fix=False,oracle_pivot=False,regrasp=3,range_first=False,range_later=False,measure_turn=False,range_regrasp=False,lag_comp=False,regrasp_frac=None,max_near_shift=0.0):
    t0=time.time();env=SimEnv('valve',seed,error,delta=delta);m=Model()
    per=KeypointPerceiver(env,m,net)
    import re
    logs=[];abort=dict(armed=False)
    def logf(*x):
        (print if verbose else (lambda *y:None))(*x);logs.append(x)
        if abort['armed']:
            mm=re.search(r'servo @7cm 0: target shifted ([\d.]+) mm',' '.join(map(str,x)))
            if mm and float(mm.group(1))>servo_abort_mm:abort['armed']=False;raise SkillError('precheck_shift',shift=float(mm.group(1)))
    sk=Skills2(env,m,per,log=logf,pitch_cap=pitch_cap,stop_ticks=stop_ticks);sk.regrasp_frac=regrasp_frac;sk.max_near_shift=max_near_shift
    rec=dict(seed=seed,error=error,attempts=[],ok=False,claim_deg=None)
    deg=lambda:float(env.truth().get('valve_deg',0.0))
    # --- instrumentation: hold intervals (truth read for scoring only)
    hold=dict(on=False,start=0.0,deg=0.0,n=0);oc=sk.mo.close;og=sk.mo.gripper;held=[False];att_held=[False]
    def close():
        g,h=oc()
        if h and not hold['on']:hold.update(on=True,start=deg(),n=hold['n']+1)
        held[0]|=bool(h);att_held[0]|=bool(h);return g,h
    def gripper(target,*a,**k):
        if hold['on'] and target>env.raw()['6']:hold['deg']+=deg()-hold['start'];hold['on']=False
        return og(target,*a,**k)
    sk.mo.close=close;sk.mo.gripper=gripper
    # per gateway command: positive valve progress while NOT holding = push (sampled after every command)
    osend=env.send;tr=dict(last=deg(),push_up=0.0,hold_up=0.0);hwm=dict(top=deg(),hold=0.0,push=0.0)
    def send(c,*a,**k):
        try:return osend(c,*a,**k)
        finally:
            d=deg();inc=d-tr['last'];tr['last']=d
            if inc>0:tr['hold_up' if hold['on'] else 'push_up']+=inc
            if d>hwm['top']:hwm['hold' if hold['on'] else 'push']+=d-hwm['top'];hwm['top']=d
    env.send=send
    look,ld=look_pose(seed,jitter);failed=set();held_cmd=0.0
    def pick(f,kp,seg,pivot,axis):
        if approach_override:return approach_override,None
        if policy is None:return getattr(net,'approach','oblique'),None
        sf=A.scene_features(f,m,seg);pre=A.precheck(sk,seg,pivot,axis,kp.get('cloud'),env.raw())
        ap,lg=policy.choose(sf,pre,failed)
        return ap,dict(sf=np.round(sf,3).tolist(),pre={k:np.round(v,2).tolist() for k,v in pre.items()},logits={k:round(v,2) for k,v in lg.items()},failed=sorted(failed))
    try:
        sk.mo.lease(90)
        try:sk.mo.look(look,ld)
        except ValueError:sk.mo.look(LOOK,LOOK_D)
        f,kp=per.detect()
        if diag:
            uvt=project_true(env.tw,np.array(gt_keypoints_world(env.tw)))
            rec['diag_first']=dict(px_err=None if kp is None else np.linalg.norm(kp['uv']-uvt,axis=1).round(1).tolist())
        if kp is None or not graspable_part(kp['P3'][0],kp['P3'][1]):
            rec['attempts'].append(dict(err='nothing_found'));raise StopIteration
        R0,T0=kp['P3'][0].copy(),kp['P3'][1].copy();pivot,axis=hinge_from(R0,T0)
        seg=lever_seg(R0,T0,kp.get('cloud'));todo=TARGET;cur=0.0
        for k in range(attempts):
            err=None;att_held[0]=False;sk.state['turned']=0.0
            ap,info=pick(f,kp,seg,pivot,axis)
            if (range_later and k>0 and cur>=10) or (range_first and k==0):
                # grasp pitch from the planning model: the one whose held rigid-follow arc covers most of what is left
                from skills import pitch_of
                pr,rs=sk.range_pitch(seg,pivot,axis,todo,pitch_of(ap) if isinstance(ap,str) else float(ap))
                if pr is not None:info=dict(info or {},range_pitch=pr,ranges=rs,named=ap);ap=pr
            aborted=[]
            try:
                # servo pre-check (robot signal, no contact yet): at the 7 cm stand-off the eye-in-hand servo's first
                # correction measures how far off the planning model is at this arm configuration. Above the threshold
                # (calibrated on training episodes, calib_servo_threshold.py) the approach is abandoned before the
                # insert and the next-ranked approach is used in the SAME attempt.
                for _ in range(len(A.APPROACHES)):
                    abort['armed']=bool(servo_abort_mm>0 and ap in abort_for)
                    try:sk.grasp(seg,ap,0.0);break
                    except SkillError as e:
                        if e.info.get('what')!='precheck_shift':raise
                        aborted.append((ap,e.info['shift']));failed.add(ap)
                        from skills import pitch_of
                        g,_=sk.grasp_geom(seg,ap);a=sk.approach_dir(pitch_of(ap),g)
                        sk.state.update(grasp=g-a*0.07,approach=a,pitch=pitch_of(ap),roll=env.raw()['5']);sk.release();sk.retreat(0.06)
                        ap,info=pick(f,kp,seg,pivot,axis)
                abort['armed']=False
                piv=pivot+sk.state['reg']
                if oracle_pivot:   # DIAGNOSTIC ONLY (ground truth): the true hinge mapped into the planning frame via the grasp
                    o=oracle_hinge(env.tw,sk.state['grasp'])
                    if o is not None:rec.setdefault('oracle_pivot',[]).append(dict(est=np.round(piv,4).tolist(),true=np.round(o[0],4).tolist()));piv,axis=o
                sk.stop_after=todo if overcmd>0 else None;cur0=cur;meas=(lambda sg,cur0=cur0:oriented_angle(R0,T0,sg['root'],sg['tip'],pivot,axis)[0]-cur0) if measure_turn else None
                sk.turn(piv,axis,todo+overcmd,regrasp=regrasp,measure=meas,range_regrasp=range_regrasp,lag_comp=lag_comp)
            except SkillError as e:err=e.info.get('what')
            except (Stall,Rejected) as e:err=type(e).__name__
            except Exception as e:err='exception:'+repr(e)[:120]
            turned=float(sk.state.get('turned',0.0) or 0.0);held_cmd+=turned;got=cur+turned
            sk.release();sk.retreat()
            vinfo={}
            try:ok,ang=verify2(sk,per,R0,T0,pivot,axis,got,vinfo) if new_verify else verify(sk,per,R0,T0,pivot,axis,got)
            except Exception as e:ok,ang=False,None;err=(err or '')+' verify:'+repr(e)[:80]
            abort['armed']=False
            rec['attempts'].append(dict(approach=ap,aborted=aborted,policy=info,err=err,held=att_held[0],turned=round(turned,1),cmd_deg=round(got,1),claim_ok=bool(ok),
                                        claim_deg=None if ang is None else round(ang,1),truth_deg=round(deg(),2),end_stop=bool(sk.state.get('end_stop')),verify=vinfo,
                                        turn_log=getattr(sk,'turn_log',[]),pitch_capped=sum(abs(t['pitch']-t['want'])>1e-6 for t in sk.arc_trace),max_terr=max([t['terr'] for t in sk.arc_trace]+[0])))
            sk.arc_trace=[]
            rec['claim_deg']=ang;rec['ok']=bool(ok)
            if ok or k==attempts-1:break
            if fallback and not att_held[0] and (err or '').split(' ')[0] in NOHOLD_FAIL:failed.add(ap)
            sk.release();sk.retreat();sk.rest()
            try:sk.mo.look(look,ld)
            except ValueError:sk.mo.look(LOOK,LOOK_D)
            f,kp=per.detect()
            if kp is None:break
            Rn,Tn=kp['P3'][0],kp['P3'][1];cur=oriented_angle(R0,T0,Rn,Tn,pivot,axis)[0] if new_verify else lever_angle(R0,T0,Rn,Tn)
            if new_verify and min(np.linalg.norm(Rn-R0),np.linalg.norm(Tn-R0))<=0.03 and np.linalg.norm(Rn-R0)>np.linalg.norm(Tn-R0):Rn,Tn=Tn,Rn
            if np.linalg.norm(Rn-R0)>0.03:cur=0.0;Rn,Tn=R0,T0
            elif pivot_fix and abs(cur)>=15:
                # both lever lines (first look, this look; same look pose, so the same planning-model error) pass
                # through the hinge axis: their intersection in the plane normal to the axis is the pivot
                pn=line_pivot(R0,T0,Rn,Tn,pivot,axis)
                rec.setdefault('pivot_fix',[]).append(dict(at=round(cur,1),old=np.round(pivot,4).tolist(),new=None if pn is None else np.round(pn,4).tolist()))
                if pn is not None:pivot=pn
            todo=max(15.0,TARGET-cur);seg=lever_seg(Rn,Tn,kp.get('cloud'))
    except StopIteration:pass
    except Exception as e:rec['crash']=repr(e)[:200]
    final=deg()
    if hold['on']:hold['deg']+=final-hold['start'];hold['on']=False
    rec.update(held=held[0],truth_deg=round(final,2),truth_ok=final>=SUCCESS_FRAC*TARGET,truth_ok70=final>=70,net_calls=per.calls,
               sim_s=round(env.clock(),1),wall_s=round(time.time()-t0,1),llm_calls=0,
               held_deg=round(hold['deg'],2),push_deg=round(final-hold['deg'],2),holds=hold['n'],held_cmd_deg=round(held_cmd,1))
    d=deg();inc=d-tr['last']
    if inc>0:tr['hold_up' if hold['on'] else 'push_up']+=inc
    rec.update(push_up_deg=round(tr['push_up'],2),hold_up_deg=round(tr['hold_up'],2),clean_deg=round(final-tr['push_up'],2))
    if d>hwm['top']:hwm['hold' if hold['on'] else 'push']+=d-hwm['top'];hwm['top']=d
    rec.update(hwm_hold_deg=round(hwm['hold'],2),hwm_push_deg=round(hwm['push'],2))
    rec['clean_ok']=bool(rec['truth_ok'] and hwm['hold']>=SUCCESS_FRAC*TARGET)           # MAIN: >= 72 deg of new valve angle gained while held
    rec['clean_ok_strict']=bool(rec['truth_ok'] and final-tr['push_up']>=SUCCESS_FRAC*TARGET)   # every pushed degree removed (also re-lifts after fall-back)
    rec['clean_ok_v0']=bool(rec['truth_ok'] and hold['deg']>=SUCCESS_FRAC*TARGET)        # first definition (training reward)
    rec['selfcheck_agree']=bool(rec['ok'])==bool(rec['truth_ok'])
    import re   # robot-side signal, logged for analysis: the eye-in-hand servo's first correction at the 7 cm stand-off
    sh=[float(m.group(1)) for x in logs for m in [re.search(r'servo @7cm 0: target shifted ([\d.]+) mm',' '.join(map(str,x)))] if m]
    rec['servo7_first_mm']=sh[0] if sh else None
    try:env.tw.render.close();env.tw.render=None
    except Exception:pass
    if verbose:print(rec)
    return rec
