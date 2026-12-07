"""Copy of phase3/episode.run_episode with (1) a per-scene approach policy (approach.py) + the blocked-without-holding
fallback, and (2) instrumentation for the clean-turn metric. The frozen procedure, keypoint net, verify and retry
logic are otherwise unchanged (imported from episode.py).

Clean-turn instrumentation (ground truth, scoring only, never fed to the robot): every interval in which the robot's
gripper reported holding (Motion.close -> held) until the jaw was opened again, the true valve angle at its start and
end is recorded. held_deg = sum of the true angle progress inside those intervals; push_deg = the rest of the final
angle. MAIN metric (clean_ok): high-water mark of the true valve angle, sampled after every gateway command; each rise
of the mark is attributed to 'held' if the gripper was holding at that moment, else to 'push'. clean_ok = final >= 72
AND held rises (hwm_hold_deg) >= 72: at least 72 deg of NEW angle was gained with the part in the gripper. (The twin
lever falls back when released, so re-lifting it to a previous height is not counted again.)
clean_ok_strict: push_up_deg = sum of POSITIVE true-angle increments, sampled after every gateway command, while the gripper was
not holding. clean_deg = final - push_up_deg; clean_ok_strict = final >= 72 AND clean_deg >= 72 (still a success with every
pushed degree removed). clean_ok_v0 (final >= 72 AND held_deg >= 72) was the first definition, used in the ap1 training
reward; it over-counts when the lever is lifted while held, falls back on release, and is lifted again. Also logged: held_cmd_deg, the robot's own commanded arc
while holding (Skills.state['turned'] per attempt), which is what can be recovered from the baseline's console log."""
import sys,time,warnings
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent));sys.path.insert(0,str(HERE))
import numpy as np
warnings.filterwarnings('ignore')
import episode as E
from episode import look_pose,LOOK,LOOK_D,TARGET,SUCCESS_FRAC,graspable_part,verify,project_true,gt_keypoints_world
from kp import KeypointPerceiver,lever_seg,hinge_from,lever_angle
from env import SimEnv,Rejected
from geom import Model,GRIPPER
from skills import Skills,SkillError
from motion import Stall
import approach as A

NOHOLD_FAIL=('blocked','Stall','unreachable','Rejected')

def run_episode(net,seed,error='random',jitter=True,attempts=1,policy=None,fallback=True,approach_override=None,
                diag=True,verbose=False,delta=None,servo_abort_mm=0.0,abort_for=('side',)):
    t0=time.time();env=SimEnv('valve',seed,error,delta=delta);m=Model()
    per=KeypointPerceiver(env,m,net)
    import re
    logs=[];abort=dict(armed=False)
    def logf(*x):
        (print if verbose else (lambda *y:None))(*x);logs.append(x)
        if abort['armed']:
            mm=re.search(r'servo @7cm 0: target shifted ([\d.]+) mm',' '.join(map(str,x)))
            if mm and float(mm.group(1))>servo_abort_mm:abort['armed']=False;raise SkillError('precheck_shift',shift=float(mm.group(1)))
    sk=Skills(env,m,per,log=logf)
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
                piv=pivot+sk.state['reg'];sk.turn(piv,axis,todo)
            except SkillError as e:err=e.info.get('what')
            except (Stall,Rejected) as e:err=type(e).__name__
            except Exception as e:err='exception:'+repr(e)[:120]
            turned=float(sk.state.get('turned',0.0) or 0.0);held_cmd+=turned;got=cur+turned
            sk.release();sk.retreat()
            try:ok,ang=verify(sk,per,R0,T0,pivot,axis,got)
            except Exception as e:ok,ang=False,None;err=(err or '')+' verify:'+repr(e)[:80]
            abort['armed']=False
            rec['attempts'].append(dict(approach=ap,aborted=aborted,policy=info,err=err,held=att_held[0],turned=round(turned,1),cmd_deg=round(got,1),claim_ok=bool(ok),
                                        claim_deg=None if ang is None else round(ang,1),truth_deg=round(deg(),2)))
            rec['claim_deg']=ang;rec['ok']=bool(ok)
            if ok or k==attempts-1:break
            if fallback and not att_held[0] and (err or '').split(' ')[0] in NOHOLD_FAIL:failed.add(ap)
            sk.release();sk.retreat();sk.rest()
            try:sk.mo.look(look,ld)
            except ValueError:sk.mo.look(LOOK,LOOK_D)
            f,kp=per.detect()
            if kp is None:break
            Rn,Tn=kp['P3'][0],kp['P3'][1];cur=lever_angle(R0,T0,Rn,Tn)
            if np.linalg.norm(Rn-R0)>0.03:cur=0.0;Rn,Tn=R0,T0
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
