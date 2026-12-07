"""Follow-up 2: a subclass of the harness Skills (harness/skills.py is imported unchanged) with a held-turn arc that does
not give up as early. Robot signals only: the planning model's IK, joint readings, the gripper's holding state.

Diagnosis that motivated it (followup2/diag_turn.py, training seeds, twin ground truth): with the `side` approach the
rigid-follow arc (tool pitch turns with the lever, follow=1) runs out of IK at 40-50 deg because the tool pitch it
asks for exceeds what the arm can reach there, NOT because the position is unreachable. The harness then releases and
re-grasps; two re-grasps later the lever stands near vertical and the third re-grasp's approach pushes it to the stop.
The jaws pinch the lever across the hinge axis, so the lever can rotate between the pads: the pitch does not have to
follow the lever.

  _arc (pitch_cap): if the follow pitch has no IK solution at the next step, try tool pitches between it and the
     present pitch (and a little below), keep the grasp point on the commanded circle and keep holding. Only if no
     pitch reaches the point does the arc stop (the caller then re-grasps as before).
  overcmd (deg): turn() is asked for target+overcmd; the arc ends early, as complete, when the joints stop tracking
     (tracking error above stop_ticks after the commanded angle passed the target) -> the part reached an end stop.
     Signal: joint readings vs command. (A Stall/Rejected before the target is still `blocked`, as in the harness.)
  arc trace: per step the commanded grasp point, the FK of the read joints, holding, the tool pitch used. Used by the
     pivot re-estimate in episode3 (robot signals only)."""
import math
import numpy as np
from skills import Skills,SkillError,rot,unit,register,pitch_of,FLOOR_LOW
from geom import GRIPPER,FLOOR_Z
from motion import Stall
from env import Rejected

class Skills2(Skills):
    def __init__(s,*a,pitch_cap=False,stop_ticks=0,stop_after=None,**k):
        super().__init__(*a,**k);s.regrasp_frac=None;s.max_near_shift=0.0;s.pitch_cap=pitch_cap;s.stop_ticks=stop_ticks;s.stop_after=stop_after;s.arc_trace=[]
    def _solve_pitch(s,g,want,cur):
        """IK for grasp point g: the wanted pitch first, then pitches stepping back toward (and past) the present one"""
        try:return s.mo.solve(g,want,roll=s.state['roll']),want
        except ValueError:
            if not s.pitch_cap:raise
        lo=min(want,cur)-0.6;cands=sorted(set(np.round(np.r_[np.linspace(want,cur,6)[1:],np.arange(cur-0.1,lo,-0.1)],3)),key=lambda p:abs(p-want))
        for p in cands:
            p=float(max(-0.2,min(1.55,p)))
            try:return s.mo.solve(g,p,roll=s.state['roll']),p
            except ValueError:continue
        raise ValueError('no pitch reaches the arc point')
    def _arc(s,P,ax,deg,step,follow):
        st=s.state;g0=st['grasp'];a0=st.get('a_follow',st['approach']);p0=st['pitch'];n=max(1,int(math.ceil(abs(deg)/step)));got=0.0
        base=st.get('turned',0.0)   # degrees already done in this turn() call (re-grasps)
        for i in range(1,n+1):
            th=math.radians(deg)*i/n;R=rot(ax,th);g=P+R@(g0-P)
            a=R@a0;want=max(-0.2,min(1.55,p0+follow*(math.asin(max(-1,min(1,-a[2])))-p0)))
            try:tg,pitch=s._solve_pitch(g,want,st['pitch'])
            except ValueError:return got
            try:r=s.mo.joints(tg,f'turn {math.degrees(th):.0f}',tol=90)
            except (Stall,Rejected) as e:
                if s.stop_after is not None and base+got>=s.stop_after:
                    s.log(f'  end stop at {base+got:.0f} deg (joints stopped tracking: {e})');st['turned']=base+got;raise SkillError('end_stop')
                raise SkillError('blocked',stage=f'turn {math.degrees(th):.0f}',detail=str(e))
            if not s.mo.holding():raise SkillError('dropped',stage=f'turn {math.degrees(th):.0f}')
            terr=max(abs(r[k]-tg[k]) for k in '1234')
            s.arc_trace.append(dict(th=math.degrees(th)+base,g=np.asarray(g).tolist(),g_read=s.m.grasp_point(r).tolist(),pitch=pitch,want=want,terr=int(terr)))
            st['grasp']=g;st['pitch']=pitch;st['a_follow']=a;st['approach']=s.approach_dir(pitch,g) if abs(pitch-want)>1e-6 else a
            got=math.degrees(th)
            if s.stop_ticks and s.stop_after is not None and base+got>=s.stop_after and terr>s.stop_ticks:
                s.log(f'  end stop at {base+got:.0f} deg (tracking error {terr} ticks)');st['turned']=base+got;raise SkillError('end_stop')
        return got
    def turn(s,pivot,axis,deg,measure=None,range_regrasp=False,lag_comp=False,**k):
        """harness turn unchanged unless measure / range_regrasp / lag_comp are given (then turn2)"""
        s.state.pop('a_follow',None);s.state['end_stop']=False;s.turn_log=[]
        f=s.turn2 if (measure or range_regrasp or lag_comp) else super().turn
        try:return f(pivot,axis,deg,**k) if f==super().turn else f(pivot,axis,deg,measure=measure,range_regrasp=range_regrasp,lag_comp=lag_comp,regrasp_frac=s.regrasp_frac,**k)
        except SkillError as e:
            if e.info.get('what')!='end_stop':raise
            s.state['end_stop']=True;return s.state['turned']
    def turn2(s,pivot,axis,deg,step=10,follow=1.0,regrasp=3,approach=None,offset=None,measure=None,range_regrasp=False,lag_comp=False,regrasp_frac=None):
        """Skills.turn (ratchet) with three changes, each optional, all robot signals:
          measure(seg)->deg: at every re-grasp the part is observed anyway; its angle is measured from that view
             (keypoints) and the turn continues from the MEASURED angle, not the sum of commanded arcs. If the
             measured angle already reaches the target, the turn ends without a further re-grasp.
          range_regrasp: the re-grasp tool pitch is the one whose planned held arc covers most of what is left
             (plan_arc_range, planning-model IK) instead of the named approach of the first grasp.
          regrasp_frac: re-grasp at this fraction of the observed root->tip span instead of its middle (frozen rule:
             away from the hub; the middle of a raised lever put the moving jaw on the valve body in dev episodes).
          lag_comp: the next arc is commanded as (left)/(measured/commanded of the previous arc), clipped to x1.4."""
        P=np.asarray(pivot,float);ax=unit(axis);done=0.0;total=float(deg);s.state['turned']=0.0;ratio=1.0
        approach=approach or s.state.get('approach_name','side');offset=s.state.get('offset',0.0) if offset is None else offset
        for k in range(regrasp+1):
            left=total-done;cmd=min(left/ratio,1.4*left) if lag_comp else left
            got=s._arc(P,ax,cmd,step,follow);prev=done;done+=got;s.state['turned']=done
            s.log(f'  turned {done:.0f}/{total:.0f} deg with grasp {k} (arc {got:.0f}/{cmd:.0f})')
            s.turn_log.append(dict(k=k,cmd=round(cmd,1),got=round(got,1)))
            if got>=cmd-1e-6:return done
            if got<1e-6 and k>0:raise SkillError('unreachable',stage=f'turn at {done:.0f} deg (no progress after re-grasp)')
            if k==regrasp:break
            seg=s.state['seg']
            def turned_by(a):
                R=rot(ax,math.radians(a));return dict(seg,P=(np.asarray(seg['P'])-P)@R.T+P,ctr=(R@(np.asarray(seg['ctr'])-P)+P).tolist(),axis=(R@np.asarray(seg['axis'])).tolist())
            s.release();s.retreat(0.05)
            obs=None
            for back in (got,got/2,0.0):
                try:obs=s.observe(turned_by(back));break
                except SkillError as e:s.log(f'  re-observe at {back:.0f} failed: {e.info["what"]}')
            if obs is None:raise SkillError('unreachable',stage=f'regrasp at {done:.0f} deg (part not found)')
            if regrasp_frac is not None:
                Ro,To=np.asarray(obs['root'],float),np.asarray(obs['tip'],float)
                if np.linalg.norm(To-P)<np.linalg.norm(Ro-P):Ro,To=To,Ro   # root = end nearer the pivot
                mid=(Ro+To)/2;off=np.asarray(obs['ctr'],float)-mid;obs=dict(obs,ctr=(Ro+regrasp_frac*(To-Ro)+off).tolist())
            if measure is not None:
                try:m=measure(obs)
                except Exception:m=None
                if m is not None and not -30<=m+0<=150:m=None   # implausible reading (wrong part / ends confused): keep the commanded count
                if m is not None:
                    s.turn_log[-1].update(measured=round(m,1))
                    if got>5 and m-prev>1:ratio=max(1/1.4,min(1.0,(m-prev)/got))
                    done=m;s.state['turned']=done;s.log(f'  measured {m:.0f} deg after the arc (ratio {ratio:.2f})')
                    if done>=(s.stop_after if s.stop_after is not None else total-2):return done
            tries=[]
            if range_regrasp:
                from skills import pitch_of
                pr,rs=s.range_pitch(obs,P,ax,total-done,pitch_of(approach))
                s.turn_log[-1].update(range_pitch=pr)
                if pr is not None:tries.append(pr)
            tries+=[approach,'oblique','side','steep']
            for app in tries:
                try:
                    s.grasp(obs,app,offset,observe=False);P=P+s.state['reg']
                    gr=np.asarray(s.state['grasp'])-P;gr=gr-ax*(gr@ax)
                    s.turn_log[-1].update(regrasp_r_mm=round(float(np.linalg.norm(gr))*1000,1),obs_r_mm=round(float(np.linalg.norm((np.asarray(obs['ctr'])-P+s.state['reg'])-ax*((np.asarray(obs['ctr'])-P+s.state['reg'])@ax)))*1000,1),
                                          reg_mm=round(float(np.linalg.norm(s.state['reg']))*1000,1),obs_len_mm=round(float(np.linalg.norm(np.asarray(obs['tip'])-np.asarray(obs['root'])))*1000,1))
                    break
                except SkillError as e:
                    if e.info['what'] not in('unreachable','empty_grasp','target_lost'):raise
                    s.log(f'  re-grasp {app if isinstance(app,str) else f"pitch {app:.2f}"} failed: {e.info["what"]}')
                    try:s.retreat(0.05)
                    except Exception:pass
            else:raise SkillError('unreachable',stage=f'regrasp at {done:.0f} deg')
        raise SkillError('unreachable',stage=f'turn stopped at {done:.0f} deg',turned=done)
    def grasp(s,ref,approach='top',offset=0.0,dz=0.0,standoff=0.07,servo=3,observe=True):
        """copy of harness Skills.grasp; one change when s.max_near_shift is set: a servo correction at the 4 cm
        stand-off larger than that (m) is not applied (the near view of a raised lever has few points and its
        registration jumps by 2-3 cm, which drove the insert into the lever). Signal: the servo's own correction."""
        s.state.pop('a_follow',None)
        s.mo.lease(90)
        seg=s.observe(ref) if observe else ref
        pitch=pitch_of(approach);g,close=s.grasp_geom(seg,approach,offset,dz);a=s.approach_dir(pitch,g)
        s.log(f'  grasp {approach} g={np.round(g,3).tolist()} close={np.round(close,2).tolist()}')
        s.mo.gripper(GRIPPER['open'])
        try:pre=s.mo.solve(g-a*standoff,pitch,close)
        except ValueError as e:raise SkillError('unreachable',stage='pregrasp',detail=str(e),g=g.tolist())
        s.mo.joints(pre,'pregrasp');roll=pre['5']
        # eye-in-hand servo, in stages: re-measure the target at each standoff and re-aim. Near the edge of the
        # workspace a few cm of joint-zero error bends the Jacobian a lot, so a long blind insert drifts; staged
        # re-measurement bounds the blind part to the last few cm (the camera cannot see closer than 12 cm).
        reg=np.zeros(3)   # total eye-in-hand correction: anything else measured from afar (a hinge pivot) shifts with it
        ext=sorted(seg.get('ext_cm',[1,1,1]),reverse=True);axis=seg['axis'] if ext[0]>2.5*max(ext[1],0.5) else None
        cur=standoff
        for so in (standoff,0.04):
            if so<cur:
                try:s.mo.line(g-a*cur,g-a*so,pitch,roll,label='approach')
                except ValueError as e:raise SkillError('unreachable',stage='approach',detail=str(e))
                except (Stall,Rejected) as e:raise SkillError('blocked',stage='approach',detail=str(e))
                cur=so
            for k in range(servo if so==standoff else 2):
                seg2=s.per.locate(seg,near=True)
                if seg2 is None:break
                t=register(seg['P'],seg2['P'],axis=axis);d=np.linalg.norm(t)
                if s.max_near_shift and so<standoff and d>s.max_near_shift:
                    s.log(f'  servo @{so*100:.0f}cm {k}: shift {d*1000:.1f} mm rejected (> {s.max_near_shift*1000:.0f} mm)');s.state['near_rejects']=s.state.get('near_rejects',0)+1;break
                s.log(f'  servo @{so*100:.0f}cm {k}: target shifted {d*1000:.1f} mm in the hand view ({len(seg2["P"])} pts)')
                g=g+t;seg=dict(seg,P=np.asarray(seg['P'])+t,ctr=(np.asarray(seg['ctr'])+t).tolist());reg=reg+t
                if d<0.003:break
                try:s.mo.joints(s.mo.solve(g-a*cur,pitch,roll=roll),'servo')
                except ValueError as e:raise SkillError('unreachable',stage='servo',detail=str(e))
        g[2]=max(g[2],FLOOR_LOW)
        try:s.mo.line(g-a*cur,g,pitch,roll,label='insert')
        except ValueError as e:raise SkillError('unreachable',stage='insert',detail=str(e))
        except (Stall,Rejected) as e:raise SkillError('blocked',stage='insert',detail=str(e))
        ticks,holding=s.mo.close()
        s.state.update(grasp=g,pitch=pitch,roll=roll,approach=a,holding=holding,seg=seg,jaw=ticks,approach_name=approach,offset=offset,reg=reg)
        if not holding:
            s.mo.gripper(GRIPPER['open']);s.retreat(0.05)
            raise SkillError('empty_grasp',jaw=ticks)
        s.log(f'  holding (jaw {ticks})');return seg

    # ------------------------------------------------------------------ planning-model helpers (no motion)
    def plan_arc_range(s,seg,pivot,axis,pitch,need,step=5,raw=None,standoff=0.07):
        """degrees a rigid-follow held arc can go (planning-model IK only) if the part is grasped at this tool pitch:
        pregrasp, insert, then the grasp point on the circle about the hinge with the pitch turning with the part.
        None if the grasp itself has no IK solution."""
        raw=dict(raw or s.env.raw());ax=unit(axis);P=np.asarray(pivot,float)
        try:
            g0,close=s.grasp_geom(seg,float(pitch));a0=s.approach_dir(float(pitch),g0)
            pre=s.mo.solve(g0-a0*standoff,float(pitch),close,raw=raw);roll=pre['5'];s.mo.solve(g0,float(pitch),roll=roll,raw=raw)
        except ValueError:return None
        got=0
        for th in range(step,int(need)+step,step):
            R=rot(ax,math.radians(th));g=P+R@(g0-P);a=R@a0;pp=max(-0.2,min(1.55,math.asin(max(-1,min(1,-a[2])))))
            try:s.mo.solve(g,pp,roll=roll,raw=raw)
            except ValueError:break
            got=th
        return got
    def range_pitch(s,seg,pivot,axis,need,prefer,pitches=None):
        """the grasp pitch whose planned held arc covers the most of `need` degrees; among those that cover all of it,
        the one nearest the preferred pitch"""
        pitches=np.round(np.arange(-0.2,1.0,0.1),2) if pitches is None else pitches;rs={}
        for p in pitches:
            r=s.plan_arc_range(seg,pivot,axis,p,need)
            if r is not None:rs[float(p)]=r
        if not rs:return None,rs
        best=max(min(r,need) for r in rs.values())
        p=min((p for p,r in rs.items() if min(r,need)>=best),key=lambda p:abs(p-prefer))
        return p,rs
