"""Follow-up 3: Skills3 = followup2 Skills2 + two first-grasp rules and an exact speed-up. Robot signals only.

Diagnosis (followup3/diag_first.py, TRAINING seeds 62000+ sd 0.06 / 63000+ sd 0.04, twin ground truth for diagnosis
only): of the episode-level grasps whose jaw closing axis (grasp_geom: thinnest local extent across the approach)
came out TILTED (|z| of the closing axis > 0.6) with a near-horizontal approach, 16 of 19 ended `blocked` at the
first insert step: one jaw sits on top of the lever and presses it onto its lower stop (true valve -3 deg), the joints
stop tracking (Stall, ~100 ticks). Untilted grasps: 5 blocked of 66. After the block the arm went straight from the
stalled insert pose to the next look pose (the harness retreat is a no-op when no grasp has been recorded yet) and
swept the lever up by 3-32 deg, so the next approach met a raised lever.

  tilt_max     for approaches with tool pitch < 0.9 rad, closing axes with |z| > tilt_max are not candidates
               (frozen hand rule; 0.6 sits between the observed good -0.48 and bad -0.69 values, training seeds).
  retract      when an approach/insert line is blocked (Stall/Rejected: the joints' own tracking error), back out
               along the incoming direction from where the arm actually is (FK of the read joints) before anything
               else moves, and record that pose so the episode's retreat continues from it.
  fast_range   range_pitch evaluates the pitch grid nearest-first and stops at the first pitch whose planned arc covers
               the whole need. Same choice as followup2's full scan (ties broken the same way), fewer IK calls."""
import math
import numpy as np
from skills import SkillError,unit,pitch_of,FLOOR_LOW,rot,register
from geom import GRIPPER,FLOOR_Z
from motion import Stall
from env import Rejected
from skills2 import Skills2


class Skills3(Skills2):
    tilt_max=None;retract=False;fast_range=False;regrasp_far_mm=0.0

    def _regrasp_point(s,obs,P,regrasp_frac):
        """followup2's 65 % re-grasp point (unchanged rule), factored out"""
        if regrasp_frac is None:return obs
        Ro,To=np.asarray(obs['root'],float),np.asarray(obs['tip'],float)
        if np.linalg.norm(To-P)<np.linalg.norm(Ro-P):Ro,To=To,Ro   # root = end nearer the pivot
        mid=(Ro+To)/2;off=np.asarray(obs['ctr'],float)-mid;return dict(obs,ctr=(Ro+regrasp_frac*(To-Ro)+off).tolist())
    def turn2(s,pivot,axis,deg,step=10,follow=1.0,regrasp=3,approach=None,offset=None,measure=None,range_regrasp=False,lag_comp=False,regrasp_frac=None):
        """copy of followup2 Skills2.turn2; only change: the far_shift re-look in the re-grasp loop (regrasp_far_mm).
        Skills.turn (ratchet) with three changes, each optional, all robot signals:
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
            obs=s._regrasp_point(obs,P,regrasp_frac)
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
            relooked=False
            for app in tries:
                try:
                    try:s.grasp(obs,app,offset,observe=False)
                    except SkillError as e:
                        # follow-up 3 (regrasp_far_mm): the hand view at the 7 cm stand-off put the part > X mm from
                        # where the re-observation had it (the part moved after the look, e.g. fell back). Look again
                        # from the observe distance once and re-grasp from that fresh view, same approach.
                        if e.info['what']!='far_shift' or relooked:raise SkillError('target_lost' if e.info['what']=='far_shift' else e.info['what'],**{k:v for k,v in e.info.items() if k!='what'})
                        relooked=True;s.state['relooks']=s.state.get('relooks',0)+1
                        try:s.retreat(0.05)
                        except Exception:pass
                        obs=s.observe(dict(obs));obs=s._regrasp_point(obs,P,regrasp_frac)
                        s.turn_log[-1].update(relook=True)
                        s.grasp(obs,app,offset,observe=False)
                    P=P+s.state['reg']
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

    def grasp_geom(s,seg,approach,offset=0.0,dz=0.0):
        """harness Skills.grasp_geom (copied) with the tilt_max filter on the closing-axis candidates"""
        P=np.asarray(seg['P']);c=np.asarray(seg['ctr'],float).copy();ax=unit(seg['axis'])
        hax=ax.copy();hax[2]=0
        hax=unit(hax) if np.linalg.norm(hax)>0.3 else unit(np.r_[c[:2],0])
        L=np.ptp((P-c)@hax)
        g=c+hax*offset*L/2
        local=P[np.linalg.norm((P-g)[:,:2],axis=1)<0.02]
        if len(local)<10:local=P
        top=np.percentile(local[:,2],95)
        if pitch_of(approach)>0.9:
            h=top-FLOOR_Z;g[2]=top-min(0.025,max(0.004,h*0.45))
        a=s.approach_dir(pitch_of(approach),g)
        best=None;lim=s.tilt_max if (s.tilt_max is not None and pitch_of(approach)<0.9) else None
        for t in np.radians(np.arange(0,180,15)):
            u=unit(np.cross(a,[0,0,1])) if abs(a[2])<0.95 else np.array([1.0,0,0]);v=np.cross(a,u)
            d=math.cos(t)*u+math.sin(t)*v
            if lim is not None and abs(d[2])>lim:continue
            w=np.ptp(np.percentile((local-g)@d,[5,95]))
            if best is None or w<best[0]-1e-3:best=(w,d)
        g[2]=max(g[2]+dz,FLOOR_LOW)
        return g,unit(best[1])

    def _back_out(s,a,pitch,roll,dist=0.05):
        """after a blocked contact move: back out along -a from where the arm is (read joints), then record the pose"""
        here=np.asarray(s.m.grasp_point(s.env.raw()),float)
        s.mo.gripper(GRIPPER['open'])
        for tgt in (here-a*dist,here+np.r_[0,0,dist]):
            try:s.mo.line(here,tgt,pitch,roll,label='back out');here=tgt;break
            except Exception:continue
        s.state.update(grasp=here,pitch=pitch,roll=roll,approach=a,holding=False)
        s.state['backed_out']=s.state.get('backed_out',0)+1
        s.log(f'  blocked: backed out along the approach to {np.round(here,3).tolist()}')

    def grasp(s,ref,approach='top',offset=0.0,dz=0.0,standoff=0.07,servo=3,observe=True):
        """followup2 Skills2.grasp (copied); with s.retract the arm backs out along the approach after a blocked
        approach/insert line instead of leaving the jaw pressed on the part"""
        s.state.pop('a_follow',None)
        s.mo.lease(90)
        seg=s.observe(ref) if observe else ref
        pitch=pitch_of(approach);g,close=s.grasp_geom(seg,approach,offset,dz);a=s.approach_dir(pitch,g)
        s.log(f'  grasp {approach} g={np.round(g,3).tolist()} close={np.round(close,2).tolist()}')
        s.mo.gripper(GRIPPER['open'])
        try:pre=s.mo.solve(g-a*standoff,pitch,close)
        except ValueError as e:raise SkillError('unreachable',stage='pregrasp',detail=str(e),g=g.tolist())
        s.mo.joints(pre,'pregrasp');roll=pre['5']
        reg=np.zeros(3)
        ext=sorted(seg.get('ext_cm',[1,1,1]),reverse=True);axis=seg['axis'] if ext[0]>2.5*max(ext[1],0.5) else None
        cur=standoff
        from skills import register
        def blocked(stage,e):
            if s.retract:
                try:s._back_out(a,pitch,roll)
                except Exception as x:s.log(f'  back out failed: {x}')
            raise SkillError('blocked',stage=stage,detail=str(e))
        for so in (standoff,0.04):
            if so<cur:
                try:s.mo.line(g-a*cur,g-a*so,pitch,roll,label='approach')
                except ValueError as e:raise SkillError('unreachable',stage='approach',detail=str(e))
                except (Stall,Rejected) as e:blocked('approach',e)
                cur=so
            for k in range(servo if so==standoff else 2):
                seg2=s.per.locate(seg,near=True)
                if seg2 is None:break
                t=register(seg['P'],seg2['P'],axis=axis);d=np.linalg.norm(t)
                if s.regrasp_far_mm and not observe and so==standoff and k==0 and d*1000>s.regrasp_far_mm:
                    s.log(f'  servo @7cm 0: re-grasp target shifted {d*1000:.1f} mm ({len(seg2["P"])} pts) > {s.regrasp_far_mm:.0f} mm: part moved, look again')
                    raise SkillError('far_shift',shift=float(d))
                if s.max_near_shift and so<standoff and d>s.max_near_shift:
                    s.log(f'  servo @{so*100:.0f}cm {k}: shift {d*1000:.1f} mm rejected (> {s.max_near_shift*1000:.0f} mm)');s.state['near_rejects']=s.state.get('near_rejects',0)+1;break
                s.log(f'  servo @{so*100:.0f}cm {k}: target shifted {d*1000:.1f} mm in the hand view ({len(seg2["P"])} pts)')
                g=g+t;seg=dict(seg,P=np.asarray(seg['P'])+t,ctr=(np.asarray(seg['ctr'])+t).tolist());reg=reg+t
                if d<0.003:break
                try:s.mo.joints(s.mo.solve(g-a*cur,pitch,roll=roll),'servo')
                except ValueError as e:raise SkillError('unreachable',stage='servo',detail=str(e))
                except (Stall,Rejected) as e:
                    if not s.retract:raise
                    blocked('servo',e)
        g[2]=max(g[2],FLOOR_LOW)
        try:s.mo.line(g-a*cur,g,pitch,roll,label='insert')
        except ValueError as e:raise SkillError('unreachable',stage='insert',detail=str(e))
        except (Stall,Rejected) as e:blocked('insert',e)
        ticks,holding=s.mo.close()
        s.state.update(grasp=g,pitch=pitch,roll=roll,approach=a,holding=holding,seg=seg,jaw=ticks,approach_name=approach,offset=offset,reg=reg)
        if not holding:
            s.mo.gripper(GRIPPER['open']);s.retreat(0.05)
            raise SkillError('empty_grasp',jaw=ticks)
        s.log(f'  holding (jaw {ticks})');return seg

    def range_pitch(s,seg,pivot,axis,need,prefer,pitches=None):
        if s.fast_range=='coarse' and pitches is None:
            # coarse-to-fine (NOT identical to the full scan): the 0.2-rad grid nearest-first with early exit, then
            # the two 0.1-rad neighbours of the best coarse pitch
            p,rs=Skills3._scan(s,seg,pivot,axis,need,prefer,np.round(np.arange(-0.2,1.0,0.2),2))
            if p is None or rs.get(p,0)>=need:return p,rs
            for q in (round(p-0.1,2),round(p+0.1,2)):
                if -0.2<=q<=0.9 and q not in rs:
                    r=s.plan_arc_range(seg,pivot,axis,q,need)
                    if r is not None:rs[q]=r
            best=max(min(r,need) for r in rs.values())
            return min((q for q in sorted(rs) if min(rs[q],need)>=best),key=lambda q:abs(q-prefer)),rs
        if not s.fast_range:return super().range_pitch(seg,pivot,axis,need,prefer,pitches)
        return Skills3._scan(s,seg,pivot,axis,need,prefer,pitches)
    def _scan(s,seg,pivot,axis,need,prefer,pitches=None):
        pitches=np.round(np.arange(-0.2,1.0,0.1),2) if pitches is None else pitches;rs={}
        order=sorted(range(len(pitches)),key=lambda i:(abs(float(pitches[i])-prefer),i))
        for i in order:   # nearest first: the first pitch that covers everything is the full scan's choice
            p=pitches[i];r=s.plan_arc_range(seg,pivot,axis,p,need)
            if r is not None:
                rs[float(p)]=r
                if r>=need:return float(p),rs
        if not rs:return None,rs
        best=max(min(r,need) for r in rs.values())
        p=min((p for p in sorted(rs) if min(rs[p],need)>=best),key=lambda p:abs(p-prefer))
        return p,rs
