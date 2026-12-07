"""Fast layer: task-agnostic closed-loop skills, parameterised only by a target (a segment: 3D points, long axis,
extents) and an object motion model (free / hinge with pivot+axis). No task-specific code.

The kinematic model is off by 2-4 cm at the TCP (twin --error fitted/random, same order as the real B). Absolute
positions from far away are therefore not trusted: every contact skill first re-measures the target from a pre-grasp
pose a few cm away (eye-in-hand: camera and fingers sit on the same link, so the model error mostly cancels), then
moves a short straight line to contact.

Skills take a Perceiver (perceiver.locate(ref) -> fresh segment or None) so the same code runs on the twin / robot
(camera + segmentation) and inside world-model rollouts (belief geometry)."""
import math
import numpy as np
import kin
from geom import GRIPPER,FLOOR_Z
from motion import Motion,Stall
from env import Rejected

class SkillError(RuntimeError):
    def __init__(s,what,**info):super().__init__(what);s.info=dict(info,what=what)

def unit(v):v=np.asarray(v,float);return v/np.linalg.norm(v)
def rot(axis,th):
    k=unit(axis);K=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]]);return np.eye(3)+math.sin(th)*K+(1-math.cos(th))*K@K

def register(A,B,iters=8,trim=0.7,axis=None):
    """translation t so that B - t overlaps A (B may be a partial view): trimmed point-to-point ICP. For an elongated
    object (axis given) the along-axis component is unobservable from a partial view (the near end falls into the
    camera's 12 cm blind range or out of view), so it is taken from the END FARTHER FROM THE ROBOT, seen in both."""
    from scipy.spatial import cKDTree
    A=np.asarray(A);B=np.asarray(B);tree=cKDTree(A);t=np.zeros(3)
    for _ in range(iters):
        d,i=tree.query(B-t);k=d<=np.quantile(d,trim)
        t=t+np.mean((B-t)[k]-A[i[k]],0)
    if axis is not None:
        u=unit(axis)
        if u@np.r_[np.mean(A,0)[:2],0]<0:u=-u                        # point away from the robot
        far=lambda X:np.percentile(np.asarray(X)@u,97)
        t=t-u*(t@u)+u*(far(B)-far(A))
    return t

def fit_residual(A,B,t):
    """median distance (m) from the shifted partial view B - t to the model A: small when B is the same object"""
    from scipy.spatial import cKDTree
    return float(np.median(cKDTree(np.asarray(A)).query(np.asarray(B)-t)[0]))

def hinge_angle(a0,a1,ax,guess=0.0):
    """rotation (deg) about ax that takes long axis a0 to a1; long axes have no sign, so of the two solutions take the
    one nearer to guess"""
    ax=unit(ax);p0=np.asarray(a0,float)-ax*(ax@a0);p1=np.asarray(a1,float)-ax*(ax@a1)
    if np.linalg.norm(p0)<1e-6 or np.linalg.norm(p1)<1e-6:return guess
    p0=unit(p0);p1=unit(p1);th=math.degrees(math.atan2(ax@np.cross(p0,p1),p0@p1))
    c=[th,th+180,th-180];return min(c,key=lambda x:abs(x-guess))

def pitch_of(approach):
    """named approach or an explicit tool pitch in rad"""
    return float(approach) if isinstance(approach,(int,float)) else APPROACH[approach]

SERVO_JUMP,SERVO_JUMP_NEAR=0.03,0.012   # m: a re-measured shift above this is a mis-registration. Near (inside the 12 cm
# blind range, partial view) the first re-measure moved the hand ~2.2 cm across the lever on every seed: spurious
LOW_OBJ=0.12     # m: objects whose top is less than this above the floor are 'standing on the floor'
FLOOR_MARGIN=0.004
FIT_MAX=0.012
SERVO_STEP_LOW=0.025   # m: largest eye-in-hand correction taken in one step on a low object   # m: median residual of a near view on the tracked object (low objects)
JAW_CLEAR_LOW=0.025   # same, for a thin thing standing on the floor: the staged servo is only good to a few mm there and the moving jaw pushes it the rest of the way
JAW_CLEAR=0.002   # m between the object and the fixed pad when the open hand goes in
FLOOR_LOW=FLOOR_Z+0.036   # lowest grasp point: gate keeps the TCP >= floor+2 cm and the pads sit ~1.2 cm behind it
APPROACH={'top':1.45,'steep':1.05,'oblique':0.6,'side':0.25}   # tool pitch (rad, + = fingers down)
GRIP=set(filter(None,__import__('os').environ.get('DORA_GRIP','fwd,enough').split(',')))-{'off'}   # twin-grip switches; default fwd,enough (twin-grip: memory 42->70 / 42->62 of 80), DORA_GRIP=off = none
# push: on a hinged part, close the jaws along the direction the part will turn (the fixed pad behind it, pushing
# through its face) instead of across its thinnest extent (a pinch that turns it by pad friction only)
STUCK_MAX=int(__import__('os').environ.get('DORA_GRIP_STUCK','3'))   # alt|fwd: no-progress arcs recovered per turn
FWD_STEP,FWD_MAX=0.04,0.08   # fwd: base step toward the part (m) per no-progress arc, total
ALT_ORDER=('steep','oblique','top','side')
ENOUGH_K,ENOUGH_MARGIN=6,2.0   # enough: after the default 6 re-grasps, extra ones only while the estimate is below claim + this
TURN_MEASURE=__import__('os').environ.get('DORA_TURN','')=='measure'   # off by default: the ratchet counts commanded degrees

class Skills:
    def __init__(s,env,model,perceiver,log=print):
        s.env=env;s.m=model;s.mo=Motion(env,model);s.per=perceiver;s.log=log;s.state={}
        s.final=None   # policy for the last 4 cm of grasp() (final4.make; None = the handwritten servo + straight insert)
        s.turn_est=None   # lever-angle estimator for turn() (turnest.make; None = the ratchet counts commanded degrees)
        s.turn_ref=None   # the estimator's reading of the part before the episode's first turn (its zero)
        s.hinge=None   # (pivot, axis) of the part about to be turned (DORA_GRIP=push), set by the executor / turn()
        s.paused=None   # DORA_PIPE: a grasp stopped at its standoff (grasp(pause=True)), finished by grasp_resume()
    # ------------------------------------------------------------------ geometry of a target
    def grasp_geom(s,seg,approach,offset=0.0,dz=0.0):
        """grasp point + jaw closing direction for a segment. offset: fraction of the half length along the long axis;
        dz: extra height (m). The jaws close across the THINNEST extent of the object perpendicular to the approach
        (single-sided V jaw: a thin pinch is what holds)."""
        P=np.asarray(seg['P']);c=np.asarray(seg['ctr'],float).copy();ax=unit(seg['axis'])
        hax=ax.copy();hax[2]=0
        hax=unit(hax) if np.linalg.norm(hax)>0.3 else unit(np.r_[c[:2],0])   # vertical-ish object: use the radial direction
        L=np.ptp((P-c)@hax)
        g=c+hax*offset*L/2
        local=P[np.linalg.norm((P-g)[:,:2],axis=1)<0.02]
        if len(local)<10:local=P
        top=np.percentile(local[:,2],95);fz=seg.get('floor_z');fz=FLOOR_Z if fz is None else fz;h=top-fz
        s.low=h<LOW_OBJ
        if s.low:   # a thing standing on the floor: hold it by the middle of its upper part, as low as the gate lets the pads go
            g[2]=top-min(0.03,max(0.004,h*0.4));lo=s.floor_low(g,pitch_of(approach))
            if lo>top-0.006:raise SkillError('unreachable',stage='floor',detail=f'pads cannot get below {(top-lo)*1000:.0f} mm under the top: the gate keeps the TCP {kin.FLOOR_CLEAR*100:.0f} cm above the floor')
            g[2]=max(g[2],lo)
        elif pitch_of(approach)>0.9:
            h=top-FLOOR_Z;g[2]=top-min(0.025,max(0.004,h*0.45))  # pads well below the visible top (round things are wider lower down)
        a=s.approach_dir(pitch_of(approach),g)
        best=None
        push=None
        if 'push' in GRIP and s.hinge is not None:   # direction the grasp point moves when the part turns (+deg about the axis)
            P,hx=s.hinge;tv=np.cross(unit(hx),g-np.asarray(P,float))
            if np.linalg.norm(tv)>1e-3:push=unit(tv)
        for t in np.radians(np.arange(0,180,15)):   # candidate closing axes perpendicular to the approach
            u=unit(np.cross(a,[0,0,1])) if abs(a[2])<0.95 else np.array([1.0,0,0]);v=np.cross(a,u)
            d=math.cos(t)*u+math.sin(t)*v;w=np.ptp(np.percentile((local-g)@d,[5,95]))
            if push is not None:   # most aligned with the turn; closing axis signed from the fixed pad (behind) to the moving one
                sc=abs(d@push);d=d if d@push>0 else -d
                if best is None or sc>best[2]+1e-3:best=(w,d,sc)
                continue
            if best is None or w<best[0]-1e-3:best=(w,d)
        s.width=float(best[0])   # object width across the jaws (m), for the insert aim
        s.push_grip=push is not None
        g[2]=max(g[2]+dz,FLOOR_LOW)
        return g,unit(best[1])
    def floor_low(s,g,pitch):
        """lowest grasp-point height at (x,y) for this tool pitch: the gate keeps the TCP FLOOR_CLEAR above its floor plane, and
        the TCP is 3.7 cm ahead of the grasp point along the fingers (lower than it when they point down)"""
        n,h=s.m.arm.floor;zf=-(h+n[0]*g[0]+n[1]*g[1])/n[2]
        return zf+kin.FLOOR_CLEAR+FLOOR_MARGIN+abs(GRIPPER['grasp'][2])*math.sin(max(0.0,pitch))
    def approach_dir(s,pitch,g):
        """unit vector the fingers move along to reach g at this pitch (radial from the shoulder, tilted down)"""
        r=unit(np.r_[g[:2],0]);return unit(r*math.cos(pitch)+np.array([0,0,-1.0])*math.sin(pitch))
    # ------------------------------------------------------------------ skills
    def observe(s,ref,dist=0.24):
        """look at the target from dist and re-identify it"""
        try:s.mo.look(ref['ctr'],dist)
        except ValueError as e:raise SkillError('cannot_look',detail=str(e))
        seg=s.per.locate(ref)
        if seg is None:raise SkillError('target_lost',where='observe')
        if s.turn_est is not None:s.state['look']=(s.per.last[0],seg)   # the frame turn() estimates the lever angle from
        return seg
    def grasp(s,ref,approach='top',offset=0.0,dz=0.0,standoff=0.07,servo=3,observe=True,pause=False):
        """pause=True (DORA_PIPE): stop after the servo at the standoff (pre-grasp pose, nothing near the part yet) and
        keep the state; grasp_resume() finishes the grasp exactly as an uninterrupted call would."""
        s.mo.lease(90)
        seg=s.observe(ref) if observe else ref
        import rtime;rtime.mark('g_observe',s.env)
        pitch=pitch_of(approach);g,close=s.grasp_geom(seg,approach,offset,dz);a=s.approach_dir(pitch,g)
        s.log(f'  grasp {approach} g={np.round(g,3).tolist()} close={np.round(close,2).tolist()}')
        s.mo.gripper(GRIPPER['open'])
        try:
            pre=s.mo.solve(g-a*standoff,pitch,close,signed=True) if s.push_grip else s.mo.solve(g-a*standoff,pitch,close);roll=pre['5']
            # aim the hand so the object enters the open jaws JAW_CLEAR clear of the fixed pad (the moving finger closes
            # it in); g is from here on the hand's grasp point. Centred on GRASP, a 8 mm lever overlaps the fixed pad.
            _,Rt=s.m.tcp({**s.env.raw(),**pre});o=Rt@GRIPPER['close_axis']*max(0.0,s.width/2+(JAW_CLEAR_LOW if s.low else JAW_CLEAR)-GRIPPER['fixed_gap'])
            g=g-o;pre=s.mo.solve(g-a*standoff,pitch,roll=roll)
        except ValueError as e:raise SkillError('unreachable',stage='pregrasp',detail=str(e),g=g.tolist())
        s.mo.joints(pre,'pregrasp');rtime.mark('g_pregrasp',s.env)
        # eye-in-hand servo, in stages: re-measure the target at each standoff and re-aim. Near the edge of the
        # workspace a few cm of joint-zero error bends the Jacobian a lot, so a long blind insert drifts; staged
        # re-measurement bounds the blind part to the last few cm (the camera cannot see closer than 12 cm).
        reg=np.zeros(3)   # total eye-in-hand correction: anything else measured from afar (a hinge pivot) shifts with it
        ext=sorted(seg.get('ext_cm',[1,1,1]),reverse=True);axis=seg['axis'] if ext[0]>2.5*max(ext[1],0.5) else None
        c=dict(seg=seg,g=g,a=a,pitch=pitch,roll=roll,reg=reg,axis=axis,cur=standoff,n0=None,standoff=standoff,servo=servo,approach=approach,offset=offset)
        s._servo_stage(c,standoff)
        if pause:s.paused=c;return None
        return s._grasp_finish(c)
    def grasp_resume(s):
        c=s.paused;s.paused=None;return s._grasp_finish(c)
    def _servo_stage(s,c,so):
        seg,g,a,pitch,roll,reg,axis,cur,n0,standoff,servo=(c[k] for k in ('seg','g','a','pitch','roll','reg','axis','cur','n0','standoff','servo'))
        if so<cur:
            try:s.mo.line(g-a*cur,g-a*so,pitch,roll,label='approach')
            except ValueError as e:raise SkillError('unreachable',stage='approach',detail=str(e))
            except (Stall,Rejected) as e:raise SkillError('blocked',stage='approach',detail=str(e))
            cur=so;c['cur']=cur
        if s.final is not None and not s.low and so<standoff:return   # the last 4 cm (insert + clamp) is a policy: final4.py
        for k in range(servo if so==standoff else 2):
            seg2=s.per.locate(seg,near=True)
            if seg2 is None:break
            t=register(seg['P'],seg2['P'],axis=axis)
            d=np.linalg.norm(t);n=len(seg2['P'])
            # inside the blind range the near view is partial; a segment much bigger than the one tracked from afar,
            # or a jump larger than the lever is thick, is a neighbour (the pipe, the valve body) registered instead
            bad=n0 is not None and (n>3*n0 or d>(SERVO_JUMP if so==standoff else SERVO_JUMP_NEAR))
            fit=fit_residual(seg['P'],seg2['P'],t) if s.low else 0.0
            bad=bad or (s.low and (fit>FIT_MAX or (fit>FIT_MAX/2 and d>0.02)))   # a thing on the floor: a view that does not overlay the model is a neighbour or the floor edge
            s.log(f'  servo @{so*100:.0f}cm {k}: target shifted {d*1000:.1f} mm in the hand view ({n} pts)'+(f' {np.round(t*1000).astype(int).tolist()} fit {fit*1000:.1f} mm' if s.low else '')+(' rejected' if bad else ''))
            if bad:break
            n0=n0 or n;c['n0']=n0
            if s.low and d>SERVO_STEP_LOW:t=t*(SERVO_STEP_LOW/d);d=SERVO_STEP_LOW   # a thin tall thing seen partly: a big shift is mostly sliding along its face, move part of the way and look again
            g=g+t;seg=dict(seg,P=np.asarray(seg['P'])+t,ctr=(np.asarray(seg['ctr'])+t).tolist());reg=reg+t
            c.update(g=g,seg=seg,reg=reg)
            if d<0.003:break
            try:s.mo.joints(s.mo.solve(g-a*cur,pitch,roll=roll),'servo')
            except ValueError as e:raise SkillError('unreachable',stage='servo',detail=str(e))
    def abandon(s,back=0.05):
        """DORA_PIPE: a paused grasp (hand open at the standoff) is not wanted after all: back off along the approach, rest"""
        c=s.paused;s.paused=None
        if c is None:return
        try:s.mo.line(c['g']-c['a']*c['cur'],c['g']-c['a']*(c['cur']+back),c['pitch'],c['roll'],label='abandon')
        except Exception as e:s.log('  abandon back-off failed',e)
        s.rest()
    def _grasp_finish(s,c):
        s._servo_stage(c,0.04)
        seg,g,a,pitch,roll,reg,cur,standoff,approach,offset=(c[k] for k in ('seg','g','a','pitch','roll','reg','cur','standoff','approach','offset'))
        if s.final is not None and cur<standoff and not s.low:
            # the policy's correction mixes the part's registration error with deliberate offsets (depth along the part,
            # pad centring), so the hinge pivot keeps the 7 cm registration, as with the handwritten insert.
            # final4 is trained on the valve lever and knows no floor: a thing on the floor (s.low) takes the handwritten
            # insert below, which clamps the grasp height to floor_low.
            g,ticks,holding=s.final.run(s,g,a,pitch,roll,cur)
        else:
            g[2]=max(g[2],s.floor_low(g,pitch) if s.low else FLOOR_LOW)
            try:s.mo.line(g-a*cur,g,pitch,roll,label='insert')
            except ValueError as e:raise SkillError('unreachable',stage='insert',detail=str(e))
            except (Stall,Rejected) as e:raise SkillError('blocked',stage='insert',detail=str(e))
            ticks,holding=s.mo.close()
        s.state.update(grasp=g,pitch=pitch,roll=roll,approach=a,holding=holding,seg=seg,jaw=ticks,approach_name=approach,offset=offset,reg=reg)
        if not holding:
            s.mo.gripper(GRIPPER['open']);s.retreat(0.05)
            raise SkillError('empty_grasp',jaw=ticks)
        s.log(f'  holding (jaw {ticks})');return seg
    def lift(s,dz=0.06):
        st=s.state;g=st['grasp'];s.mo.lease(90)
        try:s.mo.line(g,g+[0,0,dz],st['pitch'],st['roll'],label='lift')
        except ValueError as e:raise SkillError('unreachable',stage='lift',detail=str(e))
        except (Stall,Rejected) as e:raise SkillError('blocked',stage='lift',detail=str(e))
        st['grasp']=g+[0,0,dz];s.env.wait(0.5)
        if not s.mo.holding():raise SkillError('dropped',jaw=s.env.raw()['6'])
    def turn(s,pivot,axis,deg,step=10,follow=1.0,regrasp=6,approach=None,offset=None):
        """rotate the held object about a hinge (pivot point, axis) by deg (ratchet). The tool pitch turns with the
        object (follow=1: rigid grasp). When the next step cannot be reached with the grasp held, release, predict where
        the object now is (rotate its points about the hinge), re-observe, re-grasp and continue: up to `regrasp` times.
        Returns degrees turned: as commanded (default; verify by perception), or, with an angle estimator (turn_est,
        DORA_TURN=student|truth), as estimated at the look after the last arc. With an estimator every arc is followed by
        release + the re-grasp's look; the estimate replaces the count, and the turn stops there once it reaches deg."""
        P=np.asarray(pivot,float);ax=unit(axis);done=0.0;total=float(deg);s.state['turned']=0.0
        if 'push' in GRIP:s.hinge=(P,ax)
        r0=np.asarray(s.state['grasp'])-P   # DORA_TURN=measure: the first grasp's radius, to measure re-grasps against
        approach=approach or s.state.get('approach_name','side');offset=s.state.get('offset',0.0) if offset is None else offset
        est=s.turn_est
        if est is not None:   # reference reading: the look before the episode's first grasp (the part has not moved yet)
            regrasp=est.regrasp if est.regrasp is not None else regrasp
            lk=s.state.get('look');r=est.angle(s,lk[0],lk[1],P,ax) if lk else 0.0
            if s.turn_ref is None:s.turn_ref=0.0 if getattr(est,'absolute',False) else r   # kept for the episode: a later attempt (retry) starts from what is already turned
            a0=s.turn_ref;done=cnt=r-a0 if lk else 0.0;s.state['turned']=done
            s.state['turn_log']=tl=[dict(k=-1,est=r,ref=a0,t=s.env.clock())]
            if done>=total-est.tol:s.log(f'  already at {done:.1f} deg (estimated): no turn');return done
            def look(pred,k,counted):
                seg2=s.observe(pred);m=est.angle(s,s.state['look'][0],seg2,P,ax)-a0
                tl.append(dict(k=k,est=m,cnt=counted,t=s.env.clock()))
                s.log(f'  look after grasp {k}: estimated {m:.1f} deg (counted {counted:.0f})');return m
        # DORA_GRIP=alt|fwd (off by default): an arc that cannot take its first step after a re-grasp (the lever's raised
        # tip has left the arm's reach for this approach) is not the end: re-grasp with another approach pitch (alt) and/or
        # drive the base FWD_STEP toward the part first (fwd); up to STUCK_MAX times, each adding one re-grasp to the budget
        xtra=STUCK_MAX if GRIP&{'alt','fwd','redrop'} else 0;lim=regrasp;nstuck=0;dead=set();moved=0.0
        if 'fwd' in GRIP:s.state['base_shift']=0.0;s.state.pop('pivot_now',None)   # the base's forward travel in this turn: verify looks for the part shifted back by it
        for k in range(regrasp+1+xtra):
            if k>lim:break
            drop=False
            try:got=s._arc(P,ax,total-done,step,follow)
            except SkillError as e:   # DORA_GRIP=redrop: the part slipped out mid-arc: look and re-grasp instead of giving up
                if not('redrop' in GRIP and e.info['what']=='dropped' and nstuck<xtra):raise
                got=s.state.get('arc_got',0.0);drop=True;nstuck+=1;lim+=1;s.log(f'  dropped after {got:.0f} deg of the arc: re-grasp')
            done+=got;s.state['turned']=done
            s.log(f'  turned {done:.0f}/{total:.0f} deg with grasp {k}')
            if est is not None:cnt+=got
            elif done>=total-1e-6:return done
            stuck=False
            if got<1e-6 and k>0 and not drop:
                if nstuck>=xtra:raise SkillError('unreachable',stage=f'turn at {done:.0f} deg (no progress after re-grasp)')
                nstuck+=1;lim+=1;stuck=True
            if k==lim and est is None:break
            seg=s.state['seg']
            s.release();s.retreat(0.05)
            if stuck and 'fwd' in GRIP and moved<FWD_MAX-1e-6:
                s.retreat(0.05);s.mo.base(0.04,0,0,FWD_STEP/0.04);s.env.wait(0.3);moved+=FWD_STEP;s.state['base_shift']=moved
                d=np.array([FWD_STEP,0,0]);P=P-d;seg=dict(seg,P=np.asarray(seg['P'])-d,ctr=(np.asarray(seg['ctr'])-d).tolist())
                s.state['seg']=seg
                if 'grasp' in s.state:s.state['grasp']=np.asarray(s.state['grasp'])-d
                if 'push' in GRIP:s.hinge=(P,ax)
            if 'vtrack' in GRIP and moved:s.state['pivot_now']=np.asarray(P,float).copy()   # the hinge as this turn tracks it (base steps + eye-in-hand)
            if stuck:s.log(f'  no progress at {done:.0f} deg with {approach}: re-grasp'+(f', base +{moved*100:.0f} cm' if moved else '')+(', other approach' if 'alt' in GRIP else ''))
            def turned_by(a):
                R=rot(ax,math.radians(a));return dict(seg,P=(np.asarray(seg['P'])-P)@R.T+P,ctr=(R@(np.asarray(seg['ctr'])-P)+P).tolist(),axis=(R@np.asarray(seg['axis'])).tolist())
            if k==lim:   # estimator, budget spent: one last look for the final reading
                try:done=look(turned_by(got),k,cnt);s.state['turned']=done
                except SkillError:pass
                s.state.pop('grasp',None)   # the hand is at the look pose, open: a later retreat must not go back
                if done>=total-est.tol:return done
                break
            # same approach twice (fresh look), then others; if the part is not where the turn left it (it slipped
            # back), look for it at smaller angles. (Tried and dropped: re-grasping along the raised part and measuring
            # the angle from the near view; the near view is partial, its long axis is off by ~20 deg, and seeds that
            # reached 80-87 deg fell to 0-13.)
            tries=[(approach,got),(approach,got),('oblique',got),('side',got),('steep',got),(approach,got/2),(approach,0.0)]
            if stuck and 'alt' in GRIP:
                dead.add(approach);tries=[(a,got) for a in ALT_ORDER if a not in dead]+[(approach,got)]
            for app,back in tries:
                try:
                    if est is not None:   # look, estimate, stop if there; else grasp what was seen
                        done=look(turned_by(back),k,cnt+back-got);s.state['turned']=done
                        if done>=total-est.tol:s.state.pop('grasp',None);return done
                        if 'enough' in GRIP and k>=ENOUGH_K and done>=est.claim(total)+ENOUGH_MARGIN:   # past the usual budget: stop once it would pass
                            s.log(f'  {done:.1f} deg after {k+1} arcs: enough');s.state.pop('grasp',None);return done
                        s.grasp(s.state['look'][1],app,offset,observe=False);P=P+s.state['reg'];cnt+=back-got
                        if 'push' in GRIP:s.hinge=(P,ax)
                        if 'vtrack' in GRIP and moved:s.state['pivot_now']=np.asarray(P,float).copy()
                        tl[-1]['meas']=hinge_angle(r0,np.asarray(s.state['grasp'])-P,ax,done)   # record only (branch: nearer the estimate)
                    else:
                        s.grasp(turned_by(back),app,offset);P=P+s.state['reg'];done+=back-got
                        if 'push' in GRIP:s.hinge=(P,ax)
                        if 'vtrack' in GRIP and moved:s.state['pivot_now']=np.asarray(P,float).copy()
                    if TURN_MEASURE:   # the new grasp sits on the part: its angle about the hinge replaces the commanded count
                        m=hinge_angle(r0,np.asarray(s.state['grasp'])-P,ax,done);s.log(f'  re-grasp measured {m:.0f} deg (counted {done:.0f})');done=m
                    s.state['turned']=done
                    if stuck and 'alt' in GRIP:approach=app   # keep the approach that has room to turn
                    break
                except SkillError as e:
                    if e.info['what'] not in('unreachable','empty_grasp','target_lost'):raise
                    s.log(f'  re-grasp {app if isinstance(app,str) else f"pitch {app:.2f}"} failed: {e.info["what"]}')
            else:raise SkillError('unreachable',stage=f'regrasp at {done:.0f} deg')
        raise SkillError('unreachable',stage=f'turn stopped at {done:.0f} deg',turned=done)
    def _arc(s,P,ax,deg,step,follow):
        st=s.state;g0=st['grasp'];a0=st['approach'];p0=st['pitch'];n=max(1,int(math.ceil(abs(deg)/step)));got=0.0;st['arc_got']=0.0
        for i in range(1,n+1):
            th=math.radians(deg)*i/n;R=rot(ax,th);g=P+R@(g0-P)
            a=R@a0;pitch=max(-0.2,min(1.55,p0+follow*(math.asin(max(-1,min(1,-a[2])))-p0)))
            try:tg=s.mo.solve(g,pitch,roll=st['roll'])
            except ValueError:return got   # grasp cannot go further: caller re-grasps
            try:s.mo.joints(tg,f'turn {math.degrees(th):.0f}',tol=90)
            except (Stall,Rejected) as e:raise SkillError('blocked',stage=f'turn {math.degrees(th):.0f}',detail=str(e))
            if not s.mo.holding():raise SkillError('dropped',stage=f'turn {math.degrees(th):.0f}')
            st['grasp']=g;st['pitch']=pitch;st['approach']=a;got=math.degrees(th);st['arc_got']=got
        return got
    def move(s,d):
        st=s.state;g=st['grasp'];s.mo.lease(90)
        try:s.mo.line(g,g+np.asarray(d,float),st['pitch'],st['roll'],label='move')
        except ValueError as e:raise SkillError('unreachable',stage='move',detail=str(e))
        except (Stall,Rejected) as e:raise SkillError('blocked',stage='move',detail=str(e))
        st['grasp']=g+np.asarray(d,float)
    def push(s,ref,direction,dist,standoff=0.05):
        """closed jaws behind the object (opposite the push direction), mid-height, slide dist along direction"""
        s.mo.lease(90);seg=s.observe(ref);P=np.asarray(seg['P']);c=np.asarray(seg['ctr'])
        dvec=unit(np.r_[direction[:2],0]);back=(P-c)@dvec;h=max(FLOOR_Z+0.015,(np.percentile(P[:,2],90)+FLOOR_Z)/2)
        start=c+dvec*(back.min()-standoff);start[2]=h;pitch=APPROACH['steep']
        s.mo.close()
        try:
            s.mo.to(start+[0,0,0.05],pitch,label='push-above');roll=s.env.raw()['5']
            s.mo.line(start+[0,0,0.05],start,pitch,roll,label='push-down')
            s.mo.line(start,start+dvec*(dist+standoff),pitch,roll,label='push')
        except ValueError as e:raise SkillError('unreachable',stage='push',detail=str(e))
        except (Stall,Rejected) as e:raise SkillError('blocked',stage='push',detail=str(e))
        s.state.update(grasp=start+dvec*(dist+standoff),pitch=pitch,roll=roll,approach=s.approach_dir(pitch,start),holding=False)
    def release(s):s.mo.gripper(GRIPPER['open']);s.state['holding']=False
    def retreat(s,d=0.06):
        st=s.state
        if 'grasp' not in st:return
        g=st['grasp'];a=st.get('approach',np.array([0,0,-1.0]))
        for tgt in (g-a*d,g+[0,0,d]):
            try:s.mo.line(g,tgt,st['pitch'],st['roll'],label='retreat');st['grasp']=tgt;return
            except Exception:continue
    def rest(s):
        try:s.mo.rest()
        except Exception as e:s.log('  rest failed',e)
