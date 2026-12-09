"""Fast layer: task-agnostic closed-loop skills, parameterised only by a target (a segment: 3D points, long axis,
extents) and an object motion model (free / hinge with pivot+axis). No task-specific code.

The kinematic model is off by 2-4 cm at the TCP (twin --error fitted/random, same order as the real B). Absolute
positions from far away are therefore not trusted: every contact skill first re-measures the target from a pre-grasp
pose a few cm away (eye-in-hand: camera and fingers sit on the same link, so the model error mostly cancels), then
moves a short straight line to contact.

Skills take a Perceiver (perceiver.locate(ref) -> fresh segment or None) so the same code runs on the twin / robot
(camera + segmentation) and inside world-model rollouts (belief geometry)."""
import math,os
import numpy as np
import kin
from geom import GRIPPER,FLOOR_Z,X_R,X_t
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
# twin-push: push contact and hand pose (see Skills.push). DORA_PUSH=legacy = the twin-v2 push (steep, mid-height)
PUSH_MODE=__import__('os').environ.get('DORA_PUSH','').strip().lower()
PUSH_Z=0.035          # m above the object's floor: lowest contact tried (a cup r/mu = 3.5/0.8 = 4.4 cm tips over when pushed higher)
PUSH_TIP_AHEAD=0.01   # m: closed tips ahead of the grasp point along the fingers
PUSH_CASE_CLEAR=float(__import__('os').environ.get('DORA_PUSH_CLEAR','0.008')) # (0.005: cup 26 -> 29 / 160, false claims 10 -> 13, not kept) m: every camera-case / servo-housing corner (below the object's top) this far behind the pads' front
PUSH_CANDS=((0.0,True),(-0.1,True),(0.1,True),(-0.2,True),(0.2,True),(0.6,False),(0.8,False),(1.05,False),(1.25,False),(1.45,False))   # (tool pitch, case up), preferred first
PUSH_DEBUG=__import__('os').environ.get('DORA_PUSH_DEBUG','')!=''
PUSH_BASE=__import__('os').environ.get('DORA_PUSH_BASE','1') not in ('0','off','')   # forward push the arm cannot finish: the base drives it
PUSH_BASE_MIN=0.03     # m: shorter pushes stay with the arm (a short drive against a stiff part stalls unseen)
SERVO_N=int(os.environ.get('DORA_SERVO_N','3'))   # corrections at the standoff while not converged (6 tried on the drawer: no change)
SERVO_CAP=float(os.environ.get('DORA_SERVO_CAP','0.02'))   # m: largest total downward eye-in-hand correction of a part off the floor (0 = none)
INSERT_RELAX=os.environ.get('DORA_INSERT_RELAX','1') not in ('0','off','')   # floor object, insert with no IK: a shallower pitch, else drive the base closer
CARRY_UP=float(os.environ.get('DORA_CARRY_UP','0.03'))   # m: a held object is carried this far above the higher end (0: straight line)
OBS_XY=os.environ.get('DORA_OBS_XY','1') not in ('0','off','')   # observe: re-find by colour and floor position when the 3-D match fails
OBS_XY_R=0.07
PUSH_GAIN=float(os.environ.get('DORA_PUSH_GAIN','1'))   # base push: drive this many times the wanted distance (a drive against the object falls short). 2: cup 33 -> 42 / 160 but door 151 -> 144 (experiments/push-fix), kept at 1
PUSH_V=float(os.environ.get('DORA_PUSH_V','0.03'))           # m/s: base speed while it pushes (0.06 / 0.10: 61 -> 65, not significant)
PUSH_PRESS=0.008      # m: base push: the tips this far past the seen back face before the base drives
PUSH_BACK,PUSH_UP=0.0,0.05    # m: the hand comes down this far behind the start (0: straight above it; further back the case met the deck front) and this far above it
PUSH_ROLLS=8          # wrist rolls tried per pitch and height (best first)
PUSH_DECK=0.010       # m: case/housing clearance from the robot's deck (above its surface or ahead of its front)
# carry: a move whose straight path is out of reach from where the base stands first drives the base (object held)
# to the nearest offset from which the whole path is reachable. DORA_MOVE_BASE=0 turns it off.
MOVE_BASE=os.environ.get('DORA_MOVE_BASE','1') not in ('0','off','')
FINGER_OUT=os.environ.get('DORA_FINGER_OUT','0') not in ('0','off','')   # floor grasp near the deck: open finger away from the robot (pick_place 38 -> 30/60: off)
PRE_BACK=os.environ.get('DORA_PRE_BACK','1') not in ('0','off','')   # floor grasp: keep the grasp point PRE_MIN_X from the arm (pick_place 38 -> 45/60)
PRE_MIN_X=0.19        # m: closer than this the open finger can reach the deck at the pre-grasp (pick_place seed 1006 hit it from 0.178)
PRE_TO=0.21           # m: where the base puts the (surveyed) grasp point then
HIGH_PRE=os.environ.get('DORA_HIGH_PRE','0') not in ('0','off','')   # floor grasp near the deck: reach the pre-grasp from above (with FINGER_OUT 38 -> 23/60: off)
HIGH_PRE_X=0.24       # m: grasp points closer than this (arm frame x) count as near the deck
HIGH_DZ=0.06          # m: height of that waypoint above the pre-grasp
LAND_X=0.19   # m: = router.LAND_X, grasp-point distance at which the hand reaches the floor with the tool vertical
MOVE_SHIFTS=(-0.03,0.03,-0.06,0.06,-0.09,0.09,-0.12)
PUSH_SHIFTS=(0.0,-0.02,0.02,-0.04,0.04,-0.06)   # m: base steps tried when no contact is reachable from where it stands
PUSH_DZ=0.005         # m: contact heights tried from the wanted one upward in these steps, up to the object's mid-height
import itertools as _it
CASE_CTR=np.asarray(X_t)+X_R@[0,0,-0.012]   # tcp frame: the wrist camera case (sim/twin.py cam_box / cam_col)
CASE=np.array([CASE_CTR+X_R@(np.array(sg)*[0.045,0.012,0.012]) for sg in _it.product((-1,1),repeat=3)])
# tcp frame bounds of the hand parts that collide in the twin (sim/twin.py with DORA_TWIN_COLL=cam: read from the
# model, experiments/push-fix/pushx): the gripper's servo housing (mesh) and the finger pads (jaws closed). At a steep
# pitch the housing, not the tips, touched a tall object first and pressed it into the floor (cupdiag.py)
def _box(lo,hi):return [np.where(np.array(sg)>0,hi,lo) for sg in _it.product((-1,1),repeat=3)]
HOUSING=np.array(_box((-0.0383,-0.0191,-0.0871),(0.0071,0.0205,-0.0623)))
PADS=np.array(_box((-0.0020,0.0051,-0.0868),(0.0153,0.0188,-0.0268))+_box((-0.0042,-0.0144,-0.0871),(0.0131,-0.0001,-0.0270)))
HULL=np.vstack([CASE,HOUSING])
# the moving finger is held by the gripper servo alone and yields when it pushes (then the housing behind it lands on
# the object and presses it into the floor: cup_push, cupdiag.py). DORA_PUSH_FIXED=1: only the fixed pad may lead.
# Off by default: three push tasks, held-out 120 episodes paired, 61 -> 50 (p = 0.013; experiments/push-fix)
PUSH_FIXED=os.environ.get('DORA_PUSH_FIXED','0') not in ('0','off','')
PUSH_LOOK=os.environ.get('DORA_PUSH_LOOK','0') not in ('0','off','')   # off: 61 -> 58 (p = 0.45). Look again from above the start (wrist camera near the object) and re-plan with the corrected position
PUSH_LOOK_MIN,PUSH_LOOK_MAX=0.004,0.04   # m: horizontal corrections applied (smaller: noise; larger: a neighbour registered)
PUSH_MOVING_LEAD=0.002   # m: the moving pad may be at most this far ahead of the fixed one (PADS[:8] fixed, PADS[8:] moving)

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
        if seg is None and OBS_XY and s.per.last:
            # the survey view and this one disagree in height by up to ~10 cm (camera pose error under joint-zero
            # offsets; button_press), while across the floor they agree within a few cm: take the one segment of the
            # same colour within OBS_XY_R horizontally
            fam=lambda g:g['color'].split('-')[0];c0=np.asarray(ref['ctr'])[:2]
            near=[g for g in s.per.last[1] if fam(g)==fam(ref) and np.linalg.norm(np.asarray(g['ctr'])[:2]-c0)<=OBS_XY_R]
            if len(near)==1:seg=near[0];s.log(f"  observe: target re-found by colour and floor position ({(seg['ctr'][2]-ref['ctr'][2])*100:+.1f} cm in height)")
        if seg is None:raise SkillError('target_lost',where='observe')
        if s.turn_est is not None:s.state['look']=(s.per.last[0],seg)   # the frame turn() estimates the lever angle from
        return seg
    def grasp(s,ref,approach='top',offset=0.0,dz=0.0,standoff=0.07,servo=3,observe=True,pause=False):
        """pause=True (DORA_PIPE): stop after the servo at the standoff (pre-grasp pose, nothing near the part yet) and
        keep the state; grasp_resume() finishes the grasp exactly as an uninterrupted call would."""
        s.mo.lease(90);s.state['lifted']=False
        seg=s.observe(ref) if observe else ref
        import rtime;rtime.mark('g_observe',s.env)
        pitch=pitch_of(approach);g,close=s.grasp_geom(seg,approach,offset,dz);a=s.approach_dir(pitch,g)
        if PRE_BACK and MOVE_BASE and s.low and g[0]<PRE_MIN_X:
            # a floor part this close to the deck front: the open moving finger (not in the kinematic gate) reaches the
            # deck at the pre-grasp. Back the base off first, with margin for the survey's few-cm error
            off=g[0]-PRE_TO;s.log(f'  grasp point x={g[0]:.3f} near the deck, base {off*100:+.0f} cm first')
            sh=s._base_to(off,'pregrasp base');seg=dict(seg,P=np.asarray(seg['P'])-sh,ctr=(np.asarray(seg['ctr'])-sh).tolist())
            g,close=s.grasp_geom(seg,approach,offset,dz);a=s.approach_dir(pitch,g)
        s.log(f'  grasp {approach} g={np.round(g,3).tolist()} close={np.round(close,2).tolist()}')
        s.mo.gripper(GRIPPER['open'])
        try:
            # the open moving finger sticks out along close_axis, below the tool: near the deck front a roll that points
            # it back at the robot sweeps it through the deck on the way down (pick_place, tracking error at pregrasp)
            # the open moving finger sticks out along close_axis: near the deck front, a roll that points it back at the
            # robot puts it into the deck at the pre-grasp itself (pick_place, tracking error at pregrasp)
            far=FINGER_OUT and s.low and not s.push_grip and g[0]<HIGH_PRE_X and abs(close[0])>0.5
            if far:close=np.asarray(close,float)*np.sign(close[0])
            pre=s.mo.solve(g-a*standoff,pitch,close,signed=True) if (s.push_grip or far) else s.mo.solve(g-a*standoff,pitch,close);roll=pre['5']
            # aim the hand so the object enters the open jaws JAW_CLEAR clear of the fixed pad (the moving finger closes
            # it in); g is from here on the hand's grasp point. Centred on GRASP, a 8 mm lever overlaps the fixed pad.
            _,Rt=s.m.tcp({**s.env.raw(),**pre});o=Rt@GRIPPER['close_axis']*max(0.0,s.width/2+(JAW_CLEAR_LOW if s.low else JAW_CLEAR)-GRIPPER['fixed_gap'])
            g=g-o;pre=s.mo.solve(g-a*standoff,pitch,roll=roll)
        except ValueError as e:raise SkillError('unreachable',stage='pregrasp',detail=str(e),g=g.tolist())
        # a floor object near the deck front: the joint-space swing from rest dips the hand below the deck top while
        # it is still over the deck, and the open moving finger (not in the kinematic gate) hits the deck. Go to a point
        # HIGH_DZ above the pre-grasp first, then straight down (pick_place: tracking error at pregrasp)
        hi=None
        if HIGH_PRE and s.low and g[0]<HIGH_PRE_X:
            try:hi=s.mo.solve(g-a*standoff+[0,0,HIGH_DZ],pitch,roll=roll)
            except ValueError:hi=None
        try:
            if hi is not None:s.mo.joints(hi,'pregrasp high');s.mo.line(g-a*standoff+[0,0,HIGH_DZ],g-a*standoff,pitch,roll,label='pregrasp down')
            else:s.mo.joints(pre,'pregrasp')
        except ValueError as e:raise SkillError('unreachable',stage='pregrasp',detail=str(e),g=g.tolist())
        rtime.mark('g_pregrasp',s.env)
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
    def _base_to(s,off,stage):
        """drive the base forward by off (m; negative = back) before the grasp; the hand holds nothing"""
        try:s.mo.base(0.04*np.sign(off),0,0,abs(off)/0.04);s.env.wait(0.3)
        except (Stall,Rejected) as e:raise SkillError('blocked',stage=stage,detail=str(e))
        s.state['base_shift']=s.state.get('base_shift',0.0)+off;return np.array([off,0,0])
    def _servo_stage(s,c,so):
        seg,g,a,pitch,roll,reg,axis,cur,n0,standoff,servo=(c[k] for k in ('seg','g','a','pitch','roll','reg','axis','cur','n0','standoff','servo'))
        if so<cur:
            try:s.mo.line(g-a*cur,g-a*so,pitch,roll,label='approach')
            except ValueError as e:raise SkillError('unreachable',stage='approach',detail=str(e))
            except (Stall,Rejected) as e:raise SkillError('blocked',stage='approach',detail=str(e))
            cur=so;c['cur']=cur
        if s.final is not None and not s.low and so<standoff:return   # the last 4 cm (insert + clamp) is a policy: final4.py
        for k in range(max(servo,SERVO_N) if so==standoff else 2):   # stops early once a correction is < 3 mm
            seg2=s.per.locate(seg,near=True)
            if seg2 is None:break
            t=register(seg['P'],seg2['P'],axis=axis)
            d=np.linalg.norm(t);n=len(seg2['P'])
            # inside the blind range the near view is partial; a segment much bigger than the one tracked from afar,
            # or a jump larger than the lever is thick, is a neighbour (the pipe, the valve body) registered instead
            bad=n0 is not None and (n>3*n0 or d>(SERVO_JUMP if so==standoff else SERVO_JUMP_NEAR))
            fit=fit_residual(seg['P'],seg2['P'],t) if s.low else 0.0
            bad=bad or (s.low and (fit>FIT_MAX or (fit>FIT_MAX/2 and d>0.02)))   # a thing on the floor: a view that does not overlay the model is a neighbour or the floor edge
            # a drawer handle seen from 7 cm: the near view takes in the drawer face below, every step finds the target a
            # little lower and the aim slides 3-10 cm down, the housing then lands on the handle top (drawer_pull memory).
            # Only the downward part is capped: a valve lever's first correction is often 2 cm sideways, and right.
            capped=SERVO_CAP>0 and not s.low and reg[2]+t[2]<-SERVO_CAP
            s.log(f'  servo @{so*100:.0f}cm {k}: target shifted {d*1000:.1f} mm in the hand view ({n} pts)'+(f' {np.round(t*1000).astype(int).tolist()} fit {fit*1000:.1f} mm' if s.low else '')+(' rejected' if bad else ''))
            if bad:break
            if capped:s.log(f'  servo: total correction would be {-(reg[2]+t[2])*1000:.0f} mm down, over {SERVO_CAP*1000:.0f} mm: stop');break
            n0=n0 or n;c['n0']=n0
            if s.low and d>SERVO_STEP_LOW:t=t*(SERVO_STEP_LOW/d);d=SERVO_STEP_LOW   # a thin tall thing seen partly: a big shift is mostly sliding along its face, move part of the way and look again
            g=g+t;seg=dict(seg,P=np.asarray(seg['P'])+t,ctr=(np.asarray(seg['ctr'])+t).tolist());reg=reg+t
            c.update(g=g,seg=seg,reg=reg)
            if d<0.003:break
            if PRE_BACK and MOVE_BASE and s.low and g[0]<PRE_MIN_X:   # the correction brought the part close to the deck: back off before going nearer
                off=g[0]-PRE_TO;s.log(f'  servo: grasp point x={g[0]:.3f} near the deck, base {off*100:+.0f} cm')
                sh=s._base_to(off,'servo base');g=g-sh;seg=dict(seg,P=np.asarray(seg['P'])-sh,ctr=(np.asarray(seg['ctr'])-sh).tolist());c.update(g=g,seg=seg)
            try:tg=s.mo.solve(g-a*cur,pitch,roll=roll)
            except ValueError as e:
                # a thing on the floor that the correction put too close to (or too far from) the base: drive the
                # base so the grasp point is at LAND_X again (the hand is still at the standoff, nothing held)
                off=g[0]-LAND_X if MOVE_BASE and s.low else 0.0
                if abs(off)<0.015 or abs(off)>0.10:raise SkillError('unreachable',stage='servo',detail=str(e))
                s.log(f'  servo: grasp point x={g[0]:.3f} out of reach, base {off*100:+.0f} cm')
                try:s.mo.base(0.04*np.sign(off),0,0,abs(off)/0.04);s.env.wait(0.3)
                except (Stall,Rejected) as e2:raise SkillError('blocked',stage='servo base',detail=str(e2))
                s.state['base_shift']=s.state.get('base_shift',0.0)+off;sh=np.array([off,0,0])
                g=g-sh;seg=dict(seg,P=np.asarray(seg['P'])-sh,ctr=(np.asarray(seg['ctr'])-sh).tolist());c.update(g=g,seg=seg)
                try:tg=s.mo.solve(g-a*cur,pitch,roll=roll)
                except ValueError as e3:raise SkillError('unreachable',stage='servo',detail=str(e3))
            s.mo.joints(tg,'servo')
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
            except ValueError as e:
                # a thing on the floor off to the side (pick_place, |y| ~ 10 cm): the top approach (pitch 1.45) reaches the
                # standoff but not the last few cm. A shallower pitch reaches farther; go back to the standoff at that pitch
                if not (INSERT_RELAX and s.low):raise SkillError('unreachable',stage='insert',detail=str(e))
                for p2 in (pitch-0.15,pitch-0.3,pitch-0.45,pitch-0.6):
                    a2=s.approach_dir(p2,g);g2=np.r_[g[:2],max(g[2],s.floor_low(g,p2))]
                    try:tg=s.mo.solve(g2-a2*cur,p2,roll=roll);s.mo.solve(g2,p2,roll=roll)
                    except ValueError:continue
                    s.log(f'  insert: no IK at pitch {pitch:.2f}, re-aim at {p2:.2f}')
                    try:s.mo.joints(tg,'insert relax');s.mo.line(g2-a2*cur,g2,p2,roll,label='insert')
                    except ValueError as e2:raise SkillError('unreachable',stage='insert',detail=str(e2))
                    except (Stall,Rejected) as e2:raise SkillError('blocked',stage='insert',detail=str(e2))
                    g,a,pitch=g2,a2,p2;break
                else:
                    # no pitch reaches it (grasp point 27-29 cm out, on the floor): the arm is too short. As in the servo,
                    # drive the base so the grasp point is at LAND_X, back to the standoff, and insert again
                    off=g[0]-LAND_X if MOVE_BASE else 0.0
                    if abs(off)<0.015 or abs(off)>0.10:raise SkillError('unreachable',stage='insert',detail=str(e))
                    s.log(f'  insert: grasp point x={g[0]:.3f} out of reach, base {off*100:+.0f} cm')
                    sh=s._base_to(off,'insert base');g=g-sh;seg=dict(seg,P=np.asarray(seg['P'])-sh,ctr=(np.asarray(seg['ctr'])-sh).tolist())
                    g[2]=max(g[2],s.floor_low(g,pitch));a=s.approach_dir(pitch,g)
                    try:s.mo.joints(s.mo.solve(g-a*cur,pitch,roll=roll),'insert standoff');s.mo.line(g-a*cur,g,pitch,roll,label='insert')
                    except ValueError as e2:raise SkillError('unreachable',stage='insert',detail=str(e2))
                    except (Stall,Rejected) as e2:raise SkillError('blocked',stage='insert',detail=str(e2))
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
        if not st.get('lifted'):st['z0']=float(g[2])   # the grasp height on its support
        st['grasp']=g+[0,0,dz];s.env.wait(0.5);st['lifted']=True   # off its support: a later move may carry it over things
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
    def _line_ok(s,a,b,pitch,roll,step=0.015):
        a,b=np.asarray(a,float),np.asarray(b,float);n=max(1,math.ceil(np.linalg.norm(b-a)/step))
        rr=dict(s.env.raw())
        try:
            for i in range(1,n+1):
                rr={**rr,**s.mo.solve(a+(b-a)*i/n,pitch,roll=roll,raw=rr)}
                if s.mo.arm._viol(s.mo.arm.q(rr))>1e-9:return False   # the elbow/wrist, not just the tool point, must clear the deck and floor
            return True
        except ValueError:return False
    def move(s,d):
        st=s.state;g=np.asarray(st['grasp'],float);d=np.asarray(d,float);s.mo.lease(90)
        if MOVE_BASE and not s._line_ok(g,g+d,st['pitch'],st['roll']):
            for off in MOVE_SHIFTS:   # base forward by off: the grasp point moves back by off in the arm frame
                g2=g-[off,0,0]
                if s._line_ok(g2,g2+d,st['pitch'],st['roll']):
                    s.log(f'  move: path out of reach here, base {off*100:+.0f} cm first')
                    try:s.mo.base(0.04*np.sign(off),0,0,abs(off)/0.04);s.env.wait(0.3)
                    except (Stall,Rejected) as e:raise SkillError('blocked',stage='move base',detail=str(e))
                    st['base_shift']=st.get('base_shift',0.0)+off;g=g2;st['grasp']=g
                    if not s.mo.holding():raise SkillError('dropped',stage='move base')
                    break
        pts=[g,g+d]
        # only a lifted object (not a part still attached: a drawer handle pulled level) put down >= 3 cm higher than it
        # started, i.e. on top of something (pick_place puts it down at about its old height: unchanged)
        if CARRY_UP>0 and st.get('lifted') and float((g+d)[2])-st.get('z0',np.inf)>=0.03 and s.mo.holding() and np.linalg.norm(d[:2])>0.05:
            # carry over, not through: rise above the higher end by CARRY_UP, travel level, come down. A straight
            # diagonal carry onto a support dragged the held block over its edge (stack_blocks: 0.6 cm clearance)
            top=max(0.0,float(d[2]))+CARRY_UP;arc=[g,g+[0,0,top],g+[d[0],d[1],top],g+d]
            if all(s._line_ok(a,b,st['pitch'],st['roll']) for a,b in zip(arc[:-1],arc[1:])):pts=arc;s.log(f'  move: carry {top*100:.0f} cm up, across, down')
        try:
            for k,(a,b) in enumerate(zip(pts[:-1],pts[1:])):s.mo.line(a,b,st['pitch'],st['roll'],label='move' if len(pts)==2 else f'move {k+1}/{len(pts)-1}')
        except ValueError as e:raise SkillError('unreachable',stage='move',detail=str(e))
        except (Stall,Rejected) as e:raise SkillError('blocked',stage='move',detail=str(e))
        st['grasp']=g+np.asarray(d,float)
    def push(s,ref,direction,dist,standoff=0.05):
        """closed jaws behind the object (opposite the push direction), slide dist along direction.
        twin-push: the contact is low (below the height at which a free object of this footprint tips over, ~2.5 cm
        above its floor) and the hand pose is chosen so the wrist camera's case trails the finger tips (low tool pitch
        with the case rolled up, or a steep pitch with it rolled back). The old push (steep pitch, mid-height) led
        with the camera case: it only worked while the case had no collision (twin-clip). The hand's travel past the
        contact is kept in state['push'] for verification (a push stopped early did not move the object far)."""
        if PUSH_MODE=='legacy':return s._push_legacy(ref,direction,dist,standoff)
        s.mo.lease(90);seg=s.observe(ref);P=np.asarray(seg['P']);c=np.asarray(seg['ctr'],float)
        dvec=unit(np.r_[direction[:2],0]);back=float(((P-c)@dvec).min())
        fz=seg.get('floor_z');fz=FLOOR_Z if fz is None else fz;top=float(np.percentile(P[:,2],90));h=top-fz
        zc=fz+min(PUSH_Z,0.5*h);zt=fz+max(0.5*h,0.015)   # wanted contact / highest one tried (the old push's mid-height)
        s.state['push']={'want':dist,'got':0.0,'blocked':True,'dir':dvec.tolist()}   # until the slide has run: a push that never started moved nothing
        s.mo.close();why={}
        # the lowest reachable contact wins (a free object tips over less), then the order of PUSH_CANDS. The arm gate
        # keeps the TCP 2 cm above the floor, so with the fingers down the tips cannot get below ~5 cm (reachgrid.py)
        found=None
        for off in PUSH_SHIFTS:   # no pose from here: the base steps back or ahead first (it shifts the object in the arm frame)
            if off and dvec[0]<0.95:break
            co=c-np.array([off,0,0])
            for zg in np.arange(zc,zt+1e-4,PUSH_DZ):
                for pitch,up in PUSH_CANDS:
                    r=s._push_pose(co,dvec,back,fz,top,zg,pitch,up,dist,standoff)
                    if isinstance(r,str):why[f'{off:+.2f}{pitch:+.2f}{"u" if up else "d"}']=r;continue
                    found=(off,pitch,up,r);break
                if found:break
            if found:break
        if found is None:
            if PUSH_DEBUG:s.log(f'  push unreachable: contact {(zc-fz)*100:.1f}..{(zt-fz)*100:.1f} cm, back face x {c[0]+back*dvec[0]:.3f}; '+'; '.join(f'{k}:{v}' for k,v in why.items() if k.startswith('+0.00')))
            raise SkillError('unreachable',stage='push',detail='; '.join(f'{k}:{v}' for k,v in why.items() if k.startswith('+0.00'))[:300])
        off,pitch,up,(start,end,roll,mode,hi)=found
        if off:
            s.log(f'  push: base {"ahead" if off>0 else "back"} {abs(off)*100:.0f} cm for a reachable contact')
            s.mo.base(0.04*np.sign(off),0,0,abs(off)/0.04);s.env.wait(0.3);s.state['base_shift']=s.state.get('base_shift',0.0)+off
        s.state['push']['base']=bool(off) or mode=='base'   # the base drove (back 6 cm then ahead 6 cm nets 0 in base_shift, but a stalled drive does not)
        s.log(f'  push: pitch {pitch:+.2f} case {"up" if up else "back"}, contact {(start[2]-fz)*100:.1f} cm above the floor, '+('arm' if mode=='arm' else 'base drives')+f' {dist*100:.1f} cm')
        contact=start+dvec*(standoff-PUSH_TIP_AHEAD);drove=[0.0]
        def travel():
            try:return float((s.m.grasp_point(s.env.raw())-contact)@dvec)+drove[0]
            except Exception:return drove[0]
        try:
            s.mo.to(hi,pitch,roll=roll,label='push-above')
            if PUSH_LOOK:
                sh=np.array([off,0,0]);r2=s._push_relook(dict(seg,P=np.asarray(seg['P'])-sh),c-sh,dvec,back,fz,top,zc,zt,dist,standoff)   # the base stepped by off since the look
                if r2 is not None:
                    pitch,up,(start,end,roll,mode,hi)=r2;contact=start+dvec*(standoff-PUSH_TIP_AHEAD)
                    s.mo.to(hi,pitch,roll=roll,label='push-above')
            s.mo.line(hi,start,pitch,roll,label='push-down')
            s.mo.line(start,end,pitch,roll,label='push')
            if mode=='base':
                # the arm holds the tips on the back face and the base drives the rest (the arm cannot reach the end
                # of a low push: reachgrid.py); the drive is undone by the router like DORA_GRIP=fwd's (base_shift)
                dd=dist*PUSH_GAIN;t=dd/PUSH_V;s.mo.base(PUSH_V,0,0,t);s.env.wait(0.3);drove[0]=dd
                s.state['base_shift']=s.state.get('base_shift',0.0)+dd
        except ValueError as e:s.state['push'].update(got=travel(),blocked=True);raise SkillError('unreachable',stage='push',detail=str(e))
        except (Stall,Rejected) as e:s.state['push'].update(got=travel(),blocked=True);raise SkillError('blocked',stage='push',detail=str(e))
        finally:s.state.update(grasp=s.m.grasp_point(s.env.raw()),pitch=pitch,roll=roll,approach=dvec,holding=False)   # retreat: straight back off the object first (rising along the fingers with them still on a tall object's back dragged it over: cupdiag.py)
        s.state['push'].update(got=travel(),blocked=False)
    def _push_relook(s,seg,c,dvec,back,fz,top,zc,zt,dist,standoff):
        """near view from above the push start: (pitch, up, pose) re-planned for the corrected object position, or None
        (not seen, the shift is noise or too big to trust, or no pose from here). The cup's far-view position was ~2 cm
        off and the hand came down on its rim (cupdiag.py, seed 1000)"""
        try:seg2=s.per.locate(seg,near=True)
        except Exception as e:s.log('  push look failed',e);return None
        if seg2 is None:s.log('  push look: not seen');return None
        t=np.asarray(register(seg['P'],seg2['P']),float);t[2]=0.0;d=float(np.linalg.norm(t))
        s.log(f'  push look: object shifted {d*1000:.1f} mm {np.round(t*1000).astype(int).tolist()}')
        if d<PUSH_LOOK_MIN or d>PUSH_LOOK_MAX:return None
        c2=c+t
        for zg in np.arange(zc,zt+1e-4,PUSH_DZ):
            for pitch,up in PUSH_CANDS:
                r=s._push_pose(c2,dvec,back,fz,top,zg,pitch,up,dist,standoff)
                if not isinstance(r,str):return pitch,up,r
        s.log('  push look: no pose for the corrected position, keeping the first plan');return None
    def _push_pose(s,c,dvec,back,fz,top,zg,pitch,up,dist,standoff):
        """(start, end, roll, mode) for one candidate tool pitch with the grasp point at height zg, or a reason string.
        The wrist roll puts the camera case up (up=True) or back against the push (up=False); at the contact pose every
        case corner must trail the object's back face by PUSH_CASE_CLEAR (or pass over its top) and stay above the floor.
        mode 'arm': the arm slides the whole distance; 'base': the arm only puts the tips on the back face (end) and
        the base drives the distance (a forward push whose far end the arm cannot reach)."""
        start=c+dvec*(back-standoff);lo=s.floor_low(start,max(0.0,pitch))-abs(GRIPPER['grasp'][2])*math.sin(max(0.0,-pitch))   # fingers tilted up: the TCP (gated) is above the grasp point
        if zg<lo+0.002:return f'below the floor gate ({(lo-fz)*100:.1f} cm)'
        start[2]=zg;end=start+dvec*(dist+standoff);contact=start+dvec*(standoff-PUSH_TIP_AHEAD);press=start+dvec*(standoff-PUSH_TIP_AHEAD+PUSH_PRESS)
        try:r0=s.mo.solve(contact,pitch)
        except ValueError as e:return 'ik contact'
        # wrist roll: the ones that keep the case and the housing furthest behind the pads come first (parts above the
        # object's top cannot touch it); ties: the case up (up=True) or back against the push. The first whose whole
        # approach also keeps them off the robot's own deck wins (rolled back, the case hit the deck on the way down)
        lo,hi0=s.m.arm.rng['5'];ranked=[]
        def lead_of(rr):   # how far the case/housing is ahead of the pads along the push (< 0: behind them)
            p,R=s.m.tcp(rr);W=p+HULL@R.T;W=W[W[:,2]<top+0.01];P=PADS[:8] if PUSH_FIXED else PADS;pad=float(((p+P@R.T)@dvec).max())
            ld=float((W@dvec).max()-pad) if len(W) else -1.0
            if PUSH_FIXED and float(((p+PADS[8:]@R.T)@dvec).max())>pad+PUSH_MOVING_LEAD:ld=max(ld,0.0)   # the moving finger leads: rejected
            return ld,p,R
        for t in range(lo+60,hi0-60,10):
            ld,_,R=lead_of({**r0,'5':t});v=R@CASE_CTR;sc=v[2] if up else -(v@dvec)
            ranked.append(((round(max(ld,-PUSH_CASE_CLEAR-0.01),3),-sc),t,ld))
        ranked.sort();why='housing ahead'
        for _,roll,ld in ranked[:PUSH_ROLLS]:
            if ld>-PUSH_CASE_CLEAR:why=f'housing {ld*100:+.1f} cm from the pads';break
            try:
                rc=s.mo.solve(contact,pitch,roll=roll);poses=[rc]+[s.mo.solve(q,pitch,roll=roll) for q in (start,press)]
            except ValueError as e:why='ik approach';continue
            # come down behind the object from above its top where the arm reaches (moving straight from the look pose
            # to a point below the top swept the hand into tall objects: 'push-above: tracking error')
            hi=None
            for hz in (max(zg+PUSH_UP,top+0.03),zg+PUSH_UP):
                h=start-dvec*PUSH_BACK;h[2]=hz
                try:poses+=[s.mo.solve(h,pitch,roll=roll),s.mo.solve((h+start)/2,pitch,roll=roll)];hi=h;break
                except ValueError:pass
            if hi is None:why='ik above';continue
            if min(s._deck_clear(r) for r in poses)<0:why='case at the deck';continue
            p,R=s.m.tcp(rc);W=p+HULL@R.T
            if W[:,2].min()<fz+0.008:why='hand at the floor';continue
            break
        else:return why
        if ld>-PUSH_CASE_CLEAR:return why
        try:s.mo.solve(end,pitch,roll=roll);return start,end,roll,'arm',hi
        except ValueError:pass
        if not PUSH_BASE or dvec[0]<0.95 or dist<PUSH_BASE_MIN:return 'ik end'
        return start,press,roll,'base',hi
    def _deck_clear(s,rr):
        """m: how far the case and the housing stay off the robot's deck (over it: above its surface, the arm frame's z=0;
        below it: ahead of its front face); < 0 = they hit it"""
        p,R=s.m.tcp(rr);W=p+HULL@R.T;dx=s.m.arm.deck_x
        return float(np.min(np.where(W[:,2]>=PUSH_DECK,np.inf,W[:,0]-dx-PUSH_DECK)))
    def _push_legacy(s,ref,direction,dist,standoff=0.05):
        """twin-v2 push (DORA_PUSH=legacy): closed jaws behind the object (opposite the push direction), mid-height, slide dist along direction"""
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
