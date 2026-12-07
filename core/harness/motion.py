"""Arm/base motion through the controller gate. Every motion is a sequence of ordinary gateway commands (joints,
velocity), so the real controller's safety (limits, step/speed caps, keep-out, posture) applies unchanged.
IK: kin.Arm.ik (position + tool pitch, roll held) wrapped with a roll search that aligns the jaw closing axis and a
fixed-point loop that puts the GRASP point (between the finger pads), not the TCP, on the target."""
import math
import numpy as np
import kin
from env import Rejected
from geom import GRIPPER

STEP=330   # ticks per joints command (gate: 400)
# twin-grip switches (all off by default = twin-v2): DORA_GRIP_SQUEEZE ticks the jaw is driven past its stall to hold
# (default 120, which leaves the twin's gripper at ~75% of its torque limit; >=250 saturates it)
SQUEEZE=int(__import__('os').environ.get('DORA_GRIP_SQUEEZE','120'))

class Motion:
    def __init__(s,env,model):s.env=env;s.m=model;s.arm=model.arm
    # ------------------------------------------------------------------ IK
    def solve(s,grasp_pt,pitch,close_dir=None,raw=None,roll=None,signed=False):
        """raw joint targets {1..5} putting the grasp point at grasp_pt with tool pitch (rad, + down) and the jaw
        closing axis as parallel as possible to close_dir (horizontal or any). Raises ValueError if unreachable."""
        raw=dict(raw or s.env.raw());g=np.asarray(grasp_pt,float);G=GRIPPER['grasp']
        if roll is not None:raw['5']=int(roll)
        x=g.copy()
        for it in range(4):
            tg=s.arm.ik(x.tolist(),raw,pitch);rr={**raw,**tg}
            if close_dir is not None and it<2 and roll is None:
                rr['5']=s.best_roll(rr,close_dir,signed) if signed else s.best_roll(rr,close_dir);raw['5']=rr['5']
            p,R=s.m.tcp(rr);x=g-R@G
        rr={**raw,**s.arm.ik(x.tolist(),raw,pitch)};p,R=s.m.tcp(rr)
        err=np.linalg.norm(p+R@G-g)
        if err>0.006:raise ValueError(f'grasp point off by {err*1000:.0f} mm')
        q=s.arm.q(rr)
        if s.arm.clearance(q)<0:raise ValueError('keep-out at goal')
        if np.any(q[:4]<kin.Q_MIN[:4]+0.02) or np.any(q[:4]>kin.Q_MAX[:4]-0.02):raise ValueError('outside the gate joint limits')
        lo=min(min(rr[k]-s.arm.rng[k][0],s.arm.rng[k][1]-rr[k]) for k in '1234')
        if lo<25:raise ValueError(f'joint within {lo} ticks of a limit')
        return {k:int(rr[k]) for k in '12345'}
    def best_roll(s,raw,close_dir,signed=False):
        c=np.asarray(close_dir,float);c/=np.linalg.norm(c);best=None
        lo,hi=s.arm.rng['5']
        for t in range(lo+60,hi-60,10):
            rr=dict(raw,**{'5':t});_,R=s.m.tcp(rr);sc=(R@GRIPPER['close_axis'])@c;sc=sc if signed else abs(sc)
            if best is None or sc>best[0]+1e-3 or (abs(sc-best[0])<=1e-3 and abs(t-raw['5'])<abs(best[1]-raw['5'])):best=(sc,t)
        return best[1]
    def look_solve(s,point,dist=0.30,raw=None,tilt_max=1.35):
        if not kin.IK_CACHE:return s._look_solve(point,dist,raw,tilt_max)
        raw=dict(raw or s.env.raw());k=('look',s.arm.arm_key(),tuple(np.asarray(point,float).tolist()),dist,tuple(sorted(raw.items())),tilt_max);h=kin._IKM.get(k)
        if h is None:
            kin.IKM_STATS['miss']+=1
            try:h=(True,s._look_solve(point,dist,raw,tilt_max))
            except ValueError as e:h=(False,str(e))
            kin._IKM[k]=h
        else:kin.IKM_STATS['hit']+=1
        if h[0]:return dict(h[1])
        raise ValueError(h[1])
    def _look_solve(s,point,dist=0.30,raw=None,tilt_max=1.35):
        """joint targets putting the wrist camera dist (m, true depth) from point, looking at it (point near the image
        centre), arm as folded as possible. Generic observation pose for any target."""
        from scipy.optimize import minimize
        raw=dict(raw or s.env.raw());P=np.asarray(point,float);q0=s.arm.q(raw)
        def cost(x):
            q=q0.copy();q[:4]=x;rr={**raw,**s.arm.raw(q)}
            c,R=s.m.cam(rr);v=P-c;d=np.linalg.norm(v)
            ang=math.acos(max(-1,min(1,(R[:,2]@v)/d)))
            pen=max(0,-s.arm.clearance(q))*50+np.sum(np.maximum(0,kin.Q_MIN[:4]+0.05-x)+np.maximum(0,x-kin.Q_MAX[:4]+0.05))*10
            return ang**2+4*(d-dist)**2+0.3*max(0,s.arm.reach(q)-0.10)**2+pen
        best=None
        pan=math.atan2(P[1]-kin.PAN[1],P[0]-kin.PAN[0])
        # start points from the present pose rounded to 0.05 rad: the look has a one-parameter family of solutions and
        # which start wins flipped with 2 ticks of encoder/sag noise (world-model calibration, seed 18: the twin and a
        # rollout from the same pose +-2 ticks went to elbows 28 deg apart, and the second view lost the target)
        q0s=np.round(q0[:4]/0.05)*0.05
        for seed in (q0s,np.r_[pan,q0s[1:4]],np.r_[pan,-0.6,1.2,0.6],np.r_[pan,-0.2,0.6,1.0]):
            r=minimize(cost,seed,method='Nelder-Mead',options={'xatol':1e-3,'fatol':1e-6,'maxiter':600})
            if best is None or r.fun<best.fun:best=r
        q=q0.copy();q[:4]=best.x;rr={**raw,**s.arm.raw(q)}
        c,R=s.m.cam(rr);v=P-c;ang=math.degrees(math.acos((R[:,2]@v)/np.linalg.norm(v)))
        if ang>12 or s.arm.clearance(q)<0:raise ValueError(f'cannot look at {np.round(P,3).tolist()}: off-axis {ang:.0f} deg')
        return {k:int(rr[k]) for k in '1234'}
    def look(s,point,dist=0.30):return s.joints(s.look_solve(point,dist),'look')
    # ------------------------------------------------------------------ execution
    def joints(s,tg,label='',tol=60):
        """go to raw targets in <=STEP-tick segments (each one gated by the controller)"""
        cur=s.env.raw();tg={str(k):int(v) for k,v in tg.items()}
        d=max([abs(tg[k]-cur[k]) for k in tg]+[0])
        n=max(1,math.ceil(d/STEP))
        for i in range(1,n+1):
            g={k:round(cur[k]+(tg[k]-cur[k])*i/n) for k in tg}
            r=s.env.raw();g={k:v for k,v in g.items() if v!=r[k]}
            if not g:continue
            dd=max([abs(v-r[k]) for k,v in g.items() if k!='6']+[0])
            t=min(3.0,round(kin.min_duration(dd,kin.QD_MAX)*1.25+0.2,2)) if dd else 0.8
            st=s.env.send({'kind':'joints','targets':g,'duration':t})
            if st!='done':
                s.env.wait(0.3);r=s.env.raw();err=max(abs(r[k]-g[k]) for k in g if k!='6') if set(g)-{'6'} else 0
                if err>tol:raise Stall(f'{label}: tracking error {err} ticks')
        # gravity sag: re-aim once by the residual
        r=s.env.raw();err={k:r[k]-tg[k] for k in tg if k!='6'}
        if err and 12<max(map(abs,err.values()))<=120:
            g={k:tg[k]-e for k,e in err.items() if abs(e)>12}
            try:s.env.send({'kind':'joints','targets':g,'duration':0.8})
            except Rejected:pass
        return s.env.raw()
    def to(s,grasp_pt,pitch,close_dir=None,roll=None,label=''):
        return s.joints(s.solve(grasp_pt,pitch,close_dir,roll=roll),label)
    def line(s,a,b,pitch,roll,step=0.015,label='line'):
        """straight grasp-point path a->b at fixed pitch/roll (IK every <=step m)"""
        a,b=np.asarray(a,float),np.asarray(b,float);n=max(1,math.ceil(np.linalg.norm(b-a)/step))
        for i in range(1,n+1):s.joints(s.solve(a+(b-a)*i/n,pitch,roll=roll),f'{label} {i}/{n}')
    def gripper(s,target,t=0.8):
        """move the jaw toward target ticks in <=350 steps; returns final ticks (stalls on objects)"""
        if target>s.env.raw()['6']:s.stall=None   # opening: no longer holding anything
        for _ in range(6):
            p=s.env.raw()['6']
            if abs(p-target)<15:break
            g=p+max(-350,min(350,target-p))
            s.env.send({'kind':'joints','targets':{'6':int(g)},'duration':t});n=s.env.raw()['6']
            if abs(n-p)<20:break
        return s.env.raw()['6']
    def close(s):
        """close until the jaw stalls; -> (ticks, holding?)"""
        while True:
            cur=s.env.raw()['6'];s.env.send({'kind':'joints','targets':{'6':max(GRIPPER['empty']-15,cur-150)},'duration':0.5});s.env.wait(0.15);new=s.env.raw()['6']
            if new>=cur-25 or new<=GRIPPER['empty']:break
        g=s.env.raw()['6'];held=g>GRIPPER['empty']+GRIPPER['stall_margin']
        if held:   # keep squeezing: if the object slips out the jaw closes further and holding() turns False
            s.env.send({'kind':'joints','targets':{'6':max(GRIPPER['empty']-15,g-SQUEEZE)},'duration':0.4});s.stall=s.env.raw()['6']
        return g,held
    def holding(s):
        st=getattr(s,'stall',None);g=s.env.raw()['6'];return st is not None and g>GRIPPER['empty']+GRIPPER['stall_margin'] and g>=st-90   # squeeze goal is stall-120
    def base(s,vx,vy,wz,t):
        """base velocity for t seconds (split into <=3 s commands)"""
        t=float(t)   # the core's gate takes a plain float only (numpy scalars are rejected)
        while t>0.05:
            d=min(3.0,t);s.env.send({'kind':'velocity','velocity':[float(vx),float(vy),float(wz)],'duration':d});t-=d
    def lease(s,sec=90):
        try:s.env.send({'kind':'lease','seconds':sec})
        except Rejected:pass
    def rest(s):
        r=s.arm.raw(np.array([0,kin.REST['2'],kin.REST['3'],kin.REST['4'],0]))
        # roll (5) and pan (1) too: after a grasp the wrist is rolled up to 90 deg, the camera with it, and every
        # later look_solve (which keeps the present roll) failed off-axis, so re-surveys saw 1 view of 4
        s.joints({'4':r['4'],'5':r['5']},'rest wrist');s.joints({k:r[k] for k in '123'},'rest')

class Stall(RuntimeError):pass
