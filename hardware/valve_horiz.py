"""Runs ON robot B: turn the side-mounted quarter-turn valve by a HORIZONTAL reach (owner's method, 2026-10-29):
hand sunk to lever height, tool level (pitch 0), jaws closing vertically (pinch the flat lever across its thickness),
slide in radially over the lever tip, close, then lift the tip on an arc about the horizontal stem (lever 0 -> 90 deg).
Usage: valve_horiz.py cx cy cz px py [deg=90] [dry]   c = grip centre, p = stem pivot (xy, at lever height), arm base frame."""
import sys,math,numpy as np
from valve_run import *
from valve_rgb import rgb_lever
a=[x for x in sys.argv[1:] if '=' not in x and x!='dry'];kw=dict(x.split('=') for x in sys.argv[1:] if '=' in x)
C=np.array(list(map(float,a[:3])));PIV=np.array([float(a[3]),float(a[4]),C[2]]);DEG=float(kw.get('deg',90));DRY='dry' in sys.argv;PT=float(kw.get('pitch',0.3))
w=C-PIV;w[2]=0;R=float(np.linalg.norm(w));w/=R          # pivot -> grip, horizontal
d=C.copy();d[2]=0;d/=np.linalg.norm(d)                   # radial approach direction (from the shoulder)
OPEN=2800
def tcp_for_center(c,pitch,roll=None):   # seed the TCP ahead of the centre (level tool): the centre itself is often too close to solve
    r=dict(raw(),**({'5':roll} if roll else {}));x=np.asarray(c,float)+0.036*d
    for _ in range(3):
        rr=dict(r,**ARM.ik(x.tolist(),r,pitch));_,Rm=ARM.fk(rr);x=np.asarray(c)-Rm@G
    return x
def move_center(c,pitch,roll=None,label='pose'):return move_to(tcp_for_center(c,pitch,roll),pitch,roll,label)
def center_now():
    p,Rm,_=tcp_pose();return p+Rm@G
def arc(th):return PIV+R*(math.cos(th)*w+math.sin(th)*np.array([0,0,1.]))
log('grip',C.round(3),'pivot',PIV.round(3),'R',round(R,3),'approach',d.round(2))
r=raw();roll,sc=pinch_roll(dict(r,**ARM.ik(tcp_for_center(C,PT).tolist(),r,PT)),np.array([0,0,1.]));log('roll',roll,'vertical-jaw align',round(sc,3))
for th in [None,*np.radians(np.arange(0,DEG+1,10))]:
    tg=ARM.ik(tcp_for_center(C-0.08*d+np.array([0,0,0.05]) if th=='near' else C-0.035*d if th is None else arc(th),PT,roll).tolist(),dict(r,**{'5':roll}),PT);rr={**dict(r,**{'5':roll}),**tg};m=min(min(rr[k]-ARM.rng[k][0],ARM.rng[k][1]-rr[k]) for k in '1234');assert m>40,f'joint within {m} ticks of a limit at {th}: {rr}'   # whole arc must solve with margin
log('arc solvable');
if DRY:sys.exit()
lease(90)
try:
    grip(OPEN,'open')
    cam=Cam()
    OFFS=[(0,0),(0,.015),(0,-.015),(.015,0),(-.015,0),(.015,.015),(-.015,-.015)]   # (dy, dz) search when the jaws close on air
    try:
        for k,(dy,dz) in enumerate(OFFS):
            lease(90);side=np.array([-d[1],d[0],0.])   # horizontal, perpendicular to the approach
            Ck=C+dy*side+[0,0,dz]
            move_center(Ck-0.035*d,PT,roll,f'pre-grasp {k} dy={dy} dz={dz}');cam.read(f'horiz-pre{k}')
            move_center(Ck,PT,roll,f'reach in {k}');cam.read(f'horiz-in{k}')
            while True:
                cur=raw()['6'];joints({'6':max(GRIP_MIN,cur-150)},.5,'close');new=raw()['6']
                if new>=cur-25 or new<=GRIP_MIN+10:break
            g=raw()['6'];log('try',k,'jaw stopped at',g,'empty ~',GRIP_MIN)
            if g>GRIP_MIN+30:C=Ck;w=C-PIV;w[2]=0;R=float(np.linalg.norm(w));w/=R;log('GRASPED at',C.round(3));break
            grip(OPEN,'reopen');move_center(Ck-0.035*d,PT,roll,'back off')
        else:raise RuntimeError('lever not found by the search')
    finally:cam.close()
    joints({'6':g+50},.4,'cage')
    for th in np.radians(np.arange(10,DEG+1,10)):move_center(arc(th),PT,roll,f'lift {math.degrees(th):.0f} deg')
    log('TURNED',DEG)
finally:
    try:
        grip(OPEN,'release');p=center_now();move_center(p-0.03*d+[0,0,0.01],PT,roll,'back out')
    except BaseException as e:log('back-out failed',repr(e)[:200])
    joints_path(REST,'rest')
