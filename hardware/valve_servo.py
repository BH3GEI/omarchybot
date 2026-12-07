"""Runs ON robot B: image-based alignment for the horizontal valve grasp (owner's method: hand sunk, tool level).
The grasp centre is projected into the wrist image through the tcp->camera extrinsic only (arm FK cancels), the lever is
segmented (orange), and the hand moves perpendicular to the approach until the lever centre-line passes through the
projected grasp centre. Then reach in, close, cage, lift the tip on an arc about the horizontal stem.
Usage: valve_servo.py cx cy cz px py [probe] [deg=90] [pitch=.3] [ahead=.06]"""
import sys,math,numpy as np,cv2
from valve_run import *
a=[x for x in sys.argv[1:] if '=' not in x and x!='probe'];kw=dict(x.split('=') for x in sys.argv[1:] if '=' in x)
C=np.array(list(map(float,a[:3])));PIV=np.array([float(a[3]),float(a[4]),C[2]])
DEG=float(kw.get('deg',90));PT=float(kw.get('pitch',0.3));AHEAD=float(kw.get('ahead',0.06));PROBE='probe' in sys.argv
d=C.copy();d[2]=0;d/=np.linalg.norm(d);side=np.array([-d[1],d[0],0.]);Z=np.array([0,0,1.])
OPEN=2800
def tcp_for_center(c,pitch,roll=None):
    r=dict(raw(),**({'5':roll} if roll else {}));x=np.asarray(c,float)+0.036*d
    for _ in range(3):
        rr=dict(r,**ARM.ik(x.tolist(),r,pitch));_,Rm=ARM.fk(rr);x=np.asarray(c)-Rm@G
    return x
def move_center(c,roll,label):return move_to(tcp_for_center(c,PT,roll),PT,roll,label)
def center_now(r=None):
    p,Rm,_=tcp_pose(r);return p+Rm@G
def observe(cam,tag):
    """-> (target pixel, lever line (point, unit dir) in pixels, offset vector px from target to the line, mask n, img)"""
    img,D,i,r=cam.read(tag);T=center_now(r)+AHEAD*d;tp=px_of(T,r,i)[0]
    m=orange_mask(img);out=img.copy();cv2.circle(out,tuple(int(v) for v in tp),8,(0,255,0),2)
    if m is None:cv2.imwrite(f'{OUT}/{tag}-ov.jpg',out);return tp,None,None,0,(img,i,r,T)
    vs,us=np.nonzero(m);P=np.c_[us,vs].astype(float);c0=P.mean(0);ax=np.linalg.svd(P-c0)[2][0]
    rel=tp-c0;off=-(rel-(rel@ax)*ax)          # target -> nearest point on the lever centre-line
    cv2.line(out,tuple((c0-ax*300).astype(int)),tuple((c0+ax*300).astype(int)),(255,0,0),2)
    cv2.imwrite(f'{OUT}/{tag}-ov.jpg',out)
    return tp,(c0,ax),off,len(P),(img,i,r,T)
def px_to_base_shift(off,ctx):
    """pixel offset at the target's depth -> base-frame shift, keeping only side/vertical components"""
    img,i,r,T=ctx;c,Rc=cam_pose(r);tc=(T-c)@Rc;zc=tc[2]
    dc=np.array([off[0]*zc/i['fx'],off[1]*zc/i['fy'],0.]);db=Rc@dc
    return (db@side)*side+(db@Z)*Z
r=raw();roll,sc=pinch_roll(dict(r,**ARM.ik(tcp_for_center(C,PT).tolist(),r,PT)),Z);log('roll',roll,'align',round(sc,3))
lease(90);cam=Cam()
try:
    grip(OPEN,'open');Cp=C-AHEAD*d;move_center(Cp,roll,'pre-grasp (ahead %.2f)'%AHEAD)
    for k in range(6):
        tp,line,off,n,ctx=observe(cam,f'servo{k}')
        log(f'servo {k}: target px {tp.round(0)}, lever n={n}, offset px {None if off is None else off.round(0)}')
        if PROBE or line is None:break
        sh=px_to_base_shift(off,ctx);log('  shift',sh.round(4))
        if np.linalg.norm(off)<12:break
        if np.linalg.norm(sh)>0.012:sh*=0.012/np.linalg.norm(sh)
        Cp=Cp+sh;move_center(Cp,roll,f'align {k}')
    if PROBE:raise SystemExit('probe only')
    lease(90);C=Cp+AHEAD*d;w=C-PIV;w[2]=0;R=float(np.linalg.norm(w));w/=R
    move_center(Cp+0.5*AHEAD*d,roll,'reach half');observe(cam,'half')
    move_center(C,roll,'reach in');observe(cam,'in')
    while True:
        cur=raw()['6'];joints({'6':max(GRIP_MIN,cur-150)},.5,'close');new=raw()['6']
        if new>=cur-25 or new<=GRIP_MIN+10:break
    g=raw()['6'];log('jaw stopped at',g,'empty ~',GRIP_MIN)
    if g<=GRIP_MIN+30:raise RuntimeError('closed on nothing')
    joints({'6':g+50},.4,'cage')
    for th in np.radians(np.arange(10,DEG+1,10)):
        move_center(PIV+R*(math.cos(th)*w+math.sin(th)*Z),roll,f'lift {math.degrees(th):.0f} deg')
    log('TURNED',DEG)
finally:
    try:
        grip(OPEN,'release');p=center_now();move_center(p-0.04*d+[0,0,0.01],roll,'back out')
    except BaseException as e:log('back-out failed',repr(e)[:200])
    cam.close()
    for v in (2700,2350,2000,1867):
        try:joints({'5':v},1.0,'unroll')
        except BaseException as e:log('unroll',repr(e)[:100])
    joints_path(REST,'rest')
