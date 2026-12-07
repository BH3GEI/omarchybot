"""Runs ON B (orbbec venv): valve turn sequence after the base approach. argv: phase list, e.g. 'pregrasp' or 'all'.
Every arm move goes through the controller gate (kin.py: floor/deck keep-out, step/speed caps); a lease keeps the
posture rule from folding the arm mid-task (idle hold rule still active)."""
import sys,os;sys.path.insert(0,os.path.expanduser('~/valve-skill'))
from valve_bot import *
PITCH_DOWN=1.45          # tool pitch (rad, + down) for grasp: near vertical
PRE_H=0.08               # pre-grasp TCP height above the grip point
GRIP_FROM_TIP=0.012      # grip point this far in from the visible tip
PIVOT_BEYOND_ROOT=0.015  # stem axis this far beyond the visible (orange) root
GRASP_DZ=-0.004          # TCP (finger tips) this far below the lever mid-line at grasp
GRIP_OPEN,GRIP_MIN,CAGE=2750,2095,25
ST={}                    # shared state between phases (saved to OUT/state.json)
def save():json.dump({k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in ST.items()},open(f'{OUT}/state.json','w'))
def lease(s=90):
    r=api({'id':uuid.uuid4().hex,'kind':'lease','seconds':s});return r
def pinch_roll(r,pinch):
    """raw roll (joint 5) making the jaw closing axis (tcp y) parallel to the horizontal pinch direction"""
    best=None
    for t in range(ARM.rng['5'][0]+40,ARM.rng['5'][1]-40,8):
        rr=dict(r,**{'5':t});_,R=ARM.fk(rr);y=R[:,1];sc=abs(y@pinch)
        if best is None or sc>best[0]+1e-3 or (abs(sc-best[0])<1e-3 and abs(t-r['5'])<abs(best[1]-r['5'])):best=(sc,t)
    return best[1],best[0]
GATE=kin.Arm(kin.CAL['B'])   # controller's model, for a second floor check
def move_to(x,pitch,roll=None,label='pose'):
    """IK (planning model) then joint-space path in <=330-tick steps; roll optionally set; floor clearance must hold
    under both the planning model and the controller model"""
    r=raw();rr=dict(r,**({'5':roll} if roll else {}))
    tg=ARM.ik(list(map(float,x)),rr,pitch);tg={**{k:rr[k] for k in '12345'},**tg}
    q=ARM.q({**rr,**tg})
    if min(ARM.clearance(q),GATE.clearance(q))<0:raise ValueError(f'{label}: floor/deck clearance <0 under one of the models')
    return joints_path(tg,label)
def grip(t,label='grip'):
    while abs(raw()['6']-t)>15:
        p=raw()['6'];st,s=joints({'6':p+max(-350,min(350,t-p))},.8,label)
        if abs(raw(s)['6']-p)<20:break   # stalled on something
    return raw()['6']
REST={'2':1390,'3':3075,'4':1660,'5':1861}
VIEW={'1':2077,'2':1390,'3':3075,'4':1760,'5':1861}   # folded, wrist ~8 deg below rest: near-floor lever mid-image
GOAL_X,GOAL_Y=0.24,0.0  # lever centre in arm base frame for the grasp (reachable with a near-vertical tool)
def rest(cam=None):
    mark('rest');joints_path(REST,'rest')
def approach(cam,tol=0.02):
    mark('approach: base closes the loop on the lever centre (depth)')
    for k in range(12):
        L,_=look(cam,f'approach-{k:02d}')
        if not L or 'ctr' not in L:raise RuntimeError(f'lever not seen {L}')
        c=np.array(L['ctr']);log('lever',{k:v for k,v in L.items() if k!='P'})
        if k==0:ST['lever_start']=L['ctr'];ST['lever_start_axis']=L['axis']
        dx,dy=c[0]-GOAL_X,c[1]-GOAL_Y
        if abs(dx)<tol and abs(dy)<tol:log('ARRIVED',c.round(3));ST['lever_at_base_goal']=L['ctr'];return
        if c[0]<0.17:raise RuntimeError('lever too close to the robot')
        d=math.hypot(dx,dy);step=min(d,0.10);v=0.05 if d>0.08 else 0.04;t=max(0.4,min(3,step/v))
        vel([dx/d*step/t,dy/d*step/t,0],t,f'base step {step:.3f}m')
        time.sleep(0.2)
    raise RuntimeError('approach did not converge')
def look(cam,tag,hmin=0.03,hmax=0.20,nmin=400):
    img,D,i,r=cam.read(tag);L=lever(img,D,i,r)
    if L and ('ctr' not in L or L['n3d']<nmin or not hmin<=L['h_above_floor']<=hmax):
        log('implausible lever detection, ignored',{k:v for k,v in L.items() if k!='P'});L=None
    return L,(img,D,i,r)
T0=[None]
def perceive(cam):
    """lever from the viewing pose -> grasp point near the tip, pivot estimate, pinch axis (all arm base frame)"""
    mark('perceive');joints_path(VIEW,'view')
    L,_=look(cam,'view-before');assert L,'lever not seen from the viewing pose'
    log('lever',{k:v for k,v in L.items() if k!='P'})
    e1,e2=np.array(L['ends'])
    root,tip=(e1,e2) if e1[0]>e2[0] else (e2,e1)      # root = end nearer the valve body (farther from the robot)
    u=tip-root;u[2]=0;u/=np.linalg.norm(u)            # horizontal, pivot -> tip
    pivot=root-u*PIVOT_BEYOND_ROOT;pivot[2]=float(np.mean([e1[2],e2[2]]))
    g=tip-u*GRIP_FROM_TIP;g[2]=pivot[2]
    R=float(np.linalg.norm((g-pivot)[:2]))
    pinch=np.array([u[1],-u[0],0.])
    ST.update(lever_view=L['ctr'],ends=L['ends'],angle_before=L['angle_deg'],tip=tip,root=root,u=u,pivot=pivot,grip=g,radius=R,pinch=pinch)
    log('grip',g.round(3),'pivot',pivot.round(3),'R',round(R,3),'pinch',pinch.round(2))
def pregrasp(cam):
    mark('pregrasp: tool down above grip point, jaws open, roll so jaws close along the stem axis')
    g=np.array(ST['grip']);above=g+[0,0,PRE_H]
    roll,sc=pinch_roll(dict(raw(),**ARM.ik(above.tolist(),raw(),PITCH_DOWN)),np.array(ST['pinch']));log('roll',roll,'align',round(sc,3))
    lease(90);T0[0]=time.time()
    move_to(above,PITCH_DOWN,roll,'pregrasp');grip(GRIP_OPEN,'open')
def grasp(cam):
    mark('grasp: descend in measured steps, close until the jaw stalls, then ease to a cage grip')
    g=np.array(ST['grip'])
    for h in (0.05,0.02,GRASP_DZ):
        move_to(g+[0,0,h],PITCH_DOWN,None,f'descend {h:+.3f}')
    p,_,_=tcp_pose();log('tcp at grasp',p.round(3),'h above floor',round(float(height(p)[0]),3))
    pos=GRIP_OPEN
    while True:
        cur=raw()['6'];st,s=joints({'6':max(GRIP_MIN,cur-120)},.6,'close');new=raw()['6']
        if new>=cur-25 or new<=GRIP_MIN+10:break
    ST['grip_closed']=raw()['6'];log('jaw stopped at',ST['grip_closed'],'(fully closed ~%d)'%GRIP_MIN)
    if ST['grip_closed']<=GRIP_MIN+30:raise RuntimeError('jaw closed on nothing: lever not between the jaws')
    joints({'6':ST['grip_closed']+CAGE},.5,'cage')
def turn(cam):
    mark('turn: grip point follows a 90 deg arc about the stem (lever tip up)')
    P=np.array(ST['pivot']);u=np.array(ST['u']);R=ST['radius'];g0=tcp_pose()[0]
    dz=g0[2]-np.array(ST['grip'])[2]
    for k,th in enumerate(np.radians(np.arange(10,91,10))):
        x=P+R*(math.cos(th)*u+math.sin(th)*np.array([0,0,1.]))+[0,0,dz]
        move_to(x,PITCH_DOWN,None,f'turn {math.degrees(th):.0f}deg')
        if time.time()-T0[0]>75:raise RuntimeError('lease nearly spent')
    ST['turned']=True
def release(cam):
    mark('release + lift clear + fold')
    grip(GRIP_OPEN,'release');p=tcp_pose()[0]
    move_to(p+[0,0,0.06],PITCH_DOWN,None,'lift clear')
    joints_path(VIEW,'view')
def verify(cam):
    mark('verify from the viewing pose')
    joints_path(VIEW,'view');L,_=look(cam,'view-after',hmin=0.03,hmax=0.25,nmin=200)
    if L:log('lever after',{k:v for k,v in L.items() if k!='P'});ST['angle_after']=L['angle_deg'];ST['lever_after']=L['ctr']
    else:log('lever not seen after turn')
    joints_path(REST,'rest')
VIEW2={'1':2077,'2':1390,'3':3075,'4':1850,'5':1861}   # wrist further down: lever clear of the jaws in the image
YAW_SCALE=0.69           # base rotation achieved / commanded (calib/B.json)
def lever_line(L):
    """(tip, root, u pivot->tip unit, axis angle deg of u) - tip = end nearer the robot"""
    e1,e2=np.array(L['ends']);tip,root=(e1,e2) if np.hypot(*e1[:2])<np.hypot(*e2[:2]) else (e2,e1)
    u=tip-root;u[2]=0;u/=np.linalg.norm(u);return tip,root,u,math.degrees(math.atan2(u[1],u[0]))
def align(cam,X_ROOT=0.28,tol_deg=12,tol=0.02):
    """rotate/translate the base until the lever lies along the arm x axis (tip toward the robot), root at (X_ROOT, 0)"""
    mark('align: base yaw so the lever points at the robot, then centre it');joints_path(VIEW2,'view2')
    for k in range(22):
        L,_=look(cam,f'align-{k:02d}')
        if not L:   # search with the pan joint (detections are in the arm base frame, so pan is accounted for)
            for dp in (300,-300):
                joints_path({'1':VIEW2['1']+dp},f'search pan {dp:+d}',correct=False);L,_=look(cam,f'align-{k:02d}s{dp}')
                if L:break
            joints_path({'1':VIEW2['1']},'pan back',correct=False)
        assert L,'lever lost during align'
        tip,root,u,ang=lever_line(L);err=((ang-180+180)%360)-180   # want u = -x (180 deg)
        log(f'align {k}: u angle {ang:.1f} (err {err:+.1f}) tip {tip.round(3)} len {L["len"]}')
        if k==0:ST['lever_start']=L['ctr'];ST['lever_start_ends']=L['ends']
        c=np.array(L['ctr'])
        if abs(err)>tol_deg and (abs(c[1])>0.04 or not 0.22<c[0]<0.34):   # keep the lever in view: centre first
            dx,dy=c[0]-0.28,c[1];d=math.hypot(dx,dy);step=min(d,0.10);t=max(0.5,min(3,step/0.05))
            vel([dx/d*step/t,dy/d*step/t,0],t,f'recentre {step:.3f}');time.sleep(.2);continue
        if abs(err)>tol_deg:
            th=math.radians(max(-15,min(15,err)))/YAW_SCALE;t=max(0.5,min(3,abs(th)/0.25))
            vel([0,0,th/t],t,f'yaw {math.degrees(th*YAW_SCALE):+.0f}deg');time.sleep(.2);continue
        dx,dy=root[0]-X_ROOT,root[1]   # root (valve end) is always in view; the tip may be clipped
        if abs(dx)<tol and abs(dy)<tol:ST['aligned']=dict(tip=tip.tolist(),root=root.tolist(),ang=ang);log('ALIGNED');return
        if root[0]<0.17:raise RuntimeError('lever too close')
        d=math.hypot(dx,dy);step=min(d,0.08);t=max(0.5,min(3,step/0.04))
        vel([dx/d*step/t,dy/d*step/t,0],t,f'base step {step:.3f}');time.sleep(.2)
    raise RuntimeError('align did not converge')
# ---- along-lever grasp (after align: lever on the arm x axis, tip toward the robot, stem axis = arm y)
P_GRASP=1.2              # tool pitch at grasp (rad); 1.0 hits the deck keep-out this close
R_GRIP=0.045             # grip point this far from the stem axis (orange handle ~5 cm + ~1 cm metal root)
def perceive2(cam):
    mark('perceive2: lever line from the viewing pose');joints_path(VIEW2,'view2')
    L,_=look(cam,'view-before');assert L,'lever not seen'
    tip,root,u,ang=lever_line(L);P=L['P']
    y=float(np.median(P[:,1]));ztop=float(np.percentile(P[:,2],80))
    ST['u_dir']=u.tolist()
    pivot=np.array([root[0],root[1],ztop-0.008])-u*0.008   # stem axis: just beyond the orange root, ~mid-height of the plate
    g=pivot+u*R_GRIP;ST.update(ends=L['ends'],angle_before=L['angle_deg'],pivot=pivot,grip=g,radius=R_GRIP,lever_y=y,lever_ztop=ztop,
        lever_start=L['ctr'])
    log('lever',{k:v for k,v in L.items() if k!='P'});log('pivot',pivot.round(3),'grip',g.round(3))
def jaw_view(cam,tag):
    img,D,i,r=cam.read(tag);m=orange_mask(img);n=int(m.sum()) if m is not None else 0
    ctr=np.argwhere(m).mean(0)[::-1].round(0).tolist() if n else None;log('jaw view',tag,'orange px',n,'centroid(u,v)',ctr);return n,ctr
def pregrasp2(cam):
    mark('pregrasp2: above/behind the grip point, jaws open, closing along arm y')
    g=np.array(ST['grip']);above=g+[0,0,0.06]
    roll,sc=pinch_roll(dict(raw(),**ARM.ik(above.tolist(),raw(),P_GRASP)),np.array([0,1.,0]));log('roll',roll,'align',round(sc,3))
    lease(90);T0[0]=time.time()
    move_to(above,P_GRASP,roll,'pregrasp');grip(GRIP_OPEN,'open');jaw_view(cam,'pregrasp')
def grasp2(cam):
    mark('grasp2: descend in measured steps (jaw image each step), close to stall, ease to cage')
    g=np.array(ST['grip'])
    for h in (0.03,0.01,-0.004):
        move_to(g+[0,0,h],P_GRASP,None,f'descend {h:+.3f}');jaw_view(cam,f'descend{h:+.3f}')
    p,_,_=tcp_pose();log('tcp at grasp',p.round(3),'h above floor',round(float(height(p)[0]),3));ST['tcp_grasp']=p
    while True:
        cur=raw()['6'];joints({'6':max(GRIP_MIN,cur-120)},.6,'close');new=raw()['6']
        if new>=cur-25 or new<=GRIP_MIN+10:break
    ST['grip_closed']=raw()['6'];log('jaw stopped at',ST['grip_closed'],'(empty ~%d)'%GRIP_MIN);jaw_view(cam,'grasped')
    if ST['grip_closed']<=GRIP_MIN+30:raise RuntimeError('jaw closed on nothing: lever not between the jaws')
    joints({'6':ST['grip_closed']+CAGE},.5,'cage')
JAW_V=375               # image row of the fixed-jaw tip (jaws are rigid w.r.t. the camera)
LAT=0.012                # gripper offset toward the fixed jaw side (camera -x): single-sided jaw closes onto the lever
def lever_px(cam,tag):
    img,D,i,r=cam.read(tag);m=orange_mask(img)
    if m is None:return None
    vs,us=np.nonzero(m);return {'n':len(vs),'vmax':int(np.percentile(vs,99)),'u_at_vmax':float(np.median(us[vs>=np.percentile(vs,95)])),'u':float(us.mean())}
def grasp3(cam):
    mark('grasp3: lateral pre-offset, then descend along the tool axis watching the lever enter the jaws')
    g=np.array(ST['grip']);r=raw();c,Rc=cam_pose(r);lat=Rc@np.array([-LAT,0,0]);lat[2]=0
    move_to(g+[0,0,0.03]+lat,P_GRASP,None,'over grip (lateral offset)')
    _,R,_=tcp_pose();tool=R[:,2]   # approach direction
    for k,d in enumerate([0.0]+[0.008]*7):
        if d:
            p=tcp_pose()[0];move_to(p+tool*d,P_GRASP,None,f'probe {k}')
        lp=lever_px(cam,f'probe-{k}');log('probe',k,'lever px',lp)
        if lp and lp['vmax']>=JAW_V+15:break
    else:raise RuntimeError('lever never reached the jaws')
    p=tcp_pose()[0];move_to(p+tool*0.008,P_GRASP,None,'last 8 mm');lever_px(cam,'at-grasp')
    p,_,_=tcp_pose();log('tcp(model) at grasp',p.round(3),'h above floor',round(float(height(p)[0]),3));ST['tcp_grasp']=p
    while True:
        cur=raw()['6'];joints({'6':max(GRIP_MIN,cur-120)},.6,'close');new=raw()['6']
        if new>=cur-25 or new<=GRIP_MIN+10:break
    ST['grip_closed']=raw()['6'];log('jaw stopped at',ST['grip_closed'],'(empty ~%d)'%GRIP_MIN);lever_px(cam,'grasped')
    if ST['grip_closed']<=GRIP_MIN+30:raise RuntimeError('jaw closed on nothing: lever not between the jaws')
    joints({'6':ST['grip_closed']+CAGE},.5,'cage')
# real grasp centre in the URDF tcp (gripper_frame_link) frame: the visible jaw tips sit ~2.7 cm behind the modelled TCP
# along the tool axis (jaw-tip pixels back-projected onto the jaw plane with the calibrated extrinsics); +1 cm inside.
G=np.array([0.0,0.003,-0.036])
def tcp_for_center(c,pitch,roll=None):
    r=dict(raw(),**({'5':roll} if roll else {}));x=np.asarray(c,float)
    for _ in range(3):
        rr=dict(r,**ARM.ik(x.tolist(),r,pitch));_,R=ARM.fk(rr);x=np.asarray(c)-R@G
    return x
def center_now():
    p,R,_=tcp_pose();return p+R@G
def move_center(c,pitch,roll=None,label='pose'):return move_to(tcp_for_center(c,pitch,roll),pitch,roll,label)
TIP_UV=(540,470)         # where the lever tip must appear: right of the fixed jaw, ~1.5 cm of lever inside the jaws
def servo(cam,Z=0.08,gain=0.8,tol=18,n=6):
    """image-based: move the gripper horizontally until the lever tip pixel sits at TIP_UV (jaws are fixed in the image)"""
    for k in range(n):
        img,D,i,r=cam.read(f'servo-{k}');m=orange_mask(img)
        if m is None:raise RuntimeError('lever not visible during servo')
        vs,us=np.nonzero(m);v=float(np.percentile(vs,99.5));u=float(np.median(us[vs>=v-25]))
        du,dv=TIP_UV[0]-u,TIP_UV[1]-v;log(f'servo {k}: tip px ({u:.0f},{v:.0f}) err ({du:+.0f},{dv:+.0f})')
        if abs(du)<tol and abs(dv)<tol:return
        c,Rc=cam_pose(r);t=Rc@np.array([-du*Z/i['fx'],-dv*Z/i['fy'],0])*gain;t[2]=0
        if np.linalg.norm(t)>0.01:t*=0.01/np.linalg.norm(t)
        p=tcp_pose()[0];move_to(p+t,P_GRASP,None,f'servo step {np.round(t,3).tolist()}')
    log('servo: not converged, continuing with best effort')
U_JAW=560                # lever centre-line must cross image row V_JAW here: just right of the fixed jaw's inner face
V_JAW=400
def lever_line_px(img):
    m=orange_mask(img)
    if m is None:return None
    vs,us=np.nonzero(m);k=(vs>60)&(vs<360)
    if k.sum()<200:return None
    a,b=np.polyfit(vs[k],us[k],1);return a*V_JAW+b
def servo2(cam,p_nom,Z=0.075,tol=15):
    """back off 1 cm, servo sideways until the lever centre-line passes between the jaws, then advance along the lever"""
    ax=-np.array(ST.get('u_dir',[-1.,0,0]));ax[2]=0;ax/=np.linalg.norm(ax)   # toward the stem
    p_nom=np.array(p_nom)-0.01*ax;move_to(p_nom,P_GRASP,None,'back off 1 cm')
    for k in range(5):
        img,D,i,r=cam.read(f'servo-{k}');u=lever_line_px(img)
        if u is None:raise RuntimeError('lever line not visible')
        du=U_JAW-u;log(f'servo {k}: lever crosses row {V_JAW} at u={u:.0f} (err {du:+.0f})')
        if abs(du)<tol:break
        c,Rc=cam_pose(r);t=Rc@np.array([-du*Z/i['fx'],0,0]);t[2]=0
        if np.linalg.norm(t)>0.012:t*=0.012/np.linalg.norm(t)
        p_nom=p_nom+t;move_to(p_nom,P_GRASP,None,f'sideways {np.round(t,3).tolist()}')
    else:raise RuntimeError('lateral servo did not converge')
    for k in range(3):
        p_nom=p_nom+0.01*ax;move_to(p_nom,P_GRASP,None,f'advance {k+1} cm');cam.read(f'advance-{k}')
    ST['p_grasp_nom']=p_nom.tolist()
PV=1.45                  # vertical tool: jaws close along the stem axis (arm y) wherever the arm is
R_GRIP5=0.035            # grip mid-handle: tolerant to FK x error when reaching low
def pregrasp5(cam):
    mark('pregrasp5: vertical tool over the mid-handle, jaws open, closing along arm y (stem axis)')
    P=np.array(ST['pivot']);g=P-[R_GRIP5,0,0];g[1]=ST['lever_y'];ST['grip']=g.tolist()
    roll,sc=pinch_roll(dict(raw(),**ARM.ik((g+[0,0,0.08]).tolist(),raw(),PV)),np.array([0,1.,0]));log('roll',roll,'align',round(sc,3))
    lease(90);T0[0]=time.time()
    move_center(g+[0,0,0.05],PV,roll,'pregrasp');grip(GRIP_OPEN,'open');cam.read('pregrasp5')
def close_check(tag):
    while True:
        cur=raw()['6'];joints({'6':max(GRIP_MIN,cur-120)},.6,'close');new=raw()['6']
        if new>=cur-25 or new<=GRIP_MIN+10:break
    log(tag,'jaw stopped at',raw()['6']);return raw()['6']>GRIP_MIN+30
def grasp5(cam):
    mark('grasp5: lower the grasp centre to the lever, close; if empty open, 8 mm lower, retry (touch-based height)')
    g=np.array(ST['grip'])
    move_center(g+[0,0,0.02],PV,None,'centre +0.020')
    for k,h in enumerate((0.0,-0.008,-0.016,-0.024,-0.032)):
        move_center(g+[0,0,h],PV,None,f'centre {h:+.3f}');cam.read(f'g5-{k}')
        p=tcp_pose()[0];log('tcp(model) h above floor',round(float(height(p)[0]),3))
        if close_check(f'try {k}'):
            ST['grip_closed']=raw()['6'];ST['center_grasp']=center_now();ST['grasp_dz']=h;cam.read('grasped')
            joints({'6':ST['grip_closed']+CAGE},.5,'cage');return
        grip(GRIP_OPEN,'reopen')
    raise RuntimeError('jaw never closed on the lever down to the floor keep-out')
def finger_cam():
    """grasp centre in the (metric) camera frame: rigid camera->tcp->fingers chain, no FK involved"""
    Rx,tx=load_calib()[:2];return Rx.T@(G-tx)
STANDOFF=0.06
def pregrasp6(cam):
    mark('pregrasp6: vertical tool, jaws across the lever, standing off along the camera ray through the finger centre')
    u=np.array(ST['u_dir']);P=np.array(ST['pivot']);g=P+u*R_GRIP5;ST['grip']=g.tolist()
    pinch=np.array([u[1],-u[0],0.]);ST['pinch']=pinch.tolist()
    roll,sc=pinch_roll(dict(raw(),**ARM.ik((g+[0,0,0.08]).tolist(),raw(),PV)),pinch);log('roll',roll,'align',round(sc,3))
    lease(90);T0[0]=time.time()
    # model pose with the finger centre on the grip point, then back along the camera ray
    tg=tcp_for_center(g,PV,roll);rr=dict(raw(),**{'5':roll});rr.update(ARM.ik(tg.tolist(),rr,PV))
    _,R=ARM.fk(rr);Rc=R@load_calib()[0]
    meas=tg-Rc@np.array([0,0,STANDOFF]);ST['tcp_meas_nom']=meas.tolist()   # back along the optical axis: lever stays in view, depth valid
    move_to(meas+[0,0,0.03],PV,roll,'above standoff');grip(GRIP_OPEN,'open');move_to(meas,PV,None,'standoff')
def grasp6(cam):
    mark('grasp6: measure the lever in the camera frame at standoff, one relative move puts it at the finger centre, close')
    nom=np.array(ST['tcp_meas_nom']);u=np.array(ST['u_dir']);F=finger_cam()
    for k in range(3):
        img,D,i,r=cam.read(f'g6-meas-{k}');m=orange_mask(img);assert m is not None,'lever not visible at standoff'
        vs,us=np.nonzero(m);z=D[vs,us].astype(float)/1000;ok=(z>0.1)&(z<0.5);s=load_calib()[2]
        Pc=np.c_[(us[ok]-i['cx'])*z[ok]/i['fx'],(vs[ok]-i['cy'])*z[ok]/i['fy'],z[ok]]*s
        if len(Pc)<100:raise RuntimeError(f'too little lever depth at standoff ({len(Pc)})')
        c,Rc=cam_pose(r);Pb=c+Pc@Rc.T;g=np.array(ST['grip'])
        # lever points near the planned grip station along the lever axis -> local centroid (top+side visible)
        a=(Pb-g)@u;near=np.abs(a)<0.012
        if near.sum()<30:near=np.argsort(np.abs(a))[:200]
        Lb=Pb[near].mean(0);Lb[2]-=0.004   # visible surface is the top: plate mid-height a bit lower
        Lc=Rc.T@(Lb-c);e=Lc-F;delta=Rc@e
        log(f'meas {k}: lever at grip (cam) {Lc.round(3)} finger {F.round(3)} -> move {delta.round(3)} |{np.linalg.norm(delta):.3f}|')
        ST.setdefault('g6_moves',[]).append(delta.tolist())
        if np.linalg.norm(delta)>0.12:raise RuntimeError('implausible correction')
        so=Rc@np.array([0,0,STANDOFF])
        if k<2 and np.linalg.norm(delta-so)>0.008:
            nom=nom+delta-so   # re-centre: lever exactly STANDOFF in front of the finger centre along the optical axis
            move_to(nom,PV,None,f'refine standoff {k}');continue
        nom=nom+delta;move_to(nom,PV,None,'to lever');break
    n,ctr=jaw_view(cam,'g6-at')
    if not close_check('g6'):raise RuntimeError('jaw closed on nothing')
    ST['grip_closed']=raw()['6'];ST['center_grasp']=center_now();cam.read('grasped')
    joints({'6':ST['grip_closed']+CAGE},.5,'cage')
def lever_img(img,vlo=40,vhi=470):
    """lever centre-line in the image: (u at V_JAW, angle deg from vertical, lowest visible row, apparent width px)"""
    m=orange_mask(img)
    if m is None:return None
    vs,us=np.nonzero(m);k=(vs>vlo)&(vs<vhi)
    if k.sum()<200:return None
    a,b=np.polyfit(vs[k],us[k],1);w=k.sum()/max(1,vs[k].max()-vs[k].min())
    return dict(u=a*V_JAW+b,ang=math.degrees(math.atan(a)),vmax=int(np.percentile(vs,99)),w=round(float(w),1))
def grasp7(cam,Z=0.08):
    mark('grasp7: camera-relative servo: roll until the lever is vertical in the image, lateral, then advance into the jaws')
    g=np.array(ST['grip']);u=np.array(ST['u_dir'])
    pinch=np.array([u[1],-u[0],0.]);roll,_=pinch_roll(dict(raw(),**ARM.ik((g+[0,0,0.08]).tolist(),raw(),P_GRASP)),pinch)
    lease(90);T0[0]=time.time()
    move_center(g+[0,0,0.05],P_GRASP,roll,'above');grip(GRIP_OPEN,'open')
    move_center(g+[0,0,0.012],P_GRASP,None,'near')
    nom=tcp_pose()[0]
    gain=None;prev=None
    for k in range(5):   # roll servo (image angle of the lever -> 0)
        img,D,i,r=cam.read(f'g7-roll-{k}');L=lever_img(img)
        if L is None:raise RuntimeError('lever not visible for roll servo')
        log(f'roll servo {k}: lever angle {L["ang"]:+.1f} deg u@{V_JAW}={L["u"]:.0f} w={L["w"]}')
        if abs(L['ang'])<4:break
        if prev is not None and r['5']!=prev[1]:
            gn=(L['ang']-prev[0])/(r['5']-prev[1])
            if abs(gn)>0.01:gain=gn
        step=-L['ang']/gain if gain else (60 if L['ang']>0 else -60)
        step=int(max(-150,min(150,step)));prev=(L['ang'],r['5'])
        joints({'5':r['5']+step},label=f'roll {step:+d}')
    for k in range(14):  # lateral + advance
        img,D,i,r=cam.read(f'g7-{k:02d}');L=lever_img(img)
        if L is None:raise RuntimeError('lever lost')
        c,Rc=cam_pose(r);du=U_JAW-L['u'];log(f'servo {k}: u@{V_JAW}={L["u"]:.0f} (err {du:+.0f}) ang {L["ang"]:+.1f} lowest row {L["vmax"]} w {L["w"]}')
        if L['vmax']>=455 and abs(du)<25:break
        t=Rc[:,0]*(-du*Z/i['fx'])*0.8 if abs(du)>12 else np.zeros(3)
        if abs(du)<40:t=t-Rc[:,1]*0.005      # advance: lever moves down in the image at constant range
        if np.linalg.norm(t)>0.012:t*=0.012/np.linalg.norm(t)
        nom=nom+t;move_to(nom,P_GRASP,None,f'servo step {np.round(t,3).tolist()}')
    else:raise RuntimeError('servo did not converge')
    ST['servo_end']=L
    if not close_check('g7'):raise RuntimeError('jaw closed on nothing')
    ST['grip_closed']=raw()['6'];ST['center_grasp']=center_now();cam.read('grasped')
    joints({'6':ST['grip_closed']+CAGE},.5,'cage')
def grasp8(cam,pitch=None):
    mark('grasp8: finger centre to the grip point (refitted model) in measured steps, close to stall, cage')
    pitch=pitch or P_GRASP;g=np.array(ST['grip']);u=np.array(ST['u_dir']);pinch=np.array([u[1],-u[0],0.])
    roll,sc=pinch_roll(dict(raw(),**ARM.ik((g+[0,0,0.08]).tolist(),raw(),pitch)),pinch);log('roll',roll,'align',round(sc,3))
    lease(90);T0[0]=time.time()
    move_center(g+[0,0,0.05],pitch,roll,'above');grip(GRIP_OPEN,'open')
    for h in (0.025,0.01,0.0):
        move_center(g+[0,0,h],pitch,None,f'centre {h:+.3f}');cam.read(f'g8{h:+.3f}')
    c=center_now();ST['center_grasp']=c;log('grasp centre',c.round(3),'target',g.round(3))
    if not close_check('g8'):raise RuntimeError('jaw closed on nothing')
    ST['grip_closed']=raw()['6'];cam.read('grasped')
    joints({'6':ST['grip_closed']+CAGE},.5,'cage')
def grasp4(cam):
    mark('grasp4: grasp centre (jaw tips + 1 cm) to the lever grip point in measured steps; close to stall; cage')
    g=np.array(ST['grip'])
    for h in (0.03,0.012,0.0):
        move_center(g+[0,0,h],P_GRASP,None,f'centre {h:+.3f}');lever_px(cam,f'g4-{h:+.3f}')
    servo2(cam,tcp_for_center(g,P_GRASP))
    c=center_now();log('grasp centre',c.round(3),'target',g.round(3),'tcp h above floor',round(float(height(tcp_pose()[0])[0]),3));ST['center_grasp']=c
    while True:
        cur=raw()['6'];joints({'6':max(GRIP_MIN,cur-120)},.6,'close');new=raw()['6']
        if new>=cur-25 or new<=GRIP_MIN+10:break
    ST['grip_closed']=raw()['6'];log('jaw stopped at',ST['grip_closed'],'(empty ~%d)'%GRIP_MIN);lever_px(cam,'grasped')
    if ST['grip_closed']<=GRIP_MIN+30:raise RuntimeError('jaw closed on nothing: lever not between the jaws')
    joints({'6':ST['grip_closed']+CAGE},.5,'cage')
def turn3(cam,deg=90,p_end=1.45,p0=None):
    mark('turn3: grasp centre follows a 90 deg arc about the stem in the arm x-z plane (lever tip up)')
    P=np.array(ST['pivot']);c0=center_now();R=float(np.hypot(c0[0]-P[0],c0[2]-P[2]));a0=math.atan2(c0[2]-P[2],P[0]-c0[0])
    log('arc radius',round(R,3),'start angle',round(math.degrees(a0),1));ST['arc_R']=R
    for th in np.radians(np.arange(10,deg+1,10)):
        a=a0+th;x=P+[-R*math.cos(a),c0[1]-P[1],R*math.sin(a)]
        p0_=P_GRASP if p0 is None else p0
        move_center(x,p0_+(p_end-p0_)*th/math.radians(deg),None,f'turn {math.degrees(th):.0f}deg')
        if time.time()-T0[0]>80:raise RuntimeError('lease nearly spent')
    lever_px(cam,'turned');ST['turned']=True
def turn2(cam,deg=90,p_end=1.45):
    mark('turn2: grip point follows a 90 deg arc about the stem in the arm x-z plane (lever tip up)')
    P=np.array(ST['pivot']);p0=tcp_pose()[0];R=float(np.hypot(p0[0]-P[0],p0[2]-P[2]));a0=math.atan2(p0[2]-P[2],P[0]-p0[0])
    log('arc radius',round(R,3),'start angle',round(math.degrees(a0),1))
    for th in np.radians(np.arange(10,deg+1,10)):
        a=a0+th;x=P+[-R*math.cos(a),p0[1]-P[1],R*math.sin(a)]
        move_to(x,P_GRASP+(p_end-P_GRASP)*th/math.radians(deg),None,f'turn {math.degrees(th):.0f}deg')
        if time.time()-T0[0]>80:raise RuntimeError('lease nearly spent')
    jaw_view(cam,'turned');ST['turned']=True
def verify2(cam):
    mark('verify: lever angle from the viewing pose');joints_path(VIEW2,'view2')
    L,_=look(cam,'view-after',hmin=0.03,hmax=0.25,nmin=150)
    if L:
        log('lever after',{k:v for k,v in L.items() if k!='P'});ST['angle_after']=L['angle_deg'];ST['lever_after']=L['ctr']
        ST['lever_after_top']=float(np.percentile(L['P'][:,2],95))
    else:log('lever not seen after turn')
    joints_path(REST,'rest')
def turn5(cam):turn3(cam,90,PV,PV)
def grasp8v(cam):grasp8(cam,PV)
def all(cam):
    # latest pipeline (2026-10-29) - NOT yet verified end to end: the grasp never closed on the lever (see skills/valve/attempts-001)
    for f in (approach,align,perceive2,pregrasp5,grasp5,turn5,release,verify2):f(cam)
if __name__=='__main__':
    cam=Cam()
    try:
        for ph in sys.argv[1].split(','):mark('phase '+ph);globals()[ph](cam)
    except BaseException as e:
        log('ABORT',repr(e)[:300]);mark('abort: '+repr(e)[:200])
        try:
            if raw()['6']<GRIP_OPEN-100:grip(GRIP_OPEN,'abort: open')
            if ARM.reach(ARM.q(raw()))>kin.R_EXT:p=tcp_pose()[0];move_to(p+[0,0,0.05],None,None,'abort: lift')
        except BaseException as e2:log('abort recovery failed',repr(e2)[:200])
        raise
    finally:
        save();cam.close()
