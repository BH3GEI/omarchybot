"""Digital twin of Dora bot B (+ A as a static platform) in MuJoCo.

Geometry follows the repo's measured model (kin.py / calib/B.json):
  * arm = official SO-101 URDF (aisle/assets/so101), base_link on the deck surface, floor H=0.2308 m below it
  * deck front face at x=DECK_X['B'] (arm frame); chassis is a box under the deck
  * wrist camera = Orbbec Gemini 335 colour stream: 848x480, fx/fy/cx/cy from evidence/*, mounted on the TCP
    (gripper_frame_link) with the fitted extrinsic X = T_tcp<-cam (valve_calib.json)
World frame: floor z=0, B's arm base at (0,0,H) facing +x when the base has not moved. So 'arm frame' points
(what kin.py / valve_*.py use) are world - (0,0,H) while B's base is at its home pose.

Collision bits: arm (2,0) chassis (8,0) floor (1,3) static obstacles + props (1,11): no robot self-collision,
the chassis never touches the floor (it is moved kinematically by x/y/yaw velocity actuators), the arm hits floor,
props and obstacles."""
import json,math,re
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

HERE=Path(__file__).resolve().parent
H=0.2308
DECK_X=0.12
CALIB=json.load(open(HERE.parent/'core'/'valve_calib.json'))
X_R=Rotation.from_rotvec(CALIB['rotvec']).as_matrix()
X_t=CALIB['t']
DEPTH_SCALE=CALIB['depth_scale']   # true metres = Orbbec depth * DEPTH_SCALE; the twin reports true/DEPTH_SCALE
INTR=dict(w=848,h=480,fx=461.44140625,fy=461.46185302734375,cx=427.87847900390625,cy=241.0487823486328)
JOINTS=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper']
# twin-clip (几何穿透 audit, clip_results/): collisions the twin used to leave out. DORA_TWIN_COLL=off restores the old model
#   cam      the wrist camera's case (cam_box) gets a collision box (it went 4 cm into the button / 3 cm into the cup)
#   chassis  the arm collides with the chassis box (a finger went 2 cm into it in stack_blocks)
#   cup      cup_push's cup: plain free body (the free joint inherited the arm joints' frictionloss 0.03 N m and armature,
#            so a cup tilted 31 deg on its rim stayed there); the 5 N s/m anti-blow-up drag stays, on x/y only
# Default = chassis,cam,cup since push was reworked (experiments/push-fix): door/cup/button held-out 33 -> 61/120 with these
# collisions on, valve_turn memory/retry 136 -> 135/160, other tasks unchanged except
# handle_grasp 6 -> 3/20 (run-to-run spread: the case touched
# nothing in 20 reruns, a chassis rerun gave 5/20 on other seeds). DORA_TWIN_COLL=chassis restores the old default.
COLL=set(filter(None,__import__('os').environ.get('DORA_TWIN_COLL','chassis,cam,cup').split(',')))-{'off'}
# twin-mj4b: DORA_MJ_SPEC=1 turns on MuJoCo 4's speculative contacts (<option><flag speculative="enable"/>, off by default in
# 4.0.x; no parameters of its own: a geom counts as fast when one step's travel exceeds its smallest AABB half-extent).
# Unset/0 = the XML is byte-identical to before; MuJoCo 3.x does not know the flag, so =1 there fails at load.
SPEC=__import__('os').environ.get('DORA_MJ_SPEC','0') not in ('','0','off')

def q2s(R):
    x,y,z,w=Rotation.from_matrix(R).as_quat();return f'{w:.6f} {x:.6f} {y:.6f} {z:.6f}'

def arm_xml():
    """SO-101 body tree from so101_raw.xml (URDF import): visual geoms group 1, collision geoms group 3 with arm bits."""
    s=(HERE/'so101_raw.xml').read_text()
    assets=re.search(r'<asset>(.*?)</asset>',s,re.S).group(1)
    body=re.search(r'<worldbody>\s*(<body name="base_link">.*</body>)\s*</worldbody>',s,re.S).group(1)
    def fix(m):
        g=m.group(0)
        if 'contype="0"' in g:return g   # visual copy
        return g.replace('<geom ','<geom class="armcol" ')
    body=re.sub(r'<geom [^>]*/>',fix,body)
    # jaw collision: the URDF's convex hulls fill the gap between the fingers (nothing could get between the jaws);
    # replace them with boxes fitted to the visual meshes (gripper_frame_link/tcp frame: closing axis x, fingers
    # z -0.058..+0.006). The fixed finger's inner face sits at tcp x=-0.010 so the jaws meet at raw ~2060 like the
    # real gripper (the URDF meshes leave a ~1 cm gap at full close).
    fixed=('<geom name="finger_fixed" class="armcol" type="box" size="0.010 0.008 0.032" pos="-0.0079 -0.00022 -0.07213" quat="0 0 1 0"/>'
           '<geom name="palm" class="armcol" type="box" size="0.027 0.024 0.021" pos="0.0031 -0.00022 -0.01913" quat="0 0 1 0"/>')
    jaw=('<geom name="finger_moving" class="armcol" type="box" size="0.0065 0.008 0.0305" pos="-0.0046 -0.05023 0.01902" quat="0 0 -0.70711 0.70711"/>'
         '<geom name="jaw_base" class="armcol" type="box" size="0.010 0.024 0.0175" pos="-0.0001 -0.00223 0.01902" quat="0 0 -0.70711 0.70711"/>')
    # With the fitted camera extrinsic the URDF jaws (meshes or finger boxes) fill a quarter of the wrist image, while
    # the real wrist view shows only two small jaw tips at the bottom: the real jaw/camera mount differs from the URDF.
    # Jaw meshes go to group 2 = hidden from the wrist camera (server.Twin.images), shown in the orbit view.
    body=re.sub(r'(<geom [^>]*contype="0" conaffinity="0" group=")1(" [^>]*mesh="(?:wrist_roll_follower|moving_jaw)_so101_v1"/>)',r'\g<1>2\2',body)
    body,n1=re.subn(r'<geom class="armcol" [^>]*mesh="wrist_roll_follower_so101_v1"/>',fixed,body)
    body,n2=re.subn(r'<geom class="armcol" [^>]*mesh="moving_jaw_so101_v1"/>',jaw,body)
    assert n1==n2==1,(n1,n2)
    body=body.replace('actuatorfrcrange="-10 10"','')
    # TCP site + wrist camera on gripper_frame_link (URDF tool frame; jaw closing axis = tcp y)
    cam_R=X_R@np.diag([1,-1,-1])   # OpenCV optical frame -> MuJoCo camera frame (looks along -z, y up)
    tcp=('<site name="tcp" size="0.004" rgba="1 0 0 1" group="4"/>'
         f'<camera name="wrist" pos="{X_t[0]} {X_t[1]} {X_t[2]}" quat="{q2s(cam_R)}" resolution="{INTR["w"]} {INTR["h"]}" '
         f'focalpixel="{INTR["fx"]:.3f} {INTR["fy"]:.3f}" principalpixel="{INTR["cx"]-INTR["w"]/2:.3f} {INTR["cy"]-INTR["h"]/2:.3f}" sensorsize="0.00384 0.00217"/>'
         '<geom name="cam_box" type="box" size="0.045 0.012 0.012" pos="'+' '.join(f'{v:.4f}' for v in np.array(X_t)+X_R@[0,0,-0.012])+f'" quat="{q2s(X_R)}" rgba="0.15 0.15 0.15 1" contype="0" conaffinity="0" group="1"/>')
    if 'cam' in COLL:   # same box, collision only (armcol: group 3, never drawn by the cameras; the body's inertial is explicit)
        tcp+=('<geom name="cam_col" class="armcol" type="box" size="0.045 0.012 0.012" pos="'+' '.join(f'{v:.4f}' for v in np.array(X_t)+X_R@[0,0,-0.012])+f'" quat="{q2s(X_R)}"/>')
    body=body.replace('<body name="gripper_frame_link" pos="-0.0079 -0.000218121 -0.0981274" quat="1.32679e-06 0 1 0">',
                      '<body name="gripper_frame_link" pos="-0.0079 -0.000218121 -0.0981274" quat="1.32679e-06 0 1 0">'+tcp)
    return assets,body

# B's real jaws (known gap: the URDF jaws with the fitted camera mount fill a quarter of the wrist image and close
# along tcp x; the real wrist view shows two small white jaw tips at the bottom that close along tcp y).
# Tips measured on 84 real wrist frames (jaw_tips.py -> jaw_tips_B.json, gripper raw 2080-2100): left = fixed finger
# (stays when the gripper opens, valve-skill-dev/pregrasp.jpg), right = moving finger (leaves the image when open).
# Depth of the tips along their pixel rays: JAW_TIP_Z = 0.072 m. There both tips sit 2.7 cm behind the URDF TCP along
# the tool axis, which is what was measured on the real B (valve_run.G), and their 121 px spacing equals the URDF
# finger spacing (1.88 cm). The fingers run back along the tool axis (tcp +z) from the tips, so they enter the image
# from the bottom edge as on the robot. JAW_FT thick along the closing axis; width and length (not visible to the
# camera) are the URDF finger pads' (1.6 x 6 cm: with A's 0.9 x 3.5 cm pads the lever slipped out on every turn); the moving finger slides with the gripper
# joint (same angle; a linear slide swept the whole 6 cm finger 10 cm sideways when open and hit the valve body) and
# touches the fixed one at JAW_TOUCH raw.
JAWS='B'                          # None: keep the URDF jaw boxes (newbot_twin.py builds A's own fingers)
JAW_TIP_Z,JAW_FT,JAW_FW,JAW_L,JAW_TOUCH,JAW_REF=0.072,0.012,0.016,0.06,2045,2094
JAW_R=0.08                        # moving-jaw radius (pivot to tip), as the URDF moving jaw
JAW_SLOPE=JAW_R*1.919863/(3175-2022)   # tip travel per gripper tick near closed
def real_jaws(tips,R,t,intr,tip_z=None):
    """-> (finger xml for gripper_frame_link, equality xml, closing axis in the tcp frame). tips = {'left':(u,v),
    'right':(u,v)} at gripper raw JAW_REF, R/t = camera mount T_tcp<-cam (OpenCV optical frame)."""
    tip_z=tip_z or JAW_TIP_Z
    P=lambda u,v:np.asarray(t)+R@(np.array([(u-intr['cx'])/intr['fx'],(v-intr['cy'])/intr['fy'],1.0])*tip_z)
    tl,tr=P(*tips['left']),P(*tips['right']);a=np.array([0,0,1.0])          # tool axis: fingers point along tcp +z
    c=tr-tl;c-=a*(a@c);c/=np.linalg.norm(c);Rf=np.c_[c,np.cross(a,c),a]       # box axes: x closing, y width, z along
    geom=f'type="box" size="{JAW_FT/2:.4f} {JAW_FW/2:.4f} {JAW_L/2:.4f}"';vis='rgba="0.93 0.93 0.9 1" contype="0" conaffinity="0" group="1"'
    out=''
    # the tip pixel is the topmost point of the finger: put the tip on the far face's upper edge (the width direction
    # whose other edge projects lower in the image)
    w=Rf[:,1];v=lambda p:(R.T@(p-np.asarray(t)))[1]/(R.T@(p-np.asarray(t)))[2]
    w=w if v(tl+w*JAW_FW)>v(tl-w*JAW_FW) else -w
    for name,tip in (('rf_fixed',tl),('rf_moving',tr)):
        ctr=tip-a*JAW_L/2+w*JAW_FW/2;g=f'<geom name="{name}" class="armcol" {geom}/><geom name="{name}_vis" {geom} {vis}/>'
        body=f'<body name="{name}_b" pos="{ctr[0]:.5f} {ctr[1]:.5f} {ctr[2]:.5f}" quat="{q2s(Rf)}">'
        if name=='rf_moving':   # rotary like the real (and URDF) moving jaw: pivot JAW_R behind the tip, axis = finger width
            g=f'<inertial pos="0 0 0" mass="0.01" diaginertia="1e-6 1e-6 1e-6"/><joint name="rf_jaw" type="hinge" axis="0 1 0" pos="0 {-JAW_FW/2:.4f} {JAW_L/2-JAW_R:.4f}" range="-0.3 2.0" damping="0.02" armature="0.0005"/>'+g
        out+=body+g+'</body>'
    lo,hi=CAL_G;qr=lambda r:-0.174533+(r-lo)/(hi-lo)*1.919863
    eq=f'<equality><joint joint1="rf_jaw" joint2="gripper" polycoef="{-qr(JAW_REF):.6f} 1 0 0 0" solref="0.005 1"/></equality>'   # jaw angle = gripper angle, 0 at JAW_REF
    return out,eq,c
CAL_G=(2022,3175)                 # B's gripper EEPROM range (kin.CAL['B'][6])
B_TIPS=json.load(open(HERE/'jaw_tips_B.json'))['B_closed'] if (HERE/'jaw_tips_B.json').exists() else None

# Elbow sag (known gap: the real elbow droops 5-8 deg once it leaves its hard stop; the encoder does not see it).
# The real arm has compliance between the servo's encoder and the link (backlash, printed parts): the servo closes its
# loop on the encoder, so the link sits SAG = tau/SAG_K off the encoder angle, tau = the torque the servo carries. On the
# hard stop the stop carries the load and tau ~ 0. The twin's servo emulation adds the sag to the actuator target and
# subtracts it from the reported position (server.Twin, newbot_twin.Twin). SAG_K from B's plane-calibration frames
# (fit_sag.py: elbow on the stop vs holding itself, same views).
# The elbow's upper limit is the real hard stop (raw encoder reading with the link on the stop, set per twin from its
# own raw->angle map): A 3077 (2026-11-06 c_sa frames), old B 3076 (evidence/calib-f1 rest frames).
JOINT_ERR_SIGMA=0.04   # rad: the twin's --error random draws joints 2-4 ~ N(model, this); the world model's particles share it
SAG_K,SAG_MAX,SAG_TAU=None,0.2,0.05
ELBOW_STOP={'A':3077,'B':3076}
_SAG=json.load(open(HERE/'sag.json')) if (HERE/'sag.json').exists() else {}
SAG_K=_SAG.get('k_elbow')
class Sag:
    """encoder-to-link compliance of one servo joint: update() once per physics step -> offset (rad), link - encoder"""
    def __init__(s,m,joint='elbow_flex',k=None):
        s.k=SAG_K if k is None else k;s.j=m.joint(joint).id;s.adr=m.jnt_qposadr[s.j];s.a=m.actuator(joint).id;s.v=0.0
    def update(s,m,d,on=True):
        if not s.k or not on:t=0.0
        else:t=float(np.clip(-d.actuator_force[s.a]/s.k,-SAG_MAX,SAG_MAX))
        s.v+=(t-s.v)*min(1.0,m.opt.timestep/SAG_TAU);return s.v

def simready_body(name,pos,yaw=0.0,mass=None,free=True,rgba=None,prefix=None):
    """asset.json (usd2mjcf.py) -> (asset xml, body xml). Multi-body assets keep their USD joints."""
    d=HERE/'assets'/'simready'/name;meta=json.load(open(d/'asset.json'));p=prefix or name
    assets=[];bodies={}
    for b in meta['bodies']:
        geoms=[]
        for k,part in enumerate(b['parts']):
            mn=f"{p}_{b['name']}_{k}";assets.append(f'<mesh name="{mn}" file="{d}/{part["mesh"]}"/>')
            mat=''
            if part.get('texture'):
                assets.append(f'<texture name="{mn}_t" type="2d" file="{d}/{part["texture"]}"/><material name="{mn}_m" texture="{mn}_t"/>');mat=f'material="{mn}_m"'
            elif part.get('rgb'):mat=f'rgba="{part["rgb"][0]:.3f} {part["rgb"][1]:.3f} {part["rgb"][2]:.3f} 1"'
            if rgba:mat=f'rgba="{rgba}"'
            geoms.append(f'<geom type="mesh" mesh="{mn}" {mat} class="prop"/>')
        bodies[b['name']]=dict(b,geoms=geoms)
    joints=meta['joints'];child_of={j['child']:j for j in joints}
    roots=[n for n in bodies if n not in child_of]
    def emit(n,parentT):
        b=bodies[n];T=np.eye(4);T[:3,:3]=np.array(b['R']);T[:3,3]=b['pos'];L=np.linalg.inv(parentT)@T
        m=b['mass'] or 0.05
        inert=f'<inertial pos="{b["com"][0]:.5f} {b["com"][1]:.5f} {b["com"][2]:.5f}" mass="{m:.4f}" diaginertia="{m*1e-3:.2e} {m*1e-3:.2e} {m*1e-3:.2e}"/>' if b['mass'] else ''
        j=child_of.get(n);jx=''
        if j:jx=f'<joint name="{p}_{j["name"]}" type="{j["type"]}" pos="{j["pos"][0]:.5f} {j["pos"][1]:.5f} {j["pos"][2]:.5f}" axis="{j["axis"][0]:.5f} {j["axis"][1]:.5f} {j["axis"][2]:.5f}" range="{j["range"][0]:.4f} {j["range"][1]:.4f}" limited="true" damping="0.05" frictionloss="0.02"/>'
        kids=''.join(emit(c['child'],T) for c in joints if c['parent']==n)
        return f'<body name="{p}_{n}" pos="{L[0,3]:.5f} {L[1,3]:.5f} {L[2,3]:.5f}" quat="{q2s(L[:3,:3])}">{inert}{jx}{"".join(b["geoms"])}{kids}</body>'
    inner=''.join(emit(r,np.eye(4)) for r in roots)
    if mass is not None and len(roots)==1 and not joints:
        inner=re.sub(r'mass="[0-9.e-]+" diaginertia="[^"]+"',f'mass="{mass}" diaginertia="{mass*2e-4:.2e} {mass*2e-4:.2e} {mass*2e-4:.2e}"',inner,1)
    q=Rotation.from_euler('z',yaw).as_quat()
    body=f'<body name="{p}" pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" quat="{q[3]:.5f} {q[0]:.5f} {q[1]:.5f} {q[2]:.5f}">{"<freejoint/>" if free else ""}{inner}</body>'
    return ''.join(assets),body

def duck(name,pos,rgba='0.55 0.25 0.75 1',s=1.0):
    """rubber duck from primitives (the real ones are ~6 cm, a purple and a yellow one)"""
    return (f'<body name="{name}" pos="{pos[0]} {pos[1]} {pos[2]+0.025*s}"><freejoint/>'
            f'<geom type="ellipsoid" size="{0.032*s} {0.025*s} {0.022*s}" rgba="{rgba}" class="prop" mass="0.02"/>'
            f'<geom type="sphere" size="{0.016*s}" pos="{0.02*s} 0 {0.028*s}" rgba="{rgba}" class="prop" mass="0.006"/>'
            f'<geom type="ellipsoid" size="{0.010*s} {0.007*s} {0.003*s}" pos="{0.038*s} 0 {0.026*s}" rgba="1 0.5 0.1 1" class="prop" mass="0.001"/></body>')

def rrect(name,cx,cy,hx,hy,z0,z1,r,rgba,cls='obst'):
    """rounded-rectangle prism (half sizes hx, hy, corner radius r) from z0 to z1: two boxes + four corner cylinders"""
    hz=(z1-z0)/2;zc=(z0+z1)/2;g=f'class="{cls}" rgba="{rgba}"'
    out=(f'<geom name="{name}_a" type="box" size="{hx-r:.4f} {hy:.4f} {hz:.4f}" pos="{cx:.4f} {cy:.4f} {zc:.4f}" {g}/>'
         f'<geom name="{name}_b" type="box" size="{hx:.4f} {hy-r:.4f} {hz:.4f}" pos="{cx:.4f} {cy:.4f} {zc:.4f}" {g}/>')
    for i,(sx,sy) in enumerate(((1,1),(1,-1),(-1,1),(-1,-1))):
        out+=f'<geom name="{name}_c{i}" type="cylinder" size="{r:.4f} {hz:.4f}" pos="{cx+sx*(hx-r):.4f} {cy+sy*(hy-r):.4f} {zc:.4f}" {g}/>'
    return out

# A's body (known gap: A was a box). The dora base seen from B's head camera (evidence/B-cobra-view.jpg), scaled by
# the footprint 0.37 x 0.65 m (nav FOOTPRINT_HALF_LENGTH/WIDTH, data/real/B/self_model_B.json): a white rounded main
# body 0.43 m wide with a black top plate at 0.32 m, two side pods (white, black cap at 0.26 m = A's measured arm-base
# height 0.263, bottom 0.14 m), a black skirt, the white head tower on the plate and the folded arm on the left pod.
# Placement: see valve_on_A.
A_L,A_W,A_WB,A_TOP,A_POD=0.37,0.65,0.43,0.32,(0.14,0.26)
def a_body(px=0.56,py=0.0,yaw=0.0,name='A'):
    W,K='0.93 0.93 0.91 1','0.12 0.12 0.13 1';hl=A_L/2;hb=A_WB/2;pw=(A_W-A_WB)/2;cx=cy=0.0
    g=rrect(f'{name}_skirt',cx,cy,hl-0.012,hb-0.012,0.0,0.03,0.05,K)+rrect(f'{name}_body',cx,cy,hl,hb,0.03,A_TOP-0.02,0.06,W)
    g+=rrect(f'{name}_plate',cx,cy,hl,hb,A_TOP-0.02,A_TOP,0.06,K)
    for sd in (1,-1):   # side pods: rounded outer ends
        yp=cy+sd*(hb+pw/2-0.01)
        g+=rrect(f'{name}_pod{sd:+d}',cx,yp,hl-0.03,pw/2+0.01,A_POD[0],A_POD[1]-0.015,0.05,W)+rrect(f'{name}_cap{sd:+d}',cx,yp,hl-0.03,pw/2+0.01,A_POD[1]-0.015,A_POD[1],0.05,K)
    g+=(f'<geom name="{name}_tower" type="box" size="0.05 0.065 0.09" pos="{cx+0.06:.4f} {cy:.4f} {A_TOP+0.09:.4f}" class="obst" rgba="{W}"/>'
        f'<geom name="{name}_face" type="box" size="0.03 0.05 0.06" pos="{cx+0.025:.4f} {cy:.4f} {A_TOP+0.11:.4f}" class="obst" rgba="{K}"/>'
        f'<geom name="{name}_arm" type="box" size="0.045 0.04 0.13" pos="{cx:.4f} {cy-hb-pw/2:.4f} {A_POD[1]+0.13:.4f}" class="obst" rgba="{W}"/>')   # on the pod away from B
    return f'<body name="{name}" pos="{px:.4f} {py:.4f} 0" quat="{math.cos(yaw/2):.5f} 0 0 {math.sin(yaw/2):.5f}">{g}</body>'

def valve_on_A(lever_len=0.064,root=(0.383,0.032,0.101),lever_t=None,friction=None):
    """A as a static platform in front of B with the white pipe + orange quarter-turn lever measured on 2026-10-30
    (valve_horiz notes): stem horizontal along y, lever horizontal pointing back toward B, root (arm frame) given.
    Turning = lifting the tip by 90 deg about the stem (+y). lever_t (half thickness, m) and friction (frictionloss, N m)
    are the suite v2 difficulty axes (evalsuite/hard.py); None keeps the v1 xml byte for byte."""
    rx,ry,rz=root;rz+=H
    lt='0.004' if lever_t is None else f'{lever_t:.4f}';fl='0.08' if friction is None else f'{friction:.4f}'
    # A stands side-on to B: the valve's white riser stands on the rounded end of A's side pod (pod top 0.26 m, the
    # lever 7 cm above it), as in B's wrist views of the valve (evidence/valve-onA/scan-*.jpg). Pod end at x 0.37.
    return a_body(0.37+A_W/2,0.0,math.pi/2)+(
            f'<body name="pipe" pos="{rx+0.025:.4f} {ry+0.04:.4f} {H+0.08:.4f}"><geom type="cylinder" size="0.016 0.08" rgba="0.92 0.92 0.92 1" class="obst"/></body>'
            f'<body name="valve_body" pos="{rx+0.006:.4f} {ry+0.022:.4f} {rz:.4f}"><geom type="box" size="0.012 0.012 0.012" rgba="0.75 0.7 0.3 1" class="obst"/></body>'
            f'<body name="valve_lever" pos="{rx:.4f} {ry:.4f} {rz:.4f}">'
            f'<joint name="valve" type="hinge" axis="0 1 0" range="0 1.65" limited="true" damping="0.05" frictionloss="{fl}" solreffriction="0.002 1" solimpfriction="0.999 0.9999 0.001" armature="0.0005"/>'
            f'<geom type="cylinder" size="0.005 0.006" quat="0.7071 0.7071 0 0" rgba="0.6 0.6 0.6 1" class="prop" mass="0.005"/>'
            f'<geom name="lever" type="box" size="{lever_len/2:.4f} {lt} 0.008" pos="{-lever_len/2:.4f} 0 0" rgba="0.95 0.3 0.05 1" class="prop" mass="0.01"/></body>')

SCENES={
  'empty':lambda rng:[],
  # B alone in front of A's deck with the valve, plus floor props
  'valve':lambda rng:[valve_on_A()],
  # floor props in front of B, clear of the chassis (front face x=0.12) so the base can drive in
  'tabletop':lambda rng:[
      duck('duck',( 0.24+rng.uniform(-.03,.03),-0.10+rng.uniform(-.03,.03),0)),
      ('food_can_tomatoSoup_a01',(0.40+rng.uniform(-.02,.02),0.10+rng.uniform(-.02,.02),0.0),rng.uniform(-3,3),0.3),
      ('kitchenware_mug_a01',(0.38+rng.uniform(-.02,.02),-0.08+rng.uniform(-.02,.02),0.0),rng.uniform(-3,3),0.3),
      ('handTool_screwdriver_slotted_55mm_a01',(0.27+rng.uniform(-.02,.02),0.06+rng.uniform(-.02,.02),0.0),rng.uniform(-0.4,0.4),None),
      ('food_bottle_mustard_a01',(0.48,0.25,0.0),rng.uniform(-3,3),0.15)],
  'faucet':lambda rng:[valve_on_A(),('fixture_faucet_singleLever_a01',(0.27,-0.12,0.0),math.pi+rng.uniform(-.3,.3),None,False)],
  # the office around B on 2026-11-09 (room.py: walls, window sill, flight cases, floor clutter from the lidar map)
  'room':lambda rng:[__import__('room').xml()],
}

def build(scene='valve',seed=0,extra=()):
    rng=np.random.default_rng(seed)
    arm_assets,arm_body=arm_xml();jaw_eq=''
    if JAWS=='B':
        # the URDF jaw boxes stop colliding; the real fingers (real_jaws) take over
        for g in ('finger_fixed','palm','finger_moving','jaw_base'):
            arm_body=arm_body.replace(f'<geom name="{g}" class="armcol"',f'<geom name="{g}" class="armcol" contype="0" conaffinity="0"')
        fx,jaw_eq,_=real_jaws({k:v['uv'] for k,v in B_TIPS.items()},X_R,X_t,INTR)
        arm_body=arm_body.replace('<site name="tcp"',fx+'<site name="tcp"',1)
    assets=[arm_assets];bodies=[]
    for it in list(SCENES[scene](rng))+list(extra):
        if isinstance(it,str):bodies.append(it);continue
        name,pos,yaw,mass,*rest=it;free=rest[0] if rest else True
        a,b=simready_body(name,pos,yaw,mass,free);assets.append(a);bodies.append(b)
    # chassis box spans x in [-0.18, DECK_X] under the deck (arm frame), deck plate on top; wheels are not modelled
    chassis=(f'<geom class="chassis" type="box" size="{(DECK_X+0.18)/2:.3f} 0.13 {(H-0.03)/2:.4f}" pos="{(DECK_X-0.18)/2:.3f} 0 {-(H-0.03)/2-0.005:.4f}" rgba="0.2 0.2 0.22 1"/>'
             f'<geom class="chassis" type="box" size="{(DECK_X+0.18)/2:.3f} 0.13 0.0025" pos="{(DECK_X-0.18)/2:.3f} 0 -0.0025" rgba="0.85 0.85 0.85 1"/>'
             '<camera name="head" pos="-0.12 0 0.20" xyaxes="0 -1 0 0.5 0 0.866" fovy="70" resolution="640 480"/>')
    return f'''<mujoco model="dora_twin">
  <compiler angle="radian" meshdir="{HERE/'assets'/'so101'}" texturedir="{HERE}" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"{'><flag speculative="enable"/></option>' if SPEC else '/>'}
  <visual><global offwidth="1280" offheight="960"/><quality shadowsize="2048"/><headlight ambient="0.45 0.45 0.45" diffuse="0.5 0.5 0.5"/></visual>
  <default>
    <geom solref="0.004 1" solimp="0.95 0.99 0.001"/>
    <joint damping="0.6" armature="0.02" frictionloss="0.03"/>
    <position kp="60" kv="1.0" forcerange="-2.9 2.9"/>
    <default class="armcol"><geom group="3" contype="2" conaffinity="0" friction="1.2 0.02 0.002" condim="4"/></default>
    <default class="chassis"><geom contype="8" conaffinity="{2 if 'chassis' in COLL else 0}"/></default>
    <default class="prop"><geom contype="1" conaffinity="11" friction="1.0 0.02 0.002" condim="4"/></default>
    <default class="obst"><geom contype="1" conaffinity="11"/></default>
  </default>
  <asset>{arm_assets}{''.join(assets[1:])}
    <texture name="grid" type="2d" builtin="checker" rgb1="0.62 0.6 0.56" rgb2="0.58 0.56 0.52" width="512" height="512"/>
    <material name="floor" texture="grid" texrepeat="8 8"/>
  </asset>
  <worldbody>
    <light pos="0 0 2.5" dir="0 0 -1" diffuse="0.6 0.6 0.6"/>
    <geom name="floor" type="plane" size="4 4 0.05" material="floor" contype="1" conaffinity="3"/>
    <body name="B" pos="0 0 {H}">
      <joint name="base_x" type="slide" axis="1 0 0" damping="0" armature="0" frictionloss="0"/>
      <joint name="base_y" type="slide" axis="0 1 0" damping="0" armature="0" frictionloss="0"/>
      <joint name="base_yaw" type="hinge" axis="0 0 1" damping="0" armature="0" frictionloss="0"/>

      <inertial pos="0 0 -0.1" mass="3" diaginertia="0.05 0.05 0.05"/>
      {chassis}
      {arm_body}
    </body>
    {''.join(bodies)}
  </worldbody>{jaw_eq}
  <actuator>
    {''.join(f'<position name="{j}" joint="{j}"/>' for j in JOINTS[:5])}
    <position name="gripper" joint="gripper" kp="6" forcerange="-1.2 1.2"/>
    <velocity name="v_x" joint="base_x" kv="300" forcerange="-500 500"/>
    <velocity name="v_y" joint="base_y" kv="300" forcerange="-500 500"/>
    <velocity name="v_yaw" joint="base_yaw" kv="30" forcerange="-100 100"/>
  </actuator>
</mujoco>'''

if __name__=='__main__':
    import sys,mujoco
    sc=sys.argv[1] if len(sys.argv)>1 else 'valve'
    xml=build(sc);open(HERE/f'twin_{sc}.xml','w').write(xml)
    m=mujoco.MjModel.from_xml_string(xml);d=mujoco.MjData(m);mujoco.mj_forward(m,d)
    print(sc,'nbody',m.nbody,'ngeom',m.ngeom,'nu',m.nu,'cams',[m.camera(i).name for i in range(m.ncam)])
