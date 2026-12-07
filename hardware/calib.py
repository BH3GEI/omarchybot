"""Target-free self-calibration of B's wrist RGB-D camera + arm joint zeros from scene geometry.
  calib.py collect TAG [n]        move B's arm through n floor-viewing poses, one RGB-D frame per pose (on-robot,
                                  camera kept open) -> evidence/calib-TAG/NN.{npy,jpg,json}
  calib.py solve TAG[,TAG2..]     RANSAC floor per frame + joint LSQ -> calib/B.json (+ observability report)
  calib.py wheel TAG              base-motion experiment (valve tracked in depth) -> wheel scale
Model: p_base = FK(q_eeprom + delta) * X * (s * p_cam); floor: n.p + d = 0 in arm base frame (n up).
X = T_tcp<-cam (tcp = URDF gripper_frame_link). delta1 (pan) and delta5 (roll) are gauge freedoms of a floor-only
fit (pan: rotation about the pan axis maps a plane to a plane; roll: absorbed by X) and are held at 0."""
import json,math,sys,io,tarfile,time,subprocess
from pathlib import Path
import numpy as np
import kin

ROOT=Path(__file__).resolve().parent
TICK=kin.TICK
REST_B={'1':2064,'2':1382,'3':3065,'4':1666,'5':1853}
# EEPROM (servo, B) vs ~/calibrate-so101/.calibration/SO101_1.14x.json: what each predicts as q - q_eeprom
FILE_RANGE_B={1:(1154,2981),2:(931,3374),3:(944,3043),4:(965,3235),5:(839,3421)}
HOMING_EEPROM_B={1:103,2:-133,3:-393,4:-351,5:15,6:-461}   # read 2026-10-29 (addr 31, sign bit 11)
def file_delta(b='B'):
    return np.array([((kin.CAL[b][j][0]+kin.CAL[b][j][1])/2-sum(FILE_RANGE_B[j])/2)*TICK for j in range(1,6)])

# ---------------------------------------------------------------- geometry (pure)
def rotvec(r):
    r=np.asarray(r,float);th=np.linalg.norm(r)
    if th<1e-12:return np.eye(3)
    k=r/th;K=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
    return np.eye(3)+math.sin(th)*K+(1-math.cos(th))*K@K
def to_rotvec(R):
    c=max(-1,min(1,(np.trace(R)-1)/2));th=math.acos(c)
    if th<1e-9:return np.zeros(3)
    if th>math.pi-1e-6:
        w,v=np.linalg.eigh(R+np.eye(3));k=v[:,-1];return k*th
    return th/(2*math.sin(th))*np.array([R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1]])
def backproject(D_mm,intr,step=4):
    v,u=np.mgrid[0:D_mm.shape[0]:step,0:D_mm.shape[1]:step];z=D_mm[v,u].astype(float)/1000;m=(z>0.12)&(z<3.0)
    return np.c_[((u-intr['cx'])*z/intr['fx'])[m],((v-intr['cy'])*z/intr['fy'])[m],z[m]],np.c_[u[m],v[m]]
def ransac_planes(P,k=3,tol=0.008,iters=400,min_frac=0.08,seed=0):
    """Sequential RANSAC: up to k planes (n,d,inlier idx) with n oriented toward the camera (d>0), refined by SVD."""
    rng=np.random.default_rng(seed);left=np.arange(len(P));out=[]
    for _ in range(k):
        if len(left)<max(50,min_frac*len(P)):break
        Q=P[left];best=None
        for _i in range(iters):
            s=Q[rng.choice(len(Q),3,replace=False)];n=np.cross(s[1]-s[0],s[2]-s[0]);nn=np.linalg.norm(n)
            if nn<1e-9:continue
            n/=nn;d=-n@s[0];c=np.count_nonzero(np.abs(Q@n+d)<tol)
            if best is None or c>best[0]:best=(c,n,d)
        if best is None or best[0]<min_frac*len(P):break
        n,d=best[1:]
        for _r in range(2):
            inl=np.abs(Q@n+d)<tol;c=Q[inl].mean(0);n=np.linalg.svd(Q[inl]-c)[2][2];d=-n@c
        inl=np.abs(Q@n+d)<tol
        if d<0:n,d=-n,-d
        out.append((n,d,left[inl]));left=left[~inl]
    return out

def T_base_tcp(q):
    p,R=kin.CHAIN.forward(q);return R,p
FREE_DEFAULT=('X',2,3,4,'floor')
class Model:
    """Parameter vector: X rotvec(3), X t(3), delta for joints in `joints`, floor (a,b,h): n ~ (a,b,1), plane n.p + h*|n|... (see floor()),
    optional depth scale s (log)."""
    def __init__(self,joints=(2,3,4),scale=False,disp=False,intr=False):
        self.joints=tuple(joints);self.scale=scale;self.disp=disp;self.intr=intr
        self.n=6+len(self.joints)+3+(1 if scale else 0)+(1 if disp else 0)+(2 if intr else 0)
    def unpack(self,x):
        x=np.asarray(x,float);R=rotvec(x[:3]);t=x[3:6];d=np.zeros(5)
        for i,j in enumerate(self.joints):d[j-1]=x[6+i]
        a,b,h=x[6+len(self.joints):9+len(self.joints)];n=np.array([a,b,1.0]);n/=np.linalg.norm(n)
        k=9+len(self.joints);s=math.exp(max(-2,min(2,x[k]))) if self.scale else 1.0;self._c=x[k+self.scale] if self.disp else 0.0
        j=k+self.scale+self.disp;self._k=np.array([math.exp(max(-2,min(2,x[j]))),math.exp(max(-2,min(2,x[j+1]))),1.0]) if self.intr else np.ones(3)
        return R,t,d,n,h,s
    def correct(self,x,P):
        """Depth model: 1/Z_true = 1/(s Z) + c  (c: disparity offset in 1/m; projective -> planes stay planes)."""
        R,t,d,n,h,s=self.unpack(x);c=self._c;P=P*self._k   # _k: (f_used/f_true) for x, y
        return (s*P)/(1+c*s*P[:,2:3]) if c else s*P
    def pack(self,R,t,d,n,h,s=1.0):
        n=np.asarray(n,float)/n[2]
        x=[*to_rotvec(R),*t,*[d[j-1] for j in self.joints],n[0],n[1],h]
        return np.array(x+([math.log(s)] if self.scale else [])+([0.0] if self.disp else [])+([0.0,0.0] if self.intr else []))
    def cam_pose(self,x,q):
        R,t,d,n,h,s=self.unpack(x);Rb,pb=T_base_tcp(np.asarray(q)+d);return Rb@R,Rb@t+pb
    def residuals(self,x,frames):
        """frames: list of (q, P_cam Nx3). Signed point-to-floor distance (m). Floor: n.p = -h (h = floor depth below base origin along n)."""
        R,t,d,n,h,s=self.unpack(x);out=[]
        for q,P in frames:
            Rb,pb=T_base_tcp(np.asarray(q)+d);Rc=Rb@R;tc=Rb@t+pb
            Pc=self.correct(x,P);k=Pc[:,2]/np.maximum(P[:,2],1e-6)   # residual in measured-depth units (no collapse s->0)
            out.append((Pc@(Rc.T@n)+n@tc+h)/k)
        return np.concatenate(out)
class Result:
    def __init__(self,x,cost):self.x=x;self.cost=cost
def jac(fun,x,r0=None,h=1e-6):
    r0=fun(x) if r0 is None else r0;J=np.empty((len(r0),len(x)))
    for i in range(len(x)):
        dx=np.zeros(len(x));dx[i]=h;J[:,i]=(fun(x+dx)-r0)/h
    return J
def lm(fun,x0,f_scale=0.005,iters=80,tol=1e-10):
    """Levenberg-Marquardt with Huber IRLS weights (numpy only). Returns Result(x, robust cost)."""
    x=np.asarray(x0,float).copy();lam=1e-3
    def cost(r):a=np.abs(r);return float(np.sum(np.where(a<=f_scale,0.5*r*r,f_scale*(a-0.5*f_scale))))
    r=fun(x);c=cost(r)
    for _ in range(iters):
        w=np.sqrt(np.minimum(1,f_scale/np.maximum(np.abs(r),1e-12)));J=jac(fun,x,r)*w[:,None];rw=r*w
        A=J.T@J;g=J.T@rw;D=np.diag(np.diag(A))+1e-12*np.eye(len(x))
        for _t in range(10):
            dx=-np.linalg.solve(A+lam*D,g);xn=x+dx;rn=fun(xn);cn=cost(rn)
            if cn<c:break
            lam*=10
        else:break
        done=c-cn<tol*max(c,1e-12);x,r,c=xn,rn,cn;lam=max(lam/5,1e-9)
        if done:break
    return Result(x,c)
def solve(frames,model,x0,f_scale=0.005):
    return lm(lambda x:model.residuals(x,frames),x0,f_scale)
def observability(model,x,frames,names):
    """Column-normalised Jacobian singular values + parameter std (sigma^2 (J^T J)^-1, robust sigma)."""
    r0=model.residuals(x,frames);J=jac(lambda y:model.residuals(y,frames),x,r0)
    cn=np.linalg.norm(J,axis=0);sv=np.linalg.svd(J/cn,compute_uv=False)
    sig=1.4826*np.median(np.abs(r0-np.median(r0)))
    # effective sample count: points within a frame are strongly correlated (plane fit) -> inflate by sqrt(points/frame)
    cov=np.linalg.pinv(J.T@J)*sig**2;infl=math.sqrt(np.mean([len(P) for _,P in frames]))
    std=np.sqrt(np.diag(cov))*infl
    return {'singular_values_normalised':[float(v) for v in sv],'condition':float(sv[0]/sv[-1]),
            'std':{k:float(v) for k,v in zip(names,std)},'sigma_point_m':float(sig)}

# ---------------------------------------------------------------- collection (on-robot script)
ROBOT=r'''import sys,json,time,uuid,math,os,urllib.request
import numpy as np,cv2
sys.path.insert(0,'/home/HwHiAiUser/octos-deploy/octos-dora-bridge/bridge')
from octos_camera.orbbec_gemini335 import Gemini335Camera
POSES=__POSES__;OUT=__OUT__;REST=__REST__;CAPTURE=__CAPTURE__
U='http://127.0.0.1:8877/';ACC=1000;TICK=2*math.pi/4095;QD=0.6
os.makedirs(OUT,exist_ok=True)
def api(c=None):return json.load(urllib.request.urlopen(urllib.request.Request(U,data=json.dumps(c).encode() if c else None,headers={'Content-Type':'application/json'}),timeout=3))
def joints():return {k:v['pos'] for k,v in api()['hardware']['joints'].items()}
def mindur(d):
    cap=QD/TICK;return (d/cap+cap/ACC if d>=cap*cap/ACC else 2*math.sqrt(d/ACC))/0.8
def cmd(tg,t):
    for attempt in range(40):
        c={'id':uuid.uuid4().hex,'kind':'joints','targets':tg,'duration':round(t,2)};api(c)
        while True:
            s=api();r=s['results'].get(c['id']);l=s.get('last_command') or {}
            if s.get('fault'):raise RuntimeError('fault '+str(s['fault']))
            if l.get('id')==c['id'] and l.get('status')=='rejected':
                if 'busy' in l['error']:time.sleep(0.5);break
                raise RuntimeError('rejected '+l['error']+' '+str(tg))
            if r and r['status']!='running':
                if r['status']!='done':
                    time.sleep(1.0);j=joints();err=max(abs(j[k]-v) for k,v in tg.items())
                    if err>150:raise RuntimeError('cmd '+r['status']+' '+str(tg)+' at '+str(j))
                return
            time.sleep(0.03)
    raise RuntimeError('busy forever')
def move(target):
    cur=joints();target={k:v for k,v in target.items() if abs(v-cur[k])>=25}
    if not target:return
    d=max(abs(target[k]-cur[k]) for k in target);n=max(1,math.ceil(d/330))
    start={k:cur[k] for k in target}
    for i in range(1,n+1):
        tg={k:int(round(start[k]+(target[k]-start[k])*i/n)) for k in target}
        j=joints();tg={k:v for k,v in tg.items() if abs(v-j[k])>=8}
        if not tg:continue
        dd=max(abs(tg[k]-j[k]) for k in tg);cmd(tg,min(3.0,mindur(dd)*1.15+0.25))
cam=Gemini335Camera(color_size=(848,480),fps=30,warmup_frames=45) if CAPTURE else None
try:
    if cam:
        json.dump(vars(cam.read(timeout_ms=8000).intrinsics),open(OUT+'/intrinsics.json','w'))
    for i,p in enumerate(POSES):
        try:
            if 'v' in p:   # base velocity step [vx,vy,wz,t]: one gated controller command
                vx,vy,wz,tt=p['v'];c={'id':uuid.uuid4().hex,'kind':'velocity','velocity':[vx,vy,wz],'duration':tt};api(c)
                while True:
                    s=api();r=s['results'].get(c['id']);l=s.get('last_command') or {}
                    if l.get('id')==c['id'] and l.get('status')=='rejected':raise RuntimeError('rejected '+l['error'])
                    if r and r['status']!='running':break
                    time.sleep(0.03)
            else:move({k:v for k,v in p.items() if k in '12345'})
        except Exception as e:print('POSE',i,'FAIL',e,flush=True);break
        time.sleep(1.2);j0=joints();t0=time.time()
        if cam:
            fs=[cam.read(timeout_ms=3000) for _ in range(6)][-3:]
            D=np.stack([f.depth_m for f in fs]);valid=(D>0).all(0);Dm=np.where(valid,np.median(D,0),0)
            np.save(f'{OUT}/{i:02d}.npy',(Dm*1000).astype(np.uint16));cv2.imwrite(f'{OUT}/{i:02d}.jpg',fs[-1].color_bgr)
        j1=joints()
        json.dump({'i':i,'cmd':p,'joints':j0,'joints_after':j1,'time':t0,'moved':max(abs(j0[k]-j1[k]) for k in '12345')},open(f'{OUT}/{i:02d}.json','w'))
        print('POSE',i,'ok',j0,flush=True)
finally:
    if cam:cam.close()
    try:move(REST);print('REST ok',joints(),flush=True)
    except Exception as e:print('REST FAIL',e,flush=True)
'''
def run_robot(poses,tag,capture=True,rest=REST_B,timeout=900):
    """Upload + start the collector detached on B (survives SSH drops), poll its log, fetch the frames."""
    from remote import remote
    out=f'/tmp/calib-{tag}'
    code=ROBOT.replace('__POSES__',json.dumps(poses)).replace('__OUT__',repr(out)).replace('__REST__',json.dumps(rest)).replace('__CAPTURE__',str(capture))
    def rr(cmd,data=None,t=60):
        for k in range(5):
            try:
                r=remote('B',cmd,data,timeout=t)
                if r.returncode==0:return r
            except Exception as e:r=e
            time.sleep(3)
        raise RuntimeError(f'remote failed: {cmd[:60]}: {r}')
    rr(f'cat > /tmp/calib-{tag}.py',code.encode())
    if rr("pgrep -f '/tmp/calib-.*[.]py' || true").stdout.strip():raise RuntimeError('a calib collector is already running on B')
    try:remote('B',f'cd /tmp && OCTOS_CAMERA_COLOR_FORMAT=BGR OCTOS_CAMERA_OUTPUT_COLOR_FIX=swap_rb OCTOS_CAMERA_GAIN=4 setsid nohup /home/HwHiAiUser/.venvs/orbbec-cam/bin/python /tmp/calib-{tag}.py > /tmp/calib-{tag}.log 2>&1 < /dev/null & echo started',timeout=20)   # never retried: a retry could start a 2nd collector
    except subprocess.TimeoutExpired:pass   # the ssh channel can stay open after the detach; verified below
    time.sleep(3)
    if not rr(f"pgrep -f [/]tmp/calib-{tag}[.]py || true").stdout.strip() and not rr(f"cat /tmp/calib-{tag}.log 2>/dev/null || true").stdout:raise RuntimeError('collector did not start')
    return wait_fetch(tag,timeout)
def wait_fetch(tag,timeout=900):
    from remote import remote
    end=time.time()+timeout;seen=0
    while time.time()<end:
        time.sleep(4)
        try:log=remote('B',f"grep -a '^POSE\\|^REST\\|Traceback' /tmp/calib-{tag}.log; pgrep -f [/]tmp/calib-{tag}[.]py >/dev/null || echo DONE",timeout=30).stdout.decode()
        except Exception:continue
        lines=[l for l in log.splitlines() if l!='DONE']
        for l in lines[seen:]:print(l,flush=True)
        seen=len(lines)
        if 'DONE' in log:break
    dst=ROOT/'evidence'
    for k in range(6):
        try:
            n=int(remote('B',f'tar -czf /tmp/calib-{tag}.tgz -C /tmp calib-{tag} calib-{tag}.log && stat -c %s /tmp/calib-{tag}.tgz',timeout=60).stdout.split()[-1])
            b=remote('B',f'cat /tmp/calib-{tag}.tgz',timeout=180).stdout
            if len(b)==n:tarfile.open(fileobj=io.BytesIO(b)).extractall(dst);break
        except Exception as e:print('fetch retry',e)
        time.sleep(2)
    else:raise RuntimeError('fetch failed')
    (dst/f'calib-{tag}.log').replace(dst/f'calib-{tag}'/'log.txt')
    return dst/f'calib-{tag}'

def floor_poses(n=22,seed=1):
    """Diverse poses near B's rest: pan, lift/elbow, wrist flex, roll. Kept only if the EEPROM model AND the
    file model both put elbow/wrist/tcp >= 4 cm above the mount plane and the wrist within 0.15 m of the pan axis,
    and the tool points 0..1.1 rad down (camera, ~45 deg further down, then sees the floor)."""
    a=kin.Arm(kin.CAL['B']);rng=np.random.default_rng(seed);out=[];fd=file_delta()
    LE=[(1382,3065),(1300,3065),(1480,3000),(1560,2950),(1450,3065),(1620,2880),(1720,2800),(1820,2700)]
    while len(out)<n:
        l,e=LE[rng.integers(len(LE))]
        p={'1':int(2064+rng.choice([-280,-150,0,150,280])),'2':l,'3':e,'4':int(rng.choice([1400,1500,1600,1700,1800,1900])),
           '5':int(rng.choice([1053,1453,1853,2253,2653]))}
        ok=True
        for d in (np.zeros(5),fd):
            q=a.q(p)+d;pts=a.points(q);_,R=kin.CHAIN.forward(q);pitch=math.asin(-R[2,2])
            if min(x[2] for x in pts)<0.04 or a.reach(q)>0.15 or not -0.2<pitch<1.2:ok=False
            if not d.any() and (np.any(q<kin.Q_MIN) or np.any(q>kin.Q_MAX)):ok=False
        if ok and p not in out:out.append(p)
    # greedy order: least joint motion
    seq=[];cur=REST_B
    while out:
        k=min(range(len(out)),key=lambda i:max(abs(out[i][j]-cur[j]) for j in '12345'));cur=out.pop(k);seq.append(cur)
    return seq

CAM_IN_TOOL=np.array([0.57,-0.12,0.81])   # rough camera optical axis in tool frame (first solve), for pose planning only
def wide_poses(n=26,seed=2,max_reach=0.30):
    """Lift/elbow spread over the safe workspace (lever arms differ -> delta2/3/4 separable); wrist flex chosen so
    the camera looks 35-75 deg down; roll and pan varied. Both EEPROM and file models must keep every link point
    >= 5 cm above the mount plane and inside the AABB."""
    a=kin.Arm(kin.CAL['B']);rng=np.random.default_rng(seed);fd=file_delta();out=[]
    while len(out)<n:
        q=np.array([rng.uniform(-0.45,0.45),rng.uniform(-1.15,-0.25),rng.uniform(0.35,1.65),0,rng.choice([-1.2,-0.7,-0.25,0.3,0.8,1.3])])
        best=None
        for q4 in np.linspace(-1.5,1.5,61):
            q[3]=q4;_,R=kin.CHAIN.forward(q);c=R@CAM_IN_TOOL;down=math.degrees(math.asin(-c[2]))
            if 35<=down<=75 and (best is None or abs(down-55)<abs(best[1]-55)):best=(q4,down)
        if best is None:continue
        q[3]=best[0];p=a.raw(q);p={k:int(v) for k,v in p.items()};ok=True
        for d in (np.zeros(5),fd):
            qq=a.q(p)+d;pts=a.points(qq)
            if min(x[2] for x in pts)<0.05 or a.reach(qq)>max_reach or np.any(pts[2]<kin.WS_MIN) or np.any(pts[2]>kin.WS_MAX):ok=False
        qq=a.q(p)
        if np.any(qq<kin.Q_MIN+0.02) or np.any(qq>kin.Q_MAX-0.02):ok=False
        if ok:out.append(p)
    seq=[];cur=REST_B
    while out:
        k=min(range(len(out)),key=lambda i:max(abs(out[i][j]-cur[j]) for j in '12345'));cur=out.pop(k);seq.append(cur)
    return seq

# ---------------------------------------------------------------- solve
def load_frames(tags,points=300,seed=0):
    rng=np.random.default_rng(seed);frames=[]
    for tag in tags:
        d=ROOT/'evidence'/f'calib-{tag}';intr=json.loads((d/'intrinsics.json').read_text())
        for f in sorted(d.glob('[0-9][0-9].json')):
            m=json.loads(f.read_text())
            if m['moved']>10:continue
            D=np.load(f.with_suffix('.npy'));P,uv=backproject(D,intr,step=6)
            pl=ransac_planes(P,iters=150)
            a=kin.Arm(kin.CAL['B']);q=(a.q(m['joints'])+a.q(m['joints_after']))/2
            frames.append({'tag':tag,'i':m['i'],'q':q,'raw':m['joints'],'P':P,'planes':pl,'uv':uv})
    return frames
def pick_floor(fr,x=None,model=None):
    """Floor candidate: if a model is given, the plane whose predicted base-frame normal is closest to the fitted
    floor normal and height; else the largest plane farthest from the camera (floor is below everything else)."""
    if not fr['planes']:return None
    if model is None:
        big=[p for p in fr['planes'] if len(p[2])>0.25*len(fr['P'])] or fr['planes'][:1]
        return max(big,key=lambda p:p[1])
    R,t,d,n,h,s=model.unpack(x);Rc,tc=model.cam_pose(x,fr['q'])
    def cost(p):return np.degrees(math.acos(min(1,(Rc@p[0])@n)))+100*abs(p[1]*s-(n@tc+h))
    return min(fr['planes'],key=cost)
def init_X(frames):
    """Coarse start: camera ~ looks along the tool z, image-down ~ tool x, then multistart over pitch/roll."""
    base=np.array([[0,1,0],[-1,0,0],[0,0,1.]]).T   # columns: cam x,y,z in tool frame
    base=np.array([[0,-1,0],[1,0,0],[0,0,1.]]).T
    return base
def fit(frames,joints=(2,3,4),scale=False,points=300,seed=0,starts=None,disp=False,intr=False):
    rng=np.random.default_rng(seed);model=Model(joints,scale,disp,intr)
    def sample(sel):
        out=[]
        for fr,pl in sel:
            idx=pl[2];idx=idx[rng.choice(len(idx),min(points,len(idx)),replace=False)];out.append((fr['q'],fr['P'][idx]))
        return out
    sel=[(fr,pick_floor(fr)) for fr in frames if fr['planes']]
    data=sample(sel);best=None
    R0=init_X(frames)
    for ax,ang in (starts or [(a,b) for a in np.radians([-60,-40,-20,0,20]) for b in np.radians([-90,0,90,180])]):
        R=R0@rotvec([ang,0,0])@rotvec([0,0,ax]) if False else rotvec([0,0,ang])@R0@rotvec([ax,0,0])
        x0=model.pack(R,np.array([0.0,0.0,-0.03]),np.zeros(5),np.array([0,0,1.]),0.3)
        r=solve(data,model,x0)
        if best is None or r.cost<best.cost:best=r
    x=best.x
    for _ in range(2):   # re-pick floor candidates with the model, refit
        sel=[(fr,pick_floor(fr,x,model)) for fr in frames if fr['planes']];data=sample(sel);x=solve(data,model,x).x
    return model,x,data,sel
def names(model):
    return ['rx','ry','rz','tx','ty','tz',*[f'delta{j}' for j in model.joints],'floor_a','floor_b','floor_h']+(['log_scale'] if model.scale else [])+(['disp_c'] if model.disp else [])+(['log_kx','log_ky'] if model.intr else [])

def report(model,x,data,sel,frames_out=None):
    R,t,d,n,h,s=model.unpack(x);res=model.residuals(x,data);obs=observability(model,x,data,names(model))
    per=[];i0=0
    for (fr,pl),(q,P) in zip(sel,data):
        r=res[i0:i0+len(P)];i0+=len(P);per.append({'tag':fr['tag'],'i':fr['i'],'rms_mm':round(1000*float(np.sqrt(np.mean(r**2))),1),'mean_mm':round(1000*float(r.mean()),1),'inliers':len(pl[2])})
    tilt=math.degrees(math.acos(n[2]))
    return {'X_R':R.round(5).tolist(),'X_t':t.round(4).tolist(),'X_rotvec':to_rotvec(R).round(4).tolist(),'delta':d.round(4).tolist(),'floor_normal':n.round(5).tolist(),'floor_tilt_deg':round(tilt,2),
            'floor_h':round(float(h),4),'floor_z_at_pan_axis':round(float(-(h+n[0]*kin.PAN[0]+n[1]*kin.PAN[1])/n[2]),4),'depth_scale':round(s,4),'disp_c':round(float(model._c),4),'intr_k':np.round(model._k[:2],4).tolist(),
            'rms_mm':round(1000*float(np.sqrt(np.mean(res**2))),2),'median_abs_mm':round(1000*float(np.median(np.abs(res))),2),'per_frame':per,'observability':obs}

if __name__=='__main__':
    a=sys.argv[1:]
    if a[0]=='poses':
        for p in floor_poses(int(a[1]) if len(a)>1 else 22):print(p)
    elif a[0]=='collect':
        poses=wide_poses(int(a[2]) if len(a)>2 else 26,seed=int(a[3]) if len(a)>3 else 2)
        print(run_robot(poses,a[1]))

# ---------------------------------------------------------------- valve landmark
def orange(rgb):
    a=rgb.astype(int);r,g,b=a[...,0],a[...,1],a[...,2]
    return (r>140)&(r-g>60)&(r-b>90)&(g>40)
def valve_point(rgb,D_mm,intr,min_px=150):
    """Orange handle: pixel centroid of the largest orange blob + median depth of its pixels -> camera xyz (m)."""
    m=orange(rgb)
    try:
        import cv2;n,lab,st,cen=cv2.connectedComponentsWithStats(m.astype(np.uint8))
        if n<2:return None
        k=1+int(np.argmax(st[1:,4]));m=lab==k
    except ImportError:pass
    if m.sum()<min_px:return None
    v,u=np.nonzero(m);z=D_mm[v,u].astype(float);ok=z>0
    if ok.sum()<0.3*len(z):return None
    z=np.median(z[ok])/1000;uc,vc=u.mean(),v.mean()
    if uc<15 or uc>rgb.shape[1]-15 or vc<15 or vc>rgb.shape[0]-15:return None   # cut by the image border
    return np.array([(uc-intr['cx'])*z/intr['fx'],(vc-intr['cy'])*z/intr['fy'],z]),int(m.sum())

def vertical_poses(x=0.25,y=0.0,zs=(0.06,0.09,0.12,0.15,0.18),pitches=(0.35,0.65),rolls=(1861,2600)):
    """Pure vertical TCP sweeps (pan, pitch, roll fixed -> camera orientation fixed): measured floor distance
    changes by dz_kin/s -> depth scale independent of the camera extrinsics."""
    a=kin.Arm(kin.CAL['B']);out=[]
    for roll in rolls:
        for p in pitches:
            cur={**REST_B,'5':roll,'6':2092}
            for z in zs:
                tg=a.ik((x,y,z),cur,p);cur={**cur,**tg};out.append({k:int(cur[k]) for k in '12345'})
    return out

def evaluate(model,x,frames):
    """Held-out check: predicted floor (camera frame) vs the frame's own RANSAC floor -> per-frame height error
    (mm, along the measured normal at the frame's floor centroid) and normal angle error (deg)."""
    R,t,d,n,h,s=model.unpack(x);out=[]
    for fr in frames:
        pl=pick_floor(fr,x,model)
        if pl is None:continue
        P=fr['P'][pl[2]];Rc,tc=model.cam_pose(x,fr['q']);Pc=model.correct(x,P)
        r=Pc@(Rc.T@n)+n@tc+h;nb=Rc@(-pl[0])
        out.append({'tag':fr['tag'],'i':fr['i'],'height_mm':round(1000*float(np.median(r)),1),'angle_deg':round(math.degrees(math.acos(min(1,float(nb@n)))),2)})
    hm=np.array([o['height_mm'] for o in out]);an=np.array([o['angle_deg'] for o in out])
    return {'frames':out,'height_rms_mm':round(float(np.sqrt(np.mean(hm**2))),1),'angle_rms_deg':round(float(np.sqrt(np.mean(an**2))),2)}

def handle_obs(rgb,D_mm,intr):
    """Orange valve handle -> 3D points (camera frame, m) of its pixels with valid depth."""
    m=orange(rgb);v,u=np.nonzero(m);z=D_mm[v,u].astype(float)/1000;ok=(z>0.1)&(z<2)
    v,u,z=v[ok],u[ok],z[ok]
    if len(z)<20:return None
    zm=np.median(z);k=np.abs(z-zm)<0.05;v,u,z=v[k],u[k],z[k]
    return np.c_[(u-intr['cx'])*z/intr['fx'],(v-intr['cy'])*z/intr['fy'],z]
def base_motion(tag,model,x,steps):
    """Valve handle seen from a fixed arm pose before/after each base command -> chassis motion in the arm frame.
    Static landmark L: L_arm(after) = R(-dyaw) (L_arm(before) - t). Translation of the base = -(displacement of
    the landmark) for pure translations; yaw = rotation of the handle's floor-plane direction."""
    d=ROOT/'evidence'/f'calib-{tag}';intr=json.loads((d/'intrinsics.json').read_text());a=kin.Arm(kin.CAL['B'])
    R,t,dl,n,h,s=model.unpack(x);obs=[]
    from PIL import Image
    for i in range(len(steps)+1):
        m=json.loads((d/f'{i:02d}.json').read_text());q=(a.q(m['joints'])+a.q(m['joints_after']))/2
        P=handle_obs(np.asarray(Image.open(d/f'{i:02d}.jpg').convert('RGB')),np.load(d/f'{i:02d}.npy'),intr)
        if P is None:obs.append(None);continue
        Rc,tc=model.cam_pose(x,q);Pb=model.correct(x,P)@Rc.T+tc
        Ph=Pb-np.outer(Pb@n+h,n)   # onto the floor plane
        c=Ph.mean(0);ax=np.linalg.svd(Ph-c)[2][0];ax=ax-n*(ax@n);ax/=np.linalg.norm(ax)
        obs.append((c,ax))
    out=[]
    for k,st in enumerate(steps):
        if obs[k] is None or obs[k+1] is None:out.append(None);continue
        (c0,a0),(c1,a1)=obs[k],obs[k+1]
        if a0@a1<0:a1=-a1
        yaw=math.atan2(np.cross(a0,a1)@n,a0@a1)   # landmark rotates by -dyaw of the base
        out.append({'cmd':st,'landmark_shift':(c1-c0).round(4).tolist(),'shift_norm':round(float(np.linalg.norm(c1-c0)),4),'base_yaw_deg':round(-math.degrees(yaw),2),
                    'shift_dir_deg':round(math.degrees(math.atan2((c1-c0)[1],(c1-c0)[0])),1)})
    return out
