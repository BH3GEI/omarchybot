"""Runs ON robot B (orbbec venv python): loopback gateway client, persistent wrist RGB-D camera, floor-plane and
orange-lever perception, wrist-camera extrinsic fit. Imported by the on-robot valve scripts; no Mac compute.
Frames: base = URDF base_link of the arm (x fwd, z up, origin on the arm mounting plane); tcp = gripper_frame_link;
cam = optical (x right, y down, z forward)."""
import json,time,uuid,math,sys,os,urllib.request
os.environ.setdefault('OCTOS_CAMERA_COLOR_FORMAT','BGR');os.environ.setdefault('OCTOS_CAMERA_OUTPUT_COLOR_FIX','swap_rb')
os.environ.setdefault('OCTOS_CAMERA_GAIN','4')
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,os.path.expanduser('~/codex-dora-control-20261028'))
import kin
SIM=os.environ.get('DORA_SIM')   # MuJoCo twin (sim/server.py): same gateway API + /rgbd instead of the Orbbec
U=(SIM or 'http://127.0.0.1:8877').rstrip('/')+'/'
ARM=kin.Arm(kin.CAL['B'])
OUT=os.environ.get('VALVE_OUT','/tmp/valve-skill')
os.makedirs(OUT,exist_ok=True)
def log(*a):print(time.strftime('%H:%M:%S'),*a,flush=True)

# ------------------------------------------------------------------ gateway
def api(c=None):
    return json.load(urllib.request.urlopen(urllib.request.Request(U,data=json.dumps(c).encode() if c else None,headers={'Content-Type':'application/json'}),timeout=3))
class Rejected(RuntimeError):pass
_cmdlog=open(f'{OUT}/commands.jsonl','a')   # every command sent (demo record)
def mark(text):_cmdlog.write(json.dumps({'t':round(time.time(),3),'mark':text})+'\n');_cmdlog.flush();log('MARK',text)
def go(c,label=''):
    """submit one command and wait for its result; returns (status, state)"""
    c=dict(c,id=uuid.uuid4().hex);_cmdlog.write(json.dumps({'t':round(time.time(),3),'label':label,**c})+'\n');_cmdlog.flush()
    api(c);t0=time.monotonic()
    while True:
        s=api();r=s['results'].get(c['id']);l=s.get('last_command') or {}
        if l.get('id')==c['id'] and l.get('status')=='rejected':raise Rejected(f"{label}: {l['error']}")
        if r and r['status']!='running':
            if label:log(label,r['status'],raw(s))
            return r['status'],s
        if time.monotonic()-t0>8:raise TimeoutError(label)
        time.sleep(.03)
def state():return api()
def raw(s=None):return {k:v['pos'] for k,v in (s or api())['hardware']['joints'].items()}
def joints(tg,t=None,label='joints'):
    """raw-tick move; duration from the speed cap if not given (all joints <=350 ticks)"""
    cur=raw();tg={str(k):int(v) for k,v in tg.items() if int(v)!=cur[str(k)]}
    if not tg:return 'done',None
    d=max(abs(v-cur[k]) for k,v in tg.items() if k!='6') if set(tg)-{'6'} else 0
    t=t or min(3,round(kin.min_duration(d,kin.QD_MAX)*1.2+.15,2)) if d else (t or .8)
    return go({'kind':'joints','targets':tg,'duration':t},label)
def joints_path(tg,label='move',step=330,tol=90,correct=True):
    """split a raw-tick goal into <=step tick segments"""
    cur=raw();tg={str(k):int(v) for k,v in tg.items()}
    n=max(1,math.ceil(max(abs(tg[k]-cur[k]) for k in tg)/step))
    for i in range(1,n+1):
        g={k:round(cur[k]+(tg[k]-cur[k])*i/n) for k in tg}
        st,s=joints(g,label=f'{label} {i}/{n}')
        if st!='done':
            time.sleep(0.4);r=raw();err={k:r[k]-g[k] for k in g}
            if max(map(abs,err.values()))>tol:raise RuntimeError(f'{label}: tracking error {err} (stall/obstacle?)')
            log(label,'steady-state error',err)
    if correct:   # gravity sag (low servo P): re-aim the final goal by the residual, at most twice
        for _ in range(2):
            r=raw();err={k:r[k]-tg[k] for k in tg if k!='6'}
            if max(map(abs,err.values()))<=15:break
            g={k:tg[k]-max(-120,min(120,e)) for k,e in err.items() if abs(e)>15}
            st,s=joints(g,t=1.0,label=label+' sag-correct');time.sleep(0.3)
    return 'done',s
def vel(v,t,label='base'):return go({'kind':'velocity','velocity':[float(x) for x in v],'duration':float(t)},label)
def tcp_pose(r=None):
    """TCP position/rotation in the DELTA-corrected base frame (same geometry the controller's gate uses)"""
    r=r or raw();p,R=ARM.fk(r);return p,R,ARM.q(r)

# ------------------------------------------------------------------ camera
class SimCam:
    """twin wrist RGB-D over HTTP; same read() contract as Cam (BGR image, depth mm uint16, intrinsics, raw joints)"""
    def __init__(self):self.n=0
    def read(self,tag=None,flush=0):
        import io
        z=np.load(io.BytesIO(urllib.request.urlopen(U+'rgbd',timeout=20).read()))
        img=z['rgb'][...,::-1].copy();D=z['depth'];i=json.loads(str(z['intrinsics']));r=json.loads(str(z['joints']))
        if tag:
            import cv2
            cv2.imwrite(f'{OUT}/{tag}.jpg',img);np.save(f'{OUT}/{tag}.npy',D)
            json.dump({**{k:i[k] for k in ('fx','fy','cx','cy')},'joints':r,'time':time.time()},open(f'{OUT}/{tag}.json','w'))
        return img,D,i,r
    def close(self):pass
class Cam:
    def __new__(cls,*a,**k):
        return SimCam() if SIM else super().__new__(cls)
    def __init__(self):
        sys.path.insert(0,'/home/HwHiAiUser/octos-deploy/octos-dora-bridge/bridge')
        from octos_camera.orbbec_gemini335 import Gemini335Camera
        self.cam=Gemini335Camera(color_size=(848,480),fps=30,warmup_frames=45);self.n=0
    def read(self,tag=None,flush=6):
        """fresh frame (drops a few queued frames); optional save to OUT/tag.{jpg,npy,json}"""
        for _ in range(flush):self.cam.read(timeout_ms=4000)
        f=self.cam.read(timeout_ms=8000);i=vars(f.intrinsics);r=raw()
        D=(f.depth_m*1000).astype(np.uint16);img=f.color_bgr
        if tag:
            import cv2
            cv2.imwrite(f'{OUT}/{tag}.jpg',img);np.save(f'{OUT}/{tag}.npy',D)
            json.dump({**{k:i[k] for k in ('fx','fy','cx','cy')},'joints':r,'time':time.time()},open(f'{OUT}/{tag}.json','w'))
        return img,D,i,r
    def close(self):self.cam.close()

def backproject(D,i,step=4,vmin=0,zmax=2.5):
    v,u=np.mgrid[vmin:D.shape[0]:step,0:D.shape[1]:step];z=D[v,u].astype(float)/1000;m=(z>0.1)&(z<zmax)
    return np.c_[((u-i['cx'])*z/i['fx'])[m],((v-i['cy'])*z/i['fy'])[m],z[m]],np.c_[u[m],v[m]]
def plane_fit(P,tol=0.006,iters=300,seed=0):
    """dominant plane by RANSAC + SVD refine; n oriented toward the camera (d>0): n.p + d = 0"""
    rng=np.random.default_rng(seed);best=None
    for _ in range(iters):
        a,b,c=P[rng.choice(len(P),3,replace=False)];n=np.cross(b-a,c-a);l=np.linalg.norm(n)
        if l<1e-9:continue
        n/=l;d=-n@a;k=np.count_nonzero(np.abs(P@n+d)<tol)
        if best is None or k>best[0]:best=(k,n,d)
    _,n,d=best;m=np.abs(P@n+d)<tol*1.5;c=P[m].mean(0);n=np.linalg.svd(P[m]-c)[2][2];d=-n@c
    if d<0:n,d=-n,-d
    return n,d,m
def floor_cam(D,i):
    """floor plane in camera frame: largest plane among far-ish points"""
    P,_=backproject(D,i,6);n,d,m=plane_fit(P);return n,float(d),float(m.mean())

# ------------------------------------------------------------------ extrinsics: p_base = T_base_tcp(q) X p_cam
def rotvec(r):
    r=np.asarray(r,float);th=np.linalg.norm(r)
    if th<1e-12:return np.eye(3)
    k=r/th;K=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
    return np.eye(3)+math.sin(th)*K+(1-math.cos(th))*K@K
CALIB=os.path.join(HERE,'valve_calib.json')
_C=None
def load_calib():
    """(R_tcp_cam, t_tcp_cam, depth_scale, floor_n, floor_h)"""
    global _C
    if _C is None:
        c=json.load(open(CALIB));_C=(rotvec(c['rotvec']),np.array(c['t']),c['depth_scale'],np.array(c['floor_n'])/np.linalg.norm(c['floor_n']),c['floor_h'])
    return _C
def cam_pose(r):
    Rx,tx=load_calib()[:2];p,R,_=tcp_pose(r);return p+R@tx,R@Rx
def to_base(Pc,r):
    """camera-frame points (raw Orbbec metres) -> base frame (depth scale applied)"""
    c,Rc=cam_pose(r);s=load_calib()[2];return c+(np.atleast_2d(Pc)*s)@Rc.T
def height(P):
    n,h=load_calib()[3:];return np.atleast_2d(P)@n+h
def px_of(Pb,r,i):
    """project base-frame points to pixels"""
    c,Rc=cam_pose(r);s=load_calib()[2];Pc=(np.atleast_2d(Pb)-c)@Rc/s
    return np.c_[i['fx']*Pc[:,0]/Pc[:,2]+i['cx'],i['fy']*Pc[:,1]/Pc[:,2]+i['cy']]
# ------------------------------------------------------------------ lever
def orange_mask(img):
    import cv2
    h=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
    m=(((h[...,0]<=12)|(h[...,0]>=168))&(h[...,1]>130)&(h[...,2]>70)).astype(np.uint8)   # red-orange lever (hue wraps)
    m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    n,lab,st,_=cv2.connectedComponentsWithStats(m)
    if n<2:return None
    k=1+int(np.argmax(st[1:,cv2.CC_STAT_AREA]))
    if st[k,cv2.CC_STAT_AREA]<60:return None
    return lab==k
def lever(img,D,i,r):
    """orange lever -> dict: pixel centroid, 3D points in base frame, principal axis, tip/root, angle above floor"""
    m=orange_mask(img)
    if m is None:return None
    vs,us=np.nonzero(m);z=D[vs,us].astype(float)/1000;ok=(z>0.1)&(z<1.5)
    if ok.sum()<20:return {'px':[float(us.mean()),float(vs.mean())],'n':int(m.sum()),'n3d':int(ok.sum())}
    u,v,z=us[ok],vs[ok],z[ok];Pc=np.c_[(u-i['cx'])*z/i['fx'],(v-i['cy'])*z/i['fy'],z]
    # depth edges bleed: keep points within 2.5 cm of the median depth cluster
    med=np.median(Pc,0);keep=np.linalg.norm(Pc-med,axis=1)<0.09;Pc=Pc[keep]
    P=to_base(Pc,r)
    ctr=P.mean(0);ax=np.linalg.svd(P-ctr)[2][0];s=(P-ctr)@ax
    a=ctr+ax*np.percentile(s,3);b=ctr+ax*np.percentile(s,97)
    ang=math.degrees(math.atan2(abs(b[2]-a[2]),np.hypot(*(b-a)[:2])))
    return {'px':[float(us.mean()),float(vs.mean())],'n':int(m.sum()),'n3d':int(len(P)),'ctr':ctr.round(4).tolist(),
            'axis':ax.round(3).tolist(),'ends':[a.round(4).tolist(),b.round(4).tolist()],'len':round(float(np.linalg.norm(b-a)),3),
            'angle_deg':round(ang,1),'h_above_floor':round(float(height(ctr)[0]),3),'P':P}
