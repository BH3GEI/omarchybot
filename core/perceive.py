"""Perception front-end: one camera frame -> ONE small JSON object for the LLM driver.
  perceive.py B wrist [-q valve,cup] [--direct]  JSON line; asks the resident server (auto-started) on 127.0.0.1:9334
  perceive.py A head | B head                    head cameras: 2D only. wrist (B): + depth xyz/size, floor, nearest obstacle, jaw gap
  perceive.py file x.jpg [x.npy x.json] [-q ..]  offline, in-process (npy = depth mm, json = intrinsics)
  perceive.py serve | stop                       resident OWLv2 + persistent SSH frame links (logs: $PERCEP_HOME/serve.log)
Detector: OWLv2 base/16 ensemble, fp16 on Apple MPS, cached text embeddings (~0.17 s/frame on M3 Max); a call is ~1 s
end to end over an SSH tunnel (frame transfer ~0.65 s head, ~0.9 s wrist; first call per bot +3 s, cold wrist camera +5 s).
Detections are refused (-> notes) when below a per-label floor, when a colour-compatible rival label scores within MARGIN
on the same box, or (ducks) when the box has no duck colour; depth geometry is refused when the box's depth is sparse,
or spread with no dominant near surface.
Fields: bbox/center_px in image px; xyz_cam_m/size_m in the wrist camera frame (x right, y down, z forward), wrist only;
floor_m = camera height over the fitted floor plane; nearest_obstacle_m = nearest point >3 cm above the floor outside the
jaw band (null with floor_m set = nothing there); gripper_open_px = gap between finger inner edges; in_jaws = object
between the fingers; src='colour blob' = detector missed it, colour only; frame = the analysed image, saved locally.
--direct: if the flow's camera endpoint is down AND no camera.py runs, grab /dev/video0 directly (head only).
PERCEP_WRIST_KEEP (s, default 8): the bot helper keeps the Orbbec open that long after a wrist call; depth.py fails meanwhile.
"""
import sys,os,json,time,zlib,socket,subprocess,threading
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parent
HOME=Path(os.environ.get('PERCEP_HOME','~/percep')).expanduser()
PY=os.environ.get('PERCEP_PY',str(HOME/'.venv/bin/python'))
PORT=9334
# label -> OWLv2 prompts (score = max over prompts). '_' labels are sinks: they soak up look-alikes and count as rivals, never reported
LABELS={'rubber duck':['a photo of a rubber duck','rubber duck','pink rubber duck','purple rubber duck'],'gripper':['robot gripper'],
 'robot':['robot'],'person':['person'],'valve':['pipe valve'],'_camera':['camera'],'_chair':['chair'],'_bag':['plastic bag']}
FLOOR={'rubber duck':.06,'gripper':.2,'robot':.22,'person':.2,'valve':.12}
FLOOR_EXTRA=.12  # floor for -q labels
MARGIN=.02       # best label must beat the best colour-compatible rival on the same box by this much
DUCK_COLORS={'purple','pink','yellow'}
# colour priors (measured: OWLv2 scores robot/gripper ~= duck on 30 px ducks, the box colour was right 14/14):
# a label is only a candidate, and only a rival, when the box colour fits it. None = white/grey/black.
FITS={'rubber duck':lambda c:c in DUCK_COLORS,'gripper':lambda c:c not in DUCK_COLORS,'robot':lambda c:c not in DUCK_COLORS,
 'valve':lambda c:c in (None,'orange','red')}
PLAIN={'robot','person','gripper'}  # no colour reported for these (shirts, LEDs, green robot panels are noise)
MAX_OBJ,PER_LABEL=8,3
JAW=.75          # wrist view: rows below this fraction of the height are jaws/held object, excluded from obstacles
DEPTH_MIN_VALID,DEPTH_MAX_SPREAD,NEAR_MIN=.25,.15,.3

def hsv(rgb):
    """uint8 RGB -> hue deg [0,360), sat, val in [0,1]."""
    a=rgb.astype(np.float32)/255;mx=a.max(-1);mn=a.min(-1);d=mx-mn+1e-6;r,g,b=a[...,0],a[...,1],a[...,2]
    h=np.where(mx==r,(g-b)/d%6,np.where(mx==g,(b-r)/d+2,(r-g)/d+4))*60
    return h%360,(mx-mn)/(mx+1e-6),mx
def inner(box,f=.2):
    x0,y0,x1,y1=box;dx,dy=(x1-x0)*f,(y1-y0)*f;return [int(x0+dx),int(y0+dy),int(np.ceil(x1-dx)),int(np.ceil(y1-dy))]
def color_of(rgb,box):
    """dominant chromatic colour name inside the box centre, None if mostly white/grey/black."""
    x0,y0,x1,y1=inner(box);x0,y0=max(x0,0),max(y0,0);h,s,v=hsv(rgb[y0:y1,x0:x1])
    m=(s>.12)&(v>.3)
    if m.size==0 or m.mean()<.12:return None
    a=np.deg2rad(h[m]);hd=np.rad2deg(np.arctan2(np.sin(a).mean(),np.cos(a).mean()))%360;sm=float(np.median(s[m]))
    if hd<15 or hd>=290:return 'pink' if sm<.55 or 290<=hd<335 else 'red'
    return 'orange' if hd<40 else 'yellow' if hd<70 else 'green' if hd<165 else 'blue' if hd<225 else 'purple'
def iou(a,b):
    w=max(0,min(a[2],b[2])-max(a[0],b[0]));h=max(0,min(a[3],b[3])-max(a[1],b[1]));i=w*h
    return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i+1e-9)

def select(boxes,scores,labels,rgb,floor=None):
    """boxes (N,4) px, scores (N,L) per label -> (kept [{label,score,margin,bbox,color}], notes).
    Pure: every refusal rule lives here."""
    floor=floor or {};boxes=np.asarray(boxes,float).reshape(-1,4);scores=np.asarray(scores,float).reshape(len(boxes),len(labels));H,W=rgb.shape[:2]
    keep,notes,taken=[],[],[]
    for i in np.argsort(-scores.max(1)):
        b=[float(np.clip(boxes[i,0],0,W)),float(np.clip(boxes[i,1],0,H)),float(np.clip(boxes[i,2],0,W)),float(np.clip(boxes[i,3],0,H))]
        if b[2]-b[0]<4 or b[3]-b[1]<4 or any(iou(b,t)>.5 for t,_ in taken):continue  # NMS across labels
        col=color_of(rgb,b);ok=np.array([FITS.get(l,lambda c:True)(col) for l in labels]);s=np.where(ok,scores[i],-1.)
        j=int(s.argmax());lab=labels[j];sc=float(s[j])
        if lab.startswith('_') or sc<floor.get(lab,FLOOR.get(lab,FLOOR_EXTRA)):
            raw=labels[int(scores[i].argmax())]
            if raw=='rubber duck' and scores[i].max()>=FLOOR[raw]:notes.append(f"refused rubber duck {[int(v) for v in b]}: colour {col}")
            continue
        if (b[2]-b[0])*(b[3]-b[1])>.6*W*H and lab!='person':continue  # whole-frame boxes are scene, not objects
        if any(l==lab and max(inside(b,t),inside(t,b))>.6 for t,l in taken) or sum(k['label']==lab for k in keep)>=PER_LABEL:continue  # part of an already reported object (robot arm of a robot)
        taken.append((b,lab));r=np.delete(s,j);mg=sc-float(r.max()) if len(r) else sc;bb=[int(round(v)) for v in b]
        if mg<MARGIN:notes.append(f"refused {lab} {bb}: margin {mg:.3f} vs {labels[[k for k in range(len(labels)) if k!=j][int(r.argmax())]].lstrip('_')}");continue
        keep.append(dict(label=lab,score=round(sc,3),margin=round(mg,3),bbox=bb,color=None if lab in PLAIN else col))
        if len(keep)>=MAX_OBJ:notes.append('more objects truncated');break
    return keep,notes
def inside(a,b):
    """fraction of box a's area inside box b."""
    w=max(0,min(a[2],b[2])-max(a[0],b[0]));h=max(0,min(a[3],b[3])-max(a[1],b[1]));return w*h/((a[2]-a[0])*(a[3]-a[1])+1e-9)

def blob(rgb,colors=('purple','pink'),min_frac=.004):
    """colour fallback for ducks the detector cannot see (motion blur, close-ups): bbox of saturated purple/pink pixels."""
    h,s,v=hsv(rgb);m=(s>.3)&(v>.25)&(((h>=225)&(h<290))*('purple' in colors)|(((h>=290)|(h<12))&(s<.6))*('pink' in colors))
    if m.mean()<min_frac:return None
    ys,xs=np.nonzero(m);x0,x1=np.percentile(xs,[2,98]);y0,y1=np.percentile(ys,[2,98])
    if m[int(y0):int(y1)+1,int(x0):int(x1)+1].mean()<.3:return None  # scattered pixels, not one object
    return [int(x0),int(y0),int(x1)+1,int(y1)+1]

def blank(rgb):return float(rgb.mean(-1).std())<4

def depth_xyz(D,K,box):
    """median-depth point of the box centre in the camera frame (m) and its metric size, or (None,None,reason).
    D: depth mm (any resolution; K scaled to match)."""
    x0,y0,x1,y1=inner(box,.25);q=D[max(y0,0):y1,max(x0,0):x1].astype(float)
    if q.size==0:return None,None,'empty box'
    v=q[(q>0)&np.isfinite(q)];frac=v.size/q.size
    if frac<DEPTH_MIN_VALID:return None,None,f'depth {frac:.0%} valid'
    p10,z,p90=np.percentile(v,[10,50,90])/1000
    if p90-p10>max(.03,DEPTH_MAX_SPREAD*z):
        # object in front of its background (upright valve over the floor): take the near surface if it dominates the box
        near=v[v<=p10*1000+30]
        if near.size<NEAR_MIN*v.size:return None,None,f'depth spread {p10:.2f}-{p90:.2f} m'
        z=float(np.median(near))/1000
    u,w=(box[0]+box[2])/2,(box[1]+box[3])/2
    xyz=[round(float((u-K['cx'])*z/K['fx']),3),round(float((w-K['cy'])*z/K['fy']),3),round(float(z),3)]
    return xyz,[round((box[2]-box[0])*z/K['fx'],3),round((box[3]-box[1])*z/K['fy'],3)],None

def points(D,K,step=4,rows=1.):
    """(N,3) metres of valid depth pixels above row fraction `rows`, subsampled."""
    H=int(D.shape[0]*rows);v,u=np.mgrid[0:H:step,0:D.shape[1]:step];z=D[v,u].astype(float)/1000;m=(z>0)&np.isfinite(z)
    return np.stack([(u[m]-K['cx'])*z[m]/K['fx'],(v[m]-K['cy'])*z[m]/K['fy'],z[m]],1)
def floor_plane(P,iters=120,tol=.012,seed=0):
    """RANSAC plane (n,d) with n.p+d=0, n pointing at the camera (d>0); None if <30% inliers."""
    if len(P)<50:return None
    r=np.random.default_rng(seed);best=(0,None)
    for _ in range(iters):
        a,b,c=P[r.choice(len(P),3,replace=False)];n=np.cross(b-a,c-a);l=np.linalg.norm(n)
        if l<1e-9:continue
        n/=l;d=-n@a;k=int((np.abs(P@n+d)<tol).sum())
        if k>best[0]:best=(k,(n,d))
    if best[0]<.3*len(P):return None
    n,d=best[1];return (-n,-d) if d<0 else (n,d)
def obstacles(D,K,rows=JAW,lift=.03):
    """(floor distance m, nearest non-floor point range m) from the depth image, excluding the jaw band."""
    P=points(D,K,rows=rows);pl=floor_plane(P)
    if pl is None:return None,(round(float(np.percentile(np.linalg.norm(P,axis=1),2)),3) if len(P)>30 else None)
    n,d=pl;O=P[(P@n+d)>lift]
    return round(float(d),3),(round(float(np.percentile(np.linalg.norm(O,axis=1),2)),3) if len(O)>=30 else None)

def runs(m):
    """[(start,end)] of True runs in a 1-D bool array (end exclusive)."""
    d=np.diff(np.r_[0,m.astype(int),0]);return list(zip(np.nonzero(d==1)[0],np.nonzero(d==-1)[0]))
def jaws(rgb,band=.8):
    """wrist view: (left finger inner edge, right finger inner edge) px of the two white fingers at the bottom, or None."""
    g=rgb.astype(float).mean(-1);H,W=g.shape;ref=np.median(g[int(H*.5):int(H*JAW)])
    _,s,_=hsv(rgb[int(H*band):]);col=((g[int(H*band):]>ref+30)&(s<.25)).mean(0)>.15
    col=np.convolve(col,np.ones(9),'same')>0  # bridge the dark slots between finger ribs
    f=sorted(sorted(runs(col),key=lambda r:r[0]-r[1])[:2])
    if len(f)<2 or min(e-b for b,e in f)<W*.04:return None
    return int(f[0][1]),int(f[1][0])

def shape(bot,cam,t,rgb,dets,notes,D=None,K=None,ms=None,frame=None):
    """assemble the one JSON object (small: ints, 3 decimals, no empty fields)."""
    H,W=rgb.shape[:2];out={'bot':bot,'camera':cam,'t':round(t,2),'size':[W,H]};objs=[]
    for d in dets:
        o={'label':d['label']}
        if d.get('color'):o['color']=d['color']
        o['score']=d['score'];o['bbox']=d['bbox'];o['center_px']=[(d['bbox'][0]+d['bbox'][2])//2,(d['bbox'][1]+d['bbox'][3])//2]
        if d.get('src'):o['src']=d['src']
        if D is not None:
            Ks=dict(K,fx=K['fx']*D.shape[1]/W,fy=K['fy']*D.shape[0]/H,cx=K['cx']*D.shape[1]/W,cy=K['cy']*D.shape[0]/H)
            sx,sy=D.shape[1]/W,D.shape[0]/H;bs=[d['bbox'][0]*sx,d['bbox'][1]*sy,d['bbox'][2]*sx,d['bbox'][3]*sy]
            xyz,sz,why=depth_xyz(D,Ks,bs)
            if xyz:o['xyz_cam_m'],o['size_m']=xyz,sz
            elif d['label'] not in PLAIN:notes.append(f"no depth for {d['label']}: {why}")
        objs.append(o)
    out['objects']=objs
    if D is not None:
        Ks=dict(K,fx=K['fx']*D.shape[1]/W,fy=K['fy']*D.shape[0]/H,cx=K['cx']*D.shape[1]/W,cy=K['cy']*D.shape[0]/H)
        fl,near=obstacles(D,Ks);out['floor_m']=fl;out['nearest_obstacle_m']=near
        if fl is None:notes.append('no floor plane')
    if cam=='wrist_rgbd':
        j=jaws(rgb);out['gripper_open_px']=j and j[1]-j[0]
        if j:
            for o in objs:
                if o['bbox'][3]>=H*JAW and j[0]-20<=o['center_px'][0]<=j[1]+20:o['in_jaws']=True
        else:notes.append('jaws not visible')
    if notes:out['notes']=notes[:6]
    if ms:out['ms']=ms
    if frame:out['frame']=frame
    return out

def analyse(bot,cam,rgb,det,extra=(),D=None,K=None,t=None,ms=None,frame=None):
    """frame -> JSON dict. det(rgb, labels) -> (boxes (N,4) px, scores (N,len(labels))); not called on blank frames."""
    notes=[];ms=dict(ms or {})
    if blank(rgb):return shape(bot,cam,t or time.time(),rgb,[],['blank frame (camera returned a flat image)'],D,K,ms,frame)
    labels={**LABELS,**{q:[q] for q in extra}}
    t0=time.time();boxes,scores=det(rgb,labels);ms['det']=int((time.time()-t0)*1000)
    dets,notes=select(boxes,scores,list(labels),rgb)
    if not any(d['label']=='rubber duck' for d in dets) and (b:=blob(rgb)) and not any(iou(b,d['bbox'])>.3 for d in dets):
        c=color_of(rgb,b);dets.append(dict(label='rubber duck',color=c,score=None,bbox=b,src='colour blob'))
        notes.append('rubber duck from colour only (detector missed it)')
    return shape(bot,cam,t or time.time(),rgb,dets,notes,D,K,ms,frame)

class Owl:
    """OWLv2 base/16 ensemble at 960 px; fp16 on MPS; text embeddings cached per label set."""
    def __init__(self,dev=None):
        os.environ.setdefault('HF_HOME',str(HOME/'weights/hf'));os.environ.setdefault('HF_HUB_OFFLINE','1')
        import torch;from transformers import AutoProcessor,Owlv2ForObjectDetection
        self.t=torch;self.dev=dev or ('mps' if torch.backends.mps.is_available() else 'cpu');self.dt=torch.float16 if self.dev!='cpu' else torch.float32
        R='google/owlv2-base-patch16-ensemble';self.p=AutoProcessor.from_pretrained(R)
        self.m=Owlv2ForObjectDetection.from_pretrained(R,dtype=self.dt).to(self.dev).eval();self.q={}
        ip=self.p.image_processor;self.mean=torch.tensor(ip.image_mean,device=self.dev).view(1,3,1,1);self.std=torch.tensor(ip.image_std,device=self.dev).view(1,3,1,1)
    def text(self,labels):
        k=json.dumps(labels,sort_keys=True)
        if k not in self.q:
            flat=[p for v in labels.values() for p in v];x=self.p(text=[flat],return_tensors='pt').to(self.dev)
            with self.t.no_grad():e=self.m.owlv2.get_text_features(**x)
            e=getattr(e,'pooler_output',e);i=0;idx=[]
            for v in labels.values():idx.append(list(range(i,i+len(v))));i+=len(v)
            self.q[k]=(e[None],idx)
        return self.q[k]
    def __call__(self,rgb,labels):
        t=self.t;qe,idx=self.text(labels);H,W=rgb.shape[:2];S=max(H,W);a=np.zeros((S,S,3),np.uint8);a[:H,:W]=rgb
        x=t.from_numpy(a).to(self.dev).permute(2,0,1)[None].float()/255
        x=((t.nn.functional.interpolate(x,(960,960),mode='bilinear')-self.mean)/self.std).to(self.dt)
        with t.no_grad():
            fm,_=self.m.image_embedder(pixel_values=x);f=fm.reshape(1,-1,fm.shape[-1])
            lg,_=self.m.class_predictor(f,qe);bx=self.m.box_predictor(f,fm)
        s=t.sigmoid(lg[0].float()).cpu().numpy();c=bx[0].float().cpu().numpy()*S
        L=np.stack([s[:,i].max(1) for i in idx],1);k=L.max(1)>.05
        c=c[k];return np.stack([c[:,0]-c[:,2]/2,c[:,1]-c[:,3]/2,c[:,0]+c[:,2]/2,c[:,1]+c[:,3]/2],1),L[k]

# ---- frames from the bots: one persistent SSH session per bot, a tiny helper answers 'head'/'head!'/'wrist' ----
HELPER=r"""
import sys,os,json,time,zlib,select,subprocess,urllib.request
import numpy as np,cv2
cam=None;KEEP=float(sys.argv[1])
pipe=os.fdopen(os.dup(1),'wb');os.dup2(2,1)  # native SDK logs go to fd 1: keep them out of the frame stream
def out(h,*parts):
    h=json.dumps(h).encode();pipe.write(len(h).to_bytes(4,'big')+h);[pipe.write(p) for p in parts];pipe.flush()
def head(direct):
    try:
        j=urllib.request.urlopen('http://127.0.0.1:8877/camera',timeout=3).read()
        return cv2.imencode('.jpg',cv2.imdecode(np.frombuffer(j,np.uint8),1),[cv2.IMWRITE_JPEG_QUALITY,75])[1].tobytes()
    except Exception as e:
        if not direct:raise RuntimeError('camera endpoint down (%s); flow not running? retry with --direct'%e)
    if subprocess.run(['pgrep','-f','[c]amera[.]py'],capture_output=True).returncode==0:raise RuntimeError('flow owns /dev/video0 but endpoint failed')
    c=cv2.VideoCapture(0);c.set(3,640);c.set(4,480)
    for _ in range(30):ok,im=c.read()
    c.release()
    if not ok:raise RuntimeError('direct /dev/video0 read failed')
    return cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,75])[1].tobytes()
def wrist():
    global cam
    if cam is None:
        sys.path.insert(0,'/home/HwHiAiUser/octos-deploy/octos-dora-bridge/bridge')
        from octos_camera.orbbec_gemini335 import Gemini335Camera
        cam=Gemini335Camera(color_size=(848,480),fps=30,warmup_frames=45)
    for _ in range(3):f=cam.read(timeout_ms=8000)
    d=np.nan_to_num(f.depth_m*1000).clip(0,65535).astype(np.uint16)[::2,::2]
    return cv2.imencode('.jpg',f.color_bgr,[cv2.IMWRITE_JPEG_QUALITY,85])[1].tobytes(),zlib.compress(d.tobytes(),1),list(d.shape),vars(f.intrinsics)
while True:
    if not select.select([sys.stdin],[],[],KEEP if cam is not None else None)[0]:
        cam.close();cam=None;continue
    l=sys.stdin.readline()
    if not l:break
    l=l.strip();t=time.time()
    try:
        if l=='wrist':j,z,sh,K=wrist();out(dict(t=t,jpg=len(j),dep=len(z),shape=sh,K=K),j,z)
        else:j=head(l=='head!');out(dict(t=t,jpg=len(j)),j)
    except Exception as e:
        if cam is not None:
            try:cam.close()
            except Exception:pass
        cam=None;e=str(e);out(dict(t=t,err='wrist camera busy: another process has the Orbbec open (depth.py?)' if 'uvc_open' in e or 'res-6' in e else e[-300:]))
if cam is not None:cam.close()
"""
BOTPY={'A':'/home/HwHiAiUser/.venvs/aisle/bin/python','B':'/home/HwHiAiUser/.venvs/orbbec-cam/bin/python'}
ENV='OCTOS_CAMERA_COLOR_FORMAT=BGR OCTOS_CAMERA_OUTPUT_COLOR_FIX=swap_rb OCTOS_CAMERA_GAIN=4 '
KEEP_S=float(os.environ.get('PERCEP_WRIST_KEEP','8'))  # Orbbec stays open this long after a wrist call; depth.py fails while it is open
class Link:
    def __init__(self,bot):self.bot=bot;self.p=None;self.lock=threading.Lock()
    def start(self):
        import shlex;from remote import remote,ssh_base
        remote(self.bot,'true',timeout=30)  # (re)establishes the shared ControlMaster
        cmd=ENV+BOTPY[self.bot]+' -u -c '+shlex.quote(HELPER)+' '+str(KEEP_S)
        b=ssh_base(self.bot)
        self.p=subprocess.Popen(b[:1]+['-o','ControlMaster=no']+b[1:]+[cmd],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
    def ask(self,what):
        self.end=time.time()+(25 if what=='wrist' else 10)
        for k in range(2):
            try:
                if self.p is None or self.p.poll() is not None:self.start()
                self.p.stdin.write((what+'\n').encode());self.p.stdin.flush()
                n=int.from_bytes(self.read(4),'big');h=json.loads(self.read(n))
                if h.get('err'):raise RuntimeError(h['err'])
                j=self.read(h['jpg']);z=self.read(h['dep']) if 'dep' in h else None
                D=np.frombuffer(zlib.decompress(z),np.uint16).reshape(h['shape']) if z else None
                return h['t'],j,D,h.get('K')
            except (BrokenPipeError,EOFError,ConnectionError,ValueError,TimeoutError) as e:
                if self.p:self.p.kill()
                self.p=None
                if k or isinstance(e,TimeoutError):raise RuntimeError(f'{self.bot} link: {e}')
    def read(self,n):
        import select;b=b'';fd=self.p.stdout.fileno()
        while len(b)<n:
            if not select.select([fd],[],[],max(0,self.end-time.time()))[0]:raise TimeoutError('no frame from bot within deadline')
            c=os.read(fd,n-len(b))
            if not c:raise EOFError('helper closed')
            b+=c
        return b

def decode(j):
    import io;return np.asarray(Image.open(io.BytesIO(j)).convert('RGB'))
def serve():
    det=Owl();lock=threading.Lock();links={b:Link(b) for b in 'AB'};det(np.zeros((480,640,3),np.uint8)+128,LABELS)
    def handle(req):
        bot,cam=req['bot'],req['cam'];t0=time.time()
        if cam=='wrist' and bot!='B':raise ValueError('only B has a wrist RGB-D camera')
        with links[bot].lock:
            t,j,D,K=links[bot].ask('wrist' if cam=='wrist' else 'head!' if req.get('direct') else 'head')
        grab=int((time.time()-t0)*1000);rgb=decode(j);fr=f'evidence/{bot}-{cam}-perceive.jpg';(ROOT/fr).write_bytes(j)
        with lock:return analyse(bot,'wrist_rgbd' if cam=='wrist' else 'head_rgb',rgb,det,req.get('q',()),D,K,t,dict(grab=grab),fr)
    s=socket.create_server(('127.0.0.1',PORT));print('perceive serving',PORT,flush=True)
    def conn(c):
        with c:
            try:
                req=json.loads(c.makefile().readline())
                if req.get('stop'):c.sendall(b'{"stopping":true}\n');os._exit(0)
                r=handle(req)
            except Exception as e:r={'bot':req.get('bot') if isinstance(req,dict) else None,'error':str(e)[-400:]}
            c.sendall((json.dumps(r,separators=(',',':'))+'\n').encode())
    while True:c,_=s.accept();threading.Thread(target=conn,args=(c,),daemon=True).start()

def ask(req,boot=60):
    """client: stdlib + numpy only; starts the server under the percep venv when it is not running."""
    end=time.time()+boot;started=False
    while True:
        try:
            with socket.create_connection(('127.0.0.1',PORT),timeout=60) as c:
                c.sendall((json.dumps(req)+'\n').encode());return json.loads(c.makefile().readline())
        except ConnectionRefusedError as e:
            if req.get('stop'):return {'stopped':'not running'}
            if not started:
                subprocess.Popen([PY,str(Path(__file__).resolve()),'serve'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=open(HOME/'serve.log','a'),stderr=subprocess.STDOUT,start_new_session=True);started=True
            if time.time()>end:raise RuntimeError(f'perceive server did not start: see {HOME}/serve.log') from e
            time.sleep(.5)

def opt(a,k):
    if k in a:i=a.index(k);v=a[i+1];del a[i:i+2];return v
if __name__=='__main__':
    a=sys.argv[1:];q=opt(a,'-q');q=[x.strip() for x in q.split(',') if x.strip()] if q else [];direct='--direct' in a
    a=[x for x in a if x!='--direct']
    if not a:print(__doc__);sys.exit(1)
    if a[0]=='serve':serve()
    elif a[0]=='stop':print(json.dumps(ask({'stop':1})))
    elif a[0]=='file':
        rgb=np.asarray(Image.open(a[1]).convert('RGB'));D=np.load(a[2]) if len(a)>2 else None;K=json.loads(Path(a[3]).read_text()) if len(a)>3 else None
        print(json.dumps(analyse('?','wrist_rgbd' if D is not None or rgb.shape[1]==848 else 'head_rgb',rgb,Owl(),q,D,K),separators=(',',':')))
    else:
        bot,cam=a[0].upper(),(a[1] if len(a)>1 else 'head')
        r=ask(dict(bot=bot,cam=cam,q=q,direct=direct));print(json.dumps(r,separators=(',',':')));sys.exit(1 if 'error' in r else 0)
