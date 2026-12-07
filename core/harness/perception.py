"""Task-agnostic wrist RGB-D perception: no object classes, no task code.

segment(frame, model) -> list of segments, each a candidate thing the agent can name:
  1. back-project depth into the base frame (planning model);
  2. remove horizontal support planes (floor, table/deck tops) found by RANSAC;
  3. objects = connected regions of what is left, cut at depth discontinuities;
  4. parts = strongly coloured sub-regions of an object whose colour differs from the rest (a lever on a valve body,
     a handle on a tool), so the agent can point at a part.
Each segment: id, kind (object|part), parent, colour name, pixel centroid/bbox, 3D points P (base frame), centroid,
PCA extents (cm), long axis, top height above the floor. som(frame, segs) draws numbered marks for the agent."""
import math
import numpy as np
import cv2
from geom import backproject,FLOOR_Z

STEP=2           # pixel stride for 3D (848x480 -> 424x240 grid)
def color_name(rgb):
    h,s,v=cv2.cvtColor(np.uint8([[rgb]]),cv2.COLOR_RGB2HSV)[0,0].astype(int)
    if v<55:return 'black'
    if s<50:return 'white' if v>185 else 'gray'
    h2=h*2
    for lim,n in ((10,'red'),(22,'orange'),(42,'orange-yellow'),(68,'yellow'),(160,'green'),(200,'cyan'),(255,'blue'),(290,'purple'),(335,'pink'),(361,'red')):
        if h2<lim:return n
def _planes(P,rng,max_planes=2,tol=0.008,min_frac=0.15):
    """horizontal planes (|n.z|>0.97) by RANSAC; returns inlier mask of all removed planes and their heights"""
    rem=np.zeros(len(P),bool);hs=[]
    for _ in range(max_planes):
        idx=np.flatnonzero(~rem)
        if len(idx)<200:break
        Q=P[idx];best=None
        for _ in range(150):
            a,b,c=Q[rng.choice(len(Q),3,replace=False)];n=np.cross(b-a,c-a);l=np.linalg.norm(n)
            if l<1e-9:continue
            n/=l
            if abs(n[2])<0.97:continue
            k=np.abs((Q-a)@n)<tol;cnt=k.sum()
            if best is None or cnt>best[0]:best=(cnt,n,a)
        if best is None or best[0]<min_frac*len(P):break
        _,n,a=best;inl=np.abs((P-a)@n)<tol*1.5
        # refine with least squares on z (plane nearly horizontal)
        z=np.median(P[inl,2]);inl=np.abs(P[:,2]-z)<tol*1.5
        span=np.ptp(P[inl,:2],axis=0)
        if inl.sum()<min_frac*len(P) or span.min()<0.12:break   # supports are big; object tops are not
        rem|=inl;hs.append(float(z))
    return rem,hs
def segment(frame,model,min_px=30,seed=0):
    D=frame.depth;intr=frame.intr;H,W=D.shape
    Pc,uv=backproject(D,intr,STEP)
    if len(Pc)<300:return [],{}
    P=model.to_base(Pc,frame.raw)
    rem,hs=_planes(P,np.random.default_rng(seed))
    gh,gw=(H+STEP-1)//STEP,(W+STEP-1)//STEP
    grid=np.full((gh,gw),-1,int);gi,gj=uv[:,1]//STEP,uv[:,0]//STEP;grid[gi,gj]=np.arange(len(P))
    keep=np.zeros((gh,gw),np.uint8);keep[gi[~rem],gj[~rem]]=1
    # depth discontinuities: cut where neighbouring camera depth jumps > 1.5 cm (+ 3 % of depth)
    Z=np.zeros((gh,gw));Z[gi,gj]=Pc[:,2]
    jump=np.zeros((gh,gw),bool);th=0.015+0.03*Z
    jump[:,1:]|=np.abs(np.diff(Z,axis=1))>th[:,1:];jump[1:,:]|=np.abs(np.diff(Z,axis=0))>th[1:,:]
    m=(keep&~jump).astype(np.uint8)
    n,lab,st,_=cv2.connectedComponentsWithStats(m,connectivity=4)
    rgb=frame.rgb[::STEP,::STEP][:gh,:gw]
    hsv=cv2.cvtColor(np.ascontiguousarray(rgb),cv2.COLOR_RGB2HSV).astype(int)
    segs=[];nid=1
    def make(mask,kind,parent=None):
        nonlocal nid
        ii,jj=np.nonzero(mask);idx=grid[ii,jj];ok=idx>=0;idx=idx[ok]
        if len(idx)<min_px:return None
        Q=P[idx];c=np.median(Q,0);d=np.linalg.norm(Q-c,axis=1);kq=d<max(0.03,np.percentile(d,90)*1.5);Q=Q[kq]
        C=rgb[ii[ok],jj[ok]][kq]   # per-point colour (the world model colours its belief voxels with it)
        ctr=Q.mean(0);U=np.linalg.svd(Q-ctr,full_matrices=False)[2];proj=(Q-ctr)@U.T
        ext=np.percentile(proj,97,axis=0)-np.percentile(proj,3,axis=0)
        col=np.median(rgb[ii,jj],0).astype(np.uint8)
        s=dict(id=str(nid),kind=kind,parent=parent,color=color_name(col),rgb=col.tolist(),n=int(len(Q)),
               px=[float(jj.mean()*STEP),float(ii.mean()*STEP)],bbox=[int(jj.min()*STEP),int(ii.min()*STEP),int(jj.max()*STEP),int(ii.max()*STEP)],
               ctr=ctr.round(4).tolist(),ext_cm=(ext*100).round(1).tolist(),axis=U[0].round(3).tolist(),
               top_cm=round(float((np.percentile(Q[:,2],97)-FLOOR_Z)*100),1),P=Q,mask=mask,raw=dict(frame.raw),C=C,   # raw: joints at capture (worldmodel.particle_view)
               floor_z=next((z for z in hs if abs(z-FLOOR_Z)<0.06),None))   # support plane seen in this frame, belief frame (None: not seen)
        nid+=1;segs.append(s);return s
    for k in range(1,n):
        if st[k,cv2.CC_STAT_AREA]<min_px:continue
        mk=lab==k;o=make(mk,'object')
        if o is None:continue
        # parts: saturated colour regions whose hue differs from the object's dominant hue
        h,s_,v=hsv[...,0],hsv[...,1],hsv[...,2];sat=mk&(s_>110)&(v>60)
        if sat.sum()<min_px:continue
        hb=(h//8)%23   # ~16 deg bins (OpenCV hue 0..180)
        vals,cnts=np.unique(hb[sat],return_counts=True)
        dom_frac=cnts.max()/mk.sum()
        if len(vals)==1 and dom_frac>0.6:continue   # uniformly coloured object: no parts
        for b in vals[np.argsort(-cnts)][:4]:
            pm=(sat&((hb==b)|(hb==(b+1)%23)|(hb==(b-1)%23))).astype(np.uint8)
            pm=cv2.morphologyEx(pm,cv2.MORPH_OPEN,np.ones((2,2),np.uint8))
            pn,pl,pst,_=cv2.connectedComponentsWithStats(pm,connectivity=8)
            for q in range(1,pn):
                if pst[q,cv2.CC_STAT_AREA]>=2*min_px and pst[q,cv2.CC_STAT_AREA]<0.7*mk.sum():
                    pmk=pl==q
                    if any(x['kind']=='part' and x['parent']==o['id'] and (x['mask']&pmk).sum()>0.5*pmk.sum() for x in segs):continue
                    make(pmk,'part',o['id'])
    return segs,{'planes_z':[round(h,3) for h in hs]}

def describe(segs):
    """compact table for the agent (no point clouds)"""
    out=[]
    for s in segs:
        out.append(f"[{s['id']}] {s['kind']}{'' if s['kind']=='object' else ' of '+s['parent']}: {s['color']}, "
                   f"size {s['ext_cm'][0]:.0f}x{s['ext_cm'][1]:.0f}x{s['ext_cm'][2]:.0f} cm, centre (x {s['ctr'][0]*100:.0f}, y {s['ctr'][1]*100:.0f}, z {s['ctr'][2]*100:.0f}) cm, "
                   f"top {s['top_cm']:.0f} cm above floor, long axis {np.round(s['axis'],2).tolist()}")
    return '\n'.join(out)

def som(frame,segs):
    """Set-of-Mark overlay: contour + id for each segment"""
    img=frame.rgb.copy()
    for s in segs:
        m=cv2.resize(s['mask'].astype(np.uint8),(img.shape[1],img.shape[0]),interpolation=cv2.INTER_NEAREST)
        cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        col=(255,40,40) if s['kind']=='object' else (40,120,255)
        cv2.drawContours(img,cs,-1,col,2)
        u,v=map(int,s['px']);t=s['id'];(tw,th),_=cv2.getTextSize(t,cv2.FONT_HERSHEY_SIMPLEX,0.6,2)
        cv2.rectangle(img,(u-2,v-th-4),(u+tw+2,v+3),(255,255,255),-1);cv2.putText(img,t,(u,v),cv2.FONT_HERSHEY_SIMPLEX,0.6,col,2)
    return img

def match(segs,ref,max_dist=0.07):
    """re-identify a tracked segment: same kind+colour preferred, nearest centroid to ref['ctr'], similar size"""
    best=None;c0=np.asarray(ref['ctr'])
    for s in segs:
        d=np.linalg.norm(np.asarray(s['ctr'])-c0)
        if d>max_dist:continue
        cost=d+(0.0 if s['color']==ref['color'] else 0.04)+(0.0 if s['kind']==ref['kind'] else 0.02)
        sz=np.asarray(ref['ext_cm'][:2]);sz2=np.asarray(s['ext_cm'][:2]);cost+=0.002*float(np.abs(sz-sz2).sum())
        if best is None or cost<best[0]:best=(cost,s)
    return best[1] if best else None

class CameraPerceiver:
    """locate(ref) on live wrist RGB-D: segment the current frame and re-identify the reference segment"""
    def __init__(s,env,model,keep=None):s.env=env;s.m=model;s.last=None;s.frames=keep
    def locate(s,ref,near=False):
        import rtime
        with rtime.sec('percep'):
            f=s.env.frame();segs,_=segment(f,s.m);s.last=(f,segs)
            if s.frames is not None:s.frames.append((f,segs))
            return match(segs,ref,0.08 if near else 0.07)
