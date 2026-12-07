"""Phase 3: hybrid perception for the valve turn. A small trainable keypoint net + frozen hand-written geometry.

    keypoint net (trained, outcome only)        frozen geometry (hand-written, never trained)
    wrist RGB-D -> per-pixel features ->        keypoint distributions -> 3D (depth + planning model)
    pixel MLP -> 2 heatmaps (root, tip) ->      -> lever line, hinge pivot (root) + axis (horizontal, perpendicular),
    spatial softmax                             grasp segment, lever angle for the self-check

The net only says WHERE the two keypoints are in the image. It never sees a keypoint label: its weights are trained
by evolution strategies on the twin's episode outcome (train_es.py). Ground truth is used only for the reward and,
in eval.py, for diagnostics.

Skills (grasp servo, ratchet turn, look) are the harness's task-agnostic skills, imported read-only from ../harness.
Only the perceiver they use is replaced: KeypointPerceiver runs the net on every frame the skills ask for."""
import sys,math
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'harness'),str(ROOT),str(ROOT/'sim')]
import numpy as np
import cv2
from geom import backproject,FLOOR_Z

# ---------------------------------------------------------------------------------------------- keypoint net
STEP=4           # pixel stride for the net (848x480 -> 212x120)
NF=12            # generic per-pixel features
HID=8
NK=2             # keypoints: 0 = root (pivot end), 1 = tip (free end). Names only: the net learns which is which
def n_params(hid=HID):return NF*hid+hid+hid*NK+NK

def features(frame,model):
    """generic per-pixel features on a STEP grid (no task knowledge): colour (RGB, HSV as sat/val/hue circle), the
    pixel's 3D point in the arm base frame from depth + the planning model, its horizontal distance from the arm,
    camera depth, image position. Returns F (N x NF), pixel uv (N x 2), 3D points P (N x 3); invalid depth dropped."""
    Pc,uv=backproject(frame.depth,frame.intr,STEP)
    if len(Pc)<50:return None
    P=model.to_base(Pc,frame.raw)
    rgb=frame.rgb[uv[:,1],uv[:,0]].astype(np.float32)/255
    hsv=cv2.cvtColor(frame.rgb[uv[:,1],uv[:,0]][None],cv2.COLOR_RGB2HSV)[0].astype(np.float32)
    h=hsv[:,0]*(2*np.pi/180)
    F=np.c_[rgb*2-1,hsv[:,1]/128-1,hsv[:,2]/128-1,np.cos(h)*hsv[:,1]/255,np.sin(h)*hsv[:,1]/255,
            (P[:,0]-0.35)/0.1,P[:,1]/0.1,(P[:,2]-0.05)/0.1,(np.hypot(P[:,0],P[:,1])-0.35)/0.1,(Pc[:,2]-0.3)/0.1]
    return F.astype(np.float32),uv,P

class LinearKeypointNet:
    """smallest keypoint net: one linear score per pixel and keypoint (a 1x1 conv with no hidden layer), NF*NK + NK
    weights, spatial softmax. The weight norm sets how sharp the heatmap is."""
    n=NF*NK
    def __init__(s,theta):th=np.asarray(theta,np.float32);s.W=th[:NF*NK].reshape(NF,NK)
    def heat(s,F):return F@s.W
    def __call__(s,frame,model):return KeypointNet.__call__(s,frame,model)

class KeypointNet:
    """pixel MLP (= a 1x1-conv CNN) NF -> HID (tanh) -> NK logits, spatial softmax per keypoint over valid pixels"""
    def __init__(s,theta,hid=HID):
        th=np.asarray(theta,np.float32);s.hid=hid;i=0
        def take(*shape):
            nonlocal i;n=int(np.prod(shape));a=th[i:i+n].reshape(shape);i+=n;return a
        s.W1=take(NF,hid);s.b1=take(hid);s.W2=take(hid,NK);s.b2=take(NK);assert i==len(th),(i,len(th))
    def heat(s,F):return np.tanh(F@s.W1+s.b1)@s.W2+s.b2
    def __call__(s,frame,model):
        ft=features(frame,model)
        if ft is None:return None
        F,uv,P=ft;L=s.heat(F);L=L-L.max(0);p=np.exp(L);p/=p.sum(0)
        kp_uv=p.T@uv;kp3=p.T@P                      # expected pixel / expected 3D point per keypoint
        conf=1/np.sum(p**2,0)                       # effective number of pixels (low = sharp)
        return dict(uv=kp_uv,P3=kp3,neff=conf,cloud=P)

def init_theta(rng,scale=0.5,hid=HID):return rng.normal(0,scale,n_params(hid)).astype(np.float32)

# ---------------------------------------------------------------------------------------------- frozen geometry
def unit(v):v=np.asarray(v,float);return v/max(np.linalg.norm(v),1e-9)
def lever_seg(R,T,cloud=None,r=0.012,n=25):
    """segment dict the harness skills understand, from the two keypoints: the frame's surface points within r of the
    root-tip segment (the keypoints select the part; a bare line would put the grasp on the top surface), or points on
    the line if there are too few. Long axis = root->tip."""
    R=np.asarray(R,float);T=np.asarray(T,float);L=np.linalg.norm(T-R);u=unit(T-R)
    P=None
    if cloud is not None and L>1e-3:
        C=np.asarray(cloud);a=(C-R)@u;s=np.clip(a,0,L);d=np.linalg.norm(C-(R+s[:,None]*u),axis=1)
        sel=C[(d<r)&(a>-0.003)&(a<L+0.003)]
        if len(sel)>=15:P=sel
    if P is None:P=R+np.linspace(0,1,n)[:,None]*(T-R)
    # centre = middle of the root-tip span, offset like the selected surface (the grasp goes to the middle of the part)
    off=P-R;off=off-np.outer(off@u,u);ctr=R+u*L/2+off.mean(0)
    U=np.linalg.svd(P-ctr,full_matrices=False)[2];ext=np.percentile((P-ctr)@U.T,97,0)-np.percentile((P-ctr)@U.T,3,0)
    return dict(id='kp',kind='part',parent=None,color='kp',P=P,ctr=ctr.tolist(),axis=u.tolist(),
                ext_cm=[round(max(L,ext[0])*100,1),round(max(ext[1]*100,0.5),1),round(max(ext[2]*100,0.5),1)],
                top_cm=round((np.percentile(P[:,2],97)-FLOOR_Z)*100,1),root=R,tip=T,n=len(P))
def hinge_from(R,T):
    """frozen motion model: the lever turns about its root; lifting the tip = rotation about the horizontal axis
    perpendicular to the lever (right-hand rule: axis x lever points up)"""
    L=np.asarray(T,float)-np.asarray(R,float);ax=np.cross(L,[0,0,1.0])
    if np.linalg.norm(ax)<1e-6:ax=np.array([0,1.0,0])
    return np.asarray(R,float),unit(ax)
def lever_angle(R0,T0,R1,T1):
    """angle (deg) between the root->tip directions before and after"""
    return math.degrees(math.acos(float(np.clip(unit(np.subtract(T0,R0))@unit(np.subtract(T1,R1)),-1,1))))

class KeypointPerceiver:
    """drop-in for perception.CameraPerceiver: locate(ref) runs the keypoint net on a fresh wrist frame and returns the
    lever segment, or None if it is not near the reference (same 7/8 cm gate as CameraPerceiver.match)"""
    def __init__(s,env,model,net,log=None):s.env=env;s.m=model;s.net=net;s.calls=0;s.log=log
    def detect(s):
        f=s.env.frame();s.calls+=1;kp=s.net(f,s.m)
        if s.log is not None:s.log.append(dict(f=f,kp=kp))
        return f,kp
    def locate(s,ref,near=False):
        f,kp=s.detect()
        if kp is None:return None
        R,T=kp['P3'][0],kp['P3'][1]
        if near and 'root' in ref:
            # close up (servo at 7/4 cm) the free end is often inside the camera's 12 cm blind range: anchor on the root
            # keypoint and keep the part's known direction and length (frozen rule)
            d=np.asarray(ref['tip'])-np.asarray(ref['root']);T=R+d
        seg=lever_seg(R,T,kp.get('cloud'))
        if np.linalg.norm(np.subtract(seg['ctr'],ref['ctr']))>(0.08 if near else 0.07):return None
        L=np.linalg.norm(T-R);L0=np.linalg.norm(np.asarray(ref.get('tip',T))-np.asarray(ref.get('root',R)))
        if L<0.01 or not 0.5<=L/max(L0,1e-3)<=1.6:return None   # not the same part (frozen rule, cf. router._same_part)
        return seg

# ---------------------------------------------------------------------------------------------- smaller action space
NPF=16
def proposal_features(seg,end_a,end_b):
    """generic features of one keypoint proposal = (segment, root end, tip end); no task knowledge"""
    h,s_,v=cv2.cvtColor(np.uint8([[seg['rgb']]]),cv2.COLOR_RGB2HSV)[0,0].astype(float);ang=h*2*np.pi/180
    e=np.asarray(seg['ext_cm'],float);c=np.asarray(seg['ctr'],float)
    return np.array([1.0,s_/128-1,v/128-1,np.cos(ang)*s_/255,np.sin(ang)*s_/255,e[0]/10,e[1]/10,e[2]/10,
                     seg['top_cm']/30,np.log(max(seg['n'],1))/5-1,1.0 if seg['kind']=='part' else 0.0,
                     (np.hypot(*c[:2])-0.35)/0.1,(c[2]-0.05)/0.1,
                     (np.hypot(*end_a[:2])-np.hypot(*end_b[:2]))/0.05,(end_a[2]-end_b[2])/0.05,
                     float(np.linalg.norm(end_a-end_b))/0.05],np.float32)

class ProposalKeypointNet:
    """keypoint net over a small action space: the task-agnostic segmentation of the harness (perception.segment)
    proposes candidate keypoint pairs = the two ends of each segment's long axis, in both orders; a linear scorer over
    generic proposal features (NPF weights) picks one. Output = the same keypoint dict as the pixel nets: image
    positions (projection of the chosen ends), 3D points, and the frame's cloud. Trained by outcome only (CEM)."""
    n=NPF+3   # + 3 logits for the grasp approach (oblique / side / steep): a few output parameters, argmax
    APPROACHES=('oblique','side','steep')
    def __init__(s,theta):
        th=np.asarray(theta,np.float32);s.w=th[:NPF]
        s.approach=s.APPROACHES[int(np.argmax(th[NPF:NPF+3]))] if len(th)>=NPF+3 else 'oblique'
    def __call__(s,frame,model):
        import perception as pc
        from executor import ends
        segs,_=pc.segment(frame,model)
        best=None
        for g in segs:
            if g['n']<15:continue
            a,b=ends(g)
            for R,T in ((a,b),(b,a)):
                sc=float(s.w@proposal_features(g,R,T))
                if best is None or sc>best[0]:best=(sc,R,T)
        if best is None:return None
        _,R,T=best;P3=np.array([R,T]);uv,_=model.project(P3,frame.raw,frame.intr)
        Pc,_=backproject(frame.depth,frame.intr,STEP)
        return dict(uv=uv,P3=P3,neff=np.array([1.0,1.0]),cloud=model.to_base(Pc,frame.raw))
