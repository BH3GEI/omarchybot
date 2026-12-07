"""jaw_tips.py: where B's real wrist camera sees the two white jaw tips (848x480 colour, gripper closed ~2080-2100).
The jaws are rigid in the camera image while the scene changes, so the per-pixel median over all frames shows them
cleanly. On the median image the tip of each finger = topmost pixel of the bright blob that enters from the bottom
edge. Per frame, the tip is tracked by normalised cross-correlation of a patch of the median image (+-30 px), which
gives the spread.
    python sim/jaw_tips.py [--write]      frames: evidence/calib-*/NN.jpg (B, 2026-10-29) -> sim/jaw_tips_B.json"""
import sys,glob,json
from pathlib import Path
import numpy as np,cv2
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent/'core'

def tips_on(img):
    """img HxWx3 (median image) -> {'left':(u,v),'right':(u,v)}"""
    g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY).astype(int);H,W=g.shape
    m=(g>np.median(g[H//2:])+25).astype(np.uint8);m[:H//2]=0
    m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    n,lab,st,_=cv2.connectedComponentsWithStats(m)
    b=[i for i in range(1,n) if st[i,cv2.CC_STAT_AREA]>300 and st[i,cv2.CC_STAT_TOP]+st[i,cv2.CC_STAT_HEIGHT]>=H-5]
    b=sorted(sorted(b,key=lambda i:-st[i,cv2.CC_STAT_AREA])[:2],key=lambda i:st[i,cv2.CC_STAT_LEFT])
    out={}
    for side,i in zip(('left','right'),b):
        ys,xs=np.nonzero(lab==i);top=ys.min();sel=ys<=top+2;out[side]=(float(xs[sel].mean()),float(top))
    return out

def frames():
    F=sorted(glob.glob(str(ROOT/'evidence/calib-*/[0-9]*.jpg')));out=[]
    for f in F:
        im=cv2.imread(f)
        if im.shape==(480,848,3):out.append((f,im))
    return out

if __name__=='__main__':
    fr=frames();I=np.array([x for _,x in fr]);med=np.median(I,0).astype(np.uint8)
    t0=tips_on(med);print('median image tips',t0)
    # the right (fixed) finger is a thin ribbed outline with little contrast on the median image: seed read off it by
    # eye (brightest pixel of the finger's top end), then refined per frame like the left one
    t0.setdefault('right',(600.0,366.0))
    G=lambda im:cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    res={}
    for side,(u,v) in t0.items():
        u,v=int(round(u)),int(round(v));P=G(med)[v-10:v+40,u-25:u+25]
        D=[]
        for f,im in fr:
            S=G(im)[v-40:v+70,u-55:u+55];r=cv2.matchTemplate(S,P,cv2.TM_CCOEFF_NORMED);_,mx,_,loc=cv2.minMaxLoc(r)
            if mx>0.6:D.append((loc[0]-30,loc[1]-30))
        D=np.array(D,float);uv=np.array(t0[side])+np.median(D,0)
        res[side]=dict(uv=uv.round(1).tolist(),n=len(D),of=len(fr),iqr_px=np.subtract(*np.percentile(D,[75,25],0)).round(1).tolist(),
                       p90_abs_px=np.percentile(np.abs(D-np.median(D,0)),90,0).round(1).tolist())
    print(json.dumps(res))
    if '--write' in sys.argv:
        json.dump(dict(B_closed=res,note='B wrist colour 848x480, gripper raw 2080-2100, evidence/calib-* (2026-10-29)'),open(HERE/'jaw_tips_B.json','w'),indent=1)
