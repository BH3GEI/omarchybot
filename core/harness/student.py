"""Student for the last 4 cm (final4.py): wrist depth + proprioception -> target relative to the hand (tcp frame, m).
features() is shared by data generation (sim/teach/gen.py) and deployment, so the robot computes exactly what the
network was trained on. Inference is plain numpy (no torch on the robot); training is sim/teach/train.py.

Inputs (all available on the real B):
  img   wrist depth downsampled DS x DS: [fraction of valid pixels, mean valid depth / 0.5 m]. Inside 12 cm the Orbbec
        returns nothing, so in the last 4 cm the part shows up as a hole in the valid mask, not as depth.
  prop  joint ticks 1-6 (scaled), the handwritten pipeline's own estimate of the target in the hand frame (its grasp
        point from the 7 cm servo, through the planning model) / 4 cm, and the step index / MAXK.
Network: 3 convs (stride 2, 2, 1: 60x106 -> 15x27) -> spatial softmax (one expected image position per channel) + channel means -> MLP -> 3 outputs."""
import numpy as np

DS=8   # 848x480 -> 106x60
NPROP=10
def features(depth,raw,prior_h,k,maxk=9):
    H,W=depth.shape;h,w=H//DS,W//DS;D=depth[:h*DS,:w*DS].reshape(h,DS,w,DS).astype(np.float32)/1000
    v=(D>0).astype(np.float32);n=v.sum((1,3));frac=n/(DS*DS);mean=np.where(n>0,D.sum((1,3))/np.maximum(n,1),0)/0.5
    prop=np.r_[[(raw[str(i)]-2048)/1000 for i in range(1,7)],np.asarray(prior_h,float)/0.04,k/maxk].astype(np.float32)
    return dict(img=np.stack([frac,mean]).astype(np.float16),prop=prop)

# ------------------------------------------------------------------ numpy forward (same layers as train.Net)
def conv(x,Wt,b,stride,pad):
    """x [C,H,W], Wt [O,C,k,k] -> [O,H',W'] (im2col)"""
    C,H,W=x.shape;O,_,k,_=Wt.shape;x=np.pad(x,((0,0),(pad,pad),(pad,pad)))
    Ho=(H+2*pad-k)//stride+1;Wo=(W+2*pad-k)//stride+1
    s=x.strides;cols=np.lib.stride_tricks.as_strided(x,(C,k,k,Ho,Wo),(s[0],s[1],s[2],s[1]*stride,s[2]*stride))
    return (Wt.reshape(O,-1)@cols.reshape(C*k*k,Ho*Wo)).reshape(O,Ho,Wo)+b[:,None,None]
def relu(x):return np.maximum(x,0)
def forward(P,img,prop):
    x=img.astype(np.float32)
    x=relu(conv(x,P['c1.weight'],P['c1.bias'],2,2));x=relu(conv(x,P['c2.weight'],P['c2.bias'],2,1));x=conv(x,P['c3.weight'],P['c3.bias'],1,1)
    C,H,W=x.shape;f=x.reshape(C,-1)*P['temp'];f=np.exp(f-f.max(1,keepdims=True));f/=f.sum(1,keepdims=True)
    gy,gx=np.meshgrid(np.linspace(-1,1,H),np.linspace(-1,1,W),indexing='ij')
    kp=np.r_[f@gx.ravel(),f@gy.ravel()];gm=relu(x).mean((1,2))
    z=np.r_[kp,gm,(prop-P['pmu'])/P['psd']].astype(np.float32)
    z=relu(P['f1.weight']@z+P['f1.bias']);z=relu(P['f2.weight']@z+P['f2.bias']);y=P['f3.weight']@z+P['f3.bias']
    return y*P['ysd']+P['ymu']

class Est:
    """final4 estimator: e (m, tcp frame) from the live wrist frame"""
    def __init__(s,path):
        z=np.load(path);s.P={k:z[k].astype(np.float32) for k in z.files};s.path=path;s.ms=[]   # (frame, features+net) ms per call
    def __call__(s,sk,k,ctx):
        import time
        from final4 import MAXK
        t0=time.perf_counter();f=sk.env.frame();t1=time.perf_counter()
        raw=f.raw;p,R=sk.m.tcp(raw);gp=sk.m.grasp_point(raw)
        F=features(f.depth,raw,R.T@(np.asarray(ctx['g'])-gp),k,MAXK);y=forward(s.P,F['img'],F['prop']).astype(float)
        s.ms.append(((t1-t0)*1000,(time.perf_counter()-t1)*1000));return y,{}
