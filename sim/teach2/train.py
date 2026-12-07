"""train.py OUT.npz DIR [DIR ...] [--epochs N] [--val-seeds a-b,...] : fit the turn-angle estimator (harness/turnest.py)
on gen.py shards (torch, CPU). One sample per look: x = (img [2,48,48], prop [23]), y = the TRUE lever angle (deg).
Loss: Huber (beta 1 deg). Validation = whole seeds held out of the fit. Exports numpy weights for turnest.forward and
prints the error (deg) on train / validation, split into the ratchet's own looks (tag 0) and the extra looks (tag 1),
next to the handwritten readings in the features (segment long axis / centre about the hinge)."""
import sys,argparse,json,time
from pathlib import Path
import numpy as np
import torch,torch.nn as nn,torch.nn.functional as F
ap=argparse.ArgumentParser();ap.add_argument('out');ap.add_argument('dirs',nargs='+');ap.add_argument('--epochs',type=int,default=60)
ap.add_argument('--val-seeds',default='');ap.add_argument('--bs',type=int,default=128);ap.add_argument('--lr',type=float,default=2e-3)
ap.add_argument('--threads',type=int,default=3);ap.add_argument('--seed',type=int,default=0);ap.add_argument('--wd',type=float,default=1e-4)
ap.add_argument('--noimg',action='store_true',help='prop only (ablation)')
a=ap.parse_args();torch.set_num_threads(a.threads);torch.manual_seed(a.seed);np.random.seed(a.seed)
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'harness'));import turnest

def load(dirs):
    I,P,Y,S,T=[],[],[],[],[]
    for d in dirs:
        for f in sorted(Path(d).glob('*_*.npz')):
            z=np.load(f);seed=int(f.stem.split('_')[0])
            if len(z['y'])==0:continue
            I.append(z['img']);P.append(z['prop']);Y.append(z['y']);S.append(np.full(len(z['y']),seed));T.append(z['tag'])
    return np.concatenate(I),np.concatenate(P).astype(np.float32),np.concatenate(Y).astype(np.float32),np.concatenate(S),np.concatenate(T)
I,P,Y,S,TAG=load(a.dirs)
val=np.zeros(len(S),bool)
for r in filter(None,a.val_seeds.split(',')):lo,_,hi=r.partition('-');val|=(S>=int(lo))&(S<=int(hi or lo))
print(f'samples {len(Y)} (train {int((~val).sum())}, val {int(val.sum())}; tag0 {int((TAG==0).sum())}), seeds {len(set(S))}, '
      f'y deg mean {Y.mean():.1f} sd {Y.std():.1f} range {Y.min():.1f}..{Y.max():.1f}',flush=True)
pmu,psd=P[~val].mean(0),P[~val].std(0)+1e-3;ymu,ysd=float(Y[~val].mean()),float(Y[~val].std())+1e-3

class Net(nn.Module):
    def __init__(s,nprop=turnest.NPROP,ch=32,img=True):
        super().__init__();s.img=img
        if img:s.c1=nn.Conv2d(2,16,5,2,2);s.c2=nn.Conv2d(16,ch,3,2,1);s.c3=nn.Conv2d(ch,ch,3,1,1);s.temp=nn.Parameter(torch.tensor(1.0))
        s.f1=nn.Linear((3*ch if img else 0)+nprop,128);s.f2=nn.Linear(128,128);s.f3=nn.Linear(128,1)
    def forward(s,img,prop):
        z=prop
        if s.img:
            x=F.relu(s.c1(img));x=F.relu(s.c2(x));x=s.c3(x);B,C,H,W=x.shape
            f=torch.softmax(x.reshape(B,C,-1)*s.temp,-1)
            gy,gx=torch.meshgrid(torch.linspace(-1,1,H),torch.linspace(-1,1,W),indexing='ij')
            z=torch.cat([f@gx.reshape(-1),f@gy.reshape(-1),F.relu(x).mean((2,3)),prop],1)
        z=F.relu(s.f1(z));z=F.relu(s.f2(z));return s.f3(z)[:,0]
net=Net(img=not a.noimg);opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=a.wd)
tI=torch.tensor(I);tP=torch.tensor((P-pmu)/psd);tY=torch.tensor(Y)
tr=np.flatnonzero(~val);va=np.flatnonzero(val)
sched=torch.optim.lr_scheduler.OneCycleLR(opt,a.lr,total_steps=a.epochs*((len(tr)+a.bs-1)//a.bs))
def pred(idx):
    net.eval();out=[]
    with torch.no_grad():
        for i in range(0,len(idx),512):j=idx[i:i+512];out.append(net(tI[j].float(),tP[j]).numpy()*ysd+ymu)
    net.train();return np.concatenate(out) if out else np.zeros(0)
def stats(e):e=np.abs(e);return dict(n=len(e),mae=round(float(e.mean()),2),p90=round(float(np.percentile(e,90)),2),max=round(float(e.max()),1)) if len(e) else {}
T=time.time()
for ep in range(a.epochs):
    perm=np.random.permutation(tr);tot=0
    for i in range(0,len(perm),a.bs):
        j=perm[i:i+a.bs];img=tI[j].float()
        # augmentation: depth noise and dropped blocks (sensor holes); never shifts the image (that is the signal)
        img=img+torch.randn_like(img)*0.02*(img>0);img=img*(torch.rand(img.shape[0],1,*img.shape[2:])>0.03)
        loss=F.smooth_l1_loss(net(img,tP[j])*ysd+ymu,tY[j],beta=1.0)
        opt.zero_grad();loss.backward();opt.step();sched.step();tot+=loss.item()*len(j)
    if ep%5==4 or ep==a.epochs-1:
        msg=f'ep {ep+1} loss {tot/len(tr):.3f} train {stats(pred(tr[:4000])-Y[tr[:4000]])}'
        if len(va):msg+=f' val {stats(pred(va)-Y[va])}'
        print(msg,f'{time.time()-T:.0f}s',flush=True)
P_={k:v.detach().numpy() for k,v in net.state_dict().items()}
P_.update(pmu=pmu,psd=psd,ymu=np.float32(ymu),ysd=np.float32(ysd))
if not a.noimg:P_['temp']=np.array(net.temp.item(),np.float32)
np.savez(a.out,**P_)
rep=dict(n=len(Y),n_train=len(tr),n_val=len(va),dirs=a.dirs,epochs=a.epochs,noimg=a.noimg,val_seeds=a.val_seeds)
for name,idx in (('train',tr),('val',va)):
    if not len(idx):continue
    e=pred(idx)-Y[idx];t=TAG[idx]
    rep[name]=dict(all=stats(e),tag0=stats(e[t==0]),tag1=stats(e[t==1]),
                   hand_axis=stats(P[idx,17]*90-Y[idx]),hand_ctr=stats(P[idx,16]*90-Y[idx]))
Path(a.out).with_suffix('.json').write_text(json.dumps(rep,indent=1));print(json.dumps(rep))
# check: numpy forward == torch forward
z=np.load(a.out);Pn={k:z[k].astype(np.float32) for k in z.files};k=int(tr[0])
yn=turnest.forward(Pn,I[k],P[k]);net.eval()
with torch.no_grad():yt=float(net(tI[k:k+1].float(),tP[k:k+1]).numpy()[0]*ysd+ymu)
print(f'numpy vs torch (deg): {yn:.4f} {yt:.4f}')
