"""train.py OUT.npz DIR [DIR ...] [--epochs N] [--val-seeds a-b] : fit the final4 student (torch, CPU) on gen.py shards.
Every step of every demonstration is one sample: x = (img, prop), y = the teacher's target in the hand frame. Loss: Huber
on y in mm, the across-the-fingers components (x, y of the tcp frame) weighted 2x (they decide whether the jaws close on
the part). Validation = whole seeds held out of the fit (default: none). Exports numpy weights for harness/student.py
and prints the per-axis error (mm) on train and validation."""
import sys,argparse,json,time
from pathlib import Path
import numpy as np
import torch,torch.nn as nn,torch.nn.functional as F
ap=argparse.ArgumentParser();ap.add_argument('out');ap.add_argument('dirs',nargs='+');ap.add_argument('--epochs',type=int,default=60)
ap.add_argument('--val-seeds',default='');ap.add_argument('--bs',type=int,default=128);ap.add_argument('--lr',type=float,default=2e-3)
ap.add_argument('--threads',type=int,default=3);ap.add_argument('--seed',type=int,default=0);ap.add_argument('--wd',type=float,default=1e-4)
a=ap.parse_args();torch.set_num_threads(a.threads);torch.manual_seed(a.seed);np.random.seed(a.seed)

def load(dirs):
    I,P,Y,S=[],[],[],[]
    for d in dirs:
        for f in sorted(Path(d).glob('*_*.npz')):
            z=np.load(f);seed=int(f.stem.split('_')[0])
            if len(z['y'])==0 or 'prop' not in z or z['prop'].shape[1]!=10:continue
            I.append(z['img']);P.append(z['prop']);Y.append(z['y']);S.append(np.full(len(z['y']),seed))
    return np.concatenate(I),np.concatenate(P),np.concatenate(Y)*1000,np.concatenate(S)   # img stays float16 (memory)
I,P,Y,S=load(a.dirs)
val=np.zeros(len(S),bool)
for r in filter(None,a.val_seeds.split(',')):lo,_,hi=r.partition('-');val|=(S>=int(lo))&(S<=int(hi or lo))   # e.g. 50-59,150-159
print(f'samples {len(Y)} (train {int((~val).sum())}, val {int(val.sum())}), img {I.shape[1:]}, label mm mean {Y.mean(0).round(1)} sd {Y.std(0).round(1)}',flush=True)
pmu,psd=P[~val].mean(0),P[~val].std(0)+1e-3;ymu,ysd=Y[~val].mean(0),Y[~val].std(0)+1e-3

class Net(nn.Module):
    def __init__(s,nprop=10,ch=32):
        super().__init__()
        s.c1=nn.Conv2d(2,16,5,2,2);s.c2=nn.Conv2d(16,ch,3,2,1);s.c3=nn.Conv2d(ch,ch,3,1,1);s.temp=nn.Parameter(torch.tensor(1.0))
        s.f1=nn.Linear(3*ch+nprop,128);s.f2=nn.Linear(128,128);s.f3=nn.Linear(128,3)
    def forward(s,img,prop):
        x=F.relu(s.c1(img));x=F.relu(s.c2(x));x=s.c3(x);B,C,H,W=x.shape
        f=torch.softmax(x.reshape(B,C,-1)*s.temp,-1)
        gy,gx=torch.meshgrid(torch.linspace(-1,1,H),torch.linspace(-1,1,W),indexing='ij')
        kp=torch.cat([f@gx.reshape(-1),f@gy.reshape(-1)],1);gm=F.relu(x).mean((2,3))
        z=torch.cat([kp,gm,prop],1);z=F.relu(s.f1(z));z=F.relu(s.f2(z));return s.f3(z)
net=Net();opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=a.wd)
tI=torch.tensor(I);tP=torch.tensor((P-pmu)/psd);tY=torch.tensor((Y-ymu)/ysd,dtype=torch.float32);w=torch.tensor([2.0,2.0,1.0])
tr=np.flatnonzero(~val);va=np.flatnonzero(val)
sched=torch.optim.lr_scheduler.OneCycleLR(opt,a.lr,total_steps=a.epochs*((len(tr)+a.bs-1)//a.bs))
def err(idx):
    net.eval();out=[]
    with torch.no_grad():
        for i in range(0,len(idx),512):j=idx[i:i+512];out.append(net(tI[j].float(),tP[j]).numpy()*ysd+ymu)
    net.train();e=np.concatenate(out)-Y[idx];return e
T=time.time()
for ep in range(a.epochs):
    perm=np.random.permutation(tr);tot=0
    for i in range(0,len(perm),a.bs):
        j=perm[i:i+a.bs];img=tI[j].float()
        # augmentation: depth noise and dropped blocks (the real sensor's holes); never shifts the image (that is the signal)
        img=img+torch.randn_like(img)*0.02*(img>0);img=img*(torch.rand(img.shape[0],1,*img.shape[2:])>0.03)
        loss=(F.smooth_l1_loss(net(img,tP[j]),tY[j],reduction='none',beta=0.3)*w).mean()
        opt.zero_grad();loss.backward();opt.step();sched.step();tot+=loss.item()*len(j)
    if ep%5==4 or ep==a.epochs-1:
        et=err(tr[:4000]);msg=f'ep {ep+1} loss {tot/len(tr):.4f} train |e| mm {np.abs(et).mean(0).round(2)}'
        if len(va):ev=err(va);msg+=f' val |e| mm {np.abs(ev).mean(0).round(2)} p90 {np.percentile(np.abs(ev),90,axis=0).round(1)}'
        print(msg,f'{time.time()-T:.0f}s',flush=True)
P_={k:v.detach().numpy() for k,v in net.state_dict().items()}
P_.update(temp=np.array(net.temp.item(),np.float32),pmu=pmu,psd=psd,ymu=ymu/1000,ysd=ysd/1000)   # outputs in m
np.savez(a.out,**P_)
rep=dict(n=len(Y),n_train=len(tr),n_val=len(va),dirs=a.dirs,epochs=a.epochs,train_mae_mm=np.abs(err(tr)).mean(0).round(2).tolist())
if len(va):ev=err(va);rep.update(val_mae_mm=np.abs(ev).mean(0).round(2).tolist(),val_p90_mm=np.percentile(np.abs(ev),90,axis=0).round(2).tolist())
Path(a.out).with_suffix('.json').write_text(json.dumps(rep,indent=1));print(json.dumps(rep))
# check: numpy forward == torch forward
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'harness'));import student
z=np.load(a.out);Pn={k:z[k].astype(np.float32) for k in z.files};k=int(tr[0])
yn=student.forward(Pn,I[k],P[k]);net.eval()
with torch.no_grad():yt=net(tI[k:k+1].float(),tP[k:k+1]).numpy()[0]*ysd+ymu
print('numpy vs torch (mm):',np.round(yn*1000,3),np.round(yt,3))
