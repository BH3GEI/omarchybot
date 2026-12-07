"""Fit the twin's hidden 'true' joint zeros (and Orbbec depth scale) so its wrist camera sees the floor where the
real camera did. Controller model stays kin.DELTA; the difference is the model error the twin injects.
Train: calib-w2 + calib-v1 (46 frames); holdout: calib-f1 (14). Analytic ray/floor-plane depth, no rendering."""
import sys,json,glob;sys.path.insert(0,'../core')
import numpy as np,mujoco,twin,kin
from scipy.optimize import least_squares
m=mujoco.MjModel.from_xml_string(twin.build('empty'));d=mujoco.MjData(m);arm=kin.Arm(kin.CAL['B'],'B');I=twin.INTR;cid=m.camera('wrist').id
rng=np.random.default_rng(0)
def load(sets):
    F=[]
    for s in sets:
        for f in sorted(glob.glob(f'../evidence/{s}/*.json')):
            j=json.load(open(f));raw=j.get('joints_after') or j.get('joints')
            if not raw:continue
            D=np.load(f[:-5]+'.npy').astype(float)/1000;v,u=np.nonzero((D>0.12)&(D<1.2))
            k=rng.choice(len(u),min(400,len(u)),replace=False);F.append((arm.q(raw),u[k],v[k],D[v[k],u[k]]))
    return F
def pred(delta,F):
    out=[]
    for q,u,v,z in F:
        qq=q+delta
        for i,n in enumerate(twin.JOINTS[:5]):d.joint(n).qpos=qq[i]
        mujoco.mj_kinematics(m,d);mujoco.mj_camlight(m,d)
        p=d.cam_xpos[cid];M=d.cam_xmat[cid].reshape(3,3)
        ray=np.c_[(u+0.5-I['cx'])/I['fx'],(v+0.5-I['cy'])/I['fy'],np.ones(len(u))]@(M@np.diag([1,-1,-1])).T
        out.append(-p[2]/ray[:,2])   # z-depth along the optical axis to the floor (ray z-component is 1 in cam frame)
    return out
def resid(x,F):
    delta=np.r_[0.0,x[0],x[1],x[2],0.0];s=twin.DEPTH_SCALE;r=[]
    for (q,u,v,z),t in zip(F,pred(delta,F)):
        e=z*s-t;e=np.where(np.abs(e)<0.08,e,0.08*np.sign(e))   # robust: real pixels that are not floor saturate
        r.append(e)
    return np.concatenate(r)
tr=load(['calib-w2','calib-v1']);ho=load(['calib-f1'])
x0=arm.delta[1:4].copy()   # pan/roll: floor depth cannot see them; depth scale pinned by fit3's physical contacts
def report(x,F,tag):
    e=np.abs(resid(x,F));print(f'  {tag}: median {np.median(e)*1000:.1f} mm, frac<1cm {np.mean(e<0.01):.2f}')
print('kin model (controller):');report(x0,tr,'train');report(x0,ho,'holdout')
sol=least_squares(resid,x0,args=(tr,),loss='soft_l1',f_scale=0.01,diff_step=1e-3)
x=sol.x;full=np.r_[0.0,x,0.0];print('fitted truth delta',np.round(full,4).tolist())
report(x,tr,'train');report(x,ho,'holdout')
print('model error injected (truth-kin, rad):',np.round(full-arm.delta,4).tolist())
json.dump({'delta_true':full.tolist(),'depth_scale':twin.DEPTH_SCALE,'kin_delta':arm.delta.tolist(),'train':['calib-w2','calib-v1'],'holdout':'calib-f1'},open('truth_B.json','w'),indent=1)
