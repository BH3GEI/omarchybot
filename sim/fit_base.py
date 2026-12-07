"""fit_base.py: slip / yaw-error model of the kiwi base from B's logged drives (no wheel physics: the twin's base is
moved by velocity actuators; this model maps the commanded = odometry body motion to the true one).

Data
  nominal: evidence/newbots/patrol_B.log (2026-11-09). Every drive/turn between two lidar ICP poses (pose error < 3 cm)
           gives one segment: odometry (dx, dy, dyaw) in the robot frame at the start -> true motion from the poses.
  drag:    2026-11-06 (NOTES.md, sill face in wrist depth): 0.279 m forward by odometry -> 0.22 m true and +18.5 deg yaw,
           reversing added no yaw; strafing yawed about 13 deg per 9 cm. One condition (likely cable drag), kept apart.
Model (per segment, robot frame; d = path length)
  true_dx = sx*dx,  true_dy = sy*dy,  true_dyaw = sw*dyaw + kx*dx + ky*dy + e*d,   e ~ N(0, sig) per segment
  (drag: the yaw came with forward driving only and strafing in either direction: kx*max(dx,0) + ky*|dy|)
Prints the leave-one-out error (twin prediction vs lidar truth) for the old kinematic twin (true = odometry) and the
fitted model, and writes sim/base_B.json with --write."""
import sys,json,math,re
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent/'core'

def segments(path=ROOT/'evidence/newbots/patrol_B.log',max_err_cm=3.0):
    E=[json.loads(l) for l in open(path)];out=[];last=None
    for e in E:
        if e['ev']=='pose':
            if last and last[1] is not None and last[0]['err_cm']<max_err_cm and e['err_cm']<max_err_cm:
                p0,p1=last[0],e;th=math.radians(p0['yaw_deg']);d=np.array([p1['x']-p0['x'],p1['y']-p0['y']])
                true=[d@[math.cos(th),math.sin(th)],d@[-math.sin(th),math.cos(th)],math.radians((p1['yaw_deg']-p0['yaw_deg']+180)%360-180)]
                out.append(dict(kind=last[1][0],odom=list(last[1][1:]),true=true,t=e['t']))
            last=[e,None]
        elif e['ev'] in('drive','turn','heading_fix') and last:
            if last[1] is not None:last=None;continue                      # two motions between poses: unusable
            if e['ev']=='drive':last[1]=('drive',e['res']['x'],e['res']['y'],0.0)
            else:
                m=re.search(r'累计 (-?[\d.]+)°',e['out'])                     # rot.py's odometry total
                last[1]=('turn',0.0,0.0,math.radians(float(m.group(1)) if m else e['deg']))
    return out

def fit(S):
    O=np.array([s['odom'] for s in S]);T=np.array([s['true'] for s in S]);P={}
    mv=np.hypot(O[:,0],O[:,1])>0.02;rt=~mv
    for i,k in ((0,'sx'),(1,'sy')):
        m=mv&(np.abs(O[:,i])>0.03);P[k]=float(O[m,i]@T[m,i]/(O[m,i]@O[m,i])) if m.any() else 1.0
    P['sw']=float(O[rt,2]@T[rt,2]/(O[rt,2]@O[rt,2])) if rt.any() else 1.0
    A=O[mv][:,:2];y=T[mv,2]-P['sw']*O[mv,2];k,*_=np.linalg.lstsq(A,y,rcond=None);P['kx'],P['ky']=map(float,k)
    d=np.hypot(A[:,0],A[:,1]);r=(y-A@k)/d;P['sig']=float(np.sqrt(np.mean(r**2)))   # per-metre yaw noise (rad/m)
    w=T[rt,2]-P['sw']*O[rt,2];P['sig_w']=float(np.sqrt(np.mean((w/np.abs(O[rt,2]))**2))) if rt.sum()>1 else 0.0  # relative turn noise
    return P

def predict(P,o):
    dx,dy,dw=o;return np.array([P['sx']*dx,P['sy']*dy,P['sw']*dw+P['kx']*dx+P['ky']*dy])

def errs(S,pred):
    E=[]
    for s in S:
        p=pred(s);t=np.array(s['true']);E.append((100*np.hypot(*(p[:2]-t[:2])),math.degrees(abs(p[2]-t[2]))))
    return np.array(E)

if __name__=='__main__':
    S=segments();print('segments',len(S),'(drives',sum(s['kind']=='drive' for s in S),'turns',sum(s['kind']=='turn' for s in S),')')
    P=fit(S);print('fit (all):',{k:round(v,4) for k,v in P.items()},' kx,ky in deg/m:',round(math.degrees(P['kx']),1),round(math.degrees(P['ky']),1),'sig deg/m',round(math.degrees(P['sig']),1))
    e0=errs(S,lambda s:np.array(s['odom']))
    e1=errs(S,lambda s:predict(fit([x for x in S if x is not s]),s['odom']))   # leave one out
    for name,e in (('kinematic (true = odometry)',e0),('fitted model, leave-one-out',e1)):
        dr=np.array([s['kind']=='drive' for s in S])
        print(f'{name:30s} translation err median {np.median(e[dr,0]):4.1f} cm (max {e[dr,0].max():4.1f})  yaw err drives median {np.median(e[dr,1]):4.1f} deg  turns median {np.median(e[~dr,1]):4.1f} deg (max {e[~dr,1].max():4.1f})')
    # drag condition (2026-11-06): forward 0.279 odom -> 0.22 m, +18.5 deg; strafe 13 deg / 0.09 m
    D=dict(P,sx=0.22/0.279,kx=math.radians(18.5)/0.279,ky=math.radians(13)/0.09)
    print('drag (11-06):',{k:round(v,3) for k,v in D.items()},'-> forward 0.279 m predicts',predict(D,[0.279,0,0]).round(3),'(real 0.22 m, +0.323 rad)','; nominal predicts',predict(P,[0.279,0,0]).round(3))
    # nominal = the terms that survive leave-one-out: translation scales (1.02/0.99) and the yaw-per-metre terms did not
    # lower the held-out error (above), so they are identity/zero; the turn scale does. Yaw drift while driving is kept
    # as noise: per segment N(0, sig) rad per metre, sig from the residual with kx = ky = 0.
    O=np.array([s['odom'] for s in S]);T=np.array([s['true'] for s in S]);mv=np.hypot(O[:,0],O[:,1])>0.02
    N=dict(P,sx=1.0,sy=1.0,kx=0.0,ky=0.0,sig=float(np.sqrt(np.mean(((T[mv,2]-P['sw']*O[mv,2])/np.hypot(O[mv,0],O[mv,1]))**2))))
    e2=errs(S,lambda s:predict(dict(fit([x for x in S if x is not s]),sx=1.0,sy=1.0,kx=0.0,ky=0.0),s['odom']));dr=np.array([s['kind']=='drive' for s in S])
    print(f"{'nominal (written), leave-one-out':30s} translation err median {np.median(e2[dr,0]):4.1f} cm  yaw err drives median {np.median(e2[dr,1]):4.1f} deg  turns median {np.median(e2[~dr,1]):4.1f} deg (max {e2[~dr,1].max():4.1f})")
    print('nominal:',{k:round(v,4) for k,v in N.items()},'sig deg/m',round(math.degrees(N['sig']),1))
    D=dict(N,sx=0.22/0.279,kx=math.radians(18.5)/0.279,ky=math.radians(13)/0.09)
    if '--write' in sys.argv:
        json.dump(dict(nominal=N,drag=D,note='fit_base.py: true = (sx dx, sy dy, sw dyaw + kx max(dx,0) + ky |dy| + e d) [nominal: kx = ky = 0], e ~ N(0, sig) rad/m per segment; turns x (1 + N(0, sig_w)). nominal = 2026-11-09 lidar ICP (patrol_B.log), drag = 2026-11-06 sill-face depth'),open(HERE/'base_B.json','w'),indent=1)

def twin_check(slips=('none','nominal','random'),seeds=range(8)):
    """drive the twin (server.Twin, empty scene) with each logged segment's odometry as velocity commands
    (0.05 m/s, 0.3 rad/s: the real rates), measure the twin's true base motion, compare with the lidar truth"""
    sys.path[:0]=[str(HERE),str(ROOT)];import server
    S=segments();res={}
    for slip in slips:
        E=[]
        for seed in (seeds if slip=='random' else [0]):
            tw=server.Twin('empty',seed,'none',render=False,slip=slip)
            for s in S:
                dx,dy,dw=s['odom'];L=math.hypot(dx,dy);T=L/0.05 if L>0.02 else abs(dw)/0.3
                q0=np.array([tw.d.joint(j).qpos[0] for j in ('base_x','base_y','base_yaw')])
                tw.base_cmd=np.array([dx/T,dy/T,dw/T] if L>0.02 else [0,0,dw/T]);tw.step(int(round(T/tw.m.opt.timestep)))
                tw.base_cmd=np.zeros(3);tw.step(100)
                q1=np.array([tw.d.joint(j).qpos[0] for j in ('base_x','base_y','base_yaw')]);th=q0[2];d=q1[:2]-q0[:2]
                p=np.array([d@[math.cos(th),math.sin(th)],d@[-math.sin(th),math.cos(th)],q1[2]-q0[2]]);t=np.array(s['true'])
                E.append((s['kind'],100*np.hypot(*(p[:2]-t[:2])),math.degrees(abs(p[2]-t[2])),100*np.hypot(*(p[:2]-np.array(s['odom'][:2])))))
        dr=np.array([e[0]=='drive' for e in E]);A=np.array([e[1:] for e in E])
        res[slip]=A;print(f'twin slip={slip:8s} vs lidar truth: translation err median {np.median(A[dr,0]):4.1f} cm, yaw err drives median {np.median(A[dr,1]):4.1f} deg, turns median {np.median(A[~dr,1]):4.1f} deg (max {A[~dr,1].max():4.1f}) | twin vs its own odometry {np.median(A[dr,2]):4.1f} cm')
    return res
if __name__=='__main__' and '--twin' in sys.argv:twin_check()
