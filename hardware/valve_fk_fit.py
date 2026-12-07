"""Runs ON B: local FK correction for reaching low. With the base fixed, the lever is triangulated from the far viewing
pose (where the model reprojects to ~5 px) and observed in RGB from several extended poses near the grasp region; joint
zero offsets (j2,j3,j4) are fitted by reprojection (far-view triangulation recomputed for each candidate).
Output: /tmp/valve-skill/fk_fit.json  {'delta': [...5], 'px_rms_before', 'px_rms_after', 'n_frames'}"""
import sys,os;sys.path.insert(0,os.path.expanduser('~/valve-skill'))
from valve_bot import *
import valve_run as V
def cam_pose_d(r,d):
    Rx,tx=load_calib()[:2];p,R=kin.CHAIN.forward(ARM.q(r)+d);return p+R@tx,R@Rx
def proj(Pb,r,d,i):
    c,Rc=cam_pose_d(r,d);s=load_calib()[2];Pc=(Pb-c)@Rc/s
    return np.c_[i['fx']*Pc[:,0]/Pc[:,2]+i['cx'],i['fy']*Pc[:,1]/Pc[:,2]+i['cy']],Pc[:,2]
def main():
    cam=Cam()
    try:
        V.joints_path(V.VIEW2,'view2');img,D,i0,r0=cam.read('fit-far');m=orange_mask(img)
        vs,us=np.nonzero(m);z=D[vs,us].astype(float)/1000;ok=(z>0.1)&(z<1)
        Pfar=np.c_[(us[ok]-i0['cx'])*z[ok]/i0['fx'],(vs[ok]-i0['cy'])*z[ok]/i0['fy'],z[ok]]*load_calib()[2]
        Pfar=Pfar[np.linalg.norm(Pfar-np.median(Pfar,0),axis=1)<0.06][::3]
        L=lever(img,D,i0,r0);tip,root,u,ang=V.lever_line(L);V.ST['u_dir']=u.tolist()
        g=np.array(L['ctr']);pinch=np.array([u[1],-u[0],0.])
        roll,_=V.pinch_roll(dict(raw(),**ARM.ik((g+[0,0,0.1]).tolist(),raw(),1.45)),pinch)
        V.lease(90);obs=[]
        poses=[(dx,dz,p) for p in (1.45,1.15) for dz in (0.10,0.07) for dx in (-0.02,0.02)]
        for k,(dx,dz,p) in enumerate(poses):
            try:V.move_center(g+u*dx+[0,0,dz],p,roll if k==0 else None,f'fit pose {k}')
            except (ValueError,RuntimeError) as e:log('skip pose',k,repr(e)[:120]);continue
            img,D,i,r=cam.read(f'fit-{k}');m=orange_mask(img)
            if m is None or m.sum()<300:log('pose',k,'lever not visible');continue
            vs,us=np.nonzero(m);sel=np.random.default_rng(k).choice(len(vs),min(300,len(vs)),replace=False)
            obs.append((r,i,np.c_[us[sel],vs[sel]].astype(float),m));log('pose',k,'lever px',int(m.sum()))
        V.joints_path(V.VIEW2,'view2')
    finally:cam.close()
    def cost(d):
        c0,R0=cam_pose_d(r0,d);Pb=c0+Pfar@R0.T;tot=[]
        for r,i,px,m in obs:
            q,zc=proj(Pb,r,d,i);q=q[zc>0.02]
            if len(q)<10:tot.append(400.);continue
            # symmetric: observed px -> nearest predicted, predicted (in image) -> nearest observed
            dd=np.sqrt(((px[:,None,:]-q[None,::4,:])**2).sum(-1));a=dd.min(1).mean()
            inn=(q[:,0]>=0)&(q[:,0]<848)&(q[:,1]>=0)&(q[:,1]<480)
            b=dd.min(0)[inn[::4]].mean() if inn[::4].any() else 200.
            tot.append(min(400,(a+b)/2))
        return float(np.mean(tot))
    d=np.array(ARM.delta,float);c=cost(d);c_before=c;log('fit frames',len(obs),'cost before',round(c,1))
    for step in (0.08,0.04,0.02,0.01,0.005):
        improved=True
        while improved:
            improved=False
            for j in (1,2,3):
                for sgn in (1,-1):
                    t=d.copy();t[j]+=sgn*step;ct=cost(t)
                    if ct<c-0.05:d,c,improved=t,ct,True
        log('step',step,'delta',d.round(4).tolist(),'cost',round(c,1))
    json.dump({'delta':d.tolist(),'px_cost_before':c_before,'px_cost_after':c,'n_frames':len(obs),'start':list(ARM.delta)},open(f'{OUT}/fk_fit.json','w'))
    log('RESULT',json.dumps({'delta':d.round(4).tolist(),'before':round(c_before,1),'after':round(c,1)}))
main()
