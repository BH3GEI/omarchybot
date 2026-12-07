"""Per-arc decomposition of valve turns from DORA_TRACE dirs (recorded with DORA_TRACE_FRC=1).
usage: arcs.py OUT.jsonl TRACE_DIR...   (each TRACE_DIR = <root>/valve_turn-<path>-<seed>)
For every arc (from 'holding' to 'turned k') records, in degrees about the TRUE hinge:
  cmd   commanded arc (ratchet count delta)      hand  rotation of the hand frame about the hinge axis
  lev   valve joint change                       slip  hand - lev (the lever turning less than the hand)
  arm   cmd - hand (the arm not following its command: torque limit / sag)
  back  valve change from this arc's end to the next arc's start (release / re-grasp pushing it)
plus actuator saturation fractions, the hand's grasp radius on the lever and its slide along the lever (mm),
and the episode's end reason from the log."""
import sys,json,re,math
from pathlib import Path
import numpy as np,mujoco
ARM=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll']
def rot_about(R0,R1,ax):
    """angle (deg) of the relative rotation R1 R0^T projected on axis ax"""
    Rr=R1@R0.T;q=np.zeros(4);mujoco.mju_mat2Quat(q,Rr.flatten());
    ang=2*math.atan2(np.linalg.norm(q[1:]),q[0]);
    if ang<1e-9:return 0.0
    v=q[1:]/np.linalg.norm(q[1:]);ang=(ang+math.pi)%(2*math.pi)-math.pi
    return math.degrees(ang*float(v@ax))
def one(d):
    d=Path(d);m=mujoco.MjModel.from_binary_path(str(d/'model.mjb'));D=mujoco.MjData(m)
    z=np.load(d/'qpos.npz');T=z['t'];Q=z['q'];F=z['frc'] if 'frc' in z.files else None
    ev=[json.loads(l) for l in open(d/'events.jsonl')]
    row=json.load(open(d/'row.json')) if (d/'row.json').exists() else {}
    jv=m.joint('valve').id;av=m.jnt_qposadr[jv];bl=m.body('valve_lever').id;bg=m.body('gripper_frame_link').id
    gf=m.geom('rf_fixed').id;gm=m.geom('rf_moving').id
    aidx=[m.actuator(n).id for n in ARM];agr=m.actuator('gripper').id
    frc_lim=np.array([m.actuator_forcerange[i][1] for i in aidx])
    def st(t):
        i=min(len(T)-1,int(np.searchsorted(T,t)));D.qpos[:]=Q[i];mujoco.mj_forward(m,D)
        ax=D.xaxis[jv].copy();anc=D.xanchor[jv].copy()
        pad=(D.geom_xpos[gf]+D.geom_xpos[gm])/2
        Rl=D.xmat[bl].reshape(3,3);pl=Rl.T@(pad-D.xpos[bl])   # pad midpoint in the lever frame
        gl=m.geom('lever').id;cps=[]
        G1=D.contact.geom1[:D.ncon];G2=D.contact.geom2[:D.ncon];PP=D.contact.pos[:D.ncon]
        for g1,g2,pc in zip(G1,G2,PP):
            if gl in (g1,g2) and ({g1,g2}&{gf,gm}):cps.append((Rl.T@(pc-D.xpos[bl]),'f' if gf in (g1,g2) else 'm'))
        crad=round(float(np.mean([np.linalg.norm(np.cross(Rl@p+D.xpos[bl]-anc,ax)) for p,_ in cps]))*1000,1) if cps else None
        cside=''.join(sorted(set(w for _,w in cps)))
        return dict(pad=pad.copy(),anc=anc,crad=crad,cside=cside,i=i,v=math.degrees(Q[i][av]),Rg=D.xmat[bg].reshape(3,3).copy(),ax=ax,pl=pl,rad=float(np.linalg.norm(np.cross(pad-anc,ax))),
                    grip=float(Q[i][m.jnt_qposadr[m.joint('gripper').id]]))
    logs=[(e['t'],e['text']) for e in ev if e['k']=='log']
    arcs=[];hold=None;prev_end=None;look=0.0
    for t,x in logs:
        if x.strip().startswith('holding'):hold=t
        mm=re.search(r'look after grasp (\d+): estimated ([-\d.]+)',x)
        if mm:look=float(mm.group(2))
        mm=re.search(r'turned (\d+)/(\d+) deg with grasp (\d+)',x)
        if mm and hold is not None:
            done=float(mm.group(1));k=int(mm.group(3))
            a=st(hold);b=st(max(hold,t-0.25))
            hand=rot_about(a['Rg'],b['Rg'],a['ax']);lev=b['v']-a['v']
            # where the hand actually circles: pad midpoints over the arc, in the plane normal to the true hinge axis
            ax=a['ax'];e1=np.cross(ax,[0,0,1.0]);e1/=np.linalg.norm(e1);e2=np.cross(ax,e1)
            pts=[]
            for j in range(a['i'],b['i']+1,2):
                D.qpos[:]=Q[j];mujoco.mj_kinematics(m,D);pp=(D.geom_xpos[gf]+D.geom_xpos[gm])/2-a['anc'];pts.append([pp@e1,pp@e2])
            if len(pts)<2:pts=pts*2 if pts else [[0,0],[0,0]]
            pts=np.array(pts);hpos=math.degrees(math.atan2(*(pts[-1][::-1]))-math.atan2(*(pts[0][::-1])))
            hpos=(hpos+180)%360-180
            try:
                A=np.c_[2*pts,np.ones(len(pts))];bb=(pts**2).sum(1);sol=np.linalg.lstsq(A,bb,rcond=None)[0];cen=sol[:2];R_=math.sqrt(max(0,sol[2]+cen@cen))
                cerr=float(np.linalg.norm(cen))*1000
            except Exception:cerr=R_=None
            if len(pts)<4 or abs(hpos)<3:cerr=None
            cmd=done-(look if k>0 else 0.0)
            sat=None
            if F is not None:
                seg=F[a['i']:b['i']+1][:,aidx];sat=(np.abs(seg)>=0.97*frc_lim).mean(0).round(3).tolist()
                gsat=float((np.abs(F[a['i']:b['i']+1][:,agr])>=0.97*m.actuator_forcerange[agr][1]).mean())
                gf_=F[a['i']:b['i']+1][:,agr];gfrc=[round(float(np.median(gf_)),3),round(float(np.min(gf_)),3),round(float(np.max(gf_)),3)]
                amax=(np.abs(seg).max(0)/frc_lim).round(2).tolist()
            else:gsat=gfrc=amax=None
            arcs.append(dict(k=k,t0=hold,t1=t,cmd=round(cmd,1),hand=round(hand,1),hpos=round(hpos,1),cerr=None if cerr is None else round(cerr,1),lev=round(lev,1),slip=round(hand-lev,1),arm=round(cmd-hand,1),
                             v0=round(a['v'],1),v1=round(b['v'],1),rad0=round(a['rad']*1000,1),rad1=round(b['rad']*1000,1),crad0=a['crad'],crad1=b['crad'],cs0=a['cside'],cs1=b['cside'],
                             slide=round(float(b['pl'][0]-a['pl'][0])*1000,1),off=round(float(np.linalg.norm(b['pl'][1:]-a['pl'][1:]))*1000,1),
                             sat=sat,gsat=gsat,gfrc=gfrc,amax=amax,grip0=round(a['grip'],3)))
            if arcs[:-1]:arcs[-2]['back']=round(a['v']-arcs[-2]['v1'],1)
            hold=None
    end=[x for t,x in logs if 'skill error' in x or 'verify:' in x or 'execution failure' in x or 're-grasp' in x]
    vend=math.degrees(Q[-1][av])
    return dict(dir=d.name,seed=row.get('seed'),path=row.get('path'),ok=row.get('ok'),failure=row.get('failure'),deg=row.get('info',{}).get('valve_deg'),
                vend=round(vend,1),hard=row.get('hard'),arcs=arcs,end=end[-12:],lever_len=float(m.geom('lever').size[0]*2))
if __name__=='__main__':
    out=open(sys.argv[1],'a')
    for d in sys.argv[2:]:
        try:out.write(json.dumps(one(d))+'\n');out.flush()
        except Exception as e:
            import traceback;traceback.print_exc();print('fail',d,repr(e))
