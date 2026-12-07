"""DIAGNOSTIC (uses twin ground truth; never part of the robot pipeline): trace one episode of followup/episode2 with
per-gateway-command truth: motion label, true valve angle, gripper holding, commanded arc angle, and at grasp time the
true contact radius vs the commanded grasp radius about the estimated pivot.
  sim/.venv/bin/python phase3/followup2/diag_turn.py --seed 60000 --error random [--policy ...] [--servo-abort]"""
import sys,json,math,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path[:0]=[str(HERE),str(HERE.parent),str(HERE.parent/'followup')]
import numpy as np
import kp as K

def true_geom(tw):
    """world: hinge point, hinge axis, lever unit dir root->tip, contact points jaw<->lever"""
    d,m=tw.d,tw.m;b=d.body('valve_lever');M=b.xmat.reshape(3,3);jid=m.joint('valve').id
    ax=M@m.jnt_axis[jid];piv=b.xpos.copy();u=M@[-1.0,0,0]
    lev=m.geom('lever').id;jaw={m.body('moving_jaw_so101_v1_link').id,m.body('gripper_link').id};C=[]
    for c in d.contact[:d.ncon]:
        g1,g2=c.geom1,c.geom2
        if (g1==lev and m.geom_bodyid[g2] in jaw) or (g2==lev and m.geom_bodyid[g1] in jaw):C.append(c.pos.copy())
    return piv,ax,u,np.array(C)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,default=60000);ap.add_argument('--error',default='random')
    ap.add_argument('--policy',default='');ap.add_argument('--servo-abort',action='store_true');ap.add_argument('--sd',type=float,default=0.0)
    ap.add_argument('--episode',default='episode2');ap.add_argument('--quiet',action='store_true');ap.add_argument('--kw',default='{}')
    a=ap.parse_args()
    import importlib;E2=importlib.import_module(a.episode);import approach as A,env as EN,skills as SK
    net=K.ProposalKeypointNet(np.load(HERE.parent/'weights'/'kpnet_proposal.npy'))
    pol=A.ApproachPolicy(np.load(a.policy)) if a.policy else None
    thr=json.load(open(HERE.parent/'weights'/'servo_abort_threshold.json'))['threshold_mm'] if a.servo_abort else 0.0
    trace=[];cur=dict(label='',arc=None)
    oj=SK.Motion.joints
    def joints(self,tg,label='',tol=60):cur['label']=label;return oj(self,tg,label,tol)
    SK.Motion.joints=joints
    ocl=SK.Motion.close
    def close(self):
        g,h=ocl(self)
        piv,ax,u,C=true_geom(self.env.tw)
        tw=self.env.tw;m=tw.m;d=tw.d;jb=m.body('moving_jaw_so101_v1_link').id;fb=m.body('gripper_link').id;mj=set();fj=set()
        for c in d.contact[:d.ncon]:
            for x,y in ((c.geom1,c.geom2),(c.geom2,c.geom1)):
                if m.geom_bodyid[x]==jb:mj.add(m.body(m.geom_bodyid[y]).name)
                if m.geom_bodyid[x]==fb:fj.add(m.body(m.geom_bodyid[y]).name)
        trace.append(dict(ev='jaw',ticks=int(g),moving=sorted(mj),fixed=sorted(fj),valve=round(float(np.degrees(d.joint('valve').qpos[0])),1)))
        if len(C):
            r=C-piv;r=r-np.outer(r@ax,ax);trace.append(dict(ev='close',held=bool(h),true_contact_r_mm=np.round(np.linalg.norm(r,axis=1).mean()*1000,1),
                         along_mm=round(float(np.mean((C-piv)@u))*1000,1),n=len(C)))
        else:trace.append(dict(ev='close',held=bool(h),n=0))
        return g,h
    SK.Motion.close=close
    oarc=SK.Skills._arc
    def arc(self,P,ax,deg,step,follow):
        g0=self.state['grasp'];r=np.asarray(g0)-P;r=r-np.outer(r,ax)[0]@np.eye(3)*0 if False else r-ax*(r@ax)
        tp,tax,u,C=true_geom(self.env.tw)
        trace.append(dict(ev='arc_start',deg=round(deg,1),cmd_r_mm=round(float(np.linalg.norm(r))*1000,1),
                          pivot=np.round(P,4).tolist(),grasp=np.round(g0,4).tolist(),valve=round(float(self.env.truth()['valve_deg']),2)))
        got=oarc(self,P,ax,deg,step,follow)
        if got<deg-1e-6:   # why did IK stop? probe the next step with several tool pitches (planning model only)
            st=self.state;th=math.radians(got+step);R=SK.rot(ax,th-math.radians(got));g=P+R@(st['grasp']-P);out={}
            for dp in (0,-0.2,-0.4,-0.6,-0.8,0.2):
                try:self.mo.solve(g,st['pitch']+dp,roll=st['roll']);out[dp]='ok'
                except ValueError as e:out[dp]=str(e)[:60]
            q=self.mo.arm.q(self.env.raw());import kin
            trace.append(dict(ev='arc_stop',got=got,pitch=round(st['pitch'],2),probe=out,q=np.round(q,2).tolist(),qmin=np.round(kin.Q_MIN,2).tolist(),qmax=np.round(kin.Q_MAX,2).tolist()))
        return got
    SK.Skills._arc=arc
    oinit=EN.SimEnv.__init__
    def init(self,*x,**k):
        oinit(self,*x,**k);env=self;os_=env.send
        def send(c,*y,**kk):
            try:return os_(c,*y,**kk)
            except Exception as e:trace.append(dict(ev='send_exc',label=cur['label'],exc=type(e).__name__+str(e)[:80]));raise
            finally:
                tr=env.tw;dd=math.degrees(tr.d.joint('valve').qpos[0])
                if not trace or trace[-1].get('label')!=cur['label'] or abs(trace[-1].get('valve',0)-dd)>0.5:
                    trace.append(dict(ev='cmd',label=cur['label'],valve=round(dd,2)))
                if cur['label'].startswith('turn'):
                    tw=env.tw;m=tw.m;d=tw.d;cs=set()
                    for c in d.contact[:d.ncon]:
                        n1=m.body(m.geom_bodyid[c.geom1]).name;n2=m.body(m.geom_bodyid[c.geom2]).name;cs.add(tuple(sorted((n1,n2))))
                    trace.append(dict(ev='contacts',label=cur['label'],c=sorted(cs)))
        env.send=send
    EN.SimEnv.__init__=init
    delta=None
    if a.sd>0:
        import kin;r=np.random.default_rng(a.seed+7919);delta=np.asarray(kin.DELTA['B'],float)+np.r_[0,r.normal(0,a.sd,3),0]
    rec=E2.run_episode(net,a.seed,a.error,attempts=3,policy=pol,servo_abort_mm=thr,delta=delta,verbose=not a.quiet,**json.loads(a.kw))
    for t in trace:
        if t['ev']!='cmd' or True:print(t)
    print(json.dumps({k:rec[k] for k in ('seed','truth_deg','ok','claim_deg','clean_ok','hwm_hold_deg')},default=float))
    for x in rec['attempts']:print({k:v for k,v in x.items() if k!='policy'})
if __name__=='__main__':main()
