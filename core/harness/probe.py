"""Calibration probe: records the same skill-level events in a twin run and in a world-model rollout, so the two can be
compared stage by stage (calibrate.py). Read-only instrumentation: wraps Motion.close and Skills._arc / grasp, never
changes what they do. truth(): a callable -> {'deg': hinge angle, 'touch': does a jaw touch the target}."""
import math
import numpy as np

def install(sk,truth):
    ev=[];mo=sk.mo;sk._probe_truth=truth
    c0=mo.close
    def close():
        t,h=c0();x=truth(True);ev.append({'e':'close','t':round(sk.env.clock(),1),'hold':bool(h),'jaw':int(t),**x});return t,h
    mo.close=close
    a0=sk._arc
    def arc(P,ax,deg,step,follow):
        got=a0(P,ax,deg,step,follow);x=truth();ev.append({'e':'arc','t':round(sk.env.clock(),1),'cmd':round(got,1),'hold':bool(mo.holding()),**x});return got
    sk._arc=arc
    g0=sk.grasp
    def grasp(ref,approach='top',offset=0.0,dz=0.0,**kw):
        n0=len(ev)
        try:return g0(ref,approach,offset,dz,**kw)
        except Exception as e:
            info=getattr(e,'info',{});x=truth()
            ev.append({'e':'grasp_fail','t':round(sk.env.clock(),1),'what':info.get('what',type(e).__name__),'stage':info.get('stage'),**x});raise
        finally:
            st=sk.state
            if 'reg' in st and len(ev)>n0:ev[n0].update(reg_mm=round(float(np.linalg.norm(st['reg']))*1000,1),app=str(approach))
    sk.grasp=grasp
    return ev

def fingers(tw,geom):
    """fingertip centres (mm) relative to a target geom centre, in the geom's frame (x = its long axis); + its half sizes"""
    m,d=tw.m,tw.d;g=d.geom(geom);R=g.xmat.reshape(3,3);h=m.geom_size[m.geom(geom).id]
    out={}
    for n in ('rf_fixed','rf_moving'):
        f=d.geom(n);tip=f.xpos+f.xmat.reshape(3,3)[:,2]*m.geom_size[m.geom(n).id][2]
        out[n[3:]]=np.round((tip-g.xpos)@R*1000,1).tolist()
    out['half']=np.round(h*1000,1).tolist();return out

def twin_truth(env):
    """real twin: valve joint angle and jaw contact with the lever (simulator ground truth, evaluator only)"""
    def f(fing=False):
        t=env.truth();x={'deg':round(t.get('valve_deg',0.0),1),'touch':'valve_lever' in t.get('contacts_gripper',[])}
        if fing:x['fing']=fingers(env.tw,'lever')
        return x
    return f

def belief_truth(env):
    """world-model rollout: belief hinge angle and jaw contact with the belief target"""
    import mujoco
    tw=env.tw;m=tw.m
    def f(fing=False):
        try:deg=abs(math.degrees(tw.d.joint('target_hinge').qpos[0]))
        except KeyError:deg=0.0
        tid=m.body('target').id;touch=False
        jaw={m.body(n).id for n in ('moving_jaw_so101_v1_link','gripper_link','rf_fixed_b','rf_moving_b') if mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,n)>=0}
        for c in tw.d.contact[:tw.d.ncon]:
            b1,b2=m.geom_bodyid[c.geom1],m.geom_bodyid[c.geom2]
            if (b1 in jaw and b2==tid) or (b2 in jaw and b1==tid):touch=True;break
        return {'deg':round(deg,1),'touch':touch,**({'fing':fingers(tw,'target_geom')} if fing else {})}
    return f

def contacts(tw):
    """contact pairs (body names, root body for props) touching the robot B, with penetration depth (mm)"""
    import mujoco
    m,d=tw.m,tw.d;Bid=m.body('B').id;out=[]
    def root(b):
        while m.body_parentid[b]!=0:b=m.body_parentid[b]
        return b
    for c in d.contact[:d.ncon]:
        b1,b2=m.geom_bodyid[c.geom1],m.geom_bodyid[c.geom2]
        for a,b in ((b1,b2),(b2,b1)):
            if root(a)==Bid and root(b)!=Bid:
                gn=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,c.geom1 if a==b1 else c.geom2) or m.body(a).name
                on=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,c.geom2 if a==b1 else c.geom1) or m.body(b).name
                out.append(f'{gn}~{on}:{-c.dist*1000:.1f}')
    return sorted(set(out))

def install_stall(sk,ev):
    """record robot contacts when a joint move stalls (Stall) or the controller rejects it"""
    j0=sk.mo.joints
    def joints(tg,label='',tol=60):
        try:return j0(tg,label,tol)
        except Exception as e:
            ev.append({'e':'stall','t':round(sk.env.clock(),1),'label':label,'msg':str(e)[:120],'contacts':contacts(sk.env.tw),**(sk._probe_truth(True) if hasattr(sk,'_probe_truth') else {})});raise
    sk.mo.joints=joints
    l0=sk.per.locate
    def locate(ref,near=False):
        r=l0(ref,near)
        ev.append({'e':'see','t':round(sk.env.clock(),1),'near':near,'n':None if r is None else len(r['P']),'ctr':None if r is None else np.round(r['ctr'],3).tolist(),
                   'col':None if r is None else r.get('color'),'gp':np.round(sk.m.grasp_point(sk.env.raw()),3).tolist()})
        return r
    sk.per.locate=locate
