"""Learned success critic: p(success | survey features, plan variant) in milliseconds, used to rank the candidate
variants before (or instead of) physics imagination.

features(h, plan, ref, segs, v)  -> dict of floats, computed only from what the robot itself perceived (the survey
                                    segments) and the planning model (IK). Nothing from the simulator's ground truth.
Critic(path)                      a model trained by tools_critic/train.py (numpy only at run time: logistic
                                    regression, small MLP or a boosted-tree ensemble exported as arrays).
Harness switch: DORA_WM_CRITIC=<model.json> ranks the screened (and widened) variants by the critic, and only the
top DORA_WM_CRITIC_K (default 2) go to physics imagination; K=0 executes the critic's best without imagining."""
import json,math,time
import numpy as np
import executor
from skills import APPROACH,SkillError,unit
from geom import FLOOR_Z

APPS=list(APPROACH)
def vkey(v):return f"{v.get('approach')}|{v.get('base_dx',0):+.2f}|{v.get('offset',0):+.1f}"   # = router.vkey
def _fold(th):th=th%math.pi;return min(th,math.pi-th)   # a line's horizontal direction, 0 = along x, pi/2 = along y

def _ik(h,plan,ref,v,segs,raw,solve=True):
    """grasp-pose kinematics for ONE variant (offset included): reachability of pre-grasp and grasp, joint posture and
    margin. The program's waypoint fraction and pitch relaxation come from the screen() that produced the variant
    (h.screen_info, keyed without the offset), so the critic adds only two IK solves per candidate."""
    dx=float(v.get('base_dx',0.0));r=executor.shift(ref,[-dx,0,0])
    a=v.get('approach','side');pitch=APPROACH[a];mo=h.sk.mo;out={'ik_ok':0.0,'ik_pre':0.0,'ik_margin':0.0,
        'q2':0.0,'q3':0.0,'q4':0.0,'q1':0.0,'reach_r':0.0,'g_z':0.0}
    si=getattr(h,'screen_info',{}).get(vkey({'approach':a,'base_dx':dx}),{'ik_frac':0.0,'ik_relax':0.0})
    out.update(ik_frac=float(si['ik_frac']),ik_relax=float(si['ik_relax']))
    try:g,close=h.sk.grasp_geom(r,a,float(v.get('offset',0.0)));av=h.sk.approach_dir(pitch,g)
    except (ValueError,SkillError):return out
    out['reach_r']=float(np.hypot(g[0],g[1]));out['g_z']=float(g[2]-FLOOR_Z)
    if not solve:return out
    try:mo.solve(g-av*0.07,pitch,close,raw=raw);out['ik_pre']=1.0
    except (ValueError,SkillError):pass
    try:tg=mo.solve(g,pitch,close,raw=raw);out['ik_ok']=1.0
    except (ValueError,SkillError):return out
    rr={**raw,**tg};q=mo.arm.q(rr)
    out.update(q1=float(q[0]),q2=float(q[1]),q3=float(q[2]),q4=float(q[3]))
    out['ik_margin']=float(min(min(rr[k]-mo.arm.rng[k][0],mo.arm.rng[k][1]-rr[k]) for k in '1234'))/100.0
    return out

def scene_features(plan,ref,segs):
    """target geometry and clutter, shared by every variant of one decision"""
    P=np.asarray(ref['P']);c=np.asarray(ref['ctr'],float);ax=unit(ref['axis']);e=sorted(ref['ext_cm'],reverse=True)
    f={'t_x':c[0],'t_y':c[1],'t_z':c[2]-FLOOR_Z,'t_r':float(np.hypot(c[0],c[1])),'t_L':e[0],'t_W':e[1],'t_H':e[2] if len(e)>2 else 0.0,
       't_top':float(ref.get('top_cm',0)),'t_axz':abs(float(ax[2])),'t_axy':_fold(math.atan2(ax[1],ax[0])) if abs(ax[2])<0.95 else 0.0,
       't_n':math.log1p(len(P)),'n_segs':float(len(segs))}
    mot=executor.motion_model(plan,ref,segs)
    if mot['kind']=='hinge':
        pv=np.asarray(mot['pivot']);f.update(p_x=pv[0],p_y=pv[1],p_z=pv[2]-FLOOR_Z,p_r=float(np.hypot(pv[0],pv[1])),p_axz=abs(float(unit(mot['axis'])[2])))
    else:f.update(p_x=0.0,p_y=0.0,p_z=0.0,p_r=0.0,p_axz=0.0)
    # clutter: points of other segments near the target (things a finger can hit)
    O=[np.asarray(g['P']) for g in segs if g['id']!=ref['id'] and g.get('parent')!=ref['id'] and ref.get('parent')!=g['id']]
    O=np.vstack(O) if O else np.zeros((0,3))
    if len(O):
        d=np.linalg.norm(O-c,axis=1);dz=O[:,2]-c[2]
        f.update(c_min=float(d.min()),c_n5=math.log1p(int((d<0.05).sum())),c_n10=math.log1p(int((d<0.10).sum())),
                 c_above=math.log1p(int(((d<0.10)&(dz>0.01)).sum())),c_near_side=math.log1p(int(((d<0.08)&(np.abs(dz)<0.03)).sum())))
    else:f.update(c_min=0.5,c_n5=0.0,c_n10=0.0,c_above=0.0,c_near_side=0.0)
    return {k:float(v) for k,v in f.items()}

def view_features(h,ref):
    """how consistently the survey's views saw the target (Harness.view_obs): joint-zero error moves the target
    between views (beyond the 3 cm merge radius it even becomes a second segment), depth noise thickens it. Uses every
    view's measurement of a same-colour, same-kind segment within 10 cm of the target. Only the robot's own data."""
    VO=getattr(h,'view_obs',None) or {};A=[o for oo in VO.values() for o in oo];c0=np.asarray(ref['ctr'],float)
    fam=lambda c:c.split('-')[0]
    O=[o for o in A if fam(o.get('color',''))==fam(ref['color']) and o.get('kind')==ref['kind'] and np.linalg.norm(np.subtract(o['ctr'],c0))<0.10]
    f={'v_n':float(len(O)),'v_views':float(len({o['v'] for o in O})),'v_ids':float(sum(1 for k,oo in VO.items() if any(o in O for o in oo))),
       'v_spread':0.0,'v_ax':0.0,'v_ext':0.0,'v_res':0.0,'v_npts':0.0,'g_res':float(np.mean([o['res'] for o in A])*1000) if A else 0.0}
    if O:
        C=np.array([o['ctr'] for o in O]);U=np.array([unit(o['axis']) for o in O]);E=np.array([max(o['ext']) for o in O])
        f.update(v_spread=float(np.linalg.norm(C-C.mean(0),axis=1).max()*100),v_ext=float(E.std()),v_res=float(np.mean([o['res'] for o in O])*1000),
                 v_npts=math.log1p(float(np.mean([o['n'] for o in O]))),
                 v_ax=float(max(math.degrees(math.acos(min(1.0,abs(float(a@b))))) for a in U for b in U)))
    return f

IKF=('ik_ok','ik_pre','ik_margin','q1','q2','q3','q4')   # need two IK solves per candidate (~0.3 s); the rest is cheap
def features(h,plan,ref,segs,v,raw=None,scene=None,ik=True):
    raw=raw or h.env.raw();f=dict(scene or scene_features(plan,ref,segs))
    a=v.get('approach','side')
    f.update({f'a_{x}':float(a==x) for x in APPS});f['pitch']=APPROACH[a];f['base_dx']=float(v.get('base_dx',0.0));f['offset']=float(v.get('offset',0.0))
    f['abs_dx']=abs(f['base_dx'])
    f.update(_ik(h,plan,ref,v,segs,raw,ik))
    return f

# ---------------------------------------------------------------------------------------------------- run-time model
class Critic:
    """numpy evaluation of an exported model: {'kind':'logreg'|'mlp'|'gbt', 'feats':[...], 'mu','sd', params...}"""
    def __init__(s,path):
        s.d=json.load(open(path));s.feats=s.d['feats'];s.mu=np.asarray(s.d['mu']);s.sd=np.asarray(s.d['sd']);s.ik=any(k in s.feats for k in IKF)
    def X(s,rows):return (np.array([[r.get(k,0.0) for k in s.feats] for r in rows],float)-s.mu)/s.sd
    def p(s,rows):
        X=s.X(rows);d=s.d;k=d['kind']
        if k=='ens':   # mean probability of sub-models (same features and scaling)
            p=np.mean([_p(dict(sub,kind='mlp'),X) for sub in d['subs']],0)
        else:p=_p(d,X)
        if 'platt' in d:a,b=d['platt'];p=1/(1+np.exp(-(a*np.log(np.clip(p,1e-9,1)/np.clip(1-p,1e-9,1))+b)))
        return p
def _p(d,X):
        k=d['kind']
        if k=='logreg':z=X@np.asarray(d['w'])+d['b']
        elif k=='mlp':
            hh=X
            for W,b in zip(d['W'][:-1],d['B'][:-1]):hh=np.maximum(0,hh@np.asarray(W)+b)
            z=(hh@np.asarray(d['W'][-1])+d['B'][-1]).ravel()
        elif k=='gbt':
            z=np.full(len(X),d['init'])
            for t in d['trees']:z+=d['lr']*_tree(t,X)
        else:raise ValueError(k)
        return 1/(1+np.exp(-z))
def _tree(t,X):
    """t: {'f':[...],'thr':[...],'l':[...],'r':[...],'v':[...]} (sklearn layout, leaf: f=-2)"""
    f,thr,l,r,v=(np.asarray(t[k]) for k in ('f','thr','l','r','v'));out=np.empty(len(X))
    for i,x in enumerate(X):
        n=0
        while f[n]>=0:n=l[n] if x[f[n]]<=thr[n] else r[n]
        out[i]=v[n]
    return out

def with_order(rows,variants):
    """position in the candidate list (screen order first, then the widened set) as features"""
    for i,(f,v) in enumerate(zip(rows,variants)):f['s_rank']=float(i);f['s_wide']=float(abs(v.get('offset',0.0))>0)
    return rows

def rank(h,critic,plan,ref,segs,variants):
    """-> [(variant, p_critic)] best first, and the wall time of the whole scoring"""
    t=time.time();raw=h.env.raw();sc=scene_features(plan,ref,segs);sc.update(view_features(h,ref))
    rows=with_order([features(h,plan,ref,segs,v,raw,sc,critic.ik) for v in variants],variants);p=critic.p(rows)
    out=sorted(zip(variants,[float(x) for x in p]),key=lambda r:(-r[1],abs(r[0].get('base_dx',0))))
    return out,time.time()-t
