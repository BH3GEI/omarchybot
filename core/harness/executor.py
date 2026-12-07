"""Runs an agent plan with the fast-layer skills. Shared by the real/twin episode and the world-model rollouts.

plan (from the agent or the skill memory):
  {"target": "<segment id>",
   "object": {"motion": "free"|"hinge"|"fixed", "pivot": "far_end"|"near_end"|"<segment id>", "direction": "up"|"down"|"left"|"right"|"away"|"toward"},
   "steps": [{"op": "grasp", "approach": "auto"|"top"|"steep"|"side"}, {"op": "turn", "deg": 90}, {"op": "lift", "dz": 0.06},
             {"op": "move", "dx": 0, "dy": 0.05, "dz": 0}, {"op": "push", "dir": [0, 1], "dist": 0.05},
             {"op": "release"}, {"op": "retreat"}, {"op": "rest"}],
   "success": {"kind": "rotated", "min_deg": 70} | {"kind": "lifted", "min_cm": 3} | {"kind": "moved", "min_cm": 3}}
variant (chosen by the world model): {"approach": "side", "offset": 0.0, "base_dx": 0.0}"""
import math
import numpy as np
from skills import SkillError,unit,GRIP

DIRS={'up':[0,0,1],'down':[0,0,-1],'left':[0,1,0],'right':[0,-1,0]}

def ends(seg):
    P=np.asarray(seg['P']);c=np.asarray(seg['ctr']);ax=unit(seg['axis']);s=(P-c)@ax
    return c+ax*np.percentile(s,2),c+ax*np.percentile(s,98)

def motion_model(plan,ref,segs=None):
    o=plan.get('object') or {};k=o.get('motion','free')
    if k!='hinge':return {'kind':k}
    a,b=ends(ref);far,near=(a,b) if np.hypot(*a[:2])>np.hypot(*b[:2]) else (b,a)
    pv=o.get('pivot','far_end')
    if pv=='near_end':P=near
    elif pv=='far_end':P=far
    elif isinstance(pv,(list,tuple)):P=np.asarray(pv,float)
    else:
        other=next((s for s in (segs or []) if s['id']==str(pv)),None);P=np.asarray(other['ctr']) if other else far
    d=o.get('direction','up');c=np.asarray(ref['ctr'])
    dv=np.asarray(DIRS.get(d,[0,0,1]),float) if d not in('away','toward') else unit(np.r_[c[:2],0])*(1 if d=='away' else -1)
    r=c-P;ax=np.cross(r,dv)
    if np.linalg.norm(ax)<1e-4:ax=np.cross(r,[0,0,1])
    return {'kind':'hinge','pivot':P.tolist(),'axis':unit(ax).tolist()}

def shift(seg,d):
    d=np.asarray(d,float);return dict(seg,P=np.asarray(seg['P'])+d,ctr=(np.asarray(seg['ctr'])+d).tolist())

def run(sk,plan,variant,ref,base=True,segs=None,pause=False,cont=None,at_dx=0.0):
    """execute; raises SkillError on failure (including a command the controller gate rejected). Returns the skill state.
    DORA_PIPE (router): pause=True stops at the first grasp's standoff (before anything comes near the part) and returns a
    token; run(..., cont=token) finishes it. at_dx: the base already stands at this offset (a speculative prefix moved it)."""
    from env import Rejected
    from motion import Stall
    try:return _run(sk,plan,variant,ref,base,segs,pause,cont,at_dx)
    except Rejected as e:raise SkillError('rejected',detail=str(e))
    except Stall as e:raise SkillError('blocked',detail=str(e))
def _run(sk,plan,variant,ref,base,segs,pause=False,cont=None,at_dx=0.0):
    import rtime
    if cont is not None:
        mot,ref,i0=cont['mot'],cont['ref'],cont['i']
    else:
        mot=motion_model(plan,ref,segs);sk.state.pop('turned',None);sk.state.pop('push',None);i0=0
        dx=float(variant.get('base_dx',0.0))
        if base and abs(dx)>1e-3:
            if abs(dx-at_dx)>1e-3:sk.mo.base(0.04*np.sign(dx-at_dx),0,0,abs(dx-at_dx)/0.04);sk.env.wait(0.3)
            ref=shift(ref,[-dx,0,0])
            if mot['kind']=='hinge':mot['pivot']=(np.asarray(mot['pivot'])-[dx,0,0]).tolist()
        elif base and abs(at_dx)>1e-3:sk.mo.base(-0.04*np.sign(at_dx),0,0,abs(at_dx)/0.04);sk.env.wait(0.3)
        rtime.mark('base',sk.env)
    W=getattr(sk,'watcher',None)   # DORA_WATCHER (harness/watcher.py); absent = twin-v2 behaviour
    if W is not None and cont is None:
        sh=float(variant.get('base_dx',0.0)) if base and abs(float(variant.get('base_dx',0.0)))>1e-3 else 0.0
        W.begin(plan,ref,[shift(g,[-sh,0,0]) for g in (segs or [])])   # the survey segments in the frame the base now stands in
    for i,st in enumerate(plan['steps']):
        if i<i0:continue
        op=st['op']
        if op=='grasp':
            app=variant.get('approach') if st.get('approach','auto')=='auto' else st['approach']
            if cont is not None and i==i0:sk.grasp_resume();cont=None
            else:
                if mot['kind']=='hinge' and 'push' in GRIP:sk.hinge=(np.asarray(mot['pivot'],float),np.asarray(mot['axis'],float))
                if pause:
                    sk.grasp(ref,app or 'side',variant.get('offset',0.0),pause=True)
                    return {'mot':mot,'ref':ref,'i':i,'variant':variant}
                sk.grasp(ref,app or 'side',variant.get('offset',0.0))
            rtime.mark('grasp',sk.env)
        elif op=='turn':
            if mot['kind']!='hinge':raise SkillError('bad_plan',detail='turn needs object.motion=hinge')
            piv=np.asarray(mot['pivot'])+sk.state.get('reg',0)   # pivot in the same eye-in-hand frame as the grasp
            sk.turn(piv,mot['axis'],float(st.get('deg',90)),follow=float(variant.get('follow',1.0)));rtime.mark('turn',sk.env)
        elif op=='lift':sk.lift(float(st.get('dz',0.06)))
        elif op=='move':sk.move([float(st.get(k,0)) for k in ('dx','dy','dz')])
        elif op=='push':
            d=st.get('dir',[1,0])
            try:sk.push(ref,[d[0],d[1],0],float(st.get('dist',0.05)))
            except SkillError as e:   # DORA_WATCHER: a push stopped by the tracking guard may still have moved the part: look before failing
                if W is None or e.info.get('what')!='blocked':raise
                sk.log(f"  watcher: push stopped ({e.info.get('detail','')[:80]}); backing off, then checking what it did")
                try:sk.rest()
                except Exception:pass
        elif op=='release':sk.release()
        elif op=='retreat':sk.retreat()
        elif op=='rest':sk.rest()
        else:raise SkillError('bad_plan',detail=f'unknown op {op}')
        if W is not None:W.after(op,st)
    return None if pause else sk.state
