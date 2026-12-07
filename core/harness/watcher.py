"""Step watcher (DORA_WATCHER, default off; after XR Harness's Cerebellum watcher): after each step of a plan the watcher
checks the step's own completion condition and, when it is not met, redoes the remainder of that step (at most
DORA_WATCHER_REDO times) before the plan continues. A step that still fails raises SkillError('watcher'), which the
router handles like any execution failure (next variant / re-plan), so System 2 hears about it as before.

  DORA_WATCHER=state   conditions measured by the robot itself: gripper reading, and a fresh eye-in-hand look at the
                       target (where it is now vs where the step should have put it)
  DORA_WATCHER=vlm     the same moments, but the decision is a VLM yes/no on the wrist view + the third-person view and a
                       condition sentence (llm.chat; tokens count in the row). The remainder to redo still comes from the
                       state measurement.
  DORA_WATCHER=1       = state

Conditions (op -> condition; redo):
  grasp    holding                                   (the skill already raises empty_grasp: nothing to add)
  turn     -                                         (the turn skill already re-grasps and estimates; untouched)
  lift     holding                                   (the skill already raises dropped)
  move     still holding after the move             not held: look for the object where the move should have put it,
                                                     measure how far it really came, re-grasp it, move the rest
  push     the object moved >= PUSH_FRAC of the push  look, measure; push the rest from where it is now
  release  (after a carry) the object rests within  look; if found off target, re-grasp, lift, move the residual,
           PLACE_TOL of where the moves put it       release again
Nothing here reads the simulator. With DORA_WATCHER unset nothing in this module runs (executor checks sk.watcher)."""
import os,json,time
import numpy as np
from executor import shift

MODE=os.environ.get('DORA_WATCHER','').strip().lower()
if MODE in ('1','on','true'):MODE='state'
ON=MODE in ('state','vlm')
MAX_REDO=int(os.environ.get('DORA_WATCHER_REDO') or 2)
PUSH_FRAC=0.7
CARRY_FRAC=0.65   # a carry is done when the object came this share of the planned planar carry (differential look)
STACK_TOL=0.02   # m: block centre within this of the base centre, both seen in one frame
LOOK_DIST=0.28   # m: the watcher's looks
SEARCH_R=0.15   # m: same-colour search radius around where the object should be

class Watcher:
    def __init__(s,sk,log=print,mode=None):
        s.sk=sk;s.log=log;s.mode=mode or MODE;s.task=''
        s.stats={'checks':0,'unmet':0,'unknown':0,'redo':0,'recovered':0,'gave_up':0,'vlm_calls':0,'vlm_s':0.0,'by_op':{}}
        s.ctx={}
    # ---------------------------------------------------------------- episode / plan bookkeeping (executor calls these)
    def begin(s,plan,ref,segs=None,steps=None):
        """a new target. Conditions are measured DIFFERENTIALLY: before a carry (a plan with a move) the watcher takes
        its own look at the target from LOOK_DIST, and the check after the step looks again from the same distance, so
        the 2-4 cm model error cancels instead of comparing a survey centroid with an eye-in-hand one."""
        s.ctx={'ref':ref,'carry':np.zeros(3),'carried':False,'lift':0.0,'segs':list(segs or []),'origin':None}
        steps=steps if steps is not None else (plan or {}).get('steps',[])
        if any(st.get('op')=='move' for st in steps):
            seg=s._find(ref,ref,where='pre-carry')
            s.ctx['origin']=seg
            sup=s._support(ref,steps)
            s.ctx['support']=sup
    def after(s,op,st):
        """called by executor after a step ran (or a push the tracking guard stopped); raises SkillError('watcher')"""
        if not s.ctx:return
        f=getattr(s,'_'+op,None)
        if f is None:return
        f(st)
    def _count(s,op,key):
        d=s.stats['by_op'].setdefault(op,{});d[key]=d.get(key,0)+1;s.stats[key]+=1
    def _decide(s,op,met,ev,cond):
        """state decision, or the VLM's when DORA_WATCHER=vlm"""
        s._count(op,'checks')
        if s.mode=='vlm' and cond:
            v=s._ask(cond)
            if v is not None:
                s.log(f'  watcher {op}: VLM says {"met" if v[0] else "NOT met"} ({v[1][:120]}); state: {"met" if met else "not met"} ({ev})')
                return v[0]
        s.log(f'  watcher {op}: {"met" if met else "NOT met"} ({ev})')
        return met
    # ---------------------------------------------------------------- conditions
    def _lift(s,st):
        dz=float(st.get('dz',0.06));s.ctx['carry']=s.ctx['carry']+[0,0,dz];s.ctx['lift']+=dz;s.ctx['carried']=True
    def _move(s,st):
        """jaw reading only: the hand has it or not (looking would mean letting go). Not held: find it, carry the rest."""
        sk=s.sk;d=np.array([float(st.get(k,0)) for k in ('dx','dy','dz')]);s.ctx['carry']=s.ctx['carry']+d;s.ctx['carried']=True
        if sk.mo.holding():
            s._decide('move',True,f"jaw holding after a {np.linalg.norm(d)*100:.0f} cm move",f"The robot's gripper is still holding the {s._name()} after moving it.")
            return
        s._decide('move',False,'jaw empty after the move',None);s._count('move','unmet')
        if s.ctx.get('origin') is None:s._give_up('move','object not held after the move (no pre-carry look to measure from)')
        for k in range(MAX_REDO):
            s._count('move','redo')
            prog,seg,ev=s._progress('move')
            if seg is None:break
            if prog>=CARRY_FRAC:s.log(f'  watcher move: dropped but already {ev}: carry on');s._count('move','recovered');s.ctx['dropped_ok']=True;return
            rest=s._rest(prog)
            s.log(f'  watcher move: {ev}; re-grasp and carry {np.round(rest*100,1).tolist()} cm more')
            try:
                sk.grasp(seg,sk.state.get('approach_name','side'),sk.state.get('offset',0.0),observe=False)
                up=s.ctx['lift']
                if up>0:sk.lift(up)
                sk.move([rest[0],rest[1],0.0])
            except Exception as e:s.log('  watcher move redo failed',repr(e)[:160]);continue
            if sk.mo.holding():s._count('move','recovered');return
        s._give_up('move','object not held after the move')
    def _push(s,st):
        """did the object move along the push? Before: the push skill's own look (same distance as ours). After: look
        where the push should have put it and search same-coloured segments up to 15 cm around (a door swings away)."""
        sk=s.sk;dvec=np.r_[np.asarray(st.get('dir',[1,0]),float)[:2],0];dvec/=np.linalg.norm(dvec);dist=float(st.get('dist',0.05))
        ref=s.ctx['ref']
        import perception as pc
        pre=pc.match(sk.per.last[1],ref) if getattr(sk.per,'last',None) else None
        base=pre if pre is not None else ref
        ev='';seg=None
        for k in range(MAX_REDO+1):
            seg=s._find(shift(base,dvec*dist),base,where='push',dist=0.24)
            if seg is None:   # nothing of its colour where it should be: is it still where it started?
                seg0=s._find(base,base,where='push-origin',dist=0.24,radius=0.04)
                got=0.0 if seg0 is not None else None;seg=seg0
            else:got=float((np.asarray(seg['ctr'])-np.asarray(base['ctr']))@dvec)
            if got is None:   # gone from the start and not seen ahead: moved out of view (a swung door)
                met=True;ev='origin vacated, not seen along the push (moved out of view)'
            else:
                met=got>=PUSH_FRAC*dist;ev=f'moved {got*100:.1f} cm of {dist*100:.1f} along the push'
            if s._decide('push',met,ev,f'The {s._name()} has been pushed about {dist*100:.0f} cm {s._dir(dvec)}.'):
                if k:s._count('push','recovered')
                if seg is not None:s.ctx['ref']=seg
                return
            if k==0:s._count('push','unmet')
            if k==MAX_REDO or seg is None:break
            s._count('push','redo');rest=max(0.02,dist-(got or 0.0))
            s.log(f'  watcher push: push {rest*100:.1f} cm more from where it is')
            try:sk.push(seg,dvec,rest)
            except Exception as e:s.log('  watcher push redo:',repr(e)[:160])
            base=seg
        s._give_up('push',ev)
    def _release(s,st):
        if not s.ctx.get('carried'):return
        if s.ctx.get('origin') is None:s.ctx['carried']=False;return   # no pre-carry look: nothing to measure against
        sk=s.sk
        try:sk.retreat()
        except Exception:pass
        ev=''
        for k in range(MAX_REDO+1):
            sup=s.ctx.get('support')
            if sup is not None:   # stacking: block and base in ONE frame (the bias cancels)
                seg,base_now=s._find_pair(sup)
                if seg is None or base_now is None:met=None;ev='block or base not found in one view'
                else:
                    off=np.asarray(base_now['ctr'])-np.asarray(seg['ctr']);on=np.linalg.norm(off[:2])<=STACK_TOL and seg['top_cm']>=base_now['top_cm']-0.5
                    met=on;ev=f'block centre {np.linalg.norm(off[:2])*100:.1f} cm from the base centre, tops {seg["top_cm"]:.0f}/{base_now["top_cm"]:.0f} cm'
                cond=f'The {s._name()} rests on top of the {sup["color"]} object.'
            else:
                prog,seg,ev=s._progress('release');met=None if seg is None else prog>=CARRY_FRAC
                off=None;cond=f'The {s._name()} has been moved about {np.linalg.norm(s.ctx["carry"][:2])*100:.0f} cm {s._dir(s.ctx["carry"])}.'
            if met is None:   # not seen again: the watcher cannot judge the step, so it lets it pass (verify decides;
                # twin-amp: 9 of the 12 'not found' releases were episodes that had succeeded)
                s._count('release','unknown');s.log(f'  watcher release: cannot judge ({ev}): pass');s.ctx['carried']=False;return
            if s._decide('release',met,ev,cond):
                if k:s._count('release','recovered')
                s.ctx['carried']=False;return
            if k==0:s._count('release','unmet')
            if k==MAX_REDO or seg is None:break
            rest=off if sup is not None else s._rest(prog)
            s._count('release','redo');s.log(f'  watcher release: re-grasp and carry {np.round(rest[:2]*100,1).tolist()} cm more')
            try:
                sk.grasp(seg,sk.state.get('approach_name','top'),sk.state.get('offset',0.0),observe=False)
                up=s.ctx['lift']
                if up>0:sk.lift(up)
                sk.move([rest[0],rest[1],(s.ctx['carry'][2]-up) if up>0 else 0.0]);sk.release();sk.retreat()
            except Exception as e:
                s.log('  watcher release redo failed',repr(e)[:160])
                try:sk.release();sk.retreat()
                except Exception:pass
                break
        s._give_up('release',ev)
    # ---------------------------------------------------------------- helpers
    def _progress(s,where):
        """fraction of the planar carry done, from the pre-carry look to a look now from the same distance (projected on
        the carry direction: a drawer only goes one way)"""
        o=s.ctx['origin'];c=np.r_[s.ctx['carry'][:2],0.0];L=np.linalg.norm(c)
        seg=s._find(shift(o,c),o,where=where)
        if seg is None:seg=s._find(o,o,where=where+'-origin',radius=0.06)
        if seg is None:return 0.0,None,'object not found again'
        u=c/L if L>1e-6 else np.zeros(3);got=float((np.asarray(seg['ctr'])-np.asarray(o['ctr']))@u)
        return (got/L if L>1e-6 else 1.0),seg,f'moved {got*100:.1f} cm of {L*100:.1f} along the carry'
    def _rest(s,prog):
        """what is left of the planar carry, along its own direction"""
        c=np.r_[s.ctx['carry'][:2],0.0];return c*max(0.0,1.0-prog)
    def _find(s,at,like,where='',dist=LOOK_DIST,radius=SEARCH_R):
        """look at `at` from dist and return the segment of `like`'s colour family nearest to `at` within radius"""
        import perception as pc
        sk=s.sk
        try:
            try:sk.release()
            except Exception:pass
            sk.mo.look(np.asarray(at['ctr'],float),dist)
            f=sk.env.frame();segs,_=pc.segment(f,sk.m)
        except Exception as e:
            s.log(f'  watcher look ({where}) failed:',repr(e)[:100]);sk.state.pop('grasp',None);return None
        sk.state.pop('grasp',None)   # the hand is at the look pose: a later retreat must not go back to the grasp
        s._last=segs
        fam=like['color'].split('-')[0];c=np.asarray(at['ctr'])
        cand=[(float(np.linalg.norm((np.asarray(g['ctr'])-c)[:2])),g) for g in segs if g['color'].split('-')[0]==fam and g['kind']==like.get('kind',g['kind'])]
        cand=[x for x in cand if x[0]<=radius]
        return min(cand,key=lambda x:x[0])[1] if cand else None
    def _find_pair(s,sup):
        """the carried block and the base in one look at the base"""
        base=s._find(sup,sup,where='release-base')
        if base is None:return None,None
        fam=s.ctx['ref']['color'].split('-')[0];c=np.asarray(base['ctr'])
        cand=[(float(np.linalg.norm((np.asarray(g['ctr'])-c)[:2])),g) for g in s._last if g['color'].split('-')[0]==fam]
        cand=[x for x in cand if x[0]<=SEARCH_R]
        return (min(cand,key=lambda x:x[0])[1] if cand else None),base
    def _support(s,ref,steps):
        """stacking: a lifted carry whose destination (survey frame) lies over another object; that object"""
        if not any(st.get('op')=='lift' for st in steps):return None
        mv=np.sum([[float(st.get('dx',0)),float(st.get('dy',0))] for st in steps if st.get('op')=='move'],axis=0)
        want=np.asarray(ref['ctr'])[:2]+mv;best=None
        for g in s.ctx.get('segs',[]):
            if g['id']==ref.get('id') or g.get('kind')!='object' or g['color'].split('-')[0]==ref['color'].split('-')[0]:continue
            d=float(np.linalg.norm(np.asarray(g['ctr'])[:2]-want))
            if d<=0.06 and (best is None or d<best[0]):best=(d,g)
        if best:s.log(f"  watcher: destination support = {best[1]['color']} segment {best[1]['id']} ({best[0]*100:.1f} cm from the planned drop)")
        return best[1] if best else None
    def _name(s):
        r=s.ctx.get('ref') or {};return f"{r.get('color','target')} object"
    @staticmethod
    def _dir(v):
        a=[(v[0],'away from the robot'),(-v[0],'toward the robot'),(v[1],"to the robot's left"),(-v[1],"to the robot's right")]
        return max(a)[1]
    def _give_up(s,op,ev):
        from skills import SkillError
        s._count(op,'gave_up');s.ctx['carried']=False
        raise SkillError('watcher',stage=op,detail=f'step condition not met after {MAX_REDO} redo: {ev}')
    def _ask(s,cond):
        """VLM yes/no: wrist view + third-person view + the condition; None on error (the state decision stands)"""
        import llm
        try:
            w=s.sk.env.frame().rgb;h=s.sk.env.view()
            content=[{'type':'text','text':'Wrist camera (on the gripper):'},llm.image_block(w),{'type':'text','text':'Third-person camera (the yellow arm is the robot):'},llm.image_block(h),
                     {'type':'text','text':f'Task: {s.task}\nGripper reading (mechanical, reliable): {"closed on something" if s.sk.mo.holding() else "not holding anything"}.\nStep completion condition: {cond}\nIs the condition met now? Answer with JSON only: {{"met": true|false, "reason": "<one sentence>"}}'}]
            t=time.time();txt=llm.chat(content,system='You check whether one step of a robot task is complete, from camera images. Be strict: answer met only if the images show it.',max_tokens=1500)
            s.stats['vlm_calls']+=1;s.stats['vlm_s']+=time.time()-t
            j=llm.json_from(txt);return bool(j.get('met')),str(j.get('reason',''))
        except Exception as e:
            s.log('  watcher VLM failed',repr(e)[:160]);return None

def make(sk,log=print):
    return Watcher(sk,log) if ON else None
