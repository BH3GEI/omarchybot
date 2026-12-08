"""The harness: one episode = survey -> plan -> imagine -> execute -> verify, routing between three paths.

  memory  (reflex)  a task solved before: its plan + winning variant are re-bound to the current scene by segment
                    descriptor (colour/size/height). No LLM call. The world model only re-checks that variant.
  wm      (search)  cheap IK screening of base offset x approach, then physics imagination of the survivors under
                    kinematic-error particles; the best predicted variant runs. No LLM call.
  agent   (deliberate) the LLM reads the Set-of-Mark wrist views and writes/repairs the plan: new tasks, a world
                    model that predicts failure for every variant, or a real attempt that failed.
Execution is always the fast closed-loop layer (skills.py) through the real controller gate; success is decided by
the robot's own perception (verify), never by the simulator."""
import json,time,math,copy,os
from pathlib import Path
import numpy as np
import perception as pc
import sysid
import executor
import taskdef
from geom import Model,FLOOR_Z
from skills import Skills,SkillError,APPROACH,rot,unit
from motion import Stall
from env import Rejected
import agent as agent_mod
import rtime

# twin-pipe switches (default off = twin-v2 behaviour). DORA_PIPE=1: on the world-model path the robot runs the speculative
# variant's pre-contact prefix (base move, look, pre-grasp, servo at the standoff) while imagination computes, and the
# memory path's screening (whose result a stored variant does not use) runs while the robot executes; see STATUS.md
PIPE=os.environ.get('DORA_PIPE','0') not in ('0','off','')
BASE_SEEN=os.environ.get('DORA_BASE_SEEN','1') not in ('0','off','')   # after a base-driven push: no claim unless the drive is measured
BASE_OVER=float(os.environ.get('DORA_BASE_OVER','0.01'))   # m: a measured drive longer than the command by more than this is a mismatch (a stalled drive is shorter, never longer); <0: off
PLACE_REL=os.environ.get('DORA_PLACE_REL','1') not in ('0','off','')   # placed on top: height compared with the support in the same frame
PLACE_SUP_R=0.08
MOVED_NEAR=os.environ.get('DORA_MOVED_NEAR','1') not in ('0','off','')   # 'moved': re-find by colour within MOVED_NEAR_R when the shape match fails
MOVED_NEAR_R=0.12
MOVED_DEST=os.environ.get('DORA_MOVED_DEST','1') not in ('0','off','')   # 'moved': look first where the plan's moves took it
PLACE_BLOCKED=os.environ.get('DORA_PLACE_BLOCKED','1') not in ('0','off','')   # placed on top: no claim after a carry blocked on the way
PLACE_LOW=os.environ.get('DORA_PLACE_LOW','1') not in ('0','off','')   # support = the lowest-topped candidate (0: the nearest)
BASE_ANY=os.environ.get('DORA_BASE_ANY','1') not in ('0','off','')   # the base check also after drives that net to 0 (back, then ahead)
SEEN_ALL=os.environ.get('DORA_SEEN_ALL','0') not in ('0','off','')   # the same correction after every push (under test)
MEM_SHIFT=os.environ.get('DORA_MEM_SHIFT','1') not in ('0','off','')   # memory variant out of reach here: move its base offset (screen)
PUSH_CHECK=os.environ.get("DORA_PUSH_CHECK","1") not in ("0","off","")   # twin-push: a push the arm could not finish past min_cm is not a success

SURVEY=[((0.33,0.0,FLOOR_Z+0.03),0.38),((0.30,0.16,FLOOR_Z),0.36),((0.30,-0.16,FLOOR_Z),0.36),((0.40,0.0,0.08),0.32)]

class Memory:
    def __init__(s,path):s.p=Path(path);s.d=json.loads(s.p.read_text()) if s.p.exists() else {}
    def key(s,task):return ' '.join(task.lower().split())
    def put(s,task,plan,seg,variant):
        s.d[s.key(task)]={'plan':{k:v for k,v in plan.items() if not k.startswith('_')},'desc':desc(seg),'variant':variant,'t':time.time()}
        s.p.write_text(json.dumps(s.d,indent=1))
    def get(s,task,segs):
        e=s.d.get(s.key(task))
        if not e:return None
        best=None
        for g in segs:
            c=desc_dist(e['desc'],desc(g))
            if best is None or c<best[0]:best=(c,g)
        if best is None or best[0]>1.0:return None
        plan=copy.deepcopy(e['plan']);plan['target']=best[1]['id'];return plan,e['variant']
def vkey(v):return f"{v.get('approach')}|{v.get('base_dx',0):+.2f}|{v.get('offset',0):+.1f}"
class VariantStats:
    """experience prior over plan variants per task: Beta(1+success, 1+failure) counts from earlier twin runs
    (calibrate.py output) and from the robot's own verified attempts. Combined with the world model's score: the belief
    predicts reachability well but contact (slip) poorly, and the counts carry what the belief misses."""
    def __init__(s,path):s.p=Path(path);s.d=json.loads(s.p.read_text()) if s.p.exists() else {}
    def add(s,task,v,ok,save=True):
        c=s.d.setdefault(' '.join(task.lower().split()),{}).setdefault(vkey(v),[0,0]);c[0 if ok else 1]+=1
        if save:s.p.write_text(json.dumps(s.d,indent=1))
    def mean(s,task,v):
        a,b=s.d.get(' '.join(task.lower().split()),{}).get(vkey(v),[0,0]);return (a+1)/(a+b+2),a+b
    def seed(s,task,calib_jsonl,min_deg=taskdef.ROTATE_MIN_DEG):
        for line in open(calib_jsonl):
            r=json.loads(line);s.add(task,r['variant'],r['real_deg']>=min_deg,save=False)
        s.p.write_text(json.dumps(s.d,indent=1))

LAND_X=0.19   # m: grasp-point distance (arm frame) at which the hand reaches the floor with the tool vertical (bench: success for 0.15-0.24)
def desc(g):return {'color':g['color'],'kind':g['kind'],'ext_cm':g['ext_cm'],'top_cm':g['top_cm']}
def desc_dist(a,b):
    return (0 if a['color']==b['color'] else 1.0)+(0 if a['kind']==b['kind'] else 0.3)+0.05*float(np.abs(np.subtract(a['ext_cm'][:2],b['ext_cm'][:2])).sum())+0.03*abs(a['top_cm']-b['top_cm'])

def _view_obs(vi,g):
    """one survey view's own measurement of a segment, copied before the merge can overwrite it"""
    P=np.asarray(g['P'],float);c=P.mean(0);U=np.asarray(g['axis'],float)
    r=np.linalg.norm((P-c)-np.outer((P-c)@U,U),axis=1) if len(P)>2 else np.zeros(1)
    return {'v':vi,'color':g['color'],'kind':g['kind'],'ctr':[float(x) for x in g['ctr']],'axis':[float(x) for x in g['axis']],'ext':[float(x) for x in g['ext_cm']],'n':int(g['n']),'res':float(np.sqrt(np.mean(r**2)))}

class Harness:
    def __init__(s,env,wm,memory,log=print,llm_budget=3,use_wm=True,stats=None,task_id=None):
        s.stats=stats;s.env=env;s.m=Model();s.per=pc.CameraPerceiver(env,s.m);s.sk=Skills(env,s.m,s.per,log=log);s.wm=wm;s.mem=memory
        s.log=log;s.llm_budget=llm_budget;s.use_wm=use_wm;s.critic=None
        import final4;s.sk.final=final4.make(env,log)   # DORA_SKILL=student|teacher: last 4 cm of a grasp (default off)
        # learned success critic (harness/critic.py). Default (integ4): on for paths without the world model (it orders the
        # retry attempts; +22/160 in critic2), off on the wm path. DORA_WM_CRITIC=<model.json> forces it (also on wm, K via
        # DORA_WM_CRITIC_K, default 2); DORA_WM_CRITIC=off turns it off everywhere.
        # The default model was trained on valve_turn only: it is applied by default only when the caller says the task is
        # the model's task (task_id == model 'task'); callers that don't name the task (benches, tools) get no critic by default.
        cm=os.environ.get('DORA_WM_CRITIC')
        if cm is None and not use_wm and task_id=='valve_turn':cm=str(Path(__file__).resolve().parent.parent/'tools_critic'/'models'/'valve_v2_mlp5.json')
        if cm and cm.lower()!='off':
            import critic as cr
            s.critic=cr.Critic(cm);s.critic_k=int(os.environ.get('DORA_WM_CRITIC_K','2'))
        import turnest;s.sk.turn_est=turnest.make(env,log)
        if os.environ.get('DORA_WATCHER','').strip().lower() not in ('','0','off'):
            import watcher;s.sk.watcher=watcher.make(s.sk,log)   # DORA_WATCHER: per-step completion check + redo (default off: no attribute)   # DORA_TURN=student|truth: lever-angle estimator for the turn ratchet (default off)
    # ------------------------------------------------------------------ perception
    def survey(s):
        s.sk.mo.lease(90);views=[];segs=[];planes=None
        s.view_obs={}   # final segment id -> what each survey view saw of it (critic.view_features; read nowhere else)
        def view(vi,p,f):
            nonlocal planes
            with rtime.sec('percep'):ss,info=pc.segment(f,s.m)
            planes=planes or info['planes_z']
            ids={};obs=[(g['id'],_view_obs(vi,g)) for g in ss]   # per-view id, before renumbering
            for g in ss:
                dup=next((h for h in segs if h['color']==g['color'] and h['kind']==g['kind'] and np.linalg.norm(np.subtract(h['ctr'],g['ctr']))<0.03),None)
                if dup is not None:
                    ids[g['id']]=dup['id']
                    if g['n']>dup['n']:keep=dup['id'];dup.update(g);dup['id']=keep
                    continue
                nid=str(len(segs)+1);ids[g['id']]=nid;g['id']=nid;segs.append(g)
            for g in ss:
                if g.get('parent'):g['parent']=ids.get(g['parent'],g['parent'])
            for i0,o in obs:s.view_obs.setdefault(ids[i0],[]).append(o)
            vis=[g for g in segs if any(np.array_equal(g['mask'],h['mask']) for h in ss)]
            views.append((pc.som(f,vis)[::1,::1],f'looking at x {p[0]*100:.0f}, y {p[1]*100:.0f}, z {p[2]*100:.0f} cm'))
        shots=[]
        for vi,(p,d) in enumerate(SURVEY):
            try:s.sk.mo.look(p,d)
            except Exception as e:s.log('  survey view skipped:',e);continue
            f=s.env.frame()
            if sysid.MODE:shots.append((vi,p,f))   # DORA_SYSID: fit the joint zeros on all views first, then segment
            else:view(vi,p,f)
        if sysid.MODE:
            x,info=sysid.fit([sysid.obs(f,s.m) for _,_,f in shots],s.m);sysid.apply(s.m,x);s.sysid=dict(info,dq=x.round(4).tolist())
            s.log(f"  sysid: joint zeros {np.round(np.degrees(x),2).tolist()} deg from {info['views']} views (floor cost {info.get('cost0')} -> {info.get('cost')})")
            for vi,p,f in shots:view(vi,p,f)
        s.log(f'  survey: {len(segs)} segments in {len(views)} views')
        return views,segs,planes or [FLOOR_Z]
    # ------------------------------------------------------------------ variant screening (cheap IK)
    def screen(s,plan,ref,k=6,prefer=None,segs=None):
        """kinematic imagination: for each base offset x approach, the fraction of the program's waypoints the arm can
        reach (pre-grasp, grasp, turn arc with the tool following, lift/move targets). Keeps the k best (ties: less
        base motion), at most two per approach so the world model sees alternatives."""
        app0=next((st.get('approach','auto') for st in plan['steps'] if st['op']=='grasp'),None)
        apps=list(APPROACH) if app0 in(None,'auto') else [app0]
        if not any(st['op']=='grasp' for st in plan['steps']):apps=['steep']
        raw=s.env.raw();mo=s.sk.mo;scored=[];s.screen_info={}   # per variant key: IK fraction and pitch relaxation (critic features)
        for dx in np.round(np.arange(-0.08,0.101,0.02),2):
            r=executor.shift(ref,[-dx,0,0]);mot=executor.motion_model(plan,r,segs)
            for a in apps:
                pitch=APPROACH[a]
                try:
                    g,close=s.sk.grasp_geom(r,a);av=s.sk.approach_dir(pitch,g)
                    land=abs(g[0]-LAND_X) if s.sk.low else abs(dx)   # a thing on the floor: put the base where the hand reaches the floor best
                    mo.solve(g-av*0.07,pitch,close,raw=raw);tg=mo.solve(g,pitch,close,raw=raw)
                except (ValueError,SkillError):continue
                rr={**raw,**tg};roll=tg['5'];pts=0;ok=0;relax=0
                for st in plan['steps']:
                    wps=[]
                    if st['op']=='turn' and mot['kind']=='hinge':
                        P=np.asarray(mot['pivot']);ax=unit(mot['axis']);deg=float(st.get('deg',90))
                        for th in np.radians(np.arange(10,deg+1,10)):
                            R=rot(ax,th);a2=R@av;wps.append((P+R@(g-P),math.asin(max(-1,min(1,-a2[2])))))
                    elif st['op']=='lift':wps.append((g+[0,0,float(st.get('dz',0.06))],pitch))
                    elif st['op']=='move':wps.append((g+[float(st.get(x,0)) for x in ('dx','dy','dz')],pitch))
                    for w,pt in wps:
                        pts+=1
                        for i,f in enumerate((1.0,0.5,0.0)):
                            try:mo.solve(w,max(-0.2,min(1.55,pitch+f*(pt-pitch))),roll=roll,raw=rr);ok+=1;relax+=i;break
                            except ValueError:pass
                s.screen_info[vkey({'approach':a,'base_dx':float(dx)})]={'ik_frac':ok/pts if pts else 1.0,'ik_relax':relax/pts if pts else 0.0}
                scored.append(({'approach':a,'offset':0.0,'base_dx':float(dx)},(ok/pts if pts else 1.0),land))
        scored.sort(key=lambda x:(-round(x[1],1),x[2]))
        picked=[];per={}
        for v,sc,_ in scored:
            if per.get(v['approach'],0)>=2:continue
            per[v['approach']]=per.get(v['approach'],0)+1;picked.append(v)
            if len(picked)>=k:break
        s.log('  screened:',', '.join(f"{v['approach']}{v['base_dx']:+.2f}={sc:.2f}" for v,sc,_ in scored[:8]))
        if prefer and MEM_SHIFT:
            # a remembered variant whose grasp this layout cannot reach (e.g. a block close to the base: the stored
            # base offset puts the pre-grasp in the keep-out) keeps its approach and offset, with the base offset the
            # screening found best for that approach here (usually backing off)
            same=[v for v,_,_ in scored if v['approach']==prefer.get('approach')]
            if same and not any(abs(v['base_dx']-float(prefer.get('base_dx',0.0)))<1e-6 for v in same):
                s.log(f"  memory variant {vkey(prefer)} not reachable here: base_dx {float(prefer.get('base_dx',0.0)):+.2f} -> {same[0]['base_dx']:+.2f}")
                prefer=dict(prefer,base_dx=same[0]['base_dx'])
        if prefer:picked=[prefer]+[v for v in picked if v!=prefer][:1]
        return picked
    # ------------------------------------------------------------------ verification by perception
    def verify(s,plan,ref,mot,result):
        k=plan['success']['kind']
        if k=='lifted':
            ok=s.sk.mo.holding();return ok,f"jaw {s.env.raw()['6']} after lift ({'holding' if ok else 'empty'})"
        if k=='rotated':
            bs=s.sk.state.get('base_shift') or 0.0   # DORA_GRIP=fwd: the base drove toward the part during the turn
            pn=s.sk.state.get('pivot_now') if bs else None   # DORA_GRIP=vtrack: the hinge where the turn last tracked it
            if pn is not None:d=np.asarray(pn)-np.asarray(mot['pivot']);ref=executor.shift(ref,d);mot=dict(mot,pivot=np.asarray(pn).tolist())
            elif bs:ref=executor.shift(ref,[-bs,0,0]);mot=dict(mot,pivot=(np.asarray(mot['pivot'])-[bs,0,0]).tolist())
            # the turn may have stopped short (ratchet ran out): look where the hinge model puts the part for the angle
            # actually commanded, then for the goal and smaller angles; after a failed look, back off to rest and retry
            deg=float(next((st.get('deg',90) for st in plan['steps'] if st['op']=='turn'),90))
            got=float(s.sk.state.get('turned',deg));cands=[]
            for a in (got,deg,0.7*deg,0.35*deg,0.0):
                if all(abs(a-b)>8 for b in cands):cands.append(a)
            def pred(a):
                if mot.get('kind')!='hinge' or a==0:return ref
                R=rot(mot['axis'],math.radians(a));P=np.asarray(mot['pivot'])
                return dict(ref,P=(np.asarray(ref['P'])-P)@R.T+P,ctr=(R@(np.asarray(ref['ctr'])-P)+P).tolist())
            fails=[]
            for dist in (0.26,0.32):
                for a in cands:
                    try:seg=s.sk.observe(pred(a),dist)
                    except SkillError as e:fails.append(e.info['what']);continue
                    except (Stall,Rejected) as e:fails.append(type(e).__name__);continue
                    same,why=s._same_part(ref,seg,mot)
                    if not same:fails.append(why);continue
                    ax=abs(float(np.dot(unit(seg['axis']),unit(ref['axis']))));ang=math.degrees(math.acos(min(1,ax)))
                    est=s.sk.turn_est
                    if est is not None and mot.get('kind')=='hinge':   # DORA_TURN: the estimator reads this frame; it decides
                        m=est.angle(s.sk,s.sk.state['look'][0],seg,mot['pivot'],mot['axis'])-(s.sk.turn_ref or 0.0)
                        s.last_progress=m/deg;need=est.claim(deg)
                        return m>=need,f'estimated {m:.0f} deg (need {need:.0f}; long axis {ang:.0f}, looked for {a:.0f})'
                    s.last_progress=ang/deg   # the robot's angle estimate is +-10 deg: success = 80% of the commanded turn
                    return ang>=0.8*deg,f'target long axis turned {ang:.0f} deg (seen again, looked for {a:.0f})'
                s.sk.release();s.sk.rest()
            return False,f"target not found again ({', '.join(sorted(set(fails)))})"
        if k=='placed':
            # the object should now rest where the program's moves carried it: look there and compare
            mv=np.sum([[float(st.get('dx',0)),float(st.get('dy',0)),0.0] for st in plan['steps'] if st['op']=='move'],axis=0)
            bs=s.sk.state.get('base_shift') or 0.0   # the grasp or the carry may have driven the base (skills.MOVE_BASE)
            want=executor.shift(ref,mv-[bs,0,0])
            try:seg=s.sk.observe(want,0.3)
            except SkillError:return False,'target not found at the destination'
            if seg['color'].split('-')[0]!=ref['color'].split('-')[0]:return False,f"something else ({seg['color']}) at the destination"
            # the base's real travel (a drive can fall short), measured on other objects in this same frame
            tb=s._base_seen(ref,bs) if bs and BASE_SEEN else None
            if tb is not None:want=executor.shift(ref,mv-[tb[0],tb[1],0]);s.sk.state['base_seen']=tb.tolist()
            d=np.linalg.norm(np.subtract(seg['ctr'],want['ctr'])[:2])*100
            # a program that ends higher than it started puts the object on top of something: it must rest up there
            # (a block that slid off the base lies beside it, within the horizontal tolerance; stack_blocks)
            up=sum(float(st.get('dz',0)) for st in plan['steps'] if st['op'] in ('lift','move'))
            if up>=0.03 and PLACE_REL:
                # heights seen from two arm poses differ by several cm (joint zeros); within one frame they agree. Compare
                # tops with the nearest thing of another colour in this frame (the support; segmented as 'part' when the
                # object sits on it): on top, the object's top is about its own height above the support's top; slid off
                # beside it, only its height minus the support's; nothing near: not on top of anything
                last=getattr(s.sk.per,'last',None);fam=lambda g:g['color'].split('-')[0];top=lambda g:float(np.percentile(np.asarray(g['P'])[:,2],95))
                sup=[g for g in (last[1] if last else []) if fam(g)!=fam(seg) and max(g['ext_cm'][:2])<30
                     and np.linalg.norm(np.subtract(g['ctr'][:2],seg['ctr'][:2]))<PLACE_SUP_R]
                if not sup:return False,f'target seen {d:.1f} cm from the destination, nothing beneath it in view (placed on top: {up*100:.1f})'
                # the lowest-topped one is what it stands on (the object's own shaded faces can come out in the support's
                # colour, with the object's top: stack_blocks)
                g=min(sup,key=top) if PLACE_LOW else min(sup,key=lambda g:np.linalg.norm(np.subtract(g['ctr'][:2],seg['ctr'][:2])))
                P0=np.asarray(ref['P'])[:,2];h0=float(np.percentile(P0,95)-np.percentile(P0,5))
                rise=(top(seg)-top(g))*100;need=max(90*up,75*h0)   # up ~ the support's height: on top the object's top is its own height above the support's, leaning beside it less
                if rise<need:return False,f"target seen {d:.1f} cm from the destination but its top only {rise:.1f} cm above the {g['color']} beneath (need {need:.1f})"
            elif up>=0.03:
                rise=(float(seg['ctr'][2])-float(ref['ctr'][2]))*100
                if rise<50*up:return False,f'target seen {d:.1f} cm from the destination but only {rise:.1f} cm higher (placed on top: {up*100:.1f})'
            return d<=plan['success'].get('tol_cm',5),f'target seen {d:.1f} cm from the destination'
        if k=='moved':
            bs=s.sk.state.get('base_shift') or 0.0   # a base-driven push moved the robot too
            pu=s.sk.state.get('push')
            if bs:ref=executor.shift(ref,[-bs,0,0])
            look=[ref]
            if bs and pu and pu.get('dir') is not None:look.insert(0,executor.shift(ref,np.asarray(pu['dir'])*pu['got']))   # where the drive should have pushed it
            mv=np.sum([[float(st.get('dx',0)),float(st.get('dy',0)),float(st.get('dz',0))] for st in plan['steps'] if st['op']=='move'],axis=0) if MOVED_DEST else 0
            if MOVED_DEST and np.linalg.norm(mv)>0.02:look.insert(0,executor.shift(ref,mv))   # where the program's moves carried it (a drawer pulled 13 cm is not where it was)
            seg=None
            for r in look:
                try:seg=s.sk.observe(r,0.3);break
                except SkillError:continue
            if seg is None and MOVED_NEAR and getattr(s.sk.per,'last',None):
                # a hinged part swings sideways (a door pushed open: its centre 9-12 cm from where it was and from the push
                # line), past the 7 cm re-identification radius: take the one segment of its colour within MOVED_NEAR_R
                fam=lambda g:g['color'].split('-')[0];c0=np.asarray(ref['ctr'])[:2]
                near=[g for g in s.sk.per.last[1] if fam(g)==fam(ref) and max(g['ext_cm'][:2])<40 and np.linalg.norm(np.asarray(g['ctr'])[:2]-c0)<=MOVED_NEAR_R]
                if len(near)==1:seg=near[0];s.log(f"  verify: target re-found by colour {np.linalg.norm(np.asarray(seg['ctr'])[:2]-c0)*100:.1f} cm from where it was")
            if seg is None:return False,'target not found again'
            # the robot's own shift measured on objects of another colour from the first survey, seen in this same frame:
            # a drive may have stalled against the object (odometry reports the command), and a centroid seen from
            # another arm pose is off by cm (joint-zero errors) - common to everything in one frame, so it cancels
            drove=bool(bs) or bool(BASE_ANY and pu and pu.get('base'))   # any base drive in the push, even one whose commands net to 0
            tb=s._base_seen(ref,bs) if BASE_SEEN and (drove or SEEN_ALL) else None
            if tb is None and drove and BASE_SEEN:return False,'target found, but how far the base drove is not seen (no other object in view)'
            if tb is not None and bs and BASE_OVER>=0 and tb[0]*np.sign(bs)>abs(bs)+BASE_OVER:
                return False,f'target found, but the base travel seen ({tb[0]*100:.1f} cm) is longer than commanded ({bs*100:.1f} cm): the reference object is mismatched'
            if tb is not None:ref=executor.shift(ref,[bs-tb[0],-tb[1],0]);s.sk.state['base_seen']=tb.tolist()
            d=np.linalg.norm(np.subtract(seg['ctr'],ref['ctr'])[:2])*100;need=plan['success'].get('min_cm',3)
            if MOVED_DEST and np.linalg.norm(mv)>0.02 and d>np.linalg.norm(mv[:2])*100+3:
                # further than the program carried it: something else of its colour near there (the drawer's front, seen
                # 17-20 cm from where the 13 cm-pulled handle was)
                return False,f'target centroid moved {d:.1f} cm, more than the program moved it ({np.linalg.norm(mv[:2])*100:.1f} cm): another object'
            if MOVED_DEST and np.linalg.norm(mv)>0.02 and d<0.5*np.linalg.norm(mv[:2])*100:
                # the hand travelled the whole move but the part followed less than half of it: it slipped out of the grasp
                # (drawer pulled 13 cm, opened 2-6 cm, seen 3-4 cm)
                return False,f'target centroid moved {d:.1f} cm, less than half of what the program moved it ({np.linalg.norm(mv[:2])*100:.1f} cm): slipped'
            # twin-push: pu = the hand's own travel past the contact in the last push
            if PUSH_CHECK and pu is not None and pu.get('blocked') and pu['got']*100<need:
                return False,f"target centroid moved {d:.1f} cm, but the push stopped {pu['got']*100:.1f} cm past the contact (need {need})"
            return d>=need,f'target centroid moved {d:.1f} cm'+(f", hand {pu['got']*100:.1f} cm past the contact" if pu else '')
        return False,'unknown success kind'
    def _base_seen(s,ref,bs):
        """(dx, dy) the robot moved since the first survey's frame, minus the variant's base_dx, measured on the other
        segments of the first survey that the perceiver's last frame (the one the target was just found in) shows again,
        same colour, near where the commanded drive puts them (median); None if none is seen. In one frame the view's
        own error (joint zeros: cm-level, different from pose to pose) is common to the target and these objects."""
        last=getattr(s.sk.per,'last',None);seg0=getattr(s,'_seg0',None)
        if not last or not seg0:return None
        fam=lambda g:g['color'].split('-')[0];vdx=float(getattr(s,'_vdx',0.0));tot=vdx+bs;sh=[]
        for g in seg0:
            if fam(g)==fam(ref) or g['kind']!='object':continue
            m=pc.match([x for x in last[1] if fam(x)==fam(g)],executor.shift(g,[-tot,0,0]),0.05)
            if m is not None:sh.append(np.subtract(g['ctr'],m['ctr'])[:2])
        if not sh:s.log(f'  base travel not seen on any other object (commanded {bs*100:.1f} cm)');return None
        v=np.median(np.array(sh),axis=0)-[vdx,0.0];s.log(f'  base travel seen on {len(sh)} other object(s): {v[0]*100:.1f}, {v[1]*100:.1f} cm (commanded {bs*100:.1f})')
        return v
    # ------------------------------------------------------------------ imagination
    def _imagine(s,rec,segs,plan,variants,planes,label='imagined',merge=()):
        n0,t0=s.wm.stats['rollouts'],s.wm.stats['wall_s']
        with rtime.sec('imagine'):res=s.wm.imagine(segs,plan,variants,s.env.raw(),planes)
        rec['wm_rollouts']+=s.wm.stats['rollouts']-n0;rec['wm_s']+=s.wm.stats['wall_s']-t0
        if 'wm' not in rec['path']:rec['path'].append('wm')
        s.log(f'  {label}:','; '.join(f"{v['approach']} base{v['base_dx']:+.2f} off{v.get('offset',0):+.1f}: p={p:.2f} prog={np.mean([o['progress'] for o in outs]):.2f} ({', '.join(sorted(set(((o['err'] or {}).get('what') or 'ok') for o in outs)))})" for v,p,outs in res))
        if merge:
            key=lambda r:-(r[1]+0.5*np.mean([o['progress'] for o in r[2]]))
            res=sorted(list(merge)+list(res),key=key)
        return res
    def _same_part(s,ref,seg,mot):
        """is a re-found segment the same articulated part? Same colour family, similar length, and (hinge) the end at
        the pivot still at the pivot. Without this, any elongated thing near the predicted pose 'proved' a turn."""
        fam=lambda c:c.split('-')[0]
        if fam(seg['color'])!=fam(ref['color']) and seg['color']!=ref['color']:return False,f"colour {seg['color']}"
        L0,L1=max(ref['ext_cm']),max(seg['ext_cm'])
        if not 0.6<=L1/max(L0,0.1)<=1.5:return False,f'length {L1:.0f} vs {L0:.0f} cm'
        if mot.get('kind')=='hinge':
            P=np.asarray(seg['P']);d=np.linalg.norm(P-np.asarray(mot['pivot']),axis=1).min()
            if d>0.025:return False,f'pivot end {d*100:.1f} cm off'
        return True,''
    def _rebind(s,ref,segs):
        """the same physical target in a new survey: near the old centroid (it may have turned on its hinge) and alike
        in colour/kind/size"""
        best=None
        for g in segs:
            d=float(np.linalg.norm(np.subtract(g['ctr'],ref['ctr'])));dd=desc_dist(desc(ref),desc(g))
            if d>0.12 or dd>1.5:continue
            c=d+0.05*dd
            if best is None or c<best[0]:best=(c,g)
        if best is None:s.log('  re-bind failed; segments:',pc.describe(segs).replace('\n',' | ')[:600]);return None
        return best[1]
    def _rank(s,task,res):
        """world-model score (p + half the expected progress) plus the experience prior for the variant"""
        if not s.stats:return res
        def score(r):
            m,n=s.stats.mean(task,r[0]);return r[1]+0.5*np.mean([o['progress'] for o in r[2]])+1.5*m
        res=sorted(res,key=lambda r:(-score(r),abs(r[0].get('base_dx',0))))
        s.log('  ranked (wm + experience):',', '.join(f"{vkey(r[0])} {score(r):.2f} (n={s.stats.mean(task,r[0])[1]})" for r in res[:4]))
        return res
    # ------------------------------------------------------------------ episode
    def episode(s,task,attempts=3):
        rtime.MARKS.clear();rtime.ON[0]=True;rt0=s._rt0=rtime.snap();s._hidden=0.0;T0=time.time();sim0=s.env.clock();rec={'task':task,'path':[],'attempts':[],'llm_calls':0,'llm_s':0.0,'wm_rollouts':0,'wm_s':0.0}
        if getattr(s.sk,'watcher',None) is not None:s.sk.watcher.task=task
        views,segs,planes=s.survey();history=[];plan=None;prefer=None;rtime.mark('survey',s.env);s._seg0=segs;s._vdx=0.0
        got=s.mem.get(task,segs) if s.mem else None
        if got:plan,prefer=got;rec['path'].append('memory');s.log('  memory hit: target',plan['target'],prefer)
        def ask(hist=None):
            if rec['llm_calls']>=s.llm_budget:return None
            try:
                with rtime.sec('llm'):p=agent_mod.plan(task,views,pc.describe(segs),hist)
            except Exception as e:
                rec['llm_calls']+=1;s.log('  agent call failed:',repr(e)[:160]);return None
            rec['llm_calls']+=1;rec['llm_s']+=p.get('_llm_s',0);rec['path'].append('agent')
            s.log(f"  agent plan ({p.get('_llm_s')} s): target {p['target']} {p.get('object')} {[st['op'] for st in p['steps']]} | {p.get('why','')}")
            return p
        if plan is None:plan=ask()
        SKILL={'dropped','unreachable','empty_grasp','blocked','target_lost','cannot_look','rejected','watcher'}   # watcher: DORA_WATCHER gave up on a step
        tried=[];ref0=None   # the target as first seen: success is judged against it (cumulative, not per attempt)
        for k in range(attempts):
            if plan is None:break
            ref=next((g for g in segs if g['id']==plan['target']),None)
            if ref is None:history.append(f"plan target {plan['target']} is not a segment id");plan=ask('\n'.join(history));continue
            c_scr=rtime.comp(rtime.snap())
            with rtime.sec('screen'):scr=s.screen(plan,ref,prefer=prefer,segs=segs)
            c_scr=rtime.comp(rtime.snap())-c_scr;pipe=None
            variants=[v for v in scr if v not in tried];rtime.mark('screen',s.env);stored=prefer is not None;prefer=None
            if not variants:
                history.append(f"attempt {k+1}: target {plan['target']} cannot be reached by any approach/base offset (IK)");plan=ask('\n'.join(history));continue
            if s.critic is not None and (s.use_wm or not stored):   # a remembered variant replays as is without the world model
                # the critic ranks the screened variants plus the widened set (offset +-0.5 on the top 3); with the
                # world model, only its top k are imagined and imagination can only demote (higher p wins, ties keep
                # the critic's order); without it (retry path), the critic just orders the attempts
                cands=variants+[w for w in (dict(x,offset=o) for x in variants[:3] for o in (-0.5,0.5)) if w not in variants and w not in tried]
                import critic as cr
                with rtime.sec('critic'):ranked,dt=cr.rank(s,s.critic,plan,ref,segs,cands if s.use_wm else variants)
                rec['critic_s']=rec.get('critic_s',0.0)+dt
                if 'critic' not in rec['path']:rec['path'].append('critic')
                s.log(f'  critic ({dt:.2f} s):',', '.join(f"{vkey(x)} {q:.2f}" for x,q in ranked[:6]))
                variants=[x for x,_ in ranked]
            if s.use_wm and s.critic is not None:
                if s.critic_k<=0:v,p,outs=variants[0],None,None;res=[(v,None,[])]
                else:
                    top=variants[:s.critic_k];res=s._imagine(rec,segs,plan,top,planes)
                    pos={vkey(x):i for i,x in enumerate(top)};res=sorted(res,key=lambda r:(-(r[1]+0.5*np.mean([o['progress'] for o in r[2]])),pos[vkey(r[0])]));v,p,outs=res[0]   # the wm path's own score (p + half the progress); ties keep the critic's order
                plan_wrong=s.critic_k>0 and all((o['err'] or {}).get('what')=='bad_plan' or (o['err'] is None and o.get('progress',0)<0.15) for _,_,oo in res for o in oo)
                if p==0 and plan_wrong:
                    history.append(f"attempt {k+1}: plan {json.dumps({x:plan[x] for x in ('target','object','steps')})} -> world model: the plan runs but the object does not move toward the goal")
                    nxt=ask('\n'.join(history))
                    if nxt is not None:plan=nxt;continue
            elif s.use_wm:
                if PIPE and plan['steps'] and plan['steps'][0]['op']=='grasp':
                    # the robot cannot know imagination's pick yet: it speculates on the variant imagination looks at first
                    # (least base motion, then screening order) and does that variant's pre-contact prefix meanwhile
                    pipe={'spec':variants[min(range(len(variants)),key=lambda i:(abs(variants[i].get('base_dx',0.0)),i))],'c0':rtime.comp(rtime.snap())}
                res=s._imagine(rec,segs,plan,variants,planes)
                res=s._rank(task,res);v,p,outs=res[0]
                kinds={(o['err'] or {}).get('what') for _,_,oo in res for o in oo}
                if p==0 and kinds<=SKILL|{None} and not rec.get('widened'):
                    # failures are execution-level (reach/grip): widen the parameter search before anything else
                    rec['widened']=True;wide=[dict(x,offset=o) for x in variants[:3] for o in (-0.5,0.5) if dict(x,offset=o) not in tried]
                    res=s._rank(task,s._imagine(rec,segs,plan,wide,planes,label='widened',merge=res));v,p,outs=res[0]
                # the agent is asked only when imagination says the PLAN is wrong, not the execution: every rollout ran
                # to the end without an error and the object did not move toward the goal, or the plan is malformed
                plan_wrong=all((o['err'] or {}).get('what')=='bad_plan' or (o['err'] is None and o.get('progress',0)<0.15) for _,_,oo in res for o in oo)
                if p==0 and plan_wrong:
                    history.append(f"attempt {k+1}: plan {json.dumps({x:plan[x] for x in ('target','object','steps')})} -> world model: the plan runs but the object does not move toward the goal")
                    nxt=ask('\n'.join(history))
                    if nxt is not None:plan=nxt;continue
                if p==0:s.log('  imagination predicts execution trouble only: executing the most promising variant')
            else:
                if s.stats and s.critic is None:variants=sorted(variants,key=lambda x:-s.stats.mean(task,x)[0])
                v,p,outs=variants[0],None,None
            rtime.mark('plan',s.env)
            sim1=s.env.clock();err=None;s.last_progress=0;tok=None;at=0.0;skip=False
            if pipe is not None:
                # DORA_PIPE: the timeline of a robot that moved while imagining. Imagination ran on the robot's state at its
                # start (the survey: an old observation by the time it returns); the prefix of the speculative variant
                # runs now, as it would have during the computation, and that much computation is not a stall.
                C=rtime.comp(rtime.snap())-pipe['c0'];sp=pipe['spec'];c1=rtime.comp(rtime.snap());perr=None
                s.log(f'  pipe: speculative prefix of {sp} during {C:.0f} s of imagination')
                try:tok=executor.run(s.sk,plan,sp,ref,segs=segs,pause=True)
                except SkillError as e:perr=e.info
                except Exception as e:perr={'what':'exception','detail':repr(e)[:200]}
                P=(s.env.clock()-sim1)+(rtime.comp(rtime.snap())-c1);hid=min(C,P);s._hidden+=hid;hit=(v==sp)
                rec.setdefault('pipe',[]).append({'spec':vkey(sp),'hit':hit,'C':round(C,1),'P':round(P,1),'hidden':round(hid,1),'perr':(perr or {}).get('what')})
                s.log(f"  pipe: prefix {P:.1f} s (hidden {hid:.1f} s), imagination picked {'the same variant' if hit else vkey(v)}"+(f", prefix error {perr.get('what')}" if perr else ''))
                rtime.mark('prefix',s.env)
                if hit:
                    if perr is not None:err=perr;skip=True;s.log('  skill error',err)
                else:
                    if perr is None:s.sk.abandon()
                    else:s.sk.paused=None;s.sk.release();s.sk.rest()
                    tok=None;at=float(sp.get('base_dx',0.0))
            s.log(f'  execute {v} (predicted {p})')
            if not skip:
                try:executor.run(s.sk,plan,v,ref,segs=segs,cont=tok,at_dx=at)
                except SkillError as e:err=e.info;s.log('  skill error',err)
                except Exception as e:err={'what':'exception','detail':repr(e)[:200]};s.log('  exception',err)
            if PIPE and stored and not s.use_wm and c_scr>0:
                # the stored variant runs whatever the screening says (it only orders later attempts): the screening is
                # computed while the robot executes, so it is not a stall up to the length of this execution
                hid=min(c_scr,s.env.clock()-sim1);s._hidden+=hid;rec.setdefault('pipe',[]).append({'screen':round(c_scr,1),'hidden':round(hid,1)})
            dx=v.get('base_dx',0.0)
            if ref0 is None:ref0=(ref,executor.motion_model(plan,ref,segs))
            ref_now=executor.shift(ref0[0],[-dx,0,0]);m0=ref0[1];s._vdx=dx
            mot_now=dict(m0,pivot=(np.asarray(m0['pivot'])-[dx,0,0]).tolist()) if m0.get('kind')=='hinge' else m0
            rtime.mark('exec',s.env)
            if plan['success']['kind']!='lifted':s.sk.release();s.sk.retreat()
            try:ok,ev=s.verify(plan,ref_now,mot_now,None)   # verify even after a skill error: partial progress counts
            except Exception as e:ok,ev=False,f'verify failed: {e!r}'[:120]
            if ok and PLACE_BLOCKED and err is not None and err.get('what')=='blocked' and err.get('stage')=='move' and plan['success']['kind']=='placed' \
               and sum(float(st.get('dz',0)) for st in plan['steps'] if st['op'] in ('lift','move'))>=0.03:
                # a carry onto something that stopped on the way down let go of the object on the support's edge: it is
                # seen on top, then slides off (stack_blocks retry 1075)
                ok=False;ev=ev+' (but the carry was blocked on the way down: not claimed)'
            if err is not None:ev=f"skill error {err.get('what')} {err.get('stage','')}; then {ev}"
            rtime.mark('verify',s.env);s.log(f'  verify: {ok} ({ev})')
            att={'variant':v,'predicted':p,'ok':ok,'evidence':ev,'err':err,'exec_sim_s':round(s.env.clock()-sim1,1)}
            rec['attempts'].append(att)
            if s.use_wm and outs:s.wm.update(ok,outs)
            if s.stats:s.stats.add(task,v,ok)
            if ok:
                if s.mem:s.mem.put(task,plan,ref,v)
                break
            tried.append(v)
            history.append(f"attempt {k+1}: plan {json.dumps({x:plan[x] for x in ('target','object','steps')})}, variant {v}, world model predicted p={p}; REAL result: {ev}")
            s.sk.release();s.sk.retreat();s.sk.rest()
            if abs(dx)>1e-3:   # drive back so the next survey, the tried variants and the old target share one frame
                try:s.sk.mo.base(-0.04*np.sign(dx),0,0,abs(dx)/0.04);s.env.wait(0.3)
                except Exception as e:s.log('  base return failed',e)
            bs=s.sk.state.pop('base_shift',0.0) or 0.0   # DORA_GRIP=fwd: and back from where the turn drove it
            if abs(bs)>1e-3:   # (a push may also have stepped the base back: negative)
                try:s.sk.mo.base(-0.04*np.sign(bs),0,0,abs(bs)/0.04);s.env.wait(0.3)
                except Exception as e:s.log('  base return failed',e)
            views,segs,planes=s.survey()
            partial=err is None and getattr(s,'last_progress',0)>=0.15   # it moved the right way, just not far enough
            s.last_progress=0
            if (err is not None and err.get('what') in SKILL) or partial:
                if partial:err={'what':'partial'}
                # execution failed (reach, grip, slip): the plan is still right. Re-bind the same target in the new
                # survey and try the next variant; no LLM call.
                again=s._rebind(ref,segs)
                if again is not None:
                    plan=dict(plan,target=again['id']);rec['path'].append('retry');s.log(f"  execution failure ({err['what']}): same plan on segment {again['id']}, next variant")
                    continue
            nxt=ask('\n'.join(history))
            if nxt is not None:plan=nxt
            else:
                again=s._rebind(ref,segs)
                if again is None:break
                plan=dict(plan,target=again['id'])
        rec.update(ok=bool(rec['attempts'] and rec['attempts'][-1]['ok']),sim_s=round(s.env.clock()-sim0,1),wall_s=round(time.time()-T0,1),llm_s=round(rec['llm_s'],1),wm_s=round(rec['wm_s'],1))
        rec['marks']=rtime.marks_rel(sim0,rtime.comp(rt0));rec['rt']=rtime.delta(rt0,rtime.snap());rec.update(rtime.summary(rec['rt'],s.env.clock()-sim0,s._hidden))   # equivalent real-robot time (rtime.py)
        return rec
